// ============================================================================
// muse-glimmer-http — Native C++20 Bare-Metal HTTP/1.1 Keep-Alive + SSE Server
// for meta-models/Muse-Glimmer-1.5-30B (BF16) + Q4_0 DFlash-2 Assistant
//
// Zero Python on the hot decode path / Zero GIL / Zero ctypes / O(1) Native
// Byte-Level BPE Detokenizer / Parallel Tokenizer + Engine Cold-Start /
// Dedicated QOS_CLASS_USER_INTERACTIVE C++ GPU Worker Thread / Zero-RSS
// Split-KV Warm Prefix Cache / c1..c4 Batched DFlash-2 Continuous Batching.
// 100% OpenAI (/v1/chat/completions, /v1/completions, /v1/models, /health,
// /stats) + Anthropic (/v1/messages NS+SSE) API compatible.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace glimmer15;

static constexpr int32_t TOK_EOS     = 200001; // <|end_of_text|>
static constexpr int32_t TOK_EOM     = 200007; // <|eom|>
static constexpr int32_t TOK_EOT     = 200008; // <|eot|>
static constexpr int32_t TOK_START   = 200022; // <|start|>
static constexpr int32_t TOK_MESSAGE = 200023; // <|message|>
static constexpr int32_t TOK_SPECIAL_MIN = 200000;

static inline bool is_stop_id(int32_t t) {
    return t == TOK_EOS || t == TOK_EOT;
}

static bool dir_exists(const std::string& p) {
    if (p.empty()) return false;
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool start_in_content = false;
    bool stream = false;
    int max_tokens = 2048;
    SamplingParams sp{};
    std::string req_model;
    std::vector<std::string> stop_strings;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[muse-glimmer-http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[muse-glimmer-http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 40);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }
        if (resp.compare(0, 9, "{\"error\":") == 0) {
            res.error = resp;
            return res;
        }

        // Scalar fields precede "ids" in tokenizer_helper output so find_val hits in the first ~200 bytes (O(1) even at 1M tokens!).
        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = 0;
        if ((p = find_val("start_in_content")) != std::string::npos) res.start_in_content = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.sp.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.sp.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.sp.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("min_p")) != std::string::npos) res.sp.min_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("rep_penalty")) != std::string::npos) res.sp.rep_penalty = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("model")) != std::string::npos && resp[p] == '"') {
            std::string m;
            if (BpeDetokenizer::parse_json_string(resp, p, m)) res.req_model = std::move(m);
        }
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.sp.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.sp.seed = (res.sp.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        size_t ids_k = resp.rfind("\"ids\"");
        p = std::string::npos;
        if (ids_k != std::string::npos) {
            size_t q = resp.find(':', ids_k + 5);
            if (q != std::string::npos) {
                ++q;
                BpeDetokenizer::skip_ws(resp, q);
                p = q;
            }
        }
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        if (resp.size() > p + 32) res.ids.reserve((resp.size() - p) / 6 + 16);
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            long v = std::strtol(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((int32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

class TokenizerPool {
public:
    static constexpr size_t NUM_WORKERS = 4;
    TokenizerClient workers_[NUM_WORKERS];
    std::atomic<uint64_t> rr_{0};

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        std::atomic<bool> ok{true};
        std::thread ts[NUM_WORKERS];
        for (size_t i = 0; i < NUM_WORKERS; ++i) {
            ts[i] = std::thread([&, i]() {
                if (!workers_[i].start(py_bin, helper_script, model_dir)) ok.store(false);
            });
        }
        for (size_t i = 0; i < NUM_WORKERS; ++i) ts[i].join();
        if (ok.load()) {
            fprintf(stderr, "[muse-glimmer-http] 4-worker TokenizerPool READY (sticky Worker-0 for >=4 KiB)\n");
        }
        return ok.load();
    }

    void stop() {
        for (size_t i = 0; i < NUM_WORKERS; ++i) workers_[i].stop();
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        // Route long prompts (>=4 KiB) stickily to Worker 0 to preserve Level-2 \n\n BPE prefix LRU;
        // round-robin short concurrent bursts across all 4 workers for 4x parallel tokenization!
        size_t idx = (raw_body.size() >= 4096u) ? 0u : (size_t)(rr_.fetch_add(1u, std::memory_order_relaxed) % NUM_WORKERS);
        return workers_[idx].parse_and_tokenize(raw_body, endpoint);
    }
};

// ============================================================================
// Muse-Glimmer-1.5 Multi-Recipient Channel + <atem:function_calls> Parser
// Parses: to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>
//         to=commentary<|message|>...<|eom|>
//         to=<tool_name><|message|><atem:function_calls>...</atem:function_calls>
// ============================================================================
struct ParsedToolCall {
    std::string name;
    std::string args_json;
};

static std::string atem_xml_unescape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            if (s.compare(i, 5, "&amp;") == 0) { out.push_back('&'); i += 4; continue; }
            if (s.compare(i, 6, "&quot;") == 0) { out.push_back('"'); i += 5; continue; }
            if (s.compare(i, 5, "&#39;") == 0) { out.push_back('\''); i += 4; continue; }
            if (s.compare(i, 6, "&apos;") == 0) { out.push_back('\''); i += 5; continue; }
            if (s.compare(i, 4, "&lt;") == 0) { out.push_back('<'); i += 3; continue; }
            if (s.compare(i, 4, "&gt;") == 0) { out.push_back('>'); i += 3; continue; }
        }
        out.push_back(s[i]);
    }
    return out;
}

static bool atem_is_clean_json_number(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[i] == '-') {
        ++i;
        if (i >= s.size()) return false;
    }
    if (s[i] == '0') {
        ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
        return false;
    }
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return i == s.size();
}

static bool atem_is_balanced_json_container(const std::string& s) {
    if (s.size() < 2) return false;
    char open = s.front();
    char close = (open == '{') ? '}' : (open == '[' ? ']' : '\0');
    if (!close || s.back() != close) return false;
    int depth = 0;
    bool in_s = false;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (in_s) {
            if (c == '\\' && i + 1 < s.size()) ++i;
            else if (c == '"') in_s = false;
        } else {
            if (c == '"') in_s = true;
            else if (c == open) ++depth;
            else if (c == close) {
                --depth;
                if (depth < 0) return false;
                if (depth == 0 && i + 1 != s.size()) return false;
            }
        }
    }
    return !in_s && depth == 0;
}

static std::string atem_param_to_json(const std::string& raw_val) {
    if (raw_val == "true" || raw_val == "false" || raw_val == "null") return raw_val;
    if (atem_is_balanced_json_container(raw_val)) return raw_val;
    if (atem_is_clean_json_number(raw_val)) return raw_val;
    return "\"" + json_escape(raw_val) + "\"";
}

static bool atem_extract_attr_name(const std::string& tag_attrs, std::string& out_name) {
    size_t np = tag_attrs.find("name=");
    if (np == std::string::npos) return false;
    size_t p = np + 5;
    if (p >= tag_attrs.size()) return false;
    char q = tag_attrs[p];
    if (q == '"' || q == '\'') {
        ++p;
        size_t end = tag_attrs.find(q, p);
        if (end == std::string::npos) return false;
        out_name = atem_xml_unescape(tag_attrs.substr(p, end - p));
        return !out_name.empty();
    }
    return false;
}

static void parse_atem_invokes(const std::string& text, std::vector<ParsedToolCall>& out) {
    size_t pos = 0;
    while (pos < text.size()) {
        size_t inv_s = text.find("<atem:invoke", pos);
        if (inv_s == std::string::npos) break;
        size_t inv_gt = text.find('>', inv_s + 12);
        if (inv_gt == std::string::npos) break;
        std::string inv_hdr = text.substr(inv_s + 12, inv_gt - (inv_s + 12));
        bool self_closing = (!inv_hdr.empty() && inv_hdr.back() == '/');
        size_t inv_body_start = inv_gt + 1;
        size_t inv_end = inv_body_start;
        size_t next_pos = inv_body_start;
        if (!self_closing) {
            size_t close_tag = text.find("</atem:invoke>", inv_body_start);
            if (close_tag == std::string::npos) {
                inv_end = text.size();
                next_pos = text.size();
            } else {
                inv_end = close_tag;
                next_pos = close_tag + 14;
            }
        }
        std::string fn_name;
        if (atem_extract_attr_name(inv_hdr, fn_name)) {
            std::string body = text.substr(inv_body_start, inv_end - inv_body_start);
            std::string args_json = "{";
            bool first_param = true;
            size_t ppos = 0;
            while (ppos < body.size()) {
                size_t ps = body.find("<atem:parameter", ppos);
                if (ps == std::string::npos) break;
                size_t pgt = body.find('>', ps + 15);
                if (pgt == std::string::npos) break;
                std::string phdr = body.substr(ps + 15, pgt - (ps + 15));
                size_t pe = body.find("</atem:parameter>", pgt + 1);
                if (pe == std::string::npos) break;
                std::string pname;
                if (atem_extract_attr_name(phdr, pname)) {
                    std::string pval = body.substr(pgt + 1, pe - (pgt + 1));
                    if (!first_param) args_json.push_back(',');
                    first_param = false;
                    args_json.push_back('"');
                    args_json.append(json_escape(pname));
                    args_json.append("\":");
                    args_json.append(atem_param_to_json(pval));
                }
                ppos = pe + 17;
            }
            args_json.push_back('}');
            out.push_back(ParsedToolCall{std::move(fn_name), std::move(args_json)});
        }
        pos = next_pos;
    }
}

static void strip_atem_blocks(std::string& content, std::vector<ParsedToolCall>& out) {
    size_t pos = 0;
    std::string cleaned;
    bool found_any = false;
    while (pos < content.size()) {
        size_t bs = content.find("<atem:function_calls>", pos);
        if (bs == std::string::npos) {
            cleaned.append(content, pos, std::string::npos);
            break;
        }
        size_t be = content.find("</atem:function_calls>", bs + 21);
        size_t end_pos = (be == std::string::npos) ? content.size() : (be + 22);
        std::string block = content.substr(bs, end_pos - bs);
        parse_atem_invokes(block, out);
        cleaned.append(content, pos, bs - pos);
        found_any = true;
        pos = end_pos;
    }
    if (found_any) {
        while (!cleaned.empty() && (cleaned.back() == ' ' || cleaned.back() == '\t' || cleaned.back() == '\r' || cleaned.back() == '\n')) cleaned.pop_back();
        content = std::move(cleaned);
    }
}

static std::string format_atem_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool is_stream = false) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.append("{");
        if (is_stream) out.append("\"index\":").append(std::to_string(i)).append(",");
        out.append("\"id\":\"").append(gen_hex_id("call_", 12))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].args_json)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct GlimmerChannelState {
    enum Mode { HEADER, BODY_REASONING, BODY_CONTENT, BODY_TOOL };
    Mode mode = HEADER;
    std::string hdr_buf;
    std::string tool_buf;
    std::vector<std::string> completed_tool_blocks;
    StreamDetok detok;

    explicit GlimmerChannelState(bool start_in_content)
        : mode(start_in_content ? BODY_CONTENT : HEADER) {}

    bool is_reasoning_now() const { return mode == BODY_REASONING; }

    template <typename EmitFn>
    void push_token(int32_t tid, const BpeDetokenizer* tbl, EmitFn&& emit_fn) {
        if (tid == TOK_EOM || tid == TOK_START) {
            if (mode == BODY_TOOL) {
                tool_buf.append(detok.flush());
                if (!tool_buf.empty()) {
                    completed_tool_blocks.push_back(tool_buf);
                    tool_buf.clear();
                }
            } else if (mode == BODY_REASONING || mode == BODY_CONTENT) {
                std::string tail = detok.flush();
                if (!tail.empty()) emit_fn(tail, mode == BODY_REASONING);
            }
            detok.clear();
            hdr_buf.clear();
            mode = HEADER;
            return;
        }
        if (tid == TOK_MESSAGE) {
            hdr_buf.append(detok.flush());
            detok.clear();
            size_t tp = hdr_buf.find("to=");
            if (tp != std::string::npos) {
                size_t rs = tp + 3;
                while (rs < hdr_buf.size() && (hdr_buf[rs] == ' ' || hdr_buf[rs] == '\t')) ++rs;
                size_t re = rs;
                while (re < hdr_buf.size() && hdr_buf[re] != ' ' && hdr_buf[re] != '\t' && hdr_buf[re] != '\r' && hdr_buf[re] != '\n') ++re;
                std::string recip = hdr_buf.substr(rs, re - rs);
                if (recip == "self") {
                    mode = BODY_REASONING;
                } else if (recip.empty() || recip == "user" || recip == "commentary") {
                    mode = BODY_CONTENT;
                } else {
                    mode = BODY_TOOL;
                    tool_buf.clear();
                }
            } else {
                mode = BODY_CONTENT;
            }
            hdr_buf.clear();
            return;
        }
        if (tid >= TOK_SPECIAL_MIN) {
            return;
        }
        std::string d = detok.push_bytes(tbl->bytes_of(tid));
        if (mode == HEADER) {
            if (!d.empty()) hdr_buf.append(d);
            if (hdr_buf.size() > 64) {
                mode = BODY_CONTENT;
                emit_fn(hdr_buf, false);
                hdr_buf.clear();
            }
            return;
        }
        if (mode == BODY_TOOL) {
            if (!d.empty()) tool_buf.append(d);
            return;
        }
        if (!d.empty()) emit_fn(d, mode == BODY_REASONING);
    }

    template <typename EmitFn>
    void flush_all(EmitFn&& emit_fn) {
        std::string tail = detok.flush();
        detok.clear();
        if (mode == BODY_TOOL) {
            tool_buf.append(tail);
            if (!tool_buf.empty()) {
                completed_tool_blocks.push_back(tool_buf);
                tool_buf.clear();
            }
        } else if (mode == BODY_REASONING || mode == BODY_CONTENT) {
            if (!tail.empty()) emit_fn(tail, mode == BODY_REASONING);
        }
    }
};

// ============================================================================
// Request / Event Queue & Dedicated C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[128] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 2048;
    SamplingParams sp{};
    bool start_in_content = false;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }

    bool pop_event_for(StreamEvent& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(q_mu);
        if (!q_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return !q.empty(); })) {
            return false;
        }
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct WorkerSlot {
    ActiveSlot eng_slot{};
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
};

class NativeEngineWorker {
public:
    GlimmerEngine* eng = nullptr;
    uint32_t max_slots = GlimmerEngine::MAX_SLOTS;
    bool use_dflash = true;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<bool> stop_flag{false};

    std::map<uint32_t, WorkerSlot> active;
    std::vector<uint32_t> free_slots;
    std::vector<uint8_t> blk_used_; // Dynamic Elastic Contiguous Global KV blocks (up to 512 x 4K = 2,097,152 tok!)
    std::thread worker_thread;

    uint32_t req_kv_span(uint32_t plen, int max_toks) const {
        uint32_t mctx = eng->max_ctx();
        uint64_t tot = std::min<uint64_t>((uint64_t)mctx, (uint64_t)plen + (uint64_t)std::max(1, max_toks) + 16ull);
        uint32_t sp = (uint32_t)((tot + GlimmerEngine::KV_BLOCK_TOK - 1ull) / GlimmerEngine::KV_BLOCK_TOK);
        uint32_t max_sp = (mctx + GlimmerEngine::KV_BLOCK_TOK - 1u) / GlimmerEngine::KV_BLOCK_TOK;
        return std::max(1u, std::min(max_sp, sp));
    }

    int alloc_blocks(uint32_t span) {
        uint32_t nblk = (uint32_t)blk_used_.size();
        if (span == 0u || span > nblk) return -1;
        // Pack short requests and solo long requests from block 0 upward (reuses already-faulted low pages -> minimal RSS);
        // pack concurrent long requests top-down so they never fragment the low-block c1..c64 pool!
        bool top_down = (!active.empty() && span > 8u);
        if (!top_down) {
            uint32_t run = 0;
            for (uint32_t b = 0; b < nblk; ++b) {
                if (!blk_used_[b]) {
                    if (++run == span) {
                        uint32_t base = b + 1u - span;
                        for (uint32_t k = 0; k < span; ++k) blk_used_[base + k] = 1u;
                        return (int)base;
                    }
                } else {
                    run = 0;
                }
            }
        } else {
            uint32_t run = 0;
            for (int64_t b = (int64_t)nblk - 1; b >= 0; --b) {
                if (!blk_used_[(size_t)b]) {
                    if (++run == span) {
                        uint32_t base = (uint32_t)b;
                        for (uint32_t k = 0; k < span; ++k) blk_used_[base + k] = 1u;
                        return (int)base;
                    }
                } else {
                    run = 0;
                }
            }
        }
        return -1;
    }

    bool try_alloc_blocks_at(uint32_t base, uint32_t span) {
        if (span == 0u || base + span > blk_used_.size()) return false;
        for (uint32_t k = 0; k < span; ++k) {
            if (blk_used_[base + k]) return false;
        }
        for (uint32_t k = 0; k < span; ++k) blk_used_[base + k] = 1u;
        return true;
    }

    void free_blocks(uint32_t base, uint32_t span) {
        for (uint32_t k = 0; k < span && (base + k) < blk_used_.size(); ++k) {
            blk_used_[base + k] = 0u;
        }
    }

    std::atomic<uint64_t> st_cycles{0}, st_proposed{0}, st_accepted{0}, st_emitted{0};
    std::atomic<uint32_t> inflight_tok{0};
    std::atomic<uint32_t> open_conns{0};

    void start(GlimmerEngine* e, uint32_t slots, bool df) {
        eng = e;
        max_slots = std::min(slots, (uint32_t)GlimmerEngine::MAX_SLOTS);
        use_dflash = df && eng->has_dflash();
        free_slots.clear();
        for (uint32_t i = 0; i < max_slots; ++i) free_slots.push_back(i);
        blk_used_.assign(eng->num_kv_blocks(), 0u);
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        auto st = eng->spec_counters();
        st_cycles.store(st.cycles, std::memory_order_relaxed);
        st_proposed.store(st.proposed, std::memory_order_relaxed);
        st_accepted.store(st.accepted, std::memory_order_relaxed);
        st_emitted.store(st.emitted, std::memory_order_relaxed);
    }

    bool handle_tokens(WorkerSlot& ws, const int32_t* toks, int n) {
        if (ws.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = ws.prompt_tokens;
            done.cached_tokens = ws.cached_tokens;
            done.gen_tokens = ws.gen_tokens;
            done.finish_length = false;
            ws.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = ws.prompt_tokens;
        ev.cached_tokens = ws.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n && ev.n_toks < 128; ++i) {
            int32_t t = toks[i];
            if (is_stop_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            ws.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            if ((int)ws.gen_tokens >= ws.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = ws.gen_tokens;
        if (ev.n_toks > 0) ws.req->push_event(ev);
        if (finished || ws.eng_slot.done) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = ws.prompt_tokens;
            done.cached_tokens = ws.cached_tokens;
            done.gen_tokens = ws.gen_tokens;
            done.finish_length = fin_len || ((int)ws.gen_tokens >= ws.req->max_tokens);
            ws.req->push_event(done);
            return true;
        }
        return false;
    }

    void release_slot_id(uint32_t sid) {
        auto it = active.find(sid);
        if (it != active.end()) {
            free_blocks(it->second.eng_slot.kv_blk, it->second.eng_slot.kv_span);
            active.erase(it);
        }
        free_slots.push_back(sid);
    }

    void admit_pending() {
        while (!free_slots.empty()) {
            std::vector<std::shared_ptr<GenRequest>> to_admit;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty()) {
                    if (pending.empty() && !stop_flag.load()) {
                        lk.unlock();
                        auto t_spin = std::chrono::steady_clock::now();
                        bool got = false;
                        while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_spin).count() < 15.0) {
                            {
                                std::lock_guard<std::mutex> slk(pend_mu);
                                if (!pending.empty() || stop_flag.load()) { got = true; break; }
                            }
                            std::this_thread::yield();
                        }
                        lk.lock();
                        if (!got && pending.empty() && !stop_flag.load()) {
                            pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                                return !pending.empty() || stop_flag.load();
                            });
                        }
                    }
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;

                // Zero-penalty burst coalescing: 0.00ms on c1 (open_conns<=1 & inflight_tok==0); packs c2..c8 bursts!
                uint32_t oc = open_conns.load(std::memory_order_acquire);
                uint32_t target_bat = std::min((uint32_t)free_slots.size(), std::max(oc, 1u));
                if (pending.size() < free_slots.size() &&
                    (inflight_tok.load(std::memory_order_acquire) > 0u || (active.empty() && pending.size() < target_bat))) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                        inflight_tok.load(std::memory_order_acquire) > 0u ? 30 : 4);
                    while (!stop_flag.load() && pending.size() < free_slots.size()) {
                        uint32_t itok = inflight_tok.load(std::memory_order_acquire);
                        uint32_t cur_oc = open_conns.load(std::memory_order_acquire);
                        uint32_t cur_tgt = std::min((uint32_t)free_slots.size(), std::max(cur_oc, 1u));
                        if (itok == 0u && pending.size() >= cur_tgt) break;
                        if (pend_cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
                    }
                }
                if (stop_flag.load()) return;
                while (!pending.empty() && to_admit.size() < free_slots.size()) {
                    auto req = pending.front();
                    if (req->cancelled.load(std::memory_order_relaxed)) {
                        pending.pop_front();
                        continue;
                    }
                    uint32_t plen = (uint32_t)req->prompt_ids.size();
                    uint32_t span = (plen > 0 && plen < eng->max_ctx()) ? req_kv_span(plen, req->max_tokens) : 1u;
                    // Check if enough contiguous elastic KV blocks exist before admitting!
                    int blk = alloc_blocks(span);
                    if (blk < 0) break;
                    free_blocks((uint32_t)blk, span); // reserved right below when assigning slot
                    pending.pop_front();
                    to_admit.push_back(std::move(req));
                    if (to_admit.size() >= free_slots.size()) break;
                }
            }
            if (to_admit.empty()) break;

            struct AdmittedReq {
                std::shared_ptr<GenRequest> req;
                uint32_t kv_blk = 0;
                uint32_t kv_span = 1;
                int32_t  pref_sid = -1;
            };
            std::vector<AdmittedReq> bat_reqs;
            std::vector<AdmittedReq> single_reqs;
            std::vector<std::shared_ptr<GenRequest>> deferred_reqs;
            uint32_t bat_toks = 0u;
            for (auto& req : to_admit) {
                uint32_t plen = (uint32_t)req->prompt_ids.size();
                if (plen == 0 || plen >= eng->max_ctx()) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = plen;
                    req->push_event(done);
                    continue;
                }
                uint32_t span = req_kv_span(plen, req->max_tokens);
                int blk = -1;
                int32_t pref_sid = -1;
                // Move 37 R7: Zero-Copy Live-Slot Sub-Prefix Affinity — reuse the exact (sid, kv_blk) of a recently
                // finished slot whose KV already holds a long common prefix (>=256 tok) with this prompt (0.00ms DMA!)
                if (plen >= 256u) {
                    uint32_t cand_sid = 0, cand_blk = 0;
                    if (eng->find_reusable_free_slot(req->prompt_ids, free_slots, span, cand_sid, cand_blk)) {
                        if (try_alloc_blocks_at(cand_blk, span)) {
                            blk = (int)cand_blk;
                            pref_sid = (int32_t)cand_sid;
                        }
                    }
                }
                if (blk < 0) blk = alloc_blocks(span);
                if (blk < 0) {
                    deferred_reqs.push_back(std::move(req));
                    continue;
                }
                bool allow_ex = (req->sp.temperature <= 0.0f && req->sp.rep_penalty == 1.0f);
                if (plen <= 256u && bat_reqs.size() < max_slots && !eng->has_exact_prefix_hit(req->prompt_ids, allow_ex)) {
                    bat_reqs.push_back(AdmittedReq{std::move(req), (uint32_t)blk, span, -1});
                    bat_toks += plen;
                } else {
                    single_reqs.push_back(AdmittedReq{std::move(req), (uint32_t)blk, span, pref_sid});
                }
            }
            if (!deferred_reqs.empty()) {
                std::lock_guard<std::mutex> lk(pend_mu);
                for (auto it = deferred_reqs.rbegin(); it != deferred_reqs.rend(); ++it) {
                    pending.push_front(std::move(*it));
                }
            }
            if (bat_reqs.size() == 1u) {
                single_reqs.insert(single_reqs.begin(), std::move(bat_reqs[0]));
                bat_reqs.clear();
            }

            if (bat_reqs.size() >= 2u) {
                std::vector<uint32_t> sids(bat_reqs.size());
                std::vector<ActiveSlot*> as_ptrs(bat_reqs.size());
                std::vector<const std::vector<int32_t>*> p_ptrs(bat_reqs.size());
                for (size_t i = 0; i < bat_reqs.size(); ++i) {
                    uint32_t sid = free_slots.back();
                    free_slots.pop_back();
                    eng->invalidate_overlapping_live_kv(sid, bat_reqs[i].kv_blk, bat_reqs[i].kv_span);
                    sids[i] = sid;
                    WorkerSlot ws;
                    ws.req = bat_reqs[i].req;
                    ws.prompt_tokens = (uint32_t)bat_reqs[i].req->prompt_ids.size();
                    ws.cached_tokens = 0;
                    ws.gen_tokens = 0;
                    ws.eng_slot.slot = sid;
                    ws.eng_slot.kv_blk = bat_reqs[i].kv_blk;
                    ws.eng_slot.kv_span = bat_reqs[i].kv_span;
                    ws.eng_slot.sp = bat_reqs[i].req->sp;
                    ws.eng_slot.rng.seed(bat_reqs[i].req->sp.seed);
                    ws.eng_slot.history = bat_reqs[i].req->prompt_ids;
                    ws.eng_slot.max_new_tokens = bat_reqs[i].req->max_tokens;
                    auto ins = active.emplace(sid, std::move(ws));
                    as_ptrs[i] = &ins.first->second.eng_slot;
                    p_ptrs[i] = &bat_reqs[i].req->prompt_ids;
                }
                std::vector<bool> done_flags(bat_reqs.size(), false);
                bool ok = eng->prefill_batch_cached(as_ptrs, p_ptrs, use_dflash,
                    [&](size_t idx, int32_t first_tok, int cached_toks, double /*pf_ms*/) {
                        auto it = active.find(sids[idx]);
                        if (it != active.end()) {
                            it->second.cached_tokens = (uint32_t)cached_toks;
                            done_flags[idx] = handle_tokens(it->second, &first_tok, 1);
                        }
                    });
                for (size_t i = 0; i < bat_reqs.size(); ++i) {
                    if (!ok || done_flags[i]) {
                        if (!ok) {
                            auto it = active.find(sids[i]);
                            if (it != active.end()) {
                                StreamEvent done;
                                done.type = StreamEvent::DONE;
                                done.prompt_tokens = it->second.prompt_tokens;
                                it->second.req->push_event(done);
                            }
                        }
                        release_slot_id(sids[i]);
                    }
                }
            }

            for (auto& ar : single_reqs) {
                auto& req = ar.req;
                uint32_t sid = 0;
                if (ar.pref_sid >= 0) {
                    auto fit = std::find(free_slots.begin(), free_slots.end(), (uint32_t)ar.pref_sid);
                    if (fit != free_slots.end()) {
                        sid = *fit;
                        free_slots.erase(fit);
                    } else {
                        sid = free_slots.back();
                        free_slots.pop_back();
                    }
                } else {
                    sid = free_slots.back();
                    free_slots.pop_back();
                }
                eng->invalidate_overlapping_live_kv(sid, ar.kv_blk, ar.kv_span);
                WorkerSlot ws;
                ws.req = req;
                ws.prompt_tokens = (uint32_t)req->prompt_ids.size();
                ws.cached_tokens = 0;
                ws.gen_tokens = 0;
                ws.eng_slot.slot = sid;
                ws.eng_slot.kv_blk = ar.kv_blk;
                ws.eng_slot.kv_span = ar.kv_span;
                ws.eng_slot.sp = req->sp;
                ws.eng_slot.rng.seed(req->sp.seed);
                ws.eng_slot.history = req->prompt_ids;
                ws.eng_slot.max_new_tokens = req->max_tokens;

                bool finished_on_prefill = false;
                bool ok = eng->prefill_slot(ws.eng_slot, req->prompt_ids, use_dflash,
                    [&](const int32_t* toks, int n_toks, int cached_toks, double /*pf_ms*/) {
                        ws.cached_tokens = (uint32_t)cached_toks;
                        finished_on_prefill = handle_tokens(ws, toks, n_toks);
                    }, &req->cancelled);
                if (!ok || finished_on_prefill) {
                    if (!ok) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = ws.prompt_tokens;
                        req->push_event(done);
                    }
                    free_blocks(ws.eng_slot.kv_blk, ws.eng_slot.kv_span);
                    free_slots.push_back(sid);
                } else {
                    active.emplace(sid, std::move(ws));
                }
            }
            if (!deferred_reqs.empty()) break;
        }
    }

    void run() {
        mm_set_qos_interactive();
        std::vector<int32_t> em1;
        em1.reserve(128);
        std::vector<ActiveSlot*> batch_ptrs;
        std::vector<uint32_t> batch_sids;
        std::vector<std::vector<int32_t>> batch_em;

        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) release_slot_id(sid);
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                WorkerSlot& ws = it->second;
                eng->step_decode_single(ws.eng_slot, use_dflash, em1);
                sync_stats();
                bool done_now = handle_tokens(ws, em1.data(), (int)em1.size());
                // Flush deferred long-prompt prefix snapshot AFTER first visible tokens are streamed!
                eng->flush_deferred_prefix_save(ws.eng_slot);
                if (done_now) {
                    release_slot_id(sid);
                }
            } else {
                batch_ptrs.clear();
                batch_sids.clear();
                for (auto& kv : active) {
                    eng->flush_deferred_prefix_save(kv.second.eng_slot);
                    batch_sids.push_back(kv.first);
                    batch_ptrs.push_back(&kv.second.eng_slot);
                }
                eng->step_decode_batch(batch_ptrs, use_dflash, batch_em);
                sync_stats();
                for (size_t i = 0; i < batch_sids.size(); ++i) {
                    uint32_t sid = batch_sids[i];
                    auto it = active.find(sid);
                    if (it == active.end()) continue;
                    if (handle_tokens(it->second, batch_em[i].data(), (int)batch_em[i].size())) {
                        release_slot_id(sid);
                    }
                }
            }
        }
    }
};

// ============================================================================
// High-Performance HTTP/1.1 Keep-Alive + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    GlimmerEngine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerPool* tok_client = nullptr;
    std::string model_name = "muse-glimmer-1.5-30b-metal";
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    static constexpr size_t MAX_HTTP_BODY_BYTES = 256ull * 1024ull * 1024ull;
    std::vector<char> tmp(65536);
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
        if (r <= 0) return false;
        buf.append(tmp.data(), (size_t)r);
        if (buf.size() > 64 * 1024 * 1024) return false;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return false;
                buf.append(tmp.data(), (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                    if (r <= 0) return false;
                    buf.append(tmp.data(), (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            if (req.body.size() + csz > MAX_HTTP_BODY_BYTES) return false;
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
                if (r <= 0) return false;
                buf.append(tmp.data(), (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > MAX_HTTP_BODY_BYTES) return false;
        if (buf.capacity() < content_length + 64) buf.reserve(content_length + 64);
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp.data(), tmp.size(), 0);
            if (r <= 0) return false;
            buf.append(tmp.data(), (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc, bool include_status) {
    uint64_t cyc  = sc->worker->st_cycles.load(std::memory_order_relaxed);
    uint64_t prop = sc->worker->st_proposed.load(std::memory_order_relaxed);
    uint64_t acc  = sc->worker->st_accepted.load(std::memory_order_relaxed);
    uint64_t emit = sc->worker->st_emitted.load(std::memory_order_relaxed);
    double mean_em = cyc ? ((double)emit / (double)cyc) : 0.0;
    double acc_pct = prop ? (100.0 * (double)acc / (double)prop) : 0.0;
    char buf[768];
    if (include_status) {
        snprintf(buf, sizeof(buf),
            "{\"status\":\"ok\",\"engine\":\"muse-glimmer-1.5-metal\",\"device\":\"%s\",\"slots\":%u,\"max_ctx\":%u,\"kv_pool_tokens\":%u,"
            "\"dflash2\":{\"enabled\":%s,\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            json_escape(sc->eng->device_name()).c_str(), sc->worker->max_slots, sc->eng->max_ctx(), sc->eng->global_kv_cap(),
            sc->worker->use_dflash ? "true" : "false",
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    } else {
        snprintf(buf, sizeof(buf),
            "{\"engine\":\"muse-glimmer-1.5-metal\",\"device\":\"%s\",\"slots\":%u,\"max_ctx\":%u,\"kv_pool_tokens\":%u,"
            "\"dflash2\":{\"enabled\":%s,\"cycles\":%llu,\"proposed\":%llu,\"accepted\":%llu,\"emitted\":%llu,"
            "\"mean_emit\":%.3f,\"accept_pct\":%.2f}}",
            json_escape(sc->eng->device_name()).c_str(), sc->worker->max_slots, sc->eng->max_ctx(), sc->eng->global_kv_cap(),
            sc->worker->use_dflash ? "true" : "false",
            (unsigned long long)cyc, (unsigned long long)prop,
            (unsigned long long)acc, (unsigned long long)emit,
            mean_em, acc_pct);
    }
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[768];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":["
        "{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"muse-glimmer-1.5-metal\",\"max_model_len\":%u},"
        "{\"id\":\"meta-models/Muse-Glimmer-1.5-30B\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"muse-glimmer-1.5-metal\",\"max_model_len\":%u}"
        "]}",
        json_escape(sc->model_name).c_str(), now, sc->eng->max_ctx(), now, sc->eng->max_ctx());
    return std::string(buf);
}

static bool validate_and_clamp_prompt(int fd, ServerCtx* sc, ParsedPrompt& pp, bool keep_alive) {
    uint32_t mctx = sc->eng->max_ctx();
    if (pp.ids.size() >= mctx) {
        char err[256];
        snprintf(err, sizeof(err),
            "{\"error\":{\"message\":\"Prompt length (%zu tokens) exceeds maximum context length (%u tokens)\",\"type\":\"invalid_request_error\"}}",
            pp.ids.size(), mctx);
        send_http_json(fd, 400, "Bad Request", err, keep_alive);
        return false;
    }
    uint32_t avail_out = mctx - (uint32_t)pp.ids.size();
    if ((uint32_t)pp.max_tokens > avail_out) {
        pp.max_tokens = (int)avail_out;
    }
    return true;
}

static constexpr int SSE_KEEPALIVE_MS = 10000;

struct TokGuard {
    std::atomic<uint32_t>& cnt;
    explicit TokGuard(std::atomic<uint32_t>& c) : cnt(c) { cnt.fetch_add(1u, std::memory_order_acq_rel); }
    ~TokGuard() { cnt.fetch_sub(1u, std::memory_order_acq_rel); }
};

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "openai"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (!validate_and_clamp_prompt(fd, sc, pp, req.keep_alive)) return true;

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->sp = pp.sp;
    greq->start_in_content = pp.start_in_content;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("chatcmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);

    GlimmerChannelState cs(greq->start_in_content);
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, SSE_KEEPALIVE_MS)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = cs.is_reasoning_now();
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    std::string esc = json_escape(cur_delta);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(cur_is_reason ? "\"reasoning_content\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    if (!cur_delta.empty() && is_r != cur_is_reason) flush_delta();
                    cur_is_reason = is_r;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    cs.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string sse_tail;
                cs.flush_all([&](const std::string& tail, bool is_r) {
                    sse_tail.append("data: {\"id\":\"").append(req_id)
                        .append("\",\"object\":\"chat.completion.chunk\",\"created\":").append(std::to_string(created))
                        .append(",\"model\":\"").append(esc_model)
                        .append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) { sse_tail.append("\"role\":\"assistant\","); first_delta = false; }
                    sse_tail.append(is_r ? "\"reasoning_content\":\"" : "\"content\":\"")
                        .append(json_escape(tail)).append("\"},\"finish_reason\":null}]}\n\n");
                });
                if (!sse_tail.empty() && !send_chunk(fd, sse_tail)) return false;
                break;
            }
        }
        if (!cs.completed_tool_blocks.empty()) {
            std::vector<ParsedToolCall> parsed_calls;
            for (const auto& blk : cs.completed_tool_blocks) {
                parse_atem_invokes(blk, parsed_calls);
            }
            if (!parsed_calls.empty()) {
                finish_reason = "tool_calls";
                std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + esc_model +
                    "\",\"choices\":[{\"index\":0,\"delta\":{";
                if (first_delta) { tc_chunk.append("\"role\":\"assistant\","); first_delta = false; }
                tc_chunk.append("\"tool_calls\":").append(format_atem_tool_calls_json(parsed_calls, true))
                        .append("},\"finish_reason\":null}]}\n\n");
                if (!send_chunk(fd, tc_chunk)) return false;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                cs.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            cs.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::vector<ParsedToolCall> parsed_calls;
    for (const auto& blk : cs.completed_tool_blocks) {
        parse_atem_invokes(blk, parsed_calls);
    }
    strip_atem_blocks(content_acc, parsed_calls);
    if (!parsed_calls.empty()) finish_reason = "tool_calls";
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!parsed_calls.empty()) {
        body.append(",\"tool_calls\":").append(format_atem_tool_calls_json(parsed_calls, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "completions"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (!validate_and_clamp_prompt(fd, sc, pp, req.keep_alive)) return true;

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->sp = pp.sp;
    greq->start_in_content = true;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("cmpl-", 20);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, SSE_KEEPALIVE_MS)) {
                if (!send_chunk(fd, ": keepalive\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    if (ev.toks[i] >= TOK_SPECIAL_MIN) continue;
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string sse = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) + "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, sse)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                if (ev.toks[i] >= TOK_SPECIAL_MIN) continue;
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (text_acc.size() >= st.size() &&
                            text_acc.compare(text_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 320);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"text\":\"").append(json_escape(text_acc))
        .append("\",\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    { TokGuard tg(sc->worker->inflight_tok); pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic"); }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (!validate_and_clamp_prompt(fd, sc, pp, req.keep_alive)) return true;

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    greq->max_tokens = pp.max_tokens;
    greq->sp = pp.sp;
    greq->start_in_content = pp.start_in_content;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string msg_id = gen_hex_id("msg_", 20);
    std::string esc_model = json_escape(pp.req_model.empty() ? sc->model_name : pp.req_model);
    GlimmerChannelState cs(greq->start_in_content);
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[],\"usage\":{\"input_tokens\":" + std::to_string((uint32_t)greq->prompt_ids.size()) +
            ",\"output_tokens\":0}}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1;
        std::string content_tail;
        StreamEvent ev;
        while (true) {
            if (!greq->pop_event_for(ev, SSE_KEEPALIVE_MS)) {
                if (!send_chunk(fd, "event: ping\ndata: {\"type\":\"ping\"}\n\n")) { greq->cancelled.store(true); return false; }
                continue;
            }
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = cs.is_reasoning_now() ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                auto on_text = [&](const std::string& d, bool is_r) {
                    if (hit_stop || d.empty()) return;
                    int bt = is_r ? 0 : 1;
                    if (!cur_delta.empty() && bt != delta_btype) flush_delta();
                    delta_btype = bt;
                    cur_delta.append(d);
                    if (!is_r && !greq->stop_strings.empty()) {
                        content_tail.append(d);
                        if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                        for (const auto& st : greq->stop_strings) {
                            if (content_tail.size() >= st.size() &&
                                content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                };
                for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                    cs.push_token(ev.toks[i], sc->detok, on_text);
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                std::string sse_tail;
                cs.flush_all([&](const std::string& tail, bool is_r) {
                    int bt = is_r ? 0 : 1;
                    if (bt != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_tail.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                    .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx; cur_btype = bt;
                        const char* bts = (cur_btype == 0) ? "thinking" : "text";
                        sse_tail.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                .append(std::to_string(blk_idx))
                                .append(",\"content_block\":{\"type\":\"").append(bts).append("\",\"")
                                .append(bts).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_tail.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                            .append(std::to_string(blk_idx))
                            .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                            .append(dk).append("\":\"").append(json_escape(tail)).append("\"}}\n\n");
                });
                if (!sse_tail.empty() && !send_chunk(fd, sse_tail)) return false;
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\"},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            auto on_text = [&](const std::string& d, bool is_r) {
                if (hit_stop || d.empty()) return;
                if (is_r) {
                    reasoning_acc.append(d);
                } else {
                    content_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (content_acc.size() >= st.size() &&
                            content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                }
            };
            for (int i = 0; i < ev.n_toks && !hit_stop; ++i) {
                cs.push_token(ev.toks[i], sc->detok, on_text);
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            cs.flush_all([&](const std::string& tail, bool is_r) {
                (is_r ? reasoning_acc : content_acc).append(tail);
            });
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    TokGuard conn_guard(sc->worker->open_conns);
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        bool ok = false;
        if (req.method == "GET" && req.path == "/health") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, true), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/stats") {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc, false), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::string model_dir  = getenv("GLIMMER_MODEL_DIR")  ? getenv("GLIMMER_MODEL_DIR")  : (getenv("MODEL_DIR") ? getenv("MODEL_DIR") : "");
    std::string dflash_dir = getenv("GLIMMER_DFLASH_DIR") ? getenv("GLIMMER_DFLASH_DIR") : (getenv("DRAFT_DIR") ? getenv("DRAFT_DIR") : "");
    std::string model_name = getenv("GLIMMER_MODEL_NAME") ? getenv("GLIMMER_MODEL_NAME") : "muse-glimmer-1.5-30b-metal";
    std::string host       = getenv("GLIMMER_HOST")       ? getenv("GLIMMER_HOST")       : (getenv("HOST") ? getenv("HOST") : "0.0.0.0");
    int port               = getenv("GLIMMER_PORT")       ? atoi(getenv("GLIMMER_PORT")) : (getenv("PORT") ? atoi(getenv("PORT")) : 8128);
    uint32_t max_ctx       = getenv("GLIMMER_MAX_CTX")    ? (uint32_t)atoi(getenv("GLIMMER_MAX_CTX")) : (getenv("MAX_CTX") ? (uint32_t)atoi(getenv("MAX_CTX")) : GlimmerEngine::MAX_NATIVE_CTX);
    uint32_t slots         = getenv("GLIMMER_SLOTS")      ? (uint32_t)atoi(getenv("GLIMMER_SLOTS"))   : 0u; // 0 = auto (16 Ultra, 8 Max)
    bool use_dflash        = getenv("GLIMMER_DISABLE_DFLASH") ? (atoi(getenv("GLIMMER_DISABLE_DFLASH")) == 0) : true;
    std::string shader_path;
    std::string repo_dir = ".";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--dflash-dir" || a == "--draft-dir") dflash_dir = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--no-dflash") use_dflash = false;
        else if (a == "--shader" || a == "--metallib") shader_path = next();
        else if (a == "--repo-dir") repo_dir = next();
    }

    if (shader_path.empty()) {
        std::string cand_lib = repo_dir + "/build/muse_glimmer.metallib";
        std::string cand_src = repo_dir + "/metal/kernels_glimmer15.metal";
        struct stat st_lib{}, st_src{};
        bool has_lib = (::stat(cand_lib.c_str(), &st_lib) == 0);
        bool has_src = (::stat(cand_src.c_str(), &st_src) == 0);
        // Zero-Xcode freshness guard: prefer runtime Metal 4.1 .metal if newer than .metallib!
        shader_path = (has_lib && (!has_src || st_lib.st_mtime >= st_src.st_mtime)) ? cand_lib : cand_src;
    }

    std::string eff_df = (use_dflash && dir_exists(dflash_dir)) ? dflash_dir : "";
    auto t0 = std::chrono::steady_clock::now();

    BpeDetokenizer detok;
    TokenizerPool tok_client;
    std::atomic<bool> detok_ok{false}, tok_ok{false};
    std::string py_bin = getenv("GLIMMER_PYTHON") ? getenv("GLIMMER_PYTHON") : (repo_dir + "/.venv/bin/python");
    if (access(py_bin.c_str(), X_OK) != 0) py_bin = "/usr/bin/python3";
    std::string helper_py = repo_dir + "/tokenizer_helper.py";

    std::thread detok_thr([&]() { detok_ok.store(detok.load(model_dir + "/tokenizer.json", GlimmerConfig::VOCAB_SIZE)); });
    std::thread tok_thr([&]() { tok_ok.store(tok_client.start(py_bin, helper_py, model_dir)); });

    GlimmerEngine eng;
    bool eng_ok = eng.init(shader_path, model_dir, eff_df, max_ctx);
    detok_thr.join();
    tok_thr.join();

    if (!eng_ok) {
        fprintf(stderr, "[muse-glimmer-http] FATAL: engine init failed\n");
        tok_client.stop();
        return 1;
    }
    if (!detok_ok.load() || !tok_ok.load()) {
        fprintf(stderr, "[muse-glimmer-http] FATAL: tokenizer init failed (detok=%d, helper=%d, model_dir=%s)\n",
                (int)detok_ok.load(), (int)tok_ok.load(), model_dir.c_str());
        return 1;
    }

    if (slots == 0u) slots = eng.is_ultra() ? (uint32_t)GlimmerEngine::MAX_SLOTS : 16u;
    NativeEngineWorker worker;
    worker.start(&eng, slots, use_dflash);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.model_name = model_name;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 512) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[muse-glimmer-http] Ready on http://%s:%d in %.2fs (slots=%u, max_ctx=%u, kv_pool=%u, dflash2=%d, ultra=%d)\n",
            host.c_str(), port, ready_s, worker.max_slots, eng.max_ctx(), eng.global_kv_cap(),
            worker.use_dflash ? 1 : 0, eng.is_ultra() ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    tok_client.stop();
    return 0;
}
