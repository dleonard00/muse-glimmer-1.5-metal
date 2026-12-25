#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "bpe_detok.hpp"
#include "engine.hpp"

using namespace glimmer15;

static std::vector<int32_t> parse_id_list(const std::string& path) {
    std::vector<int32_t> out;
    std::ifstream ifs(path);
    int32_t v;
    while (ifs >> v) out.push_back(v);
    return out;
}

int main(int argc, char** argv) {
    const char* home_env = std::getenv("HOME");
    std::string metal_path = "metal/kernels_glimmer15.metal";
    std::string model_dir = std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : (std::string(home_env ? home_env : ".") + "/models/meta-models/Muse-Glimmer-1.5-30B");
    std::string dflash_dir = "";
    std::string mode = "golden";
    std::string ids_file = "";
    int max_tokens = 64;
    uint32_t max_ctx = GlimmerEngine::MAX_NATIVE_CTX;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--metal" && i + 1 < argc) metal_path = argv[++i];
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = (uint32_t)std::atoi(argv[++i]);
    }

    BpeDetokenizer detok;
    detok.load(model_dir + "/tokenizer.json");

    GlimmerEngine eng;
    if (!eng.init(metal_path, model_dir, dflash_dir, max_ctx)) {
        fprintf(stderr, "Init failed\n");
        return 1;
    }

    std::vector<int32_t> prompt_ids;
    if (!ids_file.empty()) {
        prompt_ids = parse_id_list(ids_file);
    } else {
        prompt_ids = {200000, 200022, 15651, 200023, 4662, 583, 315, 3224};
    }

    if (mode == "golden") {
        std::vector<float> emb8, l08, logits;
        if (!eng.run_golden_diag(prompt_ids, emb8, l08, logits)) {
            fprintf(stderr, "Golden diag failed\n");
            return 1;
        }
        printf("emb_last[:4] = [%.8f, %.8f, %.8f, %.8f]\n", emb8[0], emb8[1], emb8[2], emb8[3]);
        printf("l0_last[:4]  = [%.8f, %.8f, %.8f, %.8f]\n", l08[0], l08[1], l08[2], l08[3]);
        std::vector<uint32_t> idx(logits.size());
        std::iota(idx.begin(), idx.end(), 0u);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        printf("Top-5:\n");
        for (int k = 0; k < 5; ++k) {
            uint32_t id = idx[k];
            printf("  #%d id=%u logit=%.6f tok=%s\n", k + 1, id, logits[id],
                   detok.id_to_bytes[id].c_str());
        }
        SamplingParams sp{};
        auto st_ar = eng.generate_single(prompt_ids, max_tokens, sp, false, 0);
        printf("AR (%d tok, pf=%.1fms %.1f tok/s, dec=%.1fms %.2f tok/s):\n  ids:",
               st_ar.gen_tokens, st_ar.prefill_ms,
               st_ar.prompt_tokens / (st_ar.prefill_ms / 1000.0),
               st_ar.decode_ms,
               std::max(0, st_ar.gen_tokens - 1) / std::max(1e-6, st_ar.decode_ms / 1000.0));
        for (int i = 0; i < std::min(20, (int)st_ar.tokens.size()); ++i) printf(" %d", st_ar.tokens[i]);
        printf("\n  text: ");
        for (auto t : st_ar.tokens) printf("%s", detok.id_to_bytes[(size_t)t].c_str());
        printf("\n");

        if (eng.has_dflash()) {
            auto st_df = eng.generate_single(prompt_ids, max_tokens, sp, true, 0);
            int match = 0;
            size_t mn = std::min(st_ar.tokens.size(), st_df.tokens.size());
            while (match < (int)mn && st_ar.tokens[match] == st_df.tokens[match]) ++match;
            double alpha = (st_df.spec_steps > 0) ? (double)st_df.spec_accepted / st_df.spec_steps : 0.0;
            printf("DFlash-2 (%d tok, pf=%.1fms, dec=%.1fms %.2f tok/s, steps=%d, alpha=%.2f, draft=%.2fms/st, ver=%.2fms/st, AR_MATCH=%d/%zu):\n",
                   st_df.gen_tokens, st_df.prefill_ms, st_df.decode_ms,
                   std::max(0, st_df.gen_tokens - 1) / std::max(1e-6, st_df.decode_ms / 1000.0),
                   st_df.spec_steps, alpha,
                   st_df.spec_steps ? st_df.draft_ms / st_df.spec_steps : 0.0,
                   st_df.spec_steps ? st_df.verify_ms / st_df.spec_steps : 0.0,
                   match, mn);
        }
    } else if (mode == "parity") {
        std::ifstream ifs(ids_file);
        std::string line;
        SamplingParams sp{};
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string name; iss >> name;
            std::vector<int32_t> pids; int32_t v;
            while (iss >> v) pids.push_back(v);
            auto st_ar = eng.generate_single(pids, max_tokens, sp, false, 0);
            auto st_df = eng.generate_single(pids, max_tokens, sp, true, 0);
            int match = 0;
            size_t mn = std::min(st_ar.tokens.size(), st_df.tokens.size());
            while (match < (int)mn && st_ar.tokens[match] == st_df.tokens[match]) ++match;
            printf("PARITY %s match=%d/%zu", name.c_str(), match, mn);
            if (match < (int)mn) {
                printf(" first_diff_idx=%d ar=%d(%s) df=%d(%s)", match,
                       st_ar.tokens[match], detok.id_to_bytes[(size_t)st_ar.tokens[match]].c_str(),
                       st_df.tokens[match], detok.id_to_bytes[(size_t)st_df.tokens[match]].c_str());
            }
            printf("\n");
            fflush(stdout);
            break; // check first prompt (code_lru) in detail!
        }
    } else if (mode == "profile") {
        eng.profile_stages();
    } else if (mode == "profile_ultra") {
        eng.profile_ultra();
    } else if (mode == "bench") {
        // Multi-prompt file: each line is "name id0 id1 id2 ..."
        std::ifstream ifs(ids_file);
        std::string line;
        SamplingParams sp{};
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string name;
            iss >> name;
            std::vector<int32_t> pids;
            int32_t v;
            while (iss >> v) pids.push_back(v);
            if (pids.empty()) continue;
            bool use_df = eng.has_dflash();
            auto st = eng.generate_single(pids, max_tokens, sp, use_df, 0);
            double pf_tps = st.prompt_tokens / std::max(1e-6, st.prefill_ms / 1000.0);
            double dec_tps = std::max(0, st.gen_tokens - 1) / std::max(1e-6, st.decode_ms / 1000.0);
            double alpha = (st.spec_steps > 0) ? (double)st.spec_accepted / st.spec_steps : 0.0;
            printf("BENCH %s p_tok=%d g_tok=%d pf_tps=%.1f dec_tps=%.2f alpha=%.2f draft_ms=%.2f ver_ms=%.2f first16=",
                   name.c_str(), st.prompt_tokens, st.gen_tokens, pf_tps, dec_tps, alpha,
                   st.spec_steps ? st.draft_ms / st.spec_steps : 0.0,
                   st.spec_steps ? st.verify_ms / st.spec_steps : 0.0);
            for (int i = 0; i < std::min(16, (int)st.tokens.size()); ++i)
                printf("%d%s", st.tokens[i], (i + 1 < std::min(16, (int)st.tokens.size())) ? "," : "");
            printf("\n");
            fflush(stdout);
        }
    }
    return 0;
}
