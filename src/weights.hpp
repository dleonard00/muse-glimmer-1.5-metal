#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "arena.hpp"
#include "metal_bridge.h"
#include "safetensors.hpp"

namespace glimmer15 {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

struct GlimmerConfig {
    static constexpr uint32_t NUM_LAYERS      = 52;
    static constexpr uint32_t H               = 6656;
    static constexpr uint32_t INTER           = 19968;
    static constexpr uint32_t VOCAB_SIZE      = 202048;

    static constexpr uint32_t HQ              = 32;
    static constexpr uint32_t HK              = 2;
    static constexpr uint32_t HD              = 128;
    static constexpr uint32_t Q_DIM           = 4096;  // 32 * 128
    static constexpr uint32_t KV_DIM          = 256;   // 2 * 128
    static constexpr uint32_t QKVG_DIM        = 8704;  // Q(4096) + K(256) + V(256) + Gate(4096)

    static constexpr uint32_t SWA_WINDOW      = 2048;
    static constexpr uint32_t SWA_CAP         = 4096;  // power-of-2 ring buffer

    static constexpr float    RMS_EPS         = 1e-5f;
    static constexpr float    POST_NORM_EPS   = 1e-8f;
    static constexpr float    QK_SCALE        = 3.87f;
    static constexpr float    ATTN_SCALE      = 0.08838834764831845f; // 1 / sqrt(128)
    static constexpr float    ROPE_THETA      = 500000.0f;
    static constexpr float    OUTPUT_MULT     = 0.19611613513818404f; // 1 / sqrt(26)
    static constexpr float    LOGIT_SOFTCAP   = 20.0f;

    static constexpr uint32_t BOS_TOKEN       = 200000;
    static constexpr uint32_t EOS_EOT_0       = 200001; // <|end_of_text|>
    static constexpr uint32_t EOS_EOT_1       = 200008; // <|eot|>
    static constexpr uint32_t EOM_TOKEN       = 200007; // <|eom|>
    static constexpr uint32_t PAD_TOKEN       = 200018;
    static constexpr uint32_t START_TOKEN     = 200022; // <|start|>
    static constexpr uint32_t MSG_TOKEN       = 200023; // <|message|>

    // DFlash-2 Companion Assistant (meta-models/Muse-Glimmer-1.5-30B-assistant)
    static constexpr uint32_t DF_LAYERS       = 5;
    static constexpr uint32_t DF_BLOCK        = 16;
    static constexpr uint32_t DF_Q_HEADS      = 32;
    static constexpr uint32_t DF_KV_HEADS     = 8;
    static constexpr uint32_t DF_HEAD_DIM     = 128;
    static constexpr uint32_t DF_Q_DIM        = 4096;
    static constexpr uint32_t DF_KV_DIM       = 1024;
    static constexpr uint32_t DF_INTER        = 19968;
    static constexpr uint32_t DF_WINDOW       = 2048;
    static constexpr uint32_t DF_KV_CAP       = 2560;
    static constexpr uint32_t DF_CONV_GROUP   = 16;
    static constexpr uint32_t DF_CONV_GROUPS  = 416;   // 6656 / 16
    static constexpr uint32_t DF_CONV_PROJ    = 1664;  // 2 * 2 * 416
    static constexpr uint32_t DF_SEL_RANK     = 256;
    static constexpr uint32_t DF_SEL_TOPK     = 16;
    static constexpr uint32_t DF_MASK_TOKEN   = 201818;
    static constexpr int      DF_TAPS[5]      = {1, 13, 25, 37, 49};

    static constexpr bool is_full_attn(int l) { return (l % 4) == 3; }
    static constexpr bool is_sliding(int l)   { return (l % 4) != 3; }
};

struct Q4Linear {
    Slice w; // [N, K/2] uint8 (de-interleaved per 32-group: byte j has lo=q[j]+8, hi=q[j+16]+8)
    Slice s; // [N, K/32] half
    uint32_t N = 0, K = 0;
};

struct LayerWeights {
    bool is_full = false;
    Slice input_norm_f32;     // [6656] FP32 (pre-shifted 1.0 + weight!)
    Slice post_attn_norm_f32; // [6656] FP32 (pre-shifted 1.0 + weight!)
    Slice pre_ffn_norm_f32;   // [6656] FP32 (pre-shifted 1.0 + weight!)
    Slice post_ffn_norm_f32;  // [6656] FP32 (pre-shifted 1.0 + weight!)

    Slice qkvg_proj;          // [8704, 6656] BF16: Q(4096) + K(256) + V(256) + Gate(4096)
    Slice o_proj;             // [6656, 4096] BF16

    Slice gate_up_proj;       // [39936, 6656] BF16: gate(19968) + up(19968)
    Slice gate_proj;          // sub-slice [19968, 6656] BF16
    Slice up_proj;            // sub-slice [19968, 6656] BF16
    Slice down_proj;          // [6656, 19968] BF16
};

struct DFlash2LayerWeights {
    Slice input_norm;      // [6656] BF16 (1-centered)
    Slice post_norm;       // [6656] BF16
    Slice attn_conv_base;  // [2, 2, 6656] BF16
    Slice attn_conv_proj;  // [1664, 6656] BF16 (kept full BF16 for exact dynamic conv quality!)
    Slice mlp_conv_base;   // [2, 2, 6656] BF16
    Slice mlp_conv_proj;   // [1664, 6656] BF16 (kept full BF16 for exact dynamic conv quality!)
    Slice q_norm;          // [128] BF16
    Slice k_norm;          // [128] BF16

    // BF16 weights (used when df_use_q4 == false)
    Slice q_proj_bf16, k_proj_bf16, v_proj_bf16, o_proj_bf16;
    Slice gate_proj_bf16, up_proj_bf16, down_proj_bf16;

    // Q4_0 weights (used when df_use_q4 == true)
    Q4Linear q_proj, k_proj, v_proj, o_proj;
    Q4Linear gate_proj, up_proj, down_proj;
    // Zero-copy concatenated QKV & GateUp Q4_0 views
    Q4Linear qkv_proj;     // [6144, 6656]
    Q4Linear gate_up_proj; // [39936, 6656]
};

struct DFlash2Weights {
    bool loaded = false;
    bool use_q4 = true;
    Slice fc_bf16;         // [6656, 33280] BF16 (when !use_q4)
    Q4Linear fc_w;         // [6656, 33280] Q4_0 (when use_q4)
    Slice hidden_norm;     // [6656] BF16
    Slice final_norm;      // [6656] BF16
    Slice sel_hidden_proj; // [256, 6656] BF16
    Slice sel_pred_cb;     // [202048, 256] BF16
    Slice sel_succ_cb;     // [202048, 256] BF16
    DFlash2LayerWeights layers[GlimmerConfig::DF_LAYERS];
    Q4Linear lm_head_q4;   // [202048, 6656] Q4_0 draft-only copy (target lm_head stays untouched BF16!)
};

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// Symmetric per-32-group de-interleaved Q4_0 quantization (used ONLY for draft model weights!)
// Move 37 R6: ARM NEON SIMD vectorization (~6-8x faster draft + lm_head_q4 cold start!)
inline void quantize_bf16_to_q4(const uint16_t* src_bf16, uint8_t* dst_w, uint16_t* dst_s,
                                uint32_t N, uint32_t K) {
    uint32_t ngrp = K >> 5;
#if defined(__aarch64__)
    const int32x4_t vmin8 = vdupq_n_s32(-8);
    const int32x4_t vmax7 = vdupq_n_s32(7);
    const int32x4_t voff8 = vdupq_n_s32(8);
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* row = src_bf16 + (size_t)r * K;
        uint8_t* wrow = dst_w + (size_t)r * (K >> 1);
        uint16_t* srow = dst_s + (size_t)r * ngrp;
        for (uint32_t g = 0; g < ngrp; ++g) {
            const uint16_t* grp = row + g * 32u;
            uint16x8_t b0 = vld1q_u16(grp + 0);
            uint16x8_t b1 = vld1q_u16(grp + 8);
            uint16x8_t b2 = vld1q_u16(grp + 16);
            uint16x8_t b3 = vld1q_u16(grp + 24);
            float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b0), 16));
            float32x4_t f1 = vreinterpretq_f32_u32(vshll_high_n_u16(b0, 16));
            float32x4_t f2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b1), 16));
            float32x4_t f3 = vreinterpretq_f32_u32(vshll_high_n_u16(b1, 16));
            float32x4_t f4 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b2), 16));
            float32x4_t f5 = vreinterpretq_f32_u32(vshll_high_n_u16(b2, 16));
            float32x4_t f6 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b3), 16));
            float32x4_t f7 = vreinterpretq_f32_u32(vshll_high_n_u16(b3, 16));

            float32x4_t m01 = vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1));
            float32x4_t m23 = vmaxq_f32(vabsq_f32(f2), vabsq_f32(f3));
            float32x4_t m45 = vmaxq_f32(vabsq_f32(f4), vabsq_f32(f5));
            float32x4_t m67 = vmaxq_f32(vabsq_f32(f6), vabsq_f32(f7));
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));

            float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            srow[g] = f32_to_fp16(scale);
            float32x4_t vinv = vdupq_n_f32(inv);

            auto q4 = [&](float32x4_t x) -> int32x4_t {
                int32x4_t q = vcvtnq_s32_f32(vmulq_f32(x, vinv));
                return vaddq_s32(vminq_s32(vmaxq_s32(q, vmin8), vmax7), voff8);
            };
            uint16x8_t lo0 = vcombine_u16(vqmovun_s32(q4(f0)), vqmovun_s32(q4(f1)));
            uint16x8_t lo1 = vcombine_u16(vqmovun_s32(q4(f2)), vqmovun_s32(q4(f3)));
            uint16x8_t hi0 = vcombine_u16(vqmovun_s32(q4(f4)), vqmovun_s32(q4(f5)));
            uint16x8_t hi1 = vcombine_u16(vqmovun_s32(q4(f6)), vqmovun_s32(q4(f7)));
            uint8x16_t vlo = vcombine_u8(vmovn_u16(lo0), vmovn_u16(lo1));
            uint8x16_t vhi = vcombine_u8(vmovn_u16(hi0), vmovn_u16(hi1));
            vst1q_u8(wrow + g * 16u, vorrq_u8(vlo, vshlq_n_u8(vhi, 4)));
        }
    }
#else
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* row = src_bf16 + (size_t)r * K;
        uint8_t* wrow = dst_w + (size_t)r * (K >> 1);
        uint16_t* srow = dst_s + (size_t)r * ngrp;
        for (uint32_t g = 0; g < ngrp; ++g) {
            const uint16_t* grp = row + g * 32u;
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = bf16_to_f32(grp[i]);
                vals[i] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            srow[g] = f32_to_fp16(scale);
            uint8_t* dst_g = wrow + g * 16u;
            for (int i = 0; i < 16; ++i) {
                int q0 = (int)std::lrintf(vals[i] * inv);
                int q1 = (int)std::lrintf(vals[i + 16] * inv);
                q0 = std::max(-8, std::min(7, q0)) + 8;
                q1 = std::max(-8, std::min(7, q1)) + 8;
                dst_g[i] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
#endif
}

struct CopyJob {
    std::string path;
    uint64_t offset;
    size_t nbytes;
    void* dst;
    bool to_f32_plus1 = false;
    bool to_f32_raw   = false;
};

struct GlimmerWeights {
    Slice embed_tokens;   // [202048, 6656] BF16
    Slice final_norm_f32; // [6656] FP32 (standard 1-centered)
    Slice lm_head;        // [202048, 6656] BF16 (100% untouched!)
    LayerWeights layers[GlimmerConfig::NUM_LAYERS];
    DFlash2Weights dflash;

    static bool run_copy_jobs(const std::vector<CopyJob>& jobs) {
        if (jobs.empty()) return true;
        std::atomic<size_t> next{0};
        std::atomic<bool> ok{true};
        unsigned nthreads = std::min<unsigned>(16, std::max<unsigned>(4, std::thread::hardware_concurrency()));
        if (const char* env = std::getenv("GLIMMER_LOAD_THREADS")) {
            int nt = std::atoi(env);
            if (nt >= 1 && nt <= 16) nthreads = (unsigned)nt;
        }
        std::vector<std::thread> workers;
        for (unsigned t = 0; t < nthreads; ++t) {
            workers.emplace_back([&]() {
                std::unordered_map<std::string, int> fds;
                std::vector<uint16_t> tmp;
                while (ok.load(std::memory_order_relaxed)) {
                    size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= jobs.size()) break;
                    const auto& j = jobs[i];
                    auto it = fds.find(j.path);
                    int fd = -1;
                    if (it == fds.end()) {
                        fd = ::open(j.path.c_str(), O_RDONLY);
                        if (fd < 0) {
                            fprintf(stderr, "[weights] open failed: %s\n", j.path.c_str());
                            ok.store(false);
                            break;
                        }
                        fds[j.path] = fd;
                    } else {
                        fd = it->second;
                    }
                    if (j.to_f32_plus1 || j.to_f32_raw) {
                        size_t n = j.nbytes >> 1;
                        tmp.resize(n);
                        size_t done = 0;
                        while (done < j.nbytes) {
                            size_t chunk = std::min<size_t>(j.nbytes - done, 256ull << 20);
                            ssize_t r = ::pread(fd, (uint8_t*)tmp.data() + done, chunk, (off_t)(j.offset + done));
                            if (r <= 0) { ok.store(false); break; }
                            done += (size_t)r;
                        }
                        if (!ok.load(std::memory_order_relaxed)) break;
                        float* dst = static_cast<float*>(j.dst);
                        float add_c = j.to_f32_plus1 ? 1.0f : 0.0f;
                        for (size_t k = 0; k < n; ++k) dst[k] = bf16_to_f32(tmp[k]) + add_c;
                    } else {
                        size_t done = 0;
                        uint8_t* dst = static_cast<uint8_t*>(j.dst);
                        while (done < j.nbytes) {
                            size_t chunk = std::min<size_t>(j.nbytes - done, 256ull << 20);
                            ssize_t r = ::pread(fd, dst + done, chunk, (off_t)(j.offset + done));
                            if (r <= 0) { ok.store(false); break; }
                            done += (size_t)r;
                        }
                    }
                }
                for (auto& kv : fds) ::close(kv.second);
            });
        }
        for (auto& w : workers) w.join();
        return ok.load();
    }

    static Slice make_subslice(const Slice& parent, size_t off, size_t sz) {
        return Slice{
            parent.buf,
            parent.offset + off,
            sz,
            static_cast<uint8_t*>(parent.cpu_ptr) + off,
            parent.gpu_addr + off
        };
    }

    bool load(const std::string& model_dir, const std::string& dflash_dir,
              MetalArena& arena, MMPipeline* first_touch_pso) {
        auto t0 = std::chrono::steady_clock::now();
        SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            fprintf(stderr, "[weights] Failed to index %s\n", model_dir.c_str());
            return false;
        }

        constexpr uint32_t H = GlimmerConfig::H;
        constexpr uint32_t INTER = GlimmerConfig::INTER;
        constexpr uint32_t V = GlimmerConfig::VOCAB_SIZE;
        constexpr uint32_t Q_DIM = GlimmerConfig::Q_DIM;
        constexpr uint32_t KV_DIM = GlimmerConfig::KV_DIM;
        constexpr uint32_t QKVG_DIM = GlimmerConfig::QKVG_DIM;

        std::vector<CopyJob> jobs;
        auto find_key = [&](const std::string& suffix) -> const TensorInfo* {
            const std::string cands[3] = {
                "model.language_model." + suffix,
                "language_model.model." + suffix,
                "model." + suffix
            };
            for (const auto& c : cands) {
                auto it = idx.tensors.find(c);
                if (it != idx.tensors.end()) return &it->second;
            }
            auto it = idx.tensors.find(suffix);
            if (it != idx.tensors.end()) return &it->second;
            return nullptr;
        };

        auto sched_bf16 = [&](const std::string& suffix, size_t expected, Slice& out) -> bool {
            const TensorInfo* ti = find_key(suffix);
            if (!ti || ti->nbytes != expected) {
                fprintf(stderr, "[weights] Missing/bad tensor %s (exp=%zu got=%zu)\n",
                        suffix.c_str(), expected, (size_t)(ti ? ti->nbytes : 0));
                return false;
            }
            out = arena.alloc(expected);
            jobs.push_back(CopyJob{ti->file_path, ti->file_offset, expected, out.cpu_ptr, false, false});
            return true;
        };
        auto sched_norm = [&](const std::string& suffix, bool plus1, Slice& out) -> bool {
            const TensorInfo* ti = find_key(suffix);
            if (!ti || ti->nbytes != (size_t)H * 2) {
                fprintf(stderr, "[weights] Missing/bad norm %s\n", suffix.c_str());
                return false;
            }
            out = arena.alloc((size_t)H * 4);
            jobs.push_back(CopyJob{ti->file_path, ti->file_offset, (size_t)H * 2, out.cpu_ptr, plus1, !plus1});
            return true;
        };

        if (!sched_bf16("embed_tokens.weight", (size_t)V * H * 2, embed_tokens)) return false;
        if (!sched_norm("norm.weight", false, final_norm_f32)) return false;
        if (!sched_bf16("lm_head.weight", (size_t)V * H * 2, lm_head)) return false;

        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            auto& L = layers[l];
            L.is_full = GlimmerConfig::is_full_attn(l);
            std::string pfx = "layers." + std::to_string(l) + ".";

            if (!sched_norm(pfx + "input_layernorm.weight", true, L.input_norm_f32)) return false;
            if (!sched_norm(pfx + "post_attention_layernorm.weight", true, L.post_attn_norm_f32)) return false;
            if (!sched_norm(pfx + "pre_feedforward_layernorm.weight", true, L.pre_ffn_norm_f32)) return false;
            if (!sched_norm(pfx + "post_feedforward_layernorm.weight", true, L.post_ffn_norm_f32)) return false;

            // Contiguous fused qkvg: Q(4096) + K(256) + V(256) + Gate(4096) = [8704, 6656] BF16
            L.qkvg_proj = arena.alloc((size_t)QKVG_DIM * H * 2);
            const char* qkvg_names[4] = {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                                         "self_attn.v_proj.weight", "self_attn.gate_proj.weight"};
            const size_t qkvg_rows[4] = {Q_DIM, KV_DIM, KV_DIM, Q_DIM};
            size_t row_off = 0;
            for (int k = 0; k < 4; ++k) {
                const TensorInfo* ti = find_key(pfx + qkvg_names[k]);
                size_t nb = qkvg_rows[k] * H * 2;
                if (!ti || ti->nbytes != nb) {
                    fprintf(stderr, "[weights] Missing/bad %s%s\n", pfx.c_str(), qkvg_names[k]);
                    return false;
                }
                jobs.push_back(CopyJob{ti->file_path, ti->file_offset, nb,
                                       static_cast<uint8_t*>(L.qkvg_proj.cpu_ptr) + row_off * H * 2, false, false});
                row_off += qkvg_rows[k];
            }

            if (!sched_bf16(pfx + "self_attn.o_proj.weight", (size_t)H * Q_DIM * 2, L.o_proj)) return false;

            // Contiguous fused gate_up: gate(19968) + up(19968) = [39936, 6656] BF16
            size_t gu_part = (size_t)INTER * H * 2;
            L.gate_up_proj = arena.alloc(2ull * gu_part);
            L.gate_proj = make_subslice(L.gate_up_proj, 0, gu_part);
            L.up_proj   = make_subslice(L.gate_up_proj, gu_part, gu_part);
            const TensorInfo* tg = find_key(pfx + "mlp.gate_proj.weight");
            const TensorInfo* tu = find_key(pfx + "mlp.up_proj.weight");
            if (!tg || tg->nbytes != gu_part || !tu || tu->nbytes != gu_part) {
                fprintf(stderr, "[weights] Missing/bad mlp gate/up at layer %d\n", l);
                return false;
            }
            jobs.push_back(CopyJob{tg->file_path, tg->file_offset, gu_part, L.gate_proj.cpu_ptr, false, false});
            jobs.push_back(CopyJob{tu->file_path, tu->file_offset, gu_part, L.up_proj.cpu_ptr, false, false});

            if (!sched_bf16(pfx + "mlp.down_proj.weight", (size_t)H * INTER * 2, L.down_proj)) return false;
        }

        arena.commit_and_first_touch(first_touch_pso);
        if (!run_copy_jobs(jobs)) return false;

        if (!dflash_dir.empty()) {
            if (!load_dflash2(dflash_dir, arena, first_touch_pso)) {
                fprintf(stderr, "[weights] WARNING: DFlash2 load failed from %s\n", dflash_dir.c_str());
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        fprintf(stderr, "[weights] Loaded Muse-Glimmer-1.5-30B BF16%s in %.2fs (%.2f GiB across %zu slabs)\n",
                dflash.loaded ? (dflash.use_q4 ? " + Q4_0 DFlash-2" : " + BF16 DFlash-2") : "",
                sec, (double)arena.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0), arena.num_slabs());
        return true;
    }

private:
    bool load_dflash2(const std::string& dflash_dir, MetalArena& arena, MMPipeline* first_touch_pso) {
        SafetensorsIndex idx;
        if (!idx.load_directory(dflash_dir)) return false;

        bool use_q4 = true;
        if (const char* env = std::getenv("GLIMMER_DF_BF16")) {
            if (std::atoi(env) != 0) use_q4 = false;
        }
        dflash.use_q4 = use_q4;

        constexpr uint32_t H = GlimmerConfig::H;
        constexpr uint32_t V = GlimmerConfig::VOCAB_SIZE;
        constexpr uint32_t Q_DIM = GlimmerConfig::DF_Q_DIM;
        constexpr uint32_t KV_DIM = GlimmerConfig::DF_KV_DIM;
        constexpr uint32_t INTER = GlimmerConfig::DF_INTER;

        std::vector<CopyJob> jobs;
        auto alloc_bf16 = [&](const std::string& name, size_t expected, Slice& out) -> bool {
            auto it = idx.tensors.find(name);
            if (it == idx.tensors.end() || it->second.nbytes != expected) {
                fprintf(stderr, "[dflash2] Missing/bad tensor %s\n", name.c_str());
                return false;
            }
            out = arena.alloc(expected);
            jobs.push_back(CopyJob{it->second.file_path, it->second.file_offset, expected, out.cpu_ptr, false, false});
            return true;
        };

        if (!alloc_bf16("hidden_norm.weight", H * 2, dflash.hidden_norm)) return false;
        if (!alloc_bf16("norm.weight", H * 2, dflash.final_norm)) return false;
        if (!alloc_bf16("candidate_selector.hidden_projection.weight", (size_t)GlimmerConfig::DF_SEL_RANK * H * 2, dflash.sel_hidden_proj)) return false;
        if (!alloc_bf16("candidate_selector.predecessor_codebook", (size_t)V * GlimmerConfig::DF_SEL_RANK * 2, dflash.sel_pred_cb)) return false;
        if (!alloc_bf16("candidate_selector.successor_codebook",   (size_t)V * GlimmerConfig::DF_SEL_RANK * 2, dflash.sel_succ_cb)) return false;

        struct Q4Job { std::string name; uint32_t N, K; uint8_t* dst_w; uint16_t* dst_s; };
        std::vector<Q4Job> qjobs;

        auto alloc_q4 = [&](const std::string& name, uint32_t N, uint32_t K, Q4Linear& dst) -> bool {
            if (idx.tensors.find(name) == idx.tensors.end()) {
                fprintf(stderr, "[dflash2] Missing %s\n", name.c_str());
                return false;
            }
            dst.N = N; dst.K = K;
            dst.w = arena.alloc((size_t)N * (K >> 1));
            dst.s = arena.alloc((size_t)N * (K >> 5) * 2);
            qjobs.push_back(Q4Job{name, N, K, static_cast<uint8_t*>(dst.w.cpu_ptr), static_cast<uint16_t*>(dst.s.cpu_ptr)});
            return true;
        };

        if (!use_q4) {
            if (!alloc_bf16("fc.weight", (size_t)H * 5u * H * 2, dflash.fc_bf16)) return false;
        } else {
            if (!alloc_q4("fc.weight", H, 5u * H, dflash.fc_w)) return false;
        }

        for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
            auto& DL = dflash.layers[l];
            std::string pfx = "layers." + std::to_string(l) + ".";
            if (!alloc_bf16(pfx + "input_layernorm.weight", H * 2, DL.input_norm)) return false;
            if (!alloc_bf16(pfx + "post_attention_layernorm.weight", H * 2, DL.post_norm)) return false;
            if (!alloc_bf16(pfx + "attention_conv.base_kernel", 2ull * 2 * H * 2, DL.attn_conv_base)) return false;
            if (!alloc_bf16(pfx + "attention_conv.kernel_projection.weight", (size_t)GlimmerConfig::DF_CONV_PROJ * H * 2, DL.attn_conv_proj)) return false;
            if (!alloc_bf16(pfx + "mlp_conv.base_kernel", 2ull * 2 * H * 2, DL.mlp_conv_base)) return false;
            if (!alloc_bf16(pfx + "mlp_conv.kernel_projection.weight", (size_t)GlimmerConfig::DF_CONV_PROJ * H * 2, DL.mlp_conv_proj)) return false;
            if (!alloc_bf16(pfx + "self_attn.q_norm.weight", 128ull * 2, DL.q_norm)) return false;
            if (!alloc_bf16(pfx + "self_attn.k_norm.weight", 128ull * 2, DL.k_norm)) return false;

            if (!use_q4) {
                if (!alloc_bf16(pfx + "self_attn.q_proj.weight", (size_t)Q_DIM * H * 2, DL.q_proj_bf16)) return false;
                if (!alloc_bf16(pfx + "self_attn.k_proj.weight", (size_t)KV_DIM * H * 2, DL.k_proj_bf16)) return false;
                if (!alloc_bf16(pfx + "self_attn.v_proj.weight", (size_t)KV_DIM * H * 2, DL.v_proj_bf16)) return false;
                if (!alloc_bf16(pfx + "self_attn.o_proj.weight", (size_t)H * Q_DIM * 2, DL.o_proj_bf16)) return false;
                if (!alloc_bf16(pfx + "mlp.gate_proj.weight", (size_t)INTER * H * 2, DL.gate_proj_bf16)) return false;
                if (!alloc_bf16(pfx + "mlp.up_proj.weight",   (size_t)INTER * H * 2, DL.up_proj_bf16)) return false;
                if (!alloc_bf16(pfx + "mlp.down_proj.weight", (size_t)H * INTER * 2, DL.down_proj_bf16)) return false;
            } else {
                // Contiguous QKV Q4_0 [6144, H] + individual sub-views
                uint32_t qkv_n = Q_DIM + 2u * KV_DIM;
                DL.qkv_proj.N = qkv_n; DL.qkv_proj.K = H;
                DL.qkv_proj.w = arena.alloc((size_t)qkv_n * (H >> 1));
                DL.qkv_proj.s = arena.alloc((size_t)qkv_n * (H >> 5) * 2);
                auto sub_q4 = [&](const Q4Linear& par, uint32_t r0, uint32_t nr, Q4Linear& out, const std::string& nm) -> bool {
                    if (idx.tensors.find(nm) == idx.tensors.end()) return false;
                    out.N = nr; out.K = H;
                    out.w = make_subslice(par.w, (size_t)r0 * (H >> 1), (size_t)nr * (H >> 1));
                    out.s = make_subslice(par.s, (size_t)r0 * (H >> 5) * 2, (size_t)nr * (H >> 5) * 2);
                    qjobs.push_back(Q4Job{nm, nr, H, static_cast<uint8_t*>(out.w.cpu_ptr), static_cast<uint16_t*>(out.s.cpu_ptr)});
                    return true;
                };
                if (!sub_q4(DL.qkv_proj, 0, Q_DIM, DL.q_proj, pfx + "self_attn.q_proj.weight")) return false;
                if (!sub_q4(DL.qkv_proj, Q_DIM, KV_DIM, DL.k_proj, pfx + "self_attn.k_proj.weight")) return false;
                if (!sub_q4(DL.qkv_proj, Q_DIM + KV_DIM, KV_DIM, DL.v_proj, pfx + "self_attn.v_proj.weight")) return false;
                if (!alloc_q4(pfx + "self_attn.o_proj.weight", H, Q_DIM, DL.o_proj)) return false;

                // Contiguous GateUp Q4_0 [39936, H]
                DL.gate_up_proj.N = 2u * INTER; DL.gate_up_proj.K = H;
                DL.gate_up_proj.w = arena.alloc((size_t)(2u * INTER) * (H >> 1));
                DL.gate_up_proj.s = arena.alloc((size_t)(2u * INTER) * (H >> 5) * 2);
                if (!sub_q4(DL.gate_up_proj, 0, INTER, DL.gate_proj, pfx + "mlp.gate_proj.weight")) return false;
                if (!sub_q4(DL.gate_up_proj, INTER, INTER, DL.up_proj, pfx + "mlp.up_proj.weight")) return false;
                if (!alloc_q4(pfx + "mlp.down_proj.weight", H, INTER, DL.down_proj)) return false;
            }
        }

        if (use_q4) {
            dflash.lm_head_q4.N = V;
            dflash.lm_head_q4.K = H;
            dflash.lm_head_q4.w = arena.alloc((size_t)V * (H >> 1));
            dflash.lm_head_q4.s = arena.alloc((size_t)V * (H >> 5) * 2);
        }

        arena.commit_and_first_touch(first_touch_pso);
        if (!run_copy_jobs(jobs)) return false;

        if (use_q4) {
            unsigned nthreads = std::min<unsigned>(16, std::max<unsigned>(4, std::thread::hardware_concurrency()));
            std::atomic<size_t> qnext{0};
            std::vector<std::thread> qw;
            for (unsigned t = 0; t < nthreads; ++t) {
                qw.emplace_back([&]() {
                    std::unordered_map<std::string, int> fds;
                    std::vector<uint16_t> buf;
                    while (true) {
                        size_t i = qnext.fetch_add(1, std::memory_order_relaxed);
                        if (i >= qjobs.size()) break;
                        const auto& qj = qjobs[i];
                        const auto& ti = idx.tensors.at(qj.name);
                        auto it = fds.find(ti.file_path);
                        int fd = -1;
                        if (it == fds.end()) { fd = ::open(ti.file_path.c_str(), O_RDONLY); fds[ti.file_path] = fd; }
                        else fd = it->second;
                        // Move 37 R6: Stream 256-row L2-resident chunks (~3.4 MB/thread vs 266 MB/thread -> -3.0 GiB RSS!)
                        const uint32_t row_blk = 256u;
                        buf.resize((size_t)row_blk * qj.K);
                        for (uint32_t r0 = 0u; r0 < qj.N; r0 += row_blk) {
                            uint32_t nr = std::min(row_blk, qj.N - r0);
                            size_t nb = (size_t)nr * qj.K * 2ull;
                            off_t foff = (off_t)(ti.file_offset + (uint64_t)r0 * qj.K * 2ull);
                            size_t done = 0;
                            while (done < nb) {
                                ssize_t r = ::pread(fd, (uint8_t*)buf.data() + done, nb - done, foff + (off_t)done);
                                if (r <= 0) break;
                                done += (size_t)r;
                            }
                            quantize_bf16_to_q4(buf.data(),
                                                qj.dst_w + (size_t)r0 * (qj.K >> 1),
                                                qj.dst_s + (size_t)r0 * (qj.K >> 5),
                                                nr, qj.K);
                        }
                    }
                    for (auto& kv : fds) if (kv.second >= 0) ::close(kv.second);
                });
            }
            for (auto& w : qw) w.join();

            // Parallel Q4_0 quantization of draft-only lm_head copy (target lm_head untouched BF16!)
            const uint16_t* src = static_cast<const uint16_t*>(lm_head.cpu_ptr);
            uint8_t* dw = static_cast<uint8_t*>(dflash.lm_head_q4.w.cpu_ptr);
            uint16_t* ds = static_cast<uint16_t*>(dflash.lm_head_q4.s.cpu_ptr);
            uint32_t rows_per = (V + nthreads - 1u) / nthreads;
            std::vector<std::thread> lw;
            for (unsigned t = 0; t < nthreads; ++t) {
                uint32_t r0 = t * rows_per;
                uint32_t r1 = std::min(V, r0 + rows_per);
                if (r0 >= r1) continue;
                lw.emplace_back([=]() {
                    quantize_bf16_to_q4(src + (size_t)r0 * H, dw + (size_t)r0 * (H >> 1),
                                        ds + (size_t)r0 * (H >> 5), r1 - r0, H);
                });
            }
            for (auto& w : lw) w.join();
        }

        dflash.loaded = true;
        return true;
    }
};

} // namespace glimmer15
