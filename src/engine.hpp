#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <arm_neon.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace glimmer15 {

using ergo::MetalArena;
using ergo::Slice;

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int   top_k = 0;
    float min_p = 0.0f;
    float rep_penalty = 1.0f;
    uint64_t seed = 42;
};

struct GenStats {
    int prompt_tokens = 0;
    int gen_tokens = 0;
    int cached_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double ttft_ms = 0.0;
    int spec_steps = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    std::vector<int32_t> tokens;
};

// Active decode slot state for continuous batching (c1..c64 on Move 37 Elastic Contiguous KV Pool!)
struct ActiveSlot {
    uint32_t slot = 0;
    uint32_t kv_blk = 0;       // Starting 4K block in Global KV pool [0..num_kv_blocks-1]
    uint32_t kv_span = 256;    // Contiguous 4K blocks allocated -> max_ctx = kv_span * 4096
    uint32_t packed_sid() const { return (kv_blk << 8) | (slot & 0xFFu); }
    uint32_t slot_max_ctx(uint32_t eng_max_ctx) const { return std::min(eng_max_ctx, kv_span * 4096u); }
    uint32_t pos = 0;
    uint32_t df_ctx_floor = 0;
    uint32_t df_pending_pos = 0;
    uint32_t df_pending_n = 0;
    bool df_has_taps_from_prefill = false;
    uint32_t last_n_acc = 0;
    int32_t last_tok = 0;
    SamplingParams sp{};
    std::mt19937_64 rng{42};
    std::vector<int32_t> history;
    uint32_t prompt_len = 0;
    uint32_t pld_cooldown = 0;
    uint8_t  pld_streak = 0;
    bool     defer_prefix_save = false;
    uint32_t defer_save_len = 0;
    int32_t  defer_first_tok = -1;
    bool     defer_store_ft = false;
    bool     defer_save_df = false;
    uint32_t defer_df_floor = 0;
    int max_new_tokens = 2048;
    int emitted = 0;
    bool done = false;
    // Stats
    int spec_steps = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

// Mirrors Metal structs 1:1
struct FirstTouchParams { uint32_t num_stripes; };
struct EmbedParams { uint32_t B, H; float eps; uint32_t do_pre_norm; };
struct PostAddPreNormParams { uint32_t B, H; float post_eps, pre_eps; uint32_t has_next_norm; };
struct RmsNormParams { uint32_t B, D; float eps; };
struct SiluSplitParams { uint32_t B, N; };
struct Bf16GemvParams { uint32_t B, N, K, flags; float out_mult, softcap; };
struct Bf16NaxParams { int32_t M, N, K; uint32_t flags, split_k; float out_mult, softcap; };
struct SkReduceParams { uint32_t M, N, split_k, flags; float out_mult, softcap; };
struct GlimmerQkParams {
    uint32_t B, HQ, HK, HD, pos_offset, kv_cap, is_sliding, use_rope, slot_id, batched;
    float eps, qk_scale, log2_base;
    uint32_t qkvg_stride;
};
struct GlimmerDecodeAttnParams {
    uint32_t B, HQ, HK, pos_offset, window_size, kv_cap, is_sliding, slot_id, batched, qkvg_stride, gate_col_off;
    float attn_scale;
};
struct SplitKvAttnParams {
    uint32_t B, HQ, HK, pos_offset, window_size, kv_cap, is_sliding, slot_id;
    uint32_t qkvg_stride, gate_col_off, num_splits;
    float attn_scale;
};
struct QPackParams { uint32_t B, HQ; };
struct ArgmaxParams { uint32_t B, V, chunks; };
struct TopkDynParams { uint32_t B, V, K, chunks; };
struct DraftTop4Params { uint32_t B, V, chunks; };
struct Q4Params { uint32_t M, N, K, flags, split_k; };
struct DFlashConcatParams { uint32_t B, H; };
struct GatherConcatParams { uint32_t n_out, H; };
struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };
struct DFlash2HeadParams { uint32_t B, n_heads, start_pos, write_kv, ring_cap, qkv_stride, col_off; float eps, rope_theta; };
struct DFlash2BatchHeadParams { uint32_t B_tot, n_heads, ring_cap, qkv_stride, col_off; float eps, rope_theta; };
struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap, ctx_start, kv_stride, v_col_off; float scale; };
struct DFlash2BatchAttnParams {
    uint32_t n_slots, block_size, window, ring_cap, kv_stride, v_col_off;
    float scale;
    uint32_t slot_ids[64];
    uint32_t ctx_ends[64];
    uint32_t ctx_floors[64];
};

class GlimmerEngine {
public:
    static constexpr uint32_t MAX_SLOTS        = 64;
    static constexpr uint32_t KV_BLOCK_TOK     = 4096;
    static constexpr uint32_t MAX_NATIVE_CTX   = 1048576; // Native max_position_embeddings = 1,048,576 (13 full-attn NoPE layers = 13 GiB/1M!)
    static constexpr uint32_t NUM_PREFIX_SLOTS = 6;
    static constexpr uint32_t PREFILL_CHUNK    = 1920;
    static constexpr uint32_t MAX_B            = 2560;
    static constexpr uint32_t MAX_SK           = 8;

    static inline bool is_eos_token(int32_t t) {
        return t == (int32_t)GlimmerConfig::EOS_EOT_0 || t == (int32_t)GlimmerConfig::EOS_EOT_1;
    }

    GlimmerEngine() = default;
    ~GlimmerEngine() { shutdown(); }

    bool init(const std::string& metal_path, const std::string& model_dir,
              const std::string& dflash_dir = "", uint32_t max_ctx = MAX_NATIVE_CTX) {
        auto t0 = std::chrono::steady_clock::now();
        mm_set_qos_interactive();
        uint32_t norm_ctx = std::max<uint32_t>(KV_BLOCK_TOK, std::min<uint32_t>(MAX_NATIVE_CTX, max_ctx));
        max_ctx_ = ((norm_ctx + KV_BLOCK_TOK - 1u) / KV_BLOCK_TOK) * KV_BLOCK_TOK;

        ctx_ = mm_init(metal_path.c_str());
        if (!ctx_) {
            fprintf(stderr, "[engine] mm_init failed for %s\n", metal_path.c_str());
            return false;
        }
        MMDeviceInfo di{};
        mm_get_device_info(ctx_, &di);
        device_name_ = di.device_name;
        phys_mem_bytes_ = di.memory_size;
        is_ultra_ = (device_name_.find("Ultra") != std::string::npos);
        if (const char* env = std::getenv("GLIMMER_IS_ULTRA")) is_ultra_ = (std::atoi(env) != 0);

        // Dynamic lazy-paged Elastic Global KV Pool sizing (13 full-attn layers = 13 KiB/tok = 13 GiB per 1M tokens!)
        // Keeps cold RSS flat at ~54.5 GiB via demand faulting while supporting up to 2x 1M or 1x 1M + 63x 16K on 512 GiB Ultra.
        uint32_t default_pool_tok = 262144u;
        if (max_ctx_ > 32768u) {
            if (phys_mem_bytes_ >= (256ull << 30)) {
                uint64_t want = std::max<uint64_t>((uint64_t)max_ctx_ + 262144ull, (uint64_t)max_ctx_ * 2ull);
                default_pool_tok = (uint32_t)std::min<uint64_t>(2097152ull, want);
            } else {
                default_pool_tok = std::min<uint32_t>(MAX_NATIVE_CTX, std::max<uint32_t>(max_ctx_, 262144u));
            }
        }
        uint32_t pool_tok = default_pool_tok;
        if (const char* e = std::getenv("GLIMMER_KV_POOL_TOK")) {
            long long v = std::atoll(e);
            if (v >= (long long)KV_BLOCK_TOK) {
                pool_tok = (uint32_t)std::min<long long>(4194304ll, std::max<long long>((long long)max_ctx_, v));
            }
        }
        pool_tok = ((pool_tok + KV_BLOCK_TOK - 1u) / KV_BLOCK_TOK) * KV_BLOCK_TOK;
        if (pool_tok < max_ctx_) pool_tok = max_ctx_;
        global_kv_cap_ = pool_tok;
        num_kv_blocks_ = global_kv_cap_ / KV_BLOCK_TOK;

        if (const char* e = std::getenv("GLIMMER_DF_TAP_SHIFT")) df_tap_shift_ = std::atoi(e);
        if (const char* e = std::getenv("GLIMMER_DF_RAW_EMBED")) df_raw_embed_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("GLIMMER_DF_K"))         df_k_ = std::max(1, std::min(15, std::atoi(e)));
        if (const char* e = std::getenv("GLIMMER_TARGET_SK"))    target_sk_ = std::max(1u, std::min(8u, (uint32_t)std::atoi(e)));
        else target_sk_ = is_ultra_ ? 4u : 1u;
        if (const char* e = std::getenv("GLIMMER_Q4_SK"))        q4_sk_ = std::max(1u, std::min(8u, (uint32_t)std::atoi(e)));
        else q4_sk_ = 6u;
        if (const char* e = std::getenv("GLIMMER_VERIFY_MODE"))  verify_mode_ = std::atoi(e);
        if (const char* e = std::getenv("GLIMMER_USE_DFLASH"))   use_dflash_default_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("GLIMMER_CATERPILLAR"))  caterpillar_en_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("GLIMMER_BAYES_PRUNE"))  bayes_prune_en_ = (std::atoi(e) != 0);
        if (const char* e = std::getenv("GLIMMER_NGRAM"))        ngram_en_ = (std::atoi(e) != 0);
        m37_fork_en_ = !is_ultra_;
        if (const char* e = std::getenv("GLIMMER_M37_FORK"))     m37_fork_en_ = (std::atoi(e) != 0);
        c8_max_b_ = 64u;
        if (const char* e = std::getenv("GLIMMER_C8_MAX_B"))     c8_max_b_ = std::max(16u, std::min(128u, (uint32_t)std::atoi(e)));
        // Move 37 R6: c16 uses single-pass B=96 ladder (75.4ms -> 428 agg / 649 sum_dec = +21% over R5!);
        // c32 uses single-pass B=128 ladder (85.5ms -> 606 agg / 817 sum_dec = 130.7x C0!).
        c16_max_b_ = is_ultra_ ? 96u : 64u;
        if (const char* e = std::getenv("GLIMMER_C16_MAX_B"))    c16_max_b_ = std::max(32u, std::min(128u, (uint32_t)std::atoi(e)));
        c32_max_b_ = is_ultra_ ? 128u : 64u;
        if (const char* e = std::getenv("GLIMMER_C32_MAX_B"))    c32_max_b_ = std::max(32u, std::min(256u, (uint32_t)std::atoi(e)));
        c64_max_b_ = is_ultra_ ? 256u : 64u;
        if (const char* e = std::getenv("GLIMMER_C64_MAX_B"))    c64_max_b_ = std::max(64u, std::min(256u, (uint32_t)std::atoi(e)));
        c64_df_bs_ = 4u;
        if (const char* e = std::getenv("GLIMMER_C64_DF_BS"))    c64_df_bs_ = (std::atoi(e) >= 8) ? 8u : 4u;
        pf_chunk_ = is_ultra_ ? PREFILL_CHUNK : 1280u;
        if (const char* e = std::getenv("GLIMMER_PREFILL_CHUNK")) pf_chunk_ = std::max(512u, std::min(MAX_B, (uint32_t)std::atoi(e)));
        hyb_pf_nax_ = is_ultra_;
        if (const char* e = std::getenv("GLIMMER_HYB_PF_NAX"))   hyb_pf_nax_ = (std::atoi(e) != 0);
        bit_exact_c64_ = is_ultra_;
        if (const char* e = std::getenv("GLIMMER_BIT_EXACT_C64")) bit_exact_c64_ = (std::atoi(e) != 0);
        lc_stoch_mode_ = 0; // 0=exact deterministic-draft Leviathan-Chen (fastest!), 1=q_top4 LC c1..c64, 2=q_top4 LC c2..c64
        if (const char* e = std::getenv("GLIMMER_LC_STOCH"))     lc_stoch_mode_ = std::atoi(e);
        pf_tap_cap_ = 256u;
        if (const char* e = std::getenv("GLIMMER_PF_TAP_CAP"))   pf_tap_cap_ = (uint32_t)std::max(0, std::atoi(e));
        swiz_pf_en_ = is_ultra_;
        if (const char* e = std::getenv("GLIMMER_SWIZ_PF"))      swiz_pf_en_ = (std::atoi(e) != 0);
        bk128_pf_en_ = true;
        if (const char* e = std::getenv("GLIMMER_BK128_PF"))     bk128_pf_en_ = (std::atoi(e) != 0);
        fused_gu_en_ = is_ultra_;
        if (const char* e = std::getenv("GLIMMER_FUSED_GU"))     fused_gu_en_ = (std::atoi(e) != 0);
        fa_gqa16_en_ = false;
        if (const char* e = std::getenv("GLIMMER_FA_GQA16"))     fa_gqa16_en_ = (std::atoi(e) != 0);
        c2_max_b_ = is_ultra_ ? 64u : 32u;
        if (const char* e = std::getenv("GLIMMER_C2_MAX_B"))     c2_max_b_ = std::max(16u, std::min(64u, (uint32_t)std::atoi(e)));
        straggler_w_ = 1.2f;
        if (const char* e = std::getenv("GLIMMER_STRAGGLER_W"))  straggler_w_ = std::max(0.0f, std::min(3.0f, (float)std::atof(e)));
        if (is_ultra_) {
            t_b4_ema_ = 55.0; t_b8_ema_ = 58.0; t_b16_ema_ = 61.0; t_b32_ema_ = 62.5; t_b64_ema_ = 63.0;
            t_draft_ema_ = 5.1; t_draft2_ema_ = 5.2;
        } else {
            t_b4_ema_ = 98.0; t_b8_ema_ = 102.5; t_b16_ema_ = 126.0; t_b32_ema_ = 129.5; t_b64_ema_ = 139.0;
            t_draft_ema_ = 7.6; t_draft2_ema_ = 7.8;
        }

        fprintf(stderr, "[engine] Device: %s | is_ultra=%d | max_ctx=%u | kv_pool=%u (%u x 4K) | tap_shift=%d | df_k=%d | target_sk=%u | q4_sk=%u\n",
                device_name_.c_str(), is_ultra_ ? 1 : 0, max_ctx_, global_kv_cap_, num_kv_blocks_, df_tap_shift_, df_k_, target_sk_, q4_sk_);

        // Move 37 R6: Compile first_touch_stripe immediately (~5ms), then overlap 4-thread parallel PSO creation
        // CONCURRENTLY with 54.3 GiB BF16+NEON Q4 weight loading (~0.9s cold-start wall time hidden!)
        p_first_touch_ = mm_pipeline_create(ctx_, "first_touch_stripe");
        if (!p_first_touch_) return false;
        all_pipes_.push_back(p_first_touch_);
        std::atomic<bool> pipes_ok{false};
        std::thread pipe_thr([&]() { pipes_ok.store(compile_pipelines()); });

        at_ = mm_argtable_create(ctx_, 16);

        bool df_bf16 = (std::getenv("GLIMMER_DF_BF16") && std::atoi(std::getenv("GLIMMER_DF_BF16")) != 0);
        size_t w_hint = 52ull * 1024ull * 1024ull * 1024ull +
                        (dflash_dir.empty() ? (512ull << 20) : (df_bf16 ? (5800ull << 20) : (2600ull << 20)));
        w_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, w_hint);
        bool w_ok = weights_.load(model_dir, dflash_dir, *w_arena_, is_ultra_ ? p_first_touch_ : nullptr);
        pipe_thr.join();
        if (!w_ok || !pipes_ok.load()) return false;

        if (!alloc_kv_and_scratch()) return false;
        mm_residency_commit(ctx_);

        for (int i = 0; i < 5; ++i) {
            int t = GlimmerConfig::DF_TAPS[i] + df_tap_shift_;
            t = std::max(0, std::min((int)GlimmerConfig::NUM_LAYERS - 1, t));
            df_taps_[i] = t;
        }

        auto t1 = std::chrono::steady_clock::now();
        load_sec_ = std::chrono::duration<double>(t1 - t0).count();
        fprintf(stderr, "[engine] Ready in %.2fs (weights=%.2f GiB, kv+scratch=%.2f GiB)\n",
                load_sec_,
                (double)w_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                (double)kv_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    void shutdown() {
        if (!ctx_) return;
        mm_residency_release(ctx_);
        p_arena_.reset();
        kv_arena_.reset();
        w_arena_.reset();
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        for (auto* p : all_pipes_) if (p) mm_pipeline_destroy(p);
        all_pipes_.clear();
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    bool has_dflash() const { return weights_.dflash.loaded && use_dflash_default_; }
    uint32_t max_ctx() const { return max_ctx_; }
    uint32_t num_kv_blocks() const { return num_kv_blocks_; }
    uint32_t global_kv_cap() const { return global_kv_cap_; }
    const std::string& device_name() const { return device_name_; }
    bool is_ultra() const { return is_ultra_; }
    struct SpecCounters { uint64_t cycles = 0, proposed = 0, accepted = 0, emitted = 0; };
    SpecCounters spec_counters() const { return spec_counters_; }
    void flush_pending_df_taps(ActiveSlot& st) {
        if (has_dflash() && st.df_pending_n > 0) {
            dflash_ingest_ctx(st.slot, st.df_pending_pos, st.df_pending_n);
            st.df_pending_n = 0;
            st.df_has_taps_from_prefill = false;
        }
    }
    double load_sec() const { return load_sec_; }

    // ---- GPU-Resident Prefix Cache + Zero-Copy Live-Slot Sub-Prefix Matching ----

    struct SlotKvMeta {
        std::vector<int32_t> tokens;
        uint32_t kv_len = 0;
        uint32_t kv_blk = 0;
        uint32_t kv_span = 0;
        uint32_t df_ctx_floor = 0;
        bool valid = false;
    };

    static inline uint32_t compute_lcp(const std::vector<int32_t>& a, uint32_t a_lim,
                                       const std::vector<int32_t>& b, uint32_t b_lim) {
        uint32_t n = std::min(a_lim, b_lim);
        const int32_t* pa = a.data();
        const int32_t* pb = b.data();
        uint32_t i = 0;
        while (i < n && pa[i] == pb[i]) ++i;
        return i;
    }

    static inline bool swa_lcp_safe(uint32_t saved_kv_len, uint32_t lcp) {
        if (saved_kv_len <= GlimmerConfig::SWA_CAP) return true;
        return (saved_kv_len >= lcp) && ((saved_kv_len - lcp) <= (GlimmerConfig::SWA_CAP - GlimmerConfig::SWA_WINDOW));
    }

    static inline bool df_lcp_safe(uint32_t saved_kv_len, uint32_t lcp) {
        if (saved_kv_len <= GlimmerConfig::DF_KV_CAP) return true;
        return (saved_kv_len >= lcp) && ((saved_kv_len - lcp) <= (GlimmerConfig::DF_KV_CAP - GlimmerConfig::DF_WINDOW));
    }

    void sync_pending_gpu_on_cpu() {
        if (pending_gpu_ticket_ != 0ull) {
            mm_event_wait_cpu(ctx_, pending_gpu_ticket_);
            pending_gpu_ticket_ = 0ull;
        }
    }

    void record_live_slot_kv(const ActiveSlot& st) {
        if (st.slot >= MAX_SLOTS || st.pos < 256u) return;
        auto& m = live_slot_meta_[st.slot];
        uint32_t n_tok = std::min<uint32_t>((uint32_t)st.history.size(), st.pos);
        m.tokens.assign(st.history.begin(), st.history.begin() + n_tok);
        m.kv_len = st.pos;
        m.kv_blk = st.kv_blk;
        m.kv_span = st.kv_span;
        m.df_ctx_floor = st.df_ctx_floor;
        m.valid = (n_tok >= MIN_PREFIX_LEN);
    }

    void invalidate_overlapping_live_kv(uint32_t new_sid, uint32_t new_blk, uint32_t new_span) {
        uint32_t new_end = new_blk + new_span;
        for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
            if (!live_slot_meta_[s].valid) continue;
            if (s == new_sid) {
                if (live_slot_meta_[s].kv_blk != new_blk) live_slot_meta_[s].valid = false;
                continue;
            }
            uint32_t s_beg = live_slot_meta_[s].kv_blk;
            uint32_t s_end = s_beg + live_slot_meta_[s].kv_span;
            if (s_beg < new_end && new_blk < s_end) {
                live_slot_meta_[s].valid = false;
            }
        }
    }

    bool find_reusable_free_slot(const std::vector<int32_t>& prompt_ids,
                                 const std::vector<uint32_t>& free_slots,
                                 uint32_t need_span,
                                 uint32_t& out_sid, uint32_t& out_blk) const {
        if (prompt_ids.size() < 256u) return false;
        uint32_t best_lcp = 255u;
        bool found = false;
        uint32_t b_lim = (uint32_t)prompt_ids.size() - 1u;
        for (uint32_t s : free_slots) {
            if (s >= MAX_SLOTS || !live_slot_meta_[s].valid) continue;
            const auto& m = live_slot_meta_[s];
            if (m.kv_blk + need_span > num_kv_blocks_) continue;
            uint32_t lcp = compute_lcp(m.tokens, std::min<uint32_t>((uint32_t)m.tokens.size(), m.kv_len), prompt_ids, b_lim);
            if (lcp > best_lcp && swa_lcp_safe(m.kv_len, lcp)) {
                best_lcp = lcp;
                out_sid = s;
                out_blk = m.kv_blk;
                found = true;
            }
        }
        return found;
    }

    struct PrefixEntry {
        std::vector<int32_t> tokens;
        uint32_t global_cap = 0; // Per-slot tiered global KV capacity (1K sys, 64K med, max_ctx_ long)
        uint32_t len = 0;
        uint32_t kv_len = 0; // Move 37 R6: len + step1 burst tokens for zero-cost exact-repeat warm cache!
        uint64_t lru_tick = 0;
        int32_t cached_first_tok = -1;
        std::vector<int32_t> cached_burst_toks;
        bool has_first_tok = false;
        uint32_t df_ctx_floor = 0;
        bool has_df_snap = false;
        Slice k_snap[GlimmerConfig::NUM_LAYERS];
        Slice v_snap[GlimmerConfig::NUM_LAYERS];
        Slice df_k_snap[GlimmerConfig::DF_LAYERS];
        Slice df_v_snap[GlimmerConfig::DF_LAYERS];
    };

    static constexpr uint32_t MIN_PREFIX_LEN = 64u;
    static constexpr int32_t  TOK_EOT_ID     = 200008;

    static uint32_t find_sys_eot(const std::vector<int32_t>& prompt_ids) {
        size_t lim = std::min<size_t>(prompt_ids.size(), 256u);
        for (size_t i = MIN_PREFIX_LEN; i < lim; ++i) {
            if (prompt_ids[i] == TOK_EOT_ID && i + 1u < prompt_ids.size()) {
                return (uint32_t)(i + 1u);
            }
        }
        return 0u;
    }

    bool has_exact_prefix_hit(const std::vector<int32_t>& prompt_ids, bool allow_exact) const {
        if (!allow_exact || !prefix_pool_ready_ || prompt_ids.size() < MIN_PREFIX_LEN) return false;
        for (uint32_t i = 0; i < NUM_PREFIX_SLOTS; ++i) {
            const auto& e = prefix_pool_[i];
            if (e.len == prompt_ids.size() && e.has_first_tok &&
                std::memcmp(e.tokens.data(), prompt_ids.data(), e.len * sizeof(int32_t)) == 0) {
                return true;
            }
        }
        return false;
    }

    bool has_partial_prefix_hit(const std::vector<int32_t>& prompt_ids) const {
        if (!prefix_pool_ready_ || prompt_ids.size() < MIN_PREFIX_LEN) return false;
        for (uint32_t i = 0; i < NUM_PREFIX_SLOTS; ++i) {
            const auto& e = prefix_pool_[i];
            if (e.len >= MIN_PREFIX_LEN && e.len < prompt_ids.size() &&
                std::memcmp(e.tokens.data(), prompt_ids.data(), e.len * sizeof(int32_t)) == 0) {
                return true;
            }
        }
        return false;
    }

    void ensure_prefix_pool() {
        if (prefix_pool_ready_) return;
        constexpr uint32_t HK = GlimmerConfig::HK, HD = GlimmerConfig::HD;
        // Tiered lazy-faulted prefix snapshot capacities:
        //   Slot 0:   short system-prompt pin (<= 1K global = 13 MiB)
        //   Slots 1-3: medium-context LRU (<= 64K global = 832 MiB each)
        //   Slots 4-5: full-context LRU (up to 1M global = 13 GiB virtual each; 1 full slot on <256 GiB Macs)
        uint32_t slot_caps[NUM_PREFIX_SLOTS];
        slot_caps[0] = std::min<uint32_t>(max_ctx_, 1024u);
        slot_caps[1] = std::min<uint32_t>(max_ctx_, 65536u);
        slot_caps[2] = std::min<uint32_t>(max_ctx_, 65536u);
        slot_caps[3] = std::min<uint32_t>(max_ctx_, 65536u);
        slot_caps[4] = (phys_mem_bytes_ >= (256ull << 30) || max_ctx_ <= 262144u) ? max_ctx_ : 262144u;
        slot_caps[5] = max_ctx_;

        size_t df_ring_sz = (size_t)GlimmerConfig::DF_KV_CAP * GlimmerConfig::DF_KV_HEADS * 128ull * 2ull;
        size_t total_bytes = 0;
        for (uint32_t i = 0; i < NUM_PREFIX_SLOTS; ++i) {
            prefix_pool_[i].global_cap = slot_caps[i];
            for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
                uint32_t cap = GlimmerConfig::is_sliding(l) ? GlimmerConfig::SWA_CAP : slot_caps[i];
                total_bytes += 2ull * HK * cap * HD * 2ull;
            }
            if (has_dflash()) {
                total_bytes += 2ull * GlimmerConfig::DF_LAYERS * df_ring_sz;
            }
        }
        p_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, total_bytes + (64ull << 20));
        for (uint32_t i = 0; i < NUM_PREFIX_SLOTS; ++i) {
            for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
                uint32_t cap = GlimmerConfig::is_sliding(l) ? GlimmerConfig::SWA_CAP : prefix_pool_[i].global_cap;
                size_t sz = (size_t)HK * cap * HD * 2ull;
                prefix_pool_[i].k_snap[l] = p_arena_->alloc(sz);
                prefix_pool_[i].v_snap[l] = p_arena_->alloc(sz);
            }
            if (has_dflash()) {
                for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
                    prefix_pool_[i].df_k_snap[l] = p_arena_->alloc(df_ring_sz);
                    prefix_pool_[i].df_v_snap[l] = p_arena_->alloc(df_ring_sz);
                }
            }
        }
        mm_residency_commit(ctx_); // Lazy GPU-demand prefix faulting!
        prefix_pool_ready_ = true;
    }

    // Find best cached prefix (exact-repeat burst OR Zero-Copy Live-Slot LCP OR Prefix-Pool LCP!) and restore!
    uint32_t restore_prefix_cache(uint32_t packed_sid, const std::vector<int32_t>& prompt_ids,
                                  bool allow_exact = false, int32_t* out_exact_tok = nullptr,
                                  uint32_t* out_df_floor = nullptr,
                                  std::vector<int32_t>* out_burst_toks = nullptr,
                                  uint32_t* out_kv_len = nullptr,
                                  bool allow_live_slots = true,
                                  uint32_t max_restore_len = 0u) {
        sync_pending_gpu_on_cpu();
        uint32_t swa_sid = packed_sid & 0xFFu;
        uint32_t kv_blk  = packed_sid >> 8;
        uint32_t slot_cap = (max_restore_len > 0u) ? std::min(max_restore_len, max_ctx_) : max_ctx_;
        if (out_exact_tok)  *out_exact_tok = -1;
        if (out_df_floor)   *out_df_floor  = 0u;
        if (out_burst_toks) out_burst_toks->clear();
        if (out_kv_len)     *out_kv_len    = 0u;
        if (prompt_ids.size() < MIN_PREFIX_LEN) return 0;

        constexpr uint32_t HK = GlimmerConfig::HK, HD = GlimmerConfig::HD;

        // 1. Check Exact-Repeat Hit in prefix_pool_ first (keeps ~1.9ms 4K / ~2.8ms 16K exact warm TTFT!)
        if (prefix_pool_ready_ && allow_exact) {
            for (uint32_t i = 0; i < NUM_PREFIX_SLOTS; ++i) {
                auto& e = prefix_pool_[i];
                if (e.len == prompt_ids.size() && e.len <= slot_cap && e.has_first_tok &&
                    std::memcmp(e.tokens.data(), prompt_ids.data(), e.len * sizeof(int32_t)) == 0) {
                    uint32_t restore_len = e.len;
                    if (out_exact_tok) *out_exact_tok = e.cached_first_tok;
                    if (out_burst_toks && !e.cached_burst_toks.empty() && e.kv_len >= e.len && e.kv_len <= slot_cap) {
                        *out_burst_toks = e.cached_burst_toks;
                        restore_len = e.kv_len;
                        if (out_kv_len) *out_kv_len = e.kv_len;
                    }
                    if (out_df_floor) *out_df_floor = e.has_df_snap ? e.df_ctx_floor : e.len;
                    e.lru_tick = ++prefix_lru_tick_;
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
                        bool is_swa = GlimmerConfig::is_sliding(l);
                        uint32_t snap_cap = is_swa ? GlimmerConfig::SWA_CAP : e.global_cap;
                        size_t snap_head_stride = (size_t)snap_cap * HD * 2ull;
                        if (is_swa && restore_len >= snap_cap) {
                            size_t slot_bytes = (size_t)HK * snap_cap * HD * 2ull;
                            mm_enc_copy_buf(ctx_, e.k_snap[l].buf, e.k_snap[l].offset,
                                            k_cache_[l].buf, k_cache_[l].offset + (size_t)swa_sid * slot_bytes, slot_bytes);
                            mm_enc_copy_buf(ctx_, e.v_snap[l].buf, e.v_snap[l].offset,
                                            v_cache_[l].buf, v_cache_[l].offset + (size_t)swa_sid * slot_bytes, slot_bytes);
                        } else {
                            size_t active_bytes = (size_t)restore_len * HD * 2ull;
                            for (uint32_t kh = 0; kh < HK; ++kh) {
                                size_t dst_off = is_swa
                                    ? (((size_t)swa_sid * HK + kh) * snap_cap * HD * 2ull)
                                    : (((size_t)kh * global_kv_cap_ + (size_t)kv_blk * KV_BLOCK_TOK) * HD * 2ull);
                                mm_enc_copy_buf(ctx_, e.k_snap[l].buf, e.k_snap[l].offset + kh * snap_head_stride,
                                                k_cache_[l].buf, k_cache_[l].offset + dst_off, active_bytes);
                                mm_enc_copy_buf(ctx_, e.v_snap[l].buf, e.v_snap[l].offset + kh * snap_head_stride,
                                                v_cache_[l].buf, v_cache_[l].offset + dst_off, active_bytes);
                            }
                        }
                    }
                    if (has_dflash() && e.has_df_snap) {
                        size_t df_row_bytes = (size_t)GlimmerConfig::DF_KV_HEADS * 128ull * 2ull;
                        size_t df_slot_bytes = (size_t)GlimmerConfig::DF_KV_CAP * df_row_bytes;
                        size_t df_copy_bytes = (restore_len < GlimmerConfig::DF_KV_CAP)
                            ? ((size_t)restore_len * df_row_bytes) : df_slot_bytes;
                        for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
                            mm_enc_copy_buf(ctx_, e.df_k_snap[l].buf, e.df_k_snap[l].offset,
                                            df_k_ring_all_[l].buf, df_k_ring_all_[l].offset + (size_t)swa_sid * df_slot_bytes, df_copy_bytes);
                            mm_enc_copy_buf(ctx_, e.df_v_snap[l].buf, e.df_v_snap[l].offset,
                                            df_v_ring_all_[l].buf, df_v_ring_all_[l].offset + (size_t)swa_sid * df_slot_bytes, df_copy_bytes);
                        }
                    }
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    return e.len;
                }
            }
        }

        // 2. Move 37 R7: Longest SWA-Safe Sub-Prefix LCP across:
        //    (a) Zero-Copy Same-Slot Live KV (0.00ms DMA!)
        //    (b) Other Live Slots' KV (direct slot->slot GPU DMA)
        //    (c) prefix_pool_ entries (both exact-prefix & sub-prefix tail-edit!)
        uint32_t b_lim = (uint32_t)prompt_ids.size() - 1u; // always evaluate >= 1 fresh suffix token
        int best_kind = 0; // 0=none, 1=same_slot_zero_copy, 2=other_live_slot, 3=prefix_pool
        int best_idx = -1;
        uint32_t best_lcp = 0;

        // (a) & (b) Live slots (only when enabled & prompt >= 256 tokens; never during short batched prefill!)
        if (allow_live_slots && prompt_ids.size() >= 256u) {
            for (uint32_t s = 0; s < MAX_SLOTS; ++s) {
                const auto& m = live_slot_meta_[s];
                if (!m.valid || m.kv_len < 256u) continue;
                uint32_t lcp = compute_lcp(m.tokens, std::min<uint32_t>((uint32_t)m.tokens.size(), m.kv_len), prompt_ids, b_lim);
                if (lcp < MIN_PREFIX_LEN || !swa_lcp_safe(m.kv_len, lcp)) continue;
                bool is_same = (s == swa_sid && m.kv_blk == kv_blk);
                if (lcp > best_lcp || (lcp == best_lcp && is_same && best_kind != 1)) {
                    best_lcp = lcp;
                    best_kind = is_same ? 1 : 2;
                    best_idx = (int)s;
                }
            }
        }

        // (c) Prefix pool (sub-prefix LCP!)
        if (prefix_pool_ready_) {
            for (uint32_t i = 0; i < NUM_PREFIX_SLOTS; ++i) {
                const auto& e = prefix_pool_[i];
                if (e.len < MIN_PREFIX_LEN) continue;
                uint32_t e_kv = (e.kv_len >= e.len) ? e.kv_len : e.len;
                uint32_t lcp = compute_lcp(e.tokens, e.len, prompt_ids, b_lim);
                if (lcp < MIN_PREFIX_LEN || !swa_lcp_safe(e_kv, lcp)) continue;
                // Prefer same-slot zero-copy on tie; otherwise prefer strictly longer LCP
                if (lcp > best_lcp) {
                    best_lcp = lcp;
                    best_kind = 3;
                    best_idx = (int)i;
                }
            }
        }

        if (best_kind == 0 || best_idx < 0) return 0;

        // (a) ZERO-COPY SAME-SLOT HIT! KV is already in place at (swa_sid, kv_blk)!
        if (best_kind == 1) {
            const auto& m = live_slot_meta_[swa_sid];
            if (out_df_floor) {
                *out_df_floor = (has_dflash() && df_lcp_safe(m.kv_len, best_lcp)) ? m.df_ctx_floor : best_lcp;
            }
            return best_lcp;
        }

        // (b) DIRECT LIVE-SLOT GPU DMA (slot src_s -> packed_sid)
        if (best_kind == 2) {
            if (swa_sid < MAX_SLOTS) live_slot_meta_[swa_sid].valid = false;
            const auto& m = live_slot_meta_[best_idx];
            uint32_t src_swa = (uint32_t)best_idx;
            uint32_t src_blk = m.kv_blk;
            bool copy_df = has_dflash() && df_lcp_safe(m.kv_len, best_lcp);
            if (out_df_floor) *out_df_floor = copy_df ? m.df_ctx_floor : best_lcp;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
                bool is_swa = GlimmerConfig::is_sliding(l);
                uint32_t snap_cap = GlimmerConfig::SWA_CAP;
                if (is_swa && m.kv_len >= snap_cap) {
                    size_t slot_bytes = (size_t)HK * snap_cap * HD * 2ull;
                    mm_enc_copy_buf(ctx_, k_cache_[l].buf, k_cache_[l].offset + (size_t)src_swa * slot_bytes,
                                    k_cache_[l].buf, k_cache_[l].offset + (size_t)swa_sid * slot_bytes, slot_bytes);
                    mm_enc_copy_buf(ctx_, v_cache_[l].buf, v_cache_[l].offset + (size_t)src_swa * slot_bytes,
                                    v_cache_[l].buf, v_cache_[l].offset + (size_t)swa_sid * slot_bytes, slot_bytes);
                } else {
                    size_t active_bytes = (size_t)best_lcp * HD * 2ull;
                    for (uint32_t kh = 0; kh < HK; ++kh) {
                        size_t src_off = is_swa
                            ? (((size_t)src_swa * HK + kh) * snap_cap * HD * 2ull)
                            : (((size_t)kh * global_kv_cap_ + (size_t)src_blk * KV_BLOCK_TOK) * HD * 2ull);
                        size_t dst_off = is_swa
                            ? (((size_t)swa_sid * HK + kh) * snap_cap * HD * 2ull)
                            : (((size_t)kh * global_kv_cap_ + (size_t)kv_blk * KV_BLOCK_TOK) * HD * 2ull);
                        mm_enc_copy_buf(ctx_, k_cache_[l].buf, k_cache_[l].offset + src_off,
                                        k_cache_[l].buf, k_cache_[l].offset + dst_off, active_bytes);
                        mm_enc_copy_buf(ctx_, v_cache_[l].buf, v_cache_[l].offset + src_off,
                                        v_cache_[l].buf, v_cache_[l].offset + dst_off, active_bytes);
                    }
                }
            }
            if (copy_df) {
                size_t df_row_bytes = (size_t)GlimmerConfig::DF_KV_HEADS * 128ull * 2ull;
                size_t df_slot_bytes = (size_t)GlimmerConfig::DF_KV_CAP * df_row_bytes;
                size_t df_copy_bytes = (m.kv_len < GlimmerConfig::DF_KV_CAP) ? ((size_t)best_lcp * df_row_bytes) : df_slot_bytes;
                for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
                    mm_enc_copy_buf(ctx_, df_k_ring_all_[l].buf, df_k_ring_all_[l].offset + (size_t)src_swa * df_slot_bytes,
                                    df_k_ring_all_[l].buf, df_k_ring_all_[l].offset + (size_t)swa_sid * df_slot_bytes, df_copy_bytes);
                    mm_enc_copy_buf(ctx_, df_v_ring_all_[l].buf, df_v_ring_all_[l].offset + (size_t)src_swa * df_slot_bytes,
                                    df_v_ring_all_[l].buf, df_v_ring_all_[l].offset + (size_t)swa_sid * df_slot_bytes, df_copy_bytes);
                }
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            return best_lcp;
        }

        // (c) PREFIX-POOL LCP DMA (prefix_pool_[best_idx] -> packed_sid)
        if (swa_sid < MAX_SLOTS) live_slot_meta_[swa_sid].valid = false;
        auto& e = prefix_pool_[best_idx];
        uint32_t e_kv = (e.kv_len >= e.len) ? e.kv_len : e.len;
        bool copy_df = has_dflash() && e.has_df_snap && df_lcp_safe(e_kv, best_lcp);
        if (out_df_floor) *out_df_floor = copy_df ? e.df_ctx_floor : best_lcp;
        e.lru_tick = ++prefix_lru_tick_;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            bool is_swa = GlimmerConfig::is_sliding(l);
            uint32_t snap_cap = is_swa ? GlimmerConfig::SWA_CAP : e.global_cap;
            size_t snap_head_stride = (size_t)snap_cap * HD * 2ull;
            if (is_swa && e_kv >= snap_cap) {
                size_t slot_bytes = (size_t)HK * snap_cap * HD * 2ull;
                mm_enc_copy_buf(ctx_, e.k_snap[l].buf, e.k_snap[l].offset,
                                k_cache_[l].buf, k_cache_[l].offset + (size_t)swa_sid * slot_bytes, slot_bytes);
                mm_enc_copy_buf(ctx_, e.v_snap[l].buf, e.v_snap[l].offset,
                                v_cache_[l].buf, v_cache_[l].offset + (size_t)swa_sid * slot_bytes, slot_bytes);
            } else {
                size_t active_bytes = (size_t)best_lcp * HD * 2ull;
                for (uint32_t kh = 0; kh < HK; ++kh) {
                    size_t dst_off = is_swa
                        ? (((size_t)swa_sid * HK + kh) * snap_cap * HD * 2ull)
                        : (((size_t)kh * global_kv_cap_ + (size_t)kv_blk * KV_BLOCK_TOK) * HD * 2ull);
                    mm_enc_copy_buf(ctx_, e.k_snap[l].buf, e.k_snap[l].offset + kh * snap_head_stride,
                                    k_cache_[l].buf, k_cache_[l].offset + dst_off, active_bytes);
                    mm_enc_copy_buf(ctx_, e.v_snap[l].buf, e.v_snap[l].offset + kh * snap_head_stride,
                                    v_cache_[l].buf, v_cache_[l].offset + dst_off, active_bytes);
                }
            }
        }
        if (copy_df) {
            size_t df_row_bytes = (size_t)GlimmerConfig::DF_KV_HEADS * 128ull * 2ull;
            size_t df_slot_bytes = (size_t)GlimmerConfig::DF_KV_CAP * df_row_bytes;
            size_t df_copy_bytes = (e_kv < GlimmerConfig::DF_KV_CAP)
                ? ((size_t)best_lcp * df_row_bytes) : df_slot_bytes;
            for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, e.df_k_snap[l].buf, e.df_k_snap[l].offset,
                                df_k_ring_all_[l].buf, df_k_ring_all_[l].offset + (size_t)swa_sid * df_slot_bytes, df_copy_bytes);
                mm_enc_copy_buf(ctx_, e.df_v_snap[l].buf, e.df_v_snap[l].offset,
                                df_v_ring_all_[l].buf, df_v_ring_all_[l].offset + (size_t)swa_sid * df_slot_bytes, df_copy_bytes);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        return best_lcp;
    }

    void save_prefix_cache(uint32_t packed_sid, const std::vector<int32_t>& prompt_ids, uint32_t save_len,
                           bool store_first_tok = false, int32_t first_tok = -1,
                           bool save_df = false, uint32_t df_floor = 0u,
                           uint32_t kv_save_len = 0u,
                           const std::vector<int32_t>* burst_toks = nullptr) {
        sync_pending_gpu_on_cpu();
        uint32_t swa_sid = packed_sid & 0xFFu;
        uint32_t kv_blk  = packed_sid >> 8;
        if (save_len < MIN_PREFIX_LEN || save_len > prompt_ids.size() || save_len >= max_ctx_) return;
        uint32_t eff_kv_len = (kv_save_len >= save_len && kv_save_len < max_ctx_) ? kv_save_len : save_len;
        ensure_prefix_pool();
        bool do_df_snap = save_df && has_dflash();
        for (uint32_t i = 0; i < NUM_PREFIX_SLOTS; ++i) {
            if (prefix_pool_[i].len == save_len &&
                std::memcmp(prefix_pool_[i].tokens.data(), prompt_ids.data(), save_len * sizeof(int32_t)) == 0) {
                prefix_pool_[i].lru_tick = ++prefix_lru_tick_;
                if (store_first_tok && !prefix_pool_[i].has_first_tok) {
                    prefix_pool_[i].cached_first_tok = first_tok;
                    prefix_pool_[i].has_first_tok = true;
                }
                return;
            }
        }
        uint32_t victim = 0;
        if (eff_kv_len <= 256u && eff_kv_len <= prefix_pool_[0].global_cap) {
            // Pin slot 0 for short system-prompt checkpoints so 4K/16K/1M needles NEVER evict it!
            victim = 0u;
        } else {
            bool found = false;
            for (uint32_t i = 1; i < NUM_PREFIX_SLOTS; ++i) {
                if (prefix_pool_[i].global_cap < eff_kv_len) continue;
                if (!found || prefix_pool_[i].lru_tick < prefix_pool_[victim].lru_tick) {
                    victim = i;
                    found = true;
                }
            }
            if (!found) return;
        }
        auto& e = prefix_pool_[victim];
        e.tokens.assign(prompt_ids.begin(), prompt_ids.begin() + save_len);
        e.len = save_len;
        e.kv_len = eff_kv_len;
        e.lru_tick = ++prefix_lru_tick_;
        e.cached_first_tok = store_first_tok ? first_tok : -1;
        e.has_first_tok = store_first_tok;
        if (store_first_tok && burst_toks && !burst_toks->empty() && eff_kv_len >= save_len) {
            e.cached_burst_toks = *burst_toks;
        } else {
            e.cached_burst_toks.clear();
        }
        e.has_df_snap = do_df_snap;
        e.df_ctx_floor = do_df_snap ? df_floor : save_len;
        constexpr uint32_t HK = GlimmerConfig::HK, HD = GlimmerConfig::HD;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            bool is_swa = GlimmerConfig::is_sliding(l);
            uint32_t snap_cap = is_swa ? GlimmerConfig::SWA_CAP : e.global_cap;
            size_t snap_head_stride = (size_t)snap_cap * HD * 2ull;
            if (is_swa && eff_kv_len >= snap_cap) {
                size_t slot_bytes = (size_t)HK * snap_cap * HD * 2ull;
                mm_enc_copy_buf(ctx_, k_cache_[l].buf, k_cache_[l].offset + (size_t)swa_sid * slot_bytes,
                                e.k_snap[l].buf, e.k_snap[l].offset, slot_bytes);
                mm_enc_copy_buf(ctx_, v_cache_[l].buf, v_cache_[l].offset + (size_t)swa_sid * slot_bytes,
                                e.v_snap[l].buf, e.v_snap[l].offset, slot_bytes);
            } else {
                size_t active_bytes = (size_t)eff_kv_len * HD * 2ull;
                for (uint32_t kh = 0; kh < HK; ++kh) {
                    size_t src_off = is_swa
                        ? (((size_t)swa_sid * HK + kh) * snap_cap * HD * 2ull)
                        : (((size_t)kh * global_kv_cap_ + (size_t)kv_blk * KV_BLOCK_TOK) * HD * 2ull);
                    mm_enc_copy_buf(ctx_, k_cache_[l].buf, k_cache_[l].offset + src_off,
                                    e.k_snap[l].buf, e.k_snap[l].offset + kh * snap_head_stride, active_bytes);
                    mm_enc_copy_buf(ctx_, v_cache_[l].buf, v_cache_[l].offset + src_off,
                                    e.v_snap[l].buf, e.v_snap[l].offset + kh * snap_head_stride, active_bytes);
                }
            }
        }
        if (do_df_snap) {
            size_t df_row_bytes = (size_t)GlimmerConfig::DF_KV_HEADS * 128ull * 2ull;
            size_t df_slot_bytes = (size_t)GlimmerConfig::DF_KV_CAP * df_row_bytes;
            size_t df_copy_bytes = (eff_kv_len < GlimmerConfig::DF_KV_CAP)
                ? ((size_t)eff_kv_len * df_row_bytes)
                : df_slot_bytes;
            for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, df_k_ring_all_[l].buf, df_k_ring_all_[l].offset + (size_t)swa_sid * df_slot_bytes,
                                e.df_k_snap[l].buf, e.df_k_snap[l].offset, df_copy_bytes);
                mm_enc_copy_buf(ctx_, df_v_ring_all_[l].buf, df_v_ring_all_[l].offset + (size_t)swa_sid * df_slot_bytes,
                                e.df_v_snap[l].buf, e.df_v_snap[l].offset, df_copy_bytes);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // Prefill a single slot (with automatic system-prompt + long-prompt prefix cache restore & emit-before-save!).
    bool prefill_slot(ActiveSlot& st, const std::vector<int32_t>& prompt_ids, bool use_dflash,
                      std::function<void(const int32_t*, int, int, double)> on_first_tokens = nullptr,
                      const std::atomic<bool>* cancel_flag = nullptr) {
        uint32_t s_mctx = st.slot_max_ctx(max_ctx_);
        if (prompt_ids.empty() || prompt_ids.size() >= s_mctx) return false;
        auto t0 = std::chrono::steady_clock::now();
        uint32_t total_p = (uint32_t)prompt_ids.size();
        bool allow_exact = (st.sp.temperature <= 0.0f && st.sp.rep_penalty == 1.0f);
        int32_t exact_tok = -1;
        uint32_t restored_df_floor = 0u;
        std::vector<int32_t> exact_burst;
        uint32_t restored_kv_len = 0u;
        uint32_t cached = restore_prefix_cache(st.packed_sid(), prompt_ids, allow_exact, &exact_tok,
                                               &restored_df_floor, &exact_burst, &restored_kv_len, true,
                                               st.slot_max_ctx(max_ctx_));
        bool do_df = use_dflash && has_dflash();

        // Move 37 R6: Zero-Cost Exact-Repeat Warm Hit (T=0): replays prefill + Step-1 deterministic burst
        // (including hidden channel header + first visible tokens!) in ~3-8 ms (~400-1400x over cold!)
        if (cached == total_p && exact_tok >= 0) {
            double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            st.prompt_len = total_p;
            st.pld_cooldown = 0u;
            st.pld_streak = 0u;
            st.defer_prefix_save = false;
            st.df_ctx_floor = restored_df_floor;
            st.df_pending_n = 0;
            st.df_has_taps_from_prefill = false;

            if (!exact_burst.empty() && restored_kv_len >= total_p) {
                int n_emit = std::min<int>((int)exact_burst.size(), st.max_new_tokens);
                bool hit_eos = false;
                int actual_n = 0;
                for (int i = 0; i < n_emit; ++i) {
                    int32_t t = exact_burst[i];
                    st.history.push_back(t);
                    st.emitted += 1;
                    actual_n += 1;
                    if (is_eos_token(t)) { hit_eos = true; break; }
                }
                st.pos = restored_kv_len;
                st.df_pending_pos = restored_kv_len;
                st.last_tok = exact_burst[std::max(0, actual_n - 1)];
                st.done = hit_eos || st.emitted >= st.max_new_tokens ||
                          (actual_n < (int)exact_burst.size()) || st.pos + 2 >= s_mctx;
                if (on_first_tokens) on_first_tokens(exact_burst.data(), actual_n, (int)cached, pf_ms);
                return true;
            }
            st.pos = total_p;
            st.df_pending_pos = total_p;
            st.last_tok = exact_tok;
            st.history.push_back(exact_tok);
            st.emitted = 1;
            st.done = is_eos_token(exact_tok) || st.emitted >= st.max_new_tokens;
            if (on_first_tokens) on_first_tokens(&exact_tok, 1, (int)cached, pf_ms);
            return true;
        }

        // Checkpoint strategy:
        //  1) Long prompts (>= 512): save 16-aligned ((total_p - 1) & ~15) checkpoint.
        //  2) Short chat prompts (< 512) with uncached Meta system prompt (<|eot|> at 64..256):
        //     save the system-prompt boundary (146 tok) + DFlash-2 ring so every subsequent c1/c4/c8 skips 79% of prefill!
        uint32_t save_ckpt = 0;
        bool save_ckpt_df = false;
        // Avoid redundant mid-prefill split + double 1.43GB KV snapshot on greedy prompts (>=512):
        // post-emit save_prefix_cache(total_p, store_ft=true) already caches the exact full prompt!
        if (total_p >= 512 && (st.sp.temperature > 0.0f || st.sp.rep_penalty != 1.0f) && cached < ((total_p - 1u) & ~15u)) {
            save_ckpt = (total_p - 1u) & ~15u;
            if (save_ckpt < 256) save_ckpt = 0;
        } else if (total_p < 512 && cached == 0) {
            save_ckpt = find_sys_eot(prompt_ids);
            save_ckpt_df = (save_ckpt > 0u) && do_df;
        }
        st.df_ctx_floor = (cached > 0) ? restored_df_floor : 0u;

        int32_t first_tok = -1;
        bool saved_mid = false;
        // Move 37 R7: Copy full prompt_ids into tok_ids_buf_ ONCE and chain multi-chunk prefill on GPU via MTL4 waitForEvent!
        std::memcpy(tok_ids_buf_.cpu_ptr, prompt_ids.data(), total_p * sizeof(int32_t));
        uint64_t chain_ticket = 0ull;
        for (uint32_t off = cached; off < total_p; ) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                if (chain_ticket != 0ull) { mm_event_wait_cpu(ctx_, chain_ticket); chain_ticket = 0ull; }
                if (st.slot < MAX_SLOTS) live_slot_meta_[st.slot].valid = false;
                return false;
            }
            uint32_t rem = total_p - off;
            // Adaptive long-context chunk sizing keeps every Metal CB <= ~1.2s at 256K-1M (zero GPU watchdog risk!)
            // while remaining 100% identical to baseline (pf_chunk_=1920) for <= 64K prompts.
            uint32_t eff_pf_chunk = pf_chunk_;
            if (off >= 524288u)      eff_pf_chunk = std::min(eff_pf_chunk, 384u);
            else if (off >= 262144u) eff_pf_chunk = std::min(eff_pf_chunk, 512u);
            else if (off >= 65536u)  eff_pf_chunk = std::min(eff_pf_chunk, 1024u);
            uint32_t n_chunks = (rem + eff_pf_chunk - 1u) / eff_pf_chunk;
            uint32_t chunk = (n_chunks <= 1u) ? rem
                           : std::min(rem, (((rem + n_chunks - 1u) / n_chunks) + 63u) & ~63u);
            if (!saved_mid && save_ckpt > off && save_ckpt < off + chunk && save_ckpt < total_p) {
                chunk = save_ckpt - off;
            }
            bool is_last = (off + chunk == total_p);
            bool is_sys_chunk = (!saved_mid && save_ckpt_df && off + chunk == save_ckpt && !is_last);
            bool will_save_mid = (!saved_mid && save_ckpt > 0 && off + chunk == save_ckpt && !is_last);
            bool cap = do_df && (is_last || is_sys_chunk);
            uint32_t cap_rows = (is_last && !is_sys_chunk && pf_tap_cap_ > 0u && chunk > pf_tap_cap_ && total_p >= 512u)
                                ? pf_tap_cap_ : 0u;

            if (!is_last && !is_sys_chunk && !will_save_mid) {
                // Async GPU-chained prefill chunk: CPU encodes next chunk while GPU executes current chunk (0 bubble!)
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                encode_embed(chunk, off);
                for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
                    encode_layer(l, chunk, st.packed_sid(), off, false, false, 0u, false, false, 0u);
                }
                mm_enc_end(ctx_);
                if (chain_ticket != 0ull) mm_queue_wait_event(ctx_, chain_ticket);
                chain_ticket = mm_cmd_submit_signal(ctx_);
            } else {
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                encode_embed(chunk, off);
                for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
                    encode_layer(l, chunk, st.packed_sid(), off, false, cap, 0u, false, false, cap_rows);
                }
                if (is_last) {
                    uint32_t tk = (st.sp.temperature > 0.0f && can_use_gpu_topk(st.sp)) ? (uint32_t)st.sp.top_k : 0u;
                    bool run_am = (st.sp.temperature <= 0.0f);
                    encode_lm_head(1u, chunk - 1u, false);
                    if (tk > 0u) encode_topk_f32(1u, tk);
                    else if (run_am) encode_argmax(1u);
                }
                mm_enc_end(ctx_);
                if (chain_ticket != 0ull) { mm_queue_wait_event(ctx_, chain_ticket); chain_ticket = 0ull; }
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (is_last) {
                    if (st.sp.temperature > 0.0f) {
                        uint32_t tk = can_use_gpu_topk(st.sp) ? (uint32_t)st.sp.top_k : 0u;
                        first_tok = (tk > 0u)
                            ? sample_from_gpu_topk(0u, tk, st.sp, st.rng)
                            : sample_from_logits(static_cast<const float*>(logits_buf_.cpu_ptr), st.sp, st.history, st.rng);
                    } else {
                        first_tok = static_cast<const int32_t*>(argmax_tok_buf_.cpu_ptr)[0];
                    }
                }
            }

            if (is_sys_chunk) {
                dflash_ingest_ctx(st.slot, off, chunk);
                st.df_ctx_floor = 0u;
            } else if (cap) {
                uint32_t cap_off = (cap_rows > 0u) ? (off + chunk - cap_rows) : off;
                uint32_t cap_n   = (cap_rows > 0u) ? cap_rows : chunk;
                bool contiguous_df = (cap_rows == 0u) && ((off == cached) || (saved_mid && save_ckpt_df && off == save_ckpt));
                if (!contiguous_df) st.df_ctx_floor = cap_off;
                st.df_pending_pos = cap_off;
                st.df_pending_n   = cap_n;
                st.df_has_taps_from_prefill = true;
            }
            off += chunk;
            if (will_save_mid) {
                save_prefix_cache(st.packed_sid(), prompt_ids, save_ckpt, false, -1, save_ckpt_df, 0u);
                saved_mid = true;
            }
        }

        auto t_pf = std::chrono::steady_clock::now();
        double pf_ms = std::chrono::duration<double, std::milli>(t_pf - t0).count();

        st.pos = total_p;
        st.prompt_len = total_p;
        st.pld_cooldown = 0u;
        st.pld_streak = 0u;
        st.defer_prefix_save = false;
        st.last_tok = first_tok;
        st.history.push_back(first_tok);
        st.emitted = 1;
        st.done = is_eos_token(first_tok) || st.emitted >= st.max_new_tokens;

        // Emit first token IMMEDIATELY before post-prefill DFlash tap ingest & prefix snapshot!
        if (on_first_tokens) on_first_tokens(&first_tok, 1, (int)cached, pf_ms);

        // Move 37 R7: Keep df_pending_n when deferring prefix save so Step 1 fuses ingest+propose into ONE CB!
        bool will_defer = (total_p >= 256 && cached < total_p && !st.done && st.history.size() >= total_p);
        if (do_df && st.df_pending_n > 0 && !will_defer) {
            dflash_ingest_ctx(st.slot, st.df_pending_pos, st.df_pending_n);
            st.df_pending_n = 0;
            st.df_has_taps_from_prefill = false;
        }
        record_live_slot_kv(st);

        if (total_p >= 256 && cached < total_p) {
            bool store_ft = (st.sp.temperature <= 0.0f && st.sp.rep_penalty == 1.0f);
            if (will_defer) {
                // Move 37 R5/R6: Defer prefix KV snapshot until AFTER Step 1 emits the first visible token!
                // Captures both prompt KV [0..total_p) (for sub-prefix multi-turn) AND Step-1 burst KV + tokens
                // (for ~3-8 ms zero-cost exact-repeat warm cache across hidden channel header!).
                st.defer_prefix_save = true;
                st.defer_save_len = total_p;
                st.defer_first_tok = first_tok;
                st.defer_store_ft = store_ft;
                st.defer_save_df = do_df;
                st.defer_df_floor = st.df_ctx_floor;
            } else {
                save_prefix_cache(st.packed_sid(), prompt_ids, total_p, store_ft, first_tok, do_df, st.df_ctx_floor);
            }
        }
        return true;
    }

    void flush_deferred_prefix_save(ActiveSlot& st) {
        if (!st.defer_prefix_save) return;
        st.defer_prefix_save = false;
        if (st.history.size() >= st.defer_save_len) {
            bool can_burst = st.defer_store_ft && st.pos >= st.defer_save_len &&
                             (st.pos - st.defer_save_len) <= 32u && st.pos < max_ctx_ &&
                             st.history.size() > st.defer_save_len;
            if (can_burst && st.defer_save_df && st.df_pending_n > 0 && has_dflash()) {
                dflash_ingest_ctx(st.slot, st.df_pending_pos, st.df_pending_n);
                st.df_pending_n = 0;
                st.df_has_taps_from_prefill = false;
            }
            std::vector<int32_t> burst;
            uint32_t kv_len = st.defer_save_len;
            if (can_burst) {
                burst.assign(st.history.begin() + st.defer_save_len, st.history.end());
                kv_len = st.pos;
            }
            save_prefix_cache(st.packed_sid(), st.history, st.defer_save_len,
                              st.defer_store_ft, st.defer_first_tok,
                              st.defer_save_df, st.defer_df_floor,
                              kv_len, can_burst ? &burst : nullptr);
        }
    }

    // Multi-slot batched short-prompt prefill with shared-prefix factor-out + DMA restore!
    // Factors out any shared uncached system prompt (146 tok) ONCE, restores all slots via 0.1ms GPU DMA,
    // then batches ONLY the ~35-48 user suffix tokens across all 2..8 slots in ONE GPU pass!
    bool prefill_batch_cached(
        const std::vector<ActiveSlot*>& slots,
        const std::vector<const std::vector<int32_t>*>& prompts,
        bool use_dflash,
        std::function<void(size_t, int32_t, int, double)> on_first_token = nullptr
    ) {
        const size_t ns = slots.size();
        if (ns < 2 || ns > MAX_SLOTS || prompts.size() != ns) return false;
        auto t0 = std::chrono::steady_clock::now();
        bool do_df = use_dflash && has_dflash();

        // 1. If uncached and all prompts share a common <|eot|> system prompt (64..256 tok), prefill it ONCE!
        if (!has_partial_prefix_hit(*prompts[0])) {
            uint32_t sys_len = find_sys_eot(*prompts[0]);
            if (sys_len >= MIN_PREFIX_LEN) {
                bool all_match = true;
                for (size_t i = 1; i < ns; ++i) {
                    if (prompts[i]->size() <= sys_len ||
                        std::memcmp(prompts[i]->data(), prompts[0]->data(), sys_len * sizeof(int32_t)) != 0) {
                        all_match = false;
                        break;
                    }
                }
                if (all_match) {
                    forward_single(slots[0]->packed_sid(), 0u, prompts[0]->data(), sys_len, false, do_df, false);
                    if (do_df) dflash_ingest_ctx(slots[0]->slot, 0u, sys_len);
                    save_prefix_cache(slots[0]->packed_sid(), *prompts[0], sys_len, false, -1, do_df, 0u);
                }
            }
        }

        // 2. Restore each slot's best partial prefix via ~0.1ms GPU DMA & auto-chunk into MAX_B-safe sub-batches (c2..c64!)
        uint32_t plens[MAX_SLOTS];
        uint32_t cached_lens[MAX_SLOTS];
        uint32_t df_floors[MAX_SLOTS];
        for (size_t i = 0; i < ns; ++i) {
            if (slots[i]->slot < MAX_SLOTS) live_slot_meta_[slots[i]->slot].valid = false;
            uint32_t pl = (uint32_t)prompts[i]->size();
            if (pl == 0 || pl >= slots[i]->slot_max_ctx(max_ctx_)) return false;
            plens[i] = pl;
            uint32_t df_fl = 0u;
            uint32_t c_len = restore_prefix_cache(slots[i]->packed_sid(), *prompts[i], false, nullptr, &df_fl, nullptr, nullptr, false);
            if (c_len >= pl) c_len = 0u;
            cached_lens[i] = c_len;
            df_floors[i] = (c_len > 0u) ? df_fl : 0u;
        }

        constexpr uint32_t H = GlimmerConfig::H;
        constexpr uint32_t V = GlimmerConfig::VOCAB_SIZE;
        size_t s0 = 0;
        while (s0 < ns) {
            sync_pending_gpu_on_cpu();
            uint32_t B_tot = 0;
            uint32_t last_rows[MAX_SLOTS];
            int32_t*  tok_p = static_cast<int32_t*>(tok_ids_buf_.cpu_ptr);
            uint32_t* sid_p = static_cast<uint32_t*>(batch_slots_buf_.cpu_ptr);
            uint32_t* pos_p = static_cast<uint32_t*>(batch_pos_buf_.cpu_ptr);
            bool all_greedy = true;
            uint32_t max_tk = 0u;
            bool all_gpu_topk = true;
            size_t s1 = s0;
            while (s1 < ns) {
                uint32_t rem = plens[s1] - cached_lens[s1];
                if (s1 > s0 && (B_tot + rem > MAX_B || (s1 - s0) >= 64u)) break;
                if (rem > MAX_B) return false;
                for (uint32_t j = 0; j < rem; ++j) {
                    tok_p[B_tot + j] = (*prompts[s1])[cached_lens[s1] + j];
                    sid_p[B_tot + j] = slots[s1]->packed_sid();
                    pos_p[B_tot + j] = cached_lens[s1] + j;
                }
                B_tot += rem;
                last_rows[s1 - s0] = B_tot - 1u;
                if (slots[s1]->sp.temperature > 0.0f) {
                    all_greedy = false;
                    if (can_use_gpu_topk(slots[s1]->sp)) max_tk = std::max(max_tk, (uint32_t)slots[s1]->sp.top_k);
                    else all_gpu_topk = false;
                }
                ++s1;
            }
            size_t sub_n = s1 - s0;
            uint32_t run_tk = (!all_greedy && all_gpu_topk && max_tk >= 1u && max_tk <= 64u) ? max_tk : 0u;
            bool run_argmax = all_greedy;

            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            in_batched_prefill_ = true;
            encode_embed(B_tot);
            for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
                encode_layer(l, B_tot, 0u, 0u, true, do_df, 0u, false, false);
            }
            in_batched_prefill_ = false;
            for (size_t k = 0; k < sub_n; ++k) {
                mm_enc_copy_buf(ctx_, x_norm_buf_.buf, x_norm_buf_.offset + (size_t)last_rows[k] * H * 2ull,
                                branch_buf_.buf, branch_buf_.offset + (size_t)k * H * 2ull,
                                (size_t)H * 2ull);
            }
            mm_enc_barrier(ctx_);
            encode_bf16_linear(branch_buf_.gpu_addr, weights_.lm_head.gpu_addr, logits_buf_.gpu_addr, (uint32_t)sub_n, V, H, false, true, false);
            mm_enc_barrier(ctx_);
            if (run_tk > 0u) encode_topk_f32((uint32_t)sub_n, run_tk);
            else if (run_argmax) encode_argmax((uint32_t)sub_n);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            for (size_t k = 0; k < sub_n; ++k) {
                size_t i = s0 + k;
                auto& st = *slots[i];
                int32_t first_tok = -1;
                if (st.sp.temperature <= 0.0f) {
                    first_tok = argmax_host_or_gpu((uint32_t)k, run_argmax);
                } else if (run_tk > 0u && can_use_gpu_topk(st.sp) && (uint32_t)st.sp.top_k <= run_tk) {
                    first_tok = sample_from_gpu_topk((uint32_t)k, run_tk, st.sp, st.rng);
                } else {
                    first_tok = sample_from_logits(static_cast<const float*>(logits_buf_.cpu_ptr) + k * V,
                                                   st.sp, st.history, st.rng);
                }
                st.pos = plens[i];
                st.prompt_len = plens[i];
                st.pld_cooldown = 0u;
                st.pld_streak = 0u;
                st.defer_prefix_save = false;
                st.df_ctx_floor = df_floors[i];
                st.df_pending_pos = 0u;
                st.df_pending_n = 0u;
                st.df_has_taps_from_prefill = false;
                st.last_tok = first_tok;
                st.history.push_back(first_tok);
                st.emitted = 1;
                st.done = is_eos_token(first_tok) || st.emitted >= st.max_new_tokens;
                record_live_slot_kv(st);
                if (on_first_token) on_first_token(i, first_tok, (int)cached_lens[i], pf_ms);
            }

            if (do_df) {
                std::vector<uint32_t> g_rows(B_tot), g_sids(B_tot), g_poss(B_tot);
                uint32_t idx = 0;
                for (size_t k = 0; k < sub_n; ++k) {
                    size_t i = s0 + k;
                    uint32_t rem = plens[i] - cached_lens[i];
                    for (uint32_t j = 0; j < rem; ++j) {
                        g_rows[idx] = idx;
                        g_sids[idx] = slots[i]->slot;
                        g_poss[idx] = cached_lens[i] + j;
                        ++idx;
                    }
                }
                dflash_ingest_scatter_batch(g_rows.data(), g_sids.data(), g_poss.data(), B_tot, (s1 == ns));
            }
            s0 = s1;
        }
        return true;
    }

    // One speculative (or pure AR) decode step for a single active slot.
    // Appends emitted tokens into `emitted_out`.
    void step_decode_single(ActiveSlot& st, bool use_dflash, std::vector<int32_t>& emitted_out) {
        emitted_out.clear();
        if (st.done) return;
        uint32_t s_mctx = st.slot_max_ctx(max_ctx_);
        bool do_df = use_dflash && has_dflash();
        if (!do_df) {
            int32_t tok = -1;
            if (st.sp.temperature <= 0.0f) {
                tok = forward_single(st.packed_sid(), st.pos, &st.last_tok, 1, false, false, true);
            } else {
                uint32_t tk = can_use_gpu_topk(st.sp) ? (uint32_t)st.sp.top_k : 0u;
                forward_single(st.packed_sid(), st.pos, &st.last_tok, 1, false, false, false, tk);
                tok = (tk > 0u)
                    ? sample_from_gpu_topk(0u, tk, st.sp, st.rng)
                    : sample_from_logits(static_cast<const float*>(logits_buf_.cpu_ptr), st.sp, st.history, st.rng);
            }
            st.pos += 1;
            st.last_tok = tok;
            st.history.push_back(tok);
            st.emitted += 1;
            emitted_out.push_back(tok);
            if (is_eos_token(tok) || st.emitted >= st.max_new_tokens || st.pos + 1 >= s_mctx) st.done = true;
            record_live_slot_kv(st);
            return;
        }

        uint32_t rem = (uint32_t)std::max(0, st.max_new_tokens - st.emitted);
        if (rem == 0) { st.done = true; return; }
        bool is_stoch = (st.sp.temperature > 0.0f);
        // Move 37 R7: Keep c1 greedy on NAX (k_max>=8) even on final 1..7 tokens so c1==c4==c8==c16==c32==c64!
        uint32_t k_max = (is_ultra_ && bit_exact_c64_ && !is_stoch)
            ? (uint32_t)df_k_
            : std::min<uint32_t>((uint32_t)df_k_, rem);
        if (st.pos + k_max + 2 >= s_mctx) k_max = (st.pos + 3 < s_mctx) ? (s_mctx - st.pos - 3) : 0;
        if (k_max == 0) { st.done = true; return; }

        // Move 37 R6: Edit-Boundary >=10-Gram Cooldown-Bypass + Longest-Suffix (16,12,10,8,6-gram)
        // Escalating K=15->31->63->127 (B=128!) Lossless Prompt-Only PLD Hybrid (0.005ms draft, 100% lossless!)
        // Scans ONLY the original prompt [0..prompt_len) (never self-generated tokens -> zero false hits on math/prose!).
        if (st.pld_cooldown > 0u) --st.pld_cooldown;
        if (ngram_en_ && !is_stoch && k_max >= 4u &&
            st.prompt_len >= 12u && st.history.size() >= 8u) {
            size_t hlen = st.history.size();
            size_t plen = std::min<size_t>((size_t)st.prompt_len, hlen);
            const int32_t* hptr = st.history.data();
            int64_t match_pos = -1;
            size_t  match_ng = 0u;
            bool in_cd = (st.pld_cooldown > 0u);
            // During cooldown, ONLY high-confidence >=10-gram edit-boundary matches bypass cooldown immediately!
            const size_t ngs_full[5] = {16u, 12u, 10u, 8u, 6u};
            size_t n_try = in_cd ? 3u : 5u;
            for (size_t ni = 0; ni < n_try; ++ni) {
                size_t ng = ngs_full[ni];
                if (plen < ng + 4u || hlen < ng) continue;
                const int32_t* tail = hptr + hlen - ng;
                size_t scan_lo = (plen > 8192u) ? (plen - 8192u) : 0u;
                for (int64_t p = (int64_t)plen - (int64_t)ng - 4; p >= (int64_t)scan_lo; --p) {
                    bool eq = true;
                    for (int64_t q = (int64_t)ng - 1; q >= 0; --q) {
                        if (hptr[p + q] != tail[q]) { eq = false; break; }
                    }
                    if (eq) { match_pos = p + (int64_t)ng; match_ng = ng; break; }
                }
                if (match_pos >= 0) break;
            }
            if (match_pos >= 0 && (size_t)match_pos < plen) {
                if (in_cd && match_ng >= 10u) {
                    // Instant post-edit recovery: jump straight back to K=63!
                    st.pld_cooldown = 0u;
                    if (st.pld_streak < 2u) st.pld_streak = 2u;
                }
                // Flush any pending DFlash taps first so ring stays 100% contiguous before we overwrite tap_buf_
                if (st.df_pending_n > 0) {
                    dflash_ingest_ctx(st.slot, st.df_pending_pos, st.df_pending_n);
                    st.df_pending_n = 0;
                }
                // Move 37 R6: Escalating K=15 -> 31 -> 63 -> 127 (B=128 on Ultra: 85.5ms = 1,497 tok/s verify!)
                uint32_t pld_cap = (st.pld_streak >= 3u && is_ultra_) ? 127u
                                 : ((st.pld_streak >= 2u && is_ultra_) ? 63u
                                 : ((st.pld_streak >= 1u) ? 31u : 15u));
                if (match_ng >= 12u && is_ultra_ && pld_cap < 63u) pld_cap = 63u;
                uint32_t room_ng = (st.pos + 3u < s_mctx) ? (s_mctx - st.pos - 3u) : 0u;
                uint32_t k_ng = std::min<uint32_t>(std::min<uint32_t>(std::min<uint32_t>(rem, pld_cap), room_ng),
                                                   (uint32_t)(plen - (size_t)match_pos));
                if (k_ng == 0u) k_ng = 1u;
                int32_t ng_draft[128], ng_ver[128];
                ng_ver[0] = st.last_tok;
                for (uint32_t j = 0; j < k_ng; ++j) {
                    ng_draft[j] = hptr[(size_t)match_pos + j];
                    ng_ver[j + 1u] = ng_draft[j];
                }
                uint32_t vB_ng = k_ng + 1u;
                auto tv0 = std::chrono::steady_clock::now();
                forward_single(st.packed_sid(), st.pos, ng_ver, vB_ng, true, true, true, 0u);
                auto tv1 = std::chrono::steady_clock::now();
                st.verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

                uint32_t n_acc = 0;
                int32_t bonus = -1;
                verify_and_accept_row(st, ng_draft, k_ng, 0, n_acc, bonus, true, 0u);
                if (n_acc >= 32u) st.pld_streak = 3u;
                else if (n_acc >= 16u) st.pld_streak = 2u;
                else if (n_acc >= 8u) st.pld_streak = 1u;
                else { st.pld_streak = 0u; if (n_acc < 2u) st.pld_cooldown = 4u; }
                st.spec_steps += 1;
                st.spec_drafted += (int)k_ng;
                st.spec_accepted += (int)n_acc;
                spec_counters_.cycles += 1;
                spec_counters_.proposed += k_ng;
                spec_counters_.accepted += n_acc;
                spec_counters_.emitted += (n_acc + 1u);
                pld_hits_ += 1;

                for (uint32_t i = 0; i < n_acc; ++i) {
                    st.history.push_back(ng_draft[i]);
                    st.emitted += 1;
                    emitted_out.push_back(ng_draft[i]);
                    if (is_eos_token(ng_draft[i]) || st.emitted >= st.max_new_tokens) { st.done = true; break; }
                }
                if (!st.done) {
                    st.history.push_back(bonus);
                    st.emitted += 1;
                    emitted_out.push_back(bonus);
                    if (is_eos_token(bonus) || st.emitted >= st.max_new_tokens) st.done = true;
                }
                st.df_pending_pos = st.pos;
                st.df_pending_n   = n_acc + 1u;
                st.pos           += n_acc + 1u;
                st.last_tok       = bonus;
                if (st.pos + 2 >= s_mctx) st.done = true;
                record_live_slot_kv(st);
                return;
            }
        }

        int32_t draft_toks[24];
        auto td0 = std::chrono::steady_clock::now();
        dflash_ingest_and_propose(st.slot, st.df_pending_pos, st.df_pending_n, st.pos, st.df_ctx_floor,
                                  st.last_tok, draft_toks, k_max);
        auto td1 = std::chrono::steady_clock::now();
        double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        st.draft_ms += d_ms;

        const float*   q4p = static_cast<const float*>(df_top4_probs_buf_.cpu_ptr);
        const int32_t* q4i = static_cast<const int32_t*>(df_top4_ids_buf_.cpu_ptr);
        // Move 37 R7: True Exact Leviathan-Chen Speculative Sampling at T>0 (d_j ~ q_top4(T), min(1, p/q), residual max(0, p-q)!)
        bool use_lc_c1 = is_stoch && (lc_stoch_mode_ == 1) && can_use_gpu_topk(st.sp);
        int32_t lc_q_ids[24][4] = {};
        float   lc_q_probs[24][4] = {};
        float   lc_q_sel[24] = {};
        if (use_lc_c1) {
            for (uint32_t j = 0; j < k_max; ++j) {
                sample_draft_q4(q4i + j * 4u, q4p + j * 4u, st.sp.temperature, st.rng,
                                lc_q_ids[j], lc_q_probs[j], draft_toks[j], lc_q_sel[j]);
            }
        }
        double cal = is_stoch ? cal_tp_ema_ : cal_t0_ema_;

        double S[24];
        S[0] = 1.0;
        double E_lin[24];
        E_lin[0] = 1.0;
        for (uint32_t j = 0; j < k_max; ++j) {
            double pm = use_lc_c1
                ? std::clamp((double)(q4p[j * 4u + 0u] + q4p[j * 4u + 1u] + q4p[j * 4u + 2u] + q4p[j * 4u + 3u]) * cal, 0.05, 0.995)
                : std::clamp((double)q4p[j * 4u + 0u] * cal, 0.01, 0.995);
            S[j + 1] = S[j] * pm;
            E_lin[j + 1] = E_lin[j] + S[j + 1];
        }

        // At pos >= 32K, prefer linear DFlash-2 verify so global attention uses NAX Split-KV FlashAttention
        // (16x-32x less KV DRAM traffic than scalar 8-SG tree SDPA at 256K-1M context!).
        bool allow_cat = caterpillar_en_ && (st.pos < 32768u);
        struct CatCand { uint32_t par; int32_t tok; double gain; };
        CatCand cands_all[72];
        uint32_t n_cand_all = 0;
        if (allow_cat && rem >= 2u) {
            for (uint32_t j = 0; j < k_max; ++j) {
                if (st.pos + j + 2u >= s_mctx) break;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    int32_t tk = q4i[j * 4u + r];
                    float   pr = q4p[j * 4u + r];
                    if (pr < 0.015f || tk == draft_toks[j]) continue;
                    double g = S[j] * std::clamp((double)pr * cal, 0.0, 0.90);
                    cands_all[n_cand_all++] = {j, tk, g};
                }
            }
            std::sort(cands_all, cands_all + n_cand_all, [](const CatCand& a, const CatCand& b) { return a.gain > b.gain; });
        }

        // Helper: compute optimal Caterpillar leaves restricted to parents < K_chain, up to max_leaves!
        auto eval_cat_gain = [&](uint32_t k_chain, uint32_t max_leaves, uint32_t& out_cnt) -> double {
            out_cnt = 0;
            double g = 0.0;
            for (uint32_t i = 0; i < n_cand_all && out_cnt < max_leaves; ++i) {
                if (cands_all[i].par < k_chain) { g += cands_all[i].gain; ++out_cnt; }
            }
            return g;
        };

        uint32_t chosen_k = k_max;
        uint32_t n_alt = 0u;
        double best_rate = -1.0;
        bool use_bayes_c1 = bayes_prune_en_ && (is_ultra_ || is_stoch || st.pos >= 1024u);
        if (use_bayes_c1) {
            auto consider = [&](uint32_t kc, uint32_t max_l, double t_ver) {
                if (kc == 0 || kc > k_max) return;
                uint32_t nl = 0;
                double cg = (allow_cat && max_l > 0u) ? eval_cat_gain(kc, max_l, nl) : 0.0;
                double rate = (E_lin[kc] + cg) / std::max(t_draft_ema_ + t_ver, 1.0);
                if (rate > best_rate) { best_rate = rate; chosen_k = kc; n_alt = nl; }
            };
            // Move 37 R5: On Step 1 of long-context prompts (pos >= 1024, hidden channel header 'to=self<|message|>'),
            // cap verify to B<=8 (56.2ms @ 941 GB/s, fastest multi-token GEMV on M5 Ultra!) to minimize cold & warm TTFT!
            bool fast_first_ttft = (st.emitted == 1 && st.pos >= 1024u && is_ultra_);
            // Move 37 R6: On M5 Ultra (after Step 1), stay in uniform M=9..64 NAX (p_sk_m64_n128_4sg_ +
            // p_gu_silu_nax_m64_ + p_nax_64x128_ + 0-ULP leaf SDPA) rather than B<=8 scalar gemv_mb8:
            // lifts BOTH c1 T=0 & c1 T=0.6 median (+3-5%) AND guarantees 0-ULP 4/4 bit-exact c1 == c4!
            if (!is_ultra_ || is_stoch || fast_first_ttft) {
                // Bucket B<=4: linear K=3 OR 3-way root Caterpillar (K=1 + 2 leaves!)
                consider(std::min(3u, k_max), 0u, t_b4_ema_);
                if (allow_cat) consider(1u, 2u, t_b4_ema_);
                // Bucket B<=8: linear K=7 OR Mini-Caterpillar (K=3 + 4 leaves, 0ms extra!)
                if (k_max >= 4u) consider(std::min(7u, k_max), 0u, t_b8_ema_);
                if (allow_cat && k_max >= 3u) consider(3u, 4u, t_b8_ema_);
            }
            if (!fast_first_ttft) {
                // Bucket B<=16: linear K<=15 OR Mid-Caterpillar (K=7 + 8 leaves)
                if (k_max >= 8u) consider(std::min(15u, k_max), 0u, t_b16_ema_);
                if (allow_cat && k_max >= 7u) consider(7u, 8u, t_b16_ema_);
                // Bucket B<=32: Full Caterpillar (K=k_max + up to 32-main_B leaves!)
                if (allow_cat) {
                    consider(k_max, std::min(16u, 32u - (k_max + 1u)), t_b32_ema_);
                }
                if (best_rate < 0.0) consider(k_max, 0u, t_b16_ema_);
            }
        } else {
            chosen_k = k_max;
            double cg = allow_cat ? eval_cat_gain(k_max, std::min(16u, 32u - (k_max + 1u)), n_alt) : 0.0;
            best_rate = (E_lin[chosen_k] + cg) / std::max(t_draft_ema_ + t_b32_ema_, 1.0);
        }

        // ---- Move 37 Wave 2: In-Place B<=32 (+0.0ms verify!) & B<=64 Native Non-Causal DFlash-2 Diffusion Fork Tree ----
        // Exploits DFlash-2 bidirectional block-diffusion infilling [last_tok, A_0..A_{par-1}, alt_m, MASK...]
        // Packing 1-2 neural forks INSIDE B<=32 incurs ZERO extra target verify latency (67.5ms) and only ~4ms Split-K Stage-2 draft!
        if (m37_fork_en_ && allow_cat && k_max >= 4u && rem >= 3u && n_cand_all > 0u) {
            struct ForkPlan {
                uint32_t max_B = 32u;
                uint32_t main_k = 0u;
                uint32_t n_forks = 0u;
                uint32_t fork_idx[3] = {};
                uint32_t fork_par[3] = {};
                int32_t  fork_alt[3] = {};
                uint32_t fork_len[3] = {};
                uint32_t n_leaves = 0u;
                uint32_t leaf_idx[48] = {};
                double   rate = -1.0;
            };
            auto eval_fork_plan = [&](uint32_t budget_B, uint32_t main_k, uint32_t max_f, uint32_t cap_flen, double t_ver) -> ForkPlan {
                ForkPlan fp{};
                fp.max_B = budget_B;
                fp.main_k = std::min(main_k, k_max);
                uint32_t used = fp.main_k + 1u;
                if (used + 3u > budget_B) return fp;
                double fork_exp = 0.0;
                for (uint32_t i = 0; i < n_cand_all && fp.n_forks < max_f; ++i) {
                    uint32_t par = cands_all[i].par;
                    if (par >= fp.main_k || par > 2u || cands_all[i].gain < 0.14) continue;
                    uint32_t max_cont = (k_max > par + 1u) ? (k_max - par - 1u) : 0u;
                    uint32_t ctx_rem  = (st.pos + par + 3u < s_mctx) ? (s_mctx - st.pos - par - 3u) : 0u;
                    uint32_t tok_rem  = (rem > par + 2u) ? (rem - par - 2u) : 0u;
                    uint32_t slot_rem = (budget_B > used + 1u) ? (budget_B - used - 1u) : 0u;
                    uint32_t flen = std::min({max_cont, ctx_rem, tok_rem, slot_rem, cap_flen});
                    if (flen < 2u) continue;
                    uint32_t f = fp.n_forks++;
                    fp.fork_idx[f] = i;
                    fp.fork_par[f] = par;
                    fp.fork_alt[f] = cands_all[i].tok;
                    fp.fork_len[f] = flen;
                    used += (1u + flen);
                    double mult = (par == 0u) ? infill_extra_ema_ : std::max(1.30, 0.78 * infill_extra_ema_);
                    double lfac = (flen >= 5u) ? 1.0 : (0.75 + 0.05 * (double)flen);
                    fork_exp += cands_all[i].gain * (1.0 + (mult - 1.0) * lfac);
                }
                if (fp.n_forks == 0u) return fp;
                double leaf_exp = 0.0;
                uint32_t rem_slots = budget_B - used;
                for (uint32_t i = 0; i < n_cand_all && fp.n_leaves < rem_slots; ++i) {
                    bool is_f = false;
                    for (uint32_t f = 0; f < fp.n_forks; ++f) if (fp.fork_idx[f] == i) { is_f = true; break; }
                    if (is_f || cands_all[i].par >= fp.main_k) continue;
                    fp.leaf_idx[fp.n_leaves++] = i;
                    leaf_exp += cands_all[i].gain;
                }
                double d2_est = t_draft2_ema_ * (0.78 + 0.14 * (double)fp.n_forks);
                fp.rate = (E_lin[fp.main_k] + fork_exp + leaf_exp) /
                          std::max(t_draft_ema_ + d2_est + t_ver, 1.0);
                return fp;
            };

            // Evaluate surgical In-Place B<=32 (+0ms verify, uniform SK=4!) Fork Tree geometries:
            // (a) B<=32 (+0ms verify!), 1 neural fork (len<=7) + full main_k=k_max + up to 8 1-hop leaves!
            ForkPlan best_fp = eval_fork_plan(32u, k_max, 1u, 7u, t_b32_ema_);
            // (b) B<=32 (+0ms verify!), 2 neural forks (len<=6 each) + adaptive main_k=min(11, k_max) + leaves!
            {
                uint32_t mk = (k_max >= 11u && S[11] < 0.10) ? 11u : k_max;
                ForkPlan fp2 = eval_fork_plan(32u, mk, 2u, 6u, t_b32_ema_);
                if (fp2.rate > best_fp.rate) best_fp = fp2;
            }

            if (best_fp.n_forks > 0u && (!bayes_prune_en_ || best_fp.rate > best_rate * 1.025)) {
                int32_t fork_out[3][16];
                auto td2_0 = std::chrono::steady_clock::now();
                dflash_propose_infill_batch(st.slot, st.pos, st.df_ctx_floor, st.last_tok, draft_toks,
                                            best_fp.n_forks, best_fp.fork_par, best_fp.fork_alt, best_fp.fork_len, fork_out);
                auto td2_1 = std::chrono::steady_clock::now();
                double d2_ms = std::chrono::duration<double, std::milli>(td2_1 - td2_0).count();
                st.draft_ms += d2_ms;
                if (d2_ms > 0.2 && d2_ms < 100.0) {
                    double norm_d2 = d2_ms / (0.78 + 0.14 * (double)best_fp.n_forks);
                    t_draft2_ema_ = 0.85 * t_draft2_ema_ + 0.15 * norm_d2;
                }

                uint32_t main_k_use = best_fp.main_k;
                uint32_t main_B64 = main_k_use + 1u;
                int32_t  g_toks[64];
                uint32_t g_poss[64];
                int32_t  g_par[64];
                uint64_t g_mask[64];
                uint8_t  g_is_fork[64] = {};
                uint32_t vB64 = 0;

                g_toks[0] = st.last_tok; g_poss[0] = st.pos; g_par[0] = -1; g_mask[0] = 1ull;
                vB64 = 1u;
                for (uint32_t j = 0; j < main_k_use; ++j) {
                    g_toks[vB64] = draft_toks[j];
                    g_poss[vB64] = st.pos + j + 1u;
                    g_par[vB64]  = (int32_t)j;
                    g_mask[vB64] = g_mask[j] | (1ull << vB64);
                    ++vB64;
                }
                for (uint32_t f = 0; f < best_fp.n_forks; ++f) {
                    uint32_t par = best_fp.fork_par[f];
                    uint32_t root_id = vB64++;
                    g_toks[root_id] = best_fp.fork_alt[f];
                    g_poss[root_id] = st.pos + par + 1u;
                    g_par[root_id]  = (int32_t)par;
                    g_mask[root_id] = g_mask[par] | (1ull << root_id);
                    g_is_fork[root_id] = 1u;
                    uint32_t prev = root_id;
                    for (uint32_t d = 0; d < best_fp.fork_len[f] && vB64 < best_fp.max_B; ++d) {
                        uint32_t cid = vB64++;
                        g_toks[cid] = fork_out[f][d];
                        g_poss[cid] = st.pos + par + 2u + d;
                        g_par[cid]  = (int32_t)prev;
                        g_mask[cid] = g_mask[prev] | (1ull << cid);
                        g_is_fork[cid] = 1u;
                        prev = cid;
                    }
                }
                for (uint32_t s = 0; s < best_fp.n_leaves && vB64 < best_fp.max_B; ++s) {
                    const auto& c = cands_all[best_fp.leaf_idx[s]];
                    uint32_t lid = vB64++;
                    g_toks[lid] = c.tok;
                    g_poss[lid] = st.pos + c.par + 1u;
                    g_par[lid]  = (int32_t)c.par;
                    g_mask[lid] = g_mask[c.par] | (1ull << lid);
                }

                uint32_t run_tk = can_use_gpu_topk(st.sp) ? (uint32_t)st.sp.top_k : 0u;
                auto tv0 = std::chrono::steady_clock::now();
                forward_gtree(st.packed_sid(), st.pos, g_toks, g_poss, g_mask, main_B64, vB64,
                              true, !is_stoch, is_stoch ? run_tk : 0u);
                auto tv1 = std::chrono::steady_clock::now();
                double v_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
                st.verify_ms += v_ms;
                if (v_ms > 5.0 && v_ms < 1000.0) {
                    if (vB64 > 32u) t_b64_ema_ = 0.85 * t_b64_ema_ + 0.15 * v_ms;
                    else if (st.pos < 2048u) update_timing_ema(vB64, v_ms, d_ms);
                }

                // Unified 100%-lossless tree acceptance walk (exact T=0 greedy & exact T>0 direct target!)
                bool use_gpu = is_stoch && (run_tk > 0u && can_use_gpu_topk(st.sp) && (uint32_t)st.sp.top_k <= run_tk);
                const float* all_logits = static_cast<const float*>(logits_buf_.cpu_ptr);
                std::vector<int32_t> tmp_hist;
                if (is_stoch && !use_gpu && st.sp.rep_penalty != 1.0f) tmp_hist = st.history;
                static thread_local std::vector<float> probs;
                auto draw_row = [&](uint32_t row) -> int32_t {
                    if (!is_stoch) return argmax_host_or_gpu(row, true);
                    if (use_gpu) return sample_from_gpu_topk(row, run_tk, st.sp, st.rng);
                    build_probs(all_logits + (size_t)row * GlimmerConfig::VOCAB_SIZE, st.sp, tmp_hist, probs);
                    return sample_from_probs(probs, st.rng);
                };

                uint32_t path_nodes[20];
                int32_t  path_toks[20];
                uint32_t path_len = 0;
                uint32_t cur = 0;
                int32_t  bonus = -1;
                bool     branched = false;
                bool     hit_neural_fork = false;
                uint32_t main_acc = 0;
                path_nodes[0] = 0;

                while (true) {
                    int32_t t_star = draw_row(cur);
                    int32_t hit = -1;
                    for (uint32_t ch = cur + 1u; ch < vB64; ++ch) {
                        if (g_par[ch] == (int32_t)cur && g_toks[ch] == t_star) {
                            hit = (int32_t)ch;
                            break;
                        }
                    }
                    if (hit >= 0) {
                        path_toks[path_len++] = t_star;
                        path_nodes[path_len] = (uint32_t)hit;
                        if ((uint32_t)hit < main_B64) ++main_acc;
                        else { branched = true; if (g_is_fork[hit]) hit_neural_fork = true; }
                        if (is_stoch && !use_gpu && st.sp.rep_penalty != 1.0f) tmp_hist.push_back(t_star);
                        cur = (uint32_t)hit;
                        if (st.emitted + (int)path_len >= st.max_new_tokens || is_eos_token(t_star)) {
                            bonus = -1;
                            break;
                        }
                    } else {
                        bonus = t_star;
                        break;
                    }
                }

                double pred_main = std::max(0.15, E_lin[main_k_use] - 1.0);
                double obs_ratio = std::clamp((double)main_acc / pred_main, 0.35, 1.8);
                double& cal_ref = is_stoch ? cal_tp_ema_ : cal_t0_ema_;
                cal_ref = std::clamp(0.92 * cal_ref + 0.08 * (cal_ref * obs_ratio), 0.55, 1.30);
                if (hit_neural_fork) {
                    double obs_extra = (double)(path_len - main_acc);
                    infill_extra_ema_ = std::clamp(0.88 * infill_extra_ema_ + 0.12 * obs_extra, 1.30, 5.0);
                    fork_hits_ += 1;
                }

                uint32_t emitted_now = path_len + ((bonus >= 0) ? 1u : 0u);
                st.spec_steps += 1;
                st.spec_drafted += (int)main_k_use;
                st.spec_accepted += (int)path_len;
                tree_cycles_ += 1;
                if (branched) tree_hits_ += 1;
                spec_counters_.cycles += 1;
                spec_counters_.proposed += main_k_use;
                spec_counters_.accepted += path_len;
                spec_counters_.emitted += emitted_now;

                for (uint32_t i = 0; i < path_len; ++i) {
                    st.history.push_back(path_toks[i]);
                    st.emitted += 1;
                    emitted_out.push_back(path_toks[i]);
                    if (is_eos_token(path_toks[i]) || st.emitted >= st.max_new_tokens) { st.done = true; break; }
                }
                if (!st.done && bonus >= 0) {
                    st.history.push_back(bonus);
                    st.emitted += 1;
                    emitted_out.push_back(bonus);
                    if (is_eos_token(bonus) || st.emitted >= st.max_new_tokens) st.done = true;
                }

                if (branched) {
                    if (!st.done) {
                        uint32_t g_rows[20], g_sids[20], g_poss_arr[20];
                        uint32_t ng = path_len + 1u;
                        for (uint32_t k = 0; k < ng; ++k) {
                            g_rows[k] = path_nodes[k];
                            g_sids[k] = st.slot;
                            g_poss_arr[k] = st.pos + k;
                        }
                        commit_gtree_kv_and_ingest(st.packed_sid(), st.pos, main_B64, path_nodes, g_rows, g_sids, g_poss_arr, ng);
                    }
                    st.df_pending_pos = st.pos + path_len + 1u;
                    st.df_pending_n   = 0u;
                    st.pos           += path_len + 1u;
                    st.last_tok       = (bonus >= 0) ? bonus : path_toks[path_len - 1u];
                } else {
                    st.df_pending_pos = st.pos;
                    st.df_pending_n   = path_len + 1u;
                    st.pos           += path_len + 1u;
                    st.last_tok       = (bonus >= 0) ? bonus : path_toks[path_len - 1u];
                }
                if (st.pos + 2 >= s_mctx) st.done = true;
                record_live_slot_kv(st);
                return;
            }
        }

        // Gather the selected `n_alt` Caterpillar candidates (par < chosen_k)
        CatCand cands[16];
        uint32_t sel_alt = 0;
        for (uint32_t i = 0; i < n_cand_all && sel_alt < n_alt; ++i) {
            if (cands_all[i].par < chosen_k) cands[sel_alt++] = cands_all[i];
        }
        n_alt = sel_alt;

        uint32_t main_B = chosen_k + 1u;
        uint32_t vB = main_B + n_alt;
        int32_t  ver_toks[32];
        uint32_t ver_poss[32];
        uint32_t br_par[16];
        int32_t  br_tok[16];

        ver_toks[0] = st.last_tok;
        ver_poss[0] = st.pos;
        for (uint32_t i = 0; i < chosen_k; ++i) {
            ver_toks[i + 1u] = draft_toks[i];
            ver_poss[i + 1u] = st.pos + i + 1u;
        }
        for (uint32_t s = 0; s < n_alt; ++s) {
            br_par[s] = cands[s].par;
            br_tok[s] = cands[s].tok;
            ver_toks[main_B + s] = br_tok[s];
            ver_poss[main_B + s] = st.pos + br_par[s] + 1u;
        }

        uint32_t run_tk = can_use_gpu_topk(st.sp) ? (uint32_t)st.sp.top_k : 0u;
        auto tv0 = std::chrono::steady_clock::now();
        if (n_alt > 0u) {
            forward_tree(st.packed_sid(), st.pos, ver_toks, ver_poss, main_B, vB, true, !is_stoch, is_stoch ? run_tk : 0u);
        } else {
            forward_single(st.packed_sid(), st.pos, ver_toks, main_B, true, true, !is_stoch, is_stoch ? run_tk : 0u);
        }
        auto tv1 = std::chrono::steady_clock::now();
        double v_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        st.verify_ms += v_ms;
        if (st.pos < 2048u) update_timing_ema(vB, v_ms, d_ms);

        st.spec_steps += 1;
        st.spec_drafted += (int)chosen_k;
        if (n_alt > 0u) tree_cycles_ += 1;

        uint32_t n_acc = 0;
        int32_t  bonus = -1;
        int32_t  win_s = -1;
        int32_t  bonus2 = -1;

        if (!is_stoch) {
            while (n_acc < chosen_k && argmax_host_or_gpu(n_acc, true) == draft_toks[n_acc]) {
                ++n_acc;
            }
            bonus = argmax_host_or_gpu(n_acc, true);
            if (n_alt > 0u && n_acc < chosen_k) {
                for (uint32_t s = 0; s < n_alt; ++s) {
                    if (br_par[s] == n_acc && br_tok[s] == bonus) {
                        win_s = (int32_t)s;
                        bonus2 = argmax_host_or_gpu(main_B + s, true);
                        break;
                    }
                }
            }
        } else {
            bool use_gpu = (run_tk > 0u && can_use_gpu_topk(st.sp) && (uint32_t)st.sp.top_k <= run_tk);
            const float* all_logits = static_cast<const float*>(logits_buf_.cpu_ptr);
            std::vector<int32_t> tmp_hist;
            if (!use_gpu && st.sp.rep_penalty != 1.0f) tmp_hist = st.history;
            static thread_local std::vector<float> probs;

            auto draw_row = [&](uint32_t row) -> int32_t {
                if (use_gpu) return sample_from_gpu_topk(row, run_tk, st.sp, st.rng);
                build_probs(all_logits + (size_t)row * GlimmerConfig::VOCAB_SIZE, st.sp, tmp_hist, probs);
                return sample_from_probs(probs, st.rng);
            };

            bool stopped = false;
            if (use_lc_c1 && use_gpu) {
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                CompactDist cd;
                for (uint32_t j = 0; j < chosen_k; ++j) {
                    build_compact_from_gpu_topk(j, run_tk, st.sp, cd);
                    float p_d = cd.prob_of(draft_toks[j]);
                    float q_d = lc_q_sel[j];
                    if (u01(st.rng) * q_d < p_d) {
                        ++n_acc;
                    } else {
                        bonus = cd.sample_residual(lc_q_ids[j], lc_q_probs[j], st.rng);
                        if (n_alt > 0u) {
                            for (uint32_t s = 0; s < n_alt; ++s) {
                                if (br_par[s] == j && br_tok[s] == bonus) {
                                    win_s = (int32_t)s;
                                    bonus2 = sample_from_gpu_topk(main_B + s, run_tk, st.sp, st.rng);
                                    break;
                                }
                            }
                        }
                        stopped = true;
                        break;
                    }
                }
                if (!stopped) bonus = sample_from_gpu_topk(chosen_k, run_tk, st.sp, st.rng);
            } else {
                for (uint32_t j = 0; j < chosen_k; ++j) {
                    int32_t t_star = draw_row(j);
                    if (t_star == draft_toks[j]) {
                        ++n_acc;
                        if (!use_gpu && st.sp.rep_penalty != 1.0f) tmp_hist.push_back(t_star);
                    } else {
                        bonus = t_star;
                        if (n_alt > 0u) {
                            for (uint32_t s = 0; s < n_alt; ++s) {
                                if (br_par[s] == j && br_tok[s] == t_star) {
                                    win_s = (int32_t)s;
                                    if (!use_gpu && st.sp.rep_penalty != 1.0f) tmp_hist.push_back(t_star);
                                    bonus2 = draw_row(main_B + s);
                                    break;
                                }
                            }
                        }
                        stopped = true;
                        break;
                    }
                }
                if (!stopped) {
                    bonus = draw_row(chosen_k);
                }
            }
        }

        double pred_main = std::max(0.15, E_lin[chosen_k] - 1.0);
        double obs_ratio = std::clamp((double)n_acc / pred_main, 0.35, 1.8);
        double& cal_ref = is_stoch ? cal_tp_ema_ : cal_t0_ema_;
        cal_ref = std::clamp(0.92 * cal_ref + 0.08 * (cal_ref * obs_ratio), 0.55, 1.30);

        uint32_t extra_acc = (win_s >= 0) ? 1u : 0u;
        if (win_s >= 0) tree_hits_ += 1;
        st.spec_accepted += (int)(n_acc + extra_acc);
        spec_counters_.cycles += 1;
        spec_counters_.proposed += chosen_k;
        spec_counters_.accepted += (n_acc + extra_acc);
        spec_counters_.emitted += (n_acc + 1u + extra_acc);

        for (uint32_t i = 0; i < n_acc; ++i) {
            st.history.push_back(draft_toks[i]);
            st.emitted += 1;
            emitted_out.push_back(draft_toks[i]);
            if (is_eos_token(draft_toks[i]) || st.emitted >= st.max_new_tokens) { st.done = true; break; }
        }
        if (!st.done) {
            st.history.push_back(bonus);
            st.emitted += 1;
            emitted_out.push_back(bonus);
            if (is_eos_token(bonus) || st.emitted >= st.max_new_tokens) st.done = true;
        }
        if (win_s >= 0) {
            if (!st.done) {
                st.history.push_back(bonus2);
                st.emitted += 1;
                emitted_out.push_back(bonus2);
                if (is_eos_token(bonus2) || st.emitted >= st.max_new_tokens) st.done = true;
            }
            if (!st.done) {
                uint32_t g_rows[32], g_sids[32], g_poss[32];
                uint32_t ng = 0;
                for (uint32_t j = 0; j <= n_acc; ++j) {
                    g_rows[ng] = j; g_sids[ng] = st.slot; g_poss[ng] = st.pos + j; ++ng;
                }
                g_rows[ng] = main_B + (uint32_t)win_s;
                g_sids[ng] = st.slot;
                g_poss[ng] = st.pos + n_acc + 1u;
                ++ng;
                commit_tree_kv_and_ingest(st.packed_sid(), st.pos + n_acc + 1u, (uint32_t)win_s, g_rows, g_sids, g_poss, ng);
            }
            st.df_pending_pos = st.pos + n_acc + 2u;
            st.df_pending_n   = 0u;
            st.pos           += n_acc + 2u;
            st.last_tok       = bonus2;
            st.last_n_acc     = n_acc + 1u;
        } else {
            st.df_pending_pos = st.pos;
            st.df_pending_n   = n_acc + 1u;
            st.pos           += n_acc + 1u;
            st.last_tok       = bonus;
            st.last_n_acc     = n_acc;
        }
        if (st.pos + 2 >= s_mctx) st.done = true;
        record_live_slot_kv(st);
    }

    // One batched speculative decode step across `n_slots` (2..4) concurrent active slots!
    // Packs up to B_tot <= 32 tokens into ONE 127ms target forward pass!
    void step_decode_batch(std::vector<ActiveSlot*>& slots, bool use_dflash,
                           std::vector<std::vector<int32_t>>& emitted_out) {
        size_t ns = slots.size();
        emitted_out.assign(ns, {});
        if (ns == 0) return;
        if (ns == 1) {
            step_decode_single(*slots[0], use_dflash, emitted_out[0]);
            return;
        }

        bool do_df = use_dflash && has_dflash();
        if (!do_df) {
            // Pure AR batched forward (B = ns)
            int32_t toks[MAX_SLOTS];
            uint32_t sids[MAX_SLOTS], poss[MAX_SLOTS];
            bool any_temp = false;
            for (size_t i = 0; i < ns; ++i) {
                toks[i] = slots[i]->last_tok;
                sids[i] = slots[i]->packed_sid();
                poss[i] = slots[i]->pos;
                if (slots[i]->sp.temperature > 0.0f) any_temp = true;
            }
            forward_batched(toks, sids, poss, (uint32_t)ns, false, !any_temp);
            for (size_t i = 0; i < ns; ++i) {
                auto& st = *slots[i];
                int32_t tok = (st.sp.temperature <= 0.0f)
                    ? argmax_host_or_gpu((uint32_t)i, !any_temp)
                    : sample_from_logits(static_cast<const float*>(logits_buf_.cpu_ptr) + i * GlimmerConfig::VOCAB_SIZE,
                                         st.sp, st.history, st.rng);
                st.pos += 1; st.last_tok = tok; st.history.push_back(tok); st.emitted += 1;
                emitted_out[i].push_back(tok);
                if (is_eos_token(tok) || st.emitted >= st.max_new_tokens || st.pos + 1 >= st.slot_max_ctx(max_ctx_)) st.done = true;
            }
            return;
        }

        // Move 37 R7: Scale across c2..c64 with Single-Pass B=96/128/192/256 Direct BF16 NAX Ladder!
        // c2..c4: B<=64 Cross-Slot Caterpillar Tree (4/4 exact); c5..c8: c8_max_b_; c9..c16: c16_max_b_;
        // c17..c32: c32_max_b_; c33..c64: c64_max_b_ (default 192 on Ultra = 3 rows/slot avg!).
        uint32_t max_b_batch = (ns >= 33u) ? c64_max_b_
                             : ((ns >= 17u) ? c32_max_b_
                             : ((ns >= 9u) ? c16_max_b_
                             : ((ns >= 5u) ? c8_max_b_ : ((ns >= 3u) ? 64u : c2_max_b_))));
        if (max_b_batch < (uint32_t)ns * 2u) max_b_batch = (uint32_t)ns * 2u;
        bool allow_leaves = caterpillar_en_ && (max_b_batch <= 64u);
        uint32_t df_bs = (ns > 32u) ? c64_df_bs_ : ((ns > 16u) ? 8u : GlimmerConfig::DF_BLOCK);
        uint32_t k_draft[MAX_SLOTS];
        uint32_t rem_arr[MAX_SLOTS];
        for (size_t i = 0; i < ns; ++i) {
            uint32_t rem = (uint32_t)std::max(0, slots[i]->max_new_tokens - slots[i]->emitted);
            rem_arr[i] = rem;
            uint32_t s_mctx = slots[i]->slot_max_ctx(max_ctx_);
            uint32_t k = std::min<uint32_t>(std::min<uint32_t>((uint32_t)df_k_, df_bs - 1u), rem);
            if (slots[i]->pos + k + 1 >= s_mctx) k = (slots[i]->pos + 2 < s_mctx) ? (s_mctx - slots[i]->pos - 2) : 0;
            if (ns > 4u) {
                uint32_t k_cap = (max_b_batch <= (uint32_t)ns * 2u) ? 1u
                               : std::max(1u, std::min(256u, max_b_batch) / (uint32_t)ns);
                k = std::min<uint32_t>(k, k_cap);
            }
            k_draft[i] = std::max(1u, k);
        }

        // 1. Ingest any pending prefill taps per slot individually (only on first step after prefill!)
        auto td0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ns; ++i) {
            auto& st = *slots[i];
            if (st.df_has_taps_from_prefill && st.df_pending_n > 0) {
                dflash_ingest_ctx(st.slot, st.df_pending_pos, st.df_pending_n);
                st.df_pending_n = 0;
                st.df_has_taps_from_prefill = false;
            }
        }

        // 2. Batched DFlash-2 propose + top-4 probabilities across all `ns` active slots in ONE command buffer!
        int32_t draft_toks[MAX_SLOTS][16];
        uint32_t lm_off[MAX_SLOTS];
        dflash_propose_batch(slots, k_draft, draft_toks, lm_off);
        auto td1 = std::chrono::steady_clock::now();
        double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

        // 3. Greedy Optimal Cross-Slot Tree Packing (mathematically exact knapsack for flat T(B<=64)!)
        const float*   q4p = static_cast<const float*>(df_top4_probs_buf_.cpu_ptr);
        const int32_t* q4i = static_cast<const int32_t*>(df_top4_ids_buf_.cpu_ptr);
        struct BatchCand { uint32_t par; int32_t tok; double gain; };
        double S[MAX_SLOTS][16];
        double E_lin[MAX_SLOTS][16];
        BatchCand cands[MAX_SLOTS][48];
        uint32_t n_cands[MAX_SLOTS] = {};
        uint32_t main_k[MAX_SLOTS] = {};
        uint32_t leaf_par[MAX_SLOTS][24];
        int32_t  leaf_tok[MAX_SLOTS][24];
        uint32_t leaf_row[MAX_SLOTS][24];
        uint32_t n_leaves[MAX_SLOTS] = {};
        bool cand_used[MAX_SLOTS][48] = {};
        // Move 37 R7: Per-slot exact Leviathan-Chen draft proposal q_top4(T) for T>0 concurrent batches!
        bool    slot_use_lc[MAX_SLOTS] = {};
        int32_t lc_b_qids[MAX_SLOTS][16][4];
        float   lc_b_qprobs[MAX_SLOTS][16][4];
        float   lc_b_qsel[MAX_SLOTS][16];

        uint32_t used_rows = 0;
        for (size_t i = 0; i < ns; ++i) {
            auto& st = *slots[i];
            slot_use_lc[i] = (st.sp.temperature > 0.0f) && (lc_stoch_mode_ > 0) && can_use_gpu_topk(st.sp);
            double cal = (st.sp.temperature > 0.0f) ? cal_tp_ema_ : cal_t0_ema_;
            S[i][0] = 1.0;
            E_lin[i][0] = 1.0;
            for (uint32_t j = 0; j < k_draft[i]; ++j) {
                uint32_t base = (lm_off[i] + j) * 4u;
                if (slot_use_lc[i]) {
                    sample_draft_q4(q4i + base, q4p + base, st.sp.temperature, st.rng,
                                    lc_b_qids[i][j], lc_b_qprobs[i][j], draft_toks[i][j], lc_b_qsel[i][j]);
                }
                double p1 = slot_use_lc[i]
                    ? std::clamp((double)(q4p[base + 0u] + q4p[base + 1u] + q4p[base + 2u] + q4p[base + 3u]) * cal, 0.05, 0.999)
                    : std::clamp((double)q4p[base + 0u] * cal, 0.0, 0.999);
                S[i][j + 1u] = S[i][j] * p1;
                E_lin[i][j + 1u] = E_lin[i][j] + S[i][j + 1u];
                if (allow_leaves && j + 2u <= rem_arr[i] && st.pos + j + 2u < st.slot_max_ctx(max_ctx_)) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        double pr = std::clamp((double)q4p[base + r] * cal, 0.0, 0.999);
                        double g = S[i][j] * pr;
                        int32_t alt = q4i[base + r];
                        if (alt >= 0 && alt != draft_toks[i][j] && g >= 0.015 && n_cands[i] < 48u) {
                            cands[i][n_cands[i]++] = {j, alt, g};
                        }
                    }
                }
            }
            std::sort(cands[i], cands[i] + n_cands[i],
                      [](const BatchCand& a, const BatchCand& b) { return a.gain > b.gain; });
            // Guarantee every slot gets at least root + 1 draft token (2 rows)
            main_k[i] = 1u;
            used_rows += 2u;
        }

        // Move 37 R4: Straggler-Weighted Cross-Slot Tree Knapsack (prevents easy streams from starving stragglers -> huge agg_e2e boost!)
        uint32_t min_rem = rem_arr[0], max_rem = rem_arr[0];
        for (size_t i = 1; i < ns; ++i) {
            min_rem = std::min(min_rem, rem_arr[i]);
            max_rem = std::max(max_rem, rem_arr[i]);
        }
        double urg_w[MAX_SLOTS];
        for (size_t i = 0; i < ns; ++i) {
            double lag = (max_rem > min_rem) ? ((double)(rem_arr[i] - min_rem) / (double)std::max(1u, max_rem)) : 0.0;
            // Also mildly uplift low-acceptance stragglers (S[i][1] < 0.65) so they get high-EV 1-hop Caterpillar leaves!
            double low_acc = (S[i][1] < 0.65) ? (0.35 * (0.65 - S[i][1])) : 0.0;
            urg_w[i] = 1.0 + (double)straggler_w_ * (lag + low_acc);
        }

        while (used_rows < max_b_batch) {
            double best_score = 0.0;
            int best_s = -1;
            int best_ci = -1; // -1 => extend main_k[best_s]; >=0 => attach cands[best_s][best_ci]
            for (size_t i = 0; i < ns; ++i) {
                if (main_k[i] < k_draft[i]) {
                    double mg = S[i][main_k[i]];
                    if (mg > 0.005) {
                        double sc = mg * urg_w[i];
                        if (sc > best_score) { best_score = sc; best_s = (int)i; best_ci = -1; }
                    }
                }
                if (allow_leaves && n_leaves[i] < 24u) {
                    for (uint32_t ci = 0; ci < n_cands[i]; ++ci) {
                        if (cand_used[i][ci]) continue;
                        if (cands[i][ci].par < main_k[i]) {
                            double cg = cands[i][ci].gain;
                            if (cg > 0.005) {
                                double sc = cg * urg_w[i];
                                if (sc > best_score) {
                                    best_score = sc;
                                    best_s = (int)i;
                                    best_ci = (int)ci;
                                }
                            }
                            break; // sorted descending!
                        }
                    }
                }
            }
            if (best_s < 0) break;
            if (best_ci < 0) {
                ++main_k[best_s];
            } else {
                cand_used[best_s][best_ci] = true;
                uint32_t li = n_leaves[best_s]++;
                leaf_par[best_s][li] = cands[best_s][best_ci].par;
                leaf_tok[best_s][li] = cands[best_s][best_ci].tok;
            }
            ++used_rows;
        }

        // Pack multi-slot verify batch [B_tot <= 256; gtree when any_leaves && B_tot <= 64]
        int32_t  ver_toks[256];
        uint64_t ver_meta[64];
        uint32_t ver_sids[256];
        uint32_t ver_poss[256];
        uint64_t ver_mask[64];
        uint32_t row_off[MAX_SLOTS];
        uint32_t B_tot = 0;
        bool any_temp = false;
        bool any_leaves = false;
        for (size_t i = 0; i < ns; ++i) {
            auto& st = *slots[i];
            uint32_t r0 = B_tot;
            row_off[i] = r0;
            uint32_t psid = st.packed_sid();
            // 64-bit lossless multi-slot metadata: (is_main<<63)|(is_1hop<<62)|(slot<<48)|(kv_blk<<32)|p_end
            // Supports up to 65,535 x 4K blocks and full 32-bit sequence positions (up to 4B tokens!).
            uint64_t meta_main = (1ull << 63) | ((uint64_t)(st.slot & 0xFFu) << 48) | ((uint64_t)(st.kv_blk & 0xFFFFu) << 32) | (uint64_t)st.pos;
            uint64_t meta_leaf = (1ull << 62) | ((uint64_t)(st.slot & 0xFFu) << 48) | ((uint64_t)(st.kv_blk & 0xFFFFu) << 32) | (uint64_t)st.pos;
            ver_toks[B_tot] = st.last_tok;
            if (B_tot < 64u) ver_meta[B_tot] = meta_main;
            ver_sids[B_tot] = psid;
            ver_poss[B_tot] = st.pos;
            if (B_tot < 64u) ver_mask[B_tot] = (1ull << B_tot);
            ++B_tot;
            for (uint32_t j = 0; j < main_k[i]; ++j) {
                uint32_t prev = B_tot - 1u;
                ver_toks[B_tot] = draft_toks[i][j];
                if (B_tot < 64u) ver_meta[B_tot] = meta_main;
                ver_sids[B_tot] = psid;
                ver_poss[B_tot] = st.pos + 1u + j;
                if (B_tot < 64u) ver_mask[B_tot] = ver_mask[prev] | (1ull << B_tot);
                ++B_tot;
            }
            for (uint32_t s = 0; s < n_leaves[i]; ++s) {
                uint32_t par_row = r0 + leaf_par[i][s];
                leaf_row[i][s] = B_tot;
                ver_toks[B_tot] = leaf_tok[i][s];
                if (B_tot < 64u) ver_meta[B_tot] = meta_leaf;
                ver_sids[B_tot] = psid;
                ver_poss[B_tot] = st.pos + leaf_par[i][s] + 1u;
                if (B_tot < 64u) ver_mask[B_tot] = ver_mask[par_row] | (1ull << B_tot);
                ++B_tot;
                any_leaves = true;
            }
            if (st.sp.temperature > 0.0f) any_temp = true;
        }

        uint32_t batch_tk = 0u;
        if (any_temp) {
            uint32_t max_tk = 0u;
            bool all_ok = true;
            for (size_t i = 0; i < ns; ++i) {
                if (slots[i]->sp.temperature > 0.0f) {
                    if (!can_use_gpu_topk(slots[i]->sp)) { all_ok = false; break; }
                    if ((uint32_t)slots[i]->sp.top_k > max_tk) max_tk = (uint32_t)slots[i]->sp.top_k;
                }
            }
            if (all_ok && max_tk >= 1u && max_tk <= 64u) batch_tk = max_tk;
        }
        auto tv0 = std::chrono::steady_clock::now();
        if (any_leaves && B_tot <= 64u) {
            forward_batched_gtree(ver_toks, ver_meta, ver_poss, ver_mask, B_tot, true, !any_temp, batch_tk);
        } else {
            forward_batched(ver_toks, ver_sids, ver_poss, B_tot, true, !any_temp, batch_tk);
        }
        auto tv1 = std::chrono::steady_clock::now();
        double v_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        // 4. Verify & accept per slot (100% lossless exact T=0 & T>0) + collect leaf KV commits & tap rows!
        uint32_t gather_rows[256];
        uint32_t gather_sids[256];
        uint32_t gather_poss[256];
        uint32_t n_gather = 0;
        MultiKvCommit kv_commits[MAX_SLOTS];
        uint32_t n_kv_commits = 0;
        const float* all_logits = static_cast<const float*>(logits_buf_.cpu_ptr);
        static thread_local std::vector<float> probs_batch;

        for (size_t i = 0; i < ns; ++i) {
            auto& st = *slots[i];
            st.draft_ms += d_ms;
            st.verify_ms += v_ms;
            st.spec_steps += 1;
            st.spec_drafted += (int)main_k[i];

            bool is_stoch = (st.sp.temperature > 0.0f);
            bool use_gpu_tk = is_stoch && (batch_tk > 0u && can_use_gpu_topk(st.sp) && (uint32_t)st.sp.top_k <= batch_tk);
            std::vector<int32_t> tmp_hist;
            if (is_stoch && !use_gpu_tk && st.sp.rep_penalty != 1.0f) tmp_hist = st.history;
            auto draw_row = [&](uint32_t row) -> int32_t {
                if (!is_stoch) return argmax_host_or_gpu(row, !any_temp);
                if (use_gpu_tk) return sample_from_gpu_topk(row, batch_tk, st.sp, st.rng);
                build_probs(all_logits + (size_t)row * GlimmerConfig::VOCAB_SIZE, st.sp, tmp_hist, probs_batch);
                return sample_from_probs(probs_batch, st.rng);
            };

            uint32_t r0 = row_off[i];
            uint32_t n_acc = 0;
            int32_t  bonus = -1;
            int32_t  win_row = -1;
            int32_t  bonus2 = -1;

            if (!is_stoch) {
                while (n_acc < main_k[i] && argmax_host_or_gpu(r0 + n_acc, !any_temp) == draft_toks[i][n_acc]) {
                    ++n_acc;
                }
                bonus = argmax_host_or_gpu(r0 + n_acc, !any_temp);
                if (n_leaves[i] > 0u && n_acc < main_k[i]) {
                    for (uint32_t s = 0; s < n_leaves[i]; ++s) {
                        if (leaf_par[i][s] == n_acc && leaf_tok[i][s] == bonus) {
                            win_row = (int32_t)leaf_row[i][s];
                            bonus2 = argmax_host_or_gpu((uint32_t)win_row, !any_temp);
                            break;
                        }
                    }
                }
            } else if (slot_use_lc[i] && use_gpu_tk) {
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                CompactDist cd;
                bool stopped = false;
                for (uint32_t j = 0; j < main_k[i]; ++j) {
                    build_compact_from_gpu_topk(r0 + j, batch_tk, st.sp, cd);
                    float p_d = cd.prob_of(draft_toks[i][j]);
                    float q_d = lc_b_qsel[i][j];
                    if (u01(st.rng) * q_d < p_d) {
                        ++n_acc;
                    } else {
                        bonus = cd.sample_residual(lc_b_qids[i][j], lc_b_qprobs[i][j], st.rng);
                        if (n_leaves[i] > 0u) {
                            for (uint32_t s = 0; s < n_leaves[i]; ++s) {
                                if (leaf_par[i][s] == j && leaf_tok[i][s] == bonus) {
                                    win_row = (int32_t)leaf_row[i][s];
                                    bonus2 = sample_from_gpu_topk((uint32_t)win_row, batch_tk, st.sp, st.rng);
                                    break;
                                }
                            }
                        }
                        stopped = true;
                        break;
                    }
                }
                if (!stopped) bonus = sample_from_gpu_topk(r0 + main_k[i], batch_tk, st.sp, st.rng);
            } else {
                bool stopped = false;
                for (uint32_t j = 0; j < main_k[i]; ++j) {
                    int32_t t_star = draw_row(r0 + j);
                    if (t_star == draft_toks[i][j]) {
                        ++n_acc;
                        if (!use_gpu_tk && st.sp.rep_penalty != 1.0f) tmp_hist.push_back(t_star);
                    } else {
                        bonus = t_star;
                        if (n_leaves[i] > 0u) {
                            for (uint32_t s = 0; s < n_leaves[i]; ++s) {
                                if (leaf_par[i][s] == j && leaf_tok[i][s] == t_star) {
                                    win_row = (int32_t)leaf_row[i][s];
                                    if (!use_gpu_tk && st.sp.rep_penalty != 1.0f) tmp_hist.push_back(t_star);
                                    bonus2 = draw_row((uint32_t)win_row);
                                    break;
                                }
                            }
                        }
                        stopped = true;
                        break;
                    }
                }
                if (!stopped) bonus = draw_row(r0 + main_k[i]);
            }

            uint32_t acc_total = n_acc + ((win_row >= 0) ? 1u : 0u);
            st.spec_accepted += (int)acc_total;
            spec_counters_.cycles += 1;
            spec_counters_.proposed += main_k[i];
            spec_counters_.accepted += acc_total;
            if (n_leaves[i] > 0u) tree_cycles_ += 1;
            if (win_row >= 0) tree_hits_ += 1;

            for (uint32_t j = 0; j < n_acc; ++j) {
                st.history.push_back(draft_toks[i][j]);
                st.emitted += 1;
                emitted_out[i].push_back(draft_toks[i][j]);
                if (is_eos_token(draft_toks[i][j]) || st.emitted >= st.max_new_tokens) { st.done = true; break; }
            }
            uint32_t emitted_now = n_acc;
            if (!st.done) {
                st.history.push_back(bonus);
                st.emitted += 1;
                ++emitted_now;
                emitted_out[i].push_back(bonus);
                if (is_eos_token(bonus) || st.emitted >= st.max_new_tokens) st.done = true;
            }
            if (!st.done && win_row >= 0) {
                st.history.push_back(bonus2);
                st.emitted += 1;
                ++emitted_now;
                emitted_out[i].push_back(bonus2);
                if (is_eos_token(bonus2) || st.emitted >= st.max_new_tokens) st.done = true;
                kv_commits[n_kv_commits++] = {st.packed_sid(), (uint32_t)win_row, st.pos + n_acc + 1u};
                for (uint32_t j = 0; j <= n_acc; ++j) {
                    gather_rows[n_gather] = r0 + j;
                    gather_sids[n_gather] = st.slot;
                    gather_poss[n_gather] = st.pos + j;
                    ++n_gather;
                }
                gather_rows[n_gather] = (uint32_t)win_row;
                gather_sids[n_gather] = st.slot;
                gather_poss[n_gather] = st.pos + n_acc + 1u;
                ++n_gather;
                st.pos += n_acc + 2u;
                st.last_tok = bonus2;
            } else {
                for (uint32_t j = 0; j <= n_acc; ++j) {
                    gather_rows[n_gather] = r0 + j;
                    gather_sids[n_gather] = st.slot;
                    gather_poss[n_gather] = st.pos + j;
                    ++n_gather;
                }
                st.pos += n_acc + 1u;
                st.last_tok = bonus;
            }
            spec_counters_.emitted += emitted_now;
            st.df_pending_n = 0;
            st.df_has_taps_from_prefill = false;
            if (st.pos + 2 >= st.slot_max_ctx(max_ctx_)) st.done = true;
            record_live_slot_kv(st);
        }

        // 5. Move 37 R7: Fused single-CB async KV commit + DFlash-2 tap scatter-ingest via MTL4 waitForEvent!
        //    Returns IMMEDIATELY so HTTP threads stream SSE tokens while GPU executes commit + ingest in parallel!
        if (n_kv_commits > 0u || n_gather > 0u) {
            commit_kv_and_dflash_ingest_async(kv_commits, n_kv_commits, gather_rows, gather_sids, gather_poss, n_gather);
        }
    }

    // Convenience single-stream wrapper (used by glimmer15-test)
    GenStats generate_single(const std::vector<int32_t>& prompt_ids, int max_new_tokens,
                             const SamplingParams& sp, bool use_dflash, uint32_t slot = 0) {
        GenStats gs{};
        gs.prompt_tokens = (int)prompt_ids.size();
        ActiveSlot st{};
        st.slot = slot;
        st.kv_blk = 0;
        st.kv_span = (max_ctx_ + KV_BLOCK_TOK - 1u) / KV_BLOCK_TOK;
        st.sp = sp;
        st.rng.seed(sp.seed);
        st.max_new_tokens = max_new_tokens;

        prefill_slot(st, prompt_ids, use_dflash, [&](const int32_t*, int, int cached, double pf_ms) {
            gs.cached_tokens = cached;
            gs.prefill_ms = pf_ms;
            gs.ttft_ms = pf_ms;
        });

        auto td0 = std::chrono::steady_clock::now();
        std::vector<int32_t> step_toks;
        while (!st.done) {
            step_decode_single(st, use_dflash, step_toks);
        }
        auto td1 = std::chrono::steady_clock::now();
        gs.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        gs.tokens = std::move(st.history);
        gs.gen_tokens = (int)gs.tokens.size();
        gs.spec_steps = st.spec_steps;
        gs.spec_drafted = st.spec_drafted;
        gs.spec_accepted = st.spec_accepted;
        gs.draft_ms = st.draft_ms;
        gs.verify_ms = st.verify_ms;
        return gs;
    }

    void profile_stages() {
        auto time_cb = [&](const char* name, std::function<void()> fn, int iters = 4) {
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            double tot = 0.0;
            for (int i = 0; i < iters; ++i) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, &tm);
                tot += (double)(tm.gpu_end_ns - tm.gpu_start_ns) / 1e6;
            }
            printf("  %-28s: %6.3f ms (x52 = %6.2f ms)\n", name, tot / iters, (tot / iters) * 52.0);
        };
        const auto& L = weights_.layers[0];
        constexpr uint32_t H = GlimmerConfig::H, INTER = GlimmerConfig::INTER;
        for (uint32_t B : {1u, 4u, 8u, 16u, 32u}) {
            printf("=== STAGE PROFILE B=%u ===\n", B);
            time_cb("qkvg [8704x6656]", [&](){ encode_bf16_linear(x_norm_buf_.gpu_addr, L.qkvg_proj.gpu_addr, qkvg_buf_.gpu_addr, B, GlimmerConfig::QKVG_DIM, H); });
            time_cb("o_proj [6656x4096]", [&](){ encode_bf16_linear(attn_out_buf_.gpu_addr, L.o_proj.gpu_addr, branch_buf_.gpu_addr, B, H, GlimmerConfig::Q_DIM); });
            time_cb("mlp_gu_silu [39936x6656]", [&](){ encode_bf16_mlp_gu_silu(x_norm_buf_.gpu_addr, L, B); });
            time_cb("mlp_down [6656x19968]", [&](){ encode_bf16_linear(mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr, B, H, INTER); });
            fflush(stdout);
        }
    }

    void profile_ultra() {
        auto time_ms = [&](std::function<void()> fn, int iters = 6) -> double {
            for (int w = 0; w < 2; ++w) {
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
            }
            double tot = 0.0;
            for (int i = 0; i < iters; ++i) {
                MMCommitTiming tm{};
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_); fn(); mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, &tm);
                tot += (double)(tm.gpu_end_ns - tm.gpu_start_ns) / 1e6;
            }
            return tot / iters;
        };
        const auto& L = weights_.layers[0];
        constexpr uint32_t H = GlimmerConfig::H, INTER = GlimmerConfig::INTER, V = GlimmerConfig::VOCAB_SIZE;
        uint32_t fl_bf = 1u | (is_ultra_ ? 8u : 0u);

        printf("\n=== 1. B=1 GEMV DIAGNOSTIC (b1 vs mb8_1r vs unstriped) ===\n");
        auto run_gemv = [&](MMPipeline* pipe, uint32_t gridx, uint32_t flags, uint64_t x, uint64_t w, uint64_t y, uint32_t N, uint32_t K) {
            Bf16GemvParams gp{1u, N, K, flags, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, gridx, 1, 1, 128, 1, 1);
        };
        double b1_down_old = time_ms([&](){ run_gemv(p_gemv_b1_, (H+7)>>3, fl_bf, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr, H, INTER); });
        double b1_down_mb8 = time_ms([&](){ run_gemv(p_gemv_mb8_, (H+3)>>2, fl_bf, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr, H, INTER); });
        double b1_down_nost = time_ms([&](){ run_gemv(p_gemv_mb8_, (H+3)>>2, 1u, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr, H, INTER); });
        double b1_gu_old = time_ms([&](){ encode_bf16_mlp_gu_silu(x_norm_buf_.gpu_addr, L, 1u); });
        double b1_gu_mb8 = time_ms([&](){ run_gemv(p_gemv_mb8_, (2*INTER+3)>>2, fl_bf, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr, 2*INTER, H); });
        printf("  B=1 down: b1_2r=%.3fms (x52=%.1f) | mb8_1r=%.3fms (x52=%.1f) | mb8_nostripe=%.3fms (x52=%.1f)\n",
               b1_down_old, b1_down_old*52, b1_down_mb8, b1_down_mb8*52, b1_down_nost, b1_down_nost*52);
        printf("  B=1 gu  : gu_b1=%.3fms (x52=%.1f) | mb8_1r=%.3fms (x52=%.1f)\n",
               b1_gu_old, b1_gu_old*52, b1_gu_mb8, b1_gu_mb8*52);

        printf("\n=== 2. B=16 / B=32 / B=64 NAX TILE SHOOTOUT (x52 ms) ===\n");
        auto run_nax = [&](MMPipeline* pipe, uint32_t tm, uint32_t tn, uint32_t tgs, uint32_t flags, uint32_t M, uint32_t N, uint32_t K, uint64_t x, uint64_t w, uint64_t y) {
            Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, 1u, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N+tn-1)/tn, (M+tm-1)/tm, 1, tgs, 1, 1);
        };
        auto run_sk = [&](MMPipeline* pipe, uint32_t tm, uint32_t tn, uint32_t tgs, uint32_t sk, uint32_t M, uint32_t N, uint32_t K, uint64_t x, uint64_t w, uint64_t y) {
            Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, fl_bf, sk, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N+tn-1)/tn, (M+tm-1)/tm, sk, tgs, 1, 1);
            mm_enc_barrier(ctx_);
            SkReduceParams rp{M, N, sk, 1u, 1.0f, 0.0f};
            uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
            mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, y);
            mm_argtable_set_addr(at_, 2, rpa);
            mm_enc_set_pipeline(ctx_, p_sk_reduce_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)M*N+255)>>8), 1, 1, 256, 1, 1);
        };
        // B=16 gu: n32 sk=2 vs n64 sk=2 vs n64 sk=1 vs 2-pass mb8!
        printf("  B=16 gu:   n32_sk2=%.1f | n64_sk2=%.1f | n64_sk1=%.1f | 2x_mb8=%.1f\n",
               time_ms([&](){ run_sk(p_sk_m16_n32_2sg_, 16, 32, 64, 2, 16, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m16_n64_2sg_, 16, 64, 64, 2, 16, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){ run_nax(p_nax_m16_n64_2sg_, 16, 64, 64, fl_bf, 16, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){
                   Bf16GemvParams gp{16u, 2*INTER, H, fl_bf, 1.0f, 0.0f};
                   uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
                   mm_argtable_set_addr(at_, 0, x_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, L.gate_up_proj.gpu_addr);
                   mm_argtable_set_addr(at_, 2, gu_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                   mm_enc_set_pipeline(ctx_, p_gemv_mb8_); mm_enc_set_argtable(ctx_, at_);
                   mm_enc_dispatch_tg(ctx_, (2*INTER+3)>>2, 2, 1, 128, 1, 1);
               })*52);
        // B=64 full 52L linear (incl. Move 37 R4 dir_sk_m64_n32 / m64_n64 & Fused gu_silu!)
        auto run_fused_gu = [&](MMPipeline* pipe, uint32_t tm, uint32_t M, bool swiz) {
            Bf16NaxParams np{(int32_t)M, (int32_t)INTER, (int32_t)H, fl_bf, 1u, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, L.gate_up_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, mlp_mid_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
            if (swiz) mm_enc_dispatch_tg(ctx_, (M + tm - 1u) / tm, (INTER + 63u) >> 6, 1, 128, 1, 1);
            else      mm_enc_dispatch_tg(ctx_, (INTER + 63u) >> 6, (M + tm - 1u) / tm, 1, 128, 1, 1);
        };
        for (int mode = 0; mode < 5; ++mode) {
            const char* nm = mode==0 ? "64x128_4sg" : mode==1 ? "32x128_sk4" : mode==2 ? "R4_m64n32_sk4" : mode==3 ? "R4_m64n64_sk4" : "R4_ACTIVE_B64";
            auto fn_lin = [&](uint64_t x, uint64_t w, uint64_t y, uint32_t N, uint32_t K) {
                if (mode==0) run_nax(p_nax_64x128_, 64, 128, 128, fl_bf, 64, N, K, x, w, y);
                else if (mode==1) run_sk(p_sk_m32_n128_4sg_, 32, 128, 128, 4, 64, N, K, x, w, y);
                else if (mode==2) run_sk(p_sk_m64_n32_4sg_, 64, 32, 128, 4, 64, N, K, x, w, y);
                else if (mode==3) run_sk(p_sk_m64_n64_4sg_, 64, 64, 128, 4, 64, N, K, x, w, y);
                else encode_bf16_linear(x, w, y, 64, N, K);
            };
            double tq = time_ms([&](){ fn_lin(x_norm_buf_.gpu_addr, L.qkvg_proj.gpu_addr, qkvg_buf_.gpu_addr, GlimmerConfig::QKVG_DIM, H); })*52;
            double to = time_ms([&](){ fn_lin(attn_out_buf_.gpu_addr, L.o_proj.gpu_addr, branch_buf_.gpu_addr, H, GlimmerConfig::Q_DIM); })*52;
            double tg = (mode == 4)
                ? time_ms([&](){ encode_bf16_mlp_gu_silu(x_norm_buf_.gpu_addr, L, 64); })*52
                : time_ms([&](){ fn_lin(x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr, 2*INTER, H); })*52;
            double td = time_ms([&](){ fn_lin(mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr, H, INTER); })*52;
            printf("  B=64 %-14s: qkvg=%.1f o=%.1f gu=%.1f down=%.1f | TOTAL=%.1f ms\n", nm, tq, to, tg, td, tq+to+tg+td);
        }
        printf("  R4 Fused gu_silu x52: B16=%.1f | B32=%.1f | B64=%.1f | PF512_64x64=%.1f | PF512_32x128=%.1f | PF1024_32x128=%.1f (vs 1024 un-fused %.1f)\n",
               time_ms([&](){ run_fused_gu(p_gu_silu_nax_m16_, 16, 16, false); })*52,
               time_ms([&](){ run_fused_gu(p_gu_silu_nax_m32_, 32, 32, false); })*52,
               time_ms([&](){ run_fused_gu(p_gu_silu_nax_m64_, 64, 64, false); })*52,
               time_ms([&](){ run_fused_gu(p_gu_silu_nax_swiz_, 64, 512, true); })*52,
               time_ms([&](){
                   Bf16NaxParams np{512, (int32_t)INTER, (int32_t)H, fl_bf, 1u, 1.0f, 0.0f};
                   uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
                   mm_argtable_set_addr(at_, 0, x_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, L.gate_up_proj.gpu_addr);
                   mm_argtable_set_addr(at_, 2, mlp_mid_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                   mm_enc_set_pipeline(ctx_, p_gu_silu_nax_swiz_32x128_); mm_enc_set_argtable(ctx_, at_);
                   mm_enc_dispatch_tg(ctx_, 512u >> 5, (INTER + 127u) >> 7, 1, 128, 1, 1);
               })*52,
               time_ms([&](){
                   Bf16NaxParams np{1024, (int32_t)INTER, (int32_t)H, fl_bf, 1u, 1.0f, 0.0f};
                   uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
                   mm_argtable_set_addr(at_, 0, x_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, L.gate_up_proj.gpu_addr);
                   mm_argtable_set_addr(at_, 2, mlp_mid_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                   mm_enc_set_pipeline(ctx_, p_gu_silu_nax_swiz_32x128_); mm_enc_set_argtable(ctx_, at_);
                   mm_enc_dispatch_tg(ctx_, 1024u >> 5, (INTER + 127u) >> 7, 1, 128, 1, 1);
               })*52,
               time_ms([&](){ encode_bf16_linear(x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr, 1024, 2*INTER, H, true, false, false); mm_enc_barrier(ctx_); SiluSplitParams sp{1024, INTER}; uint64_t spa=mm_push_constants(ctx_,&sp,sizeof(sp)); mm_argtable_set_addr(at_,0,gu_buf_.gpu_addr); mm_argtable_set_addr(at_,1,mlp_mid_buf_.gpu_addr); mm_argtable_set_addr(at_,2,spa); mm_enc_set_pipeline(ctx_,p_silu_split_); mm_enc_set_argtable(ctx_,at_); mm_enc_dispatch_tg(ctx_,(1024*(INTER>>2)+255)>>8,1,1,256,1,1); })*52);

        printf("\n=== 3. LM_HEAD [202048x6656] (ms) ===\n");
        for (uint32_t B : {1u, 4u, 8u, 16u, 32u, 64u}) {
            double t = time_ms([&](){ encode_bf16_linear(x_norm_buf_.gpu_addr, weights_.lm_head.gpu_addr, logits_buf_.gpu_addr, B, V, H, false, true, false); });
            printf("  lm_head B=%2u: %.3f ms (%.1f GB/s)\n", B, t, 2.6897 / (t / 1000.0));
        }

        printf("\n=== 4. PREFILL B=512 NAX TILE SHOOTOUT ===\n");
        auto run_swiz = [&](MMPipeline* pipe, uint32_t tm, uint32_t tn, uint32_t tgs, uint32_t flags, uint32_t M, uint32_t N, uint32_t K, uint64_t x, uint64_t w, uint64_t y) {
            Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, 1u, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x); mm_argtable_set_addr(at_, 1, w);
            mm_argtable_set_addr(at_, 2, y); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (M+tm-1)/tm, (N+tn-1)/tn, 1, tgs, 1, 1);
        };
        for (int mode = 0; mode < 6; ++mode) {
            const char* nm = mode==0 ? "128x64_4sg (old)" : mode==1 ? "swiz_128x64_4sg" : mode==2 ? "swiz_64x128_4sg" : mode==3 ? "swiz_64x64_4sg" : mode==4 ? "swiz_128x128_4sg" : "swiz_128x64_nostr";
            uint32_t fl = (mode==5) ? 1u : fl_bf;
            auto fn_pf = [&](uint64_t x, uint64_t w, uint64_t y, uint32_t N, uint32_t K) {
                if (mode==0) run_nax(p_nax_128x64_, 128, 64, 128, fl, 512, N, K, x, w, y);
                else if (mode==2) run_swiz(p_nax_swiz_64x128_, 64, 128, 128, fl, 512, N, K, x, w, y);
                else if (mode==3) run_swiz(p_nax_swiz_64x64_, 64, 64, 128, fl, 512, N, K, x, w, y);
                else if (mode==4) run_swiz(p_nax_swiz_128x128_4sg_, 128, 128, 128, fl, 512, N, K, x, w, y);
                else run_swiz(p_nax_swiz_128x64_, 128, 64, 128, fl, 512, N, K, x, w, y);
            };
            double tq = time_ms([&](){ fn_pf(x_norm_buf_.gpu_addr, L.qkvg_proj.gpu_addr, qkvg_buf_.gpu_addr, GlimmerConfig::QKVG_DIM, H); })*52;
            double to = time_ms([&](){ fn_pf(attn_out_buf_.gpu_addr, L.o_proj.gpu_addr, branch_buf_.gpu_addr, H, GlimmerConfig::Q_DIM); })*52;
            double tg = time_ms([&](){ fn_pf(x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr, 2*INTER, H); })*52;
            double td = time_ms([&](){ fn_pf(mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr, H, INTER); })*52;
            double tot = tq + to + tg + td;
            double tflops = (512.0 * 50.327) / tot;
            printf("  PF512 %-18s: qkvg=%.1f o=%.1f gu=%.1f down=%.1f | 52L=%.1f ms (%.1f TFLOPS, %.0f tok/s)\n",
                   nm, tq, to, tg, td, tot, tflops, 512000.0 / tot);
        }
        printf("\n=== 4b. B=16 & B=32 VERIFY NAX SHOOTOUT (gu + down x52 ms) ===\n");
        printf("  B=16 gu  : 2sg_sk2=%.1f | 4sg_sk2=%.1f | 2sg_bk64_sk2=%.1f | 4sg_sk1=%.1f\n",
               time_ms([&](){ run_sk(p_sk_m16_n64_2sg_, 16, 64, 64, 2, 16, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m16_n64_4sg_, 16, 64, 128, 2, 16, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m16_n64_2sg_bk64_, 16, 64, 64, 2, 16, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){ run_nax(p_nax_m16_n64_4sg_, 16, 64, 128, fl_bf, 16, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52);
        printf("  B=16 down: n32_sk4=%.1f | n64_4sg_sk4=%.1f | n64_2sg_bk64_sk4=%.1f | n64_4sg_sk1=%.1f\n",
               time_ms([&](){ run_sk(p_sk_m16_n32_2sg_, 16, 32, 64, 4, 16, H, INTER, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m16_n64_4sg_, 16, 64, 128, 4, 16, H, INTER, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m16_n64_2sg_bk64_, 16, 64, 64, 4, 16, H, INTER, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr); })*52,
               time_ms([&](){ run_nax(p_nax_m16_n64_4sg_, 16, 64, 128, fl_bf, 16, H, INTER, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr); })*52);
        printf("  B=32 gu  : n128_sk1=%.1f | n64_4sg_sk1=%.1f | n64_2sg_sk1=%.1f | n64_4sg_sk2=%.1f | n128_bk64_sk2=%.1f\n",
               time_ms([&](){ run_nax(p_nax_m32_n128_4sg_, 32, 128, 128, fl_bf, 32, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){ run_nax(p_nax_m32_n64_4sg_, 32, 64, 128, fl_bf, 32, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){ run_nax(p_nax_m32_n64_2sg_, 32, 64, 64, fl_bf, 32, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m32_n64_4sg_, 32, 64, 128, 2, 32, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m32_n128_4sg_bk64_, 32, 128, 128, 2, 32, 2*INTER, H, x_norm_buf_.gpu_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr); })*52);
        printf("  B=32 down: n128_sk4=%.1f | n64_4sg_sk1=%.1f | n64_4sg_sk2=%.1f | n64_2sg_sk2=%.1f | n128_bk64_sk4=%.1f\n",
               time_ms([&](){ run_sk(p_sk_m32_n128_4sg_, 32, 128, 128, 4, 32, H, INTER, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr); })*52,
               time_ms([&](){ run_nax(p_nax_m32_n64_4sg_, 32, 64, 128, fl_bf, 32, H, INTER, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m32_n64_4sg_, 32, 64, 128, 2, 32, H, INTER, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m32_n64_2sg_, 32, 64, 64, 2, 32, H, INTER, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr); })*52,
               time_ms([&](){ run_sk(p_sk_m32_n128_4sg_bk64_, 32, 128, 128, 4, 32, H, INTER, mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr); })*52);
        // Prefill attention BK=64 vs BK=128
        {
            GlimmerDecodeAttnParams ap{512u, GlimmerConfig::HQ, GlimmerConfig::HK, 2048u, GlimmerConfig::SWA_WINDOW, GlimmerConfig::SWA_CAP, 1u, 0u, 0u, GlimmerConfig::QKVG_DIM, GlimmerConfig::Q_DIM + 2u*GlimmerConfig::KV_DIM, GlimmerConfig::ATTN_SCALE};
            auto run_attn = [&](MMPipeline* pipe, bool swap_grid) {
                uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
                mm_argtable_set_addr(at_, 0, q_hm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, k_cache_[0].gpu_addr);
                mm_argtable_set_addr(at_, 2, v_cache_[0].gpu_addr); mm_argtable_set_addr(at_, 3, qkvg_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, attn_out_buf_.gpu_addr); mm_argtable_set_addr(at_, 5, apa);
                mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
                if (swap_grid) mm_enc_dispatch_tg(ctx_, 512>>5, GlimmerConfig::HQ, 1, 128, 1, 1);
                else           mm_enc_dispatch_tg(ctx_, GlimmerConfig::HQ, 512>>5, 1, 128, 1, 1);
            };
            double swa_64 = time_ms([&](){ run_attn(p_prefill_nax_, false); })*39;
            double swa_128 = time_ms([&](){ run_attn(p_prefill_nax_bk128_, true); })*39;
            double swa_2b = time_ms([&](){ run_attn(p_prefill_nax_bk128_2b_, true); })*39;
            double swa_gqa16 = time_ms([&](){
                uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
                mm_argtable_set_addr(at_, 0, q_hm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, k_cache_[0].gpu_addr);
                mm_argtable_set_addr(at_, 2, v_cache_[0].gpu_addr); mm_argtable_set_addr(at_, 3, qkvg_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, attn_out_buf_.gpu_addr); mm_argtable_set_addr(at_, 5, apa);
                mm_enc_set_pipeline(ctx_, p_prefill_nax_gqa16_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 512>>1, GlimmerConfig::HK, 1, 128, 1, 1);
            })*39;
            ap.is_sliding = 0u; ap.kv_cap = global_kv_cap_; ap.pos_offset = 8192u;
            double glb_64 = time_ms([&](){ run_attn(p_prefill_nax_, false); })*13;
            double glb_128 = time_ms([&](){ run_attn(p_prefill_nax_bk128_, true); })*13;
            double glb_2b = time_ms([&](){ run_attn(p_prefill_nax_bk128_2b_, true); })*13;
            double glb_gqa16 = time_ms([&](){
                uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
                mm_argtable_set_addr(at_, 0, q_hm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, k_cache_[0].gpu_addr);
                mm_argtable_set_addr(at_, 2, v_cache_[0].gpu_addr); mm_argtable_set_addr(at_, 3, qkvg_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, attn_out_buf_.gpu_addr); mm_argtable_set_addr(at_, 5, apa);
                mm_enc_set_pipeline(ctx_, p_prefill_nax_gqa16_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 512>>1, GlimmerConfig::HK, 1, 128, 1, 1);
            })*13;
            printf("  PF512 Attn BK64 | BK128_4SG | BK128_2B | GQA16_2B:\n    SWA@2K  %.1f | %.1f | %.1f | %.1f ms\n    Glob@8K %.1f | %.1f | %.1f | %.1f ms\n    TOTAL   %.1f | %.1f | %.1f | %.1f ms\n",
                   swa_64, swa_128, swa_2b, swa_gqa16, glb_64, glb_128, glb_2b, glb_gqa16,
                   swa_64+glb_64, swa_128+glb_128, swa_2b+glb_2b, swa_gqa16+glb_gqa16);
        }

        if (weights_.dflash.loaded) {
            printf("\n=== 5. DFLASH-2 Q4_0 STAGE BREAKDOWN (BS=16) ===\n");
            for (uint32_t qsk : {1u, 2u, 4u, 6u, 8u}) {
                q4_sk_ = qsk;
                double t_ing = time_ms([&](){ encode_dflash_ingest(0u, 256u, 6u); });
                double t_prop = time_ms([&](){ encode_dflash_propose(0u, 262u, 0u); });
                printf("  q4_sk=%u: ingest(6)=%.3f ms | propose(16)=%.3f ms | TOTAL=%.3f ms\n", qsk, t_ing, t_prop, t_ing+t_prop);
            }
            q4_sk_ = 4u;
            const auto& DF = weights_.dflash;
            const auto& DL = DF.layers[0];
            double t_conv = time_ms([&](){ encode_bf16_linear(df_norm_buf_.gpu_addr, DL.attn_conv_proj.gpu_addr, df_conv_proj_buf_.gpu_addr, 16, GlimmerConfig::DF_CONV_PROJ, H, true, false, true); });
            double t_qkv  = time_ms([&](){ encode_q4_linear(df_conv_in_buf_.gpu_addr, DL.qkv_proj, df_qkv_buf_.gpu_addr, 16, true, true); });
            double t_o    = time_ms([&](){ encode_q4_linear(df_attn_buf_.gpu_addr, DL.o_proj, df_branch_buf_.gpu_addr, 16, true, true); });
            double t_gu   = time_ms([&](){ encode_q4_linear(df_conv_in_buf_.gpu_addr, DL.gate_up_proj, gu_buf_.gpu_addr, 16, true, true); });
            double t_dn   = time_ms([&](){ encode_q4_linear(mlp_mid_buf_.gpu_addr, DL.down_proj, df_branch_buf_.gpu_addr, 16, true, true); });
            double t_lm   = time_ms([&](){ encode_q4_linear(df_norm_buf_.gpu_addr, DF.lm_head_q4, logits_buf_.gpu_addr, 15, false, false); });
            double t_t4   = time_ms([&](){ encode_draft_top4_prob(15); });
            printf("  DFlash per-op (q4_sk=4): conv=%.3f(x10=%.2f) qkv=%.3f(x5=%.2f) o=%.3f(x5=%.2f) gu=%.3f(x5=%.2f) dn=%.3f(x5=%.2f) lm_q4=%.3f top4=%.3f\n",
                   t_conv, t_conv*10, t_qkv, t_qkv*5, t_o, t_o*5, t_gu, t_gu*5, t_dn, t_dn*5, t_lm, t_t4);
        }
        fflush(stdout);

    }

    bool run_golden_diag(const std::vector<int32_t>& prompt_ids,
                         std::vector<float>& emb_last8,
                         std::vector<float>& l0_last8,
                         std::vector<float>& last_logits) {
        uint32_t B = (uint32_t)prompt_ids.size();
        if (B == 0 || B > MAX_B) return false;
        std::memcpy(tok_ids_buf_.cpu_ptr, prompt_ids.data(), B * sizeof(int32_t));

        mm_cmd_begin(ctx_); mm_enc_begin(ctx_); encode_embed(B); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        emb_last8.resize(8);
        const uint16_t* hp = static_cast<const uint16_t*>(h_buf_.cpu_ptr) + (size_t)(B - 1) * GlimmerConfig::H;
        for (int i = 0; i < 8; ++i) emb_last8[i] = bf16_to_f32(hp[i]);

        mm_cmd_begin(ctx_); mm_enc_begin(ctx_); encode_layer(0, B, 0, 0, false, false); mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        l0_last8.resize(8);
        for (int i = 0; i < 8; ++i) l0_last8[i] = bf16_to_f32(hp[i]);

        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        for (int l = 1; l < (int)GlimmerConfig::NUM_LAYERS; ++l) encode_layer(l, B, 0, 0, false, false);
        encode_lm_head(1, B - 1, false);
        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);

        last_logits.resize(GlimmerConfig::VOCAB_SIZE);
        std::memcpy(last_logits.data(), logits_buf_.cpu_ptr, GlimmerConfig::VOCAB_SIZE * sizeof(float));
        return true;
    }

private:
    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    std::string device_name_;
    uint64_t phys_mem_bytes_ = 0;
    bool is_ultra_ = false;
    uint32_t max_ctx_ = MAX_NATIVE_CTX;
    uint32_t num_kv_blocks_ = 512;
    uint32_t global_kv_cap_ = 2097152;
    SpecCounters spec_counters_{};
    double load_sec_ = 0.0;

    int df_tap_shift_ = -1;
    bool df_raw_embed_ = true;
    int df_k_ = 15;
    uint32_t target_sk_ = 2;
    uint32_t q4_sk_ = 4;
    int verify_mode_ = 0;
    bool use_dflash_default_ = true;
    bool caterpillar_en_ = true;
    bool bayes_prune_en_ = true;
    bool ngram_en_ = true;
    bool m37_fork_en_ = false;
    uint32_t c8_max_b_ = 64u;
    uint32_t c16_max_b_ = 128u;
    uint32_t c32_max_b_ = 128u;
    uint32_t c64_max_b_ = 192u;
    uint32_t c64_df_bs_ = 4u;
    uint32_t pf_chunk_ = PREFILL_CHUNK;
    bool hyb_pf_nax_ = false;
    bool in_batched_prefill_ = false;
    bool bit_exact_c64_ = false;
    int  lc_stoch_mode_ = 0;
    uint32_t pf_tap_cap_ = 256u;
    uint64_t pending_gpu_ticket_ = 0ull;
    uint32_t c2_max_b_ = 64u;
    float    straggler_w_ = 0.6f;
    bool swiz_pf_en_ = false;
    bool bk128_pf_en_ = false;
    bool fused_gu_en_ = false;
    bool fa_gqa16_en_ = false;
    uint64_t pld_hits_ = 0;
    double t_b4_ema_ = 96.4, t_b8_ema_ = 100.8, t_b16_ema_ = 126.7, t_b32_ema_ = 127.1, t_b64_ema_ = 71.0;
    double t_draft_ema_ = 7.6, t_draft2_ema_ = 5.2, infill_extra_ema_ = 2.3;
    uint64_t fork_hits_ = 0;
    bool timing_calibrated_ = false;
    double cal_t0_ema_ = 1.0, cal_tp_ema_ = 1.0;
    uint64_t tree_hits_ = 0, tree_cycles_ = 0;
    int df_taps_[5] = {0, 12, 24, 36, 48};

    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> kv_arena_;
    std::unique_ptr<MetalArena> p_arena_;
    GlimmerWeights weights_;

    bool prefix_pool_ready_ = false;
    uint64_t prefix_lru_tick_ = 0;
    PrefixEntry prefix_pool_[NUM_PREFIX_SLOTS];
    SlotKvMeta live_slot_meta_[MAX_SLOTS];

    std::vector<MMPipeline*> all_pipes_;
    MMPipeline* p_first_touch_ = nullptr;
    MMPipeline* p_embed_raw_ = nullptr;
    MMPipeline* p_embed_norm_ = nullptr;
    MMPipeline* p_post_add_pre_ = nullptr;
    MMPipeline* p_rms_norm_ = nullptr;
    MMPipeline* p_silu_split_ = nullptr;
    MMPipeline* p_gemv_b1_ = nullptr;
    MMPipeline* p_gemv_gu_b1_ = nullptr;
    MMPipeline* p_gemv_mb4_ = nullptr;
    MMPipeline* p_gemv_mb8_ = nullptr;
    MMPipeline* p_gemv_gu_mb4_ = nullptr;
    MMPipeline* p_gemv_gu_mb8_ = nullptr;
    MMPipeline* p_nax_128x64_ = nullptr;
    MMPipeline* p_nax_64x128_ = nullptr;
    MMPipeline* p_nax_128x128_ = nullptr;
    MMPipeline* p_nax_swiz_128x64_ = nullptr;
    MMPipeline* p_nax_swiz_64x128_ = nullptr;
    MMPipeline* p_nax_swiz_64x64_ = nullptr;
    MMPipeline* p_nax_swiz_128x128_4sg_ = nullptr;
    MMPipeline* p_nax_m16_n64_2sg_ = nullptr;
    MMPipeline* p_nax_m16_n64_4sg_ = nullptr;
    MMPipeline* p_nax_m32_n64_4sg_ = nullptr;
    MMPipeline* p_nax_m32_n64_2sg_ = nullptr;
    MMPipeline* p_nax_m32_n128_4sg_ = nullptr;
    MMPipeline* p_sk_m16_n32_2sg_ = nullptr;
    MMPipeline* p_sk_m16_n64_2sg_ = nullptr;
    MMPipeline* p_sk_m16_n64_4sg_ = nullptr;
    MMPipeline* p_sk_m16_n64_2sg_bk64_ = nullptr;
    MMPipeline* p_sk_m32_n64_4sg_ = nullptr;
    MMPipeline* p_sk_m32_n64_2sg_ = nullptr;
    MMPipeline* p_sk_m32_n128_4sg_ = nullptr;
    MMPipeline* p_sk_m32_n128_4sg_bk64_ = nullptr;
    MMPipeline* p_sk_m64_n32_4sg_ = nullptr;
    MMPipeline* p_sk_m64_n64_4sg_ = nullptr;
    MMPipeline* p_sk_m64_n128_4sg_ = nullptr;
    MMPipeline* p_sk_swiz_m64_n128_4sg_ = nullptr;
    MMPipeline* p_sk_m96_n64_4sg_ = nullptr;
    MMPipeline* p_sk_swiz_m128_n64_4sg_ = nullptr;
    MMPipeline* p_nax_m96_n64_ = nullptr;
    MMPipeline* p_nax_m96_n128_ = nullptr;
    MMPipeline* p_sk_m96_n128_4sg_ = nullptr;
    MMPipeline* p_sk_m128_n128_4sg_ = nullptr;
    MMPipeline* p_gu_silu_nax_m16_ = nullptr;
    MMPipeline* p_gu_silu_nax_m32_ = nullptr;
    MMPipeline* p_gu_silu_nax_m64_ = nullptr;
    MMPipeline* p_gu_silu_nax_m96_ = nullptr;
    MMPipeline* p_gu_silu_nax_m128_ = nullptr;
    MMPipeline* p_gu_silu_nax_swiz_ = nullptr;
    MMPipeline* p_gu_silu_nax_swiz_96x64_ = nullptr;
    MMPipeline* p_gu_silu_nax_swiz_128x64_ = nullptr;
    MMPipeline* p_gu_silu_nax_swiz_32x128_ = nullptr;
    MMPipeline* p_prefill_nax_bk128_ = nullptr;
    MMPipeline* p_prefill_nax_bk128_2b_ = nullptr;
    MMPipeline* p_prefill_nax_gqa16_ = nullptr;
    MMPipeline* p_sk_reduce_ = nullptr;
    MMPipeline* p_sk_reduce_gu_ = nullptr;
    MMPipeline* p_qkvg_rope_ = nullptr;
    MMPipeline* p_decode_sdpa_ = nullptr;
    MMPipeline* p_pack_q_hm_ = nullptr;
    MMPipeline* p_prefill_nax_ = nullptr;
    MMPipeline* p_prefill_splitkv_ = nullptr;
    MMPipeline* p_prefill_splitkv_red_ = nullptr;
    MMPipeline* p_argmax1_ = nullptr;
    MMPipeline* p_argmax2_ = nullptr;
    MMPipeline* p_q4_m8_ = nullptr;
    MMPipeline* p_q4_m16_ = nullptr;
    MMPipeline* p_q4_m32_ = nullptr;
    MMPipeline* p_q4_m64_ = nullptr;
    MMPipeline* p_q4_sk_m16_ = nullptr;
    MMPipeline* p_q4_sk_m32_ = nullptr;
    MMPipeline* p_q4_sk_m64_ = nullptr;
    MMPipeline* p_df_concat5_ = nullptr;
    MMPipeline* p_df_concat5_gather_ = nullptr;
    MMPipeline* p_df_conv_prep_ = nullptr;
    MMPipeline* p_df_conv_fin_ = nullptr;
    MMPipeline* p_df_qk_rope_ = nullptr;
    MMPipeline* p_df_qk_rope_batch_ = nullptr;
    MMPipeline* p_df_k_scatter_ = nullptr;
    MMPipeline* p_df_v_ring_ = nullptr;
    MMPipeline* p_df_v_scatter_ = nullptr;
    MMPipeline* p_df_sdpa_ = nullptr;
    MMPipeline* p_df_sdpa_r4_ = nullptr;
    MMPipeline* p_topk_s1_ = nullptr;
    MMPipeline* p_topk_s2_ = nullptr;
    MMPipeline* p_df_top4_s1_ = nullptr;
    MMPipeline* p_df_top4_s2_ = nullptr;
    MMPipeline* p_qkvg_rope_tree_ = nullptr;
    MMPipeline* p_decode_sdpa_tree_ = nullptr;
    MMPipeline* p_qkvg_rope_gtree_ = nullptr;
    MMPipeline* p_decode_sdpa_gtree_ = nullptr;
    MMPipeline* p_df_sdpa_batch_ = nullptr;

    Slice k_cache_[GlimmerConfig::NUM_LAYERS];
    Slice v_cache_[GlimmerConfig::NUM_LAYERS];
    // Contiguous across MAX_SLOTS per DFlash-2 layer: [MAX_SLOTS, DF_KV_CAP, 8, 128]
    Slice df_k_ring_all_[GlimmerConfig::DF_LAYERS];
    Slice df_v_ring_all_[GlimmerConfig::DF_LAYERS];

    Slice tok_ids_buf_;
    Slice batch_slots_buf_;
    Slice batch_pos_buf_;
    Slice gather_rows_buf_;
    Slice h_buf_;
    Slice x_norm_buf_;
    Slice qkvg_buf_;
    Slice q_buf_;
    Slice q_hm_buf_;
    Slice attn_out_buf_;
    Slice branch_buf_;
    Slice gu_buf_;
    Slice mlp_mid_buf_;
    Slice sk_partials_buf_;
    Slice splitkv_ml_buf_;
    Slice logits_buf_;
    Slice argmax_val_buf_;
    Slice argmax_idx_buf_;
    Slice argmax_val2_buf_;
    Slice argmax_tok_buf_;
    Slice argmax_mgn_buf_;
    Slice topk_out_vals_buf_;
    Slice topk_out_ids_buf_;
    Slice df_top4_probs_buf_;
    Slice df_top4_ids_buf_;
    Slice tree_k_buf_;
    Slice tree_v_buf_;
    Slice gtree_k_buf_;
    Slice gtree_v_buf_;
    Slice tree_mask_buf_;
    Slice gtree_meta_buf_;

    Slice df_tap_buf_[5];
    Slice df_cat_buf_;
    Slice df_ctx_h_buf_;
    Slice df_ctx_k_buf_;
    Slice df_ctx_v_buf_;
    Slice df_tok_ids_buf_;
    Slice df_pos_buf_;
    Slice df_h_buf_;
    Slice df_norm_buf_;
    Slice df_lm_in_buf_;
    Slice df_conv_proj_buf_;
    Slice df_conv_in_buf_;
    Slice df_qkv_buf_;
    Slice df_q_buf_;
    Slice df_k_buf_;
    Slice df_attn_buf_;
    Slice df_branch_buf_;

    bool compile_pipelines() {
        struct Entry { const char* name; MMPipeline** dst; };
        std::vector<Entry> list = {
            {"embed_gather_raw_bf16", &p_embed_raw_},
            {"embed_norm_and_pre_norm_bf16", &p_embed_norm_},
            {"post_norm_add_pre_norm_bf16", &p_post_add_pre_},
            {"rms_norm_bf16", &p_rms_norm_},
            {"silu_split_gu_bf16", &p_silu_split_},
            {"gemv_bf16_b1", &p_gemv_b1_},
            {"gemv_bf16_gu_silu_b1", &p_gemv_gu_b1_},
            {"gemv_bf16_mb4", &p_gemv_mb4_},
            {"gemv_bf16_mb8", &p_gemv_mb8_},
            {"gemv_bf16_gu_silu_mb4", &p_gemv_gu_mb4_},
            {"gemv_bf16_gu_silu_mb8", &p_gemv_gu_mb8_},
            {"gemm_bf16_nax_128x64", &p_nax_128x64_},
            {"gemm_bf16_nax_64x128", &p_nax_64x128_},
            {"gemm_bf16_nax_128x128", &p_nax_128x128_},
            {"gemm_bf16_nax_swiz_128x64", &p_nax_swiz_128x64_},
            {"gemm_bf16_nax_swiz_64x128", &p_nax_swiz_64x128_},
            {"gemm_bf16_nax_swiz_64x64", &p_nax_swiz_64x64_},
            {"gemm_bf16_nax_swiz_128x128_4sg", &p_nax_swiz_128x128_4sg_},
            {"gemm_bf16_nax_m16_n64_2sg", &p_nax_m16_n64_2sg_},
            {"gemm_bf16_nax_m16_n64_4sg", &p_nax_m16_n64_4sg_},
            {"gemm_bf16_nax_m32_n64_4sg", &p_nax_m32_n64_4sg_},
            {"gemm_bf16_nax_m32_n64_2sg", &p_nax_m32_n64_2sg_},
            {"gemm_bf16_nax_m32_n128_4sg", &p_nax_m32_n128_4sg_},
            {"gemm_bf16_dir_sk_m16_n32_2sg", &p_sk_m16_n32_2sg_},
            {"gemm_bf16_dir_sk_m16_n64_2sg", &p_sk_m16_n64_2sg_},
            {"gemm_bf16_dir_sk_m16_n64_4sg", &p_sk_m16_n64_4sg_},
            {"gemm_bf16_dir_sk_m16_n64_2sg_bk64", &p_sk_m16_n64_2sg_bk64_},
            {"gemm_bf16_dir_sk_m32_n64_4sg", &p_sk_m32_n64_4sg_},
            {"gemm_bf16_dir_sk_m32_n64_2sg", &p_sk_m32_n64_2sg_},
            {"gemm_bf16_dir_sk_m32_n128_4sg", &p_sk_m32_n128_4sg_},
            {"gemm_bf16_dir_sk_m32_n128_4sg_bk64", &p_sk_m32_n128_4sg_bk64_},
            {"gemm_bf16_dir_sk_m64_n32_4sg", &p_sk_m64_n32_4sg_},
            {"gemm_bf16_dir_sk_m64_n64_4sg", &p_sk_m64_n64_4sg_},
            {"gemm_bf16_dir_sk_m64_n128_4sg", &p_sk_m64_n128_4sg_},
            {"gemm_bf16_dir_sk_swiz_m64_n128_4sg", &p_sk_swiz_m64_n128_4sg_},
            {"gemm_bf16_dir_sk_m96_n64_4sg",     &p_sk_m96_n64_4sg_},
            {"gemm_bf16_dir_sk_swiz_m128_n64_4sg", &p_sk_swiz_m128_n64_4sg_},
            {"gemm_bf16_nax_m96_n64_4sg", &p_nax_m96_n64_},
            {"gemm_bf16_nax_m96_n128_4sg", &p_nax_m96_n128_},
            {"gemm_bf16_dir_sk_m96_n128_4sg", &p_sk_m96_n128_4sg_},
            {"gemm_bf16_dir_sk_m128_n128_4sg", &p_sk_m128_n128_4sg_},
            {"gemm_bf16_gu_silu_nax_m16_n64", &p_gu_silu_nax_m16_},
            {"gemm_bf16_gu_silu_nax_m32_n64", &p_gu_silu_nax_m32_},
            {"gemm_bf16_gu_silu_nax_m64_n64", &p_gu_silu_nax_m64_},
            {"gemm_bf16_gu_silu_nax_m96_n64", &p_gu_silu_nax_m96_},
            {"gemm_bf16_gu_silu_nax_m128_n64", &p_gu_silu_nax_m128_},
            {"gemm_bf16_gu_silu_nax_swiz_64x64", &p_gu_silu_nax_swiz_},
            {"gemm_bf16_gu_silu_nax_swiz_96x64", &p_gu_silu_nax_swiz_96x64_},
            {"gemm_bf16_gu_silu_nax_swiz_128x64", &p_gu_silu_nax_swiz_128x64_},
            {"gemm_bf16_gu_silu_nax_swiz_32x128", &p_gu_silu_nax_swiz_32x128_},
            {"glimmer_gqa_prefill_nax_gate_bk128", &p_prefill_nax_bk128_},
            {"glimmer_gqa_prefill_nax_gate_bk128_2b", &p_prefill_nax_bk128_2b_},
            {"glimmer_gqa_prefill_nax_gate_gqa16_bk128", &p_prefill_nax_gqa16_},
            {"gemm_bf16_sk_reduce", &p_sk_reduce_},
            {"gemm_sk_reduce_gu_silu", &p_sk_reduce_gu_},
            {"glimmer_qkvg_norm_rope_kv_write", &p_qkvg_rope_},
            {"glimmer_gqa_decode_sdpa_gate", &p_decode_sdpa_},
            {"glimmer_pack_q_hm", &p_pack_q_hm_},
            {"glimmer_gqa_prefill_nax_gate", &p_prefill_nax_},
            {"glimmer_gqa_prefill_splitkv_nax", &p_prefill_splitkv_},
            {"glimmer_gqa_prefill_splitkv_reduce_gate", &p_prefill_splitkv_red_},
            {"argmax_f32_stage1", &p_argmax1_},
            {"argmax_f32_stage2", &p_argmax2_},
            {"gemm_q4_bn32_bk128_m8", &p_q4_m8_},
            {"gemm_q4_bn32_bk128_m16", &p_q4_m16_},
            {"gemm_q4_bn32_bk128_m32", &p_q4_m32_},
            {"gemm_q4_bn32_bk128_m64", &p_q4_m64_},
            {"gemm_q4_bn32_bk128_sk_m16", &p_q4_sk_m16_},
            {"gemm_q4_bn32_bk128_sk_m32", &p_q4_sk_m32_},
            {"gemm_q4_bn32_bk128_sk_m64", &p_q4_sk_m64_},
            {"dflash_concat5_bf16", &p_df_concat5_},
            {"dflash_concat5_gather_bf16", &p_df_concat5_gather_},
            {"dflash2_conv_prepare", &p_df_conv_prep_},
            {"dflash2_conv_finish_add_norm", &p_df_conv_fin_},
            {"dflash2_qk_norm_rope", &p_df_qk_rope_},
            {"dflash2_qk_norm_rope_batch", &p_df_qk_rope_batch_},
            {"dflash2_k_norm_rope_scatter", &p_df_k_scatter_},
            {"dflash2_v_write_ring", &p_df_v_ring_},
            {"dflash2_v_write_ring_scatter", &p_df_v_scatter_},
            {"dflash2_noncausal_sdpa", &p_df_sdpa_},
            {"dflash2_noncausal_sdpa_r4", &p_df_sdpa_r4_},
            {"topk_f32_stage1", &p_topk_s1_},
            {"topk_f32_stage2", &p_topk_s2_},
            {"draft_top4_prob_stage1", &p_df_top4_s1_},
            {"draft_top4_prob_stage2", &p_df_top4_s2_},
            {"glimmer_qkvg_norm_rope_kv_write_tree", &p_qkvg_rope_tree_},
            {"glimmer_gqa_decode_sdpa_gate_tree", &p_decode_sdpa_tree_},
            {"glimmer_qkvg_norm_rope_kv_write_gtree", &p_qkvg_rope_gtree_},
            {"glimmer_gqa_decode_sdpa_gate_gtree", &p_decode_sdpa_gtree_},
            {"dflash2_noncausal_sdpa_batch", &p_df_sdpa_batch_},
        };
        std::atomic<size_t> next{0};
        std::atomic<bool> ok{true};
        unsigned nt = std::min<unsigned>(4, (unsigned)list.size());
        std::vector<std::thread> ts;
        for (unsigned t = 0; t < nt; ++t) {
            ts.emplace_back([&]() {
                while (ok.load(std::memory_order_relaxed)) {
                    size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= list.size()) break;
                    MMPipeline* p = mm_pipeline_create(ctx_, list[i].name);
                    if (!p) {
                        fprintf(stderr, "[engine] Failed pipeline: %s\n", list[i].name);
                        ok.store(false);
                        break;
                    }
                    *(list[i].dst) = p;
                }
            });
        }
        for (auto& th : ts) th.join();
        if (!ok.load()) return false;
        for (const auto& e : list) all_pipes_.push_back(*(e.dst));
        return true;
    }

    bool alloc_kv_and_scratch() {
        constexpr uint32_t H = GlimmerConfig::H;
        constexpr uint32_t INTER = GlimmerConfig::INTER;
        constexpr uint32_t V = GlimmerConfig::VOCAB_SIZE;
        constexpr uint32_t HK = GlimmerConfig::HK;
        constexpr uint32_t HD = GlimmerConfig::HD;

        size_t kv_bytes = 0;
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            // Dynamic Lazy-Paged Elastic Contiguous KV Pool:
            // SWA layers (39): [MAX_SLOTS(64), HK(2), SWA_CAP(4096), HD(128)] -> 9.75 GiB virtual (demand-paged)
            // Global layers (13): [HK(2), global_kv_cap_ (up to 512*4096=2M), HD(128)] -> 13-26 GiB virtual (demand-paged!)
            if (GlimmerConfig::is_sliding(l)) kv_bytes += 2ull * MAX_SLOTS * HK * GlimmerConfig::SWA_CAP * HD * 2ull;
            else                              kv_bytes += 2ull * HK * global_kv_cap_ * HD * 2ull;
        }
        size_t df_kv_bytes = weights_.dflash.loaded
            ? (2ull * MAX_SLOTS * GlimmerConfig::DF_LAYERS * GlimmerConfig::DF_KV_CAP * GlimmerConfig::DF_KV_HEADS * 128ull * 2ull)
            : 0ull;
        size_t scratch_hint = 1280ull << 20;
        kv_arena_ = std::make_unique<MetalArena>(ctx_, MetalArena::SLAB_SIZE, kv_bytes + df_kv_bytes + scratch_hint);

        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            size_t sz = GlimmerConfig::is_sliding(l)
                ? ((size_t)MAX_SLOTS * HK * GlimmerConfig::SWA_CAP * HD * 2ull)
                : ((size_t)HK * global_kv_cap_ * HD * 2ull);
            k_cache_[l] = kv_arena_->alloc(sz);
            v_cache_[l] = kv_arena_->alloc(sz);
        }

        tok_ids_buf_     = kv_arena_->alloc(std::max<size_t>(MAX_B, max_ctx_) * sizeof(int32_t));
        batch_slots_buf_ = kv_arena_->alloc((size_t)MAX_B * sizeof(uint32_t));
        batch_pos_buf_   = kv_arena_->alloc((size_t)MAX_B * sizeof(uint32_t));
        gather_rows_buf_ = kv_arena_->alloc((size_t)MAX_B * sizeof(uint32_t));
        h_buf_           = kv_arena_->alloc((size_t)MAX_B * H * 2);
        x_norm_buf_      = kv_arena_->alloc((size_t)MAX_B * H * 2);
        qkvg_buf_        = kv_arena_->alloc((size_t)MAX_B * GlimmerConfig::QKVG_DIM * 2);
        q_buf_           = kv_arena_->alloc((size_t)MAX_B * GlimmerConfig::Q_DIM * 2);
        q_hm_buf_        = kv_arena_->alloc((size_t)MAX_B * GlimmerConfig::Q_DIM * 2);
        attn_out_buf_    = kv_arena_->alloc((size_t)MAX_B * GlimmerConfig::Q_DIM * 2);
        branch_buf_      = kv_arena_->alloc((size_t)MAX_B * H * 2);
        gu_buf_          = kv_arena_->alloc((size_t)MAX_B * 2u * INTER * 2);
        mlp_mid_buf_     = kv_arena_->alloc((size_t)MAX_B * INTER * 2);
        sk_partials_buf_ = kv_arena_->alloc((size_t)MAX_SK * 64u * 2u * INTER * sizeof(float));
        splitkv_ml_buf_  = kv_arena_->alloc(32ull * GlimmerConfig::HQ * 256ull * sizeof(float) * 2ull);
        logits_buf_      = kv_arena_->alloc(256ull * V * sizeof(float));
        argmax_val_buf_  = kv_arena_->alloc(256ull * 256u * sizeof(float));
        argmax_idx_buf_  = kv_arena_->alloc(256ull * 256u * sizeof(int32_t));
        argmax_val2_buf_ = kv_arena_->alloc(256ull * 256u * sizeof(float));
        argmax_tok_buf_  = kv_arena_->alloc(256ull * sizeof(int32_t));
        argmax_mgn_buf_  = kv_arena_->alloc(256ull * sizeof(float));
        topk_out_vals_buf_ = kv_arena_->alloc(256ull * 64ull * sizeof(float));
        topk_out_ids_buf_  = kv_arena_->alloc(256ull * 64ull * sizeof(int32_t));
        df_top4_probs_buf_ = kv_arena_->alloc(256ull * 4ull * sizeof(float));
        df_top4_ids_buf_   = kv_arena_->alloc(256ull * 4ull * sizeof(int32_t));
        tree_k_buf_        = kv_arena_->alloc((size_t)GlimmerConfig::NUM_LAYERS * 16ull * GlimmerConfig::HK * GlimmerConfig::HD * 2ull);
        tree_v_buf_        = kv_arena_->alloc((size_t)GlimmerConfig::NUM_LAYERS * 16ull * GlimmerConfig::HK * GlimmerConfig::HD * 2ull);
        gtree_k_buf_       = kv_arena_->alloc((size_t)GlimmerConfig::NUM_LAYERS * 64ull * GlimmerConfig::HK * GlimmerConfig::HD * 2ull);
        gtree_v_buf_       = kv_arena_->alloc((size_t)GlimmerConfig::NUM_LAYERS * 64ull * GlimmerConfig::HK * GlimmerConfig::HD * 2ull);
        tree_mask_buf_     = kv_arena_->alloc(64ull * sizeof(uint64_t));
        gtree_meta_buf_    = kv_arena_->alloc(64ull * sizeof(uint64_t));

        if (weights_.dflash.loaded) {
            for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
                size_t sz = (size_t)MAX_SLOTS * GlimmerConfig::DF_KV_CAP * GlimmerConfig::DF_KV_HEADS * 128ull * 2ull;
                df_k_ring_all_[l] = kv_arena_->alloc(sz);
                df_v_ring_all_[l] = kv_arena_->alloc(sz);
            }
            for (int t = 0; t < 5; ++t) df_tap_buf_[t] = kv_arena_->alloc((size_t)MAX_B * H * 2);
            df_cat_buf_       = kv_arena_->alloc((size_t)MAX_B * 5u * H * 2);
            df_ctx_h_buf_     = kv_arena_->alloc((size_t)MAX_B * H * 2);
            df_ctx_k_buf_     = kv_arena_->alloc((size_t)MAX_B * GlimmerConfig::DF_KV_DIM * 2);
            df_ctx_v_buf_     = kv_arena_->alloc((size_t)MAX_B * GlimmerConfig::DF_KV_DIM * 2);
            // 512 rows = 64 slots x BS=8 (or 64 x BS=4 / 32 x BS=8 / 16 x BS=16), lazy-faulted (+0.00 GiB cold RSS!)
            constexpr size_t DF_MAX_B = 512;
            df_tok_ids_buf_   = kv_arena_->alloc(DF_MAX_B * sizeof(int32_t));
            df_pos_buf_       = kv_arena_->alloc(DF_MAX_B * sizeof(uint32_t));
            df_h_buf_         = kv_arena_->alloc(DF_MAX_B * H * 2);
            df_norm_buf_      = kv_arena_->alloc(DF_MAX_B * H * 2);
            df_lm_in_buf_     = kv_arena_->alloc(256ull * H * 2); // fixes R6 c32 64-row cap & supports c64 up to 256!
            df_conv_proj_buf_ = kv_arena_->alloc(DF_MAX_B * GlimmerConfig::DF_CONV_PROJ * 2);
            df_conv_in_buf_   = kv_arena_->alloc(DF_MAX_B * H * 2);
            df_qkv_buf_       = kv_arena_->alloc(DF_MAX_B * (GlimmerConfig::DF_Q_DIM + 2u * GlimmerConfig::DF_KV_DIM) * 2);
            df_q_buf_         = kv_arena_->alloc(DF_MAX_B * GlimmerConfig::DF_Q_DIM * 2);
            df_k_buf_         = kv_arena_->alloc(DF_MAX_B * GlimmerConfig::DF_KV_DIM * 2);
            df_attn_buf_      = kv_arena_->alloc(DF_MAX_B * GlimmerConfig::DF_Q_DIM * 2);
            df_branch_buf_    = kv_arena_->alloc(DF_MAX_B * H * 2);
        }

        mm_residency_commit(ctx_); // Lazy GPU-demand KV faulting (saves ~12+ GiB wired GPU RAM!)
        return true;
    }

    static inline bool can_use_gpu_topk(const SamplingParams& sp) {
        return sp.temperature > 0.0f && sp.top_k >= 1 && sp.top_k <= 64 && sp.rep_penalty == 1.0f;
    }

    int32_t forward_single(uint32_t slot, uint32_t pos_offset, const int32_t* tokens, uint32_t B,
                           bool want_all_logits, bool capture_taps, bool run_argmax = true, uint32_t run_topk = 0u) {
        sync_pending_gpu_on_cpu();
        std::memcpy(tok_ids_buf_.cpu_ptr, tokens, B * sizeof(int32_t));
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        encode_embed(B);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            encode_layer(l, B, slot, pos_offset, false, capture_taps, 0u, false, want_all_logits);
        }
        uint32_t lm_B = want_all_logits ? B : 1u;
        uint32_t lm_row0 = want_all_logits ? 0u : (B - 1u);
        encode_lm_head(lm_B, lm_row0, false);
        if (run_topk > 0u) encode_topk_f32(lm_B, run_topk);
        else if (run_argmax) encode_argmax(lm_B);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        return (run_argmax || run_topk > 0u) ? static_cast<const int32_t*>(argmax_tok_buf_.cpu_ptr)[lm_B - 1u] : -1;
    }

    void forward_batched(const int32_t* tokens, const uint32_t* slot_ids, const uint32_t* pos_arr,
                         uint32_t B_tot, bool capture_taps, bool run_argmax, uint32_t run_topk = 0u) {
        sync_pending_gpu_on_cpu();
        std::memcpy(tok_ids_buf_.cpu_ptr, tokens, B_tot * sizeof(int32_t));
        std::memcpy(batch_slots_buf_.cpu_ptr, slot_ids, B_tot * sizeof(uint32_t));
        std::memcpy(batch_pos_buf_.cpu_ptr, pos_arr, B_tot * sizeof(uint32_t));
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        encode_embed(B_tot);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            encode_layer(l, B_tot, 0, 0, true, capture_taps);
        }
        encode_lm_head(B_tot, 0, false);
        if (run_topk > 0u) encode_topk_f32(B_tot, run_topk);
        else if (run_argmax) encode_argmax(B_tot);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void forward_tree(uint32_t slot, uint32_t pos_offset, const int32_t* tokens, const uint32_t* pos_arr,
                      uint32_t main_B, uint32_t B_tot, bool capture_taps, bool run_argmax, uint32_t run_topk = 0u) {
        sync_pending_gpu_on_cpu();
        std::memcpy(tok_ids_buf_.cpu_ptr, tokens, B_tot * sizeof(int32_t));
        std::memcpy(batch_pos_buf_.cpu_ptr, pos_arr, B_tot * sizeof(uint32_t));
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        encode_embed(B_tot);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            encode_layer(l, B_tot, slot, pos_offset, false, capture_taps, main_B);
        }
        encode_lm_head(B_tot, 0, false);
        if (run_topk > 0u) encode_topk_f32(B_tot, run_topk);
        else if (run_argmax) encode_argmax(B_tot);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void forward_gtree(uint32_t slot, uint32_t pos_offset, const int32_t* tokens, const uint32_t* pos_arr,
                       const uint64_t* mask_arr, uint32_t main_B, uint32_t B_tot,
                       bool capture_taps, bool run_argmax, uint32_t run_topk = 0u) {
        sync_pending_gpu_on_cpu();
        std::memcpy(tok_ids_buf_.cpu_ptr, tokens, B_tot * sizeof(int32_t));
        std::memcpy(batch_pos_buf_.cpu_ptr, pos_arr, B_tot * sizeof(uint32_t));
        std::memcpy(tree_mask_buf_.cpu_ptr, mask_arr, B_tot * sizeof(uint64_t));
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        encode_embed(B_tot);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            encode_layer(l, B_tot, slot, pos_offset, false, capture_taps, main_B, true);
        }
        encode_lm_head(B_tot, 0, false);
        if (run_topk > 0u) encode_topk_f32(B_tot, run_topk);
        else if (run_argmax) encode_argmax(B_tot);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // Move 37 Wave 3B: Multi-Slot Batched General Tree Verify (B_tot <= 64 across ns <= 4 concurrent streams!)
    void forward_batched_gtree(const int32_t* tokens, const uint64_t* slot_meta, const uint32_t* pos_arr,
                               const uint64_t* mask_arr, uint32_t B_tot,
                               bool capture_taps, bool run_argmax, uint32_t run_topk = 0u) {
        sync_pending_gpu_on_cpu();
        std::memcpy(tok_ids_buf_.cpu_ptr, tokens, B_tot * sizeof(int32_t));
        std::memcpy(gtree_meta_buf_.cpu_ptr, slot_meta, B_tot * sizeof(uint64_t));
        std::memcpy(batch_pos_buf_.cpu_ptr, pos_arr, B_tot * sizeof(uint32_t));
        std::memcpy(tree_mask_buf_.cpu_ptr, mask_arr, B_tot * sizeof(uint64_t));
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        encode_embed(B_tot);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            encode_layer(l, B_tot, 0u, 0u, true, capture_taps, 0u, true);
        }
        encode_lm_head(B_tot, 0, false);
        if (run_topk > 0u) encode_topk_f32(B_tot, run_topk);
        else if (run_argmax) encode_argmax(B_tot);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    struct MultiKvCommit { uint32_t packed_sid; uint32_t src_node; uint32_t dst_pos; };
    void commit_multi_gtree_kv(const MultiKvCommit* commits, uint32_t n_commits) {
        if (n_commits == 0u) return;
        constexpr uint32_t HK = GlimmerConfig::HK, HD = GlimmerConfig::HD;
        constexpr size_t layer_gtree_stride = 64ull * HK * HD * 2ull;
        constexpr size_t row_bytes = HD * 2ull;
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            bool is_swa = GlimmerConfig::is_sliding(l);
            uint32_t cap = is_swa ? GlimmerConfig::SWA_CAP : global_kv_cap_;
            size_t slot_stride = (size_t)HK * cap * HD * 2ull;
            size_t head_stride = (size_t)cap * HD * 2ull;
            for (uint32_t c = 0; c < n_commits; ++c) {
                uint32_t swa_sid = commits[c].packed_sid & 0xFFu;
                uint32_t kv_blk  = commits[c].packed_sid >> 8;
                uint32_t kslot = is_swa ? (commits[c].dst_pos & (cap - 1u)) : commits[c].dst_pos;
                for (uint32_t kh = 0; kh < HK; ++kh) {
                    size_t src_off = (size_t)l * layer_gtree_stride + ((size_t)commits[c].src_node * HK + kh) * row_bytes;
                    size_t dst_off = is_swa
                        ? ((size_t)swa_sid * slot_stride + (size_t)kh * head_stride + (size_t)kslot * row_bytes)
                        : ((size_t)kh * head_stride + ((size_t)kv_blk * KV_BLOCK_TOK + kslot) * row_bytes);
                    mm_enc_copy_buf(ctx_, gtree_k_buf_.buf, gtree_k_buf_.offset + src_off,
                                    k_cache_[l].buf, k_cache_[l].offset + dst_off, row_bytes);
                    mm_enc_copy_buf(ctx_, gtree_v_buf_.buf, gtree_v_buf_.offset + src_off,
                                    v_cache_[l].buf, v_cache_[l].offset + dst_off, row_bytes);
                }
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void commit_gtree_kv_and_ingest(uint32_t packed_sid, uint32_t base_pos, uint32_t main_B,
                                    const uint32_t* path_nodes, const uint32_t* gather_rows,
                                    const uint32_t* gather_sids, const uint32_t* gather_poss, uint32_t n_gather) {
        sync_pending_gpu_on_cpu();
        uint32_t swa_sid = packed_sid & 0xFFu;
        uint32_t kv_blk  = packed_sid >> 8;
        constexpr uint32_t HK = GlimmerConfig::HK, HD = GlimmerConfig::HD;
        constexpr size_t layer_gtree_stride = 64ull * HK * HD * 2ull;
        constexpr size_t row_bytes = HD * 2ull;
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            bool is_swa = GlimmerConfig::is_sliding(l);
            uint32_t cap = is_swa ? GlimmerConfig::SWA_CAP : global_kv_cap_;
            size_t slot_stride = (size_t)HK * cap * HD * 2ull;
            size_t head_stride = (size_t)cap * HD * 2ull;
            for (uint32_t k = 0; k < n_gather; ++k) {
                uint32_t node = path_nodes[k];
                if (node < main_B) continue; // main chain rows already written directly to k_cache/v_cache!
                uint32_t dst_pos = base_pos + k;
                uint32_t kslot = is_swa ? (dst_pos & (cap - 1u)) : dst_pos;
                for (uint32_t kh = 0; kh < HK; ++kh) {
                    size_t src_off = (size_t)l * layer_gtree_stride + ((size_t)node * HK + kh) * row_bytes;
                    size_t dst_off = is_swa
                        ? ((size_t)swa_sid * slot_stride + (size_t)kh * head_stride + (size_t)kslot * row_bytes)
                        : ((size_t)kh * head_stride + ((size_t)kv_blk * KV_BLOCK_TOK + kslot) * row_bytes);
                    mm_enc_copy_buf(ctx_, gtree_k_buf_.buf, gtree_k_buf_.offset + src_off,
                                    k_cache_[l].buf, k_cache_[l].offset + dst_off, row_bytes);
                    mm_enc_copy_buf(ctx_, gtree_v_buf_.buf, gtree_v_buf_.offset + src_off,
                                    v_cache_[l].buf, v_cache_[l].offset + dst_off, row_bytes);
                }
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (weights_.dflash.loaded && n_gather > 0) {
            dflash_ingest_scatter_batch(gather_rows, gather_sids, gather_poss, n_gather);
        }
    }

    // Move 37 Stage-2: Batched non-causal DFlash-2 conditional diffusion infill for 1..3 fork roots in ONE CB!
    void dflash_propose_infill_batch(uint32_t slot, uint32_t ctx_end, uint32_t ctx_floor,
                                     int32_t last_tok, const int32_t* draft_toks,
                                     uint32_t n_forks, const uint32_t* fork_par, const int32_t* fork_alt,
                                     const uint32_t* fork_len, int32_t fork_out[3][16]) {
        sync_pending_gpu_on_cpu();
        constexpr uint32_t BS = GlimmerConfig::DF_BLOCK; // 16
        constexpr uint32_t H = GlimmerConfig::H;
        constexpr uint32_t INTER = GlimmerConfig::DF_INTER;
        const auto& DF = weights_.dflash;
        uint32_t B_tot = n_forks * BS;

        int32_t* ids = static_cast<int32_t*>(df_tok_ids_buf_.cpu_ptr);
        uint32_t* pos_a = static_cast<uint32_t*>(df_pos_buf_.cpu_ptr);
        DFlash2BatchAttnParams bap{};
        bap.n_slots = n_forks; bap.block_size = BS; bap.window = GlimmerConfig::DF_WINDOW;
        bap.ring_cap = GlimmerConfig::DF_KV_CAP;
        bap.kv_stride = DF.use_q4 ? (GlimmerConfig::DF_Q_DIM + 2u * GlimmerConfig::DF_KV_DIM) : GlimmerConfig::DF_KV_DIM;
        bap.v_col_off = DF.use_q4 ? (GlimmerConfig::DF_Q_DIM + GlimmerConfig::DF_KV_DIM) : 0u;
        bap.scale = GlimmerConfig::ATTN_SCALE;
        for (uint32_t f = 0; f < n_forks; ++f) {
            bap.slot_ids[f] = slot;
            bap.ctx_ends[f] = ctx_end;
            bap.ctx_floors[f] = ctx_floor;
            uint32_t par = fork_par[f];
            ids[f * BS + 0u] = last_tok;
            pos_a[f * BS + 0u] = ctx_end;
            for (uint32_t j = 0; j < par && j + 1u < BS; ++j) {
                ids[f * BS + j + 1u] = draft_toks[j];
                pos_a[f * BS + j + 1u] = ctx_end + j + 1u;
            }
            if (par + 1u < BS) {
                ids[f * BS + par + 1u] = fork_alt[f];
                pos_a[f * BS + par + 1u] = ctx_end + par + 1u;
            }
            for (uint32_t j = par + 2u; j < BS; ++j) {
                ids[f * BS + j] = (int32_t)GlimmerConfig::DF_MASK_TOKEN;
                pos_a[f * BS + j] = ctx_end + j;
            }
        }

        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        {
            EmbedParams ep{B_tot, H, GlimmerConfig::RMS_EPS, 0u};
            uint64_t pa = mm_push_constants(ctx_, &ep, sizeof(ep));
            mm_argtable_set_addr(at_, 0, df_tok_ids_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, p_embed_raw_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        {
            RmsNormParams rp{B_tot, H, GlimmerConfig::RMS_EPS};
            uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
            mm_argtable_set_addr(at_, 0, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, DF.layers[0].input_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, df_norm_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 3, rpa);
            mm_enc_set_pipeline(ctx_, p_rms_norm_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        uint32_t qkv_stride = GlimmerConfig::DF_Q_DIM + 2u * GlimmerConfig::DF_KV_DIM;
        for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            encode_bf16_linear(df_norm_buf_.gpu_addr, DL.attn_conv_proj.gpu_addr, df_conv_proj_buf_.gpu_addr,
                               B_tot, GlimmerConfig::DF_CONV_PROJ, H, true, false, true);
            mm_enc_barrier(ctx_);

            DraftConvParams cp0{B_tot, H, GlimmerConfig::DF_CONV_GROUP, GlimmerConfig::DF_CONV_GROUPS, BS, 0u, 0u, GlimmerConfig::RMS_EPS};
            uint64_t cp0a = mm_push_constants(ctx_, &cp0, sizeof(cp0));
            mm_argtable_set_addr(at_, 0, df_norm_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr);
            mm_argtable_set_addr(at_, 3, df_conv_in_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, cp0a);
            mm_enc_set_pipeline(ctx_, p_df_conv_prep_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            bool use_q4_sk = (B_tot <= 32u);
            if (DF.use_q4) {
                encode_q4_linear(df_conv_in_buf_.gpu_addr, DL.qkv_proj, df_qkv_buf_.gpu_addr, B_tot, true, use_q4_sk);
                mm_enc_barrier(ctx_);
                DFlash2BatchHeadParams qhp{B_tot, GlimmerConfig::DF_Q_HEADS, GlimmerConfig::DF_KV_CAP, qkv_stride, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t qhpa = mm_push_constants(ctx_, &qhp, sizeof(qhp));
                mm_argtable_set_addr(at_, 0, df_qkv_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_pos_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, df_q_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, qhpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_batch_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, B_tot, 1, 128, 1, 1);

                DFlash2BatchHeadParams khp{B_tot, GlimmerConfig::DF_KV_HEADS, GlimmerConfig::DF_KV_CAP, qkv_stride, GlimmerConfig::DF_Q_DIM, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t khpa = mm_push_constants(ctx_, &khp, sizeof(khp));
                mm_argtable_set_addr(at_, 0, df_qkv_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_pos_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, df_k_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, khpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_batch_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, B_tot, 1, 128, 1, 1);
            } else {
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.q_proj_bf16.gpu_addr, df_q_buf_.gpu_addr, B_tot, GlimmerConfig::DF_Q_DIM, H);
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.k_proj_bf16.gpu_addr, df_k_buf_.gpu_addr, B_tot, GlimmerConfig::DF_KV_DIM, H);
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.v_proj_bf16.gpu_addr, df_qkv_buf_.gpu_addr, B_tot, GlimmerConfig::DF_KV_DIM, H);
                mm_enc_barrier(ctx_);
                DFlash2BatchHeadParams qhp{B_tot, GlimmerConfig::DF_Q_HEADS, GlimmerConfig::DF_KV_CAP, GlimmerConfig::DF_Q_DIM, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t qhpa = mm_push_constants(ctx_, &qhp, sizeof(qhp));
                mm_argtable_set_addr(at_, 0, df_q_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_pos_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, df_q_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, qhpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_batch_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, B_tot, 1, 128, 1, 1);

                DFlash2BatchHeadParams khp{B_tot, GlimmerConfig::DF_KV_HEADS, GlimmerConfig::DF_KV_CAP, GlimmerConfig::DF_KV_DIM, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t khpa = mm_push_constants(ctx_, &khp, sizeof(khp));
                mm_argtable_set_addr(at_, 0, df_k_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_pos_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, df_k_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, khpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_batch_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, B_tot, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx_);

            uint64_t bapa = mm_push_constants(ctx_, &bap, sizeof(bap));
            mm_argtable_set_addr(at_, 0, df_q_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, df_k_ring_all_[l].gpu_addr);
            mm_argtable_set_addr(at_, 2, df_v_ring_all_[l].gpu_addr);
            mm_argtable_set_addr(at_, 3, df_k_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, df_qkv_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 5, df_attn_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, bapa);
            mm_enc_set_pipeline(ctx_, p_df_sdpa_batch_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, B_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            if (DF.use_q4) encode_q4_linear(df_attn_buf_.gpu_addr, DL.o_proj, df_branch_buf_.gpu_addr, B_tot, true, use_q4_sk);
            else           encode_bf16_linear(df_attn_buf_.gpu_addr, DL.o_proj_bf16.gpu_addr, df_branch_buf_.gpu_addr, B_tot, H, GlimmerConfig::DF_Q_DIM);
            mm_enc_barrier(ctx_);

            DraftConvParams cp1{B_tot, H, GlimmerConfig::DF_CONV_GROUP, GlimmerConfig::DF_CONV_GROUPS, BS, 1u, 1u, GlimmerConfig::RMS_EPS};
            uint64_t cp1a = mm_push_constants(ctx_, &cp1, sizeof(cp1));
            mm_argtable_set_addr(at_, 0, df_branch_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr); mm_argtable_set_addr(at_, 5, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, df_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 7, cp1a);
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            encode_bf16_linear(df_norm_buf_.gpu_addr, DL.mlp_conv_proj.gpu_addr, df_conv_proj_buf_.gpu_addr,
                               B_tot, GlimmerConfig::DF_CONV_PROJ, H, true, false, true);
            mm_enc_barrier(ctx_);
            mm_argtable_set_addr(at_, 0, df_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, df_conv_in_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, cp0a);
            mm_enc_set_pipeline(ctx_, p_df_conv_prep_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            if (DF.use_q4) {
                if (use_q4_sk && B_tot <= 32u && q4_sk_ > 1 && (uint64_t)q4_sk_ * B_tot * (2u * INTER) * sizeof(float) <= sk_partials_buf_.size) {
                    uint32_t sk = q4_sk_;
                    uint32_t bm = (B_tot <= 16u) ? 16u : 32u;
                    MMPipeline* qpipe = (B_tot <= 16u) ? p_q4_sk_m16_ : p_q4_sk_m32_;
                    Q4Params qp{B_tot, 2u * INTER, H, (is_ultra_ ? 8u : 0u), sk};
                    uint64_t qpa = mm_push_constants(ctx_, &qp, sizeof(qp));
                    mm_argtable_set_addr(at_, 0, df_conv_in_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, DL.gate_up_proj.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, DL.gate_up_proj.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sk_partials_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, qpa);
                    mm_enc_set_pipeline(ctx_, qpipe); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (2u * INTER + 31u) >> 5, (B_tot + bm - 1u) / bm, sk, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    SkReduceParams srp{B_tot, INTER, sk, 1u, 1.0f, 0.0f};
                    uint64_t srpa = mm_push_constants(ctx_, &srp, sizeof(srp));
                    mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, mlp_mid_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, srpa);
                    mm_enc_set_pipeline(ctx_, p_sk_reduce_gu_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)B_tot * INTER + 255ull) >> 8), 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    encode_q4_linear(df_conv_in_buf_.gpu_addr, DL.gate_up_proj, gu_buf_.gpu_addr, B_tot, true, use_q4_sk);
                    mm_enc_barrier(ctx_);
                    SiluSplitParams sp{B_tot, INTER};
                    uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                    mm_argtable_set_addr(at_, 0, gu_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, mlp_mid_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, spa);
                    mm_enc_set_pipeline(ctx_, p_silu_split_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)B_tot * (INTER >> 2) + 255ull) >> 8), 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                encode_q4_linear(mlp_mid_buf_.gpu_addr, DL.down_proj, df_branch_buf_.gpu_addr, B_tot, true, use_q4_sk);
            } else {
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.gate_proj_bf16.gpu_addr, gu_buf_.gpu_addr, B_tot, INTER, H);
                encode_bf16_linear(mlp_mid_buf_.gpu_addr, DL.down_proj_bf16.gpu_addr, df_branch_buf_.gpu_addr, B_tot, H, INTER);
            }
            mm_enc_barrier(ctx_);

            uint64_t next_w = (l + 1 < (int)GlimmerConfig::DF_LAYERS) ? DF.layers[l + 1].input_norm.gpu_addr : DF.final_norm.gpu_addr;
            mm_argtable_set_addr(at_, 0, df_branch_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, next_w); mm_argtable_set_addr(at_, 5, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, df_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 7, cp1a);
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Pack ONLY the needed continuation rows [par+2 .. par+1+fork_len] -> lm_head_q4 + argmax!
        uint32_t lm_tot = 0;
        uint32_t lm_off[3];
        for (uint32_t f = 0; f < n_forks; ++f) {
            lm_off[f] = lm_tot;
            uint32_t src_row = f * BS + fork_par[f] + 2u;
            mm_enc_copy_buf(ctx_, df_norm_buf_.buf, df_norm_buf_.offset + (size_t)src_row * H * 2ull,
                            df_lm_in_buf_.buf, df_lm_in_buf_.offset + (size_t)lm_tot * H * 2ull,
                            (size_t)fork_len[f] * H * 2ull);
            lm_tot += fork_len[f];
        }
        mm_enc_barrier(ctx_);

        if (DF.use_q4) encode_q4_linear(df_lm_in_buf_.gpu_addr, DF.lm_head_q4, logits_buf_.gpu_addr, lm_tot, false, false);
        else           encode_bf16_linear(df_lm_in_buf_.gpu_addr, weights_.lm_head.gpu_addr, logits_buf_.gpu_addr, lm_tot, GlimmerConfig::VOCAB_SIZE, H, false, false, false);
        mm_enc_barrier(ctx_);
        encode_argmax(lm_tot);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* pred = static_cast<const int32_t*>(argmax_tok_buf_.cpu_ptr);
        for (uint32_t f = 0; f < n_forks; ++f) {
            for (uint32_t d = 0; d < fork_len[f]; ++d) fork_out[f][d] = pred[lm_off[f] + d];
        }
    }

    void commit_tree_kv_and_ingest(uint32_t packed_sid, uint32_t dst_pos, uint32_t win_s,
                                   const uint32_t* gather_rows, const uint32_t* gather_sids,
                                   const uint32_t* gather_poss, uint32_t n_gather) {
        sync_pending_gpu_on_cpu();
        uint32_t swa_sid = packed_sid & 0xFFu;
        uint32_t kv_blk  = packed_sid >> 8;
        constexpr uint32_t HK = GlimmerConfig::HK, HD = GlimmerConfig::HD;
        constexpr size_t layer_tree_stride = 16ull * HK * HD * 2ull;
        constexpr size_t row_bytes = HD * 2ull;
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
            bool is_swa = GlimmerConfig::is_sliding(l);
            uint32_t cap = is_swa ? GlimmerConfig::SWA_CAP : global_kv_cap_;
            uint32_t kslot = is_swa ? (dst_pos & (cap - 1u)) : dst_pos;
            size_t slot_stride = (size_t)HK * cap * HD * 2ull;
            size_t head_stride = (size_t)cap * HD * 2ull;
            for (uint32_t kh = 0; kh < HK; ++kh) {
                size_t src_off = (size_t)l * layer_tree_stride + ((size_t)win_s * HK + kh) * row_bytes;
                size_t dst_off = is_swa
                    ? ((size_t)swa_sid * slot_stride + (size_t)kh * head_stride + (size_t)kslot * row_bytes)
                    : ((size_t)kh * head_stride + ((size_t)kv_blk * KV_BLOCK_TOK + kslot) * row_bytes);
                mm_enc_copy_buf(ctx_, tree_k_buf_.buf, tree_k_buf_.offset + src_off,
                                k_cache_[l].buf, k_cache_[l].offset + dst_off, row_bytes);
                mm_enc_copy_buf(ctx_, tree_v_buf_.buf, tree_v_buf_.offset + src_off,
                                v_cache_[l].buf, v_cache_[l].offset + dst_off, row_bytes);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (weights_.dflash.loaded && n_gather > 0) {
            dflash_ingest_scatter_batch(gather_rows, gather_sids, gather_poss, n_gather);
        }
    }

    void update_timing_ema(uint32_t vB, double v_ms, double d_ms) {
        if (d_ms > 0.1 && d_ms < 200.0) {
            double c_d = std::clamp(d_ms, 0.70 * t_draft_ema_, 1.30 * t_draft_ema_);
            t_draft_ema_ = 0.85 * t_draft_ema_ + 0.15 * c_d;
        }
        if (v_ms < 5.0 || v_ms > 1000.0) return;
        double& bucket = (vB <= 4u) ? t_b4_ema_ : (vB <= 8u) ? t_b8_ema_ : (vB <= 16u) ? t_b16_ema_ : (vB <= 32u) ? t_b32_ema_ : t_b64_ema_;
        double old = bucket;
        if (!timing_calibrated_) {
            double s = std::clamp(v_ms / std::max(old, 1.0), 0.55, 1.50);
            t_b4_ema_ *= s; t_b8_ema_ *= s; t_b16_ema_ *= s; t_b32_ema_ *= s; t_b64_ema_ *= s;
            timing_calibrated_ = true;
        } else {
            // Move 37 R4: Cold-spike-proof ±30% winsorized clamp (immune to single-step thermal/OS spikes!)
            double c_obs = std::clamp(v_ms, 0.70 * old, 1.30 * old);
            bucket = 0.85 * old + 0.15 * c_obs;
        }
    }

    void dflash_ingest_ctx(uint32_t slot, uint32_t ctx_pos, uint32_t n_ctx) {
        if (!weights_.dflash.loaded || n_ctx == 0) return;
        sync_pending_gpu_on_cpu();
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        encode_dflash_ingest(slot, ctx_pos, n_ctx);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void dflash_ingest_and_propose(uint32_t slot, uint32_t ctx_start_pos, uint32_t n_new_ctx,
                                   uint32_t ctx_end, uint32_t ctx_floor, int32_t bonus_tok,
                                   int32_t* out_draft_toks, uint32_t k_draft,
                                   uint32_t bs = GlimmerConfig::DF_BLOCK) {
        sync_pending_gpu_on_cpu();
        int32_t* ids = static_cast<int32_t*>(df_tok_ids_buf_.cpu_ptr);
        ids[0] = bonus_tok;
        for (uint32_t i = 1; i < bs; ++i) ids[i] = (int32_t)GlimmerConfig::DF_MASK_TOKEN;

        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        if (n_new_ctx > 0) encode_dflash_ingest(slot, ctx_start_pos, n_new_ctx);
        encode_dflash_propose(slot, ctx_end, ctx_floor, bs);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* pred = static_cast<const int32_t*>(argmax_tok_buf_.cpu_ptr);
        for (uint32_t i = 0; i < k_draft; ++i) out_draft_toks[i] = pred[i];
    }

    void dflash_ingest_scatter_batch(const uint32_t* gather_rows, const uint32_t* slot_ids,
                                     const uint32_t* pos_arr, uint32_t n_tot, bool async_submit = false) {
        if (!weights_.dflash.loaded || n_tot == 0) return;
        sync_pending_gpu_on_cpu();
        constexpr uint32_t H = GlimmerConfig::H;
        const auto& DF = weights_.dflash;
        std::memcpy(gather_rows_buf_.cpu_ptr, gather_rows, n_tot * sizeof(uint32_t));
        std::memcpy(batch_slots_buf_.cpu_ptr, slot_ids, n_tot * sizeof(uint32_t));
        std::memcpy(batch_pos_buf_.cpu_ptr, pos_arr, n_tot * sizeof(uint32_t));

        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        encode_dflash_ingest_scatter(n_tot);
        mm_enc_end(ctx_);
        if (async_submit) {
            pending_gpu_ticket_ = mm_cmd_submit_signal(ctx_);
        } else {
            mm_cmd_submit_and_wait(ctx_, nullptr);
        }
    }

    // Move 37 R7: Fused single-CB async KV commit + DFlash-2 tap scatter-ingest via MTL4 waitForEvent!
    void commit_kv_and_dflash_ingest_async(const MultiKvCommit* commits, uint32_t n_commits,
                                           const uint32_t* gather_rows, const uint32_t* slot_ids,
                                           const uint32_t* pos_arr, uint32_t n_gather) {
        if (n_commits == 0u && (!weights_.dflash.loaded || n_gather == 0u)) return;
        sync_pending_gpu_on_cpu();
        if (weights_.dflash.loaded && n_gather > 0u) {
            std::memcpy(gather_rows_buf_.cpu_ptr, gather_rows, n_gather * sizeof(uint32_t));
            std::memcpy(batch_slots_buf_.cpu_ptr, slot_ids, n_gather * sizeof(uint32_t));
            std::memcpy(batch_pos_buf_.cpu_ptr, pos_arr, n_gather * sizeof(uint32_t));
        }
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        if (n_commits > 0u) {
            constexpr uint32_t HK = GlimmerConfig::HK, HD = GlimmerConfig::HD;
            constexpr size_t layer_gtree_stride = 64ull * HK * HD * 2ull;
            constexpr size_t row_bytes = HD * 2ull;
            for (int l = 0; l < (int)GlimmerConfig::NUM_LAYERS; ++l) {
                bool is_swa = GlimmerConfig::is_sliding(l);
                uint32_t cap = is_swa ? GlimmerConfig::SWA_CAP : global_kv_cap_;
                size_t slot_stride = (size_t)HK * cap * HD * 2ull;
                size_t head_stride = (size_t)cap * HD * 2ull;
                for (uint32_t c = 0; c < n_commits; ++c) {
                    uint32_t swa_sid = commits[c].packed_sid & 0xFFu;
                    uint32_t kv_blk  = commits[c].packed_sid >> 8;
                    uint32_t kslot = is_swa ? (commits[c].dst_pos & (cap - 1u)) : commits[c].dst_pos;
                    for (uint32_t kh = 0; kh < HK; ++kh) {
                        size_t src_off = (size_t)l * layer_gtree_stride + ((size_t)commits[c].src_node * HK + kh) * row_bytes;
                        size_t dst_off = is_swa
                            ? ((size_t)swa_sid * slot_stride + (size_t)kh * head_stride + (size_t)kslot * row_bytes)
                            : ((size_t)kh * head_stride + ((size_t)kv_blk * KV_BLOCK_TOK + kslot) * row_bytes);
                        mm_enc_copy_buf(ctx_, gtree_k_buf_.buf, gtree_k_buf_.offset + src_off,
                                        k_cache_[l].buf, k_cache_[l].offset + dst_off, row_bytes);
                        mm_enc_copy_buf(ctx_, gtree_v_buf_.buf, gtree_v_buf_.offset + src_off,
                                        v_cache_[l].buf, v_cache_[l].offset + dst_off, row_bytes);
                    }
                }
            }
            if (weights_.dflash.loaded && n_gather > 0u) mm_enc_barrier(ctx_);
        }
        if (weights_.dflash.loaded && n_gather > 0u) {
            encode_dflash_ingest_scatter(n_gather);
        }
        mm_enc_end(ctx_);
        pending_gpu_ticket_ = mm_cmd_submit_signal(ctx_);
    }

    void encode_dflash_ingest_scatter(uint32_t n_tot) {
        constexpr uint32_t H = GlimmerConfig::H;
        const auto& DF = weights_.dflash;
        GatherConcatParams gp{n_tot, H};
        uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
        for (int t = 0; t < 5; ++t) mm_argtable_set_addr(at_, t, df_tap_buf_[t].gpu_addr);
        mm_argtable_set_addr(at_, 5, gather_rows_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 6, df_cat_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 7, gpa);
        mm_enc_set_pipeline(ctx_, p_df_concat5_gather_); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, n_tot, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        if (!DF.use_q4) encode_bf16_linear(df_cat_buf_.gpu_addr, DF.fc_bf16.gpu_addr, df_ctx_h_buf_.gpu_addr, n_tot, H, 5u * H);
        else            encode_q4_linear(df_cat_buf_.gpu_addr, DF.fc_w, df_ctx_h_buf_.gpu_addr, n_tot, true, true);
        mm_enc_barrier(ctx_);
        {
            RmsNormParams rp{n_tot, H, GlimmerConfig::RMS_EPS};
            uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
            mm_argtable_set_addr(at_, 0, df_ctx_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, DF.hidden_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, df_ctx_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 3, rpa);
            mm_enc_set_pipeline(ctx_, p_rms_norm_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, n_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            if (!DF.use_q4) {
                encode_bf16_linear(df_ctx_h_buf_.gpu_addr, DL.k_proj_bf16.gpu_addr, df_ctx_k_buf_.gpu_addr, n_tot, GlimmerConfig::DF_KV_DIM, H);
                encode_bf16_linear(df_ctx_h_buf_.gpu_addr, DL.v_proj_bf16.gpu_addr, df_ctx_v_buf_.gpu_addr, n_tot, GlimmerConfig::DF_KV_DIM, H);
            } else {
                encode_q4_linear(df_ctx_h_buf_.gpu_addr, DL.k_proj, df_ctx_k_buf_.gpu_addr, n_tot, true, true);
                encode_q4_linear(df_ctx_h_buf_.gpu_addr, DL.v_proj, df_ctx_v_buf_.gpu_addr, n_tot, true, true);
            }
            mm_enc_barrier(ctx_);
            DFlash2BatchHeadParams hp{n_tot, GlimmerConfig::DF_KV_HEADS, GlimmerConfig::DF_KV_CAP,
                                      GlimmerConfig::DF_KV_DIM, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
            uint64_t hpa = mm_push_constants(ctx_, &hp, sizeof(hp));
            mm_argtable_set_addr(at_, 0, df_ctx_k_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, batch_slots_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 3, batch_pos_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, df_k_ring_all_[l].gpu_addr);
            mm_argtable_set_addr(at_, 5, hpa);
            mm_enc_set_pipeline(ctx_, p_df_k_scatter_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, n_tot, 1, 128, 1, 1);

            mm_argtable_set_addr(at_, 0, df_ctx_v_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, batch_slots_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, batch_pos_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 3, df_v_ring_all_[l].gpu_addr);
            mm_argtable_set_addr(at_, 4, hpa);
            mm_enc_set_pipeline(ctx_, p_df_v_scatter_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, n_tot, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    void dflash_propose_batch(const std::vector<ActiveSlot*>& slots, const uint32_t* k_per,
                              int32_t out_draft_toks[MAX_SLOTS][16], uint32_t* out_lm_off = nullptr) {
        uint32_t ns = (uint32_t)slots.size();
        // Move 37 R7: Adaptive BS=c64_df_bs_(4/8) for c33..c64, BS=8 for c17..c32, BS=16 for c2..c16!
        uint32_t BS = (ns > 32u) ? c64_df_bs_ : ((ns > 16u) ? 8u : GlimmerConfig::DF_BLOCK);
        constexpr uint32_t H = GlimmerConfig::H;
        constexpr uint32_t INTER = GlimmerConfig::DF_INTER;
        const auto& DF = weights_.dflash;
        uint32_t B_tot = ns * BS;

        int32_t* ids = static_cast<int32_t*>(df_tok_ids_buf_.cpu_ptr);
        uint32_t* pos_a = static_cast<uint32_t*>(df_pos_buf_.cpu_ptr);
        DFlash2BatchAttnParams bap{};
        bap.n_slots = ns; bap.block_size = BS; bap.window = GlimmerConfig::DF_WINDOW;
        bap.ring_cap = GlimmerConfig::DF_KV_CAP;
        bap.kv_stride = DF.use_q4 ? (GlimmerConfig::DF_Q_DIM + 2u * GlimmerConfig::DF_KV_DIM) : GlimmerConfig::DF_KV_DIM;
        bap.v_col_off = DF.use_q4 ? (GlimmerConfig::DF_Q_DIM + GlimmerConfig::DF_KV_DIM) : 0u;
        bap.scale = GlimmerConfig::ATTN_SCALE;
        for (uint32_t s = 0; s < ns; ++s) {
            bap.slot_ids[s] = slots[s]->slot;
            bap.ctx_ends[s] = slots[s]->pos;
            bap.ctx_floors[s] = slots[s]->df_ctx_floor;
            ids[s * BS] = slots[s]->last_tok;
            pos_a[s * BS] = slots[s]->pos;
            for (uint32_t j = 1; j < BS; ++j) {
                ids[s * BS + j] = (int32_t)GlimmerConfig::DF_MASK_TOKEN;
                pos_a[s * BS + j] = slots[s]->pos + j;
            }
        }

        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        {
            EmbedParams ep{B_tot, H, GlimmerConfig::RMS_EPS, 0u};
            uint64_t pa = mm_push_constants(ctx_, &ep, sizeof(ep));
            mm_argtable_set_addr(at_, 0, df_tok_ids_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, p_embed_raw_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        {
            RmsNormParams rp{B_tot, H, GlimmerConfig::RMS_EPS};
            uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
            mm_argtable_set_addr(at_, 0, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, DF.layers[0].input_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, df_norm_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 3, rpa);
            mm_enc_set_pipeline(ctx_, p_rms_norm_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        uint32_t qkv_stride = GlimmerConfig::DF_Q_DIM + 2u * GlimmerConfig::DF_KV_DIM;
        for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            encode_bf16_linear(df_norm_buf_.gpu_addr, DL.attn_conv_proj.gpu_addr, df_conv_proj_buf_.gpu_addr,
                               B_tot, GlimmerConfig::DF_CONV_PROJ, H, true, false, true);
            mm_enc_barrier(ctx_);

            DraftConvParams cp0{B_tot, H, GlimmerConfig::DF_CONV_GROUP, GlimmerConfig::DF_CONV_GROUPS, BS, 0u, 0u, GlimmerConfig::RMS_EPS};
            uint64_t cp0a = mm_push_constants(ctx_, &cp0, sizeof(cp0));
            mm_argtable_set_addr(at_, 0, df_norm_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr);
            mm_argtable_set_addr(at_, 3, df_conv_in_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, cp0a);
            mm_enc_set_pipeline(ctx_, p_df_conv_prep_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            bool use_q4_sk = (B_tot <= 32u);
            if (DF.use_q4) {
                encode_q4_linear(df_conv_in_buf_.gpu_addr, DL.qkv_proj, df_qkv_buf_.gpu_addr, B_tot, true, use_q4_sk);
                mm_enc_barrier(ctx_);
                DFlash2BatchHeadParams qhp{B_tot, GlimmerConfig::DF_Q_HEADS, GlimmerConfig::DF_KV_CAP, qkv_stride, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t qhpa = mm_push_constants(ctx_, &qhp, sizeof(qhp));
                mm_argtable_set_addr(at_, 0, df_qkv_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_pos_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, df_q_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, qhpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_batch_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, B_tot, 1, 128, 1, 1);

                DFlash2BatchHeadParams khp{B_tot, GlimmerConfig::DF_KV_HEADS, GlimmerConfig::DF_KV_CAP, qkv_stride, GlimmerConfig::DF_Q_DIM, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t khpa = mm_push_constants(ctx_, &khp, sizeof(khp));
                mm_argtable_set_addr(at_, 0, df_qkv_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_pos_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, df_k_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, khpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_batch_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, B_tot, 1, 128, 1, 1);
            } else {
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.q_proj_bf16.gpu_addr, df_q_buf_.gpu_addr, B_tot, GlimmerConfig::DF_Q_DIM, H);
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.k_proj_bf16.gpu_addr, df_k_buf_.gpu_addr, B_tot, GlimmerConfig::DF_KV_DIM, H);
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.v_proj_bf16.gpu_addr, df_qkv_buf_.gpu_addr, B_tot, GlimmerConfig::DF_KV_DIM, H);
                mm_enc_barrier(ctx_);
                DFlash2BatchHeadParams qhp{B_tot, GlimmerConfig::DF_Q_HEADS, GlimmerConfig::DF_KV_CAP, GlimmerConfig::DF_Q_DIM, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t qhpa = mm_push_constants(ctx_, &qhp, sizeof(qhp));
                mm_argtable_set_addr(at_, 0, df_q_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_pos_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, df_q_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, qhpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_batch_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, B_tot, 1, 128, 1, 1);

                DFlash2BatchHeadParams khp{B_tot, GlimmerConfig::DF_KV_HEADS, GlimmerConfig::DF_KV_CAP, GlimmerConfig::DF_KV_DIM, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t khpa = mm_push_constants(ctx_, &khp, sizeof(khp));
                mm_argtable_set_addr(at_, 0, df_k_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_pos_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, df_k_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, khpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_batch_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, B_tot, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx_);

            uint64_t bapa = mm_push_constants(ctx_, &bap, sizeof(bap));
            mm_argtable_set_addr(at_, 0, df_q_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, df_k_ring_all_[l].gpu_addr);
            mm_argtable_set_addr(at_, 2, df_v_ring_all_[l].gpu_addr);
            mm_argtable_set_addr(at_, 3, df_k_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, df_qkv_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 5, df_attn_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, bapa);
            mm_enc_set_pipeline(ctx_, p_df_sdpa_batch_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, B_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            if (DF.use_q4) encode_q4_linear(df_attn_buf_.gpu_addr, DL.o_proj, df_branch_buf_.gpu_addr, B_tot, true, use_q4_sk);
            else           encode_bf16_linear(df_attn_buf_.gpu_addr, DL.o_proj_bf16.gpu_addr, df_branch_buf_.gpu_addr, B_tot, H, GlimmerConfig::DF_Q_DIM);
            mm_enc_barrier(ctx_);

            DraftConvParams cp1{B_tot, H, GlimmerConfig::DF_CONV_GROUP, GlimmerConfig::DF_CONV_GROUPS, BS, 1u, 1u, GlimmerConfig::RMS_EPS};
            uint64_t cp1a = mm_push_constants(ctx_, &cp1, sizeof(cp1));
            mm_argtable_set_addr(at_, 0, df_branch_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr);
            mm_argtable_set_addr(at_, 3, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr);
            mm_argtable_set_addr(at_, 5, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, df_norm_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 7, cp1a);
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            encode_bf16_linear(df_norm_buf_.gpu_addr, DL.mlp_conv_proj.gpu_addr, df_conv_proj_buf_.gpu_addr,
                               B_tot, GlimmerConfig::DF_CONV_PROJ, H, true, false, true);
            mm_enc_barrier(ctx_);
            mm_argtable_set_addr(at_, 0, df_norm_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr);
            mm_argtable_set_addr(at_, 3, df_conv_in_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, cp0a);
            mm_enc_set_pipeline(ctx_, p_df_conv_prep_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            if (DF.use_q4) {
                if (B_tot <= 32u && q4_sk_ > 1 && (uint64_t)q4_sk_ * B_tot * (2u * INTER) * sizeof(float) <= sk_partials_buf_.size) {
                    uint32_t sk = q4_sk_;
                    uint32_t bm = (B_tot <= 16u) ? 16u : 32u;
                    MMPipeline* qpipe = (B_tot <= 16u) ? p_q4_sk_m16_ : p_q4_sk_m32_;
                    Q4Params qp{B_tot, 2u * INTER, H, (is_ultra_ ? 8u : 0u), sk};
                    uint64_t qpa = mm_push_constants(ctx_, &qp, sizeof(qp));
                    mm_argtable_set_addr(at_, 0, df_conv_in_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, DL.gate_up_proj.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, DL.gate_up_proj.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sk_partials_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, qpa);
                    mm_enc_set_pipeline(ctx_, qpipe); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (2u * INTER + 31u) >> 5, (B_tot + bm - 1u) / bm, sk, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    SkReduceParams srp{B_tot, INTER, sk, 1u, 1.0f, 0.0f};
                    uint64_t srpa = mm_push_constants(ctx_, &srp, sizeof(srp));
                    mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, mlp_mid_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, srpa);
                    mm_enc_set_pipeline(ctx_, p_sk_reduce_gu_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)B_tot * INTER + 255ull) >> 8), 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    encode_q4_linear(df_conv_in_buf_.gpu_addr, DL.gate_up_proj, gu_buf_.gpu_addr, B_tot, true, false);
                    mm_enc_barrier(ctx_);
                    SiluSplitParams sp{B_tot, INTER};
                    uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                    mm_argtable_set_addr(at_, 0, gu_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, mlp_mid_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, spa);
                    mm_enc_set_pipeline(ctx_, p_silu_split_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)B_tot * (INTER >> 2) + 255ull) >> 8), 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                encode_q4_linear(mlp_mid_buf_.gpu_addr, DL.down_proj, df_branch_buf_.gpu_addr, B_tot, true, B_tot <= 32u);
            } else {
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.gate_proj_bf16.gpu_addr, gu_buf_.gpu_addr, B_tot, INTER, H);
                // Simple path: BF16 draft batch uses Q4 by default
                encode_bf16_linear(mlp_mid_buf_.gpu_addr, DL.down_proj_bf16.gpu_addr, df_branch_buf_.gpu_addr, B_tot, H, INTER);
            }
            mm_enc_barrier(ctx_);

            uint64_t next_w = (l + 1 < (int)GlimmerConfig::DF_LAYERS) ? DF.layers[l + 1].input_norm.gpu_addr : DF.final_norm.gpu_addr;
            mm_argtable_set_addr(at_, 0, df_branch_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr);
            mm_argtable_set_addr(at_, 3, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, next_w);
            mm_argtable_set_addr(at_, 5, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, df_norm_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 7, cp1a);
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        // Pack ONLY the needed `sum(k_per[s]) <= 30` rows into df_lm_in_buf_ via GPU DMA -> ONE M<=32 lm_head_q4!
        uint32_t lm_tot = 0;
        uint32_t lm_off[MAX_SLOTS];
        for (uint32_t s = 0; s < ns; ++s) {
            lm_off[s] = lm_tot;
            mm_enc_copy_buf(ctx_, df_norm_buf_.buf, df_norm_buf_.offset + (size_t)(s * BS + 1u) * H * 2ull,
                            df_lm_in_buf_.buf, df_lm_in_buf_.offset + (size_t)lm_tot * H * 2ull,
                            (size_t)k_per[s] * H * 2ull);
            lm_tot += k_per[s];
        }
        mm_enc_barrier(ctx_);

        if (DF.use_q4) encode_q4_linear(df_lm_in_buf_.gpu_addr, DF.lm_head_q4, logits_buf_.gpu_addr, lm_tot, false, false);
        else           encode_bf16_linear(df_lm_in_buf_.gpu_addr, weights_.lm_head.gpu_addr, logits_buf_.gpu_addr, lm_tot, GlimmerConfig::VOCAB_SIZE, H, false, false, false);
        mm_enc_barrier(ctx_);
        encode_draft_top4_prob(lm_tot);
        mm_enc_end(ctx_);
        // Move 37 R7: GPU-side MTL4 waitForEvent chaining against previous step's async commit+ingest (0 CPU stall, 0 GPU bubble!)
        if (pending_gpu_ticket_ != 0ull) {
            mm_queue_wait_event(ctx_, pending_gpu_ticket_);
            pending_gpu_ticket_ = 0ull;
        }
        mm_cmd_submit_and_wait(ctx_, nullptr);

        const int32_t* pred = static_cast<const int32_t*>(argmax_tok_buf_.cpu_ptr);
        for (uint32_t s = 0; s < ns; ++s) {
            if (out_lm_off) out_lm_off[s] = lm_off[s];
            for (uint32_t j = 0; j < k_per[s]; ++j) out_draft_toks[s][j] = pred[lm_off[s] + j];
        }
    }

    int32_t argmax_host_or_gpu(uint32_t row, bool gpu_ran) {
        if (gpu_ran) return static_cast<const int32_t*>(argmax_tok_buf_.cpu_ptr)[row];
        const float* p = static_cast<const float*>(logits_buf_.cpu_ptr) + (size_t)row * GlimmerConfig::VOCAB_SIZE;
        int32_t best_i = 0; float best_v = p[0];
        for (uint32_t i = 1; i < GlimmerConfig::VOCAB_SIZE; ++i) {
            if (p[i] > best_v) { best_v = p[i]; best_i = (int32_t)i; }
        }
        return best_i;
    }

    struct CompactDist {
        int32_t ids[64];
        float   probs[64];
        uint32_t n = 0;
        float prob_of(int32_t tok) const {
            for (uint32_t i = 0; i < n; ++i) if (ids[i] == tok) return probs[i];
            return 0.0f;
        }
        int32_t sample_excl(int32_t excl, std::mt19937_64& rng) const {
            double sum = 0.0;
            for (uint32_t i = 0; i < n; ++i) if (ids[i] != excl) sum += probs[i];
            if (sum <= 0.0) return n ? ids[0] : 0;
            std::uniform_real_distribution<double> d(0.0, sum);
            double r = d(rng), acc = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                if (ids[i] == excl) continue;
                acc += probs[i];
                if (acc >= r) return ids[i];
            }
            for (int i = (int)n - 1; i >= 0; --i) if (ids[i] != excl) return ids[i];
            return ids[0];
        }
        // Move 37 R7: Exact Leviathan-Chen residual sampling norm(max(0, p - q)) on stack (ZERO heap alloc!)
        int32_t sample_residual(const int32_t q_ids[4], const float q_probs[4], std::mt19937_64& rng) const {
            float res[64];
            double sum = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                float qv = 0.0f;
                for (int r = 0; r < 4; ++r) if (q_ids[r] == ids[i]) { qv = q_probs[r]; break; }
                float rv = probs[i] - qv;
                if (rv < 0.0f) rv = 0.0f;
                res[i] = rv;
                sum += rv;
            }
            if (sum <= 1e-12) return sample_excl(-1, rng);
            std::uniform_real_distribution<double> d(0.0, sum);
            double r = d(rng), acc = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                acc += res[i];
                if (acc >= r) return ids[i];
            }
            for (int i = (int)n - 1; i >= 0; --i) if (res[i] > 0.0f) return ids[i];
            return ids[0];
        }
    };

    static inline void sample_draft_q4(const int32_t* q4i, const float* q4p, float temp, std::mt19937_64& rng,
                                       int32_t out_ids[4], float out_q[4], int32_t& out_tok, float& out_qd) {
        float inv_t = 1.0f / std::max(temp, 1e-6f);
        float w[4];
        double sum = 0.0;
        for (int r = 0; r < 4; ++r) {
            out_ids[r] = q4i[r];
            float p = q4p[r];
            float wr = (p > 1e-12f) ? std::exp(std::log(p) * inv_t) : 0.0f;
            w[r] = wr;
            sum += wr;
        }
        if (sum <= 0.0) {
            out_q[0] = 1.0f; out_q[1] = out_q[2] = out_q[3] = 0.0f;
            out_tok = out_ids[0]; out_qd = 1.0f;
            return;
        }
        float inv_s = (float)(1.0 / sum);
        for (int r = 0; r < 4; ++r) out_q[r] = w[r] * inv_s;
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        float u = u01(rng), acc = 0.0f;
        int pick = 0;
        for (int r = 0; r < 4; ++r) {
            acc += out_q[r];
            if (acc >= u) { pick = r; break; }
        }
        out_tok = out_ids[pick];
        out_qd = out_q[pick];
    }

    void build_compact_from_gpu_topk(uint32_t row, uint32_t gpu_K, const SamplingParams& sp, CompactDist& out) const {
        const float* vals = static_cast<const float*>(topk_out_vals_buf_.cpu_ptr) + (size_t)row * gpu_K;
        const int32_t* ids = static_cast<const int32_t*>(topk_out_ids_buf_.cpu_ptr) + (size_t)row * gpu_K;
        uint32_t K = std::min(gpu_K, (uint32_t)std::max(1, sp.top_k));
        float inv_t = 1.0f / std::max(sp.temperature, 1e-6f);
        float mx = vals[0] * inv_t;
        double sum = 0.0;
        for (uint32_t i = 0; i < K; ++i) {
            out.ids[i] = ids[i];
            float e = std::exp(vals[i] * inv_t - mx);
            out.probs[i] = e;
            sum += e;
        }
        float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
        for (uint32_t i = 0; i < K; ++i) out.probs[i] *= inv_s;
        uint32_t keep = K;
        if (sp.min_p > 0.0f) {
            float cut = out.probs[0] * sp.min_p;
            while (keep > 1u && out.probs[keep - 1u] < cut) --keep;
        }
        if (sp.top_p < 1.0f && sp.top_p > 0.0f) {
            double s_tmp = 0.0;
            for (uint32_t i = 0; i < keep; ++i) s_tmp += out.probs[i];
            float inv2 = (s_tmp > 0.0) ? (float)(1.0 / s_tmp) : 1.0f;
            float cum = 0.0f;
            for (uint32_t i = 0; i < keep; ++i) {
                cum += out.probs[i] * inv2;
                if (cum >= sp.top_p) { keep = i + 1u; break; }
            }
        }
        double s_fin = 0.0;
        for (uint32_t i = 0; i < keep; ++i) s_fin += out.probs[i];
        float inv_f = (s_fin > 0.0) ? (float)(1.0 / s_fin) : 1.0f;
        for (uint32_t i = 0; i < keep; ++i) out.probs[i] *= inv_f;
        out.n = keep;
    }

    int32_t sample_from_gpu_topk(uint32_t row, uint32_t gpu_K, const SamplingParams& sp, std::mt19937_64& rng) const {
        CompactDist cd;
        build_compact_from_gpu_topk(row, gpu_K, sp, cd);
        return cd.sample_excl(-1, rng);
    }

    void verify_and_accept_row(ActiveSlot& st, const int32_t* draft_toks, uint32_t k,
                               uint32_t base_row, uint32_t& n_acc, int32_t& bonus,
                               bool gpu_argmax_ran = true, uint32_t gpu_topk_K = 0u) {
        n_acc = 0; bonus = -1;
        if (st.sp.temperature <= 0.0f) {
            while (n_acc < k && argmax_host_or_gpu(base_row + n_acc, gpu_argmax_ran) == draft_toks[n_acc]) {
                ++n_acc;
            }
            bonus = argmax_host_or_gpu(base_row + n_acc, gpu_argmax_ran);
            return;
        }
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        if (gpu_topk_K > 0u && can_use_gpu_topk(st.sp) && (uint32_t)st.sp.top_k <= gpu_topk_K) {
            bool rejected = false;
            CompactDist cd;
            for (uint32_t i = 0; i < k; ++i) {
                build_compact_from_gpu_topk(base_row + i, gpu_topk_K, st.sp, cd);
                float p_d = cd.prob_of(draft_toks[i]);
                if (u01(st.rng) < p_d) {
                    ++n_acc;
                } else {
                    bonus = cd.sample_excl(draft_toks[i], st.rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                build_compact_from_gpu_topk(base_row + k, gpu_topk_K, st.sp, cd);
                bonus = cd.sample_excl(-1, st.rng);
            }
            return;
        }
        const float* all_logits = static_cast<const float*>(logits_buf_.cpu_ptr);
        std::vector<int32_t> tmp_hist;
        if (st.sp.rep_penalty != 1.0f) tmp_hist = st.history;
        static thread_local std::vector<float> probs;
        bool rejected = false;
        for (uint32_t i = 0; i < k; ++i) {
            const float* row = all_logits + (size_t)(base_row + i) * GlimmerConfig::VOCAB_SIZE;
            build_probs(row, st.sp, tmp_hist, probs);
            float p_d = probs[(size_t)draft_toks[i]];
            if (u01(st.rng) < p_d) {
                ++n_acc;
                if (st.sp.rep_penalty != 1.0f) tmp_hist.push_back(draft_toks[i]);
            } else {
                probs[(size_t)draft_toks[i]] = 0.0f;
                bonus = sample_from_probs(probs, st.rng);
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            const float* row = all_logits + (size_t)(base_row + k) * GlimmerConfig::VOCAB_SIZE;
            build_probs(row, st.sp, tmp_hist, probs);
            bonus = sample_from_probs(probs, st.rng);
        }
    }

    // ---- Encoding Helpers ----

    void encode_embed(uint32_t B, uint32_t tok_off = 0u) {
        EmbedParams ep{B, GlimmerConfig::H, GlimmerConfig::RMS_EPS, 1u};
        uint64_t pa = mm_push_constants(ctx_, &ep, sizeof(ep));
        mm_argtable_set_addr(at_, 0, tok_ids_buf_.gpu_addr + (uint64_t)tok_off * sizeof(int32_t));
        mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
        mm_argtable_set_addr(at_, 2, weights_.layers[0].input_norm_f32.gpu_addr);
        mm_argtable_set_addr(at_, 3, h_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 4, x_norm_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_pipeline(ctx_, p_embed_norm_);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void encode_bf16_linear(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr,
                            uint32_t M, uint32_t N, uint32_t K,
                            bool out_bf16 = true, bool do_softcap = false,
                            bool allow_sk = true) {
        uint32_t flags = (out_bf16 ? 1u : 0u) | (do_softcap ? 4u : 0u) | (is_ultra_ ? 8u : 0u);
        // Move 37 R7: Uniform 64x128 4-SG lm_head across M=1..256 on M5 Ultra (identical K-reduction -> 0-ULP c1==c64!)
        if (is_ultra_ && bit_exact_c64_ && N > 32768u && M <= 256u) {
            Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, 1u, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
            if (M <= 64u) {
                mm_enc_set_pipeline(ctx_, p_nax_64x128_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (N + 127u) >> 7, 1, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_nax_swiz_64x128_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (M + 63u) >> 6, (N + 127u) >> 7, 1, 128, 1, 1);
            }
            return;
        }
        if (M == 1) {
            Bf16GemvParams gp{1u, N, K, flags, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
            uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, p_gemv_b1_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 7u) >> 3, 1, 1, 128, 1, 1);
            return;
        }
        if (M <= 4) {
            Bf16GemvParams gp{M, N, K, flags, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
            uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, p_gemv_mb4_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 7u) >> 3, 1, 1, 128, 1, 1);
            return;
        }
        if (M <= 8) {
            Bf16GemvParams gp{M, N, K, flags, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
            uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, p_gemv_mb8_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 3u) >> 2, 1, 1, 128, 1, 1);
            return;
        }
        if (is_ultra_ && N > 32768u && M > 8u && M <= 256u) {
            Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, 1u, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
            if (M <= 64u) {
                mm_enc_set_pipeline(ctx_, p_nax_64x128_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (N + 127u) >> 7, 1, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_nax_swiz_64x128_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (M + 63u) >> 6, (N + 127u) >> 7, 1, 128, 1, 1);
            }
            return;
        }
        // On M5 Ultra, qkvg (8704), o_proj (6656), down_proj (6656) all have N<=8704 -> uniform SK=4 BK=128 across M=9..64!
        if (allow_sk && verify_mode_ == 0 && M <= (is_ultra_ ? 64u : 32u) && target_sk_ > 1 &&
            !(is_ultra_ && N > 8704u)) {
            uint32_t sk = target_sk_;
            if ((uint64_t)sk * M * N * sizeof(float) <= sk_partials_buf_.size) {
                uint32_t tm, tn, tgs;
                MMPipeline* pipe;
                if (is_ultra_ && N <= 8704u) {
                    tm = 64u; tn = 128u; tgs = 128u; pipe = p_sk_m64_n128_4sg_;
                } else if (M <= 16u) {
                    tm = 16u;
                    tn = (N <= 8704u) ? 32u : 64u; tgs = 64u;
                    pipe = (N <= 8704u) ? p_sk_m16_n32_2sg_ : p_sk_m16_n64_2sg_;
                } else if (M <= 32u) {
                    tm = 32u; tn = 128u; tgs = 128u; pipe = p_sk_m32_n128_4sg_;
                } else {
                    tm = 64u; tn = 64u; tgs = 128u; pipe = p_sk_m64_n64_4sg_;
                }
                Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, sk, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
                uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
                mm_argtable_set_addr(at_, 2, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (N + tn - 1u) / tn, (M + tm - 1u) / tm, sk, tgs, 1, 1);
                mm_enc_barrier(ctx_);

                SkReduceParams rp{M, N, sk, flags, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
                uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
                mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, y_addr);
                mm_argtable_set_addr(at_, 2, rpa);
                mm_enc_set_pipeline(ctx_, p_sk_reduce_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)M * N + 255ull) >> 8), 1, 1, 256, 1, 1);
                return;
            }
        }
        // M5 Max (40C) Shape-Selective Split-K for narrow N<=6656 (o_proj & mlp_down):
        // B=9..16 K>=16384 -> SK=4 n32_2sg (-3.6ms); B=17..32 K>=16384 -> SK=2 n64_2sg (-3.8ms);
        // B=33..64 N<=6656 -> SK=2 m32_n128_4sg (-3.5ms). Leaves M5 Ultra (is_ultra_) 100% untouched!
        if (!is_ultra_ && allow_sk && verify_mode_ == 0 && N <= 6656u && M > 8u && M <= 64u &&
            (M > 32u || K >= 16384u)) {
            uint32_t sk = (M <= 16u) ? 4u : 2u;
            if ((uint64_t)sk * M * N * sizeof(float) <= sk_partials_buf_.size) {
                uint32_t tm = (M <= 16u) ? 16u : 32u;
                uint32_t tn = (M <= 16u) ? 32u : ((M <= 32u) ? 64u : 128u);
                uint32_t tgs = (M <= 32u) ? 64u : 128u;
                MMPipeline* pipe = (M <= 16u) ? p_sk_m16_n32_2sg_
                                 : ((M <= 32u) ? p_sk_m32_n64_2sg_ : p_sk_m32_n128_4sg_);
                Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, sk, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
                uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
                mm_argtable_set_addr(at_, 2, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (N + tn - 1u) / tn, (M + tm - 1u) / tm, sk, tgs, 1, 1);
                mm_enc_barrier(ctx_);

                SkReduceParams rp{M, N, sk, flags, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
                uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
                mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, y_addr);
                mm_argtable_set_addr(at_, 2, rpa);
                mm_enc_set_pipeline(ctx_, p_sk_reduce_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)M * N + 255ull) >> 8), 1, 1, 256, 1, 1);
                return;
            }
        }

        // Move 37 R7: Zero-Spill Single/Dual-M-Tile SK=4 96x64 & Swizzled 128x64 4-SG across M=65..256 on M5 Ultra (N<=8704)!
        // Reads weights ONCE at c16 (M<=96) & c32 (M<=128) and TWICE (N-outer L2-swizzled) at c64 (M<=256) with 0-ULP exact K-reduction!
        if (is_ultra_ && bit_exact_c64_ && allow_sk && verify_mode_ == 0 && M > 64u && M <= 256u && N <= 8704u && target_sk_ > 1) {
            uint32_t sk = target_sk_;
            if ((uint64_t)sk * M * N * sizeof(float) <= sk_partials_buf_.size) {
                Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, sk, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
                uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
                mm_argtable_set_addr(at_, 2, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                if (M <= 96u) {
                    mm_enc_set_pipeline(ctx_, p_sk_m96_n64_4sg_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, 1, sk, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_sk_swiz_m64_n128_4sg_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (M + 63u) >> 6, (N + 127u) >> 7, sk, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);

                SkReduceParams rp{M, N, sk, flags, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
                uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
                mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, y_addr);
                mm_argtable_set_addr(at_, 2, rpa);
                mm_enc_set_pipeline(ctx_, p_sk_reduce_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)M * N + 255ull) >> 8), 1, 1, 256, 1, 1);
                return;
            }
        }
        // Move 37 R6: Single-Pass B=65..128 Split-K for down_proj (fallback when GLIMMER_BIT_EXACT_C64=0)
        if (is_ultra_ && allow_sk && verify_mode_ == 0 && M > 64u && M <= 128u && N <= 8704u && K >= 16384u && target_sk_ > 1) {
            uint32_t sk = target_sk_;
            if ((uint64_t)sk * M * N * sizeof(float) <= sk_partials_buf_.size) {
                uint32_t tm = (M <= 96u) ? 96u : 128u;
                MMPipeline* pipe = (M <= 96u) ? p_sk_m96_n128_4sg_ : p_sk_m128_n128_4sg_;
                Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, sk, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
                uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
                mm_argtable_set_addr(at_, 2, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (N + 127u) >> 7, 1, sk, 128, 1, 1);
                mm_enc_barrier(ctx_);

                SkReduceParams rp{M, N, sk, flags, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
                uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
                mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, y_addr);
                mm_argtable_set_addr(at_, 2, rpa);
                mm_enc_set_pipeline(ctx_, p_sk_reduce_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)M * N + 255ull) >> 8), 1, 1, 256, 1, 1);
                return;
            }
        }

        if (swiz_pf_en_ && (M > 128u || (!allow_sk && M > 96u))) {
            // Move 37 R7: Hybrid Prefill Rocket Stack at single-stream long prefill M>=1024 -> 123.9 TFLOPS!
            // Keep batched short-prompt prefill on uniform swiz_64x128 so c1..c64 prefill logits are 0-ULP bit-exact!
            bool use_128x64 = hyb_pf_nax_ && !allow_sk && !in_batched_prefill_ && M >= 1024u && N >= 8704u && N <= 65536u;
            Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, 1u, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
            if (use_128x64) {
                mm_enc_set_pipeline(ctx_, p_nax_swiz_128x64_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (M + 127u) >> 7, (N + 63u) >> 6, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_nax_swiz_64x128_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (M + 63u) >> 6, (N + 127u) >> 7, 1, 128, 1, 1);
            }
            return;
        }
        // Single-pass B=65..128 direct NAX ladder (decode/verify & lm_head; !allow_sk prefill keeps uniform TM=64!)
        if (M > 64u && M <= 96u && (allow_sk || N > 32768u)) {
            MMPipeline* pipe = (N <= 8704u) ? p_nax_m96_n64_ : p_nax_m96_n128_;
            uint32_t tn = (N <= 8704u) ? 64u : 128u;
            Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, 1u, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + tn - 1u) / tn, 1, 1, 128, 1, 1);
            return;
        }
        if (M > 96u && M <= 128u && (allow_sk || N > 32768u)) {
            if (N > 32768u || !swiz_pf_en_) {
                Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, 1u, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
                uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
                mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
                mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
                mm_enc_set_pipeline(ctx_, p_nax_128x64_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, 1, 1, 128, 1, 1);
                return;
            }
            Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, 1u, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
            mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, p_nax_swiz_64x128_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (M + 63u) >> 6, (N + 127u) >> 7, 1, 128, 1, 1);
            return;
        }
        MMPipeline* pipe = p_nax_128x64_;
        uint32_t tm = 128, tn = 64, tgs = 128;
        if (is_ultra_ && !allow_sk && M <= 96) {
            pipe = p_nax_64x128_; tm = 64; tn = 128; tgs = 128;
        } else if (M <= 16) {
            pipe = p_nax_m16_n64_2sg_; tm = 16; tn = 64; tgs = 64;
        } else if (M <= 32) {
            pipe = p_nax_m32_n128_4sg_; tm = 32; tn = 128; tgs = 128;
        } else if (M <= 96) {
            pipe = p_nax_64x128_; tm = 64; tn = 128; tgs = 128;
        }
        Bf16NaxParams np{(int32_t)M, (int32_t)N, (int32_t)K, flags, 1u, GlimmerConfig::OUTPUT_MULT, GlimmerConfig::LOGIT_SOFTCAP};
        uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
        mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, w_addr);
        mm_argtable_set_addr(at_, 2, y_addr); mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (N + tn - 1u) / tn, (M + tm - 1u) / tm, 1, tgs, 1, 1);
    }

    void encode_bf16_mlp_gu_silu(uint64_t x_addr, const LayerWeights& L, uint32_t M, bool allow_sk = true) {
        constexpr uint32_t INTER = GlimmerConfig::INTER;
        constexpr uint32_t H = GlimmerConfig::H;
        uint32_t flags = 1u | (is_ultra_ ? 8u : 0u);
        if (M == 1) {
            Bf16GemvParams gp{1u, INTER, H, flags, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, L.gate_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.up_proj.gpu_addr); mm_argtable_set_addr(at_, 3, mlp_mid_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, pa);
            mm_enc_set_pipeline(ctx_, p_gemv_gu_b1_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (INTER + 3u) >> 2, 1, 1, 128, 1, 1);
            return;
        }
        if (M <= 4) {
            Bf16GemvParams gp{M, INTER, H, flags, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, L.gate_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.up_proj.gpu_addr); mm_argtable_set_addr(at_, 3, mlp_mid_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, pa);
            mm_enc_set_pipeline(ctx_, p_gemv_gu_mb4_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (INTER + 3u) >> 2, 1, 1, 128, 1, 1);
            return;
        }
        if (M <= 8) {
            Bf16GemvParams gp{M, INTER, H, flags, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &gp, sizeof(gp));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, L.gate_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.up_proj.gpu_addr); mm_argtable_set_addr(at_, 3, mlp_mid_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, pa);
            mm_enc_set_pipeline(ctx_, p_gemv_gu_mb8_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (INTER + 3u) >> 2, 1, 1, 128, 1, 1);
            return;
        }
        // On M5 Ultra (80C), N=2*INTER=32768 already launches 256-512 TGs (3.2-6.4 waves/core) at SK=1;
        // keeping SK=1 across M=9..64 avoids 16 MiB partial-buffer traffic and guarantees 4/4 exact c1==c4 parity!
        if (!is_ultra_ && allow_sk && verify_mode_ == 0 && M <= 32 && target_sk_ > 1) {
            uint32_t sk = target_sk_;
            bool use_m16 = (M <= 16);
            uint32_t tm = use_m16 ? 16u : 32u;
            uint32_t tn = use_m16 ? 64u : 128u;
            uint32_t tgs = use_m16 ? 64u : 128u;
            MMPipeline* pipe = use_m16 ? p_sk_m16_n64_2sg_ : p_sk_m32_n128_4sg_;
            Bf16NaxParams np{(int32_t)M, (int32_t)(2u * INTER), (int32_t)H, (is_ultra_ ? 8u : 0u), sk, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, L.gate_up_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (2u * INTER + tn - 1u) / tn, (M + tm - 1u) / tm, sk, tgs, 1, 1);
            mm_enc_barrier(ctx_);

            SkReduceParams rp{M, INTER, sk, 1u, 1.0f, 0.0f};
            uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
            mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, mlp_mid_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, rpa);
            mm_enc_set_pipeline(ctx_, p_sk_reduce_gu_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)M * INTER + 255ull) >> 8), 1, 1, 256, 1, 1);
            return;
        }
        // Move 37 R4/R6/R7: Single-Pass Fused gate_up + SiLU 4-SG BF16 NAX for decode/verify (allow_sk);
        // prefill (!allow_sk) uses uniform 64x128 + silu_split across c1..c64 so prefill is 0-ULP bit-exact!
        if (fused_gu_en_ && allow_sk && M > 8u && M <= 256u) {
            Bf16NaxParams np{(int32_t)M, (int32_t)INTER, (int32_t)H, flags, 1u, 1.0f, 0.0f};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, L.gate_up_proj.gpu_addr);
            mm_argtable_set_addr(at_, 2, mlp_mid_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, pa);
            if (allow_sk && is_ultra_ && M > 128u) {
                if (bit_exact_c64_) {
                    // Move 37 R7: N-outer M-inner Swizzled 96x64 Fused gate_up + SiLU -> 64/64 0-ULP bit-exact!
                    mm_enc_set_pipeline(ctx_, p_gu_silu_nax_swiz_96x64_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (M + 95u) / 96u, (INTER + 63u) >> 6, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_gu_silu_nax_swiz_128x64_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (M + 127u) >> 7, (INTER + 63u) >> 6, 1, 128, 1, 1);
                }
                return;
            }
            MMPipeline* pipe;
            uint32_t tm;
            if (!is_ultra_ && M <= 16u) { pipe = p_gu_silu_nax_m16_; tm = 16u; }
            else if (!is_ultra_ && M <= 32u) { pipe = p_gu_silu_nax_m32_; tm = 32u; }
            else if (M <= 64u) { pipe = p_gu_silu_nax_m64_; tm = 64u; }
            else if (M <= 96u) { pipe = p_gu_silu_nax_m96_; tm = 96u; }
            else { pipe = p_gu_silu_nax_m128_; tm = 128u; }
            mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (INTER + 63u) >> 6, (M + tm - 1u) / tm, 1, 128, 1, 1);
            return;
        }
        encode_bf16_linear(x_addr, L.gate_up_proj.gpu_addr, gu_buf_.gpu_addr, M, 2u * INTER, H, true, false, false);
        mm_enc_barrier(ctx_);
        SiluSplitParams sp{M, INTER};
        uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
        mm_argtable_set_addr(at_, 0, gu_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, mlp_mid_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 2, spa);
        mm_enc_set_pipeline(ctx_, p_silu_split_); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)M * (INTER >> 2) + 255ull) >> 8), 1, 1, 256, 1, 1);
    }

    void encode_layer(int l, uint32_t B, uint32_t slot, uint32_t pos_offset,
                      bool batched, bool capture_taps, uint32_t tree_main_B = 0u, bool is_gtree = false,
                      bool allow_sk = true, uint32_t tap_cap = 0u) {
        const auto& L = weights_.layers[l];
        constexpr uint32_t H = GlimmerConfig::H;
        uint32_t kv_cap = L.is_full ? global_kv_cap_ : GlimmerConfig::SWA_CAP;
        uint32_t is_swa = L.is_full ? 0u : 1u;
        uint32_t use_rope = L.is_full ? 0u : 1u;

        encode_bf16_linear(x_norm_buf_.gpu_addr, L.qkvg_proj.gpu_addr, qkvg_buf_.gpu_addr,
                           B, GlimmerConfig::QKVG_DIM, H, true, false, allow_sk);
        mm_enc_barrier(ctx_);

        constexpr uint64_t layer_tree_stride = 16ull * GlimmerConfig::HK * GlimmerConfig::HD * 2ull;
        constexpr uint64_t layer_gtree_stride = 64ull * GlimmerConfig::HK * GlimmerConfig::HD * 2ull;
        bool long_global_splitkv = L.is_full && !batched && !is_gtree && (tree_main_B == 0u) && B <= 256u && pos_offset >= 32768u;
        bool use_dec_sdpa = !long_global_splitkv && (B <= 32u || batched || (B <= 64u && pos_offset + B <= 512u));
        bool use_splitkv  = long_global_splitkv || (!use_dec_sdpa && L.is_full && B <= 256u && pos_offset >= 1024u);
        bool use_gqa16    = !use_dec_sdpa && !use_splitkv && bk128_pf_en_ && fa_gqa16_en_;
        bool direct_q_hm  = !use_dec_sdpa;

        if (is_gtree) {
            GlimmerQkParams qkp{
                B, GlimmerConfig::HQ, GlimmerConfig::HK, GlimmerConfig::HD,
                pos_offset, kv_cap, is_swa, use_rope, slot, batched ? 0xFFFFFFFFu : tree_main_B,
                GlimmerConfig::RMS_EPS, GlimmerConfig::QK_SCALE, std::log2(GlimmerConfig::ROPE_THETA),
                GlimmerConfig::QKVG_DIM
            };
            uint64_t qkpa = mm_push_constants(ctx_, &qkp, sizeof(qkp));
            mm_argtable_set_addr(at_, 0, qkvg_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, q_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, k_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 3, v_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 4, gtree_k_buf_.gpu_addr + (uint64_t)l * layer_gtree_stride);
            mm_argtable_set_addr(at_, 5, gtree_v_buf_.gpu_addr + (uint64_t)l * layer_gtree_stride);
            mm_argtable_set_addr(at_, 6, batch_pos_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 7, qkpa);
            mm_argtable_set_addr(at_, 8, gtree_meta_buf_.gpu_addr);
            mm_enc_set_pipeline(ctx_, p_qkvg_rope_gtree_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B * (GlimmerConfig::HQ + 2u * GlimmerConfig::HK) + 7u) >> 3, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else if (tree_main_B > 0u) {
            GlimmerQkParams qkp{
                B, GlimmerConfig::HQ, GlimmerConfig::HK, GlimmerConfig::HD,
                pos_offset, kv_cap, is_swa, use_rope, slot, tree_main_B,
                GlimmerConfig::RMS_EPS, GlimmerConfig::QK_SCALE, std::log2(GlimmerConfig::ROPE_THETA),
                GlimmerConfig::QKVG_DIM
            };
            uint64_t qkpa = mm_push_constants(ctx_, &qkp, sizeof(qkp));
            mm_argtable_set_addr(at_, 0, qkvg_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, q_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, k_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 3, v_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 4, tree_k_buf_.gpu_addr + (uint64_t)l * layer_tree_stride);
            mm_argtable_set_addr(at_, 5, tree_v_buf_.gpu_addr + (uint64_t)l * layer_tree_stride);
            mm_argtable_set_addr(at_, 6, batch_pos_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 7, qkpa);
            mm_enc_set_pipeline(ctx_, p_qkvg_rope_tree_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B * (GlimmerConfig::HQ + 2u * GlimmerConfig::HK) + 7u) >> 3, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            GlimmerQkParams qkp{
                B, GlimmerConfig::HQ, GlimmerConfig::HK, GlimmerConfig::HD,
                pos_offset, kv_cap, is_swa, use_rope, slot,
                batched ? 1u : (use_gqa16 ? 3u : (direct_q_hm ? 2u : 0u)),
                GlimmerConfig::RMS_EPS, GlimmerConfig::QK_SCALE, std::log2(GlimmerConfig::ROPE_THETA),
                GlimmerConfig::QKVG_DIM
            };
            uint64_t qkpa = mm_push_constants(ctx_, &qkp, sizeof(qkp));
            mm_argtable_set_addr(at_, 0, qkvg_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, direct_q_hm ? q_hm_buf_.gpu_addr : q_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, k_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 3, v_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 4, batch_slots_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 5, batch_pos_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, qkpa);
            mm_enc_set_pipeline(ctx_, p_qkvg_rope_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (B * (GlimmerConfig::HQ + 2u * GlimmerConfig::HK) + 7u) >> 3, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        GlimmerDecodeAttnParams ap{
            B, GlimmerConfig::HQ, GlimmerConfig::HK, pos_offset,
            GlimmerConfig::SWA_WINDOW, kv_cap, is_swa, slot,
            is_gtree ? (batched ? 0xFFFFFFFFu : tree_main_B) : ((tree_main_B > 0u) ? tree_main_B : (batched ? 1u : 0u)),
            GlimmerConfig::QKVG_DIM, GlimmerConfig::Q_DIM + 2u * GlimmerConfig::KV_DIM,
            GlimmerConfig::ATTN_SCALE
        };
        if (is_gtree) {
            uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
            mm_argtable_set_addr(at_, 0, q_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, k_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 2, v_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 3, gtree_k_buf_.gpu_addr + (uint64_t)l * layer_gtree_stride);
            mm_argtable_set_addr(at_, 4, gtree_v_buf_.gpu_addr + (uint64_t)l * layer_gtree_stride);
            mm_argtable_set_addr(at_, 5, qkvg_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, attn_out_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 7, batch_pos_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 8, tree_mask_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 9, apa);
            mm_argtable_set_addr(at_, 10, gtree_meta_buf_.gpu_addr);
            mm_enc_set_pipeline(ctx_, p_decode_sdpa_gtree_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, GlimmerConfig::HQ, B, 1, 256, 1, 1);
        } else if (tree_main_B > 0u) {
            uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
            mm_argtable_set_addr(at_, 0, q_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, k_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 2, v_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 3, tree_k_buf_.gpu_addr + (uint64_t)l * layer_tree_stride);
            mm_argtable_set_addr(at_, 4, tree_v_buf_.gpu_addr + (uint64_t)l * layer_tree_stride);
            mm_argtable_set_addr(at_, 5, qkvg_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, attn_out_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 7, batch_pos_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 8, apa);
            mm_enc_set_pipeline(ctx_, p_decode_sdpa_tree_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, GlimmerConfig::HQ, B, 1, 256, 1, 1);
        } else if (use_dec_sdpa) {
            uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
            mm_argtable_set_addr(at_, 0, q_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, k_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 2, v_cache_[l].gpu_addr);
            mm_argtable_set_addr(at_, 3, qkvg_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, attn_out_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 5, batch_slots_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, batch_pos_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 7, apa);
            mm_enc_set_pipeline(ctx_, p_decode_sdpa_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, GlimmerConfig::HQ, B, 1, 256, 1, 1);
        } else {
            // q_hm_buf_ already written directly by glimmer_qkvg_norm_rope_kv_write (batched==2u) -> 0 pack_q_hm overhead!
            // Use Zero-RSS Split-KV NAX FlashAttention for warm global suffixes AND >=32K long-context decode/verify!
            if (use_splitkv) {
                uint32_t want_nsp = (pos_offset >= 131072u) ? 32u
                                  : ((pos_offset >= 32768u) ? 16u
                                  : ((pos_offset >= 8192u) ? 8u : 4u));
                uint32_t max_nsp_o  = (uint32_t)(sk_partials_buf_.size / ((uint64_t)GlimmerConfig::HQ * B * 128ull * sizeof(float)));
                uint32_t max_nsp_ml = (uint32_t)(splitkv_ml_buf_.size  / ((uint64_t)GlimmerConfig::HQ * B * sizeof(float) * 2ull));
                uint32_t nsp = std::max(1u, std::min({want_nsp, max_nsp_o, max_nsp_ml, 32u}));
                SplitKvAttnParams skp{
                    B, GlimmerConfig::HQ, GlimmerConfig::HK, pos_offset,
                    GlimmerConfig::SWA_WINDOW, kv_cap, 0u, slot,
                    GlimmerConfig::QKVG_DIM, GlimmerConfig::Q_DIM + 2u * GlimmerConfig::KV_DIM,
                    nsp, GlimmerConfig::ATTN_SCALE
                };
                uint64_t skpa = mm_push_constants(ctx_, &skp, sizeof(skp));
                mm_argtable_set_addr(at_, 0, q_hm_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 1, k_cache_[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, v_cache_[l].gpu_addr);
                mm_argtable_set_addr(at_, 3, sk_partials_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, splitkv_ml_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 5, skpa);
                mm_enc_set_pipeline(ctx_, p_prefill_splitkv_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::HQ, (B + 31u) >> 5, nsp, 128, 1, 1);
                mm_enc_barrier(ctx_);

                mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 1, splitkv_ml_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 2, qkvg_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 3, attn_out_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, skpa);
                mm_enc_set_pipeline(ctx_, p_prefill_splitkv_red_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::HQ, B, 1, 128, 1, 1);
            } else {
                uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
                mm_argtable_set_addr(at_, 0, q_hm_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 1, k_cache_[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, v_cache_[l].gpu_addr);
                mm_argtable_set_addr(at_, 3, qkvg_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, attn_out_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 5, apa);
                if (bk128_pf_en_ && fa_gqa16_en_) {
                    mm_enc_set_pipeline(ctx_, p_prefill_nax_gqa16_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (B + 1u) >> 1, GlimmerConfig::HK, 1, 128, 1, 1);
                } else if (bk128_pf_en_) {
                    mm_enc_set_pipeline(ctx_, p_prefill_nax_bk128_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (B + 31u) >> 5, GlimmerConfig::HQ, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_prefill_nax_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, GlimmerConfig::HQ, (B + 31u) >> 5, 1, 128, 1, 1);
                }
            }
        }
        mm_enc_barrier(ctx_);

        encode_bf16_linear(attn_out_buf_.gpu_addr, L.o_proj.gpu_addr, branch_buf_.gpu_addr,
                           B, H, GlimmerConfig::Q_DIM, true, false, allow_sk);
        mm_enc_barrier(ctx_);

        {
            PostAddPreNormParams np{B, H, GlimmerConfig::POST_NORM_EPS, GlimmerConfig::RMS_EPS, 1u};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, branch_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.post_attn_norm_f32.gpu_addr); mm_argtable_set_addr(at_, 3, L.pre_ffn_norm_f32.gpu_addr);
            mm_argtable_set_addr(at_, 4, h_buf_.gpu_addr); mm_argtable_set_addr(at_, 5, x_norm_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_enc_set_pipeline(ctx_, p_post_add_pre_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        encode_bf16_mlp_gu_silu(x_norm_buf_.gpu_addr, L, B, allow_sk);
        mm_enc_barrier(ctx_);
        encode_bf16_linear(mlp_mid_buf_.gpu_addr, L.down_proj.gpu_addr, branch_buf_.gpu_addr,
                           B, H, GlimmerConfig::INTER, true, false, allow_sk);
        mm_enc_barrier(ctx_);

        uint64_t next_norm_addr = (l + 1 < (int)GlimmerConfig::NUM_LAYERS)
            ? weights_.layers[l + 1].input_norm_f32.gpu_addr
            : weights_.final_norm_f32.gpu_addr;
        {
            PostAddPreNormParams np{B, H, GlimmerConfig::POST_NORM_EPS, GlimmerConfig::RMS_EPS, 1u};
            uint64_t pa = mm_push_constants(ctx_, &np, sizeof(np));
            mm_argtable_set_addr(at_, 0, branch_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.post_ffn_norm_f32.gpu_addr); mm_argtable_set_addr(at_, 3, next_norm_addr);
            mm_argtable_set_addr(at_, 4, h_buf_.gpu_addr); mm_argtable_set_addr(at_, 5, x_norm_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, pa);
            mm_enc_set_pipeline(ctx_, p_post_add_pre_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        if (capture_taps && weights_.dflash.loaded) {
            uint32_t row_off = (tap_cap > 0u && B > tap_cap) ? (B - tap_cap) : 0u;
            uint32_t n_copy  = B - row_off;
            for (int t = 0; t < 5; ++t) {
                if (df_taps_[t] == l) {
                    mm_enc_copy_buf(ctx_, h_buf_.buf, h_buf_.offset + (size_t)row_off * H * 2ull,
                                    df_tap_buf_[t].buf, df_tap_buf_[t].offset,
                                    (size_t)n_copy * H * 2ull);
                    mm_enc_barrier(ctx_);
                }
            }
        }
    }

    void encode_lm_head(uint32_t M, uint32_t row0, bool is_draft) {
        constexpr uint32_t H = GlimmerConfig::H;
        constexpr uint32_t V = GlimmerConfig::VOCAB_SIZE;
        uint64_t x_addr = (is_draft ? df_norm_buf_.gpu_addr : x_norm_buf_.gpu_addr) + (uint64_t)row0 * H * 2ull;
        if (!is_draft) {
            encode_bf16_linear(x_addr, weights_.lm_head.gpu_addr, logits_buf_.gpu_addr, M, V, H, false, true, false);
        } else if (!weights_.dflash.use_q4) {
            encode_bf16_linear(x_addr, weights_.lm_head.gpu_addr, logits_buf_.gpu_addr, M, V, H, false, false, false);
        } else {
            encode_q4_linear(x_addr, weights_.dflash.lm_head_q4, logits_buf_.gpu_addr, M, false, false);
        }
        mm_enc_barrier(ctx_);
    }

    void encode_draft_top4_prob(uint32_t B) {
        constexpr uint32_t V = GlimmerConfig::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) >> 10;
        uint64_t pv_addr = sk_partials_buf_.gpu_addr;
        uint64_t pi_addr = (pv_addr + (uint64_t)B * chunks * 4ull * sizeof(float) + 255ull) & ~255ull;
        uint64_t ml_addr = (pi_addr + (uint64_t)B * chunks * 4ull * sizeof(int32_t) + 255ull) & ~255ull;
        DraftTop4Params dp{B, V, chunks};
        uint64_t dpa = mm_push_constants(ctx_, &dp, sizeof(dp));
        mm_argtable_set_addr(at_, 0, logits_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 1, pv_addr);
        mm_argtable_set_addr(at_, 2, pi_addr);
        mm_argtable_set_addr(at_, 3, ml_addr);
        mm_argtable_set_addr(at_, 4, dpa);
        mm_enc_set_pipeline(ctx_, p_df_top4_s1_); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_argtable_set_addr(at_, 0, pv_addr);
        mm_argtable_set_addr(at_, 1, pi_addr);
        mm_argtable_set_addr(at_, 2, ml_addr);
        mm_argtable_set_addr(at_, 3, df_top4_probs_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 4, df_top4_ids_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 5, argmax_tok_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 6, dpa);
        mm_enc_set_pipeline(ctx_, p_df_top4_s2_); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void encode_topk_f32(uint32_t B, uint32_t K) {
        constexpr uint32_t V = GlimmerConfig::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) >> 10;
        uint64_t part_vals_addr = sk_partials_buf_.gpu_addr;
        uint64_t part_ids_addr  = sk_partials_buf_.gpu_addr + (uint64_t)B * chunks * K * sizeof(float);
        part_ids_addr = (part_ids_addr + 255ull) & ~255ull;
        TopkDynParams tp{B, V, K, chunks};
        uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
        mm_argtable_set_addr(at_, 0, logits_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 1, part_vals_addr);
        mm_argtable_set_addr(at_, 2, part_ids_addr);
        mm_argtable_set_addr(at_, 3, tpa);
        mm_enc_set_pipeline(ctx_, p_topk_s1_); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_argtable_set_addr(at_, 0, part_vals_addr);
        mm_argtable_set_addr(at_, 1, part_ids_addr);
        mm_argtable_set_addr(at_, 2, topk_out_vals_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 3, topk_out_ids_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 4, argmax_tok_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 5, tpa);
        mm_enc_set_pipeline(ctx_, p_topk_s2_); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void encode_argmax(uint32_t B) {
        constexpr uint32_t V = GlimmerConfig::VOCAB_SIZE;
        uint32_t chunks = (V + 1023u) >> 10;
        ArgmaxParams ap{B, V, chunks};
        uint64_t pa = mm_push_constants(ctx_, &ap, sizeof(ap));
        mm_argtable_set_addr(at_, 0, logits_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 1, argmax_val_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 2, argmax_idx_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 3, argmax_val2_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 4, pa);
        mm_enc_set_pipeline(ctx_, p_argmax1_); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_argtable_set_addr(at_, 0, argmax_val_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 1, argmax_idx_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 2, argmax_val2_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 3, argmax_tok_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 4, argmax_mgn_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_pipeline(ctx_, p_argmax2_); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
    }

    void encode_q4_linear(uint64_t x_addr, const Q4Linear& W, uint64_t y_addr,
                          uint32_t M, bool out_bf16 = true, bool allow_sk = true) {
        uint32_t flags = (out_bf16 ? 1u : 0u) | (is_ultra_ ? 8u : 0u);
        if (allow_sk && M <= 32 && q4_sk_ > 1) {
            uint32_t sk = q4_sk_;
            if ((uint64_t)sk * M * W.N * sizeof(float) <= sk_partials_buf_.size) {
                uint32_t bm = (M <= 16) ? 16u : 32u;
                MMPipeline* pipe = (M <= 16) ? p_q4_sk_m16_ : p_q4_sk_m32_;
            Q4Params qp{M, W.N, W.K, (is_ultra_ ? 8u : 0u), sk};
            uint64_t pa = mm_push_constants(ctx_, &qp, sizeof(qp));
            mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, W.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, W.s.gpu_addr); mm_argtable_set_addr(at_, 3, sk_partials_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, pa);
            mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (W.N + 31u) >> 5, (M + bm - 1u) / bm, sk, 128, 1, 1);
            mm_enc_barrier(ctx_);

            SkReduceParams rp{M, W.N, sk, flags, 1.0f, 0.0f};
            uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
            mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, y_addr);
            mm_argtable_set_addr(at_, 2, rpa);
            mm_enc_set_pipeline(ctx_, p_sk_reduce_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)M * W.N + 255ull) >> 8), 1, 1, 256, 1, 1);
            return;
            }
        }
        uint32_t bm = (M <= 8) ? 8u : ((M <= 16) ? 16u : ((M <= 32) ? 32u : 64u));
        MMPipeline* pipe = (M <= 8) ? p_q4_m8_ : ((M <= 16) ? p_q4_m16_ : ((M <= 32) ? p_q4_m32_ : p_q4_m64_));
        Q4Params qp{M, W.N, W.K, flags, 1u};
        uint64_t pa = mm_push_constants(ctx_, &qp, sizeof(qp));
        mm_argtable_set_addr(at_, 0, x_addr); mm_argtable_set_addr(at_, 1, W.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, W.s.gpu_addr); mm_argtable_set_addr(at_, 3, y_addr);
        mm_argtable_set_addr(at_, 4, pa);
        mm_enc_set_pipeline(ctx_, pipe); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, (W.N + 31u) >> 5, (M + bm - 1u) / bm, 1, 128, 1, 1);
    }

    uint64_t df_k_ring_slot_addr(uint32_t slot, int l) const {
        return df_k_ring_all_[l].gpu_addr + (uint64_t)slot * GlimmerConfig::DF_KV_CAP * GlimmerConfig::DF_KV_HEADS * 128ull * 2ull;
    }
    uint64_t df_v_ring_slot_addr(uint32_t slot, int l) const {
        return df_v_ring_all_[l].gpu_addr + (uint64_t)slot * GlimmerConfig::DF_KV_CAP * GlimmerConfig::DF_KV_HEADS * 128ull * 2ull;
    }

    void encode_dflash_ingest(uint32_t slot, uint32_t start_pos, uint32_t n_ctx) {
        constexpr uint32_t H = GlimmerConfig::H;
        const auto& DF = weights_.dflash;

        DFlashConcatParams cp{n_ctx, H};
        uint64_t cpa = mm_push_constants(ctx_, &cp, sizeof(cp));
        for (int t = 0; t < 5; ++t) mm_argtable_set_addr(at_, t, df_tap_buf_[t].gpu_addr);
        mm_argtable_set_addr(at_, 5, df_cat_buf_.gpu_addr);
        mm_argtable_set_addr(at_, 6, cpa);
        mm_enc_set_pipeline(ctx_, p_df_concat5_); mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, n_ctx, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        if (!DF.use_q4) encode_bf16_linear(df_cat_buf_.gpu_addr, DF.fc_bf16.gpu_addr, df_ctx_h_buf_.gpu_addr, n_ctx, H, 5u * H);
        else            encode_q4_linear(df_cat_buf_.gpu_addr, DF.fc_w, df_ctx_h_buf_.gpu_addr, n_ctx, true, true);
        mm_enc_barrier(ctx_);
        {
            RmsNormParams rp{n_ctx, H, GlimmerConfig::RMS_EPS};
            uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
            mm_argtable_set_addr(at_, 0, df_ctx_h_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DF.hidden_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, df_ctx_h_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, rpa);
            mm_enc_set_pipeline(ctx_, p_rms_norm_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, n_ctx, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            if (!DF.use_q4) {
                encode_bf16_linear(df_ctx_h_buf_.gpu_addr, DL.k_proj_bf16.gpu_addr, df_ctx_k_buf_.gpu_addr, n_ctx, GlimmerConfig::DF_KV_DIM, H);
                encode_bf16_linear(df_ctx_h_buf_.gpu_addr, DL.v_proj_bf16.gpu_addr, df_ctx_v_buf_.gpu_addr, n_ctx, GlimmerConfig::DF_KV_DIM, H);
            } else {
                encode_q4_linear(df_ctx_h_buf_.gpu_addr, DL.k_proj, df_ctx_k_buf_.gpu_addr, n_ctx, true, true);
                encode_q4_linear(df_ctx_h_buf_.gpu_addr, DL.v_proj, df_ctx_v_buf_.gpu_addr, n_ctx, true, true);
            }
            mm_enc_barrier(ctx_);

            DFlash2HeadParams hp{n_ctx, GlimmerConfig::DF_KV_HEADS, start_pos, 1u, GlimmerConfig::DF_KV_CAP,
                                 GlimmerConfig::DF_KV_DIM, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
            uint64_t hpa = mm_push_constants(ctx_, &hp, sizeof(hp));
            mm_argtable_set_addr(at_, 0, df_ctx_k_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, df_k_ring_slot_addr(slot, l)); mm_argtable_set_addr(at_, 3, hpa);
            mm_enc_set_pipeline(ctx_, p_df_qk_rope_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, n_ctx, 1, 128, 1, 1);

            mm_argtable_set_addr(at_, 0, df_ctx_v_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, df_v_ring_slot_addr(slot, l));
            mm_argtable_set_addr(at_, 2, hpa);
            mm_enc_set_pipeline(ctx_, p_df_v_ring_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, n_ctx, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    void encode_dflash_propose(uint32_t slot, uint32_t ctx_end, uint32_t ctx_floor,
                               uint32_t BS = GlimmerConfig::DF_BLOCK) {
        constexpr uint32_t H = GlimmerConfig::H;
        constexpr uint32_t INTER = GlimmerConfig::DF_INTER;
        const auto& DF = weights_.dflash;

        {
            EmbedParams ep{BS, H, GlimmerConfig::RMS_EPS, 0u};
            uint64_t pa = mm_push_constants(ctx_, &ep, sizeof(ep));
            mm_argtable_set_addr(at_, 0, df_tok_ids_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 1, weights_.embed_tokens.gpu_addr);
            mm_argtable_set_addr(at_, 2, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 3, pa);
            mm_enc_set_pipeline(ctx_, p_embed_raw_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        {
            RmsNormParams rp{BS, H, GlimmerConfig::RMS_EPS};
            uint64_t rpa = mm_push_constants(ctx_, &rp, sizeof(rp));
            mm_argtable_set_addr(at_, 0, df_h_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DF.layers[0].input_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, df_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, rpa);
            mm_enc_set_pipeline(ctx_, p_rms_norm_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        uint32_t qkv_stride = GlimmerConfig::DF_Q_DIM + 2u * GlimmerConfig::DF_KV_DIM;
        for (int l = 0; l < (int)GlimmerConfig::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            encode_bf16_linear(df_norm_buf_.gpu_addr, DL.attn_conv_proj.gpu_addr, df_conv_proj_buf_.gpu_addr,
                               BS, GlimmerConfig::DF_CONV_PROJ, H, true, false, true);
            mm_enc_barrier(ctx_);

            DraftConvParams cp0{BS, H, GlimmerConfig::DF_CONV_GROUP, GlimmerConfig::DF_CONV_GROUPS, BS, 0u, 0u, GlimmerConfig::RMS_EPS};
            uint64_t cp0a = mm_push_constants(ctx_, &cp0, sizeof(cp0));
            mm_argtable_set_addr(at_, 0, df_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, df_conv_in_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, cp0a);
            mm_enc_set_pipeline(ctx_, p_df_conv_prep_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            if (!DF.use_q4) {
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.q_proj_bf16.gpu_addr, df_q_buf_.gpu_addr, BS, GlimmerConfig::DF_Q_DIM, H);
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.k_proj_bf16.gpu_addr, df_k_buf_.gpu_addr, BS, GlimmerConfig::DF_KV_DIM, H);
                encode_bf16_linear(df_conv_in_buf_.gpu_addr, DL.v_proj_bf16.gpu_addr, df_qkv_buf_.gpu_addr, BS, GlimmerConfig::DF_KV_DIM, H);
                mm_enc_barrier(ctx_);
                DFlash2HeadParams qhp{BS, GlimmerConfig::DF_Q_HEADS, ctx_end, 0u, GlimmerConfig::DF_KV_CAP, GlimmerConfig::DF_Q_DIM, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t qhpa = mm_push_constants(ctx_, &qhp, sizeof(qhp));
                mm_argtable_set_addr(at_, 0, df_q_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_q_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, qhpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, BS, 1, 128, 1, 1);

                DFlash2HeadParams khp{BS, GlimmerConfig::DF_KV_HEADS, ctx_end, 0u, GlimmerConfig::DF_KV_CAP, GlimmerConfig::DF_KV_DIM, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t khpa = mm_push_constants(ctx_, &khp, sizeof(khp));
                mm_argtable_set_addr(at_, 0, df_k_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_k_buf_.gpu_addr); mm_argtable_set_addr(at_, 3, khpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, BS, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                DFlash2AttnParams ap{BS, ctx_end, GlimmerConfig::DF_WINDOW, GlimmerConfig::DF_KV_CAP, ctx_floor,
                                     GlimmerConfig::DF_KV_DIM, 0u, GlimmerConfig::ATTN_SCALE};
                uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
                mm_argtable_set_addr(at_, 0, df_q_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 1, df_k_ring_slot_addr(slot, l));
                mm_argtable_set_addr(at_, 2, df_v_ring_slot_addr(slot, l));
                mm_argtable_set_addr(at_, 3, df_k_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, df_qkv_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 5, df_attn_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 6, apa);
                mm_enc_set_pipeline(ctx_, p_df_sdpa_r4_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, (BS + 3u) >> 2, 1, 256, 1, 1);
            } else {
                encode_q4_linear(df_conv_in_buf_.gpu_addr, DL.qkv_proj, df_qkv_buf_.gpu_addr, BS, true, true);
                mm_enc_barrier(ctx_);
                DFlash2HeadParams qhp{BS, GlimmerConfig::DF_Q_HEADS, ctx_end, 0u, GlimmerConfig::DF_KV_CAP, qkv_stride, 0u, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t qhpa = mm_push_constants(ctx_, &qhp, sizeof(qhp));
                mm_argtable_set_addr(at_, 0, df_qkv_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_q_buf_.gpu_addr);   mm_argtable_set_addr(at_, 3, qhpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, BS, 1, 128, 1, 1);

                DFlash2HeadParams khp{BS, GlimmerConfig::DF_KV_HEADS, ctx_end, 0u, GlimmerConfig::DF_KV_CAP, qkv_stride, GlimmerConfig::DF_Q_DIM, GlimmerConfig::RMS_EPS, GlimmerConfig::ROPE_THETA};
                uint64_t khpa = mm_push_constants(ctx_, &khp, sizeof(khp));
                mm_argtable_set_addr(at_, 0, df_qkv_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, df_k_buf_.gpu_addr);   mm_argtable_set_addr(at_, 3, khpa);
                mm_enc_set_pipeline(ctx_, p_df_qk_rope_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_KV_HEADS, BS, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                DFlash2AttnParams ap{BS, ctx_end, GlimmerConfig::DF_WINDOW, GlimmerConfig::DF_KV_CAP, ctx_floor,
                                     qkv_stride, GlimmerConfig::DF_Q_DIM + GlimmerConfig::DF_KV_DIM, GlimmerConfig::ATTN_SCALE};
                uint64_t apa = mm_push_constants(ctx_, &ap, sizeof(ap));
                mm_argtable_set_addr(at_, 0, df_q_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 1, df_k_ring_slot_addr(slot, l));
                mm_argtable_set_addr(at_, 2, df_v_ring_slot_addr(slot, l));
                mm_argtable_set_addr(at_, 3, df_k_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, df_qkv_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 5, df_attn_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 6, apa);
                mm_enc_set_pipeline(ctx_, p_df_sdpa_r4_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, GlimmerConfig::DF_Q_HEADS, (BS + 3u) >> 2, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);

            if (!DF.use_q4) encode_bf16_linear(df_attn_buf_.gpu_addr, DL.o_proj_bf16.gpu_addr, df_branch_buf_.gpu_addr, BS, H, GlimmerConfig::DF_Q_DIM);
            else            encode_q4_linear(df_attn_buf_.gpu_addr, DL.o_proj, df_branch_buf_.gpu_addr, BS, true, true);
            mm_enc_barrier(ctx_);

            DraftConvParams cp1{BS, H, GlimmerConfig::DF_CONV_GROUP, GlimmerConfig::DF_CONV_GROUPS, BS, 1u, 1u, GlimmerConfig::RMS_EPS};
            uint64_t cp1a = mm_push_constants(ctx_, &cp1, sizeof(cp1));
            mm_argtable_set_addr(at_, 0, df_branch_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr); mm_argtable_set_addr(at_, 5, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, df_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 7, cp1a);
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            encode_bf16_linear(df_norm_buf_.gpu_addr, DL.mlp_conv_proj.gpu_addr, df_conv_proj_buf_.gpu_addr,
                               BS, GlimmerConfig::DF_CONV_PROJ, H, true, false, true);
            mm_enc_barrier(ctx_);
            mm_argtable_set_addr(at_, 0, df_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, df_conv_in_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, cp0a);
            mm_enc_set_pipeline(ctx_, p_df_conv_prep_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            if (!DF.use_q4) {
                Bf16GemvParams gp{BS, INTER, H, 1u, 1.0f, 0.0f};
                uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
                mm_argtable_set_addr(at_, 0, df_conv_in_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 1, DL.gate_proj_bf16.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.up_proj_bf16.gpu_addr);
                mm_argtable_set_addr(at_, 3, mlp_mid_buf_.gpu_addr);
                mm_argtable_set_addr(at_, 4, gpa);
                mm_enc_set_pipeline(ctx_, p_gemv_gu_mb4_); mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (INTER + 3u) >> 2, (BS + 3u) >> 2, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
                encode_bf16_linear(mlp_mid_buf_.gpu_addr, DL.down_proj_bf16.gpu_addr, df_branch_buf_.gpu_addr, BS, H, INTER);
            } else {
                if (BS <= 16u) {
                    uint32_t sk = q4_sk_;
                    Q4Params qp{BS, 2u * INTER, H, (is_ultra_ ? 8u : 0u), sk};
                    uint64_t qpa = mm_push_constants(ctx_, &qp, sizeof(qp));
                    mm_argtable_set_addr(at_, 0, df_conv_in_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, DL.gate_up_proj.w.gpu_addr);
                    mm_argtable_set_addr(at_, 2, DL.gate_up_proj.s.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sk_partials_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 4, qpa);
                    mm_enc_set_pipeline(ctx_, p_q4_sk_m16_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (2u * INTER + 31u) >> 5, 1, sk, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    SkReduceParams srp{BS, INTER, sk, 1u, 1.0f, 0.0f};
                    uint64_t srpa = mm_push_constants(ctx_, &srp, sizeof(srp));
                    mm_argtable_set_addr(at_, 0, sk_partials_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, mlp_mid_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, srpa);
                    mm_enc_set_pipeline(ctx_, p_sk_reduce_gu_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)BS * INTER + 255ull) >> 8), 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    encode_q4_linear(df_conv_in_buf_.gpu_addr, DL.gate_up_proj, gu_buf_.gpu_addr, BS, true, true);
                    mm_enc_barrier(ctx_);
                    SiluSplitParams sp{BS, INTER};
                    uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                    mm_argtable_set_addr(at_, 0, gu_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 1, mlp_mid_buf_.gpu_addr);
                    mm_argtable_set_addr(at_, 2, spa);
                    mm_enc_set_pipeline(ctx_, p_silu_split_); mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, (uint32_t)(((uint64_t)BS * (INTER >> 2) + 255ull) >> 8), 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                encode_q4_linear(mlp_mid_buf_.gpu_addr, DL.down_proj, df_branch_buf_.gpu_addr, BS, true, true);
            }
            mm_enc_barrier(ctx_);

            uint64_t next_w = (l + 1 < (int)GlimmerConfig::DF_LAYERS) ? DF.layers[l + 1].input_norm.gpu_addr : DF.final_norm.gpu_addr;
            mm_argtable_set_addr(at_, 0, df_branch_buf_.gpu_addr); mm_argtable_set_addr(at_, 1, df_conv_proj_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 4, next_w); mm_argtable_set_addr(at_, 5, df_h_buf_.gpu_addr);
            mm_argtable_set_addr(at_, 6, df_norm_buf_.gpu_addr); mm_argtable_set_addr(at_, 7, cp1a);
            mm_enc_set_pipeline(ctx_, p_df_conv_fin_); mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        encode_lm_head(BS - 1u, 1u, true);
        encode_draft_top4_prob(BS - 1u);
    }

    static void build_probs(const float* logits, const SamplingParams& sp,
                            const std::vector<int32_t>& history, std::vector<float>& probs) {
        constexpr uint32_t V = GlimmerConfig::VOCAB_SIZE;
        probs.resize(V);
        float inv_t = 1.0f / std::max(sp.temperature, 1e-6f);
        float mx = -1e30f;
        if (sp.rep_penalty != 1.0f && !history.empty()) {
            std::memcpy(probs.data(), logits, V * sizeof(float));
            for (int32_t tok : history) {
                if (tok >= 0 && (uint32_t)tok < V) {
                    float& v = probs[(size_t)tok];
                    v = (v > 0.0f) ? (v / sp.rep_penalty) : (v * sp.rep_penalty);
                }
            }
            float32x4_t vinv = vdupq_n_f32(inv_t), vmx0 = vdupq_n_f32(-1e30f), vmx1 = vmx0, vmx2 = vmx0, vmx3 = vmx0;
            uint32_t i = 0;
            for (; i + 16u <= V; i += 16u) {
                float32x4_t a0 = vmulq_f32(vld1q_f32(probs.data() + i), vinv);
                float32x4_t a1 = vmulq_f32(vld1q_f32(probs.data() + i + 4), vinv);
                float32x4_t a2 = vmulq_f32(vld1q_f32(probs.data() + i + 8), vinv);
                float32x4_t a3 = vmulq_f32(vld1q_f32(probs.data() + i + 12), vinv);
                vst1q_f32(probs.data() + i, a0); vst1q_f32(probs.data() + i + 4, a1);
                vst1q_f32(probs.data() + i + 8, a2); vst1q_f32(probs.data() + i + 12, a3);
                vmx0 = vmaxq_f32(vmx0, a0); vmx1 = vmaxq_f32(vmx1, a1);
                vmx2 = vmaxq_f32(vmx2, a2); vmx3 = vmaxq_f32(vmx3, a3);
            }
            mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmx0, vmx1), vmaxq_f32(vmx2, vmx3)));
            for (; i < V; ++i) { probs[i] *= inv_t; if (probs[i] > mx) mx = probs[i]; }
        } else {
            float32x4_t vinv = vdupq_n_f32(inv_t), vmx0 = vdupq_n_f32(-1e30f), vmx1 = vmx0, vmx2 = vmx0, vmx3 = vmx0;
            uint32_t i = 0;
            for (; i + 16u <= V; i += 16u) {
                float32x4_t a0 = vmulq_f32(vld1q_f32(logits + i), vinv);
                float32x4_t a1 = vmulq_f32(vld1q_f32(logits + i + 4), vinv);
                float32x4_t a2 = vmulq_f32(vld1q_f32(logits + i + 8), vinv);
                float32x4_t a3 = vmulq_f32(vld1q_f32(logits + i + 12), vinv);
                vst1q_f32(probs.data() + i, a0); vst1q_f32(probs.data() + i + 4, a1);
                vst1q_f32(probs.data() + i + 8, a2); vst1q_f32(probs.data() + i + 12, a3);
                vmx0 = vmaxq_f32(vmx0, a0); vmx1 = vmaxq_f32(vmx1, a1);
                vmx2 = vmaxq_f32(vmx2, a2); vmx3 = vmaxq_f32(vmx3, a3);
            }
            mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmx0, vmx1), vmaxq_f32(vmx2, vmx3)));
            for (; i < V; ++i) { probs[i] = logits[i] * inv_t; if (probs[i] > mx) mx = probs[i]; }
        }
        if (sp.top_k > 0 && (uint32_t)sp.top_k < V) {
            std::vector<uint32_t> idx(V);
            std::iota(idx.begin(), idx.end(), 0u);
            std::nth_element(idx.begin(), idx.begin() + sp.top_k, idx.end(),
                             [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
            float thresh = probs[idx[sp.top_k - 1]];
            for (uint32_t i = 0; i < V; ++i) if (probs[i] < thresh) probs[i] = -1e30f;
        }
        double sum = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            float e = (probs[i] > -1e20f) ? std::exp(probs[i] - mx) : 0.0f;
            probs[i] = e;
            sum += e;
        }
        float inv_s = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
        float max_p = 0.0f;
        for (uint32_t i = 0; i < V; ++i) {
            probs[i] *= inv_s;
            if (probs[i] > max_p) max_p = probs[i];
        }
        if (sp.min_p > 0.0f) {
            float cut = max_p * sp.min_p;
            double s2 = 0.0;
            for (uint32_t i = 0; i < V; ++i) { if (probs[i] < cut) probs[i] = 0.0f; else s2 += probs[i]; }
            if (s2 > 0.0) { float inv2 = (float)(1.0 / s2); for (uint32_t i = 0; i < V; ++i) probs[i] *= inv2; }
        }
        if (sp.top_p < 1.0f && sp.top_p > 0.0f) {
            std::vector<uint32_t> nz;
            nz.reserve(512);
            for (uint32_t i = 0; i < V; ++i) if (probs[i] > 1e-7f) nz.push_back(i);
            std::sort(nz.begin(), nz.end(), [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
            float cum = 0.0f;
            size_t keep = nz.size();
            for (size_t i = 0; i < nz.size(); ++i) {
                cum += probs[nz[i]];
                if (cum >= sp.top_p) { keep = i + 1; break; }
            }
            for (size_t i = keep; i < nz.size(); ++i) probs[nz[i]] = 0.0f;
            double s2 = 0.0;
            for (size_t i = 0; i < keep; ++i) s2 += probs[nz[i]];
            if (s2 > 0.0) { float inv2 = (float)(1.0 / s2); for (size_t i = 0; i < keep; ++i) probs[nz[i]] *= inv2; }
        }
    }

    static int32_t sample_from_probs(const std::vector<float>& probs, std::mt19937_64& rng) {
        double sum = 0.0;
        for (float p : probs) sum += p;
        if (sum <= 0.0) return 0;
        std::uniform_real_distribution<double> d(0.0, sum);
        double r = d(rng), acc = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            acc += probs[i];
            if (acc >= r) return (int32_t)i;
        }
        return (int32_t)(probs.size() - 1);
    }

    static int32_t sample_from_logits(const float* logits, const SamplingParams& sp,
                                      const std::vector<int32_t>& history, std::mt19937_64& rng) {
        std::vector<float> probs;
        build_probs(logits, sp, history, probs);
        return sample_from_probs(probs, rng);
    }
};

} // namespace glimmer15
