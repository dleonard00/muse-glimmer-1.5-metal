// ============================================================================
// kernels_glimmer15.metal — Bare-Metal Metal 4.1 + NAX Kernels for
// Meta Muse-Glimmer-1.5-30B (BF16 Target + BF16 KV + DFlash-2 BS=16 Drafter)
// ============================================================================
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float softcap_glimmer(float v, float mult, float cap) {
    float x = v * mult;
    if (cap <= 0.0f) return x;
    return cap * metal::precise::tanh(clamp(x / cap, -20.0f, 20.0f));
}

// ============================================================================
// 1. Utility, Embedding & Fused Centered-RMSNorm Kernels
// ============================================================================

struct FirstTouchParams { uint32_t start_page; uint32_t num_pages; };
kernel void first_touch_stripe(
    device uint32_t* buf [[buffer(0)]],
    constant FirstTouchParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.num_pages) buf[(uint64_t)(p.start_page + tid) * 4096u] = 0u;
}

struct EmbedParams { uint32_t B, H; float eps; uint32_t do_pre_norm; };

// Raw embedding lookup (no RMSNorm — used by DFlash-2 assistant)
kernel void embed_gather_raw_bf16(
    device const int32_t* tok_ids [[buffer(0)]],
    device const bfloat* table    [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant EmbedParams& p       [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    int32_t tok = tok_ids[tgid];
    uint H4 = p.H >> 2;
    device const bfloat4* src = (device const bfloat4*)(table + (uint64_t)tok * p.H);
    device bfloat4* dst = (device bfloat4*)(out + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) dst[i] = src[i];
}

// Target embedding: scaleless RMSNorm(embed_tokens[tok], eps=1e-5) -> h_out,
// plus optional fused layer-0 input_layernorm (pre-shifted 1+w in FP32) -> normed_out.
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
kernel void embed_norm_and_pre_norm_bf16(
    device const int32_t* tok_ids  [[buffer(0)]],
    device const bfloat* table     [[buffer(1)]],
    device const float* pre_w_f32  [[buffer(2)]],
    device bfloat* h_out           [[buffer(3)]],
    device bfloat* normed_out      [[buffer(4)]],
    constant EmbedParams& p        [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    int32_t tok = tok_ids[tgid];
    uint H4 = p.H >> 2;
    device const bfloat4* src = (device const bfloat4*)(table + (uint64_t)tok * p.H);
    device const float4*  pw4 = (device const float4*)pre_w_f32;
    device bfloat4* hdst = (device bfloat4*)(h_out + (uint64_t)tgid * p.H);
    device bfloat4* ndst = (device bfloat4*)(normed_out + (uint64_t)tgid * p.H);

    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = float4(src[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.eps);

    float ss2 = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        bfloat4 hb = bfloat4(float4(src[i]) * inv);
        hdst[i] = hb;
        float4 hf = float4(hb);
        ss2 += dot(hf, hf);
    }
    if (p.do_pre_norm != 0u) {
        float inv2 = metal::precise::rsqrt(block_sum<256>(ss2, sbuf, lane, sg) / (float)p.H + p.eps);
        for (uint i = tid; i < H4; i += 256u) {
            float4 hf = float4(hdst[i]);
            ndst[i] = bfloat4(hf * inv2 * pw4[i]);
        }
    }
}

struct PostAddPreNormParams {
    uint32_t B, H;
    float post_eps;   // 1e-8
    float pre_eps;    // 1e-5
    uint32_t has_next_norm;
};

// Fused Post-Sublayer CenteredRMSNorm (eps=1e-8) + Residual Add + Next Pre-Norm (eps=1e-5).
// All norm weights are pre-loaded as FP32 (pre-shifted 1.0+w for centered norms, raw w for final norm).
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
kernel void post_norm_add_pre_norm_bf16(
    device const bfloat* branch     [[buffer(0)]],
    device const bfloat* res_in     [[buffer(1)]],
    device const float* post_w_f32  [[buffer(2)]],
    device const float* pre_w_f32   [[buffer(3)]],
    device bfloat* res_out          [[buffer(4)]],
    device bfloat* normed_out       [[buffer(5)]],
    constant PostAddPreNormParams& p [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint H4 = p.H >> 2;
    uint64_t row = (uint64_t)tgid * H4;
    device const bfloat4* br = (device const bfloat4*)branch + row;
    device const bfloat4* ri = (device const bfloat4*)res_in + row;
    device const float4*  pw = (device const float4*)post_w_f32;
    device const float4*  nw = (device const float4*)pre_w_f32;
    device bfloat4*       ro = (device bfloat4*)res_out + row;
    device bfloat4*       no = (device bfloat4*)normed_out + row;

    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = float4(br[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv_post = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.post_eps);

    float ss2 = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        bfloat4 post_bf = bfloat4(float4(br[i]) * inv_post * pw[i]);
        bfloat4 sum_bf  = bfloat4(float4(ri[i]) + float4(post_bf));
        ro[i] = sum_bf;
        float4 sf = float4(sum_bf);
        ss2 += dot(sf, sf);
    }
    if (p.has_next_norm != 0u) {
        float inv_pre = metal::precise::rsqrt(block_sum<256>(ss2, sbuf, lane, sg) / (float)p.H + p.pre_eps);
        for (uint i = tid; i < H4; i += 256u) {
            float4 sf = float4(ro[i]);
            no[i] = bfloat4(sf * inv_pre * nw[i]);
        }
    }
}

struct RmsNormParams { uint32_t B, D; float eps; };

// Standard 1-centered RMSNorm with BF16 weight (used by DFlash-2)
kernel void rms_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y       [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device bfloat4* yp = (device bfloat4*)(y + (uint64_t)tgid * p.D);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    threadgroup float sbuf[8];
    float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]) * inv;
        yp[i] = bfloat4(v * float4(wp[i]));
    }
}

struct SiluSplitParams { uint32_t B, N; };
// Packed [B, 2*N] -> [B, N] silu(gate) * up
kernel void silu_split_gu_bf16(
    device const bfloat* gu [[buffer(0)]],
    device bfloat* out      [[buffer(1)]],
    constant SiluSplitParams& p [[buffer(2)]],
    uint tid                [[thread_position_in_grid]]
) {
    uint N4 = p.N >> 2;
    uint total = p.B * N4;
    if (tid >= total) return;
    uint b = tid / N4;
    uint c = tid - b * N4;
    uint64_t row2 = (uint64_t)b * (uint64_t)(2u * N4);
    device const bfloat4* gu4 = (device const bfloat4*)gu;
    float4 g = float4(gu4[row2 + c]);
    float4 u = float4(gu4[row2 + N4 + c]);
    float4 r = float4(silu_f32(g.x) * u.x, silu_f32(g.y) * u.y,
                      silu_f32(g.z) * u.z, silu_f32(g.w) * u.w);
    ((device bfloat4*)out)[tid] = bfloat4(r);
}

// ============================================================================
// 2. High-Bandwidth BF16 GEMV (B=1..8, 583 GB/s!) + NAX BF16 GEMM (B>=9..prefill, 63.6 TFLOPS!)
//    flags bit0: out is bf16 (else f32), bit2: Glimmer softcap, bit3: dual-die stripe_tile_id (M5 Ultra)
// ============================================================================

inline uint maybe_stripe(uint tgid, uint num_tiles, uint flags) {
    return ((flags & 8u) != 0u) ? stripe_tile_id(tgid, num_tiles) : tgid;
}

struct Bf16GemvParams {
    uint32_t B, N, K;
    uint32_t flags;
    float out_mult;
    float softcap;
};

// M=1 BF16 GEMV: 4 SGs (128t), 2 rows/SG = 8 rows/TG, 2x contiguous ulong2 (1024B burst) + float4 FMA -> 583.7 GB/s!
kernel void gemv_bf16_b1(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device void* Y           [[buffer(2)]],
    constant Bf16GemvParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = maybe_stripe(tgid, num_tiles, p.flags) * 8u + sg * 2u;
    if (r0 >= p.N) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    device const ulong2* w0 = (device const ulong2*)(W + (uint64_t)r0 * p.K);
    device const ulong2* w1 = (device const ulong2*)(W + (uint64_t)r1 * p.K);
    device const ulong2* xp = (device const ulong2*)X;
    uint K8 = p.K >> 3;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint k = lane * 2u; k < K8; k += 64u) {
        ulong2 xa = xp[k], xb = xp[k + 1u];
        ulong2 w0a = w0[k], w0b = w0[k + 1u];
        ulong2 w1a = w1[k], w1b = w1[k + 1u];
        float4 xa0 = float4(as_type<bfloat4>(xa.x)), xa1 = float4(as_type<bfloat4>(xa.y));
        float4 xb0 = float4(as_type<bfloat4>(xb.x)), xb1 = float4(as_type<bfloat4>(xb.y));
        a0 = fma(xa0, float4(as_type<bfloat4>(w0a.x)), a0);
        a0 = fma(xa1, float4(as_type<bfloat4>(w0a.y)), a0);
        a0 = fma(xb0, float4(as_type<bfloat4>(w0b.x)), a0);
        a0 = fma(xb1, float4(as_type<bfloat4>(w0b.y)), a0);
        a1 = fma(xa0, float4(as_type<bfloat4>(w1a.x)), a1);
        a1 = fma(xa1, float4(as_type<bfloat4>(w1a.y)), a1);
        a1 = fma(xb0, float4(as_type<bfloat4>(w1b.x)), a1);
        a1 = fma(xb1, float4(as_type<bfloat4>(w1b.y)), a1);
    }
    float s0 = simd_sum(a0.x + a0.y + a0.z + a0.w);
    float s1 = simd_sum(a1.x + a1.y + a1.z + a1.w);
    if (lane == 0u) {
        bool is_bf = (p.flags & 1u) != 0u;
        bool do_sc = (p.flags & 4u) != 0u;
        float v0 = do_sc ? softcap_glimmer(s0, p.out_mult, p.softcap) : s0;
        if (is_bf) ((device bfloat*)Y)[r0] = (bfloat)v0;
        else       ((device float*)Y)[r0]  = v0;
        if (has_r1) {
            float v1 = do_sc ? softcap_glimmer(s1, p.out_mult, p.softcap) : s1;
            if (is_bf) ((device bfloat*)Y)[r1] = (bfloat)v1;
            else       ((device float*)Y)[r1]  = v1;
        }
    }
}

// M=1 Fused BF16 Gate+Up+SiLU: 4 SGs (128t), 1 row/SG (2 W matrices/SG = 4 rows/TG), 2x contiguous ulong2 + float4 FMA!
kernel void gemv_bf16_gu_silu_b1(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* Y        [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = maybe_stripe(tgid, num_tiles, p.flags) * 4u + sg;
    if (r >= p.N) return;
    device const ulong2* wg = (device const ulong2*)(Wg + (uint64_t)r * p.K);
    device const ulong2* wu = (device const ulong2*)(Wu + (uint64_t)r * p.K);
    device const ulong2* xp = (device const ulong2*)X;
    uint K8 = p.K >> 3;
    float4 ag = float4(0.0f), au = float4(0.0f);
    for (uint k = lane * 2u; k < K8; k += 64u) {
        ulong2 xa = xp[k], xb = xp[k + 1u];
        ulong2 ga = wg[k], gb = wg[k + 1u];
        ulong2 ua = wu[k], ub = wu[k + 1u];
        float4 xa0 = float4(as_type<bfloat4>(xa.x)), xa1 = float4(as_type<bfloat4>(xa.y));
        float4 xb0 = float4(as_type<bfloat4>(xb.x)), xb1 = float4(as_type<bfloat4>(xb.y));
        ag = fma(xa0, float4(as_type<bfloat4>(ga.x)), ag);
        ag = fma(xa1, float4(as_type<bfloat4>(ga.y)), ag);
        ag = fma(xb0, float4(as_type<bfloat4>(gb.x)), ag);
        ag = fma(xb1, float4(as_type<bfloat4>(gb.y)), ag);
        au = fma(xa0, float4(as_type<bfloat4>(ua.x)), au);
        au = fma(xa1, float4(as_type<bfloat4>(ua.y)), au);
        au = fma(xb0, float4(as_type<bfloat4>(ub.x)), au);
        au = fma(xb1, float4(as_type<bfloat4>(ub.y)), au);
    }
    float sgv = (float)(bfloat)simd_sum(ag.x + ag.y + ag.z + ag.w);
    float suv = (float)(bfloat)simd_sum(au.x + au.y + au.z + au.w);
    if (lane == 0u) Y[r] = (bfloat)(silu_f32(sgv) * suv);
}

// M=2..4: 4 SGs (128t), 2 rows/SG, 2x contiguous ulong2 + float4 FMA -> 578.7 GB/s!
template <uint NB>
inline void gemv_bf16_mb4_2r(
    device const bfloat* X, device const bfloat* wr0, device const bfloat* wr1,
    device void* Y, uint b0, uint r0, uint r1, bool has_r1, constant Bf16GemvParams& p, uint lane
) {
    float4 a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = float4(0.0f); a1[i] = float4(0.0f); }
    uint K8 = p.K >> 3;
    device const ulong2* wp0 = (device const ulong2*)wr0;
    device const ulong2* wp1 = (device const ulong2*)wr1;
    for (uint k = lane * 2u; k < K8; k += 64u) {
        ulong2 w0a = wp0[k], w0b = wp0[k + 1u];
        ulong2 w1a = wp1[k], w1b = wp1[k + 1u];
        float4 w0a0 = float4(as_type<bfloat4>(w0a.x)), w0a1 = float4(as_type<bfloat4>(w0a.y));
        float4 w0b0 = float4(as_type<bfloat4>(w0b.x)), w0b1 = float4(as_type<bfloat4>(w0b.y));
        float4 w1a0 = float4(as_type<bfloat4>(w1a.x)), w1a1 = float4(as_type<bfloat4>(w1a.y));
        float4 w1b0 = float4(as_type<bfloat4>(w1b.x)), w1b1 = float4(as_type<bfloat4>(w1b.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xa = xp[k], xb = xp[k + 1u];
            float4 xa0 = float4(as_type<bfloat4>(xa.x)), xa1 = float4(as_type<bfloat4>(xa.y));
            float4 xb0 = float4(as_type<bfloat4>(xb.x)), xb1 = float4(as_type<bfloat4>(xb.y));
            a0[i] = fma(w0a0, xa0, a0[i]); a0[i] = fma(w0a1, xa1, a0[i]);
            a0[i] = fma(w0b0, xb0, a0[i]); a0[i] = fma(w0b1, xb1, a0[i]);
            a1[i] = fma(w1a0, xa0, a1[i]); a1[i] = fma(w1a1, xa1, a1[i]);
            a1[i] = fma(w1b0, xb0, a1[i]); a1[i] = fma(w1b1, xb1, a1[i]);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool do_sc = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i].x + a0[i].y + a0[i].z + a0[i].w);
        float s1 = simd_sum(a1[i].x + a1[i].y + a1[i].z + a1[i].w);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)(b0 + i) * p.N + r0;
            float v0 = do_sc ? softcap_glimmer(s0, p.out_mult, p.softcap) : s0;
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)v0;
            else       ((device float*)Y)[idx0]  = v0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)(b0 + i) * p.N + r1;
                float v1 = do_sc ? softcap_glimmer(s1, p.out_mult, p.softcap) : s1;
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)v1;
                else       ((device float*)Y)[idx1]  = v1;
            }
        }
    }
}

kernel void gemv_bf16_mb4(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device void* Y           [[buffer(2)]],
    constant Bf16GemvParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = maybe_stripe(tgid.x, num_tiles, p.flags) * 8u + sg * 2u;
    uint b0 = tgid.y * 4u;
    if (r0 >= p.N || b0 >= p.B) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint nb = min(4u, p.B - b0);
    device const bfloat* wr0 = W + (uint64_t)r0 * p.K;
    device const bfloat* wr1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb4_2r<1u>(X, wr0, wr1, Y, b0, r0, r1, has_r1, p, lane); break;
        case 2u: gemv_bf16_mb4_2r<2u>(X, wr0, wr1, Y, b0, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_bf16_mb4_2r<3u>(X, wr0, wr1, Y, b0, r0, r1, has_r1, p, lane); break;
        default: gemv_bf16_mb4_2r<4u>(X, wr0, wr1, Y, b0, r0, r1, has_r1, p, lane); break;
    }
}

// M=5..8: 4 SGs (128t), 1 row/SG, 2x contiguous ulong2 + float4 FMA -> 494.6 GB/s (ZERO spill)!
template <uint NB>
inline void gemv_bf16_mb8_1r(
    device const bfloat* X, device const bfloat* wr, device void* Y,
    uint b0, uint r, constant Bf16GemvParams& p, uint lane
) {
    float4 a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = float4(0.0f);
    uint K8 = p.K >> 3;
    device const ulong2* wp = (device const ulong2*)wr;
    for (uint k = lane * 2u; k < K8; k += 64u) {
        ulong2 wa = wp[k], wb = wp[k + 1u];
        float4 wa0 = float4(as_type<bfloat4>(wa.x)), wa1 = float4(as_type<bfloat4>(wa.y));
        float4 wb0 = float4(as_type<bfloat4>(wb.x)), wb1 = float4(as_type<bfloat4>(wb.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xa = xp[k], xb = xp[k + 1u];
            a[i] = fma(wa0, float4(as_type<bfloat4>(xa.x)), a[i]);
            a[i] = fma(wa1, float4(as_type<bfloat4>(xa.y)), a[i]);
            a[i] = fma(wb0, float4(as_type<bfloat4>(xb.x)), a[i]);
            a[i] = fma(wb1, float4(as_type<bfloat4>(xb.y)), a[i]);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool do_sc = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i].x + a[i].y + a[i].z + a[i].w);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            float v = do_sc ? softcap_glimmer(s, p.out_mult, p.softcap) : s;
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)v;
            else       ((device float*)Y)[idx]  = v;
        }
    }
}

kernel void gemv_bf16_mb8(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device void* Y           [[buffer(2)]],
    constant Bf16GemvParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = maybe_stripe(tgid.x, num_tiles, p.flags) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    device const bfloat* wr = W + (uint64_t)r * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb8_1r<1u>(X, wr, Y, b0, r, p, lane); break;
        case 2u: gemv_bf16_mb8_1r<2u>(X, wr, Y, b0, r, p, lane); break;
        case 3u: gemv_bf16_mb8_1r<3u>(X, wr, Y, b0, r, p, lane); break;
        case 4u: gemv_bf16_mb8_1r<4u>(X, wr, Y, b0, r, p, lane); break;
        case 5u: gemv_bf16_mb8_1r<5u>(X, wr, Y, b0, r, p, lane); break;
        case 6u: gemv_bf16_mb8_1r<6u>(X, wr, Y, b0, r, p, lane); break;
        case 7u: gemv_bf16_mb8_1r<7u>(X, wr, Y, b0, r, p, lane); break;
        default: gemv_bf16_mb8_1r<8u>(X, wr, Y, b0, r, p, lane); break;
    }
}

// Fused Gate+Up+SiLU for M=2..4: 4 SGs (128t), 1 row/SG, 2x contiguous ulong2 + float4 FMA -> 575+ GB/s!
template <uint NB>
inline void gemv_bf16_gu_silu_mb4_1r(
    device const bfloat* X, device const bfloat* wg, device const bfloat* wu, device bfloat* Y,
    uint b0, uint r, constant Bf16GemvParams& p, uint lane
) {
    float4 ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = float4(0.0f); au[i] = float4(0.0f); }
    uint K8 = p.K >> 3;
    device const ulong2* wgp = (device const ulong2*)wg;
    device const ulong2* wup = (device const ulong2*)wu;
    for (uint k = lane * 2u; k < K8; k += 64u) {
        ulong2 ga = wgp[k], gb = wgp[k + 1u];
        ulong2 ua = wup[k], ub = wup[k + 1u];
        float4 ga0 = float4(as_type<bfloat4>(ga.x)), ga1 = float4(as_type<bfloat4>(ga.y));
        float4 gb0 = float4(as_type<bfloat4>(gb.x)), gb1 = float4(as_type<bfloat4>(gb.y));
        float4 ua0 = float4(as_type<bfloat4>(ua.x)), ua1 = float4(as_type<bfloat4>(ua.y));
        float4 ub0 = float4(as_type<bfloat4>(ub.x)), ub1 = float4(as_type<bfloat4>(ub.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xa = xp[k], xb = xp[k + 1u];
            float4 xa0 = float4(as_type<bfloat4>(xa.x)), xa1 = float4(as_type<bfloat4>(xa.y));
            float4 xb0 = float4(as_type<bfloat4>(xb.x)), xb1 = float4(as_type<bfloat4>(xb.y));
            ag[i] = fma(ga0, xa0, ag[i]); ag[i] = fma(ga1, xa1, ag[i]);
            ag[i] = fma(gb0, xb0, ag[i]); ag[i] = fma(gb1, xb1, ag[i]);
            au[i] = fma(ua0, xa0, au[i]); au[i] = fma(ua1, xa1, au[i]);
            au[i] = fma(ub0, xb0, au[i]); au[i] = fma(ub1, xb1, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float sgv = (float)(bfloat)simd_sum(ag[i].x + ag[i].y + ag[i].z + ag[i].w);
        float suv = (float)(bfloat)simd_sum(au[i].x + au[i].y + au[i].z + au[i].w);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(sgv) * suv);
    }
}

kernel void gemv_bf16_gu_silu_mb4(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* Y        [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = maybe_stripe(tgid.x, num_tiles, p.flags) * 4u + sg;
    uint b0 = tgid.y * 4u;
    if (r >= p.N || b0 >= p.B) return;
    uint nb = min(4u, p.B - b0);
    device const bfloat* wg = Wg + (uint64_t)r * p.K;
    device const bfloat* wu = Wu + (uint64_t)r * p.K;
    switch (nb) {
        case 1u: gemv_bf16_gu_silu_mb4_1r<1u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 2u: gemv_bf16_gu_silu_mb4_1r<2u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 3u: gemv_bf16_gu_silu_mb4_1r<3u>(X, wg, wu, Y, b0, r, p, lane); break;
        default: gemv_bf16_gu_silu_mb4_1r<4u>(X, wg, wu, Y, b0, r, p, lane); break;
    }
}

// Fused Gate+Up+SiLU for M=5..8: scalar FP32 accumulators (only 16 float regs @ NB=8 -> ZERO spill, 4-SG occupancy!)
template <uint NB>
inline void gemv_bf16_gu_silu_mb8_1r(
    device const bfloat* X, device const bfloat* wg, device const bfloat* wu, device bfloat* Y,
    uint b0, uint r, constant Bf16GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    uint K8 = p.K >> 3;
    device const ulong2* wgp = (device const ulong2*)wg;
    device const ulong2* wup = (device const ulong2*)wu;
    for (uint k = lane * 2u; k < K8; k += 64u) {
        ulong2 ga = wgp[k], gb = wgp[k + 1u];
        ulong2 ua = wup[k], ub = wup[k + 1u];
        float4 ga0 = float4(as_type<bfloat4>(ga.x)), ga1 = float4(as_type<bfloat4>(ga.y));
        float4 gb0 = float4(as_type<bfloat4>(gb.x)), gb1 = float4(as_type<bfloat4>(gb.y));
        float4 ua0 = float4(as_type<bfloat4>(ua.x)), ua1 = float4(as_type<bfloat4>(ua.y));
        float4 ub0 = float4(as_type<bfloat4>(ub.x)), ub1 = float4(as_type<bfloat4>(ub.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K);
            ulong2 xa = xp[k], xb = xp[k + 1u];
            float4 xa0 = float4(as_type<bfloat4>(xa.x)), xa1 = float4(as_type<bfloat4>(xa.y));
            float4 xb0 = float4(as_type<bfloat4>(xb.x)), xb1 = float4(as_type<bfloat4>(xb.y));
            ag[i] += dot(ga0, xa0) + dot(ga1, xa1) + dot(gb0, xb0) + dot(gb1, xb1);
            au[i] += dot(ua0, xa0) + dot(ua1, xa1) + dot(ub0, xb0) + dot(ub1, xb1);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float sgv = (float)(bfloat)simd_sum(ag[i]);
        float suv = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(sgv) * suv);
    }
}

kernel void gemv_bf16_gu_silu_mb8(
    device const bfloat* X  [[buffer(0)]],
    device const bfloat* Wg [[buffer(1)]],
    device const bfloat* Wu [[buffer(2)]],
    device bfloat* Y        [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint sg                 [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = maybe_stripe(tgid.x, num_tiles, p.flags) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.B) return;
    uint nb = min(8u, p.B - b0);
    device const bfloat* wg = Wg + (uint64_t)r * p.K;
    device const bfloat* wu = Wu + (uint64_t)r * p.K;
    switch (nb) {
        case 1u: gemv_bf16_gu_silu_mb8_1r<1u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 2u: gemv_bf16_gu_silu_mb8_1r<2u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 3u: gemv_bf16_gu_silu_mb8_1r<3u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 4u: gemv_bf16_gu_silu_mb8_1r<4u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 5u: gemv_bf16_gu_silu_mb8_1r<5u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 6u: gemv_bf16_gu_silu_mb8_1r<6u>(X, wg, wu, Y, b0, r, p, lane); break;
        case 7u: gemv_bf16_gu_silu_mb8_1r<7u>(X, wg, wu, Y, b0, r, p, lane); break;
        default: gemv_bf16_gu_silu_mb8_1r<8u>(X, wg, wu, Y, b0, r, p, lane); break;
    }
}


struct Bf16NaxParams {
    int32_t M, N, K;
    uint32_t flags;   // bit0: out is bf16 (else f32), bit2: Glimmer softcap, bit3: dual-die stripe
    uint32_t split_k;
    float out_mult;
    float softcap;
};

template <int TM, int TN, int NSG>
inline void gemm_bf16_nax_impl(
    device bfloat* A, device bfloat* B, device void* C,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)maybe_stripe(tgid.x, num_nx, p.flags) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool do_sc = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = do_sc ? softcap_glimmer(cT[i], p.out_mult, p.softcap) : cT[i];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

// Prefill winners: 128x64_4sg (63.60 TFLOPS!) & 64x128_4sg (63.15 TFLOPS!) & 128x128_8sg (for Ultra!)
kernel void gemm_bf16_nax_128x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<128, 64, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_64x128(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<64, 128, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_128x128(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<128, 128, 8>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_m16_n64_2sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<16, 64, 2>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_m32_n128_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<32, 128, 4>(A, B, C, p, tgid);
}

// High-Occupancy Split-K Direct-Tensor BF16 NAX (2-SG 16x32/16x64 = 439.2 GB/s, 4-SG 32x128 = 422.0 GB/s!)
template <int TM, int TN, int NSG, int BK = 128>
inline void gemm_bf16_dir_sk_impl(
    device bfloat* A, device bfloat* B, device float* partials,
    constant Bf16NaxParams& p, uint3 tgid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t n0 = (int32_t)maybe_stripe(tgid.x, num_nx, p.flags) * TN;
    int32_t m0 = (int32_t)tgid.y * TM;
    uint sk = tgid.z;
    if (m0 >= p.M || n0 >= p.N || sk >= p.split_k) return;
    uint n_chunks = (uint)p.K / (uint)BK;
    uint c_chunk = (n_chunks + p.split_k - 1u) / p.split_k;
    int32_t k_beg = (int32_t)(sk * c_chunk * (uint)BK);
    int32_t k_end = min(p.K, (int32_t)((sk + 1u) * c_chunk * (uint)BK));
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    for (int32_t k0 = k_beg; k0 < k_end; k0 += BK) {
        auto mA = tA.slice(k0, m0); auto mB = tB.slice(k0, n0);
        op.run(mA, mB, cT);
    }
    uint64_t slice_stride = (uint64_t)p.M * (uint64_t)p.N;
    device float* dst = partials + (uint64_t)sk * slice_stride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) dst[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
        }
    }
}

// N-outer, M-inner cache-friendly prefill NAX (shares W across all M tiles in L2/SLC!)
template <int TM, int TN, int NSG>
inline void gemm_bf16_nax_swiz_impl(
    device bfloat* A, device bfloat* B, device void* C,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_nx = (uint)((p.N + TN - 1) / TN);
    int32_t m0 = (int32_t)tgid.x * TM;
    int32_t n0 = (int32_t)maybe_stripe(tgid.y, num_nx, p.flags) * TN;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool do_sc = (p.flags & 4u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = do_sc ? softcap_glimmer(cT[i], p.out_mult, p.softcap) : cT[i];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

kernel void gemm_bf16_nax_swiz_128x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_swiz_impl<128, 64, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_swiz_64x128(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_swiz_impl<64, 128, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_swiz_64x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_swiz_impl<64, 64, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_swiz_128x128_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_swiz_impl<128, 128, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_m16_n64_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<16, 64, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_m32_n64_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<32, 64, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_m32_n64_2sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<32, 64, 2>(A, B, C, p, tgid);
}

kernel void gemm_bf16_dir_sk_m16_n32_2sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<16, 32, 2, 128>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_m16_n64_2sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<16, 64, 2, 128>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_m16_n64_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<16, 64, 4, 128>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_m16_n64_2sg_bk64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<16, 64, 2, 64>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_m32_n64_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<32, 64, 4, 128>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_m32_n64_2sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<32, 64, 2, 128>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_m32_n128_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<32, 128, 4, 128>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_m32_n128_4sg_bk64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<32, 128, 4, 64>(A, B, P, p, tgid);
}
// Move 37 R4: 0-KB Direct-Device Split-K BM=64 BF16 NAX for c4/c8 B=33..64 (reads W ONCE instead of 2x!)
kernel void gemm_bf16_dir_sk_m64_n32_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<64, 32, 4, 128>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_m64_n64_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<64, 64, 4, 128>(A, B, P, p, tgid);
}
// Move 37 R5: 0-KB Direct-Device Split-K BM=64 BN=128 BK=128 BF16 NAX for B=33..64 down_proj/o_proj (-2.01ms @ SK=4, 0-ULP vs n64!)
kernel void gemm_bf16_dir_sk_m64_n128_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<64, 128, 4, 128>(A, B, P, p, tgid);
}
// Move 37 R7: Zero-Spill Swizzled SK=4 64x128 / 96x64 / 128x64 4-SG (0-ULP identical K-reduction across c1..c64!)
kernel void gemm_bf16_dir_sk_swiz_m64_n128_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    uint3 stgid = uint3(tgid.y, tgid.x, tgid.z);
    gemm_bf16_dir_sk_impl<64, 128, 4, 128>(A, B, P, p, stgid);
}
kernel void gemm_bf16_dir_sk_m96_n64_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<96, 64, 4, 128>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_swiz_m128_n64_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    uint3 stgid = uint3(tgid.y, tgid.x, tgid.z);
    gemm_bf16_dir_sk_impl<128, 64, 4, 128>(A, B, P, p, stgid);
}
// Move 37 R6: Single-Pass B=96 & B=128 Direct & Split-K BF16 NAX Ladder (-38.6% at B=96, -18.1% at B=128!)
kernel void gemm_bf16_nax_m96_n64_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<96, 64, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_nax_m96_n128_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device void* C [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_nax_impl<96, 128, 4>(A, B, C, p, tgid);
}
kernel void gemm_bf16_dir_sk_m96_n128_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<96, 128, 4, 128>(A, B, P, p, tgid);
}
kernel void gemm_bf16_dir_sk_m128_n128_4sg(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device float* P [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_dir_sk_impl<128, 128, 4, 128>(A, B, P, p, tgid);
}
// Move 37 R4/R7: Single-Pass Fused gate_up + SiLU BF16 NAX (exact BF16 rounding, eliminates gu_buf_ + 52 silu_split dispatches!)
// B is packed [2*N, K] (gate=[0..N-1], up=[N..2*N-1]), Y is [M, N] BF16.
template <int TM, int TN_HALF, int NSG, bool SWIZ>
inline void gemm_bf16_gu_silu_nax_impl(
    device bfloat* A, device bfloat* B, device bfloat* Y,
    constant Bf16NaxParams& p, uint2 tgid
) {
    uint num_nx = (uint)((p.N + TN_HALF - 1) / TN_HALF);
    int32_t m0 = (int32_t)(SWIZ ? tgid.x : tgid.y) * TM;
    int32_t n0 = (int32_t)maybe_stripe(SWIZ ? tgid.y : tgid.x, num_nx, p.flags) * TN_HALF;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, 2 * p.N));
    constexpr auto desc = matmul2d_descriptor(TM, TN_HALF, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mA  = tA.slice(0, m0);
    auto mBg = tB.slice(0, n0);
    auto mBu = tB.slice(0, n0 + p.N);
    auto cG  = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBg), float>();
    auto cU  = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mBu), float>();
    op.run(mA, mBg, cG);
    op.run(mA, mBu, cU);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float gv = (float)(bfloat)cG[i];
                float uv = (float)(bfloat)cU[i];
                Y[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}

kernel void gemm_bf16_gu_silu_nax_m16_n64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_nax_impl<16, 64, 4, false>(A, B, Y, p, tgid);
}
kernel void gemm_bf16_gu_silu_nax_m32_n64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_nax_impl<32, 64, 4, false>(A, B, Y, p, tgid);
}
kernel void gemm_bf16_gu_silu_nax_m64_n64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_nax_impl<64, 64, 4, false>(A, B, Y, p, tgid);
}
kernel void gemm_bf16_gu_silu_nax_m96_n64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_nax_impl<96, 64, 4, false>(A, B, Y, p, tgid);
}
kernel void gemm_bf16_gu_silu_nax_m128_n64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_nax_impl<128, 64, 4, false>(A, B, Y, p, tgid);
}
kernel void gemm_bf16_gu_silu_nax_swiz_64x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_nax_impl<64, 64, 4, true>(A, B, Y, p, tgid);
}
kernel void gemm_bf16_gu_silu_nax_swiz_96x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_nax_impl<96, 64, 4, true>(A, B, Y, p, tgid);
}
// Move 37 R7: N-outer M-inner Swizzled 128x64 Fused gate_up + SiLU NAX (for c64 B=129..256 verify!)
kernel void gemm_bf16_gu_silu_nax_swiz_128x64(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_nax_impl<128, 64, 4, true>(A, B, Y, p, tgid);
}
// Move 37 R4: Full TN=128-wide Fused gate_up + SiLU Swizzled Prefill NAX (32x128 gate + 32x128 up = 64 regs/thread!)
kernel void gemm_bf16_gu_silu_nax_swiz_32x128(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device bfloat* Y [[buffer(2)]], constant Bf16NaxParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    gemm_bf16_gu_silu_nax_impl<32, 128, 4, true>(A, B, Y, p, tgid);
}


struct SkReduceParams {
    uint32_t M, N, split_k, flags;
    float out_mult, softcap;
};
kernel void gemm_bf16_sk_reduce(
    device const float* partials [[buffer(0)]],
    device void* out             [[buffer(1)]],
    constant SkReduceParams& p   [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]
) {
    uint64_t total = (uint64_t)p.M * (uint64_t)p.N;
    if ((uint64_t)tid >= total) return;
    float s = 0.0f;
    for (uint k = 0u; k < p.split_k; ++k) s += partials[(uint64_t)k * total + tid];
    if ((p.flags & 4u) != 0u) s = softcap_glimmer(s, p.out_mult, p.softcap);
    if ((p.flags & 1u) != 0u) ((device bfloat*)out)[tid] = (bfloat)s;
    else                      ((device float*)out)[tid]  = s;
}

kernel void gemm_sk_reduce_gu_silu(
    device const float* partials [[buffer(0)]],
    device bfloat* out           [[buffer(1)]],
    constant SkReduceParams& p   [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]
) {
    uint64_t total_out = (uint64_t)p.M * (uint64_t)p.N;
    if ((uint64_t)tid >= total_out) return;
    uint b = tid / p.N;
    uint c = tid - b * p.N;
    uint64_t stride2 = (uint64_t)p.M * (uint64_t)(2u * p.N);
    uint64_t g_off = (uint64_t)b * (2u * p.N) + c;
    uint64_t u_off = g_off + p.N;
    float sg = 0.0f, su = 0.0f;
    for (uint k = 0u; k < p.split_k; ++k) {
        sg += partials[(uint64_t)k * stride2 + g_off];
        su += partials[(uint64_t)k * stride2 + u_off];
    }
    out[tid] = (bfloat)(silu_f32((float)(bfloat)sg) * (float)(bfloat)su);
}

// ============================================================================
// 3. Glimmer Attention: QK-Norm + NeoX RoPE (SWA) / NoPE (Global) + Gated SDPA
// ============================================================================

struct GlimmerQkParams {
    uint32_t B, HQ, HK, HD;
    uint32_t pos_offset;
    uint32_t kv_cap;       // 4096 for SWA, max_ctx for Global
    uint32_t is_sliding;   // 1 = ring (pos & (kv_cap-1)), 0 = linear
    uint32_t use_rope;     // 1 = local SWA RoPE, 0 = global NoPE
    uint32_t slot_id;      // single slot index (ignored if batched != 0)
    uint32_t batched;      // 0 = single slot, 1 = per-row slot_ids[] & pos_arr[]
    float eps;             // 1e-5
    float qk_scale;        // 3.87
    float log2_base;       // log2(500000.0)
    uint32_t qkvg_stride;  // 8704
};

// Dispatch: grid = (ceil(B * (HQ + 2*HK) / 8), 1, 1), tg = (256, 1, 1) [8 SGs, 1 head/SG]
// Exact Q0.64 fixed-point fractional-turn RoPE step table for rope_theta=500000.0, HD=128.
// Eliminates FP32 phase drift (~5% at 1M) down to <= 2.4e-7 rad across pos = 0..1,048,576!
constant constexpr uint64_t GLIMMER_ROPE_STEP64[64] = {
    0x28be60db9391054aull, 0x2130c415f3514ea0ull, 0x1b099caaeb289198ull, 0x160676e367bd4de6ull,
    0x11f130b61c287931ull, 0x0e9db1244192bf71ull, 0x0be80bf811771acdull, 0x09b2fdcd660f744dull,
    0x07e6b006746579b8ull, 0x066fb75756cc8723ull, 0x053e420be239f5f2ull, 0x04456d2eb6e7c094ull,
    0x037ab95c63e892bbull, 0x02d5996384cc1f49ull, 0x024f15e9666a7dd8ull, 0x01e1822dbdce9a53ull,
    0x01883ec0e5870a91ull, 0x013f8796b76e6bcdull, 0x01044b5ace1553b2ull, 0x00d40a4eee9e63f7ull,
    0x00acbb4dc9a23f60ull, 0x008cb5ce9703fd40ull, 0x00729ffc19e62199ull, 0x005d601d9ec3f253ull,
    0x004c10b4617af38aull, 0x003df6ccff12560bull, 0x00327a1c62c4ef45ull, 0x00291e93003c9fd0ull,
    0x00217f20f7661d20ull, 0x001b49729b54b055ull, 0x00163a775043dd8full, 0x00121b8d3e0d1479ull,
    0x000ec0334892a2e2ull, 0x000c042869c904d7ull, 0x0009c9e4265a1659ull, 0x0007f9579830ea34ull,
    0x00067ee99a2a4482ull, 0x00054aa31ebf5cf6ull, 0x00044f82c3b784ceull, 0x000382f05cb3ebd0ull,
    0x0002dc4a879fd26full, 0x00025489774752c3ull, 0x0001e5f3056cb8ddull, 0x00018bdcd85245a8ull,
    0x00014279ffb3a5e5ull, 0x000106b1e9013616ull, 0x0000d5feef90d3d5ull, 0x0000ae531fa60343ull,
    0x00008e0206251efcull, 0x000073ae9d4e24cfull, 0x00005e3c934872faull, 0x00004cc44b793b37ull,
    0x00003e8919196a4cull, 0x000032f14983a85eull, 0x0000297fa84344b1ull, 0x000021ce36dc9ff6ull,
    0x00001b89df4317aeull, 0x0000166ef283c94full, 0x000012464dc9f35dull, 0x00000ee306e650b5ull,
    0x00000c20873a521dull, 0x000009e100905197ull, 0x0000080c2b350e40ull, 0x0000068e3fbde7a8ull,
};

inline float glimmer_rope_angle_f32(uint pos, uint fi) {
    uint64_t frac64 = (uint64_t)pos * GLIMMER_ROPE_STEP64[fi];
    return (float)(int)(uint)(frac64 >> 32) * 1.4629180792671596e-9f;
}

// Move 37 R7: Elastic Contiguous KV Pool indexing helper (0 extra buffers, 0 page tables!)
// - SWA layers (is_sliding != 0): [MAX_SLOTS(64), HK, SWA_CAP(4096), HD], swa_sid = sid_packed & 0xFF
// - Global layers (is_sliding == 0): [HK, global_kv_cap (up to 512*4096=2M), HD], gbase = (sid_packed >> 8) * 4096
inline uint64_t elastic_kv_base(uint sid_packed, uint kh, uint HK, uint kv_cap, uint is_sliding) {
    if (is_sliding != 0u) return ((uint64_t)(sid_packed & 0xFFu) * (uint64_t)HK + (uint64_t)kh) * (uint64_t)kv_cap;
    return (uint64_t)kh * (uint64_t)kv_cap + (uint64_t)(sid_packed >> 8) * 4096ull;
}

kernel void glimmer_qkvg_norm_rope_kv_write(
    device const bfloat* qkvg     [[buffer(0)]],
    device bfloat* q_out          [[buffer(1)]],
    device bfloat* k_cache        [[buffer(2)]], // [num_slots, HK, kv_cap, HD]
    device bfloat* v_cache        [[buffer(3)]], // [num_slots, HK, kv_cap, HD]
    device const uint32_t* slots  [[buffer(4)]], // optional [B]
    device const uint32_t* pos_a  [[buffer(5)]], // optional [B]
    constant GlimmerQkParams& p   [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK; // 36
    uint row = tgid * 8u + sg;
    if (row >= p.B * heads_per_tok) return;

    uint n = row / heads_per_tok;
    uint h = row - n * heads_per_tok;
    uint sid = (p.batched == 1u) ? slots[n] : p.slot_id;
    uint pos = (p.batched == 1u) ? pos_a[n] : (p.pos_offset + n);
    uint kslot = (p.is_sliding != 0u) ? (pos & (p.kv_cap - 1u)) : pos;

    device const bfloat* x = qkvg + (uint64_t)n * p.qkvg_stride + (uint64_t)h * 128ull;

    // V head: direct store to v_cache
    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        uint64_t voff = (elastic_kv_base(sid, vh, p.HK, p.kv_cap, p.is_sliding) + (uint64_t)kslot) * 128ull;
        v_cache[voff + lane]        = x[lane];
        v_cache[voff + lane + 32u]  = x[lane + 32u];
        v_cache[voff + lane + 64u]  = x[lane + 64u];
        v_cache[voff + lane + 96u]  = x[lane + 96u];
        return;
    }

    // Q or K head: scaleless FP32 RMSNorm (eps=1e-5); Q scaled by qk_scale (3.87)
    float v0 = (float)x[lane];
    float v1 = (float)x[lane + 32u];
    float v2 = (float)x[lane + 64u];
    float v3 = (float)x[lane + 96u];
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float rstd = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    // Match mlx_lm: mx.fast.rms_norm(q, None, eps) * qk_scale_factor (BF16 cast after rms_norm)
    float y0 = (float)(bfloat)(v0 * rstd);
    float y1 = (float)(bfloat)(v1 * rstd);
    float y2 = (float)(bfloat)(v2 * rstd);
    float y3 = (float)(bfloat)(v3 * rstd);
    if (h < p.HQ) {
        y0 = (float)(bfloat)(y0 * p.qk_scale);
        y1 = (float)(bfloat)(y1 * p.qk_scale);
        y2 = (float)(bfloat)(y2 * p.qk_scale);
        y3 = (float)(bfloat)(y3 * p.qk_scale);
    }

    // NeoX split-half RoPE: (d, d+64) for d in [0, 64)
    if (p.use_rope != 0u) {
        float ang0 = glimmer_rope_angle_f32(pos, lane);
        float ang1 = glimmer_rope_angle_f32(pos, lane + 32u);
        float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
        float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
        float r0 = y0 * c0 - y2 * s0;
        float r2 = y2 * c0 + y0 * s0;
        float r1 = y1 * c1 - y3 * s1;
        float r3 = y3 * c1 + y1 * s1;
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    if (h < p.HQ) {
        // batched == 2u: direct head-major [HQ, B, 128]
        // batched == 3u: Move 37 GQA-16 grouped [HK=2, B, 16, 128] (16x less K/V traffic in FlashPrefill!)
        uint64_t qoff = (p.batched == 3u)
            ? ((((uint64_t)(h >> 4) * p.B + n) * 16ull + (uint64_t)(h & 15u)) * 128ull)
            : ((p.batched == 2u)
                ? (((uint64_t)h * p.B + n) * 128ull)
                : (((uint64_t)n * p.HQ + h) * 128ull));
        q_out[qoff + lane]        = (bfloat)y0;
        q_out[qoff + lane + 32u]  = (bfloat)y1;
        q_out[qoff + lane + 64u]  = (bfloat)y2;
        q_out[qoff + lane + 96u]  = (bfloat)y3;
    } else {
        uint kh = h - p.HQ;
        uint64_t koff = (elastic_kv_base(sid, kh, p.HK, p.kv_cap, p.is_sliding) + (uint64_t)kslot) * 128ull;
        k_cache[koff + lane]        = (bfloat)y0;
        k_cache[koff + lane + 32u]  = (bfloat)y1;
        k_cache[koff + lane + 64u]  = (bfloat)y2;
        k_cache[koff + lane + 96u]  = (bfloat)y3;
    }
}

struct GlimmerDecodeAttnParams {
    uint32_t B, HQ, HK;
    uint32_t pos_offset;
    uint32_t window_size;  // 2048
    uint32_t kv_cap;       // 4096 for SWA, max_ctx for Global
    uint32_t is_sliding;
    uint32_t slot_id;
    uint32_t batched;      // 0 = single slot, 1 = per-row slot_ids[] & pos_arr[]
    uint32_t qkvg_stride;  // 8704
    uint32_t gate_col_off; // 4608
    float attn_scale;      // 1 / sqrt(128)
};

// High-speed GQA Decode / Spec-Verify SDPA + Fused * sigmoid(gate)
// Dispatch: grid = (HQ=32, B, 1), tg = (256, 1, 1) [8 SGs split KV length in parallel!]
kernel void glimmer_gqa_decode_sdpa_gate(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device const bfloat* qkvg     [[buffer(3)]], // gate read in-place at gate_col_off
    device bfloat* out            [[buffer(4)]], // [B, HQ*128]
    device const uint32_t* slots  [[buffer(5)]],
    device const uint32_t* pos_a  [[buffer(6)]],
    constant GlimmerDecodeAttnParams& p [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    if (qh >= p.HQ || b >= p.B) return;

    uint gqa = p.HQ / p.HK; // 16
    uint kh  = qh / gqa;
    uint sid = (p.batched != 0u) ? slots[b] : p.slot_id;
    uint q_pos = (p.batched != 0u) ? pos_a[b] : (p.pos_offset + b);
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end = q_pos + 1u;
    uint total_k = p_end - p_start;

    uint64_t qoff = ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 q4 = float4(((device const bfloat4*)(Q + qoff))[lane]) * (p.attn_scale * 1.4426950408889634f);

    uint64_t kv_base = elastic_kv_base(sid, kh, p.HK, p.kv_cap, p.is_sliding);
    uint k_per = (total_k + 7u) >> 3;
    uint k_lo = p_start + sg * k_per;
    uint k_hi = min(p_end, k_lo + k_per);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 o4 = float4(0.0f);

    for (uint kp = k_lo; kp < k_hi; ++kp) {
        uint kslot = (p.is_sliding != 0u) ? (kp & (p.kv_cap - 1u)) : kp;
        uint64_t off = (kv_base + kslot) * 128ull;
        float4 k4 = float4(((device const bfloat4*)(k_cache + off))[lane]);
        float4 v4 = float4(((device const bfloat4*)(v_cache + off))[lane]);
        float dotv = simd_sum(dot(q4, k4));
        float m_new = max(m_i, dotv);
        float alpha = (l_i > 0.0f) ? metal::fast::exp2(m_i - m_new) : 0.0f;
        float pw = metal::fast::exp2(dotv - m_new);
        l_i = l_i * alpha + pw;
        o4 = fma(float4(pw), v4, o4 * alpha);
        m_i = m_new;
    }

    threadgroup float4 sm_o[8][32];
    threadgroup float2 sm_ml[8];
    sm_o[sg][lane] = o4;
    if (lane == 0u) sm_ml[sg] = float2(m_i, l_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_ml[s].y > 0.0f) m_max = max(m_max, sm_ml[s].x);
        }
        float l_sum = 0.0f;
        float4 fo = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            float2 ml = sm_ml[s];
            if (ml.y > 0.0f) {
                float w = metal::fast::exp2(ml.x - m_max);
                l_sum += ml.y * w;
                fo = fma(float4(w), sm_o[s][lane], fo);
            }
        }
        float finv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint64_t goff = (uint64_t)b * p.qkvg_stride + p.gate_col_off + (uint64_t)qh * 128ull;
        float4 gv = float4(((device const bfloat4*)(qkvg + goff))[lane]);
        float4 g4 = float4(sigmoid_f32(gv.x), sigmoid_f32(gv.y), sigmoid_f32(gv.z), sigmoid_f32(gv.w));
        ((device bfloat4*)(out + qoff))[lane] = bfloat4(float4(bfloat4(fo * finv)) * g4);
    }
}


// Head-major Q pack for NAX FlashPrefill: Q [B, HQ, 128] -> Q_hm [HQ, B, 128]
struct QPackParams { uint32_t B, HQ; };
kernel void glimmer_pack_q_hm(
    device const bfloat* q_in [[buffer(0)]],
    device bfloat* q_hm       [[buffer(1)]],
    constant QPackParams& p   [[buffer(2)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.HQ || b >= p.B) return;
    if (tid < 32u) {
        ((device bfloat4*)(q_hm + ((uint64_t)h * p.B + b) * 128ull))[tid] =
            ((device const bfloat4*)(q_in + ((uint64_t)b * p.HQ + h) * 128ull))[tid];
    }
}

// NAX FlashPrefill Attention (HD=128, BQ=32, BK=64, 4 SGs = 128t, 12.4 KB TG mem) + Fused * sigmoid(gate)
// Supports BOTH Global NoPE (linear KV) AND Local SWA (power-of-2 ring KV cap=4096, win=2048)!
// Because k0 steps by 64 and SWA_CAP=4096 is a multiple of 64, every 64-row KV tile is contiguous!
// Dispatch: grid = (HQ=32, ceil(B/32), 1), tg = (128, 1, 1)
kernel void glimmer_gqa_prefill_nax_gate(
    device bfloat* q_hm           [[buffer(0)]], // [HQ, B, 128]
    device bfloat* k_cache        [[buffer(1)]], // [num_slots, HK, kv_cap, 128]
    device bfloat* v_cache        [[buffer(2)]], // [num_slots, HK, kv_cap, 128]
    device const bfloat* qkvg     [[buffer(3)]], // [B, 8704] gate at gate_col_off
    device bfloat* out            [[buffer(4)]], // [B, HQ, 128]
    constant GlimmerDecodeAttnParams& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    if (h >= p.HQ || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.HQ / p.HK);

    threadgroup float  smS[32][64]; // 8 KB
    threadgroup bfloat smP[32][64]; // 4 KB
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.pos_offset + qb0 + q_cnt;
    uint kv_start_raw = (p.is_sliding != 0u && p.pos_offset + qb0 + 1u > p.window_size)
                        ? (p.pos_offset + qb0 + 1u - p.window_size) : 0u;
    uint k_begin = kv_start_raw & ~63u;

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 128ull;
    uint64_t kv_base_pf = elastic_kv_base(p.slot_id, kvh, p.HK, p.kv_cap, p.is_sliding) * 128ull;
    device bfloat* k_base = k_cache + kv_base_pf;
    device bfloat* v_base = v_cache + kv_base_pf;

    int32_t kv_rows = (p.is_sliding != 0u) ? (int32_t)p.kv_cap : (int32_t)kv_end;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(128, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(128, kv_rows));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, kv_rows));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 128, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    const float sc_log2 = p.attn_scale * 1.4426950408889634f;
    for (uint k0 = k_begin; k0 < kv_end; k0 += 64u) {
        uint k_cnt = min(64u, kv_end - k0);
        int32_t k_phys = (p.is_sliding != 0u) ? (int32_t)(k0 & (p.kv_cap - 1u)) : (int32_t)k0;
        auto mK = tK.slice(0, k_phys);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.pos_offset + qb0 + rr;
            uint win_lo = (p.is_sliding != 0u && qpos + 1u > p.window_size) ? (qpos + 1u - p.window_size) : 0u;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos) && (k0 + c0 >= win_lo);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos) && (k0 + c1 >= win_lo);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sm_alpha[(uint)idx[1]];
            }
        }
        auto mV = tV.slice(0, k_phys);
        opPV.run(tP, mV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t o_off = ((uint64_t)(qb0 + rr) * p.HQ + h) * 128ull + col;
                uint64_t g_off = (uint64_t)(qb0 + rr) * p.qkvg_stride + p.gate_col_off + (uint64_t)h * 128ull + col;
                float av = (float)(bfloat)(cO[i] * inv_l);
                out[o_off] = (bfloat)(av * sigmoid_f32((float)qkvg[g_off]));
            }
        }
    }
}

// NAX FlashPrefill Attention BK=128 (HD=128, BQ=32, BK=128, 4 SGs = 128t, 24.4 KB TG mem) + Fused * sigmoid(gate)
// Dispatch: grid = (ceil(B/32), HQ=32, 1) -> adjacent Q heads in same GQA 16:1 group share K/V in L2/SLC!
kernel void glimmer_gqa_prefill_nax_gate_bk128(
    device bfloat* q_hm           [[buffer(0)]], // [HQ, B, 128]
    device bfloat* k_cache        [[buffer(1)]], // [num_slots, HK, kv_cap, 128]
    device bfloat* v_cache        [[buffer(2)]], // [num_slots, HK, kv_cap, 128]
    device const bfloat* qkvg     [[buffer(3)]], // [B, 8704] gate at gate_col_off
    device bfloat* out            [[buffer(4)]], // [B, HQ, 128]
    constant GlimmerDecodeAttnParams& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint n_qb = (p.B + 31u) >> 5;
    uint qb0 = (n_qb - 1u - tgid.x) * 32u; // tail-first scheduling: longest causal spans launch first
    uint h   = tgid.y;
    if (h >= p.HQ || tgid.x >= n_qb || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.HQ / p.HK);

    threadgroup float  smS[32][128]; // 16 KB
    threadgroup bfloat smP[32][128]; // 8 KB
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.pos_offset + qb0 + q_cnt;
    uint kv_start_raw = (p.is_sliding != 0u && p.pos_offset + qb0 + 1u > p.window_size)
                        ? (p.pos_offset + qb0 + 1u - p.window_size) : 0u;
    uint k_begin = kv_start_raw & ~127u;
    uint win_lo_max = (p.is_sliding != 0u && kv_end > p.window_size) ? (kv_end - p.window_size) : 0u;

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 128ull;
    uint64_t kv_base_pf = elastic_kv_base(p.slot_id, kvh, p.HK, p.kv_cap, p.is_sliding) * 128ull;
    device bfloat* k_base = k_cache + kv_base_pf;
    device bfloat* v_base = v_cache + kv_base_pf;

    int32_t kv_rows = (p.is_sliding != 0u) ? (int32_t)p.kv_cap : (int32_t)kv_end;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(128, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(128, kv_rows));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, kv_rows));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 128, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    const float sc_log2 = p.attn_scale * 1.4426950408889634f;
    for (uint k0 = k_begin; k0 < kv_end; k0 += 128u) {
        uint k_cnt = min(128u, kv_end - k0);
        int32_t k_phys = (p.is_sliding != 0u) ? (int32_t)(k0 & (p.kv_cap - 1u)) : (int32_t)k0;
        auto mK = tK.slice(0, k_phys);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_valid = (k_cnt == 128u) && (k0 + 127u <= p.pos_offset + qb0) && (k0 >= win_lo_max);
        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            float s0, s1, s2, s3;
            bool v0, v1, v2, v3;
            if (full_valid && rr < q_cnt) {
                v0 = v1 = v2 = v3 = true;
                s0 = smS[rr][c0]; s1 = smS[rr][c1]; s2 = smS[rr][c2]; s3 = smS[rr][c3];
            } else {
                uint qpos = p.pos_offset + qb0 + rr;
                uint win_lo = (p.is_sliding != 0u && qpos + 1u > p.window_size) ? (qpos + 1u - p.window_size) : 0u;
                v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos) && (k0 + c0 >= win_lo);
                v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos) && (k0 + c1 >= win_lo);
                v2 = (rr < q_cnt) && (c2 < k_cnt) && (k0 + c2 <= qpos) && (k0 + c2 >= win_lo);
                v3 = (rr < q_cnt) && (c3 < k_cnt) && (k0 + c3 <= qpos) && (k0 + c3 >= win_lo);
                s0 = v0 ? smS[rr][c0] : -INFINITY;
                s1 = v1 ? smS[rr][c1] : -INFINITY;
                s2 = v2 ? smS[rr][c2] : -INFINITY;
                s3 = v3 ? smS[rr][c3] : -INFINITY;
            }
            float rm = simd_max(max(max(s0, s1), max(s2, s3)));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : ((mo == mn) ? 1.0f : metal::fast::exp2(mo - mn));
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
            float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
            float ps = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            smP[rr][c2] = (bfloat)p2; smP[rr][c3] = (bfloat)p3;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > k_begin) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    if (a != 1.0f) cO[i] *= a;
                }
            }
        }
        auto mV = tV.slice(0, k_phys);
        opPV.run(tP, mV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t o_off = ((uint64_t)(qb0 + rr) * p.HQ + h) * 128ull + col;
                uint64_t g_off = (uint64_t)(qb0 + rr) * p.qkvg_stride + p.gate_col_off + (uint64_t)h * 128ull + col;
                float av = (float)(bfloat)(cO[i] * inv_l);
                out[o_off] = (bfloat)(av * sigmoid_f32((float)qkvg[g_off]));
            }
        }
    }
}

// Move 37 R4: 4-SG BQ=32 BK=128 2-Barrier fast::exp2 NAX FlashPrefill + Fused * sigmoid(gate)
// Keeps 4-SG (2 TGs/core on HD=128!), eliminates 3rd barrier, skips alpha==1.0f, fast-paths interior full-valid tiles!
// Dispatch: grid = (ceil(B/32), HQ=32, 1), TG = (128 = 4 SGs), 24.4 KB TG mem
kernel void glimmer_gqa_prefill_nax_gate_bk128_2b(
    device bfloat* q_hm           [[buffer(0)]], // [HQ, B, 128]
    device bfloat* k_cache        [[buffer(1)]], // [num_slots, HK, kv_cap, 128]
    device bfloat* v_cache        [[buffer(2)]], // [num_slots, HK, kv_cap, 128]
    device const bfloat* qkvg     [[buffer(3)]], // [B, 8704] gate at gate_col_off
    device bfloat* out            [[buffer(4)]], // [B, HQ, 128]
    constant GlimmerDecodeAttnParams& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qb0 = tgid.x * 32u;
    uint h   = tgid.y;
    if (h >= p.HQ || qb0 >= p.B) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.HQ / p.HK);

    threadgroup float  smS[32][128]; // 16 KB
    threadgroup bfloat smP[32][128]; //  8 KB -> 24.4 KB total
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.pos_offset + qb0 + q_cnt;
    uint kv_start_raw = (p.is_sliding != 0u && p.pos_offset + qb0 + 1u > p.window_size)
                        ? (p.pos_offset + qb0 + 1u - p.window_size) : 0u;
    uint k_begin = kv_start_raw & ~127u;
    uint win_lo_max = (p.is_sliding != 0u && kv_end > p.window_size) ? (kv_end - p.window_size) : 0u;

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 128ull;
    uint64_t kv_base_pf = elastic_kv_base(p.slot_id, kvh, p.HK, p.kv_cap, p.is_sliding) * 128ull;
    device bfloat* k_base = k_cache + kv_base_pf;
    device bfloat* v_base = v_cache + kv_base_pf;

    int32_t kv_rows = (p.is_sliding != 0u) ? (int32_t)p.kv_cap : (int32_t)kv_end;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(128, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(128, kv_rows));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, kv_rows));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 128, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    const float sc_log2 = p.attn_scale * 1.4426950408889634f;
    for (uint k0 = k_begin; k0 < kv_end; k0 += 128u) {
        uint k_cnt = min(128u, kv_end - k0);
        int32_t k_phys = (p.is_sliding != 0u) ? (int32_t)(k0 & (p.kv_cap - 1u)) : (int32_t)k0;
        bool full_valid = (k_cnt == 128u) && (k0 + 127u <= p.pos_offset + qb0) && (k0 >= win_lo_max);

        auto mK = tK.slice(0, k_phys);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            float s0, s1, s2, s3;
            bool v0, v1, v2, v3;
            if (full_valid && rr < q_cnt) {
                v0 = v1 = v2 = v3 = true;
                s0 = smS[rr][c0]; s1 = smS[rr][c1]; s2 = smS[rr][c2]; s3 = smS[rr][c3];
            } else {
                uint qpos = p.pos_offset + qb0 + rr;
                uint win_lo = (p.is_sliding != 0u && qpos + 1u > p.window_size) ? (qpos + 1u - p.window_size) : 0u;
                v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos) && (k0 + c0 >= win_lo);
                v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos) && (k0 + c1 >= win_lo);
                v2 = (rr < q_cnt) && (c2 < k_cnt) && (k0 + c2 <= qpos) && (k0 + c2 >= win_lo);
                v3 = (rr < q_cnt) && (c3 < k_cnt) && (k0 + c3 <= qpos) && (k0 + c3 >= win_lo);
                s0 = v0 ? smS[rr][c0] : -INFINITY;
                s1 = v1 ? smS[rr][c1] : -INFINITY;
                s2 = v2 ? smS[rr][c2] : -INFINITY;
                s3 = v3 ? smS[rr][c3] : -INFINITY;
            }
            float rm = simd_max(max(max(s0, s1), max(s2, s3)));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : ((mo == mn) ? 1.0f : metal::fast::exp2(mo - mn));
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
            float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
            float ps = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            smP[rr][c2] = (bfloat)p2; smP[rr][c3] = (bfloat)p3;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                if (a != 1.0f) cO[i] *= a;
            }
        }
        auto mV = tV.slice(0, k_phys);
        opPV.run(tP, mV, cO);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t o_off = ((uint64_t)(qb0 + rr) * p.HQ + h) * 128ull + col;
                uint64_t g_off = (uint64_t)(qb0 + rr) * p.qkvg_stride + p.gate_col_off + (uint64_t)h * 128ull + col;
                float av = (float)(bfloat)(cO[i] * inv_l);
                out[o_off] = (bfloat)(av * sigmoid_f32((float)qkvg[g_off]));
            }
        }
    }
}

// Move 37 R4: GQA-16 Grouped 4-SG 2-Barrier BK=128 NAX FlashPrefill (2 tokens x 16 Q-heads = 32 rows -> 16x LESS K/V TRAFFIC!)
// Zero wasted NAX rows (16 divides HQ=32 evenly!), reverse tail-first scheduling eliminates wave-tail straggler!
// Dispatch: grid = (ceil(B/2), HK=2, 1), TG = (128 = 4 SGs), 24.4 KB TG mem
kernel void glimmer_gqa_prefill_nax_gate_gqa16_bk128(
    device bfloat* q_gqa          [[buffer(0)]], // [HK=2, B, 16, 128] (batched == 3u)
    device bfloat* k_cache        [[buffer(1)]], // [num_slots, HK, kv_cap, 128]
    device bfloat* v_cache        [[buffer(2)]], // [num_slots, HK, kv_cap, 128]
    device const bfloat* qkvg     [[buffer(3)]], // [B, 8704] gate at gate_col_off
    device bfloat* out            [[buffer(4)]], // [B, HQ, 128]
    constant GlimmerDecodeAttnParams& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint n_qb = (p.B + 1u) >> 1;
    uint hkv  = tgid.y;
    if (hkv >= p.HK || tgid.x >= n_qb) return;
    // Reverse tail-first scheduling: longest causal spans launch first -> zero wave-tail stall!
    uint qb_idx = n_qb - 1u - tgid.x;
    uint r0 = qb_idx * 2u;
    uint rc = min(2u, p.B - r0);
    uint q_rows = rc * 16u;

    threadgroup float  smS[32][128]; // 16 KB
    threadgroup bfloat smP[32][128]; //  8 KB -> 24.4 KB total
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.pos_offset + r0 + rc;
    uint kv_start_raw = (p.is_sliding != 0u && p.pos_offset + r0 + 1u > p.window_size)
                        ? (p.pos_offset + r0 + 1u - p.window_size) : 0u;
    uint k_begin = kv_start_raw & ~127u;
    uint win_lo_max = (p.is_sliding != 0u && kv_end > p.window_size) ? (kv_end - p.window_size) : 0u;

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 16ull * 128ull;
    uint64_t kv_base_pf = elastic_kv_base(p.slot_id, hkv, p.HK, p.kv_cap, p.is_sliding) * 128ull;
    device bfloat* k_base = k_cache + kv_base_pf;
    device bfloat* v_base = v_cache + kv_base_pf;

    int32_t kv_rows = (p.is_sliding != 0u) ? (int32_t)p.kv_cap : (int32_t)kv_end;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(128, (int32_t)q_rows));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(128, kv_rows));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, kv_rows));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 128, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, 0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    const float sc_log2 = p.attn_scale * 1.4426950408889634f;
    for (uint k0 = k_begin; k0 < kv_end; k0 += 128u) {
        uint k_cnt = min(128u, kv_end - k0);
        int32_t k_phys = (p.is_sliding != 0u) ? (int32_t)(k0 & (p.kv_cap - 1u)) : (int32_t)k0;
        bool full_valid = (k_cnt == 128u) && (k0 + 127u <= p.pos_offset + r0) && (k0 >= win_lo_max);

        auto mK = tK.slice(0, k_phys);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint c0 = lane, c1 = lane + 32u, c2 = lane + 64u, c3 = lane + 96u;
            float s0, s1, s2, s3;
            bool v0, v1, v2, v3;
            if (full_valid && rr < q_rows) {
                v0 = v1 = v2 = v3 = true;
                s0 = smS[rr][c0]; s1 = smS[rr][c1]; s2 = smS[rr][c2]; s3 = smS[rr][c3];
            } else {
                uint qpos = p.pos_offset + r0 + (rr >> 4);
                uint win_lo = (p.is_sliding != 0u && qpos + 1u > p.window_size) ? (qpos + 1u - p.window_size) : 0u;
                v0 = (rr < q_rows) && (c0 < k_cnt) && (k0 + c0 <= qpos) && (k0 + c0 >= win_lo);
                v1 = (rr < q_rows) && (c1 < k_cnt) && (k0 + c1 <= qpos) && (k0 + c1 >= win_lo);
                v2 = (rr < q_rows) && (c2 < k_cnt) && (k0 + c2 <= qpos) && (k0 + c2 >= win_lo);
                v3 = (rr < q_rows) && (c3 < k_cnt) && (k0 + c3 <= qpos) && (k0 + c3 >= win_lo);
                s0 = v0 ? smS[rr][c0] : -INFINITY;
                s1 = v1 ? smS[rr][c1] : -INFINITY;
                s2 = v2 ? smS[rr][c2] : -INFINITY;
                s3 = v3 ? smS[rr][c3] : -INFINITY;
            }
            float rm = simd_max(max(max(s0, s1), max(s2, s3)));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : ((mo == mn) ? 1.0f : metal::fast::exp2(mo - mn));
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
            float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
            float ps = simd_sum((p0 + p1) + (p2 + p3));
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            smP[rr][c2] = (bfloat)p2; smP[rr][c3] = (bfloat)p3;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                float a = sm_alpha[(uint)idx[1]];
                if (a != 1.0f) cO[i] *= a;
            }
        }
        auto mV = tV.slice(0, k_phys);
        opPV.run(tP, mV, cO);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_rows && col < 128u) {
                uint tok_g = r0 + (rr >> 4);
                uint h = hkv * 16u + (rr & 15u);
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t o_off = ((uint64_t)tok_g * p.HQ + h) * 128ull + col;
                uint64_t g_off = (uint64_t)tok_g * p.qkvg_stride + p.gate_col_off + (uint64_t)h * 128ull + col;
                float av = (float)(bfloat)(cO[i] * inv_l);
                out[o_off] = (bfloat)(av * sigmoid_f32((float)qkvg[g_off]));
            }
        }
    }
}

// ============================================================================
// 4. GPU Parallel Argmax (Two-Stage, Exact)
// ============================================================================

struct ArgmaxParams { uint32_t B, V, chunks; };

inline void merge_top2(thread float& bv, thread int32_t& bi, thread float& sv, float v, int32_t i, float v2) {
    if (v > bv) {
        sv = max(bv, v2);
        bv = v;
        bi = i;
    } else if (v > sv) {
        sv = v;
    }
}

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_val     [[buffer(1)]],
    device int32_t* part_idx   [[buffer(2)]],
    device float* part_val2    [[buffer(3)]],
    constant ArgmaxParams& p   [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float best_v = -INFINITY, sec_v = -INFINITY;
    int32_t best_i = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > best_v) { sec_v = best_v; best_v = v; best_i = (int32_t)i; }
        else if (v > sec_v) { sec_v = v; }
    }
    threadgroup float sv[8], sv2[8];
    threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = sec_v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        sec_v  = (lane < 8u) ? sv2[lane] : -INFINITY;
        for (uint off = 4u; off > 0u; off >>= 1) {
            merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
        }
        if (lane == 0u) {
            uint64_t idx = (uint64_t)b * p.chunks + chunk;
            part_val[idx] = best_v; part_idx[idx] = best_i; part_val2[idx] = sec_v;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* part_val   [[buffer(0)]],
    device const int32_t* part_idx [[buffer(1)]],
    device const float* part_val2  [[buffer(2)]],
    device int32_t* out_tok        [[buffer(3)]],
    device float* out_margin       [[buffer(4)]],
    constant ArgmaxParams& p       [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* pv = part_val + (uint64_t)b * p.chunks;
    device const int32_t* pi = part_idx + (uint64_t)b * p.chunks;
    device const float* pv2 = part_val2 + (uint64_t)b * p.chunks;
    float best_v = -INFINITY, sec_v = -INFINITY;
    int32_t best_i = 0;
    for (uint i = tid; i < p.chunks; i += 256u) merge_top2(best_v, best_i, sec_v, pv[i], pi[i], pv2[i]);
    threadgroup float sv[8], sv2[8];
    threadgroup int32_t si[8];
    for (uint off = 16u; off > 0u; off >>= 1) {
        merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
    }
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sv2[sg] = sec_v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -INFINITY;
        best_i = (lane < 8u) ? si[lane] : 0;
        sec_v  = (lane < 8u) ? sv2[lane] : -INFINITY;
        for (uint off = 4u; off > 0u; off >>= 1) {
            merge_top2(best_v, best_i, sec_v, simd_shuffle_down(best_v, off), simd_shuffle_down(best_i, off), simd_shuffle_down(sec_v, off));
        }
        if (lane == 0u) { out_tok[b] = best_i; out_margin[b] = best_v - sec_v; }
    }
}

// ============================================================================
// 5. DFlash-2 Companion Assistant Kernels (BF16 + Q4_0, block_size=16!)
// ============================================================================

struct Q4Params { uint32_t M, N, K, flags, split_k; };

// Move 37 R6: Magic-FP16 FMA unpack + bank-free padded smB[32 * 136] (-21.9% on 5L GU, -3.4% lm_q4!)
inline bfloat4 q4_lo_bf4_magic(uint word, half sc_h, half bias_h) {
    ushort4 u = ushort4(word & 0x0Fu, (word >> 8) & 0x0Fu, (word >> 16) & 0x0Fu, (word >> 24) & 0x0Fu) | ushort4(0x6400u);
    return bfloat4(fma(as_type<half4>(u), sc_h, bias_h));
}
inline bfloat4 q4_hi_bf4_magic(uint word, half sc_h, half bias_h) {
    ushort4 u = ushort4((word >> 4) & 0x0Fu, (word >> 12) & 0x0Fu, (word >> 20) & 0x0Fu, (word >> 28) & 0x0Fu) | ushort4(0x6400u);
    return bfloat4(fma(as_type<half4>(u), sc_h, bias_h));
}

template <int BM>
inline void gemm_q4_bn32_bk128_impl(
    device bfloat* A, device const uchar* W, device const half* S, device void* C,
    constant Q4Params& p, threadgroup bfloat* smB, uint2 tgid, uint tid
) {
    uint num_nx = (p.N + 31u) >> 5;
    int32_t n0 = (int32_t)(((p.flags & 8u) != 0u && p.N <= 32768u) ? stripe_tile_id(tgid.x, num_nx) : tgid.x) * 32;
    int32_t m0 = (int32_t)tgid.y * BM;
    if (n0 >= (int32_t)p.N || m0 >= (int32_t)p.M) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 136, 32>, tensor_inline>(smB, extents<int32_t, 136, 32>());
    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA_init = tA.slice(0, m0);
    auto mB_init = tB.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA_init), decltype(mB_init), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint r_b = tid >> 2;   // 0..31
    uint g_b = tid & 3u;   // 0..3 (4 groups of 32 = 128)
    uint gr_b = (uint)n0 + r_b;
    bool valid_b = (gr_b < p.N);
    uint Kg = p.K >> 5;
    uint K16 = p.K >> 5;   // uint4 stride in W (16 bytes = 32 weights!)
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smB + r_b * 136u + g_b * 32u);
    device const uint4* w_row = ((device const uint4*)W) + (uint64_t)gr_b * K16;
    device const half*  s_row = S + (uint64_t)gr_b * Kg;

    // Software-pipelined prefetch: overlap DRAM load of next K-tile with NAX MMA of current tile!
    bool ok0 = valid_b && (g_b < Kg);
    half  sc_cur  = ok0 ? s_row[g_b] : half(0.0h);
    uint4 raw_cur = ok0 ? w_row[g_b] : uint4(0);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        half bias_cur = half(-1032.0h) * sc_cur;
        dst[0] = q4_lo_bf4_magic(raw_cur.x, sc_cur, bias_cur);
        dst[1] = q4_lo_bf4_magic(raw_cur.y, sc_cur, bias_cur);
        dst[2] = q4_lo_bf4_magic(raw_cur.z, sc_cur, bias_cur);
        dst[3] = q4_lo_bf4_magic(raw_cur.w, sc_cur, bias_cur);
        dst[4] = q4_hi_bf4_magic(raw_cur.x, sc_cur, bias_cur);
        dst[5] = q4_hi_bf4_magic(raw_cur.y, sc_cur, bias_cur);
        dst[6] = q4_hi_bf4_magic(raw_cur.z, sc_cur, bias_cur);
        dst[7] = q4_hi_bf4_magic(raw_cur.w, sc_cur, bias_cur);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g_nxt = ((k0 + 128u) >> 5) + g_b;
        bool ok_nxt = valid_b && (k0 + 128u < p.K) && (g_nxt < Kg);
        half  sc_nxt  = ok_nxt ? s_row[g_nxt] : half(0.0h);
        uint4 raw_nxt = ok_nxt ? w_row[g_nxt] : uint4(0);

        auto mA0 = tA.slice((int32_t)k0, m0); auto mB0 = tB.slice(0, 0); op.run(mA0, mB0, cT);
        if (k0 + 64u < p.K) { auto mA1 = tA.slice((int32_t)(k0 + 64u), m0); auto mB1 = tB.slice(64, 0); op.run(mA1, mB1, cT); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sc_cur = sc_nxt;
        raw_cur = raw_nxt;
    }
    bool is_bf = (p.flags & 1u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.N) {
                uint64_t off = (uint64_t)row * p.N + (uint64_t)col;
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)cT[i];
                else       ((device float*)C)[off]  = cT[i];
            }
        }
    }
}

template <int BM>
inline void gemm_q4_bn32_bk128_sk_impl(
    device bfloat* A, device const uchar* W, device const half* S, device float* partials,
    constant Q4Params& p, threadgroup bfloat* smB, uint3 tgid, uint tid
) {
    uint num_nx = (p.N + 31u) >> 5;
    int32_t n0 = (int32_t)(((p.flags & 8u) != 0u && p.N <= 32768u) ? stripe_tile_id(tgid.x, num_nx) : tgid.x) * 32;
    int32_t m0 = (int32_t)tgid.y * BM;
    uint sk = tgid.z;
    if (n0 >= (int32_t)p.N || m0 >= (int32_t)p.M || sk >= p.split_k) return;

    uint k_per = (((p.K + p.split_k - 1u) / p.split_k) + 127u) & ~127u;
    uint k_start = sk * k_per;
    uint k_end = min(p.K, k_start + k_per);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 136, 32>, tensor_inline>(smB, extents<int32_t, 136, 32>());
    constexpr auto desc = matmul2d_descriptor(BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tB.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    uint r_b = tid >> 2, g_b = tid & 3u;
    uint gr_b = (uint)n0 + r_b;
    bool valid_b = (gr_b < p.N);
    uint Kg = p.K >> 5, K16 = p.K >> 5;
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smB + r_b * 136u + g_b * 32u);
    device const uint4* w_row = ((device const uint4*)W) + (uint64_t)gr_b * K16;
    device const half*  s_row = S + (uint64_t)gr_b * Kg;

    uint g0 = (k_start >> 5) + g_b;
    bool ok0 = valid_b && (k_start < k_end) && (g0 < Kg) && ((g0 << 5) < k_end);
    half  sc_cur  = ok0 ? s_row[g0] : half(0.0h);
    uint4 raw_cur = ok0 ? w_row[g0] : uint4(0);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        half bias_cur = half(-1032.0h) * sc_cur;
        dst[0] = q4_lo_bf4_magic(raw_cur.x, sc_cur, bias_cur); dst[1] = q4_lo_bf4_magic(raw_cur.y, sc_cur, bias_cur);
        dst[2] = q4_lo_bf4_magic(raw_cur.z, sc_cur, bias_cur); dst[3] = q4_lo_bf4_magic(raw_cur.w, sc_cur, bias_cur);
        dst[4] = q4_hi_bf4_magic(raw_cur.x, sc_cur, bias_cur); dst[5] = q4_hi_bf4_magic(raw_cur.y, sc_cur, bias_cur);
        dst[6] = q4_hi_bf4_magic(raw_cur.z, sc_cur, bias_cur); dst[7] = q4_hi_bf4_magic(raw_cur.w, sc_cur, bias_cur);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint g_nxt = ((k0 + 128u) >> 5) + g_b;
        bool ok_nxt = valid_b && (k0 + 128u < k_end) && (g_nxt < Kg) && ((g_nxt << 5) < k_end);
        half  sc_nxt  = ok_nxt ? s_row[g_nxt] : half(0.0h);
        uint4 raw_nxt = ok_nxt ? w_row[g_nxt] : uint4(0);

        auto mA0 = tA.slice((int32_t)k0, m0); auto mB0 = tB.slice(0, 0); op.run(mA0, mB0, cT);
        if (k0 + 64u < k_end) { auto mA1 = tA.slice((int32_t)(k0 + 64u), m0); auto mB1 = tB.slice(64, 0); op.run(mA1, mB1, cT); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sc_cur = sc_nxt;
        raw_cur = raw_nxt;
    }
    uint64_t stride = (uint64_t)p.M * p.N;
    device float* out_p = partials + (uint64_t)sk * stride;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < (int32_t)p.M && col < (int32_t)p.N) {
                out_p[(uint64_t)row * p.N + (uint64_t)col] = cT[i];
            }
        }
    }
}

kernel void gemm_q4_bn32_bk128_m8(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device void* C [[buffer(3)]], constant Q4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[32 * 136]; gemm_q4_bn32_bk128_impl<8>(A, W, S, C, p, smB, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_m16(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device void* C [[buffer(3)]], constant Q4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[32 * 136]; gemm_q4_bn32_bk128_impl<16>(A, W, S, C, p, smB, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_m32(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device void* C [[buffer(3)]], constant Q4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[32 * 136]; gemm_q4_bn32_bk128_impl<32>(A, W, S, C, p, smB, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_m64(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device void* C [[buffer(3)]], constant Q4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[32 * 136]; gemm_q4_bn32_bk128_impl<64>(A, W, S, C, p, smB, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_sk_m16(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* P [[buffer(3)]], constant Q4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[32 * 136]; gemm_q4_bn32_bk128_sk_impl<16>(A, W, S, P, p, smB, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_sk_m32(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* P [[buffer(3)]], constant Q4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[32 * 136]; gemm_q4_bn32_bk128_sk_impl<32>(A, W, S, P, p, smB, tgid, tid);
}
kernel void gemm_q4_bn32_bk128_sk_m64(device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]], device float* P [[buffer(3)]], constant Q4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup bfloat smB[32 * 136]; gemm_q4_bn32_bk128_sk_impl<64>(A, W, S, P, p, smB, tgid, tid);
}

struct DFlashConcatParams { uint32_t B, H; };
kernel void dflash_concat5_bf16(
    device const bfloat* h0 [[buffer(0)]], device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]], device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant DFlashConcatParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (5u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)tgid * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)tgid * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)tgid * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)tgid * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i]; d[4u*H4+i]=s4[i];
    }
}

struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };
kernel void dflash2_conv_prepare(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant DraftConvParams& p      [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + p.side) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + p.side) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = ((uint64_t)p.side * 2ull + 0ull) * p.H;
    uint64_t bk1 = ((uint64_t)p.side * 2ull + 1ull) * p.H;
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0 + d] + (float)proj[p0 + g];
        float v = c0 * (float)x[cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1 + d] + (float)proj[p1 + g];
            v = fma(c1, (float)x[prv_off + d], v);
        }
        out[cur_off + d] = (bfloat)v;
    }
}

kernel void dflash2_conv_finish_add_norm(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device const bfloat* res_in      [[buffer(3)]],
    device const bfloat* norm_w      [[buffer(4)]],
    device bfloat* res_out           [[buffer(5)]],
    device bfloat* normed_out        [[buffer(6)]],
    constant DraftConvParams& p      [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + 1ull) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + 1ull) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = (1ull * 2ull + 0ull) * p.H;
    uint64_t bk1 = (1ull * 2ull + 1ull) * p.H;
    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0 + d] + (float)proj[p0 + g];
        float cv = c0 * (float)x[cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1 + d] + (float)proj[p1 + g];
            cv = fma(c1, (float)x[prv_off + d], cv);
        }
        float val = (float)res_in[cur_off + d] + (float)(bfloat)cv;
        bfloat rbf = (bfloat)val;
        res_out[cur_off + d] = rbf;
        float rf = (float)rbf;
        ss += rf * rf;
    }
    if (p.has_norm) {
        threadgroup float sbuf[8];
        float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.eps);
        for (uint d = tid; d < p.H; d += 256u) {
            normed_out[cur_off + d] = (bfloat)((float)res_out[cur_off + d] * inv * (float)norm_w[d]);
        }
    }
}

struct DFlash2HeadParams {
    uint32_t B, n_heads, start_pos, write_kv, ring_cap, qkv_stride, col_off;
    float eps, rope_theta;
};

// Supports both standalone buffer (qkv_stride = n_heads*128, col_off = 0) AND fused QKV slice!
kernel void dflash2_qk_norm_rope(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    constant DFlash2HeadParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + (uint64_t)b * p.qkv_stride + p.col_off + (uint64_t)h * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = p.start_pos + b;
    uint dst_r = p.write_kv ? (pos % p.ring_cap) : b;
    device bfloat* dst = out + ((uint64_t)dst_r * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float ang = glimmer_rope_angle_f32(pos, fi);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_v_write_ring(
    device const bfloat* v_in [[buffer(0)]],
    device bfloat* v_ring     [[buffer(1)]],
    constant DFlash2HeadParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint dst_r = (p.start_pos + b) % p.ring_cap;
    v_ring[((uint64_t)dst_r * p.n_heads + h) * 128u + tid] =
        v_in[(uint64_t)b * p.qkv_stride + p.col_off + (uint64_t)h * 128u + tid];
}

struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap, ctx_start, kv_stride, v_col_off; float scale; };

// Non-causal DFlash-2 attention (32 Q heads, 8 KV heads, HD=128, SWA-2048 ring, supports q_len=16!)
// Grid = (32, q_len), TG = (256)
kernel void dflash2_noncausal_sdpa(
    device const bfloat* q_noise [[buffer(0)]], // [q_len, 32, 128]
    device const bfloat* k_ring  [[buffer(1)]], // [ring_cap, 8, 128]
    device const bfloat* v_ring  [[buffer(2)]], // [ring_cap, 8, 128]
    device const bfloat* k_noise [[buffer(3)]], // [q_len, 8, 128]
    device const bfloat* v_noise [[buffer(4)]], // [q_len, kv_stride] at v_col_off
    device bfloat* out           [[buffer(5)]], // [q_len, 32, 128]
    constant DFlash2AttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    if (h >= 32u || qb >= p.q_len) return;
    uint kvh = h >> 2;
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u);
    float4 q4 = float4(qp[lane]) * p.scale;

    uint q_pos = p.ctx_end + qb;
    uint kv_start = (q_pos > p.window) ? (q_pos - p.window) : 0u;
    if (kv_start < p.ctx_start) kv_start = p.ctx_start;

    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);
    for (uint pos = kv_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cp = pos % p.ring_cap;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    // Noise block tokens [0..q_len-1] (q_len=16 -> 2 iterations per SG!)
    for (uint nb = sg; nb < p.q_len; nb += 8u) {
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)nb * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + (uint64_t)nb * p.kv_stride + p.v_col_off + (uint64_t)kvh * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w; go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// ============================================================================
// 6. Standard Split-KV NAX FlashPrefill (Fast 4K/16K Warm Prefix Suffixes!)
// ============================================================================

struct SplitKvAttnParams {
    uint32_t B, HQ, HK, pos_offset, window_size, kv_cap, is_sliding, slot_id;
    uint32_t qkvg_stride, gate_col_off, num_splits;
    float attn_scale;
};

kernel void glimmer_gqa_prefill_splitkv_nax(
    device bfloat* q_hm           [[buffer(0)]],
    device bfloat* k_cache        [[buffer(1)]],
    device bfloat* v_cache        [[buffer(2)]],
    device float* part_o          [[buffer(3)]],
    device float2* part_ml        [[buffer(4)]],
    constant SplitKvAttnParams& p [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 32u;
    uint sp = tgid.z;
    if (h >= p.HQ || qb0 >= p.B || sp >= p.num_splits) return;
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h / (p.HQ / p.HK);

    uint kv_end = p.pos_offset + qb0 + q_cnt;
    uint kv_start_raw = (p.is_sliding != 0u && p.pos_offset + qb0 + 1u > p.window_size)
                        ? (p.pos_offset + qb0 + 1u - p.window_size) : 0u;
    uint k_begin = kv_start_raw & ~63u;
    uint total_tiles = (kv_end > k_begin) ? ((kv_end - k_begin + 63u) >> 6) : 0u;
    uint tiles_per = (total_tiles + p.num_splits - 1u) / p.num_splits;
    uint t_lo = sp * tiles_per;
    uint t_hi = min(total_tiles, t_lo + tiles_per);

    uint64_t ml_base = ((uint64_t)sp * p.HQ + h) * p.B + qb0;
    uint64_t o_base  = (((uint64_t)sp * p.HQ + h) * p.B + qb0) * 128ull;
    if (t_lo >= t_hi) {
        if (tid < q_cnt) part_ml[ml_base + tid] = float2(-INFINITY, 0.0f);
        return;
    }

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 128ull;
    uint64_t kv_base_pf = elastic_kv_base(p.slot_id, kvh, p.HK, p.kv_cap, p.is_sliding) * 128ull;
    device bfloat* k_base = k_cache + kv_base_pf;
    device bfloat* v_base = v_cache + kv_base_pf;
    int32_t kv_rows = (p.is_sliding != 0u) ? (int32_t)p.kv_cap : (int32_t)kv_end;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(128, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(128, kv_rows));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, kv_rows));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 128, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    const float sc_log2 = p.attn_scale * 1.4426950408889634f;
    for (uint ti = t_lo; ti < t_hi; ++ti) {
        uint k0 = k_begin + ti * 64u;
        uint k_cnt = min(64u, kv_end - k0);
        int32_t k_phys = (p.is_sliding != 0u) ? (int32_t)(k0 & (p.kv_cap - 1u)) : (int32_t)k0;
        auto mK = tK.slice(0, k_phys);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rr = sg; rr < 32u; rr += 4u) {
            uint qpos = p.pos_offset + qb0 + rr;
            uint win_lo = (p.is_sliding != 0u && qpos + 1u > p.window_size) ? (qpos + 1u - p.window_size) : 0u;
            uint c0 = lane, c1 = lane + 32u;
            bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos) && (k0 + c0 >= win_lo);
            bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos) && (k0 + c1 >= win_lo);
            float s0 = v0 ? smS[rr][c0] : -INFINITY;
            float s1 = v1 ? smS[rr][c1] : -INFINITY;
            float rm = simd_max(max(s0, s1));
            float mo = sm_m[rr], mn = max(mo, rm);
            float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
            float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
            float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
            float ps = simd_sum(p0 + p1);
            smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
            if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sm_alpha[(uint)idx[1]];
            }
        }
        auto mV = tV.slice(0, k_phys);
        opPV.run(tP, mV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < q_cnt) part_ml[ml_base + tid] = float2(sm_m[tid], sm_l[tid]);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                part_o[o_base + (uint64_t)rr * 128ull + col] = cO[i];
            }
        }
    }
}

kernel void glimmer_gqa_prefill_splitkv_reduce_gate(
    device const float* part_o    [[buffer(0)]],
    device const float2* part_ml  [[buffer(1)]],
    device const bfloat* qkvg     [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant SplitKvAttnParams& p [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.HQ || b >= p.B || tid >= 128u) return;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float2 ml = part_ml[((uint64_t)sp * p.HQ + h) * p.B + b];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float l_sum = 0.0f, o_sum = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        uint64_t idx = ((uint64_t)sp * p.HQ + h) * p.B + b;
        float2 ml = part_ml[idx];
        if (ml.y > 0.0f) {
            float w = metal::fast::exp2(ml.x - m_max);
            l_sum += ml.y * w;
            o_sum = fma(w, part_o[idx * 128ull + tid], o_sum);
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float av = (float)(bfloat)(o_sum * inv_l);
    uint64_t g_off = (uint64_t)b * p.qkvg_stride + p.gate_col_off + (uint64_t)h * 128ull + tid;
    out[((uint64_t)b * p.HQ + h) * 128ull + tid] = (bfloat)(av * sigmoid_f32((float)qkvg[g_off]));
}

// ============================================================================
// 7. Standard Batched Multi-Slot DFlash-2 Kernels (for c4 Concurrent Batching)
// ============================================================================

struct DFlash2BatchHeadParams {
    uint32_t B_tot, n_heads, ring_cap, qkv_stride, col_off;
    float eps, rope_theta;
};

kernel void dflash2_qk_norm_rope_batch(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* norm_w   [[buffer(1)]],
    device const uint32_t* pos_a  [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant DFlash2BatchHeadParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B_tot) return;
    device const bfloat* src = x + (uint64_t)b * p.qkv_stride + p.col_off + (uint64_t)h * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = pos_a[b];
    device bfloat* dst = out + ((uint64_t)b * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float ang = glimmer_rope_angle_f32(pos, fi);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_k_norm_rope_scatter(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* norm_w   [[buffer(1)]],
    device const uint32_t* slots  [[buffer(2)]],
    device const uint32_t* pos_a  [[buffer(3)]],
    device bfloat* k_ring_all     [[buffer(4)]],
    constant DFlash2BatchHeadParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B_tot) return;
    device const bfloat* src = x + (uint64_t)b * p.qkv_stride + p.col_off + (uint64_t)h * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sid = slots[b];
    uint pos = pos_a[b];
    uint dst_r = pos % p.ring_cap;
    device bfloat* dst = k_ring_all + (((uint64_t)sid * p.ring_cap + dst_r) * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float ang = glimmer_rope_angle_f32(pos, fi);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_v_write_ring_scatter(
    device const bfloat* v_in     [[buffer(0)]],
    device const uint32_t* slots  [[buffer(1)]],
    device const uint32_t* pos_a  [[buffer(2)]],
    device bfloat* v_ring_all     [[buffer(3)]],
    constant DFlash2BatchHeadParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B_tot) return;
    uint sid = slots[b];
    uint dst_r = pos_a[b] % p.ring_cap;
    v_ring_all[(((uint64_t)sid * p.ring_cap + dst_r) * p.n_heads + h) * 128u + tid] =
        v_in[(uint64_t)b * p.qkv_stride + p.col_off + (uint64_t)h * 128u + tid];
}

struct DFlash2BatchAttnParams {
    uint32_t n_slots, block_size, window, ring_cap, kv_stride, v_col_off;
    float scale;
    uint32_t slot_ids[64];
    uint32_t ctx_ends[64];
    uint32_t ctx_floors[64];
};

kernel void dflash2_noncausal_sdpa_batch(
    device const bfloat* q_noise  [[buffer(0)]],
    device const bfloat* k_ring_a [[buffer(1)]],
    device const bfloat* v_ring_a [[buffer(2)]],
    device const bfloat* k_noise  [[buffer(3)]],
    device const bfloat* v_noise  [[buffer(4)]],
    device bfloat* out            [[buffer(5)]],
    constant DFlash2BatchAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, gqb = tgid.y;
    if (h >= 32u || gqb >= p.n_slots * p.block_size) return;
    uint s_idx = gqb / p.block_size;
    uint qb    = gqb - s_idx * p.block_size;
    uint sid   = p.slot_ids[s_idx];
    uint ctx_end   = p.ctx_ends[s_idx];
    uint ctx_floor = p.ctx_floors[s_idx];
    uint blk_off   = s_idx * p.block_size;

    uint kvh = h >> 2;
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)gqb * 32u + h) * 128u);
    float4 q4 = float4(qp[lane]) * p.scale;

    uint q_pos = ctx_end + qb;
    uint kv_start = (q_pos > p.window) ? (q_pos - p.window) : 0u;
    if (kv_start < ctx_floor) kv_start = ctx_floor;

    device const bfloat* k_ring = k_ring_a + (uint64_t)sid * p.ring_cap * 8ull * 128ull;
    device const bfloat* v_ring = v_ring_a + (uint64_t)sid * p.ring_cap * 8ull * 128ull;

    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);
    for (uint pos = kv_start + sg; pos < ctx_end; pos += 8u) {
        uint cp = pos % p.ring_cap;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : fast::exp2((m - mn) * 1.4426950408889634f), be = fast::exp2((sc - mn) * 1.4426950408889634f);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    for (uint nb = sg; nb < p.block_size; nb += 8u) {
        uint row = blk_off + nb;
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)row * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : fast::exp2((m - mn) * 1.4426950408889634f), be = fast::exp2((sc - mn) * 1.4426950408889634f);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + (uint64_t)row * p.kv_stride + p.v_col_off + (uint64_t)kvh * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = fast::exp2((tg_m[s] - gm) * 1.4426950408889634f);
                gl += tg_l[s] * w; go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)gqb * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// Gather selected rows from df_tap_buf_[0..4] (for multi-slot accepted tokens)
struct GatherConcatParams { uint32_t n_out, H; };
kernel void dflash_concat5_gather_bf16(
    device const bfloat* h0 [[buffer(0)]], device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]], device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]], device const uint32_t* src_rows [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant GatherConcatParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.n_out) return;
    uint sr = src_rows[tgid];
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (5u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)sr * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)sr * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)sr * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)sr * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)sr * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i]; d[4u*H4+i]=s4[i];
    }
}

// ============================================================================
// Move 37 Wave 1: Zero-RSS Exact GPU Batched Top-K (1 <= K <= 64, oMLX PR #6203)
// + Register-Shared R=4 fast::exp2 DFlash-2 Non-Causal SDPA (4x less KV DRAM)
// ============================================================================
struct TopkDynParams {
    uint B, V, K, chunks;
};

kernel void topk_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    constant TopkDynParams& p  [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

kernel void topk_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    device int32_t* argmax_out     [[buffer(4)]],
    constant TopkDynParams& p      [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * p.K;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;

    float lv[8];
    int32_t li[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[7] || (v == lv[7] && id < li[7])) {
            uint pos = 7u;
            while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
            }
            lv[pos] = v; li[pos] = id;
        }
    }

    uint ptr = 0u;
    float ceil_v = INFINITY;
    int32_t ceil_i = -1;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t obase = (uint64_t)b * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        if (ptr == 8u) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
            for (uint i = tid; i < total; i += 256u) {
                float v = pv[i]; int32_t id = pi[i];
                if (v > ceil_v || (v == ceil_v && id <= ceil_i)) continue;
                if (v > lv[7] || (v == lv[7] && id < li[7])) {
                    uint pos = 7u;
                    while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                        lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
                    }
                    lv[pos] = v; li[pos] = id;
                }
            }
            ptr = 0u;
        }
        float mv = lv[ptr];
        int32_t mi = li[ptr];
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                out_vals[obase + k] = mv;
                out_ids[obase + k] = mi;
                if (k == 0u) argmax_out[b] = mi;
                sv[0] = mv; si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = sv[0]; ceil_i = si[0];
        if (ptr < 8u && li[ptr] == ceil_i) ++ptr;
    }
}

// Register-Shared R=4 fast::exp2 DFlash-2 Non-Causal SDPA:
// Grid = (32, (q_len + 3)/4), TG = (256) -> 4 query rows share ONE k_ring/v_ring load!
kernel void dflash2_noncausal_sdpa_r4(
    device const bfloat* q_noise [[buffer(0)]],
    device const bfloat* k_ring  [[buffer(1)]],
    device const bfloat* v_ring  [[buffer(2)]],
    device const bfloat* k_noise [[buffer(3)]],
    device const bfloat* v_noise [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant DFlash2AttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 4u;
    if (h >= 32u || qb0 >= p.q_len) return;
    uint kvh = h >> 2;
    uint q_cnt = min(4u, p.q_len - qb0);
    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = p.scale * LOG2E;

    float4 q4[4];
    uint kv_starts[4];
    uint min_start = 0xFFFFFFFFu;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        if (r < q_cnt) {
            uint qb = qb0 + r;
            device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u);
            q4[r] = float4(qp[lane]) * sc_l2;
            uint q_pos = p.ctx_end + qb;
            uint ks = (q_pos > p.window) ? (q_pos - p.window) : 0u;
            if (ks < p.ctx_start) ks = p.ctx_start;
            kv_starts[r] = ks;
            if (ks < min_start) min_start = ks;
        } else {
            q4[r] = float4(0.0f);
            kv_starts[r] = 0xFFFFFFFFu;
        }
    }

    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 o[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    for (uint pos = min_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cp = pos % p.ring_cap;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        float4 kf = float4(kp[lane]);
        float4 vf = float4(vp[lane]);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            if (r < q_cnt && pos >= kv_starts[r]) {
                float sc = simd_sum(dot(q4[r], kf));
                float mn = max(m[r], sc);
                float a = (m[r] == -INFINITY) ? 0.0f : fast::exp2(m[r] - mn);
                float be = fast::exp2(sc - mn);
                l[r] = l[r] * a + be; m[r] = mn;
                o[r] = o[r] * a + vf * be;
            }
        }
    }
    for (uint nb = sg; nb < p.q_len; nb += 8u) {
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)nb * 8u + kvh) * 128u);
        device const bfloat4* vp = (device const bfloat4*)(v_noise + (uint64_t)nb * p.kv_stride + p.v_col_off + (uint64_t)kvh * 128u);
        float4 kf = float4(kp[lane]);
        float4 vf = float4(vp[lane]);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            if (r < q_cnt) {
                float sc = simd_sum(dot(q4[r], kf));
                float mn = max(m[r], sc);
                float a = (m[r] == -INFINITY) ? 0.0f : fast::exp2(m[r] - mn);
                float be = fast::exp2(sc - mn);
                l[r] = l[r] * a + be; m[r] = mn;
                o[r] = o[r] * a + vf * be;
            }
        }
    }

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][32];
    for (uint r = 0u; r < q_cnt; ++r) {
        if (lane == 0u) { tg_m[sg] = m[r]; tg_l[sg] = l[r]; }
        tg_o[sg][lane] = o[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gm = -INFINITY;
            for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
            float gl = 0.0f; float4 go = float4(0.0f);
            for (uint s = 0u; s < 8u; ++s) {
                if (tg_m[s] > -INFINITY) {
                    float w = fast::exp2(tg_m[s] - gm);
                    gl += tg_l[s] * w; go += tg_o[s][lane] * w;
                }
            }
            float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            ((device bfloat4*)(out + ((uint64_t)(qb0 + r) * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Move 37 Wave 2: Exact GPU Draft Top-4 + Softmax Partition (0.10ms, 0 RSS)
// + Zero-KV-Copy Caterpillar Speculative Tree Verify (B <= 32, +0.4ms vs B=16!)
// ============================================================================
struct DraftTop4Params {
    uint B, V, chunks;
};

kernel void draft_top4_prob_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    device float2* part_ml     [[buffer(3)]],
    constant DraftTop4Params& p [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;

    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }

    float tmx = (n_loc > 0u) ? lv[0] : -INFINITY;
    tmx = simd_max(tmx);
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) sv[sg] = tmx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m0 = (lane < 8u) ? sv[lane] : -INFINITY;
        m0 = simd_max(m0);
        if (lane == 0u) sv[0] = m0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float cmx = sv[0];

    constexpr float LOG2E = 1.4426950408889634f;
    float tsum = 0.0f;
    for (uint u = 0u; u < n_loc; ++u) tsum += fast::exp2((lv[u] - cmx) * LOG2E);
    tsum = simd_sum(tsum);
    if (lane == 0u) sv[sg] = tsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s0 = (lane < 8u) ? sv[lane] : 0.0f;
        s0 = simd_sum(s0);
        if (lane == 0u) part_ml[(uint64_t)b * p.chunks + chunk] = float2(cmx, s0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ptr = 0u;
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * 4ull;
    for (uint k = 0u; k < 4u; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

kernel void draft_top4_prob_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device const float2* part_ml   [[buffer(2)]],
    device float* out_probs        [[buffer(3)]],
    device int32_t* out_ids        [[buffer(4)]],
    device int32_t* argmax_out     [[buffer(5)]],
    constant DraftTop4Params& p    [[buffer(6)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    constexpr float LOG2E = 1.4426950408889634f;
    device const float2* pml = part_ml + (uint64_t)b * p.chunks;

    float tmx = -INFINITY;
    for (uint c = tid; c < p.chunks; c += 256u) tmx = max(tmx, pml[c].x);
    tmx = simd_max(tmx);
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) sv[sg] = tmx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m0 = (lane < 8u) ? sv[lane] : -INFINITY;
        m0 = simd_max(m0);
        if (lane == 0u) sv[0] = m0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = sv[0];

    float tz = 0.0f;
    for (uint c = tid; c < p.chunks; c += 256u) {
        float2 ml = pml[c];
        tz += ml.y * fast::exp2((ml.x - gmx) * LOG2E);
    }
    tz = simd_sum(tz);
    if (lane == 0u) sv[sg] = tz;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float z0 = (lane < 8u) ? sv[lane] : 0.0f;
        z0 = simd_sum(z0);
        if (lane == 0u) sv[0] = (z0 > 0.0f) ? (1.0f / z0) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_z = sv[0];

    uint total = p.chunks * 4u;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[3] || (v == lv[3] && id < li[3])) {
            uint pos = 3u;
            while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
            }
            lv[pos] = v; li[pos] = id;
        }
    }
    uint ptr = 0u;
    uint64_t obase = (uint64_t)b * 4ull;
    for (uint k = 0u; k < 4u; ++k) {
        float mv = (ptr < 4u) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < 4u) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                out_ids[obase + k] = mi;
                out_probs[obase + k] = fast::exp2((mv - gmx) * LOG2E) * inv_z;
                if (k == 0u) argmax_out[b] = mi;
                sv[0] = mv; si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < 4u && li[ptr] == si[0]) ++ptr;
    }
}

kernel void glimmer_qkvg_norm_rope_kv_write_tree(
    device const bfloat* qkvg     [[buffer(0)]],
    device bfloat* q_out          [[buffer(1)]],
    device bfloat* k_cache        [[buffer(2)]],
    device bfloat* v_cache        [[buffer(3)]],
    device bfloat* tree_k         [[buffer(4)]],
    device bfloat* tree_v         [[buffer(5)]],
    device const uint32_t* pos_a  [[buffer(6)]],
    constant GlimmerQkParams& p   [[buffer(7)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint row = tgid * 8u + sg;
    if (row >= p.B * heads_per_tok) return;

    uint n = row / heads_per_tok;
    uint h = row - n * heads_per_tok;
    uint main_B = p.batched;
    bool is_side = (n >= main_B);
    uint sid = p.slot_id;
    uint pos = pos_a[n];
    uint kslot = (p.is_sliding != 0u) ? (pos & (p.kv_cap - 1u)) : pos;

    device const bfloat* x = qkvg + (uint64_t)n * p.qkvg_stride + (uint64_t)h * 128ull;

    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        if (!is_side) {
            uint64_t voff = (elastic_kv_base(sid, vh, p.HK, p.kv_cap, p.is_sliding) + (uint64_t)kslot) * 128ull;
            v_cache[voff + lane]        = x[lane];
            v_cache[voff + lane + 32u]  = x[lane + 32u];
            v_cache[voff + lane + 64u]  = x[lane + 64u];
            v_cache[voff + lane + 96u]  = x[lane + 96u];
        } else {
            uint64_t toff = ((uint64_t)(n - main_B) * p.HK + vh) * 128ull;
            tree_v[toff + lane]        = x[lane];
            tree_v[toff + lane + 32u]  = x[lane + 32u];
            tree_v[toff + lane + 64u]  = x[lane + 64u];
            tree_v[toff + lane + 96u]  = x[lane + 96u];
        }
        return;
    }

    float v0 = (float)x[lane];
    float v1 = (float)x[lane + 32u];
    float v2 = (float)x[lane + 64u];
    float v3 = (float)x[lane + 96u];
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float rstd = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    float y0 = (float)(bfloat)(v0 * rstd);
    float y1 = (float)(bfloat)(v1 * rstd);
    float y2 = (float)(bfloat)(v2 * rstd);
    float y3 = (float)(bfloat)(v3 * rstd);
    if (h < p.HQ) {
        y0 = (float)(bfloat)(y0 * p.qk_scale);
        y1 = (float)(bfloat)(y1 * p.qk_scale);
        y2 = (float)(bfloat)(y2 * p.qk_scale);
        y3 = (float)(bfloat)(y3 * p.qk_scale);
    }

    if (p.use_rope != 0u) {
        float ang0 = glimmer_rope_angle_f32(pos, lane);
        float ang1 = glimmer_rope_angle_f32(pos, lane + 32u);
        float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
        float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
        float r0 = y0 * c0 - y2 * s0;
        float r2 = y2 * c0 + y0 * s0;
        float r1 = y1 * c1 - y3 * s1;
        float r3 = y3 * c1 + y1 * s1;
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    if (h < p.HQ) {
        // batched == 2u: direct head-major [HQ, B, 128]
        // batched == 3u: Move 37 GQA-16 grouped [HK=2, B, 16, 128] (16x less K/V traffic in FlashPrefill!)
        uint64_t qoff = (p.batched == 3u)
            ? ((((uint64_t)(h >> 4) * p.B + n) * 16ull + (uint64_t)(h & 15u)) * 128ull)
            : ((p.batched == 2u)
                ? (((uint64_t)h * p.B + n) * 128ull)
                : (((uint64_t)n * p.HQ + h) * 128ull));
        q_out[qoff + lane]        = (bfloat)y0;
        q_out[qoff + lane + 32u]  = (bfloat)y1;
        q_out[qoff + lane + 64u]  = (bfloat)y2;
        q_out[qoff + lane + 96u]  = (bfloat)y3;
    } else {
        uint kh = h - p.HQ;
        if (!is_side) {
            uint64_t koff = (elastic_kv_base(sid, kh, p.HK, p.kv_cap, p.is_sliding) + (uint64_t)kslot) * 128ull;
            k_cache[koff + lane]        = (bfloat)y0;
            k_cache[koff + lane + 32u]  = (bfloat)y1;
            k_cache[koff + lane + 64u]  = (bfloat)y2;
            k_cache[koff + lane + 96u]  = (bfloat)y3;
        } else {
            uint64_t toff = ((uint64_t)(n - main_B) * p.HK + kh) * 128ull;
            tree_k[toff + lane]        = (bfloat)y0;
            tree_k[toff + lane + 32u]  = (bfloat)y1;
            tree_k[toff + lane + 64u]  = (bfloat)y2;
            tree_k[toff + lane + 96u]  = (bfloat)y3;
        }
    }
}

kernel void glimmer_gqa_decode_sdpa_gate_tree(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device const bfloat* tree_k   [[buffer(3)]],
    device const bfloat* tree_v   [[buffer(4)]],
    device const bfloat* qkvg     [[buffer(5)]],
    device bfloat* out            [[buffer(6)]],
    device const uint32_t* pos_a  [[buffer(7)]],
    constant GlimmerDecodeAttnParams& p [[buffer(8)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    if (qh >= p.HQ || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint kh  = qh / gqa;
    uint main_B = p.batched;
    bool is_side = (b >= main_B);
    uint sid = p.slot_id;
    uint q_pos = pos_a[b];
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end = q_pos + 1u;
    uint total_k = (p_end > p_start) ? (p_end - p_start) : 0u;

    uint64_t qoff = ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 q4 = float4(((device const bfloat4*)(Q + qoff))[lane]) * (p.attn_scale * 1.4426950408889634f);

    uint64_t kv_base = elastic_kv_base(sid, kh, p.HK, p.kv_cap, p.is_sliding);
    uint k_per = (total_k + 7u) >> 3;
    uint k_lo = p_start + sg * k_per;
    uint k_hi = min(p_end, k_lo + k_per);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 o4 = float4(0.0f);

    // Move 37 R6: Inline 1-hop side token at kp == q_pos inside the exact same 8-SG split as main chain ->
    // 0-ULP bit-for-bit identical softmax reduction between AR, main-chain, _tree leaf, and _gtree leaf!
    for (uint kp = k_lo; kp < k_hi; ++kp) {
        float4 k4, v4;
        if (is_side && kp == q_pos) {
            uint64_t toff = ((uint64_t)(b - main_B) * p.HK + kh) * 128ull;
            k4 = float4(((device const bfloat4*)(tree_k + toff))[lane]);
            v4 = float4(((device const bfloat4*)(tree_v + toff))[lane]);
        } else {
            uint kslot = (p.is_sliding != 0u) ? (kp & (p.kv_cap - 1u)) : kp;
            uint64_t off = (kv_base + kslot) * 128ull;
            k4 = float4(((device const bfloat4*)(k_cache + off))[lane]);
            v4 = float4(((device const bfloat4*)(v_cache + off))[lane]);
        }
        float dotv = simd_sum(dot(q4, k4));
        float m_new = max(m_i, dotv);
        float alpha = (l_i > 0.0f) ? metal::fast::exp2(m_i - m_new) : 0.0f;
        float pw = metal::fast::exp2(dotv - m_new);
        l_i = l_i * alpha + pw;
        o4 = fma(float4(pw), v4, o4 * alpha);
        m_i = m_new;
    }

    threadgroup float4 sm_o[8][32];
    threadgroup float2 sm_ml[8];
    sm_o[sg][lane] = o4;
    if (lane == 0u) sm_ml[sg] = float2(m_i, l_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_ml[s].y > 0.0f) gm = max(gm, sm_ml[s].x);
        }
        float gl = 0.0f;
        float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            float2 ml = sm_ml[s];
            if (ml.y > 0.0f) {
                float w = metal::fast::exp2(ml.x - gm);
                gl += ml.y * w;
                go = fma(float4(w), sm_o[s][lane], go);
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device const bfloat* gptr = qkvg + (uint64_t)b * p.qkvg_stride + p.gate_col_off + (uint64_t)qh * 128ull;
        float4 gv = float4(((device const bfloat4*)gptr)[lane]);
        float4 g4 = float4(sigmoid_f32(gv.x), sigmoid_f32(gv.y), sigmoid_f32(gv.z), sigmoid_f32(gv.w));
        uint64_t ooff = ((uint64_t)b * p.HQ + qh) * 128ull;
        ((device bfloat4*)(out + ooff))[lane] = bfloat4(float4(bfloat4(go * inv_l)) * g4);
    }
}

// ============================================================================
// Move 37: General B<=64 Bitmask-Tree QK-Norm/RoPE/KV-Write & Exact SDPA
// Every node b in [0..B-1] writes K/V to tree_k/tree_v[b]; main nodes [0..main_B-1]
// ALSO write directly to k_cache/v_cache (0ms commit when main chain wins!).
// Ancestor mask tree_mask[b] is a 64-bit bitmask of ancestor nodes in [0..B-1].
// ============================================================================
kernel void glimmer_qkvg_norm_rope_kv_write_gtree(
    device const bfloat* qkvg     [[buffer(0)]],
    device bfloat* q_out          [[buffer(1)]],
    device bfloat* k_cache        [[buffer(2)]],
    device bfloat* v_cache        [[buffer(3)]],
    device bfloat* tree_k         [[buffer(4)]], // [64, HK, 128] for this layer
    device bfloat* tree_v         [[buffer(5)]], // [64, HK, 128] for this layer
    device const uint32_t* pos_a  [[buffer(6)]], // [B]
    constant GlimmerQkParams& p   [[buffer(7)]], // p.batched = main_B (or 0xFFFFFFFFu for multi-slot)
    device const uint64_t* slot_meta [[buffer(8)]], // [B] 64-bit: (is_main<<63)|(is_1hop<<62)|(slot<<48)|(kv_blk<<32)|p_end
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint row = tgid * 8u + sg;
    if (row >= p.B * heads_per_tok) return;

    uint n = row / heads_per_tok;
    uint h = row - n * heads_per_tok;
    bool is_multi = (p.batched == 0xFFFFFFFFu);
    uint64_t smeta = is_multi ? slot_meta[n] : 0ull;
    bool is_main = is_multi ? ((smeta >> 63) != 0ull) : (n < p.batched);
    uint sid = is_multi ? (uint)((((smeta >> 32) & 0xFFFFull) << 8) | ((smeta >> 48) & 0xFFull)) : p.slot_id;
    uint pos = pos_a[n];
    uint kslot = (p.is_sliding != 0u) ? (pos & (p.kv_cap - 1u)) : pos;

    device const bfloat* x = qkvg + (uint64_t)n * p.qkvg_stride + (uint64_t)h * 128ull;

    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        uint64_t toff = ((uint64_t)n * p.HK + vh) * 128ull;
        bfloat b0 = x[lane], b1 = x[lane + 32u], b2 = x[lane + 64u], b3 = x[lane + 96u];
        tree_v[toff + lane]        = b0;
        tree_v[toff + lane + 32u]  = b1;
        tree_v[toff + lane + 64u]  = b2;
        tree_v[toff + lane + 96u]  = b3;
        if (is_main) {
            uint64_t voff = (elastic_kv_base(sid, vh, p.HK, p.kv_cap, p.is_sliding) + (uint64_t)kslot) * 128ull;
            v_cache[voff + lane]        = b0;
            v_cache[voff + lane + 32u]  = b1;
            v_cache[voff + lane + 64u]  = b2;
            v_cache[voff + lane + 96u]  = b3;
        }
        return;
    }

    float v0 = (float)x[lane];
    float v1 = (float)x[lane + 32u];
    float v2 = (float)x[lane + 64u];
    float v3 = (float)x[lane + 96u];
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float rstd = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    float y0 = (float)(bfloat)(v0 * rstd);
    float y1 = (float)(bfloat)(v1 * rstd);
    float y2 = (float)(bfloat)(v2 * rstd);
    float y3 = (float)(bfloat)(v3 * rstd);
    if (h < p.HQ) {
        y0 = (float)(bfloat)(y0 * p.qk_scale);
        y1 = (float)(bfloat)(y1 * p.qk_scale);
        y2 = (float)(bfloat)(y2 * p.qk_scale);
        y3 = (float)(bfloat)(y3 * p.qk_scale);
    }

    if (p.use_rope != 0u) {
        float ang0 = glimmer_rope_angle_f32(pos, lane);
        float ang1 = glimmer_rope_angle_f32(pos, lane + 32u);
        float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
        float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
        float r0 = y0 * c0 - y2 * s0;
        float r2 = y2 * c0 + y0 * s0;
        float r1 = y1 * c1 - y3 * s1;
        float r3 = y3 * c1 + y1 * s1;
        y0 = r0; y1 = r1; y2 = r2; y3 = r3;
    }

    if (h < p.HQ) {
        uint64_t qoff = ((uint64_t)n * p.HQ + h) * 128ull;
        q_out[qoff + lane]        = (bfloat)y0;
        q_out[qoff + lane + 32u]  = (bfloat)y1;
        q_out[qoff + lane + 64u]  = (bfloat)y2;
        q_out[qoff + lane + 96u]  = (bfloat)y3;
    } else {
        uint kh = h - p.HQ;
        uint64_t toff = ((uint64_t)n * p.HK + kh) * 128ull;
        bfloat k0 = (bfloat)y0, k1 = (bfloat)y1, k2 = (bfloat)y2, k3 = (bfloat)y3;
        tree_k[toff + lane]        = k0;
        tree_k[toff + lane + 32u]  = k1;
        tree_k[toff + lane + 64u]  = k2;
        tree_k[toff + lane + 96u]  = k3;
        if (is_main) {
            uint64_t koff = (elastic_kv_base(sid, kh, p.HK, p.kv_cap, p.is_sliding) + (uint64_t)kslot) * 128ull;
            k_cache[koff + lane]        = k0;
            k_cache[koff + lane + 32u]  = k1;
            k_cache[koff + lane + 64u]  = k2;
            k_cache[koff + lane + 96u]  = k3;
        }
    }
}

kernel void glimmer_gqa_decode_sdpa_gate_gtree(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device const bfloat* tree_k   [[buffer(3)]], // [64, HK, 128]
    device const bfloat* tree_v   [[buffer(4)]], // [64, HK, 128]
    device const bfloat* qkvg     [[buffer(5)]],
    device bfloat* out            [[buffer(6)]],
    device const uint32_t* pos_a  [[buffer(7)]],
    device const uint64_t* tmask  [[buffer(8)]], // [B] 64-bit ancestor bitmask
    constant GlimmerDecodeAttnParams& p [[buffer(9)]],
    device const uint64_t* slot_meta [[buffer(10)]], // [B] 64-bit: (is_main<<63)|(is_1hop<<62)|(slot<<48)|(kv_blk<<32)|p_end
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    if (qh >= p.HQ || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint kh  = qh / gqa;
    bool is_multi = (p.batched == 0xFFFFFFFFu);
    uint64_t smeta = is_multi ? slot_meta[b] : 0ull;
    uint sid = is_multi ? (uint)((((smeta >> 32) & 0xFFFFull) << 8) | ((smeta >> 48) & 0xFFull)) : p.slot_id;
    uint q_pos = pos_a[b];
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    bool is_main = is_multi ? ((smeta >> 63) != 0ull) : (b < p.batched);
    uint64_t raw_m = tmask[b];
    bool is_1hop = is_multi
        ? (((smeta >> 62) & 1ull) != 0ull)
        : (!is_main && ((raw_m & ~((p.batched < 64u) ? ((1ull << p.batched) - 1ull) : ~0ull)) == (1ull << b)));
    uint p_end = (is_main || is_1hop) ? (q_pos + 1u) : (is_multi ? (uint)(smeta & 0xFFFFFFFFull) : p.pos_offset);
    uint64_t extra_m = (is_main || is_1hop) ? 0ull : raw_m;
    uint total_k = (p_end > p_start) ? (p_end - p_start) : 0u;

    uint64_t qoff = ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 q4 = float4(((device const bfloat4*)(Q + qoff))[lane]) * (p.attn_scale * 1.4426950408889634f);

    uint64_t kv_base = elastic_kv_base(sid, kh, p.HK, p.kv_cap, p.is_sliding);
    uint k_per = (total_k + 7u) >> 3;
    uint k_lo = p_start + sg * k_per;
    uint k_hi = min(p_end, k_lo + k_per);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 o4 = float4(0.0f);

    // Move 37 R6: Inline 1-hop leaf at kp == q_pos inside the exact same 8-SG split as main chain -> 0-ULP c1 == c4!
    for (uint kp = k_lo; kp < k_hi; ++kp) {
        float4 k4, v4;
        if (is_1hop && kp == q_pos) {
            uint64_t toff = ((uint64_t)b * p.HK + kh) * 128ull;
            k4 = float4(((device const bfloat4*)(tree_k + toff))[lane]);
            v4 = float4(((device const bfloat4*)(tree_v + toff))[lane]);
        } else {
            uint kslot = (p.is_sliding != 0u) ? (kp & (p.kv_cap - 1u)) : kp;
            uint64_t off = (kv_base + kslot) * 128ull;
            k4 = float4(((device const bfloat4*)(k_cache + off))[lane]);
            v4 = float4(((device const bfloat4*)(v_cache + off))[lane]);
        }
        float dotv = simd_sum(dot(q4, k4));
        float m_new = max(m_i, dotv);
        float alpha = (l_i > 0.0f) ? metal::fast::exp2(m_i - m_new) : 0.0f;
        float pw = metal::fast::exp2(dotv - m_new);
        l_i = l_i * alpha + pw;
        o4 = fma(float4(pw), v4, o4 * alpha);
        m_i = m_new;
    }

    if (sg == 0u && extra_m != 0ull) {
        uint64_t m = extra_m;
        while (m != 0ull) {
            uint k = (uint)ctz(m);
            m &= (m - 1ull);
            if (p.is_sliding != 0u && pos_a[k] < p_start) continue;
            uint64_t toff = ((uint64_t)k * p.HK + kh) * 128ull;
            float4 k4 = float4(((device const bfloat4*)(tree_k + toff))[lane]);
            float4 v4 = float4(((device const bfloat4*)(tree_v + toff))[lane]);
            float dotv = simd_sum(dot(q4, k4));
            float m_new = max(m_i, dotv);
            float alpha = (l_i > 0.0f) ? metal::fast::exp2(m_i - m_new) : 0.0f;
            float pw = metal::fast::exp2(dotv - m_new);
            l_i = l_i * alpha + pw;
            o4 = fma(float4(pw), v4, o4 * alpha);
            m_i = m_new;
        }
    }

    threadgroup float4 sm_o[8][32];
    threadgroup float2 sm_ml[8];
    sm_o[sg][lane] = o4;
    if (lane == 0u) sm_ml[sg] = float2(m_i, l_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_ml[s].y > 0.0f) gm = max(gm, sm_ml[s].x);
        }
        float gl = 0.0f;
        float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            float2 ml = sm_ml[s];
            if (ml.y > 0.0f) {
                float w = metal::fast::exp2(ml.x - gm);
                gl += ml.y * w;
                go = fma(float4(w), sm_o[s][lane], go);
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device const bfloat* gptr = qkvg + (uint64_t)b * p.qkvg_stride + p.gate_col_off + (uint64_t)qh * 128ull;
        float4 gv = float4(((device const bfloat4*)gptr)[lane]);
        float4 g4 = float4(sigmoid_f32(gv.x), sigmoid_f32(gv.y), sigmoid_f32(gv.z), sigmoid_f32(gv.w));
        uint64_t ooff = ((uint64_t)b * p.HQ + qh) * 128ull;
        ((device bfloat4*)(out + ooff))[lane] = bfloat4(float4(bfloat4(go * inv_l)) * g4);
    }
}
