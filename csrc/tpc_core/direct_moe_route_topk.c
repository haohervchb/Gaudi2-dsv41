// Direct-SCAL Standalone TPC-C Kernel: MoE Router Top-K + Local-Rank Active-Slot Plan Builder.
//
// Exact DeepSeek-V4.1-Flash Gate math (verified against engine_snap/model.py:Gate.forward & fp4f_plan.c):
//   - Supports E <= 512 (E % 64 == 0: DSv4.1 backbone E=384 top-6, MTP E=128 top-3, DSv3 E=256 top-8!).
//   - Scoring functions (LUT-free, ~1 ULP exact):
//       score_mode == 0 (DSv4.1-Flash): sqrt(softplus(logits * inv_gate_temp))
//       score_mode == 1 (DSv3 / alt):   sigmoid(logits * inv_gate_temp)
//   - Aux-loss-free routing bias: select top-K on (scores + bias), gather UNBIASED scores as weights!
//   - Optional group-limited routing (n_groups > 1 && topk_groups > 0, e.g. 8 groups top-4 for DSv3):
//       scores each group by sum of its top-2 biased scores, masks unselected groups to -inf!
//   - Normalization + scaling: weights = (weights / (sum(weights) + 1e-20)) * route_scale (1.5 for DSv4.1).
//   - 3 Execution Modes via flags:
//       Mode 0 (flags & 12 == 0): 24-TPC parallel top-k over tokens [0..N) -> topk_idx [K, N], topk_w [K, N]
//       Mode 1 (flags & 4  != 0): 1-TPC fused decode (N <= 16, S_slots <= 64): keeps topk_idx/w in private VLM
//                                 and builds plan1/plan2/slot_w in pure VRF (ZERO STU->SLD SRAM readback hazard!).
//       Mode 2 (flags & 8  != 0): 1-TPC plan-only (after Mode 0 + SOB): builds sorted plan1, plan2, slot_w from
//                                 precomputed topk_idx/w.
//   - GAUDI2 COHERENCE NOTE (REQUIRED FOR PRODUCTION / ARBITRARY N):
//       Gaudi2 TPC vector tensor stores (`st_tnsr` via STU) bypass Scalar L1D and drain asynchronously to SRAM/HBM,
//       so reading back STU-written tensors via `s_i32_ld_g` (SLD) within the same dispatch can observe stale/in-flight
//       data! Always prefer the 2-stage hardware-coherent pattern:
//         Stage 1: Mode 0 (`parallel topk`, `grid_parallel_topk(N)`) -> SOB barrier (drains all STU writes)
//         Stage 2: Mode 2 (`kFlagPlanOnly`, `grid_single_tpc_plan()`, `tpc_cmd = 0xf` L1D/L0 invalidate).
//       Mode 1 (`kFlagFusedBuildPlan`) is also hardened via VLM+pure-VRF for decode (N <= 16, S_slots <= 64) so it
//       NEVER performs an intra-kernel STU->SLD readback on `topk_idx` or `topk_w`!
//
// Tensors (dim 0 fastest):
//   0 logits    F32 or BF16 [E, N]     router logits from gate GEMM in SRAM (E <= 512, E % 64 == 0)
//   1 bias      F32  [E]               e_score_correction_bias
//   2 topk_idx  I32  [K, N]            selected global expert ids (K <= 8)
//   3 topk_w    F32  [K, N]            selected routing weights
//   4 plan1     I32  [1 + 2*S_slots]   sorted active-slot plan for w13 direct_fp4_rgemv (unread in Mode 0)
//   5 plan2     I32  [1 + 2*S_slots]   sorted active-slot plan for w2  direct_fp4_rgemv (unread in Mode 0)
//   6 slot_w    F32  [S_slots]         per-slot routing weight (unread in Mode 0)
// Scalar SRFs:
//   S0 float inv_gate_temp  (1.0f / gate_temp; 1.0f for DSv4.1-Flash)
//   S1 float route_scale    (1.5f for DSv4.1-Flash)
//   S2 int   e_start        (local rank start expert id, e.g. rank * 96)
//   S3 int   e_local        (local rank expert count <= 256, e.g. 96 for EP4 backbone, 32 for MTP)
//   S4 int   n_groups       (1 for DSv4.1-Flash global top-K; 8 for DSv3 group-limited)
//   S5 int   topk_groups    (1 for DSv4.1-Flash; 4 for DSv3)
//   S6 int   flags          (bit 0: score_mode [0=sqrtsoftplus, 1=sigmoid]; bit 1: norm_topk_prob;
//                            bit 2: fused_build_plan [Mode 1, 1 TPC]; bit 3: plan_only [Mode 2, 1 TPC];
//                            bit 4: logits_is_bf16;
//                            bit 5: plan_only row_mask via tensor 0 I32[2, N] where [0,r]<0 skips dead padding row!)
// Index space: Mode 0 -> dim 1 = token r [0..N) (24 TPCs); Mode 1/2 -> dim 1 = [0..1) (1 TPC).
#pragma clang fp contract(off)

#include "direct_math.h"

#define RT_MAX_VECS 8        // 8 * 64 = 512 experts
#define RT_MAX_LOCAL 512     // max local experts per rank for counting sort
#define RT_MAX_FUSED_N 16    // Mode 1 pure-VLM/VRF decode capacity (N <= 16, S_slots <= 64)

__local__ float64 rt_sc[RT_MAX_VECS];
__local__ float64 rt_bi[RT_MAX_VECS];
#ifndef RT_DSV41_MODE0_ONLY
__local__ int64 rt_vlm_idx[RT_MAX_FUSED_N];
__local__ float64 rt_vlm_w[RT_MAX_FUSED_N];
#endif

static inline int64 rt_row_min_i32_m(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m4, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m2, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m1, 0, v));
    return v;
}

static inline float64 rt_row_max_f32_m(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m1, 0, v));
    return v;
}

static inline float64 rt_row_sum_f32_m(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    v += v_f32_shuffle_b(v, m4, 0, v);
    v += v_f32_shuffle_b(v, m2, 0, v);
    v += v_f32_shuffle_b(v, m1, 0, v);
    return v;
}

#ifndef RT_DSV41_MODE0_ONLY
// 3-op intra-group-0 (lanes 0..7) reductions for K <= 8 single-token plan building!
static inline int64 rt_g0_min_i32(int64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m4, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m2, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, m1, 0, v));
    return v;
}

static inline float64 rt_g0_sum_f32(float64 v, uchar256 m4, uchar256 m2, uchar256 m1) {
    v += v_f32_shuffle_b(v, m4, 0, v);
    v += v_f32_shuffle_b(v, m2, 0, v);
    v += v_f32_shuffle_b(v, m1, 0, v);
    return v;
}
#endif

// 2-way VPU-interleaved exact sqrt(softplus(x)) matching dm_softplus_f32 + dm_rsqrt bit-for-bit!
#define RT_SQRT_SOFTPLUS2(X0, X1, S0, S1) do {                                                          \
    const float64 ax0_ = v_f32_abs_b((X0)), ax1_ = v_f32_abs_b((X1));                                   \
    const float64 pos0_ = v_f32_max_b((X0), 0.0f), pos1_ = v_f32_max_b((X1), 0.0f);                     \
    const float64 xc0_ = v_f32_min_b(-ax0_, 87.33654475f), xc1_ = v_f32_min_b(-ax1_, 87.33654475f);     \
    const float64 t0_ = v_f32_max_b(xc0_ * 1.44269504088896341f, -127.0f);                              \
    const float64 t1_ = v_f32_max_b(xc1_ * 1.44269504088896341f, -127.0f);                              \
    const float64 ti0_ = v_f32_nearbyint_b(t0_), ti1_ = v_f32_nearbyint_b(t1_);                         \
    const float64 g0_ = v_f32_mac_b(ti0_, -1.4286068203094172e-6f,                                      \
                                    v_f32_mac_b(ti0_, -0.693145751953125f, xc0_));                      \
    const float64 g1_ = v_f32_mac_b(ti1_, -1.4286068203094172e-6f,                                      \
                                    v_f32_mac_b(ti1_, -0.693145751953125f, xc1_));                      \
    float64 p0_ = 1.0f / 720.0f, p1_ = 1.0f / 720.0f;                                                   \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)(1.0f / 120.0f)); p1_ = v_f32_mac_b(p1_, g1_, (float64)(1.0f / 120.0f)); \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)(1.0f / 24.0f));  p1_ = v_f32_mac_b(p1_, g1_, (float64)(1.0f / 24.0f));  \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)(1.0f / 6.0f));   p1_ = v_f32_mac_b(p1_, g1_, (float64)(1.0f / 6.0f));   \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)0.5f);            p1_ = v_f32_mac_b(p1_, g1_, (float64)0.5f);            \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)1.0f);            p1_ = v_f32_mac_b(p1_, g1_, (float64)1.0f);            \
    p0_ = v_f32_mac_b(p0_, g0_, (float64)1.0f);            p1_ = v_f32_mac_b(p1_, g1_, (float64)1.0f);            \
    const int64 e0_ = v_convert_f32_to_i32_b(ti0_, SW_RHNE) << 23;                                      \
    const int64 e1_ = v_convert_f32_to_i32_b(ti1_, SW_RHNE) << 23;                                      \
    const float64 u0_ = v_f32_sel_less_f32_b(t0_, -126.0f, 0.0f, as_float64(as_int64(p0_) + e0_));      \
    const float64 u1_ = v_f32_sel_less_f32_b(t1_, -126.0f, 0.0f, as_float64(as_int64(p1_) + e1_));      \
    const float64 d0_ = 2.0f + u0_, d1_ = 2.0f + u1_;                                                   \
    float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                        \
    float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                        \
    r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_);                                     \
    r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_);                                     \
    r0_ = r0_ + r0_ * (1.0f - d0_ * r0_); r1_ = r1_ + r1_ * (1.0f - d1_ * r1_);                         \
    const float64 lt0_ = u0_ * r0_, lt1_ = u1_ * r1_;                                                   \
    const float64 lt2_0_ = lt0_ * lt0_, lt2_1_ = lt1_ * lt1_;                                           \
    float64 lp0_ = 1.0f / 11.0f, lp1_ = 1.0f / 11.0f;                                                   \
    lp0_ = v_f32_mac_b(lp0_, lt2_0_, (float64)(1.0f / 9.0f)); lp1_ = v_f32_mac_b(lp1_, lt2_1_, (float64)(1.0f / 9.0f)); \
    lp0_ = v_f32_mac_b(lp0_, lt2_0_, (float64)(1.0f / 7.0f)); lp1_ = v_f32_mac_b(lp1_, lt2_1_, (float64)(1.0f / 7.0f)); \
    lp0_ = v_f32_mac_b(lp0_, lt2_0_, (float64)(1.0f / 5.0f)); lp1_ = v_f32_mac_b(lp1_, lt2_1_, (float64)(1.0f / 5.0f)); \
    lp0_ = v_f32_mac_b(lp0_, lt2_0_, (float64)(1.0f / 3.0f)); lp1_ = v_f32_mac_b(lp1_, lt2_1_, (float64)(1.0f / 3.0f)); \
    lp0_ = v_f32_mac_b(lp0_, lt2_0_, (float64)1.0f);          lp1_ = v_f32_mac_b(lp1_, lt2_1_, (float64)1.0f);          \
    const float64 sp0_ = pos0_ + v_f32_sel_grt_f32_b(ax0_, 20.0f, 0.0f, (2.0f * lt0_) * lp0_);          \
    const float64 sp1_ = pos1_ + v_f32_sel_grt_f32_b(ax1_, 20.0f, 0.0f, (2.0f * lt1_) * lp1_);          \
    const float64 v0_ = v_f32_max_b(sp0_, 1.0e-30f), v1_ = v_f32_max_b(sp1_, 1.0e-30f);                 \
    float64 rs0_ = as_float64((int64)0x5f375a86 - (as_int64(v0_) >> 1));                                \
    float64 rs1_ = as_float64((int64)0x5f375a86 - (as_int64(v1_) >> 1));                                \
    const float64 h0_ = v0_ * 0.5f, h1_ = v1_ * 0.5f;                                                   \
    rs0_ = rs0_ * (1.5f - h0_ * rs0_ * rs0_); rs1_ = rs1_ * (1.5f - h1_ * rs1_ * rs1_);                 \
    rs0_ = rs0_ * (1.5f - h0_ * rs0_ * rs0_); rs1_ = rs1_ * (1.5f - h1_ * rs1_ * rs1_);                 \
    rs0_ = rs0_ * (1.5f - h0_ * rs0_ * rs0_); rs1_ = rs1_ * (1.5f - h1_ * rs1_ * rs1_);                 \
    const float64 sq0_ = rs0_ * rs0_, sq1_ = rs1_ * rs1_;                                               \
    const float64 se0_ = v_f32_mac_b(rs0_, rs0_, -sq0_), se1_ = v_f32_mac_b(rs1_, rs1_, -sq1_);         \
    float64 co0_ = v_f32_mac_b(-v0_, sq0_, 1.0f), co1_ = v_f32_mac_b(-v1_, sq1_, 1.0f);                 \
    co0_ = v_f32_mac_b(-v0_, se0_, co0_); co1_ = v_f32_mac_b(-v1_, se1_, co1_);                         \
    rs0_ = v_f32_mac_b(rs0_ * 0.5f, co0_, rs0_); rs1_ = v_f32_mac_b(rs1_ * 0.5f, co1_, rs1_);           \
    (S0) = v_f32_sel_leq_f32_b(sp0_, 0.0f, 0.0f, sp0_ * rs0_);                                          \
    (S1) = v_f32_sel_leq_f32_b(sp1_, 0.0f, 0.0f, sp1_ * rs1_);                                          \
} while (0)

static inline void route_one_token(tensor logits, tensor bias, tensor topk_idx, tensor topk_w,
                                   int r, int E, int K, float inv_temp, float route_scale,
                                   int n_groups, int topk_groups,
                                   int score_is_sigmoid, int norm_prob, int logits_bf16, int cache_vlm) {
    const int n_vecs = E >> 6;
    const float64 ninf = as_float64((int64)0xff800000);
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 lanes = as_int64(u_lanes);
    const uint64 l8 = u_lanes & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);

    // 1. Compute scores & biased scores across E <= 512 experts (2x VPU-interleaved for DSv4.1 sqrt(softplus)!)
    int v = 0;
#ifdef RT_DSV41_MODE0_ONLY
    (void)score_is_sigmoid;
    (void)n_groups;
    (void)topk_groups;
    (void)cache_vlm;
#pragma nounroll
    for (; v + 1 < n_vecs; v += 2) {
        float64 lv0, lv1;
        if (logits_bf16) {
            const float128 lp = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b((int5){v << 6, r, 0, 0, 0}, logits), SW_LINEAR);
            lv0 = lp.v1;
            lv1 = lp.v2;
        } else {
            lv0 = v_f32_ld_tnsr_b((int5){v << 6, r, 0, 0, 0}, logits);
            lv1 = v_f32_ld_tnsr_b((int5){(v + 1) << 6, r, 0, 0, 0}, logits);
        }
        const float64 bv0 = v_f32_ld_tnsr_b((int5){v << 6, 0, 0, 0, 0}, bias);
        const float64 bv1 = v_f32_ld_tnsr_b((int5){(v + 1) << 6, 0, 0, 0, 0}, bias);
        float64 s0, s1;
        RT_SQRT_SOFTPLUS2(lv0 * inv_temp, lv1 * inv_temp, s0, s1);
        rt_sc[v] = s0;
        rt_sc[v + 1] = s1;
        rt_bi[v] = s0 + bv0;
        rt_bi[v + 1] = s1 + bv1;
    }
#else
    if (!score_is_sigmoid) {
#pragma nounroll
        for (; v + 1 < n_vecs; v += 2) {
            float64 lv0, lv1;
            if (logits_bf16) {
                const float128 lp = convert_bfloat128_to_float128(
                    v_bf16_ld_tnsr_b((int5){v << 6, r, 0, 0, 0}, logits), SW_LINEAR);
                lv0 = lp.v1;
                lv1 = lp.v2;
            } else {
                lv0 = v_f32_ld_tnsr_b((int5){v << 6, r, 0, 0, 0}, logits);
                lv1 = v_f32_ld_tnsr_b((int5){(v + 1) << 6, r, 0, 0, 0}, logits);
            }
            const float64 bv0 = v_f32_ld_tnsr_b((int5){v << 6, 0, 0, 0, 0}, bias);
            const float64 bv1 = v_f32_ld_tnsr_b((int5){(v + 1) << 6, 0, 0, 0, 0}, bias);
            float64 s0, s1;
            RT_SQRT_SOFTPLUS2(lv0 * inv_temp, lv1 * inv_temp, s0, s1);
            rt_sc[v] = s0;
            rt_sc[v + 1] = s1;
            rt_bi[v] = s0 + bv0;
            rt_bi[v + 1] = s1 + bv1;
        }
    }
#pragma nounroll
    for (; v < n_vecs; ++v) {
        float64 lv;
        if (logits_bf16) {
            const bfloat128 lb = v_bf16_ld_tnsr_partial_b((int5){v << 6, r, 0, 0, 0}, logits, 63, 0, 0, (bfloat128)0);
            lv = convert_bfloat128_to_float128(lb, SW_LINEAR).v1;
        } else {
            lv = v_f32_ld_tnsr_b((int5){v << 6, r, 0, 0, 0}, logits);
        }
        const float64 x = lv * inv_temp;
        const float64 bv = v_f32_ld_tnsr_b((int5){v << 6, 0, 0, 0, 0}, bias);
        float64 s;
        if (score_is_sigmoid) {
            s = dm_sigmoid_f32(x);
        } else {
            const float64 sp = dm_softplus_f32(x);
            s = v_f32_sel_leq_f32_b(sp, 0.0f, 0.0f, sp * dm_rsqrt(v_f32_max_b(sp, 1.0e-30f)));
        }
        rt_sc[v] = s;
        rt_bi[v] = s + bv;
    }

    // 2. Optional group-limited routing (e.g. DeepSeek-V3 8 groups top-4; 100% pure VRF, ZERO V->S transfers!)
    if (n_groups > 1 && topk_groups > 0 && topk_groups < n_groups) {
        const int g_sz = E / n_groups;
        float64 g_score_v = ninf;
#pragma nounroll
        for (int g = 0; g < n_groups; ++g) {
            const int e_lo = g * g_sz;
            const int e_hi = e_lo + g_sz;
            float64 mx1 = ninf;
#pragma nounroll
            for (int vv = e_lo >> 6; vv <= ((e_hi - 1) >> 6); ++vv) {
                const int64 idx = lanes + (vv << 6);
                const bool64 in_g = v_i32_cmp_geq_b(idx, e_lo) & v_i32_cmp_less_b(idx, e_hi);
                mx1 = v_f32_max_b(mx1, v_f32_mov_vb(rt_bi[vv], 0, ninf, in_g, 0));
            }
            const float64 top1 = rt_row_max_f32_m(mx1, m4, m2, m1);
            int64 best1_v = (int64)1000000;
#pragma nounroll
            for (int vv = e_lo >> 6; vv <= ((e_hi - 1) >> 6); ++vv) {
                const int64 idx = lanes + (vv << 6);
                const bool64 in_g = v_i32_cmp_geq_b(idx, e_lo) & v_i32_cmp_less_b(idx, e_hi);
                const bool64 eq = in_g & v_f32_cmp_eq_b(rt_bi[vv], top1);
                best1_v = v_i32_min_vb(best1_v, idx, 0, best1_v, eq, 0);
            }
            const int64 best1 = rt_row_min_i32_m(best1_v, m4, m2, m1);
            float64 mx2 = ninf;
#pragma nounroll
            for (int vv = e_lo >> 6; vv <= ((e_hi - 1) >> 6); ++vv) {
                const int64 idx = lanes + (vv << 6);
                const bool64 in_g = v_i32_cmp_geq_b(idx, e_lo) & v_i32_cmp_less_b(idx, e_hi) &
                                    v_i32_cmp_neq_b(idx, best1);
                mx2 = v_f32_max_b(mx2, v_f32_mov_vb(rt_bi[vv], 0, ninf, in_g, 0));
            }
            const float64 top2 = rt_row_max_f32_m(mx2, m4, m2, m1);
            const float64 gsum = top1 + top2;
            g_score_v = v_f32_mov_vb(gsum, 0, g_score_v, v_i32_cmp_eq_b(lanes, g), 0);
        }

        // Select topk_groups in pure vector registers (keep_v[g] = 1.0f if selected, else 0.0f)
        float64 keep_v = 0.0f;
#pragma nounroll
        for (int tk = 0; tk < topk_groups; ++tk) {
            const float64 gmax = rt_row_max_f32_m(g_score_v, m4, m2, m1);
            const bool64 geq = v_f32_cmp_eq_b(g_score_v, gmax) & v_i32_cmp_less_b(lanes, n_groups);
            const int64 bg_v = rt_row_min_i32_m(v_i32_mov_vb(lanes, 0, (int64)1000000, geq, 0), m4, m2, m1);
            const bool64 is_bg = v_i32_cmp_eq_b(lanes, bg_v);
            g_score_v = v_f32_mov_vb(ninf, 0, g_score_v, is_bg, 0);
            keep_v = v_f32_mov_vb((float64)1.0f, 0, keep_v, is_bg, 0);
        }

#pragma nounroll
        for (int g = 0; g < n_groups; ++g) {
            const float64 is_kept = rt_row_sum_f32_m(v_f32_mov_vb(keep_v, 0, (float64)0.0f, v_i32_cmp_eq_b(lanes, g), 0),
                                                     m4, m2, m1);
            const bool64 drop_g = v_f32_cmp_less_b(is_kept, 0.5f);
            const int e_lo = g * g_sz;
            const int e_hi = e_lo + g_sz;
#pragma nounroll
            for (int vv = e_lo >> 6; vv <= ((e_hi - 1) >> 6); ++vv) {
                const int64 idx = lanes + (vv << 6);
                const bool64 mask_out = drop_g & v_i32_cmp_geq_b(idx, e_lo) & v_i32_cmp_less_b(idx, e_hi);
                rt_bi[vv] = v_f32_mov_vb(ninf, 0, rt_bi[vv], mask_out, 0);
            }
        }
    }
#endif

    // 3. Single-pass column-max deterministic top-K selection (K <= 8, 100% pure VRF, ZERO V->S transfers!)
    //    Tracks per-lane (mx, col_best_e, col_best_sc) with strict `>` so ties pick smallest expert id!
    int64 sel_idx_v = 0;
    float64 sel_w_v = 0.0f;
    float64 total_w_v = 0.0f;

#pragma nounroll
    for (int k = 0; k < K; ++k) {
        float64 mx = rt_bi[0];
        int64 col_e = lanes;
        float64 col_sc = rt_sc[0];
#pragma nounroll
        for (int vv = 1; vv < n_vecs; ++vv) {
            const float64 bv = rt_bi[vv];
            const bool64 gt = v_f32_cmp_grt_b(bv, mx);
            mx = v_f32_mov_vb(bv, 0, mx, gt, 0);
            col_e = v_i32_mov_vb(lanes + (vv << 6), 0, col_e, gt, 0);
            col_sc = v_f32_mov_vb(rt_sc[vv], 0, col_sc, gt, 0);
        }
        const float64 topv = rt_row_max_f32_m(mx, m4, m2, m1);
        const bool64 eq = v_f32_cmp_eq_b(mx, topv);
        const int64 best_e_v = rt_row_min_i32_m(v_i32_mov_vb(col_e, 0, (int64)1000000, eq, 0), m4, m2, m1);
        const bool64 is_win_lane = v_i32_cmp_eq_b(col_e, best_e_v);
        const float64 w_val_v = rt_row_sum_f32_m(v_f32_mov_vb(col_sc, 0, (float64)0.0f, is_win_lane, 0), m4, m2, m1);

        if (k + 1 < K) {
#pragma nounroll
            for (int vv = 0; vv < n_vecs; ++vv) {
                const bool64 is_win = v_i32_cmp_eq_b(lanes + (vv << 6), best_e_v);
                rt_bi[vv] = v_f32_mov_vb(ninf, 0, rt_bi[vv], is_win, 0);
            }
        }

        const bool64 is_k = v_i32_cmp_eq_b(lanes, k);
        sel_idx_v = v_i32_mov_vb(best_e_v, 0, sel_idx_v, is_k, 0);
        sel_w_v = v_f32_mov_vb(w_val_v, 0, sel_w_v, is_k, 0);
        total_w_v = total_w_v + w_val_v;
    }

    // 4. Vectorized normalize + route_scale + single partial vector store for all K lanes!
    float64 mul_v = (float64)route_scale;
    if (norm_prob && K > 1) {
        mul_v = dm_rcp(total_w_v + 1.0e-20f) * route_scale;
    }
    sel_w_v = sel_w_v * mul_v;
#ifndef RT_DSV41_MODE0_ONLY
    if (cache_vlm && r < RT_MAX_FUSED_N) {
        rt_vlm_idx[r] = sel_idx_v;
        rt_vlm_w[r] = sel_w_v;
    }
#endif
    v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_idx, sel_idx_v, K - 1, 0);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_w, sel_w_v, K - 1, 0);
}

#ifndef RT_DSV41_MODE0_ONLY
// 100% STU->SLD hazard-free Mode 1 plan builder (pure VLM+VRF for N <= 16, S <= 64; zero s_i32_ld_g readback!).
static inline void build_local_plan_vrf(tensor plan1, tensor plan2, tensor slot_w,
                                        int N, int K, int e_start, int e_local) {
    const int S = get_dim_size(slot_w, 0);
    if (S <= 0) return;
    const uint64 u_lanes = read_lane_id_4b_b();
    const int64 lanes = as_int64(u_lanes);
    const uint64 l8 = u_lanes & 7u;
    const uint64 c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m4 = *((const uchar256*)&c4_u);
    const uchar256 m2 = *((const uchar256*)&c2_u);
    const uchar256 m1 = *((const uchar256*)&c1_u);
    const int clamp_e = (e_local > 0) ? (e_local - 1) : 0;

    int64 p1_exp = (int64)clamp_e;
    int64 p1_row = (int64)0;
    float64 sw_v = (float64)0.0f;
    int64 cur_pos = (int64)0;

    if (N == 1 && K <= 8) {
        // Ultra-fast O(K) intra-group-0 (lanes 0..7) ascending sort: 3 shuffles vs 6 full 64-lane reductions!
        int64 rem_loc = rt_vlm_idx[0] - (int64)e_start;
        const float64 w0 = rt_vlm_w[0];
        const bool64 in_loc = v_i32_cmp_geq_b(rem_loc, 0) & v_i32_cmp_less_b(rem_loc, e_local) &
                              v_i32_cmp_less_b(lanes, K);
        rem_loc = v_i32_mov_vb(rem_loc, 0, (int64)1000000, in_loc, 0);
#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int64 mn = rt_g0_min_i32(rem_loc, m4, m2, m1);
            const bool64 valid = v_i32_cmp_less_b(mn, (int64)1000000);
            const bool64 eq = valid & v_i32_cmp_eq_b(rem_loc, mn);
            const int64 win_lane = rt_g0_min_i32(v_i32_mov_vb(lanes, 0, (int64)1000000, eq, 0), m4, m2, m1);
            const bool64 is_win = valid & v_i32_cmp_eq_b(lanes, win_lane);
            const float64 w_hit = rt_g0_sum_f32(v_f32_mov_vb(w0, 0, (float64)0.0f, is_win, 0), m4, m2, m1);
            rem_loc = v_i32_mov_vb((int64)1000000, 0, rem_loc, is_win, 0);
            const bool64 do_wr = valid & v_i32_cmp_eq_b(lanes, cur_pos);
            p1_exp = v_i32_mov_vb(mn, 0, p1_exp, do_wr, 0);
            sw_v = v_f32_mov_vb(w_hit, 0, sw_v, do_wr, 0);
            cur_pos = cur_pos + v_i32_mov_vb((int64)1, 0, (int64)0, valid, 0);
        }
    } else {
#pragma nounroll
        for (int e = 0; e < e_local; ++e) {
            const int64 target_e = (int64)(e_start + e);
#pragma nounroll
            for (int r = 0; r < N; ++r) {
                const int64 idx_v = rt_vlm_idx[r];
                const float64 w_v = rt_vlm_w[r];
                const bool64 hit = v_i32_cmp_eq_b(idx_v, target_e) & v_i32_cmp_less_b(lanes, K);
                const float64 has_hit = rt_row_sum_f32_m(v_f32_mov_vb((float64)1.0f, 0, (float64)0.0f, hit, 0), m4, m2, m1);
                const float64 w_hit = rt_row_sum_f32_m(v_f32_mov_vb(w_v, 0, (float64)0.0f, hit, 0), m4, m2, m1);
                const bool64 matched = v_f32_cmp_grt_b(has_hit, 0.5f);
                const bool64 do_wr = matched & v_i32_cmp_eq_b(lanes, cur_pos);
                p1_exp = v_i32_mov_vb((int64)e, 0, p1_exp, do_wr, 0);
                p1_row = v_i32_mov_vb((int64)r, 0, p1_row, do_wr, 0);
                sw_v = v_f32_mov_vb(w_hit, 0, sw_v, do_wr, 0);
                cur_pos = cur_pos + v_i32_sel_grt_f32_b(has_hit, 0.5f, 1, 0);
            }
        }
    }

    const int64 used_v = v_i32_min_b(cur_pos, (int64)S);
    v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, plan1, used_v, 0, 0);
    v_i32_st_tnsr_partial((int5){1, 0, 0, 0, 0}, plan1, p1_exp, S - 1, 0);
    v_i32_st_tnsr_partial((int5){1 + S, 0, 0, 0, 0}, plan1, p1_row, S - 1, 0);
    v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, plan2, used_v, 0, 0);
    v_i32_st_tnsr_partial((int5){1, 0, 0, 0, 0}, plan2, p1_exp, S - 1, 0);
    v_i32_st_tnsr_partial((int5){1 + S, 0, 0, 0, 0}, plan2, lanes, S - 1, 0);
    v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, slot_w, sw_v, S - 1, 0);
}

static inline void build_local_plan(tensor row_mask, tensor topk_idx, tensor topk_w,
                                    tensor plan1, tensor plan2, tensor slot_w,
                                    int N, int K, int e_start, int e_local, int use_row_mask) {
    const int S = get_dim_size(slot_w, 0);
    int off[RT_MAX_LOCAL + 2];
#pragma nounroll
    for (int e = 0; e <= e_local; ++e) off[e] = 0;

#pragma nounroll
    for (int r = 0; r < N; ++r) {
        if (use_row_mask && s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, row_mask)) < 0) continue;
#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int loc = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, topk_idx)) - e_start;
            const int b = ((unsigned int)loc < (unsigned int)e_local) ? loc : e_local;
            off[b] += 1;
        }
    }

    int cur = 0;
#pragma nounroll
    for (int e = 0; e <= e_local; ++e) {
        const int c = off[e];
        off[e] = cur;
        cur += c;
    }
    const int total_local = off[e_local];
    const int used = (total_local < S) ? total_local : S;
    v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, plan1, (int64)used, 0, 0);
    v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, plan2, (int64)used, 0, 0);

    const int clamp_e = (e_local > 0) ? (e_local - 1) : 0;
#pragma nounroll
    for (int r = 0; r < N; ++r) {
        if (use_row_mask && s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, row_mask)) < 0) continue;
#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int loc = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, topk_idx)) - e_start;
            const int is_loc = ((unsigned int)loc < (unsigned int)e_local);
            const int b = is_loc ? loc : e_local;
            const int pos = off[b];
            off[b] = pos + 1;
            if (pos < S) {
                const int exp_clamped = is_loc ? loc : clamp_e;
                const float w = (is_loc && pos < used)
                                    ? s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, topk_w))
                                    : 0.0f;
                v_i32_st_tnsr_partial((int5){1 + pos, 0, 0, 0, 0}, plan1, (int64)exp_clamped, 0, 0);
                v_i32_st_tnsr_partial((int5){1 + S + pos, 0, 0, 0, 0}, plan1, (int64)r, 0, 0);
                v_i32_st_tnsr_partial((int5){1 + pos, 0, 0, 0, 0}, plan2, (int64)exp_clamped, 0, 0);
                v_i32_st_tnsr_partial((int5){1 + S + pos, 0, 0, 0, 0}, plan2, (int64)pos, 0, 0);
                v_f32_st_tnsr_partial((int5){pos, 0, 0, 0, 0}, slot_w, (float64)w, 0, 0);
            }
        }
    }

    const int filled = (cur < S) ? cur : S;
#pragma nounroll
    for (int pos = filled; pos < S; ++pos) {
        v_i32_st_tnsr_partial((int5){1 + pos, 0, 0, 0, 0}, plan1, (int64)clamp_e, 0, 0);
        v_i32_st_tnsr_partial((int5){1 + S + pos, 0, 0, 0, 0}, plan1, (int64)0, 0, 0);
        v_i32_st_tnsr_partial((int5){1 + pos, 0, 0, 0, 0}, plan2, (int64)clamp_e, 0, 0);
        v_i32_st_tnsr_partial((int5){1 + S + pos, 0, 0, 0, 0}, plan2, (int64)pos, 0, 0);
        v_f32_st_tnsr_partial((int5){pos, 0, 0, 0, 0}, slot_w, (float64)0.0f, 0, 0);
    }
}
#endif

void main(tensor logits, tensor bias, tensor topk_idx, tensor topk_w,
          tensor plan1, tensor plan2, tensor slot_w,
          float inv_gate_temp, float route_scale, int e_start, int e_local,
          int n_groups, int topk_groups, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int E = get_dim_size(logits, 0);
    const int N = get_dim_size(topk_idx, 1);
    const int K = get_dim_size(topk_idx, 0);

    const int score_is_sigmoid = flags & 1;
    const int norm_prob = (flags >> 1) & 1;
    const int logits_bf16 = (flags >> 4) & 1;
#ifdef RT_DSV41_MODE0_ONLY
    (void)plan1; (void)plan2; (void)slot_w; (void)N; (void)e_start; (void)e_local;
#pragma nounroll
    for (int r = start[1]; r < end[1]; ++r) {
        route_one_token(logits, bias, topk_idx, topk_w, r, E, K, inv_gate_temp, route_scale,
                        n_groups, topk_groups, score_is_sigmoid, norm_prob, logits_bf16, 0);
    }
#else
    const int fused_plan = (flags >> 2) & 1;
    const int plan_only = (flags >> 3) & 1;
    const int use_row_mask = plan_only && ((flags >> 5) & 1);

    const int S_slots = (fused_plan || plan_only) ? get_dim_size(slot_w, 0) : 0;
    const int use_vrf_fused = fused_plan && !plan_only && (N <= RT_MAX_FUSED_N) && (S_slots <= 64);

    if (!plan_only && (!fused_plan || start[1] == 0)) {
        const int r_beg = fused_plan ? 0 : start[1];
        const int r_end = fused_plan ? N : end[1];
#pragma nounroll
        for (int r = r_beg; r < r_end; ++r) {
            route_one_token(logits, bias, topk_idx, topk_w, r, E, K, inv_gate_temp, route_scale,
                            n_groups, topk_groups, score_is_sigmoid, norm_prob, logits_bf16, use_vrf_fused);
        }
    }
    if (use_vrf_fused && start[1] == 0) {
        build_local_plan_vrf(plan1, plan2, slot_w, N, K, e_start, e_local);
    } else if ((fused_plan || plan_only) && start[1] == 0) {
        build_local_plan(logits, topk_idx, topk_w, plan1, plan2, slot_w, N, K, e_start, e_local, use_row_mask);
    }
#endif
}
