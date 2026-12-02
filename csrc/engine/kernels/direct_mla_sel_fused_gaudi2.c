// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Zero-Spill Fused 64-Head Sparse & Dense MLA Softmax
// & Token-Outer Fused PV Finalize + Inverse RoPE (`direct_mla_sel_fused_gaudi2.c`).
//
// Supports small (<8 KiB) I-cache-hot split ELFs via `-DFSEL_MODE_MASK=...`:
//   bit 0 (mode 0): 4-head interleaved joint Win-256 + Sel-512 FP8 Softmax (`direct_fsel_m0`)
//   bit 1 (mode 1): 2-head unrolled PV Finalize + InvRoPE (with `pv_scale == 0.0f` Win-Only fast path) (`direct_fsel_m1`)
//   bit 2 (mode 2): Fused Q RoPE (in-place BF16) + Static FP8 Cast (`direct_fsel_m23`)
//   bit 3 (mode 3): Fused 16-head wqb DQ (SRAM) + Q RoPE + Static FP8 Cast -> HBM (`direct_fsel_m23`)
//   bit 4 (mode 4): 4-head interleaved joint Win-256 + Comp-512 BF16 Softmax (`direct_fsel_m4`)
//   bit 5 (mode 5): 4-head interleaved Win-256 ONLY BF16 Softmax (`direct_fsel_m5`)
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef FSEL_MODE_MASK
#define FSEL_MODE_MASK 0x3f
#endif

#define FSEL_ROPE_WR_HI (SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

#if (FSEL_MODE_MASK & 0x31)
__local__ bfloat128 fsel_sw[8];     // 4 heads x 2 win vecs = 2 KiB
__local__ ushort128 fsel_mk[6];     // 2 win_mask + 4 sel/comp_mask = 1.5 KiB
__local__ float64 fsel_m[4];        // 4 heads joint max = 1 KiB
__local__ float64 fsel_sink_e[4];   // 4 heads exp(sink - m) = 1 KiB
__local__ float64 fsel_sum[4];      // 4 heads pre-reduction sums = 1 KiB
__local__ float64 fsel_sink_v[8];   // 1-load 64-head attn_sink VLM group table = 2 KiB
#endif
#if (FSEL_MODE_MASK & 0x11)
__local__ bfloat128 fsel_ss[16];    // 4 heads x 4 sel/comp vecs = 4 KiB
#endif
#if (FSEL_MODE_MASK & (1 << 3))
#if (FSEL_MODE_MASK == 12)
__local__ float64 fsel_qbs[256];    // Split m23 ELF: up to 32 heads x 8 float64 = 64 KiB VLM
#else
__local__ float64 fsel_qbs[128];    // Monolithic fallback: 16 heads x 8 float64 = 32 KiB VLM
#endif
#endif

#define FSEL_ROW_MAX4(V0, V1, V2, V3, C4, C2, C1) do {                                                          \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0)));       \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1)));       \
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2)));       \
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3)));       \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0)));       \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1)));       \
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2)));       \
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3)));       \
    (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0)));                          \
    (V1) = v_f32_max_b((V1), v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1)));                          \
    (V2) = v_f32_max_b((V2), v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2)));                          \
    (V3) = v_f32_max_b((V3), v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3)));                          \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C4), 0, (V0)));                                             \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C4), 0, (V1)));                                             \
    (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (C4), 0, (V2)));                                             \
    (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (C4), 0, (V3)));                                             \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C2), 0, (V0)));                                             \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C2), 0, (V1)));                                             \
    (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (C2), 0, (V2)));                                             \
    (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (C2), 0, (V3)));                                             \
    (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (C1), 0, (V0)));                                             \
    (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (C1), 0, (V1)));                                             \
    (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (C1), 0, (V2)));                                             \
    (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (C1), 0, (V3)));                                             \
} while (0)

#define FSEL_ROW_SUM4(V0, V1, V2, V3, C4, C2, C1) do {                                                          \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                         \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                         \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                         \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                         \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                         \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                         \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                         \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                         \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                            \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                            \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                            \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                            \
    (V0) += v_f32_shuffle_b((V0), (C4), 0, (V0));                                                               \
    (V1) += v_f32_shuffle_b((V1), (C4), 0, (V1));                                                               \
    (V2) += v_f32_shuffle_b((V2), (C4), 0, (V2));                                                               \
    (V3) += v_f32_shuffle_b((V3), (C4), 0, (V3));                                                               \
    (V0) += v_f32_shuffle_b((V0), (C2), 0, (V0));                                                               \
    (V1) += v_f32_shuffle_b((V1), (C2), 0, (V1));                                                               \
    (V2) += v_f32_shuffle_b((V2), (C2), 0, (V2));                                                               \
    (V3) += v_f32_shuffle_b((V3), (C2), 0, (V3));                                                               \
    (V0) += v_f32_shuffle_b((V0), (C1), 0, (V0));                                                               \
    (V1) += v_f32_shuffle_b((V1), (C1), 0, (V1));                                                               \
    (V2) += v_f32_shuffle_b((V2), (C1), 0, (V2));                                                               \
    (V3) += v_f32_shuffle_b((V3), (C1), 0, (V3));                                                               \
} while (0)

// 2-iter FMA NR reciprocal (~3.7e-6 rel err).
#define FSEL_RCP4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                                          \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64((V0)));                                               \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64((V1)));                                               \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64((V2)));                                               \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64((V3)));                                               \
    e0_ = e0_ * v_f32_mac_b(-(V0), e0_, (float64)2.0f);                                                         \
    e1_ = e1_ * v_f32_mac_b(-(V1), e1_, (float64)2.0f);                                                         \
    e2_ = e2_ * v_f32_mac_b(-(V2), e2_, (float64)2.0f);                                                         \
    e3_ = e3_ * v_f32_mac_b(-(V3), e3_, (float64)2.0f);                                                         \
    (O0) = e0_ * v_f32_mac_b(-(V0), e0_, (float64)2.0f);                                                        \
    (O1) = e1_ * v_f32_mac_b(-(V1), e1_, (float64)2.0f);                                                        \
    (O2) = e2_ * v_f32_mac_b(-(V2), e2_, (float64)2.0f);                                                        \
    (O3) = e3_ * v_f32_mac_b(-(V3), e3_, (float64)2.0f);                                                        \
} while (0)

// Magic-bias (0 convert ops) + degree-3 minimax 2^x (exact 2^0=1.0, <1.5e-4 rel err).
#define FSEL_EXP2_4(T0, T1, T2, T3, O0, O1, O2, O3) do {                                                \
    const float64 tc0_ = v_f32_max_b((T0), 0.0f);                                                       \
    const float64 tc1_ = v_f32_max_b((T1), 0.0f);                                                       \
    const float64 tc2_ = v_f32_max_b((T2), 0.0f);                                                       \
    const float64 tc3_ = v_f32_max_b((T3), 0.0f);                                                       \
    const float64 z0_ = tc0_ + 12582912.0f;                                                             \
    const float64 z1_ = tc1_ + 12582912.0f;                                                             \
    const float64 z2_ = tc2_ + 12582912.0f;                                                             \
    const float64 z3_ = tc3_ + 12582912.0f;                                                             \
    const float64 f0_ = tc0_ - (z0_ - 12582912.0f);                                                     \
    const float64 f1_ = tc1_ - (z1_ - 12582912.0f);                                                     \
    const float64 f2_ = tc2_ - (z2_ - 12582912.0f);                                                     \
    const float64 f3_ = tc3_ - (z3_ - 12582912.0f);                                                     \
    float64 p0_ = v_f32_mac_b(f0_, 0.0555041087f, (float64)0.2426310393f);                              \
    float64 p1_ = v_f32_mac_b(f1_, 0.0555041087f, (float64)0.2426310393f);                              \
    float64 p2_ = v_f32_mac_b(f2_, 0.0555041087f, (float64)0.2426310393f);                              \
    float64 p3_ = v_f32_mac_b(f3_, 0.0555041087f, (float64)0.2426310393f);                              \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)0.6931471806f);                                                \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)0.6931471806f);                                                \
    p2_ = v_f32_mac_b(p2_, f2_, (float64)0.6931471806f);                                                \
    p3_ = v_f32_mac_b(p3_, f3_, (float64)0.6931471806f);                                                \
    const int64 b0_ = as_int64(z0_) << 23;                                                              \
    const int64 b1_ = as_int64(z1_) << 23;                                                              \
    const int64 b2_ = as_int64(z2_) << 23;                                                              \
    const int64 b3_ = as_int64(z3_) << 23;                                                              \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)1.0f);                                                         \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)1.0f);                                                         \
    p2_ = v_f32_mac_b(p2_, f2_, (float64)1.0f);                                                         \
    p3_ = v_f32_mac_b(p3_, f3_, (float64)1.0f);                                                         \
    (O0) = p0_ * as_float64(b0_);                                                                       \
    (O1) = p1_ * as_float64(b1_);                                                                       \
    (O2) = p2_ * as_float64(b2_);                                                                       \
    (O3) = p3_ * as_float64(b3_);                                                                       \
} while (0)

// 8-way interleaved degree-2 minimax magic-bias 2^x on [-0.5, 0.5] (exact 2^0=1.0, max_rel_err=0.197%).
#define FSEL_EXP2_8_D2(T0, T1, T2, T3, T4, T5, T6, T7, O0, O1, O2, O3, O4, O5, O6, O7) do {            \
    const float64 tc0_ = v_f32_max_b((T0), 0.0f);                                                       \
    const float64 tc1_ = v_f32_max_b((T1), 0.0f);                                                       \
    const float64 tc2_ = v_f32_max_b((T2), 0.0f);                                                       \
    const float64 tc3_ = v_f32_max_b((T3), 0.0f);                                                       \
    const float64 tc4_ = v_f32_max_b((T4), 0.0f);                                                       \
    const float64 tc5_ = v_f32_max_b((T5), 0.0f);                                                       \
    const float64 tc6_ = v_f32_max_b((T6), 0.0f);                                                       \
    const float64 tc7_ = v_f32_max_b((T7), 0.0f);                                                       \
    const float64 z0_ = tc0_ + 12582912.0f;                                                             \
    const float64 z1_ = tc1_ + 12582912.0f;                                                             \
    const float64 z2_ = tc2_ + 12582912.0f;                                                             \
    const float64 z3_ = tc3_ + 12582912.0f;                                                             \
    const float64 z4_ = tc4_ + 12582912.0f;                                                             \
    const float64 z5_ = tc5_ + 12582912.0f;                                                             \
    const float64 z6_ = tc6_ + 12582912.0f;                                                             \
    const float64 z7_ = tc7_ + 12582912.0f;                                                             \
    const float64 f0_ = tc0_ - (z0_ - 12582912.0f);                                                     \
    const float64 f1_ = tc1_ - (z1_ - 12582912.0f);                                                     \
    const float64 f2_ = tc2_ - (z2_ - 12582912.0f);                                                     \
    const float64 f3_ = tc3_ - (z3_ - 12582912.0f);                                                     \
    const float64 f4_ = tc4_ - (z4_ - 12582912.0f);                                                     \
    const float64 f5_ = tc5_ - (z5_ - 12582912.0f);                                                     \
    const float64 f6_ = tc6_ - (z6_ - 12582912.0f);                                                     \
    const float64 f7_ = tc7_ - (z7_ - 12582912.0f);                                                     \
    const int64 b0_ = as_int64(z0_) << 23;                                                              \
    const int64 b1_ = as_int64(z1_) << 23;                                                              \
    const int64 b2_ = as_int64(z2_) << 23;                                                              \
    const int64 b3_ = as_int64(z3_) << 23;                                                              \
    const int64 b4_ = as_int64(z4_) << 23;                                                              \
    const int64 b5_ = as_int64(z5_) << 23;                                                              \
    const int64 b6_ = as_int64(z6_) << 23;                                                              \
    const int64 b7_ = as_int64(z7_) << 23;                                                              \
    float64 p0_ = v_f32_mac_b(f0_, 0.240000f, (float64)0.703000f);                                      \
    float64 p1_ = v_f32_mac_b(f1_, 0.240000f, (float64)0.703000f);                                      \
    float64 p2_ = v_f32_mac_b(f2_, 0.240000f, (float64)0.703000f);                                      \
    float64 p3_ = v_f32_mac_b(f3_, 0.240000f, (float64)0.703000f);                                      \
    float64 p4_ = v_f32_mac_b(f4_, 0.240000f, (float64)0.703000f);                                      \
    float64 p5_ = v_f32_mac_b(f5_, 0.240000f, (float64)0.703000f);                                      \
    float64 p6_ = v_f32_mac_b(f6_, 0.240000f, (float64)0.703000f);                                      \
    float64 p7_ = v_f32_mac_b(f7_, 0.240000f, (float64)0.703000f);                                      \
    p0_ = v_f32_mac_b(p0_, f0_, (float64)1.0f);                                                         \
    p1_ = v_f32_mac_b(p1_, f1_, (float64)1.0f);                                                         \
    p2_ = v_f32_mac_b(p2_, f2_, (float64)1.0f);                                                         \
    p3_ = v_f32_mac_b(p3_, f3_, (float64)1.0f);                                                         \
    p4_ = v_f32_mac_b(p4_, f4_, (float64)1.0f);                                                         \
    p5_ = v_f32_mac_b(p5_, f5_, (float64)1.0f);                                                         \
    p6_ = v_f32_mac_b(p6_, f6_, (float64)1.0f);                                                         \
    p7_ = v_f32_mac_b(p7_, f7_, (float64)1.0f);                                                         \
    (O0) = p0_ * as_float64(b0_);                                                                       \
    (O1) = p1_ * as_float64(b1_);                                                                       \
    (O2) = p2_ * as_float64(b2_);                                                                       \
    (O3) = p3_ * as_float64(b3_);                                                                       \
    (O4) = p4_ * as_float64(b4_);                                                                       \
    (O5) = p5_ * as_float64(b5_);                                                                       \
    (O6) = p6_ * as_float64(b6_);                                                                       \
    (O7) = p7_ * as_float64(b7_);                                                                       \
} while (0)

// 1-load 256B vector attn_sink -> 8-group VLM table (eliminates 64 serialized HBM scalar stalls).
#define FSEL_LOAD_SINK_V(T4, NHEADS, LANES_U) do {                                                          \
    const float64 vs_ = ((NHEADS) >= 64)                                                                    \
        ? v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, (T4))                                                      \
        : v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, (T4), (NHEADS) - 1, 0, 0, (float64)0.0f);          \
    const float64 sd0_ = v_f32_mov_dual_group_all_b(vs_, DM_ALL_MASK, 0, 0, 0, 0, DM_ALL_DG, vs_);          \
    const float64 sd1_ = v_f32_mov_dual_group_all_b(vs_, DM_ALL_MASK, 1, 1, 1, 1, DM_ALL_DG, vs_);          \
    const float64 sd2_ = v_f32_mov_dual_group_all_b(vs_, DM_ALL_MASK, 2, 2, 2, 2, DM_ALL_DG, vs_);          \
    const float64 sd3_ = v_f32_mov_dual_group_all_b(vs_, DM_ALL_MASK, 3, 3, 3, 3, DM_ALL_DG, vs_);          \
    const float64 sw0_ = v_f32_mov_group_b(sd0_, DM_ALL_MASK, DM_SWAP_GRP, sd0_);                           \
    const float64 sw1_ = v_f32_mov_group_b(sd1_, DM_ALL_MASK, DM_SWAP_GRP, sd1_);                           \
    const float64 sw2_ = v_f32_mov_group_b(sd2_, DM_ALL_MASK, DM_SWAP_GRP, sd2_);                           \
    const float64 sw3_ = v_f32_mov_group_b(sd3_, DM_ALL_MASK, DM_SWAP_GRP, sd3_);                           \
    const bool64 is_g0_ = v_u32_cmp_eq_b((LANES_U) & 8u, 0u);                                               \
    fsel_sink_v[0] = v_f32_mov_vb(sd0_, 0, sw0_, is_g0_, 0);                                                \
    fsel_sink_v[1] = v_f32_mov_vb(sw0_, 0, sd0_, is_g0_, 0);                                                \
    fsel_sink_v[2] = v_f32_mov_vb(sd1_, 0, sw1_, is_g0_, 0);                                                \
    fsel_sink_v[3] = v_f32_mov_vb(sw1_, 0, sd1_, is_g0_, 0);                                                \
    fsel_sink_v[4] = v_f32_mov_vb(sd2_, 0, sw2_, is_g0_, 0);                                                \
    fsel_sink_v[5] = v_f32_mov_vb(sw2_, 0, sd2_, is_g0_, 0);                                                \
    fsel_sink_v[6] = v_f32_mov_vb(sd3_, 0, sw3_, is_g0_, 0);                                                \
    fsel_sink_v[7] = v_f32_mov_vb(sw3_, 0, sd3_, is_g0_, 0);                                                \
} while (0)

#define FSEL_GET_SINK4(H0, SK0, SK1, SK2, SK3) do {                                                         \
    const float64 gv_ = fsel_sink_v[(H0) >> 3];                                                             \
    const unsigned int sb_ = (unsigned int)((H0) & 4);                                                      \
    const uint64 u0_ = (uint64)(((sb_ + 0u) | 0x80u) * 0x01010101u);                                        \
    const uint64 u1_ = (uint64)(((sb_ + 1u) | 0x80u) * 0x01010101u);                                        \
    const uint64 u2_ = (uint64)(((sb_ + 2u) | 0x80u) * 0x01010101u);                                        \
    const uint64 u3_ = (uint64)(((sb_ + 3u) | 0x80u) * 0x01010101u);                                        \
    (SK0) = v_f32_shuffle_b(gv_, *((const uchar256*)&u0_), 0, gv_);                                         \
    (SK1) = v_f32_shuffle_b(gv_, *((const uchar256*)&u1_), 0, gv_);                                         \
    (SK2) = v_f32_shuffle_b(gv_, *((const uchar256*)&u2_), 0, gv_);                                         \
    (SK3) = v_f32_shuffle_b(gv_, *((const uchar256*)&u3_), 0, gv_);                                         \
} while (0)

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          tensor t5, tensor t6, tensor t7, tensor t8, tensor t9,
          float srf0, float srf1, int cfg) {
    (void)t0; (void)t1; (void)t2; (void)t3; (void)t4;
    (void)t5; (void)t6; (void)t7; (void)t8; (void)t9;
    (void)srf0; (void)srf1;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int mode = cfg & 0xff;
    const int n_heads = (cfg >> 8) & 0xff;
    const int n_groups = (cfg >> 16) & 0xff;
    const int h_per_g = n_heads / n_groups;
    (void)mode; (void)n_heads; (void)n_groups; (void)h_per_g;

#if (FSEL_MODE_MASK & (1 << 0))
    if (mode == 0) {
        // ---- Mode 0: 4-Head Interleaved Zero-Spill Fused Joint Win-256 + Sel-512 FP8 Softmax ----
        const float scale_w = srf0;
        const float scale_s = srf1;
        const float kl_w = scale_w * 1.44269504088896341f;
        const float kl_s = scale_s * 1.44269504088896341f;
        const ushort128 ninf_u16 = (unsigned short)0xff80u;
        const ushort128 mask_thr_u16 = (unsigned short)0xe000u;
        const uint64 lanes_full = read_lane_id_4b_b();
        const uint64 lanes4 = lanes_full & 7u;
        const uint64 c4_u = ((lanes4 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((lanes4 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((lanes4 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 c4 = *((const uchar256*)&c4_u);
        const uchar256 c2 = *((const uchar256*)&c2_u);
        const uchar256 c1 = *((const uchar256*)&c1_u);

        FSEL_LOAD_SINK_V(t4, n_heads, lanes_full);

        for (int item = start[1]; item < end[1]; ++item) {
            const int q = item / n_groups;
            const int g = item - q * n_groups;
            const int h_beg = g * h_per_g;
            const int h_end = h_beg + h_per_g;
            const int row_base = q * n_heads;

            fsel_mk[0] = v_u16_ld_tnsr_b((int5){0, q, 0, 0, 0}, t2);
            fsel_mk[1] = v_u16_ld_tnsr_b((int5){128, q, 0, 0, 0}, t2);
            fsel_mk[2] = v_u16_ld_tnsr_b((int5){0, q, 0, 0, 0}, t3);
            fsel_mk[3] = v_u16_ld_tnsr_b((int5){128, q, 0, 0, 0}, t3);
            fsel_mk[4] = v_u16_ld_tnsr_b((int5){256, q, 0, 0, 0}, t3);
            fsel_mk[5] = v_u16_ld_tnsr_b((int5){384, q, 0, 0, 0}, t3);

            int h0 = h_beg;
#pragma nounroll
            for (; h0 + 3 < h_end; h0 += 4) {
                const ushort128 mk0 = fsel_mk[0], mk1 = fsel_mk[1];
                const ushort128 mk2 = fsel_mk[2], mk3 = fsel_mk[3], mk4 = fsel_mk[4], mk5 = fsel_mk[5];
#pragma nounroll
                for (int k = 0; k < 4; k += 2) {
                    const int ra = row_base + h0 + k;
                    const int rb = ra + 1;
                    const ushort128 wa0 = v_u16_sel_geq_u16_b(mk0, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, ra, 0, 0, 0}, t0));
                    const ushort128 wa1 = v_u16_sel_geq_u16_b(mk1, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, ra, 0, 0, 0}, t0));
                    const ushort128 wb0 = v_u16_sel_geq_u16_b(mk0, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, rb, 0, 0, 0}, t0));
                    const ushort128 wb1 = v_u16_sel_geq_u16_b(mk1, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, rb, 0, 0, 0}, t0));
                    const bfloat128 bwa0 = *((const bfloat128*)&wa0), bwa1 = *((const bfloat128*)&wa1);
                    const bfloat128 bwb0 = *((const bfloat128*)&wb0), bwb1 = *((const bfloat128*)&wb1);
                    fsel_sw[2 * k + 0] = bwa0; fsel_sw[2 * k + 1] = bwa1;
                    fsel_sw[2 * k + 2] = bwb0; fsel_sw[2 * k + 3] = bwb1;
                    const float64_pair_t mwfa = v_convert_bf16_to_f32_all_b(v_bf16_max_b(bwa0, bwa1));
                    const float64_pair_t mwfb = v_convert_bf16_to_f32_all_b(v_bf16_max_b(bwb0, bwb1));
                    const float64 mwa = v_f32_max_b(mwfa.v1, mwfa.v2) * scale_w;
                    const float64 mwb = v_f32_max_b(mwfb.v1, mwfb.v2) * scale_w;

                    const ushort128 sa0 = v_u16_sel_geq_u16_b(mk2, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, ra, 0, 0, 0}, t1));
                    const ushort128 sa1 = v_u16_sel_geq_u16_b(mk3, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, ra, 0, 0, 0}, t1));
                    const ushort128 sa2 = v_u16_sel_geq_u16_b(mk4, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){256, ra, 0, 0, 0}, t1));
                    const ushort128 sa3 = v_u16_sel_geq_u16_b(mk5, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){384, ra, 0, 0, 0}, t1));
                    const ushort128 sb0 = v_u16_sel_geq_u16_b(mk2, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, rb, 0, 0, 0}, t1));
                    const ushort128 sb1 = v_u16_sel_geq_u16_b(mk3, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, rb, 0, 0, 0}, t1));
                    const ushort128 sb2 = v_u16_sel_geq_u16_b(mk4, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){256, rb, 0, 0, 0}, t1));
                    const ushort128 sb3 = v_u16_sel_geq_u16_b(mk5, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){384, rb, 0, 0, 0}, t1));
                    const bfloat128 bsa0 = *((const bfloat128*)&sa0), bsa1 = *((const bfloat128*)&sa1);
                    const bfloat128 bsa2 = *((const bfloat128*)&sa2), bsa3 = *((const bfloat128*)&sa3);
                    const bfloat128 bsb0 = *((const bfloat128*)&sb0), bsb1 = *((const bfloat128*)&sb1);
                    const bfloat128 bsb2 = *((const bfloat128*)&sb2), bsb3 = *((const bfloat128*)&sb3);
                    fsel_ss[4 * k + 0] = bsa0; fsel_ss[4 * k + 1] = bsa1;
                    fsel_ss[4 * k + 2] = bsa2; fsel_ss[4 * k + 3] = bsa3;
                    fsel_ss[4 * k + 4] = bsb0; fsel_ss[4 * k + 5] = bsb1;
                    fsel_ss[4 * k + 6] = bsb2; fsel_ss[4 * k + 7] = bsb3;
                    const float64_pair_t msfa = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_max_b(bsa0, bsa1), v_bf16_max_b(bsa2, bsa3)));
                    const float64_pair_t msfb = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_max_b(bsb0, bsb1), v_bf16_max_b(bsb2, bsb3)));
                    const float64 msa = v_f32_max_b(msfa.v1, msfa.v2) * scale_s;
                    const float64 msb = v_f32_max_b(msfb.v1, msfb.v2) * scale_s;
                    fsel_m[k + 0] = v_f32_max_b(mwa, msa);
                    fsel_m[k + 1] = v_f32_max_b(mwb, msb);
                }
                float64 mv0 = fsel_m[0], mv1 = fsel_m[1], mv2 = fsel_m[2], mv3 = fsel_m[3];
                FSEL_ROW_MAX4(mv0, mv1, mv2, mv3, c4, c2, c1);
                float64 sk0, sk1, sk2, sk3;
                FSEL_GET_SINK4(h0, sk0, sk1, sk2, sk3);
                mv0 = v_f32_max_b(mv0, v_f32_max_b(sk0, -1.0e30f));
                mv1 = v_f32_max_b(mv1, v_f32_max_b(sk1, -1.0e30f));
                mv2 = v_f32_max_b(mv2, v_f32_max_b(sk2, -1.0e30f));
                mv3 = v_f32_max_b(mv3, v_f32_max_b(sk3, -1.0e30f));
                fsel_m[0] = mv0; fsel_m[1] = mv1; fsel_m[2] = mv2; fsel_m[3] = mv3;

                float64 se0, se1, se2, se3;
                FSEL_EXP2_4(v_f32_mac_b(sk0 - mv0, 1.44269504088896341f, (float64)127.0f),
                            v_f32_mac_b(sk1 - mv1, 1.44269504088896341f, (float64)127.0f),
                            v_f32_mac_b(sk2 - mv2, 1.44269504088896341f, (float64)127.0f),
                            v_f32_mac_b(sk3 - mv3, 1.44269504088896341f, (float64)127.0f),
                            se0, se1, se2, se3);
                fsel_sink_e[0] = se0; fsel_sink_e[1] = se1; fsel_sink_e[2] = se2; fsel_sink_e[3] = se3;

#pragma nounroll
                for (int k = 0; k < 4; k += 2) {
                    const int ra = row_base + h0 + k;
                    const int rb = ra + 1;
                    const float64 nba = v_f32_mac_b(fsel_m[k + 0], -1.44269504088896341f, (float64)127.0f);
                    const float64 nbb = v_f32_mac_b(fsel_m[k + 1], -1.44269504088896341f, (float64)127.0f);
                    const float64_pair_t fa0 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 0]);
                    const float64_pair_t fa1 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 1]);
                    const float64_pair_t fb0 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 2]);
                    const float64_pair_t fb1 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 3]);
                    float64 pa0e, pa0o, pa1e, pa1o, pb0e, pb0o, pb1e, pb1o;
                    FSEL_EXP2_8_D2(v_f32_mac_b(fa0.v1, kl_w, nba), v_f32_mac_b(fa0.v2, kl_w, nba),
                                   v_f32_mac_b(fa1.v1, kl_w, nba), v_f32_mac_b(fa1.v2, kl_w, nba),
                                   v_f32_mac_b(fb0.v1, kl_w, nbb), v_f32_mac_b(fb0.v2, kl_w, nbb),
                                   v_f32_mac_b(fb1.v1, kl_w, nbb), v_f32_mac_b(fb1.v2, kl_w, nbb),
                                   pa0e, pa0o, pa1e, pa1o, pb0e, pb0o, pb1e, pb1o);
                    fsel_sum[k + 0] = (pa0e + pa0o) + (pa1e + pa1o);
                    fsel_sum[k + 1] = (pb0e + pb0o) + (pb1e + pb1o);
                    v_bf16_st_tnsr((int5){0,   ra, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pa0e, pa0o}));
                    v_bf16_st_tnsr((int5){128, ra, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pa1e, pa1o}));
                    v_bf16_st_tnsr((int5){0,   rb, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pb0e, pb0o}));
                    v_bf16_st_tnsr((int5){128, rb, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pb1e, pb1o}));
                }
#pragma nounroll
                for (int k = 0; k < 4; ++k) {
                    const int r = row_base + h0 + k;
                    const float64 prev_sum = fsel_sum[k];
                    const float64 nb_s = v_f32_mac_b(fsel_m[k], -1.44269504088896341f, (float64)134.0f);
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(fsel_ss[4 * k + 0]);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(fsel_ss[4 * k + 1]);
                    const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(fsel_ss[4 * k + 2]);
                    const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(fsel_ss[4 * k + 3]);
                    float64 p0e, p0o, p1e, p1o, p2e, p2o, p3e, p3o;
                    FSEL_EXP2_8_D2(v_f32_mac_b(f0.v1, kl_s, nb_s), v_f32_mac_b(f0.v2, kl_s, nb_s),
                                   v_f32_mac_b(f1.v1, kl_s, nb_s), v_f32_mac_b(f1.v2, kl_s, nb_s),
                                   v_f32_mac_b(f2.v1, kl_s, nb_s), v_f32_mac_b(f2.v2, kl_s, nb_s),
                                   v_f32_mac_b(f3.v1, kl_s, nb_s), v_f32_mac_b(f3.v2, kl_s, nb_s),
                                   p0e, p0o, p1e, p1o, p2e, p2o, p3e, p3o);
                    const float64 ss_sum = ((p0e + p0o) + (p1e + p1o)) + ((p2e + p2o) + (p3e + p3o));
                    v_f8_st_tnsr((int5){0,   r, 0, 0, 0}, t6, dm_f32_interleaved_to_f8_256(p0e, p0o, p1e, p1o));
                    v_f8_st_tnsr((int5){256, r, 0, 0, 0}, t6, dm_f32_interleaved_to_f8_256(p2e, p2o, p3e, p3o));
                    fsel_sum[k] = v_f32_mac_b(ss_sum, 0.0078125f, prev_sum);
                }

                float64 sv0 = fsel_sum[0], sv1 = fsel_sum[1], sv2 = fsel_sum[2], sv3 = fsel_sum[3];
                FSEL_ROW_SUM4(sv0, sv1, sv2, sv3, c4, c2, c1);
                sv0 = v_f32_max_b(sv0 + fsel_sink_e[0], 1.0e-30f);
                sv1 = v_f32_max_b(sv1 + fsel_sink_e[1], 1.0e-30f);
                sv2 = v_f32_max_b(sv2 + fsel_sink_e[2], 1.0e-30f);
                sv3 = v_f32_max_b(sv3 + fsel_sink_e[3], 1.0e-30f);
                float64 il0, il1, il2, il3;
                FSEL_RCP4(sv0, sv1, sv2, sv3, il0, il1, il2, il3);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 0, 0, 0, 0}, t7, il0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 1, 0, 0, 0}, t7, il1, 0, 0);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 2, 0, 0, 0}, t7, il2, 0, 0);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 3, 0, 0, 0}, t7, il3, 0, 0);
            }
#ifndef FSEL_MULT4_ONLY
#pragma nounroll
            for (int h = h0; h < h_end; ++h) {
                const int r = row_base + h;
                const float sink = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, t4));
                const ushort128 w0 = v_u16_sel_geq_u16_b(fsel_mk[0], mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, r, 0, 0, 0}, t0));
                const ushort128 w1 = v_u16_sel_geq_u16_b(fsel_mk[1], mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, r, 0, 0, 0}, t0));
                const bfloat128 bw0 = *((const bfloat128*)&w0), bw1 = *((const bfloat128*)&w1);
                fsel_sw[0] = bw0; fsel_sw[1] = bw1;
                const float64_pair_t mwf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(bw0, bw1));
                const float64 mw = v_f32_max_b(mwf.v1, mwf.v2) * scale_w;
                const ushort128 s0 = v_u16_sel_geq_u16_b(fsel_mk[2], mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, r, 0, 0, 0}, t1));
                const ushort128 s1 = v_u16_sel_geq_u16_b(fsel_mk[3], mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, r, 0, 0, 0}, t1));
                const ushort128 s2 = v_u16_sel_geq_u16_b(fsel_mk[4], mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){256, r, 0, 0, 0}, t1));
                const ushort128 s3 = v_u16_sel_geq_u16_b(fsel_mk[5], mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){384, r, 0, 0, 0}, t1));
                const bfloat128 bs0 = *((const bfloat128*)&s0), bs1 = *((const bfloat128*)&s1);
                const bfloat128 bs2 = *((const bfloat128*)&s2), bs3 = *((const bfloat128*)&s3);
                fsel_ss[0] = bs0; fsel_ss[1] = bs1; fsel_ss[2] = bs2; fsel_ss[3] = bs3;
                const float64_pair_t msf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_max_b(bs0, bs1), v_bf16_max_b(bs2, bs3)));
                const float64 ms = v_f32_max_b(msf.v1, msf.v2) * scale_s;
                const float64 m = v_f32_max_b(dm_row_max(v_f32_max_b(mw, ms)), v_f32_max_b((float64)sink, -1.0e30f));
                const float64 nb_w = v_f32_mac_b(m, -1.44269504088896341f, (float64)127.0f);
                const float64 nb_s = nb_w + 7.0f;
                float64 sw_sum;
                {
                    const float64_pair_t fa = v_convert_bf16_to_f32_all_b(fsel_sw[0]);
                    const float64_pair_t fb = v_convert_bf16_to_f32_all_b(fsel_sw[1]);
                    float64 p0e, p0o, p1e, p1o;
                    FSEL_EXP2_4(v_f32_mac_b(fa.v1, kl_w, nb_w), v_f32_mac_b(fa.v2, kl_w, nb_w),
                                v_f32_mac_b(fb.v1, kl_w, nb_w), v_f32_mac_b(fb.v2, kl_w, nb_w),
                                p0e, p0o, p1e, p1o);
                    sw_sum = (p0e + p0o) + (p1e + p1o);
                    float64_pair_t bp0 = {p0e, p0o}, bp1 = {p1e, p1o};
                    v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b(bp0));
                    v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b(bp1));
                }
                float64 ss_sum = 0.0f;
#pragma nounroll
                for (int sh = 0; sh < 2; ++sh) {
                    const float64_pair_t fa = v_convert_bf16_to_f32_all_b(fsel_ss[(sh << 1) + 0]);
                    const float64_pair_t fb = v_convert_bf16_to_f32_all_b(fsel_ss[(sh << 1) + 1]);
                    float64 p0e, p0o, p1e, p1o;
                    FSEL_EXP2_4(v_f32_mac_b(fa.v1, kl_s, nb_s), v_f32_mac_b(fa.v2, kl_s, nb_s),
                                v_f32_mac_b(fb.v1, kl_s, nb_s), v_f32_mac_b(fb.v2, kl_s, nb_s),
                                p0e, p0o, p1e, p1o);
                    ss_sum = ss_sum + (p0e + p0o) + (p1e + p1o);
                    v_f8_st_tnsr((int5){sh << 8, r, 0, 0, 0}, t6, dm_f32_interleaved_to_f8_256(p0e, p0o, p1e, p1o));
                }
                const float64 l = dm_row_sum(v_f32_mac_b(ss_sum, 0.0078125f, sw_sum)) + dm_exp_f32((float64)sink - m);
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t7, dm_rcp(v_f32_max_b(l, 1.0e-30f)), 0, 0);
            }
#endif
        }
        return;
    }
#endif

#if (FSEL_MODE_MASK & (1 << 1))
    if (mode == 1) {
        // ---- Mode 1: 2-Head Interleaved Token-Outer Fused PV Finalize + Inverse RoPE ----
        const float pv_scale = srf0;
        const int win_only = (pv_scale == 0.0f);
        const int do_inv_rope = (srf1 != 0.0f);
        const int q_pos_len = do_inv_rope ? get_dim_size(t4, 0) : 0;
        const int max_seq = do_inv_rope ? get_dim_size(t5, 1) : 0;
        const float64 v_one = 1.0f;
        const float64 v_zero = 0.0f;

        for (int item = start[1]; item < end[1]; ++item) {
            const int q = item / n_groups;
            const int g = item - q * n_groups;
            const int h_beg = g * h_per_g;
            const int h_end = h_beg + h_per_g;
            const int row_base = q * n_heads;

            float64 cos_hi = v_one;
            float64 sin_hi = v_zero;
            if (do_inv_rope) {
                const int q_safe = ((unsigned int)q < (unsigned int)q_pos_len) ? q : 0;
                int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){q_safe, 0, 0, 0, 0}, t4));
                if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;
                const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t5, 31, 0, 0, v_one);
                const float64 s32 = -v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t6, 31, 0, 0, v_zero);
                cos_hi = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, FSEL_ROPE_WR_HI, v_one);
                sin_hi = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, FSEL_ROPE_WR_HI, v_zero);
            }

            if (win_only) {
                int h = h_beg;
#pragma nounroll
                for (; h + 1 < h_end; h += 2) {
                    const int ra = row_base + h;
                    const int rb = ra + 1;
                    const float64 ila = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ra, 0, 0, 0}, t2), 0);
                    const float64 ilb = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rb, 0, 0, 0}, t2), 0);

                    const float64 a0 = v_f32_ld_tnsr_b((int5){0,   ra, 0, 0, 0}, t1) * ila;
                    const float64 a1 = v_f32_ld_tnsr_b((int5){64,  ra, 0, 0, 0}, t1) * ila;
                    const float64 a2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, t1) * ila;
                    const float64 a3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, t1) * ila;
                    const float64 b0 = v_f32_ld_tnsr_b((int5){0,   rb, 0, 0, 0}, t1) * ilb;
                    const float64 b1 = v_f32_ld_tnsr_b((int5){64,  rb, 0, 0, 0}, t1) * ilb;
                    const float64 b2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, t1) * ilb;
                    const float64 b3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, t1) * ilb;
                    bfloat128 oa0, oa1, ob0, ob1;
                    DM_F32_QUAD_TO_BF16_LINEAR(a0, a1, a2, a3, b0, b1, b2, b3, oa0, oa1, ob0, ob1);
                    v_bf16_st_tnsr((int5){0,   ra, 0, 0, 0}, t3, oa0);
                    v_bf16_st_tnsr((int5){128, ra, 0, 0, 0}, t3, oa1);
                    v_bf16_st_tnsr((int5){0,   rb, 0, 0, 0}, t3, ob0);
                    v_bf16_st_tnsr((int5){128, rb, 0, 0, 0}, t3, ob1);

                    const float64 a4 = v_f32_ld_tnsr_b((int5){256, ra, 0, 0, 0}, t1) * ila;
                    const float64 a5 = v_f32_ld_tnsr_b((int5){320, ra, 0, 0, 0}, t1) * ila;
                    const float64 a6 = v_f32_ld_tnsr_b((int5){384, ra, 0, 0, 0}, t1) * ila;
                    const float64 a7 = v_f32_ld_tnsr_b((int5){448, ra, 0, 0, 0}, t1) * ila;
                    const float64 b4 = v_f32_ld_tnsr_b((int5){256, rb, 0, 0, 0}, t1) * ilb;
                    const float64 b5 = v_f32_ld_tnsr_b((int5){320, rb, 0, 0, 0}, t1) * ilb;
                    const float64 b6 = v_f32_ld_tnsr_b((int5){384, rb, 0, 0, 0}, t1) * ilb;
                    const float64 b7 = v_f32_ld_tnsr_b((int5){448, rb, 0, 0, 0}, t1) * ilb;
                    bfloat128 oa2, oa3, ob2, ob3;
                    DM_F32_QUAD_TO_BF16_LINEAR(a4, a5, a6, a7, b4, b5, b6, b7, oa2, oa3, ob2, ob3);
                    v_bf16_st_tnsr((int5){256, ra, 0, 0, 0}, t3, oa2);
                    v_bf16_st_tnsr((int5){256, rb, 0, 0, 0}, t3, ob2);
                    if (do_inv_rope) {
                        const float64_pair_t fa = v_convert_bf16_to_f32_all_b(oa3);
                        const float64_pair_t fb = v_convert_bf16_to_f32_all_b(ob3);
                        float64_pair_t ra3 = {fa.v1 * cos_hi - fa.v2 * sin_hi, fa.v1 * sin_hi + fa.v2 * cos_hi};
                        float64_pair_t rb3 = {fb.v1 * cos_hi - fb.v2 * sin_hi, fb.v1 * sin_hi + fb.v2 * cos_hi};
                        oa3 = v_convert_f32_to_bf16_all_b(ra3);
                        ob3 = v_convert_f32_to_bf16_all_b(rb3);
                    }
                    v_bf16_st_tnsr((int5){384, ra, 0, 0, 0}, t3, oa3);
                    v_bf16_st_tnsr((int5){384, rb, 0, 0, 0}, t3, ob3);
                }
                for (; h < h_end; ++h) {
                    const int r = row_base + h;
                    const float64 inv_l = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t2), 0);
                    const float64 o0 = v_f32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, t1) * inv_l;
                    const float64 o1 = v_f32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, t1) * inv_l;
                    const float64 o2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, t1) * inv_l;
                    const float64 o3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, t1) * inv_l;
                    v_bf16_st_tnsr((int5){0,   r, 0, 0, 0}, t3, dm_f32_pair_to_bf16_linear(o0, o1));
                    v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t3, dm_f32_pair_to_bf16_linear(o2, o3));
                    const float64 o4 = v_f32_ld_tnsr_b((int5){256, r, 0, 0, 0}, t1) * inv_l;
                    const float64 o5 = v_f32_ld_tnsr_b((int5){320, r, 0, 0, 0}, t1) * inv_l;
                    const float64 o6 = v_f32_ld_tnsr_b((int5){384, r, 0, 0, 0}, t1) * inv_l;
                    const float64 o7 = v_f32_ld_tnsr_b((int5){448, r, 0, 0, 0}, t1) * inv_l;
                    v_bf16_st_tnsr((int5){256, r, 0, 0, 0}, t3, dm_f32_pair_to_bf16_linear(o4, o5));
                    bfloat128 ob3 = dm_f32_pair_to_bf16_linear(o6, o7);
                    if (do_inv_rope) {
                        const float64_pair_t fp = v_convert_bf16_to_f32_all_b(ob3);
                        float64_pair_t rp = {fp.v1 * cos_hi - fp.v2 * sin_hi, fp.v1 * sin_hi + fp.v2 * cos_hi};
                        ob3 = v_convert_f32_to_bf16_all_b(rp);
                    }
                    v_bf16_st_tnsr((int5){384, r, 0, 0, 0}, t3, ob3);
                }
            } else {
                int h = h_beg;
#pragma nounroll
                for (; h + 1 < h_end; h += 2) {
                    const int ra = row_base + h;
                    const int rb = ra + 1;
                    const float64 ila = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ra, 0, 0, 0}, t2), 0);
                    const float64 ilb = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rb, 0, 0, 0}, t2), 0);
                    const float64 ipa = ila * pv_scale;
                    const float64 ipb = ilb * pv_scale;

                    const float64 pa0 = v_f32_ld_tnsr_b((int5){0,   ra, 0, 0, 0}, t0) * ipa;
                    const float64 pa1 = v_f32_ld_tnsr_b((int5){64,  ra, 0, 0, 0}, t0) * ipa;
                    const float64 pa2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, t0) * ipa;
                    const float64 pa3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, t0) * ipa;
                    const float64 pb0 = v_f32_ld_tnsr_b((int5){0,   rb, 0, 0, 0}, t0) * ipb;
                    const float64 pb1 = v_f32_ld_tnsr_b((int5){64,  rb, 0, 0, 0}, t0) * ipb;
                    const float64 pb2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, t0) * ipb;
                    const float64 pb3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, t0) * ipb;
                    const float64 oa0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   ra, 0, 0, 0}, t1), ila, pa0);
                    const float64 oa1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  ra, 0, 0, 0}, t1), ila, pa1);
                    const float64 oa2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, t1), ila, pa2);
                    const float64 oa3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, t1), ila, pa3);
                    const float64 ob0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   rb, 0, 0, 0}, t1), ilb, pb0);
                    const float64 ob1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  rb, 0, 0, 0}, t1), ilb, pb1);
                    const float64 ob2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, t1), ilb, pb2);
                    const float64 ob3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, t1), ilb, pb3);
                    bfloat128 ba0, ba1, bb0, bb1;
                    DM_F32_QUAD_TO_BF16_LINEAR(oa0, oa1, oa2, oa3, ob0, ob1, ob2, ob3, ba0, ba1, bb0, bb1);
                    v_bf16_st_tnsr((int5){0,   ra, 0, 0, 0}, t3, ba0);
                    v_bf16_st_tnsr((int5){128, ra, 0, 0, 0}, t3, ba1);
                    v_bf16_st_tnsr((int5){0,   rb, 0, 0, 0}, t3, bb0);
                    v_bf16_st_tnsr((int5){128, rb, 0, 0, 0}, t3, bb1);

                    const float64 pa4 = v_f32_ld_tnsr_b((int5){256, ra, 0, 0, 0}, t0) * ipa;
                    const float64 pa5 = v_f32_ld_tnsr_b((int5){320, ra, 0, 0, 0}, t0) * ipa;
                    const float64 pa6 = v_f32_ld_tnsr_b((int5){384, ra, 0, 0, 0}, t0) * ipa;
                    const float64 pa7 = v_f32_ld_tnsr_b((int5){448, ra, 0, 0, 0}, t0) * ipa;
                    const float64 pb4 = v_f32_ld_tnsr_b((int5){256, rb, 0, 0, 0}, t0) * ipb;
                    const float64 pb5 = v_f32_ld_tnsr_b((int5){320, rb, 0, 0, 0}, t0) * ipb;
                    const float64 pb6 = v_f32_ld_tnsr_b((int5){384, rb, 0, 0, 0}, t0) * ipb;
                    const float64 pb7 = v_f32_ld_tnsr_b((int5){448, rb, 0, 0, 0}, t0) * ipb;
                    const float64 oa4 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){256, ra, 0, 0, 0}, t1), ila, pa4);
                    const float64 oa5 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){320, ra, 0, 0, 0}, t1), ila, pa5);
                    const float64 oa6 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){384, ra, 0, 0, 0}, t1), ila, pa6);
                    const float64 oa7 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){448, ra, 0, 0, 0}, t1), ila, pa7);
                    const float64 ob4 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){256, rb, 0, 0, 0}, t1), ilb, pb4);
                    const float64 ob5 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){320, rb, 0, 0, 0}, t1), ilb, pb5);
                    const float64 ob6 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){384, rb, 0, 0, 0}, t1), ilb, pb6);
                    const float64 ob7 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){448, rb, 0, 0, 0}, t1), ilb, pb7);
                    bfloat128 ba2, ba3, bb2, bb3;
                    DM_F32_QUAD_TO_BF16_LINEAR(oa4, oa5, oa6, oa7, ob4, ob5, ob6, ob7, ba2, ba3, bb2, bb3);
                    v_bf16_st_tnsr((int5){256, ra, 0, 0, 0}, t3, ba2);
                    v_bf16_st_tnsr((int5){256, rb, 0, 0, 0}, t3, bb2);
                    if (do_inv_rope) {
                        const float64_pair_t fa = v_convert_bf16_to_f32_all_b(ba3);
                        const float64_pair_t fb = v_convert_bf16_to_f32_all_b(bb3);
                        float64_pair_t ra3 = {fa.v1 * cos_hi - fa.v2 * sin_hi, fa.v1 * sin_hi + fa.v2 * cos_hi};
                        float64_pair_t rb3 = {fb.v1 * cos_hi - fb.v2 * sin_hi, fb.v1 * sin_hi + fb.v2 * cos_hi};
                        ba3 = v_convert_f32_to_bf16_all_b(ra3);
                        bb3 = v_convert_f32_to_bf16_all_b(rb3);
                    }
                    v_bf16_st_tnsr((int5){384, ra, 0, 0, 0}, t3, ba3);
                    v_bf16_st_tnsr((int5){384, rb, 0, 0, 0}, t3, bb3);
                }
                for (; h < h_end; ++h) {
                    const int r = row_base + h;
                    const float64 inv_l = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t2), 0);
                    const float64 inv_l_pv = inv_l * pv_scale;
                    const float64 p0 = v_f32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, t0) * inv_l_pv;
                    const float64 p1 = v_f32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, t0) * inv_l_pv;
                    const float64 p2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, t0) * inv_l_pv;
                    const float64 p3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, t0) * inv_l_pv;
                    const float64 o0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   r, 0, 0, 0}, t1), inv_l, p0);
                    const float64 o1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  r, 0, 0, 0}, t1), inv_l, p1);
                    const float64 o2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, t1), inv_l, p2);
                    const float64 o3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, t1), inv_l, p3);
                    v_bf16_st_tnsr((int5){0,   r, 0, 0, 0}, t3, dm_f32_pair_to_bf16_linear(o0, o1));
                    v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t3, dm_f32_pair_to_bf16_linear(o2, o3));
                    const float64 p4 = v_f32_ld_tnsr_b((int5){256, r, 0, 0, 0}, t0) * inv_l_pv;
                    const float64 p5 = v_f32_ld_tnsr_b((int5){320, r, 0, 0, 0}, t0) * inv_l_pv;
                    const float64 p6 = v_f32_ld_tnsr_b((int5){384, r, 0, 0, 0}, t0) * inv_l_pv;
                    const float64 p7 = v_f32_ld_tnsr_b((int5){448, r, 0, 0, 0}, t0) * inv_l_pv;
                    const float64 o4 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){256, r, 0, 0, 0}, t1), inv_l, p4);
                    const float64 o5 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){320, r, 0, 0, 0}, t1), inv_l, p5);
                    const float64 o6 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){384, r, 0, 0, 0}, t1), inv_l, p6);
                    const float64 o7 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){448, r, 0, 0, 0}, t1), inv_l, p7);
                    v_bf16_st_tnsr((int5){256, r, 0, 0, 0}, t3, dm_f32_pair_to_bf16_linear(o4, o5));
                    bfloat128 ob3 = dm_f32_pair_to_bf16_linear(o6, o7);
                    if (do_inv_rope) {
                        const float64_pair_t fp = v_convert_bf16_to_f32_all_b(ob3);
                        float64_pair_t rp = {fp.v1 * cos_hi - fp.v2 * sin_hi, fp.v1 * sin_hi + fp.v2 * cos_hi};
                        ob3 = v_convert_f32_to_bf16_all_b(rp);
                    }
                    v_bf16_st_tnsr((int5){384, r, 0, 0, 0}, t3, ob3);
                }
            }
        }
        return;
    }
#endif

#if (FSEL_MODE_MASK & (1 << 2))
    if (mode == 2) {
        // ---- Mode 2: Fused Forward Q RoPE (in-place BF16) + Zero-Shuffle Static FP8 Cast (q_f8) ----
        const float q_scale = srf0;
        const int max_seq = get_dim_size(t3, 1);
        const float64 v_one = 1.0f;
        const float64 v_zero = 0.0f;

        for (int item = start[1]; item < end[1]; ++item) {
            const int q = item / n_groups;
            const int g = item - q * n_groups;
            const int h_beg = g * h_per_g;
            const int h_end = h_beg + h_per_g;

            int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){q, 0, 0, 0, 0}, t2));
            if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;
            const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t3, 31, 0, 0, v_one);
            const float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t4, 31, 0, 0, v_zero);
            const float64 cos_hi = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, FSEL_ROPE_WR_HI, v_one);
            const float64 sin_hi = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, FSEL_ROPE_WR_HI, v_zero);

#pragma loop_unroll(1)
            for (int h = h_beg; h < h_end; ++h) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, h, q, 0, 0}, t0);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, h, q, 0, 0}, t0);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){256, h, q, 0, 0}, t0);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){384, h, q, 0, 0}, t0);

                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(b3);
                float64_pair_t r3;
                r3.v1 = f3.v1 * cos_hi - f3.v2 * sin_hi;
                r3.v2 = f3.v1 * sin_hi + f3.v2 * cos_hi;
                const bfloat128 b3_rot = v_convert_f32_to_bf16_all_b(r3);
                v_bf16_st_tnsr((int5){384, h, q, 0, 0}, t0, b3_rot);

                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(b2);
                const float64_pair_t f3r = v_convert_bf16_to_f32_all_b(b3_rot);
                v_f8_st_tnsr((int5){0, h, q, 0, 0}, t1,
                             dm_f32_interleaved_to_f8_256(f0.v1 * q_scale, f0.v2 * q_scale,
                                                          f1.v1 * q_scale, f1.v2 * q_scale));
                v_f8_st_tnsr((int5){256, h, q, 0, 0}, t1,
                             dm_f32_interleaved_to_f8_256(f2.v1 * q_scale, f2.v2 * q_scale,
                                                          f3r.v1 * q_scale, f3r.v2 * q_scale));
            }
        }
        return;
    }
#endif

#if (FSEL_MODE_MASK & (1 << 3))
    if (mode == 3) {
        // ---- Mode 3: Fused 16-Head wqb DQ (SRAM) + Forward Q RoPE + Static FP8 Cast -> HBM ----
        const float q_scale = srf0;
        const int write_f8 = (q_scale != 0.0f);
        const int fast_bf16_q = (q_scale == 0.25f);
        const float64 qs_f32 = (float64)q_scale;
        const bfloat128 qs_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){qs_f32, qs_f32});
        const int max_seq = get_dim_size(t6, 1);
        const float64 v_one = 1.0f;
        const float64 v_zero = 0.0f;

#pragma nounroll
        for (int h = 0; h < n_heads; ++h) {
            const int b = h << 3;
            fsel_qbs[b + 0] = v_f32_ld_tnsr_b((int5){0, h, 0, 0, 0}, t2);
            fsel_qbs[b + 1] = v_f32_ld_tnsr_b((int5){64, h, 0, 0, 0}, t2);
            fsel_qbs[b + 2] = v_f32_ld_tnsr_b((int5){128, h, 0, 0, 0}, t2);
            fsel_qbs[b + 3] = v_f32_ld_tnsr_b((int5){192, h, 0, 0, 0}, t2);
            fsel_qbs[b + 4] = v_f32_ld_tnsr_b((int5){256, h, 0, 0, 0}, t2);
            fsel_qbs[b + 5] = v_f32_ld_tnsr_b((int5){320, h, 0, 0, 0}, t2);
            fsel_qbs[b + 6] = v_f32_ld_tnsr_b((int5){384, h, 0, 0, 0}, t2);
            fsel_qbs[b + 7] = v_f32_ld_tnsr_b((int5){448, h, 0, 0, 0}, t2);
        }

        for (int q = start[1]; q < end[1]; ++q) {
            const float64 a_s = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, q, 0, 0, 0}, t1), 0);
            int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){q, 0, 0, 0, 0}, t5));
            if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;
            const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t6, 31, 0, 0, v_one);
            const float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t7, 31, 0, 0, v_zero);
            const float64 cos_hi = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, FSEL_ROPE_WR_HI, v_one);
            const float64 sin_hi = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, FSEL_ROPE_WR_HI, v_zero);

#pragma nounroll
            for (int h = 0; h < n_heads; ++h) {
                const int b = h << 3;
                const bfloat128 raw0 = v_bf16_ld_tnsr_b((int5){0, h, q, 0, 0}, t0);
                const bfloat128 raw1 = v_bf16_ld_tnsr_b((int5){128, h, q, 0, 0}, t0);
                const bfloat128 raw2 = v_bf16_ld_tnsr_b((int5){256, h, q, 0, 0}, t0);
                const bfloat128 raw3 = v_bf16_ld_tnsr_b((int5){384, h, q, 0, 0}, t0);

                float64_pair_t f0 = v_convert_bf16_to_f32_all_b(raw0);
                float64_pair_t f1 = v_convert_bf16_to_f32_all_b(raw1);
                float64_pair_t f2 = v_convert_bf16_to_f32_all_b(raw2);
                float64_pair_t f3 = v_convert_bf16_to_f32_all_b(raw3);
                f0.v1 = f0.v1 * (fsel_qbs[b + 0] * a_s);
                f0.v2 = f0.v2 * (fsel_qbs[b + 1] * a_s);
                f1.v1 = f1.v1 * (fsel_qbs[b + 2] * a_s);
                f1.v2 = f1.v2 * (fsel_qbs[b + 3] * a_s);
                f2.v1 = f2.v1 * (fsel_qbs[b + 4] * a_s);
                f2.v2 = f2.v2 * (fsel_qbs[b + 5] * a_s);
                f3.v1 = f3.v1 * (fsel_qbs[b + 6] * a_s);
                f3.v2 = f3.v2 * (fsel_qbs[b + 7] * a_s);

                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(f0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(f1);
                const bfloat128 b2 = v_convert_f32_to_bf16_all_b(f2);
                const bfloat128 b3 = v_convert_f32_to_bf16_all_b(f3);
                v_bf16_st_tnsr((int5){0, h, q, 0, 0}, t3, b0);
                v_bf16_st_tnsr((int5){128, h, q, 0, 0}, t3, b1);
                v_bf16_st_tnsr((int5){256, h, q, 0, 0}, t3, b2);

                const float64_pair_t g3 = v_convert_bf16_to_f32_all_b(b3);
                float64_pair_t r3;
                r3.v1 = g3.v1 * cos_hi - g3.v2 * sin_hi;
                r3.v2 = g3.v1 * sin_hi + g3.v2 * cos_hi;
                const bfloat128 b3_rot = v_convert_f32_to_bf16_all_b(r3);
                v_bf16_st_tnsr((int5){384, h, q, 0, 0}, t3, b3_rot);

                if (write_f8) {
                    if (fast_bf16_q) {
                        minifloat256 fq0, fq1;
                        DM_BF16_QUAD_TO_F8_256(v_bf16_mul_b(b0, qs_bf), v_bf16_mul_b(b1, qs_bf),
                                               v_bf16_mul_b(b2, qs_bf), v_bf16_mul_b(b3_rot, qs_bf), fq0, fq1);
                        v_f8_st_tnsr((int5){0, h, q, 0, 0}, t4, fq0);
                        v_f8_st_tnsr((int5){256, h, q, 0, 0}, t4, fq1);
                    } else {
                        const float64_pair_t fr0 = v_convert_bf16_to_f32_all_b(b0);
                        const float64_pair_t fr1 = v_convert_bf16_to_f32_all_b(b1);
                        const float64_pair_t fr2 = v_convert_bf16_to_f32_all_b(b2);
                        const float64_pair_t fr3 = v_convert_bf16_to_f32_all_b(b3_rot);
                        v_f8_st_tnsr((int5){0, h, q, 0, 0}, t4,
                                     dm_f32_interleaved_to_f8_256(fr0.v1 * q_scale, fr0.v2 * q_scale,
                                                                  fr1.v1 * q_scale, fr1.v2 * q_scale));
                        v_f8_st_tnsr((int5){256, h, q, 0, 0}, t4,
                                     dm_f32_interleaved_to_f8_256(fr2.v1 * q_scale, fr2.v2 * q_scale,
                                                                  fr3.v1 * q_scale, fr3.v2 * q_scale));
                    }
                }
            }
        }
        return;
    }
#endif

#if (FSEL_MODE_MASK & (1 << 4))
    if (mode == 4) {
        // ---- Mode 4: 4-Head Interleaved Joint Win-256 + Comp-512 BF16 Softmax ----
        const float scale_w = srf0;
        const float kl_w = scale_w * 1.44269504088896341f;
        const ushort128 ninf_u16 = (unsigned short)0xff80u;
        const ushort128 mask_thr_u16 = (unsigned short)0xe000u;
        const uint64 lanes_full = read_lane_id_4b_b();
        const uint64 lanes4 = lanes_full & 7u;
        const uint64 c4_u = ((lanes4 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((lanes4 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((lanes4 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 c4 = *((const uchar256*)&c4_u);
        const uchar256 c2 = *((const uchar256*)&c2_u);
        const uchar256 c1 = *((const uchar256*)&c1_u);

        FSEL_LOAD_SINK_V(t4, n_heads, lanes_full);

        for (int item = start[1]; item < end[1]; ++item) {
            const int q = item / n_groups;
            const int g = item - q * n_groups;
            const int h_beg = g * h_per_g;
            const int h_end = h_beg + h_per_g;
            const int row_base = q * n_heads;

            fsel_mk[0] = v_u16_ld_tnsr_b((int5){0, q, 0, 0, 0}, t2);
            fsel_mk[1] = v_u16_ld_tnsr_b((int5){128, q, 0, 0, 0}, t2);
            fsel_mk[2] = v_u16_ld_tnsr_b((int5){0, q, 0, 0, 0}, t3);
            fsel_mk[3] = v_u16_ld_tnsr_b((int5){128, q, 0, 0, 0}, t3);
            fsel_mk[4] = v_u16_ld_tnsr_b((int5){256, q, 0, 0, 0}, t3);
            fsel_mk[5] = v_u16_ld_tnsr_b((int5){384, q, 0, 0, 0}, t3);

            int h0 = h_beg;
#pragma nounroll
            for (; h0 + 3 < h_end; h0 += 4) {
                const ushort128 mk0 = fsel_mk[0], mk1 = fsel_mk[1];
                const ushort128 mk2 = fsel_mk[2], mk3 = fsel_mk[3], mk4 = fsel_mk[4], mk5 = fsel_mk[5];
#pragma nounroll
                for (int k = 0; k < 4; k += 2) {
                    const int ra = row_base + h0 + k;
                    const int rb = ra + 1;
                    const ushort128 wa0 = v_u16_sel_geq_u16_b(mk0, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, ra, 0, 0, 0}, t0));
                    const ushort128 wa1 = v_u16_sel_geq_u16_b(mk1, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, ra, 0, 0, 0}, t0));
                    const ushort128 wb0 = v_u16_sel_geq_u16_b(mk0, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, rb, 0, 0, 0}, t0));
                    const ushort128 wb1 = v_u16_sel_geq_u16_b(mk1, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, rb, 0, 0, 0}, t0));
                    const bfloat128 bwa0 = *((const bfloat128*)&wa0), bwa1 = *((const bfloat128*)&wa1);
                    const bfloat128 bwb0 = *((const bfloat128*)&wb0), bwb1 = *((const bfloat128*)&wb1);
                    fsel_sw[2 * k + 0] = bwa0; fsel_sw[2 * k + 1] = bwa1;
                    fsel_sw[2 * k + 2] = bwb0; fsel_sw[2 * k + 3] = bwb1;
                    const ushort128 sa0 = v_u16_sel_geq_u16_b(mk2, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, ra, 0, 0, 0}, t1));
                    const ushort128 sa1 = v_u16_sel_geq_u16_b(mk3, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, ra, 0, 0, 0}, t1));
                    const ushort128 sa2 = v_u16_sel_geq_u16_b(mk4, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){256, ra, 0, 0, 0}, t1));
                    const ushort128 sa3 = v_u16_sel_geq_u16_b(mk5, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){384, ra, 0, 0, 0}, t1));
                    const ushort128 sb0 = v_u16_sel_geq_u16_b(mk2, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, rb, 0, 0, 0}, t1));
                    const ushort128 sb1 = v_u16_sel_geq_u16_b(mk3, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, rb, 0, 0, 0}, t1));
                    const ushort128 sb2 = v_u16_sel_geq_u16_b(mk4, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){256, rb, 0, 0, 0}, t1));
                    const ushort128 sb3 = v_u16_sel_geq_u16_b(mk5, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){384, rb, 0, 0, 0}, t1));
                    const bfloat128 bsa0 = *((const bfloat128*)&sa0), bsa1 = *((const bfloat128*)&sa1);
                    const bfloat128 bsa2 = *((const bfloat128*)&sa2), bsa3 = *((const bfloat128*)&sa3);
                    const bfloat128 bsb0 = *((const bfloat128*)&sb0), bsb1 = *((const bfloat128*)&sb1);
                    const bfloat128 bsb2 = *((const bfloat128*)&sb2), bsb3 = *((const bfloat128*)&sb3);
                    fsel_ss[4 * k + 0] = bsa0; fsel_ss[4 * k + 1] = bsa1;
                    fsel_ss[4 * k + 2] = bsa2; fsel_ss[4 * k + 3] = bsa3;
                    fsel_ss[4 * k + 4] = bsb0; fsel_ss[4 * k + 5] = bsb1;
                    fsel_ss[4 * k + 6] = bsb2; fsel_ss[4 * k + 7] = bsb3;
                    const bfloat128 mba = v_bf16_max_b(v_bf16_max_b(bwa0, bwa1),
                                                       v_bf16_max_b(v_bf16_max_b(bsa0, bsa1), v_bf16_max_b(bsa2, bsa3)));
                    const bfloat128 mbb = v_bf16_max_b(v_bf16_max_b(bwb0, bwb1),
                                                       v_bf16_max_b(v_bf16_max_b(bsb0, bsb1), v_bf16_max_b(bsb2, bsb3)));
                    const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(mba);
                    const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(mbb);
                    fsel_m[k + 0] = v_f32_max_b(mfa.v1, mfa.v2) * scale_w;
                    fsel_m[k + 1] = v_f32_max_b(mfb.v1, mfb.v2) * scale_w;
                }
                float64 mv0 = fsel_m[0], mv1 = fsel_m[1], mv2 = fsel_m[2], mv3 = fsel_m[3];
                FSEL_ROW_MAX4(mv0, mv1, mv2, mv3, c4, c2, c1);
                float64 sk0, sk1, sk2, sk3;
                FSEL_GET_SINK4(h0, sk0, sk1, sk2, sk3);
                mv0 = v_f32_max_b(mv0, v_f32_max_b(sk0, -1.0e30f));
                mv1 = v_f32_max_b(mv1, v_f32_max_b(sk1, -1.0e30f));
                mv2 = v_f32_max_b(mv2, v_f32_max_b(sk2, -1.0e30f));
                mv3 = v_f32_max_b(mv3, v_f32_max_b(sk3, -1.0e30f));
                fsel_m[0] = mv0; fsel_m[1] = mv1; fsel_m[2] = mv2; fsel_m[3] = mv3;

                float64 se0, se1, se2, se3;
                FSEL_EXP2_4(v_f32_mac_b(sk0 - mv0, 1.44269504088896341f, (float64)127.0f),
                            v_f32_mac_b(sk1 - mv1, 1.44269504088896341f, (float64)127.0f),
                            v_f32_mac_b(sk2 - mv2, 1.44269504088896341f, (float64)127.0f),
                            v_f32_mac_b(sk3 - mv3, 1.44269504088896341f, (float64)127.0f),
                            se0, se1, se2, se3);
                fsel_sink_e[0] = se0; fsel_sink_e[1] = se1; fsel_sink_e[2] = se2; fsel_sink_e[3] = se3;

#pragma nounroll
                for (int k = 0; k < 4; k += 2) {
                    const int ra = row_base + h0 + k;
                    const int rb = ra + 1;
                    const float64 nba = v_f32_mac_b(fsel_m[k + 0], -1.44269504088896341f, (float64)127.0f);
                    const float64 nbb = v_f32_mac_b(fsel_m[k + 1], -1.44269504088896341f, (float64)127.0f);
                    const float64_pair_t fa0 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 0]);
                    const float64_pair_t fa1 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 1]);
                    const float64_pair_t fb0 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 2]);
                    const float64_pair_t fb1 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 3]);
                    float64 pa0e, pa0o, pa1e, pa1o, pb0e, pb0o, pb1e, pb1o;
                    FSEL_EXP2_8_D2(v_f32_mac_b(fa0.v1, kl_w, nba), v_f32_mac_b(fa0.v2, kl_w, nba),
                                   v_f32_mac_b(fa1.v1, kl_w, nba), v_f32_mac_b(fa1.v2, kl_w, nba),
                                   v_f32_mac_b(fb0.v1, kl_w, nbb), v_f32_mac_b(fb0.v2, kl_w, nbb),
                                   v_f32_mac_b(fb1.v1, kl_w, nbb), v_f32_mac_b(fb1.v2, kl_w, nbb),
                                   pa0e, pa0o, pa1e, pa1o, pb0e, pb0o, pb1e, pb1o);
                    fsel_sum[k + 0] = (pa0e + pa0o) + (pa1e + pa1o);
                    fsel_sum[k + 1] = (pb0e + pb0o) + (pb1e + pb1o);
                    v_bf16_st_tnsr((int5){0,   ra, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pa0e, pa0o}));
                    v_bf16_st_tnsr((int5){128, ra, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pa1e, pa1o}));
                    v_bf16_st_tnsr((int5){0,   rb, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pb0e, pb0o}));
                    v_bf16_st_tnsr((int5){128, rb, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pb1e, pb1o}));
                }
#pragma nounroll
                for (int k = 0; k < 4; ++k) {
                    const int r = row_base + h0 + k;
                    const float64 prev_sum = fsel_sum[k];
                    const float64 nb = v_f32_mac_b(fsel_m[k], -1.44269504088896341f, (float64)127.0f);
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(fsel_ss[4 * k + 0]);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(fsel_ss[4 * k + 1]);
                    const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(fsel_ss[4 * k + 2]);
                    const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(fsel_ss[4 * k + 3]);
                    float64 p0e, p0o, p1e, p1o, p2e, p2o, p3e, p3o;
                    FSEL_EXP2_8_D2(v_f32_mac_b(f0.v1, kl_w, nb), v_f32_mac_b(f0.v2, kl_w, nb),
                                   v_f32_mac_b(f1.v1, kl_w, nb), v_f32_mac_b(f1.v2, kl_w, nb),
                                   v_f32_mac_b(f2.v1, kl_w, nb), v_f32_mac_b(f2.v2, kl_w, nb),
                                   v_f32_mac_b(f3.v1, kl_w, nb), v_f32_mac_b(f3.v2, kl_w, nb),
                                   p0e, p0o, p1e, p1o, p2e, p2o, p3e, p3o);
                    const float64 ss_sum = ((p0e + p0o) + (p1e + p1o)) + ((p2e + p2o) + (p3e + p3o));
                    v_bf16_st_tnsr((int5){0,   r, 0, 0, 0}, t6, v_convert_f32_to_bf16_all_b((float64_pair_t){p0e, p0o}));
                    v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, t6, v_convert_f32_to_bf16_all_b((float64_pair_t){p1e, p1o}));
                    v_bf16_st_tnsr((int5){256, r, 0, 0, 0}, t6, v_convert_f32_to_bf16_all_b((float64_pair_t){p2e, p2o}));
                    v_bf16_st_tnsr((int5){384, r, 0, 0, 0}, t6, v_convert_f32_to_bf16_all_b((float64_pair_t){p3e, p3o}));
                    fsel_sum[k] = prev_sum + ss_sum;
                }

                float64 sv0 = fsel_sum[0], sv1 = fsel_sum[1], sv2 = fsel_sum[2], sv3 = fsel_sum[3];
                FSEL_ROW_SUM4(sv0, sv1, sv2, sv3, c4, c2, c1);
                sv0 = v_f32_max_b(sv0 + fsel_sink_e[0], 1.0e-30f);
                sv1 = v_f32_max_b(sv1 + fsel_sink_e[1], 1.0e-30f);
                sv2 = v_f32_max_b(sv2 + fsel_sink_e[2], 1.0e-30f);
                sv3 = v_f32_max_b(sv3 + fsel_sink_e[3], 1.0e-30f);
                float64 il0, il1, il2, il3;
                FSEL_RCP4(sv0, sv1, sv2, sv3, il0, il1, il2, il3);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 0, 0, 0, 0}, t7, il0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 1, 0, 0, 0}, t7, il1, 0, 0);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 2, 0, 0, 0}, t7, il2, 0, 0);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 3, 0, 0, 0}, t7, il3, 0, 0);
            }
        }
        return;
    }
#endif

#if (FSEL_MODE_MASK & (1 << 5))
    if (mode == 5) {
        // ---- Mode 5: 4-Head Interleaved Win-256 ONLY BF16 Softmax ----
        const float scale_w = srf0;
        const float kl_w = scale_w * 1.44269504088896341f;
        const ushort128 ninf_u16 = (unsigned short)0xff80u;
        const ushort128 mask_thr_u16 = (unsigned short)0xe000u;
        const uint64 lanes_full = read_lane_id_4b_b();
        const uint64 lanes4 = lanes_full & 7u;
        const uint64 c4_u = ((lanes4 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2_u = ((lanes4 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1_u = ((lanes4 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 c4 = *((const uchar256*)&c4_u);
        const uchar256 c2 = *((const uchar256*)&c2_u);
        const uchar256 c1 = *((const uchar256*)&c1_u);

        FSEL_LOAD_SINK_V(t4, n_heads, lanes_full);

        for (int item = start[1]; item < end[1]; ++item) {
            const int q = item / n_groups;
            const int g = item - q * n_groups;
            const int h_beg = g * h_per_g;
            const int h_end = h_beg + h_per_g;
            const int row_base = q * n_heads;

            const ushort128 mk0 = v_u16_ld_tnsr_b((int5){0, q, 0, 0, 0}, t2);
            const ushort128 mk1 = v_u16_ld_tnsr_b((int5){128, q, 0, 0, 0}, t2);

            int h0 = h_beg;
#pragma nounroll
            for (; h0 + 3 < h_end; h0 += 4) {
#pragma nounroll
                for (int k = 0; k < 4; k += 2) {
                    const int ra = row_base + h0 + k;
                    const int rb = ra + 1;
                    const ushort128 wa0 = v_u16_sel_geq_u16_b(mk0, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, ra, 0, 0, 0}, t0));
                    const ushort128 wa1 = v_u16_sel_geq_u16_b(mk1, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, ra, 0, 0, 0}, t0));
                    const ushort128 wb0 = v_u16_sel_geq_u16_b(mk0, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){0, rb, 0, 0, 0}, t0));
                    const ushort128 wb1 = v_u16_sel_geq_u16_b(mk1, mask_thr_u16, ninf_u16, v_u16_ld_tnsr_b((int5){128, rb, 0, 0, 0}, t0));
                    const bfloat128 bwa0 = *((const bfloat128*)&wa0), bwa1 = *((const bfloat128*)&wa1);
                    const bfloat128 bwb0 = *((const bfloat128*)&wb0), bwb1 = *((const bfloat128*)&wb1);
                    fsel_sw[2 * k + 0] = bwa0; fsel_sw[2 * k + 1] = bwa1;
                    fsel_sw[2 * k + 2] = bwb0; fsel_sw[2 * k + 3] = bwb1;
                    const float64_pair_t mfa = v_convert_bf16_to_f32_all_b(v_bf16_max_b(bwa0, bwa1));
                    const float64_pair_t mfb = v_convert_bf16_to_f32_all_b(v_bf16_max_b(bwb0, bwb1));
                    fsel_m[k + 0] = v_f32_max_b(mfa.v1, mfa.v2) * scale_w;
                    fsel_m[k + 1] = v_f32_max_b(mfb.v1, mfb.v2) * scale_w;
                }
                float64 mv0 = fsel_m[0], mv1 = fsel_m[1], mv2 = fsel_m[2], mv3 = fsel_m[3];
                FSEL_ROW_MAX4(mv0, mv1, mv2, mv3, c4, c2, c1);
                float64 sk0, sk1, sk2, sk3;
                FSEL_GET_SINK4(h0, sk0, sk1, sk2, sk3);
                mv0 = v_f32_max_b(mv0, v_f32_max_b(sk0, -1.0e30f));
                mv1 = v_f32_max_b(mv1, v_f32_max_b(sk1, -1.0e30f));
                mv2 = v_f32_max_b(mv2, v_f32_max_b(sk2, -1.0e30f));
                mv3 = v_f32_max_b(mv3, v_f32_max_b(sk3, -1.0e30f));
                fsel_m[0] = mv0; fsel_m[1] = mv1; fsel_m[2] = mv2; fsel_m[3] = mv3;

                float64 se0, se1, se2, se3;
                FSEL_EXP2_4(v_f32_mac_b(sk0 - mv0, 1.44269504088896341f, (float64)127.0f),
                            v_f32_mac_b(sk1 - mv1, 1.44269504088896341f, (float64)127.0f),
                            v_f32_mac_b(sk2 - mv2, 1.44269504088896341f, (float64)127.0f),
                            v_f32_mac_b(sk3 - mv3, 1.44269504088896341f, (float64)127.0f),
                            se0, se1, se2, se3);
                fsel_sink_e[0] = se0; fsel_sink_e[1] = se1; fsel_sink_e[2] = se2; fsel_sink_e[3] = se3;

#pragma nounroll
                for (int k = 0; k < 4; k += 2) {
                    const int ra = row_base + h0 + k;
                    const int rb = ra + 1;
                    const float64 nba = v_f32_mac_b(fsel_m[k + 0], -1.44269504088896341f, (float64)127.0f);
                    const float64 nbb = v_f32_mac_b(fsel_m[k + 1], -1.44269504088896341f, (float64)127.0f);
                    const float64_pair_t fa0 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 0]);
                    const float64_pair_t fa1 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 1]);
                    const float64_pair_t fb0 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 2]);
                    const float64_pair_t fb1 = v_convert_bf16_to_f32_all_b(fsel_sw[2 * k + 3]);
                    float64 pa0e, pa0o, pa1e, pa1o, pb0e, pb0o, pb1e, pb1o;
                    FSEL_EXP2_8_D2(v_f32_mac_b(fa0.v1, kl_w, nba), v_f32_mac_b(fa0.v2, kl_w, nba),
                                   v_f32_mac_b(fa1.v1, kl_w, nba), v_f32_mac_b(fa1.v2, kl_w, nba),
                                   v_f32_mac_b(fb0.v1, kl_w, nbb), v_f32_mac_b(fb0.v2, kl_w, nbb),
                                   v_f32_mac_b(fb1.v1, kl_w, nbb), v_f32_mac_b(fb1.v2, kl_w, nbb),
                                   pa0e, pa0o, pa1e, pa1o, pb0e, pb0o, pb1e, pb1o);
                    fsel_sum[k + 0] = (pa0e + pa0o) + (pa1e + pa1o);
                    fsel_sum[k + 1] = (pb0e + pb0o) + (pb1e + pb1o);
                    v_bf16_st_tnsr((int5){0,   ra, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pa0e, pa0o}));
                    v_bf16_st_tnsr((int5){128, ra, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pa1e, pa1o}));
                    v_bf16_st_tnsr((int5){0,   rb, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pb0e, pb0o}));
                    v_bf16_st_tnsr((int5){128, rb, 0, 0, 0}, t5, v_convert_f32_to_bf16_all_b((float64_pair_t){pb1e, pb1o}));
                }

                float64 sv0 = fsel_sum[0], sv1 = fsel_sum[1], sv2 = fsel_sum[2], sv3 = fsel_sum[3];
                FSEL_ROW_SUM4(sv0, sv1, sv2, sv3, c4, c2, c1);
                sv0 = v_f32_max_b(sv0 + fsel_sink_e[0], 1.0e-30f);
                sv1 = v_f32_max_b(sv1 + fsel_sink_e[1], 1.0e-30f);
                sv2 = v_f32_max_b(sv2 + fsel_sink_e[2], 1.0e-30f);
                sv3 = v_f32_max_b(sv3 + fsel_sink_e[3], 1.0e-30f);
                float64 il0, il1, il2, il3;
                FSEL_RCP4(sv0, sv1, sv2, sv3, il0, il1, il2, il3);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 0, 0, 0, 0}, t7, il0, 0, 0);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 1, 0, 0, 0}, t7, il1, 0, 0);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 2, 0, 0, 0}, t7, il2, 0, 0);
                v_f32_st_tnsr_partial((int5){0, row_base + h0 + 3, 0, 0, 0}, t7, il3, 0, 0);
            }
        }
        return;
    }
#endif
}
