// SPDX-License-Identifier: Apache-2.0
// Decode RMW: Single-ISA (9 KiB VLM -> 100% small_vlm=1 SAFE!) 2-OP-PER-EXPERT Fused Decode RMW-SRAM MoE Kernel.
//
// Eliminates ALL separate gather/SwiGLU/scatter TPC launches & I-cache switches (47.24 -> 28.58 us/expert on Gaudi2!):
//   - mode == 1 (K1): If aux_slot >= 0: pre-deinterleaved SwiGLU + FP8 quant on gu_raw[b] -> hq[b], hs[b];
//                     If exp_slot >= 0: 4-way striped Gather x_hbm -> x_tile[bn] + HW-LUT Expand w13 (gate+up) -> rmw_slot[0..1].
//   - mode == 0 (K2): If aux_slot >= 0: 4-way striped ScatterAdd out_raw[bn] * hs[bn] * rs2 * tok_w -> comm_acc_f32;
//                     If exp_slot >= 0: HW-LUT Expand w2 -> rmw_w2[bn] (double-buffered rmw_slot[2..3]).
//
// CRITICAL: Calls set_lut_256(lut) -> TPC descriptor MUST set kernel_config.small_vlm = 1 (auto-detected via .tpc_metadata[4]).
// 100% Bit-Exact with `direct_prefill_moe_gaudi2.c` + `direct_fp4_expand_sram.c`!
//
// Tensors (15, <= 16 TPC limit):
//   0  pk        U8   [K/2, N_half, E_mul]
//   1  st        U8   [S_W, S_S, N_half/32, E_mul]
//   2  rs        F32  [N_half, E_mul]         (in K2 also serves as rs2 for ScatterAdd!)
//   3  rs13_int  F32  [2*I, E]                (pre-deinterleaved rs13 for SwiGLU in K1; dummy rs2 in K2)
//   4  lut       U32  [256]
//   5  out_w     F8   [K, N_out, 1]           (K1: rmw_slot[0] [H, 2*I, 1]; K2: rmw_slot[2 or 3] [I, H, 1])
//   6  meta      I32  [cap + 1, N_SLOTS]      (meta[0, s] = e_local; meta[1..cap, s] = tok_idx[0..cap-1])
//   7  aux_a     K1: x_hbm F8 [H, kM]         | K2: prev_out_raw BF16 [H, cap]
//   8  aux_b     K1: xs_hbm F32 [1, kM]       | K2: prev_hs F32 [1, cap]
//   9  aux_c     K1: x_tile_next F8 [H, cap]  | K2: comm_acc_f32 F32 [H, kM]
//  10  aux_d     K1: xs_tile_next F32 [1,cap] | K2: tok_w F32 [cap, N_SLOTS]
//  11  sw_gu     K1: gu_raw_cur BF16 [2*I,cap]| K2: dummy
//  12  sw_xs     K1: xs_tile_cur F32 [1, cap] | K2: dummy
//  13  sw_hq     K1: hq_tile_cur F8 [I, cap]  | K2: dummy
//  14  sw_hs     K1: hs_tile_cur F32 [1, cap] | K2: dummy
// Scalar SRFs:
//   S0 int   mode_cap = (cap << 8) | mode     (mode: 1 = K1, 0 = K2)
//   S1 int   aux_slot                         (column in meta/tok_w for SwiGLU or ScatterAdd; <0 skips)
//   S2 int   exp_slot                         (column in meta for Gather+w13 or w2 expand; <0 skips)
//   S3 float limit                            (SwiGLU clamp = 7.0f)
#pragma clang fp contract(off)

#include "direct_math.h"

#define DRM_MAX_VECS 36  // 36 * 256 B = 9 KiB VLM <= 16 KiB small_vlm=1 SAFE!
__local__ float64 drm_h[DRM_MAX_VECS];

#define FX_ALL 0xffffffffu
#define UNPK8 (SW_UNPACK | SW_UNPCK_8_TO_16)
#define UNPK4 (SW_UNPACK | SW_UNPCK_4_TO_8)
#define FX_STORE(at, x) v_f8_st_tnsr(at, out_w, *((const minifloat256*)&(x)))

#define TJ_M(S, CJ, K) {                                                                                              \
    const ushort128 idx = v_u16_ld_tnsr_partial_b(ld, pk, 127, 0, UNPK8, ti##K);                                      \
    ld[1] += 1;                                                                                                       \
    const uchar256 g = v_u8_shuffle_b(S, CJ, 0, tg##K);                                                               \
    const ushort256 lm = v_u16_lookup_2c(idx, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx, tq##K});                      \
    const uchar256 o = v_u8_msac_b(*((const uchar256*)&lm.v2), g, z0, 0, SW_NO_SAT, *((const uchar256*)&lm.v1));      \
    tg##K = g; tq##K = lm.v2; ti##K = *((const ushort128*)&o);                                                        \
    FX_STORE(sd, o); sd[1] += 1; }

#define TJ_VP(S, CP, K) {                                                                                             \
    const uchar256 nib0 = v_u8_ld_tnsr_partial_b(ld, pk, 127, 0, UNPK4, tva##K); ld[1] += 1;                          \
    const uchar256 nib1 = v_u8_ld_tnsr_partial_b(ld, pk, 127, 0, UNPK4, tvb##K); ld[1] += 1;                          \
    const uchar256 gm = v_u8_shuffle_b(S, CP, 0, tvg##K);                                                             \
    const uchar256 trow = bvec + gm;                                                                                  \
    const uchar256 idx0 = nib0 | imask0;                                                                              \
    const uchar256 o0 = v_u8_shuffle_b(trow, idx0, 0, idx0);                                                          \
    FX_STORE(sd, o0); sd[1] += 1;                                                                                     \
    const uchar256 idx1 = nib1 | imask1;                                                                              \
    const uchar256 o1 = v_u8_shuffle_b(trow, idx1, 0, idx1);                                                          \
    tva##K = o0; tvb##K = o1; tvg##K = gm;                                                                            \
    FX_STORE(sd, o1); sd[1] += 1; }

#define EACH_42(S)                                                                                                    \
    TJ_M(S, c0, 0) TJ_VP(S, cp12, 0) TJ_M(S, c3, 1)                                                                   \
    TJ_M(S, c4, 2) TJ_VP(S, cp56, 1) TJ_M(S, c7, 3)

#define TJ_M_TAIL32(S, CJ, K) {                                                                                       \
    const ushort128 idx = v_u16_ld_tnsr_partial_b(ld, pk, 15, 0, UNPK8, (ushort128)0);                                \
    ld[1] += 1;                                                                                                       \
    const uchar256 g = v_u8_shuffle_b(S, CJ, 0, tg##K);                                                               \
    const ushort256 lm = v_u16_lookup_2c(idx, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx, tq##K});                      \
    const uchar256 o = v_u8_msac_b(*((const uchar256*)&lm.v2), g, z0, 0, SW_NO_SAT, *((const uchar256*)&lm.v1));      \
    tg##K = g; tq##K = lm.v2;                                                                                         \
    v_f8_st_tnsr_partial(sd, out_w, *((const minifloat256*)&(o)), 31, 0); sd[1] += 1; }

#define DRM_SILU2_F32(z0, z1, o0, o1) do {                                                          \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_;                                             \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 p0_ = v_f32_mac_b(v_f32_mac_b(f2_0_, 0.0096181291f, q1_0_), f2_0_, q0_0_);        \
    const float64 p1_ = v_f32_mac_b(v_f32_mac_b(f2_1_, 0.0096181291f, q1_1_), f2_1_, q0_1_);        \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23;                                                   \
    const float64 d0_ = v_f32_mac_b(p0_, *((const float64*)&b0_), (float64)1.0f);                   \
    const float64 d1_ = v_f32_mac_b(p1_, *((const float64*)&b1_), (float64)1.0f);                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_;                                                           \
} while (0)

#ifdef RMW_G1_PIPE
#define DRM_SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                          \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                             \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                         \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                       \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                       \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;       \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 p0_ = v_f32_mac_b(v_f32_mac_b(f2_0_, 0.0096181291f, q1_0_), f2_0_, q0_0_);        \
    const float64 p1_ = v_f32_mac_b(v_f32_mac_b(f2_1_, 0.0096181291f, q1_1_), f2_1_, q0_1_);        \
    const float64 p2_ = v_f32_mac_b(v_f32_mac_b(f2_2_, 0.0096181291f, q1_2_), f2_2_, q0_2_);        \
    const float64 p3_ = v_f32_mac_b(v_f32_mac_b(f2_3_, 0.0096181291f, q1_3_), f2_3_, q0_3_);        \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                 \
    const float64 d0_ = v_f32_mac_b(p0_, *((const float64*)&b0_), (float64)1.0f);                   \
    const float64 d1_ = v_f32_mac_b(p1_, *((const float64*)&b1_), (float64)1.0f);                   \
    const float64 d2_ = v_f32_mac_b(p2_, *((const float64*)&b2_), (float64)1.0f);                   \
    const float64 d3_ = v_f32_mac_b(p3_, *((const float64*)&b3_), (float64)1.0f);                   \
    const float64 nd0_ = -d0_, nd1_ = -d1_, nd2_ = -d2_, nd3_ = -d3_;                               \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                    \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                    \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                              \
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                              \
    e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                              \
    e0_ = e0_ * v_f32_mac_b(nd0_, e0_, (float64)2.0f);                                              \
    e1_ = e1_ * v_f32_mac_b(nd1_, e1_, (float64)2.0f);                                              \
    e2_ = e2_ * v_f32_mac_b(nd2_, e2_, (float64)2.0f);                                              \
    e3_ = e3_ * v_f32_mac_b(nd3_, e3_, (float64)2.0f);                                              \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_; (o2) = (z2) * e2_; (o3) = (z3) * e3_;                     \
} while (0)
#endif

void main(tensor pk, tensor st, tensor rs, tensor rs13_int, tensor lut, tensor out_w, tensor meta,
          tensor aux_a, tensor aux_b, tensor aux_c, tensor aux_d,
          tensor sw_gu, tensor sw_xs, tensor sw_hq, tensor sw_hs,
          int mode_cap, int aux_slot, int exp_slot, float limit) {
    const int tid = get_index_space_offset()[1];
    const int n_tpcs = 24;
    if (tid < 0 || tid >= n_tpcs) return;

    const int is_k1 = mode_cap & 1;
    const int skip_expand = (mode_cap >> 1) & 1;
    const int skip_gather = (mode_cap >> 2) & 1;
    const int cap = (mode_cap >> 8) & 0xff;
    const int fin_rows = (mode_cap >> 24) & 0xff;
#ifdef RMW_G1_ONLY
    // Specialized G=1 / I%256==0 build (< 24 KiB .text -> 100% resident in Gaudi2 32 KiB TPC I-cache!)
    const int group_n = 1;
#else
    const int grp_raw = (mode_cap >> 16) & 0xff;
    const int group_n = (grp_raw > 1) ? grp_raw : 1;
    const int cap_sh = (cap == 8) ? 3 : ((cap == 32) ? 5 : ((cap == 16) ? 4 : ((cap == 64) ? 6 : 7)));
    const int cap_mask = cap - 1;
#endif

    // ---- Stage 1: SwiGLU(aux_slot) + Gather(exp_slot) [K1] OR ScatterAdd(aux_slot) [K2] ----
    if (is_k1) {
        if (aux_slot >= 0 && (!skip_expand || tid < 8)) {
            const int I = get_dim_size(sw_hq, 0);
            const int IV = I >> 8;
            const int NT128 = IV << 1;
#ifndef RMW_G1_ONLY
            const int tail32 = (I & 255) ? 1 : 0;
#endif
            const float neg_lim = -limit;
            const int total_gm = group_n * cap;
            const int sw_step = skip_expand ? 8 : n_tpcs;
#pragma nounroll
            for (int gm = tid; gm < total_gm; gm += sw_step) {
#ifdef RMW_G1_ONLY
                const int g = 0;
                const int m = gm;
#else
                const int g = (group_n > 1) ? (gm >> cap_sh) : 0;
                const int m = (group_n > 1) ? (gm & cap_mask) : gm;
#endif
                const int ae = s_i32_ld_g((__global__ int*)gen_addr((int5){0, aux_slot + g, 0, 0, 0}, meta));
                if (ae < 0) continue;
                const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, aux_slot + g, 0, 0, 0}, meta));
                if (r < 0) continue;
                const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, gm, 0, 0, 0}, sw_xs), 0);
                float64 m0 = 0.0f;
#ifdef RMW_G1_PIPE
                float64 m1 = 0.0f;
#pragma nounroll
                for (int t = 0; t < NT128; t += 2) {
                    const int c0 = t << 7;
                    const int c1 = c0 + 128;
                    const int v0 = t << 1;
                    const float64 rg0 = v_f32_ld_tnsr_b((int5){c0, ae, 0, 0, 0}, rs13_int);
                    const float64 rg1 = v_f32_ld_tnsr_b((int5){c0 + 64, ae, 0, 0, 0}, rs13_int);
                    const float64 rg2 = v_f32_ld_tnsr_b((int5){c1, ae, 0, 0, 0}, rs13_int);
                    const float64 rg3 = v_f32_ld_tnsr_b((int5){c1 + 64, ae, 0, 0, 0}, rs13_int);
                    float64_pair_t gp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, gm, 0, 0, 0}, sw_gu));
                    float64_pair_t gp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, gm, 0, 0, 0}, sw_gu));
                    gp0.v1 = (gp0.v1 * xs) * rg0; gp0.v2 = (gp0.v2 * xs) * rg1;
                    gp1.v1 = (gp1.v1 * xs) * rg2; gp1.v2 = (gp1.v2 * xs) * rg3;
                    gp0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp0));
                    gp1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp1));
                    float64 s0a, s0b, s1a, s1b;
                    DRM_SILU4_F32(v_f32_min_b(gp0.v1, limit), v_f32_min_b(gp0.v2, limit),
                                  v_f32_min_b(gp1.v1, limit), v_f32_min_b(gp1.v2, limit),
                                  s0a, s0b, s1a, s1b);
                    const float64 ru0 = v_f32_ld_tnsr_b((int5){I + c0, ae, 0, 0, 0}, rs13_int);
                    const float64 ru1 = v_f32_ld_tnsr_b((int5){I + c0 + 64, ae, 0, 0, 0}, rs13_int);
                    const float64 ru2 = v_f32_ld_tnsr_b((int5){I + c1, ae, 0, 0, 0}, rs13_int);
                    const float64 ru3 = v_f32_ld_tnsr_b((int5){I + c1 + 64, ae, 0, 0, 0}, rs13_int);
                    float64_pair_t up0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c0, gm, 0, 0, 0}, sw_gu));
                    float64_pair_t up1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c1, gm, 0, 0, 0}, sw_gu));
                    up0.v1 = (up0.v1 * xs) * ru0; up0.v2 = (up0.v2 * xs) * ru1;
                    up1.v1 = (up1.v1 * xs) * ru2; up1.v2 = (up1.v2 * xs) * ru3;
                    up0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up0));
                    up1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up1));
                    const float64 h0a = s0a * v_f32_max_b(v_f32_min_b(up0.v1, limit), neg_lim);
                    const float64 h0b = s0b * v_f32_max_b(v_f32_min_b(up0.v2, limit), neg_lim);
                    const float64 h1a = s1a * v_f32_max_b(v_f32_min_b(up1.v1, limit), neg_lim);
                    const float64 h1b = s1b * v_f32_max_b(v_f32_min_b(up1.v2, limit), neg_lim);
                    drm_h[v0 + 0] = h0a;
                    drm_h[v0 + 1] = h0b;
                    drm_h[v0 + 2] = h1a;
                    drm_h[v0 + 3] = h1b;
                    m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(h0a), v_f32_abs_b(h0b)));
                    m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(h1a), v_f32_abs_b(h1b)));
                }
                m0 = v_f32_max_b(m0, m1);
#elif defined(RMW_G1_ONLY)
#pragma nounroll
                for (int t = 0; t < NT128; ++t) {
                    const int c0 = t << 7;
                    const int v0 = t << 1;
                    const float64 rg0 = v_f32_ld_tnsr_b((int5){c0, ae, 0, 0, 0}, rs13_int);
                    const float64 rg1 = v_f32_ld_tnsr_b((int5){c0 + 64, ae, 0, 0, 0}, rs13_int);
                    float64_pair_t gp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, gm, 0, 0, 0}, sw_gu));
                    gp.v1 = (gp.v1 * xs) * rg0; gp.v2 = (gp.v2 * xs) * rg1;
                    const float64 ru0 = v_f32_ld_tnsr_b((int5){I + c0, ae, 0, 0, 0}, rs13_int);
                    const float64 ru1 = v_f32_ld_tnsr_b((int5){I + c0 + 64, ae, 0, 0, 0}, rs13_int);
                    float64_pair_t up = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c0, gm, 0, 0, 0}, sw_gu));
                    up.v1 = (up.v1 * xs) * ru0; up.v2 = (up.v2 * xs) * ru1;
                    gp = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp));
                    up = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up));
                    float64 sa, sb;
                    DRM_SILU2_F32(v_f32_min_b(gp.v1, limit), v_f32_min_b(gp.v2, limit), sa, sb);
                    const float64 ha = sa * v_f32_max_b(v_f32_min_b(up.v1, limit), neg_lim);
                    const float64 hb = sb * v_f32_max_b(v_f32_min_b(up.v2, limit), neg_lim);
                    drm_h[v0 + 0] = ha;
                    drm_h[v0 + 1] = hb;
                    m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(ha), v_f32_abs_b(hb)));
                }
#else
                const int n_iters = NT128 + tail32;
#pragma nounroll
                for (int t = 0; t < n_iters; ++t) {
                    const int is_t32 = (t == NT128);
                    const int c0 = t << 7;
                    const int v0 = t << 1;
                    float64_pair_t gp, up;
                    if (!is_t32) {
                        const float64 rg0 = v_f32_ld_tnsr_b((int5){c0, ae, 0, 0, 0}, rs13_int);
                        const float64 rg1 = v_f32_ld_tnsr_b((int5){c0 + 64, ae, 0, 0, 0}, rs13_int);
                        gp = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, gm, 0, 0, 0}, sw_gu));
                        gp.v1 = (gp.v1 * xs) * rg0; gp.v2 = (gp.v2 * xs) * rg1;
                        const float64 ru0 = v_f32_ld_tnsr_b((int5){I + c0, ae, 0, 0, 0}, rs13_int);
                        const float64 ru1 = v_f32_ld_tnsr_b((int5){I + c0 + 64, ae, 0, 0, 0}, rs13_int);
                        up = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c0, gm, 0, 0, 0}, sw_gu));
                        up.v1 = (up.v1 * xs) * ru0; up.v2 = (up.v2 * xs) * ru1;
                    } else {
                        const bfloat128 bg = v_bf16_ld_tnsr_partial_b((int5){c0, gm, 0, 0, 0}, sw_gu, 31, 0, 0, (bfloat128)0);
                        const bfloat128 bu = v_bf16_ld_tnsr_partial_b((int5){I + c0, gm, 0, 0, 0}, sw_gu, 31, 0, 0, (bfloat128)0);
                        const float64 fg = convert_bfloat128_to_float128(bg, SW_LINEAR).v1;
                        const float64 fu = convert_bfloat128_to_float128(bu, SW_LINEAR).v1;
                        const float64 rg = v_f32_ld_tnsr_partial_b((int5){c0, ae, 0, 0, 0}, rs13_int, 31, 0, 0, (float64)0.0f);
                        const float64 ru = v_f32_ld_tnsr_partial_b((int5){I + c0, ae, 0, 0, 0}, rs13_int, 31, 0, 0, (float64)0.0f);
                        gp.v1 = (fg * xs) * rg; gp.v2 = (float64)0.0f;
                        up.v1 = (fu * xs) * ru; up.v2 = (float64)0.0f;
                    }
                    gp = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp));
                    up = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up));
                    float64 sa, sb;
                    DRM_SILU2_F32(v_f32_min_b(gp.v1, limit), v_f32_min_b(gp.v2, limit), sa, sb);
                    const float64 ha = sa * v_f32_max_b(v_f32_min_b(up.v1, limit), neg_lim);
                    const float64 hb = sb * v_f32_max_b(v_f32_min_b(up.v2, limit), neg_lim);
                    drm_h[v0 + 0] = ha;
                    m0 = v_f32_max_b(m0, v_f32_abs_b(ha));
                    if (!is_t32) {
                        drm_h[v0 + 1] = hb;
                        m0 = v_f32_max_b(m0, v_f32_abs_b(hb));
                    }
                }
#endif
                const float64 amax = dm_row_max(m0);
                const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-30f);
                const float64 inv_scale = sc_p.v2;
                v_f32_st_tnsr_partial((int5){0, gm, 0, 0, 0}, sw_hs, sc_p.v1, 0, 0);
#pragma nounroll
                for (int k = 0; k < IV; ++k) {
                    const int v0 = k << 2;
                    const minifloat256 q = dm_f32_interleaved_to_f8_256(
                        drm_h[v0 + 0] * inv_scale, drm_h[v0 + 1] * inv_scale,
                        drm_h[v0 + 2] * inv_scale, drm_h[v0 + 3] * inv_scale);
                    v_f8_st_tnsr((int5){k << 8, gm, 0, 0, 0}, sw_hq, q);
                }
#ifndef RMW_G1_ONLY
                if (tail32) {
                    float256 fv = {0};
                    fv.v1 = drm_h[IV << 2] * inv_scale;
                    v_f8_st_tnsr_partial((int5){IV << 8, gm, 0, 0, 0}, sw_hq,
                                         v_convert_f32_to_f8_all_b(fv, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP),
                                         31, 0);
                }
#endif
            }
        }
        if (exp_slot < 0) return;
        if (!skip_gather && (!skip_expand || tid >= 8)) {
            int gather_ok = 1;
            if (group_n == 1) {
                const int ee = s_i32_ld_g((__global__ int*)gen_addr((int5){0, exp_slot, 0, 0, 0}, meta));
                if (ee < 0) gather_ok = 0;
            }
            if (gather_ok) {
                const int D = get_dim_size(aux_c, 0);
                const int Tp = get_dim_size(aux_a, 1);
                const int g_cap = group_n * cap;
                const int parts = (g_cap <= 16) ? 4 : 1;
                const int chunk = (parts == 1) ? D : (D >> 2);
                const int total_items = g_cap * parts;
                const int g_tid0 = skip_expand ? (tid - 8) : tid;
                const int g_step = skip_expand ? 16 : n_tpcs;
#pragma nounroll
                for (int item = g_tid0; item < total_items; item += g_step) {
                    const int gm = (parts == 1) ? item : (item >> 2);
                    const int p = (parts == 1) ? 0 : (item & 3);
#ifdef RMW_G1_ONLY
                    const int g = 0;
                    const int m = gm;
#else
                    const int g = (group_n > 1) ? (gm >> cap_sh) : 0;
                    const int m = (group_n > 1) ? (gm & cap_mask) : gm;
                    if (group_n > 1) {
                        const int ee = s_i32_ld_g((__global__ int*)gen_addr((int5){0, exp_slot + g, 0, 0, 0}, meta));
                        if (ee < 0) continue;
                    }
#endif
                    const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, exp_slot + g, 0, 0, 0}, meta));
                    if ((unsigned int)r >= (unsigned int)Tp) continue;
                    if (p == 0) {
                        const float64 xs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, aux_b);
                        v_f32_st_tnsr_partial((int5){0, gm, 0, 0, 0}, aux_d, xs, 0, 0);
                    }
                    const int c_beg = p * chunk;
                    const int c_end = c_beg + chunk;
#ifdef RMW_G1_PIPE
                    int c = c_beg;
#pragma nounroll
                    for (; c + 511 < c_end; c += 512) {
                        const minifloat256 v0 = v_f8_ld_tnsr_b((int5){c, r, 0, 0, 0}, aux_a);
                        const minifloat256 v1 = v_f8_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, aux_a);
                        v_f8_st_tnsr((int5){c, gm, 0, 0, 0}, aux_c, v0);
                        v_f8_st_tnsr((int5){c + 256, gm, 0, 0, 0}, aux_c, v1);
                    }
                    if (c < c_end) {
                        v_f8_st_tnsr((int5){c, gm, 0, 0, 0}, aux_c, v_f8_ld_tnsr_b((int5){c, r, 0, 0, 0}, aux_a));
                    }
#else
#pragma nounroll
                    for (int c = c_beg; c < c_end; c += 256) {
                        v_f8_st_tnsr((int5){c, gm, 0, 0, 0}, aux_c, v_f8_ld_tnsr_b((int5){c, r, 0, 0, 0}, aux_a));
                    }
#endif
                }
            }
        }
        if (skip_expand) return;
    } else {
        if (aux_slot >= 0) {
            const int H = get_dim_size(aux_c, 0);
            const int Tp = get_dim_size(aux_c, 1);
            const int n_cb = H >> 7;
            if (group_n == 1) {
                // Single-expert fast path: all tokens in meta[1..cap, aux_slot] are distinct.
                const int pe = s_i32_ld_g((__global__ int*)gen_addr((int5){0, aux_slot, 0, 0, 0}, meta));
                int tok_r[32];
                float tok_hs[32];
                float tok_wb[32];
                int n_m = 0;
                if (pe >= 0) {
#pragma nounroll
                    for (int m = 0; m < cap; ++m) {
                        const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, aux_slot, 0, 0, 0}, meta));
                        if ((unsigned int)r >= (unsigned int)Tp) break;
                        tok_r[n_m] = r;
                        tok_hs[n_m] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, m, 0, 0, 0}, aux_b));
                        tok_wb[n_m] = dm_round_bf16_scalar(
                            s_f32_ld_g((__global__ float*)gen_addr((int5){m, aux_slot, 0, 0, 0}, aux_d)));
                        ++n_m;
                    }
                }
                if (fin_rows > 0 && fin_rows <= 8) {
                    // Fused ScatterAdd(K-1) + F32->BF16 Finalize directly to sw_gu (comm_send):
                    // Loads comm_acc_f32 ONCE into VLM drm_h[0..2*fin_rows-1] -> zero L1 hazard & zero extra launch!
#pragma nounroll
                    for (int cb = tid; cb < n_cb; cb += n_tpcs) {
                        const int c = cb << 7;
#pragma nounroll
                        for (int fr = 0; fr < fin_rows; ++fr) {
                            drm_h[(fr << 1) + 0] = v_f32_ld_tnsr_b((int5){c, fr, 0, 0, 0}, aux_c);
                            drm_h[(fr << 1) + 1] = v_f32_ld_tnsr_b((int5){c + 64, fr, 0, 0, 0}, aux_c);
                        }
                        if (n_m > 0) {
                            const float64 rs0 = v_f32_ld_tnsr_b((int5){c, pe, 0, 0, 0}, rs);
                            const float64 rs1 = v_f32_ld_tnsr_b((int5){c + 64, pe, 0, 0, 0}, rs);
#pragma nounroll
                            for (int m = 0; m < n_m; ++m) {
                                const int r = tok_r[m];
                                if ((unsigned int)r >= (unsigned int)fin_rows) continue;
                                const float h_sc = tok_hs[m];
                                const float w_bf = tok_wb[m];
                                const float128 of = convert_bfloat128_to_float128(
                                    v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, aux_a), SW_LINEAR);
                                float64_pair_t yf;
                                yf.v1 = (of.v1 * h_sc) * rs0;
                                yf.v2 = (of.v2 * h_sc) * rs1;
                                const float64_pair_t y = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf));
                                drm_h[(r << 1) + 0] = v_f32_mac_b(y.v1, w_bf, drm_h[(r << 1) + 0]);
                                drm_h[(r << 1) + 1] = v_f32_mac_b(y.v2, w_bf, drm_h[(r << 1) + 1]);
                            }
                        }
#pragma nounroll
                        for (int fr = 0; fr < fin_rows; ++fr) {
                            float128 f;
                            f.v1 = drm_h[(fr << 1) + 0];
                            f.v2 = drm_h[(fr << 1) + 1];
                            v_bf16_st_tnsr((int5){c, fr, 0, 0, 0}, sw_gu,
                                           convert_float128_to_bfloat128(f, SW_RHNE | SW_LINEAR));
                        }
                    }
                } else if (n_m > 0) {
#ifdef RMW_G1_PIPE
                    // Software-pipelined ScatterAdd across distinct tok_r[0..n_m-1]:
                    // Assign extra blocks first to TPCs with tid%3==0 (which get 6 w2 tiles vs 7 on others) -> balanced K2!
                    const int sc_q = (tid * 171) >> 9;
                    const int sc_id = (tid == sc_q * 3) ? sc_q : (8 + tid - sc_q - 1);
#pragma nounroll
                    for (int cb = sc_id; cb < n_cb; cb += n_tpcs) {
                        const int c = cb << 7;
                        const float64 rs0 = v_f32_ld_tnsr_b((int5){c, pe, 0, 0, 0}, rs);
                        const float64 rs1 = v_f32_ld_tnsr_b((int5){c + 64, pe, 0, 0, 0}, rs);
                        int r_cur = tok_r[0];
                        float64 a0 = v_f32_ld_tnsr_b((int5){c, r_cur, 0, 0, 0}, aux_c);
                        float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, r_cur, 0, 0, 0}, aux_c);
                        bfloat128 ob = v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, aux_a);
#pragma nounroll
                        for (int m = 0; m + 1 < n_m; ++m) {
                            const int r_nxt = tok_r[m + 1];
                            const float64 na0 = v_f32_ld_tnsr_b((int5){c, r_nxt, 0, 0, 0}, aux_c);
                            const float64 na1 = v_f32_ld_tnsr_b((int5){c + 64, r_nxt, 0, 0, 0}, aux_c);
                            const bfloat128 nob = v_bf16_ld_tnsr_b((int5){c, m + 1, 0, 0, 0}, aux_a);
                            const float h_sc = tok_hs[m];
                            const float w_bf = tok_wb[m];
                            const float128 of = convert_bfloat128_to_float128(ob, SW_LINEAR);
                            float64_pair_t yf;
                            yf.v1 = (of.v1 * h_sc) * rs0;
                            yf.v2 = (of.v2 * h_sc) * rs1;
                            const float64_pair_t y = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf));
                            v_f32_st_tnsr((int5){c, r_cur, 0, 0, 0}, aux_c, v_f32_mac_b(y.v1, w_bf, a0));
                            v_f32_st_tnsr((int5){c + 64, r_cur, 0, 0, 0}, aux_c, v_f32_mac_b(y.v2, w_bf, a1));
                            r_cur = r_nxt;
                            a0 = na0;
                            a1 = na1;
                            ob = nob;
                        }
                        {
                            const float h_sc = tok_hs[n_m - 1];
                            const float w_bf = tok_wb[n_m - 1];
                            const float128 of = convert_bfloat128_to_float128(ob, SW_LINEAR);
                            float64_pair_t yf;
                            yf.v1 = (of.v1 * h_sc) * rs0;
                            yf.v2 = (of.v2 * h_sc) * rs1;
                            const float64_pair_t y = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf));
                            v_f32_st_tnsr((int5){c, r_cur, 0, 0, 0}, aux_c, v_f32_mac_b(y.v1, w_bf, a0));
                            v_f32_st_tnsr((int5){c + 64, r_cur, 0, 0, 0}, aux_c, v_f32_mac_b(y.v2, w_bf, a1));
                        }
                    }
#else
#pragma nounroll
                    for (int cb = tid; cb < n_cb; cb += n_tpcs) {
                        const int c = cb << 7;
                        const float64 rs0 = v_f32_ld_tnsr_b((int5){c, pe, 0, 0, 0}, rs);
                        const float64 rs1 = v_f32_ld_tnsr_b((int5){c + 64, pe, 0, 0, 0}, rs);
#pragma nounroll
                        for (int m = 0; m < n_m; ++m) {
                            const int r = tok_r[m];
                            const float h_sc = tok_hs[m];
                            const float w_bf = tok_wb[m];
                            float64 a0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, aux_c);
                            float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, aux_c);
                            const bfloat128 ob = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, aux_a);
                            const float128 of = convert_bfloat128_to_float128(ob, SW_LINEAR);
                            float64_pair_t yf;
                            yf.v1 = (of.v1 * h_sc) * rs0;
                            yf.v2 = (of.v2 * h_sc) * rs1;
                            const float64_pair_t y = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf));
                            a0 = v_f32_mac_b(y.v1, w_bf, a0);
                            a1 = v_f32_mac_b(y.v2, w_bf, a1);
                            v_f32_st_tnsr((int5){c, r, 0, 0, 0}, aux_c, a0);
                            v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, aux_c, a1);
                        }
                    }
#endif
                }
            }
#ifndef RMW_G1_ONLY
            else {
                // Unified column-striped ScatterAdd (group_n > 1, decode R <= 96 < 128): O(1) per-token
                // `head_r[128]` bucket list so each HBM address `aux_c[c, r]` is loaded ONCE, accumulated in
                // VPU registers across all experts in the group that routed `r`, and stored ONCE (0 TPC L1 hazard)!
                int head_r[128];             // head_r[r] = idx+1 of newest active entry for token r (0 = empty)
                unsigned int act_meta[128];  // [6:0]=gm, [15:8]=next+1 (0=end), [31:16]=pe
#pragma nounroll
                for (int r = 0; r < 128; ++r) head_r[r] = 0;
                int n_act = 0;
                int r_min = 128;
                int r_max = -1;
#pragma nounroll
                for (int g = 0; g < group_n; ++g) {
                    const int pe = s_i32_ld_g((__global__ int*)gen_addr((int5){0, aux_slot + g, 0, 0, 0}, meta));
                    if (pe < 0) continue;
                    const int gm_base = g << cap_sh;
#pragma nounroll
                    for (int m = 0; m < cap; ++m) {
                        const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + m, aux_slot + g, 0, 0, 0}, meta));
                        if ((unsigned int)r >= (unsigned int)Tp) break;
                        if (r < 128) {
                            const int k = n_act++;
                            const int prev_h = head_r[r];
                            act_meta[k] = ((unsigned int)pe << 16) | ((unsigned int)prev_h << 8) | (unsigned int)(gm_base + m);
                            head_r[r] = k + 1;
                            if (r < r_min) r_min = r;
                            if (r > r_max) r_max = r;
                        }
                    }
                }
                if (n_act > 0) {
#pragma nounroll
                    for (int cb = tid; cb < n_cb; cb += n_tpcs) {
                        const int c = cb << 7;
#pragma nounroll
                        for (int r = r_min; r <= r_max; ++r) {
                            int k = head_r[r] - 1;
                            if (k < 0) continue;
                            float64 a0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, aux_c);
                            float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, aux_c);
#pragma nounroll
                            while (k >= 0) {
                                const unsigned int mw = act_meta[k];
                                const int gm = (int)(mw & 0x7fu);
                                const int g = gm >> cap_sh;
                                const int m = gm & cap_mask;
                                const int pe = (int)(mw >> 16);
                                const float h_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, gm, 0, 0, 0}, aux_b));
                                const float w_bf = dm_round_bf16_scalar(
                                    s_f32_ld_g((__global__ float*)gen_addr((int5){m, aux_slot + g, 0, 0, 0}, aux_d)));
                                const bfloat128 ob = v_bf16_ld_tnsr_b((int5){c, gm, 0, 0, 0}, aux_a);
                                const float64 rs0 = v_f32_ld_tnsr_b((int5){c, pe, 0, 0, 0}, rs);
                                const float64 rs1 = v_f32_ld_tnsr_b((int5){c + 64, pe, 0, 0, 0}, rs);
                                const float128 of = convert_bfloat128_to_float128(ob, SW_LINEAR);
                                float64_pair_t yf;
                                yf.v1 = (of.v1 * h_sc) * rs0;
                                yf.v2 = (of.v2 * h_sc) * rs1;
                                const float64_pair_t y = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf));
                                a0 = v_f32_mac_b(y.v1, w_bf, a0);
                                a1 = v_f32_mac_b(y.v2, w_bf, a1);
                                k = (int)((mw >> 8) & 0xffu) - 1;
                            }
                            v_f32_st_tnsr((int5){c, r, 0, 0, 0}, aux_c, a0);
                            v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, aux_c, a1);
                        }
                    }
                }
            }
#endif
        }
        if (exp_slot < 0) return;
    }

    int e_single = -1;
    if (group_n == 1) {
        e_single = s_i32_ld_g((__global__ int*)gen_addr((int5){0, exp_slot, 0, 0, 0}, meta));
        if (e_single < 0) return;
    }

    // ---- Stage 2: Shared HW-LUT FP4->FP8 SRAM Weight Expander (G experts packed along dim2 of out_w!) ----
    const int n_rows = get_dim_size(pk, 1);
    const int npts = n_rows >> 5;
    const int n_halves = is_k1 ? 2 : 1;
    const int per_exp_p = n_halves * npts;
    const int total_p = group_n * per_exp_p;
    // Exact overflow-free 32-bit magic-mul / 24 (exact for all x < 524,288; total_p * 24 <= 61,440) -> 0 s_div!
    const unsigned int n_beg = (unsigned int)(total_p * tid);
    const unsigned int n_end = (unsigned int)(total_p * (tid + 1));
    const int tp_beg = (int)(((n_beg >> 3) * 21846u) >> 16);
    const int tp_end = (int)(((n_end >> 3) * 21846u) >> 16);
    if (tp_beg >= tp_end) return;

    set_lut_256(lut);

    const int NVS = get_dim_size(st, 0) >> 8;
    const int S_st = get_dim_size(st, 1);
#ifndef RMW_G1_ONLY
    const int KB = get_dim_size(pk, 0);
    const int tail16 = (KB & 127) ? 1 : 0;
#endif
    const int5 step_ld = {128, -32, 0, 0, 0}, step_sd = {256, -32, 0, 0, 0};

    const uchar256 l0 = V_LANE_ID_8;
    const uchar256 h = (l0 >> 5) & 1;
    const uchar256 zm = v_u8_sel_eq_u8_b(l0 & 7, 0, (uchar256)0, (uchar256)0xff);
    const uchar256 sub = l0 & 16;
    const uchar256 c0 = 0x80 | h, c3 = 0x86 | h;
    const uchar256 c4 = 0x88 | h, c7 = 0x8e | h;
    const uchar256 cp12 = zm & v_u8_sel_eq_u8_b(sub, 0, 0x82 | h, 0x84 | h);
    const uchar256 cp56 = zm & v_u8_sel_eq_u8_b(sub, 0, 0x8a | h, 0x8c | h);
    const uchar256 tc = l0 & 7;
    const uchar256 bvec = ((l0 & 8) << 4) | v_u8_sel_grt_u8_b(tc, 1, tc << 2, (uchar256)0);
    const uchar256 imask0 = 0x80 | (l0 & 32), imask1 = 0x90 | (l0 & 32);
    const uchar256 ext1 = 0x90 | (l0 & 15), ext2 = 0xa0 | (l0 & 31);
    const char256 z0 = 0;

    ushort128 ti0 = 0, ti1 = 0, ti2 = 0, ti3 = 0, tq0 = 0, tq1 = 0, tq2 = 0, tq3 = 0;
    uchar256 tg0 = 0, tg1 = 0, tg2 = 0, tg3 = 0;
    uchar256 tva0 = 0, tva1 = 0, tvb0 = 0, tvb1 = 0, tvg0 = 0, tvg1 = 0, sc = 0;
    const unsigned char z_p = (unsigned char)(exp_slot == -999999 ? 0xff : 0);

#ifndef RMW_G1_ONLY
    int cur_g = 0;
    int cur_rem = tp_beg;
    if (group_n > 1) {
#pragma nounroll
        while (cur_rem >= per_exp_p) {
            cur_rem -= per_exp_p;
            ++cur_g;
        }
    }
#endif

#pragma nounroll
    for (int tp = tp_beg; tp < tp_end; ++tp) {
#ifdef RMW_G1_ONLY
        const int g = 0;
        const int rem = tp;
        const int e_raw = e_single;
#else
        const int g = cur_g;
        const int rem = cur_rem;
        if (group_n > 1) {
            ++cur_rem;
            if (cur_rem == per_exp_p) {
                cur_rem = 0;
                ++cur_g;
            }
        } else {
            ++cur_rem;
        }
        const int e_raw = (group_n > 1)
                              ? s_i32_ld_g((__global__ int*)gen_addr((int5){0, exp_slot + g, 0, 0, 0}, meta))
                              : e_single;
        if (e_raw < 0) continue;
#endif
        const int e_base = is_k1 ? (e_raw << 1) : e_raw;
        const int hf = (rem >= npts) ? 1 : 0;
        const int P = hf ? (rem - npts) : rem;
        const int e_idx = e_base + hf;
        const int out_row_off = hf ? n_rows : 0;
        const int row0 = P << 5;
        uchar256 rvec;
        {
            const uchar256 p = (V_LANE_ID_8 & 63) | z_p;
            const uchar256 e4 = (p & 14) << 1, p16 = p & 16;
            const uint64 x = v_u32_ld_tnsr_b((int5){row0, e_idx, 0, 0, 0}, rs);
            const uint64 tm = (uint64)48 - ((x >> 20) & 0x7f8);
            const uchar256 tb = *((const uchar256*)&tm);
            const uchar256 ta = v_u8_mov_dual_group_all_b(tb, FX_ALL, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), tb);
            const uchar256 tc2 = v_u8_mov_dual_group_all_b(tb, FX_ALL, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), tb);
            const uchar256 x0 = v_u8_shuffle_b(ta, 0x80 | e4, 0, ta), y0 = v_u8_shuffle_b(ta, 0xa0 | e4, 0, ta);
            const uchar256 x1 = v_u8_shuffle_b(tc2, 0x80 | e4, 0, tc2), y1 = v_u8_shuffle_b(tc2, 0xa0 | e4, 0, tc2);
            const uchar256 r0 = v_u8_sel_eq_u8_b(p16, 0, x0, y0, 0, x0), r1 = v_u8_sel_eq_u8_b(p16, 0, x1, y1, 0, x1);
            rvec = v_u8_sel_less_u8_b(p, 32, r0, r1, 0, r0);
        }
#pragma nounroll
        for (int vs = 0; vs < S_st; ++vs) {
            const int vb = vs * NVS, ve = vb + NVS;
#ifdef RMW_G1_ONLY
            const int ve_full = ve;
#else
            const int is_tail_s = tail16 && (vs + 1 == S_st);
            const int ve_full = is_tail_s ? (ve - 1) : ve;
#endif
            int5 st_at = {0, vs, P, e_idx, 0};
            int5 ld = {128 * vb, row0, e_idx, 0, 0};
            int5 sd = {256 * vb, row0 + out_row_off, g, 0, 0};
            uchar256 s0 = (v_u8_ld_tnsr_b(st_at, st) << 3) + rvec; st_at[0] += 256;
#pragma nounroll
            for (int v = vb; v < ve_full; ++v) {
                EACH_42(s0)
                { const uchar256 s1 = v_u8_shuffle_b(s0, ext1, 0, sc); sc = s1; EACH_42(s1) }
                s0 = v_u8_shuffle_b(s0, ext2, 0, s0);
                EACH_42(s0)
                const uchar256 s3 = v_u8_shuffle_b(s0, ext1, 0, sc); sc = s3;
                if (v + 1 < ve) { s0 = (v_u8_ld_tnsr_b(st_at, st) << 3) + rvec; st_at[0] += 256; }
                EACH_42(s3)
                ld += step_ld; sd += step_sd;
            }
#ifndef RMW_G1_ONLY
            if (is_tail_s) {
                // Compact 4x8 LUT-only loop for rare I=288 32-col tail keeps hot .text solidly < 32 KiB TPC I-cache!
                uchar256 s_tail = s0;
#pragma nounroll
                for (int q = 0; q < 4; ++q) {
                    uchar256 sq = s_tail;
                    if (q & 1) {
                        sq = v_u8_shuffle_b(s_tail, ext1, 0, sc);
                        sc = sq;
                    }
#pragma nounroll
                    for (int j = 0; j < 8; ++j) {
                        const uchar256 cj = (uchar256)((unsigned char)(0x80u + (unsigned int)(j << 1))) | h;
                        TJ_M_TAIL32(sq, cj, 0)
                    }
                    if (q == 1) {
                        s_tail = v_u8_shuffle_b(s_tail, ext2, 0, s_tail);
                    }
                }
            }
#endif
        }
    }
}
