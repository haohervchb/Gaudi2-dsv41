// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Compact (<12 KiB .text) Fused FFN Dual-Track SwiGLU + FP8 Quant (Shared Expert + Routed FP4 Experts).
//
// Fuses `direct_swiglu_se576` (Shared Expert, I=576, pow2 FP8 scale) and `direct_aux_ops` Mode 10 (Routed FP4
// Experts, I=2304, linear FP8 scale) into ONE single compact TPC launch after `s_rg1_se1`, eliminating:
//   - The `s_se_sw` SOB barrier and serialization between Shared SwiGLU and Routed SwiGLU
//   - The 42 KiB `direct_aux_ops` cold TPC I-cache thrash inside FFN
//   - Redundant `SW_LINEAR` shuffles on BF16 round-trip in Routed SwiGLU
//
// 100% LUT-free (small_vlm = 0), 100% bit-exact with `direct_swiglu_se576` + `direct_aux_ops` Mode 10!
//
// Tensors (dim 0 fastest):
//   0 se_gu    BF16 [2*SE_I, R]        Shared Expert raw MME output in SRAM (SE_I = 576)
//   1 x_scale  F32  [1, R]             per-row input FP8 scale in SRAM
//   2 se_sw13  F32  [2*SE_I]           Shared Expert linear weight scales in HBM
//   3 se_hq    F8   [SE_I, R]          Shared Expert FP8 output in SRAM
//   4 se_hs    F32  [1, R]             Shared Expert F32 scale in SRAM
//   5 rg_y13   F32  [2*MOE_I, S_slots] Routed Expert FP4 RGEMV w13 output in SRAM (MOE_I = 2304)
//   6 rg_rs13  F32  [2*MOE_I, E_bank]  Routed Expert folded w13 scales in HBM
//   7 rg_plan1 I32  [1 + 2*S_slots]    plan1[0]=used, plan1[1..S]=expert, plan1[1+S..2S]=row
//   8 rg_hq    F8   [MOE_I, S_slots]   Routed Expert FP8 output in SRAM
//   9 rg_hs    F32  [1, S_slots]       Routed Expert F32 scale in SRAM
//
// Scalar SRFs:
//   S0 float limit      (10.0f for DSv4.1-Flash)
//   S1 int   rg_stride  (number of routed worker items W_rg; grid dim 1 = R + W_rg, active TPCs = min(R + W_rg, 24))
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 fsd_se_h[12];   // 12 * 256 B = 3 KiB (covers SE_I <= 768)
__local__ float128 fsd_rg_h[36];  // 36 * 512 B = 18 KiB (covers MOE_I <= 4608)

void main(tensor se_gu, tensor x_scale, tensor se_sw13, tensor se_hq, tensor se_hs,
          tensor rg_y13, tensor rg_rs13, tensor rg_plan1, tensor rg_hq, tensor rg_hs,
          float limit, int rg_stride) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int R = get_dim_size(se_hq, 1);
    const int SE_I = get_dim_size(se_hq, 0);
    const int SE_N64 = SE_I >> 6;
    const int SE_N128 = SE_N64 >> 1;
    const int SE_tail64 = SE_N64 & 1;

    const int MOE_I = get_dim_size(rg_hq, 0);
    const int S_slots = get_dim_size(rg_hq, 1);
    const int MOE_IV = MOE_I >> 8;
    const int MOE_NT128 = MOE_IV << 1;
    const int stride = (rg_stride > 0) ? rg_stride : 24;
    const float neg_lim = -limit;
    const int has_limit = (limit > 0.0f);

    int used = -1;

    for (int item = start[1]; item < end[1]; ++item) {
        if (item < R) {
            // ---- Track A: Shared Expert SwiGLU + Pow2 FP8 Quant (exact match to direct_swiglu_se576) ----
            const int r = item;
            const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, x_scale), 0);
            float64 amax0 = 0.0f, amax1 = 0.0f;

#pragma nounroll
            for (int t = 0; t + 1 < SE_N128; t += 2) {
                const int c0 = t << 7, c1 = c0 + 128;
                const float128 fg0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, se_gu), SW_LINEAR);
                const float128 fu0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){SE_I + c0, r, 0, 0, 0}, se_gu), SW_LINEAR);
                const float128 fg1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, se_gu), SW_LINEAR);
                const float128 fu1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){SE_I + c1, r, 0, 0, 0}, se_gu), SW_LINEAR);

                float64_pair_t g0p = {(fg0.v1 * xs) * v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, se_sw13),
                                      (fg0.v2 * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, se_sw13)};
                float64_pair_t u0p = {(fu0.v1 * xs) * v_f32_ld_tnsr_b((int5){SE_I + c0, 0, 0, 0, 0}, se_sw13),
                                      (fu0.v2 * xs) * v_f32_ld_tnsr_b((int5){SE_I + c0 + 64, 0, 0, 0, 0}, se_sw13)};
                float64_pair_t g1p = {(fg1.v1 * xs) * v_f32_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, se_sw13),
                                      (fg1.v2 * xs) * v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, se_sw13)};
                float64_pair_t u1p = {(fu1.v1 * xs) * v_f32_ld_tnsr_b((int5){SE_I + c1, 0, 0, 0, 0}, se_sw13),
                                      (fu1.v2 * xs) * v_f32_ld_tnsr_b((int5){SE_I + c1 + 64, 0, 0, 0, 0}, se_sw13)};

                g0p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g0p));
                u0p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u0p));
                g1p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g1p));
                u1p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u1p));

                g0p.v1 = v_f32_min_b(g0p.v1, limit); g0p.v2 = v_f32_min_b(g0p.v2, limit);
                g1p.v1 = v_f32_min_b(g1p.v1, limit); g1p.v2 = v_f32_min_b(g1p.v2, limit);
                u0p.v1 = v_f32_max_b(v_f32_min_b(u0p.v1, limit), neg_lim);
                u0p.v2 = v_f32_max_b(v_f32_min_b(u0p.v2, limit), neg_lim);
                u1p.v1 = v_f32_max_b(v_f32_min_b(u1p.v1, limit), neg_lim);
                u1p.v2 = v_f32_max_b(v_f32_min_b(u1p.v2, limit), neg_lim);

                float64 s0a, s0b, s1a, s1b;
                DM_SILU4_F32(g0p.v1, g0p.v2, g1p.v1, g1p.v2, s0a, s0b, s1a, s1b);
                float64_pair_t h0p = {s0a * u0p.v1, s0b * u0p.v2};
                float64_pair_t h1p = {s1a * u1p.v1, s1b * u1p.v2};
                h0p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h0p));
                h1p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h1p));
                fsd_se_h[(t << 1) + 0] = h0p.v1;
                fsd_se_h[(t << 1) + 1] = h0p.v2;
                fsd_se_h[(t << 1) + 2] = h1p.v1;
                fsd_se_h[(t << 1) + 3] = h1p.v2;
                amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(h0p.v1), v_f32_abs_b(h0p.v2)));
                amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(h1p.v1), v_f32_abs_b(h1p.v2)));
            }
            if (SE_tail64) {
                const int v_idx = SE_N128 << 1;
                const int c0 = v_idx << 6;
                const bfloat128 bg = v_bf16_ld_tnsr_partial_b((int5){c0, r, 0, 0, 0}, se_gu, 63, 0, 0, (bfloat128)0);
                const bfloat128 bu = v_bf16_ld_tnsr_partial_b((int5){SE_I + c0, r, 0, 0, 0}, se_gu, 63, 0, 0, (bfloat128)0);
                const float64 fg = convert_bfloat128_to_float128(bg, SW_LINEAR).v1;
                const float64 fu = convert_bfloat128_to_float128(bu, SW_LINEAR).v1;
                float64_pair_t gup = {(fg * xs) * v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, se_sw13),
                                      (fu * xs) * v_f32_ld_tnsr_b((int5){SE_I + c0, 0, 0, 0, 0}, se_sw13)};
                gup = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gup));
                const float64 ga = v_f32_min_b(gup.v1, limit);
                const float64 ua = v_f32_max_b(v_f32_min_b(gup.v2, limit), neg_lim);
                const float64 ha = dm_bf16_round64((ga * dm_sigmoid_f32(ga)) * ua);
                fsd_se_h[v_idx] = ha;
                amax0 = v_f32_max_b(amax0, v_f32_abs_b(ha));
            }

            const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
            const float64_pair_t sc_p = dm_pow2_scale(amax);
            const float64 scale = sc_p.v1;
            const float64 inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, se_hs, scale, 0, 0);

            const int full_256 = SE_N64 >> 2;
#pragma nounroll
            for (int k = 0; k < full_256; ++k) {
                const int v0 = k << 2;
                float256 sc;
                sc.v1 = fsd_se_h[v0 + 0] * inv_scale;
                sc.v2 = fsd_se_h[v0 + 1] * inv_scale;
                sc.v3 = fsd_se_h[v0 + 2] * inv_scale;
                sc.v4 = fsd_se_h[v0 + 3] * inv_scale;
                v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, se_hq,
                             v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP));
            }
            if (SE_tail64) {
                const int v0 = full_256 << 2;
                float256 sc = {0};
                sc.v1 = fsd_se_h[v0] * inv_scale;
                v_f8_st_tnsr_partial((int5){full_256 << 8, r, 0, 0, 0}, se_hq,
                                     v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP),
                                     63, 0);
            }
        } else {
            // ---- Track B: Routed FP4 Expert Strided SwiGLU + Linear FP8 Quant (bit-exact w/ aux Mode 10!) ----
            if (used < 0) {
                used = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, rg_plan1));
                if (used > S_slots) used = S_slots;
            }
            const int tid = item - R;
#pragma nounroll
            for (int s = tid; s < used; s += stride) {
                const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, rg_plan1));
                if (e < 0) continue;
                const int ra = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_slots + s, 0, 0, 0, 0}, rg_plan1));
                const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ra, 0, 0, 0}, x_scale), 0);

                float64 m0 = 0.0f, m1 = 0.0f;
#pragma nounroll
                for (int t = 0; t < MOE_NT128; t += 2) {
                    const int c0 = t << 7, c1 = c0 + 128;
                    const int u0 = MOE_I + c0, u1 = MOE_I + c1;

                    float64_pair_t gp0 = {
                        (v_f32_ld_tnsr_b((int5){c0, s, 0, 0, 0}, rg_y13) * xs) * v_f32_ld_tnsr_b((int5){c0, e, 0, 0, 0}, rg_rs13),
                        (v_f32_ld_tnsr_b((int5){c0 + 64, s, 0, 0, 0}, rg_y13) * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, e, 0, 0, 0}, rg_rs13),
                    };
                    float64_pair_t gp1 = {
                        (v_f32_ld_tnsr_b((int5){c1, s, 0, 0, 0}, rg_y13) * xs) * v_f32_ld_tnsr_b((int5){c1, e, 0, 0, 0}, rg_rs13),
                        (v_f32_ld_tnsr_b((int5){c1 + 64, s, 0, 0, 0}, rg_y13) * xs) * v_f32_ld_tnsr_b((int5){c1 + 64, e, 0, 0, 0}, rg_rs13),
                    };
                    // Zero-shuffle RHNE BF16 round-trip (exact [0..63],[64..127] lane identity, 3x fewer VPU ops!)
                    gp0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp0));
                    gp1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp1));
                    if (has_limit) {
                        gp0.v1 = v_f32_min_b(gp0.v1, limit); gp0.v2 = v_f32_min_b(gp0.v2, limit);
                        gp1.v1 = v_f32_min_b(gp1.v1, limit); gp1.v2 = v_f32_min_b(gp1.v2, limit);
                    }
                    float64 s0a, s0b, s1a, s1b;
                    DM_SILU4_F32(gp0.v1, gp0.v2, gp1.v1, gp1.v2, s0a, s0b, s1a, s1b);

                    float64_pair_t up0 = {
                        (v_f32_ld_tnsr_b((int5){u0, s, 0, 0, 0}, rg_y13) * xs) * v_f32_ld_tnsr_b((int5){u0, e, 0, 0, 0}, rg_rs13),
                        (v_f32_ld_tnsr_b((int5){u0 + 64, s, 0, 0, 0}, rg_y13) * xs) * v_f32_ld_tnsr_b((int5){u0 + 64, e, 0, 0, 0}, rg_rs13),
                    };
                    float64_pair_t up1 = {
                        (v_f32_ld_tnsr_b((int5){u1, s, 0, 0, 0}, rg_y13) * xs) * v_f32_ld_tnsr_b((int5){u1, e, 0, 0, 0}, rg_rs13),
                        (v_f32_ld_tnsr_b((int5){u1 + 64, s, 0, 0, 0}, rg_y13) * xs) * v_f32_ld_tnsr_b((int5){u1 + 64, e, 0, 0, 0}, rg_rs13),
                    };
                    up0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up0));
                    up1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up1));
                    if (has_limit) {
                        up0.v1 = v_f32_max_b(v_f32_min_b(up0.v1, limit), neg_lim);
                        up0.v2 = v_f32_max_b(v_f32_min_b(up0.v2, limit), neg_lim);
                        up1.v1 = v_f32_max_b(v_f32_min_b(up1.v1, limit), neg_lim);
                        up1.v2 = v_f32_max_b(v_f32_min_b(up1.v2, limit), neg_lim);
                    }
                    float128 h0, h1;
                    h0.v1 = s0a * up0.v1; h0.v2 = s0b * up0.v2;
                    h1.v1 = s1a * up1.v1; h1.v2 = s1b * up1.v2;
                    fsd_rg_h[t + 0] = h0;
                    fsd_rg_h[t + 1] = h1;
                    m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2)));
                    m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(h1.v1), v_f32_abs_b(h1.v2)));
                }

                const float64 amax = dm_row_max(v_f32_max_b(m0, m1));
                const float64 sc = v_f32_max_b(amax, 1.0e-30f) * as_float64((int64)0x3b888889);
                const float64 inv_sc = dm_rcp(sc);
                v_f32_st_tnsr_partial((int5){0, s, 0, 0, 0}, rg_hs, sc, 0, 0);

#pragma nounroll
                for (int k = 0; k < MOE_IV; ++k) {
                    const float128 a0 = fsd_rg_h[(k << 1) + 0];
                    const float128 a1 = fsd_rg_h[(k << 1) + 1];
                    float256 fv;
                    fv.v1 = a0.v1 * inv_sc;
                    fv.v2 = a0.v2 * inv_sc;
                    fv.v3 = a1.v1 * inv_sc;
                    fv.v4 = a1.v2 * inv_sc;
                    v_f8_st_tnsr((int5){k << 8, s, 0, 0, 0}, rg_hq,
                                 v_convert_f32_to_f8_all_b(fv, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP));
                }
            }
        }
    }
}
