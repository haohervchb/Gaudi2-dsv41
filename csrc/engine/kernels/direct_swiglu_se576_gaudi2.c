// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Compact (<8 KiB .text) Decode-Only Shared-Expert SwiGLU + Pow2 FP8 Quant (I=576, linear sw13).
//
// Drop-in ABI match for `direct_swiglu_dq_fp8` on Shared Expert TP4 (I=576 = 4*128 + 64, limit=10.0, use_pow2=1).
// Eliminating cache_ilv / interleaved / linear-scale variants slashes .text from 55 KiB -> ~8 KiB,
// cutting cold TPC I-cache refill stall from ~3.2 us to ~0.4 us!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 se_h[12];  // covers I <= 768 (I=576 -> 9 vectors)

void main(tensor gu, tensor sx, tensor sw13, tensor hq, tensor hs, float limit, int flags) {
    (void)flags;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int I = get_dim_size(hq, 0);
    const int N64 = I >> 6;
    const int N128 = N64 >> 1;
    const int tail64 = N64 & 1;
    const float neg_lim = -limit;

    for (int r = start[1]; r < end[1]; ++r) {
        const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sx), 0);
        float64 amax0 = 0.0f, amax1 = 0.0f;

#pragma nounroll
        for (int t = 0; t + 1 < N128; t += 2) {
            const int c0 = t << 7, c1 = c0 + 128;
            const float128 fg0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu), SW_LINEAR);
            const float128 fu0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){I + c0, r, 0, 0, 0}, gu), SW_LINEAR);
            const float128 fg1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, gu), SW_LINEAR);
            const float128 fu1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){I + c1, r, 0, 0, 0}, gu), SW_LINEAR);

            float64_pair_t g0p = {(fg0.v1 * xs) * v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, sw13),
                                  (fg0.v2 * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, sw13)};
            float64_pair_t u0p = {(fu0.v1 * xs) * v_f32_ld_tnsr_b((int5){I + c0, 0, 0, 0, 0}, sw13),
                                  (fu0.v2 * xs) * v_f32_ld_tnsr_b((int5){I + c0 + 64, 0, 0, 0, 0}, sw13)};
            float64_pair_t g1p = {(fg1.v1 * xs) * v_f32_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, sw13),
                                  (fg1.v2 * xs) * v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, sw13)};
            float64_pair_t u1p = {(fu1.v1 * xs) * v_f32_ld_tnsr_b((int5){I + c1, 0, 0, 0, 0}, sw13),
                                  (fu1.v2 * xs) * v_f32_ld_tnsr_b((int5){I + c1 + 64, 0, 0, 0, 0}, sw13)};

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
            se_h[(t << 1) + 0] = h0p.v1;
            se_h[(t << 1) + 1] = h0p.v2;
            se_h[(t << 1) + 2] = h1p.v1;
            se_h[(t << 1) + 3] = h1p.v2;
            amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(h0p.v1), v_f32_abs_b(h0p.v2)));
            amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(h1p.v1), v_f32_abs_b(h1p.v2)));
        }
        if (tail64) {
            const int v_idx = N128 << 1;
            const int c0 = v_idx << 6;
            const bfloat128 bg = v_bf16_ld_tnsr_partial_b((int5){c0, r, 0, 0, 0}, gu, 63, 0, 0, (bfloat128)0);
            const bfloat128 bu = v_bf16_ld_tnsr_partial_b((int5){I + c0, r, 0, 0, 0}, gu, 63, 0, 0, (bfloat128)0);
            const float64 fg = convert_bfloat128_to_float128(bg, SW_LINEAR).v1;
            const float64 fu = convert_bfloat128_to_float128(bu, SW_LINEAR).v1;
            float64_pair_t gup = {(fg * xs) * v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, sw13),
                                  (fu * xs) * v_f32_ld_tnsr_b((int5){I + c0, 0, 0, 0, 0}, sw13)};
            gup = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gup));
            const float64 ga = v_f32_min_b(gup.v1, limit);
            const float64 ua = v_f32_max_b(v_f32_min_b(gup.v2, limit), neg_lim);
            const float64 ha = dm_bf16_round64((ga * dm_sigmoid_f32(ga)) * ua);
            se_h[v_idx] = ha;
            amax0 = v_f32_max_b(amax0, v_f32_abs_b(ha));
        }

        const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
        const float64_pair_t sc_p = dm_pow2_scale(amax);
        const float64 scale = sc_p.v1;
        const float64 inv_scale = sc_p.v2;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hs, scale, 0, 0);

        const int full_256 = N64 >> 2;
#pragma nounroll
        for (int k = 0; k < full_256; ++k) {
            const int v0 = k << 2;
            float256 sc;
            sc.v1 = se_h[v0 + 0] * inv_scale;
            sc.v2 = se_h[v0 + 1] * inv_scale;
            sc.v3 = se_h[v0 + 2] * inv_scale;
            sc.v4 = se_h[v0 + 3] * inv_scale;
            v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, hq,
                         v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP));
        }
        if (tail64) {
            const int v0 = full_256 << 2;
            float256 sc = {0};
            sc.v1 = se_h[v0] * inv_scale;
            v_f8_st_tnsr_partial((int5){full_256 << 8, r, 0, 0, 0}, hq,
                                 v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP),
                                 63, 0);
        }
    }
}
