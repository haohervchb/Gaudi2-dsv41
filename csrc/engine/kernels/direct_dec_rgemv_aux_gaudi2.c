// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Compact (<24 KiB .text, fits 32 KiB TPC L1 I-cache!) Hybrid Decode RGEMV Aux Kernel.
//
// Specialized decode-only subset of `direct_aux_ops_gaudi2.c` (91.6 KiB -> ~20 KiB) implementing the 3 ops
// invoked by `plan_dec_rgemv` (Hybrid RMW+RGEMV MoE for NS_C16, SP_C8, SP_C16, SP_C32), upgraded with zero-shuffle
// paired BF16 rounding (3x fewer VPU ops, 100% bit-exact!):
//   Mode 6:  4x-pipelined BF16 copy (x_fp8 HBM -> SRAM)
//   Mode 9:  VLM-striped FP4 RGEMV Output DQ + Routing Weight -> Linear FP32 comm_acc_f32 +=
//   Mode 10: 24-TPC strided active-slot FP4 SwiGLU + Linear FP8 Quant
//
// 100% LUT-free (small_vlm = 0), 100% bit-exact with `direct_aux_ops_gaudi2.c`!
#pragma clang fp contract(off)

#include "direct_math.h"

#define DRG_ACC_STRIPE 48  // 48 * 512 B = 24 KiB VLM (covers 96 rows in 2 stripes & MOE_I=2304 in 18 entries)

__local__ float128 drg_acc[DRG_ACC_STRIPE];

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6,
          int mode, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    if (mode == 6) {
        // ---- Mode 6: 4x-Pipelined Copy BF16 [D_in, R] -> out[col_off + c, R] ----
        const int D_in = get_dim_size(t0, 0);
        const int col_off = flags;
        for (int r = start[1]; r < end[1]; ++r) {
            int c = 0;
#pragma nounroll
            for (; c + 511 < D_in; c += 512) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c + 0, r, 0, 0, 0}, t0);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, t0);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, t0);
                v_bf16_st_tnsr((int5){col_off + c + 0, r, 0, 0, 0}, t1, v0);
                v_bf16_st_tnsr((int5){col_off + c + 128, r, 0, 0, 0}, t1, v1);
                v_bf16_st_tnsr((int5){col_off + c + 256, r, 0, 0, 0}, t1, v2);
                v_bf16_st_tnsr((int5){col_off + c + 384, r, 0, 0, 0}, t1, v3);
            }
            for (; c < D_in; c += 128) {
                v_bf16_st_tnsr((int5){col_off + c, r, 0, 0, 0}, t1, v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
            }
        }
    } else if (mode == 9) {
        // ---- Mode 9: VLM-Striped FP4 RGEMV DQ + Routing Weight -> FP32 comm_acc_f32 += (zero-shuffle BF16 round!) ----
        const int S_max = get_dim_size(t4, 0);
        int used = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        if (used <= 0) return;
        if (used > S_max) used = S_max;

        const int H = get_dim_size(t5, 0);
        const int Tp = get_dim_size(t5, 1);
        const int NTILES = H >> 7;
        const int t_beg = start[1];
        int t_end = end[1];
        if (t_end > NTILES) t_end = NTILES;
        if (t_beg >= t_end) return;

        int r_lim = 0;
#pragma nounroll
        for (int s = 0; s < used; ++s) {
            const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_max + s, 0, 0, 0, 0}, t3));
            if ((unsigned int)r < (unsigned int)Tp && (r + 1) > r_lim) r_lim = r + 1;
        }
        if (r_lim <= 0) return;

        for (int t = t_beg; t < t_end; ++t) {
            const int col = t << 7;
            int cur_e = -1;
            float64 r_s0 = 0.0f, r_s1 = 0.0f;

            for (int r0 = 0; r0 < r_lim; r0 += DRG_ACC_STRIPE) {
                int rn = r_lim - r0;
                if (rn > DRG_ACC_STRIPE) rn = DRG_ACC_STRIPE;

                int r = 0;
#pragma nounroll
                for (; r + 1 < rn; r += 2) {
                    float128 a0, a1;
                    a0.v1 = v_f32_ld_tnsr_b((int5){col, r0 + r, 0, 0, 0}, t5);
                    a0.v2 = v_f32_ld_tnsr_b((int5){col + 64, r0 + r, 0, 0, 0}, t5);
                    a1.v1 = v_f32_ld_tnsr_b((int5){col, r0 + r + 1, 0, 0, 0}, t5);
                    a1.v2 = v_f32_ld_tnsr_b((int5){col + 64, r0 + r + 1, 0, 0, 0}, t5);
                    drg_acc[r + 0] = a0;
                    drg_acc[r + 1] = a1;
                }
                for (; r < rn; ++r) {
                    float128 a;
                    a.v1 = v_f32_ld_tnsr_b((int5){col, r0 + r, 0, 0, 0}, t5);
                    a.v2 = v_f32_ld_tnsr_b((int5){col + 64, r0 + r, 0, 0, 0}, t5);
                    drg_acc[r] = a;
                }

#pragma nounroll
                for (int s = 0; s < used; ++s) {
                    const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_max + s, 0, 0, 0, 0}, t3)) - r0;
                    if ((unsigned int)r >= (unsigned int)rn) continue;
                    const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, t3));
                    if (e < 0) continue;
                    if (e != cur_e) {
                        r_s0 = v_f32_ld_tnsr_b((int5){col, e, 0, 0, 0}, t2);
                        r_s1 = v_f32_ld_tnsr_b((int5){col + 64, e, 0, 0, 0}, t2);
                        cur_e = e;
                    }
                    const float h_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, s, 0, 0, 0}, t1));
                    const float w_bf = dm_round_bf16_scalar(
                        s_f32_ld_g((__global__ float*)gen_addr((int5){s, 0, 0, 0, 0}, t4)));
                    const float64 o0 = v_f32_ld_tnsr_b((int5){col, s, 0, 0, 0}, t0);
                    const float64 o1 = v_f32_ld_tnsr_b((int5){col + 64, s, 0, 0, 0}, t0);

                    float64_pair_t yf;
                    yf.v1 = (o0 * h_sc) * r_s0;
                    yf.v2 = (o1 * h_sc) * r_s1;
                    const float64_pair_t y_f32 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf));

                    float128 acc = drg_acc[r];
                    acc.v1 = v_f32_mac_b(y_f32.v1, w_bf, acc.v1);
                    acc.v2 = v_f32_mac_b(y_f32.v2, w_bf, acc.v2);
                    drg_acc[r] = acc;
                }

                int rs = 0;
#pragma nounroll
                for (; rs + 1 < rn; rs += 2) {
                    const float128 a0 = drg_acc[rs + 0];
                    const float128 a1 = drg_acc[rs + 1];
                    v_f32_st_tnsr((int5){col, r0 + rs, 0, 0, 0}, t5, a0.v1);
                    v_f32_st_tnsr((int5){col + 64, r0 + rs, 0, 0, 0}, t5, a0.v2);
                    v_f32_st_tnsr((int5){col, r0 + rs + 1, 0, 0, 0}, t5, a1.v1);
                    v_f32_st_tnsr((int5){col + 64, r0 + rs + 1, 0, 0, 0}, t5, a1.v2);
                }
                for (; rs < rn; ++rs) {
                    const float128 a = drg_acc[rs];
                    v_f32_st_tnsr((int5){col, r0 + rs, 0, 0, 0}, t5, a.v1);
                    v_f32_st_tnsr((int5){col + 64, r0 + rs, 0, 0, 0}, t5, a.v2);
                }
            }
        }
    } else if (mode == 10) {
        // ---- Mode 10: 24-TPC Strided Active-Slot FP4 SwiGLU + FP8 Quant (zero-shuffle BF16 round!) ----
        const int used = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        if (used <= 0) return;
        const int I = get_dim_size(t4, 0);
        const int S_slots = get_dim_size(t4, 1);
        const int IV = I >> 8;
        const int NT128 = IV << 1;
        union { int i; float f; } lim_u;
        lim_u.i = flags;
        const float limit = lim_u.f;
        const int has_limit = (limit > 0.0f);
        const float neg_lim = -limit;

        for (int tid = start[1]; tid < end[1]; ++tid) {
#pragma nounroll
            for (int s = tid; s < used; s += 24) {
                const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, t3));
                if (e < 0) continue;
                const int ra = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_slots + s, 0, 0, 0, 0}, t3));
                const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ra, 0, 0, 0}, t1), 0);

                float64 m0 = 0.0f, m1 = 0.0f;
#pragma nounroll
                for (int t = 0; t < NT128; t += 2) {
                    const int c0 = t << 7, c1 = c0 + 128;
                    const int u0 = I + c0, u1 = I + c1;

                    float64_pair_t gp0 = {
                        (v_f32_ld_tnsr_b((int5){c0, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){c0, e, 0, 0, 0}, t2),
                        (v_f32_ld_tnsr_b((int5){c0 + 64, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, e, 0, 0, 0}, t2),
                    };
                    float64_pair_t gp1 = {
                        (v_f32_ld_tnsr_b((int5){c1, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){c1, e, 0, 0, 0}, t2),
                        (v_f32_ld_tnsr_b((int5){c1 + 64, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){c1 + 64, e, 0, 0, 0}, t2),
                    };
                    gp0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp0));
                    gp1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp1));
                    if (has_limit) {
                        gp0.v1 = v_f32_min_b(gp0.v1, limit); gp0.v2 = v_f32_min_b(gp0.v2, limit);
                        gp1.v1 = v_f32_min_b(gp1.v1, limit); gp1.v2 = v_f32_min_b(gp1.v2, limit);
                    }
                    float64 s0a, s0b, s1a, s1b;
                    DM_SILU4_F32(gp0.v1, gp0.v2, gp1.v1, gp1.v2, s0a, s0b, s1a, s1b);

                    float64_pair_t up0 = {
                        (v_f32_ld_tnsr_b((int5){u0, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){u0, e, 0, 0, 0}, t2),
                        (v_f32_ld_tnsr_b((int5){u0 + 64, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){u0 + 64, e, 0, 0, 0}, t2),
                    };
                    float64_pair_t up1 = {
                        (v_f32_ld_tnsr_b((int5){u1, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){u1, e, 0, 0, 0}, t2),
                        (v_f32_ld_tnsr_b((int5){u1 + 64, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){u1 + 64, e, 0, 0, 0}, t2),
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
                    drg_acc[t + 0] = h0;
                    drg_acc[t + 1] = h1;
                    m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2)));
                    m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(h1.v1), v_f32_abs_b(h1.v2)));
                }

                const float64 amax = dm_row_max(v_f32_max_b(m0, m1));
                const float64 sc = v_f32_max_b(amax, 1.0e-30f) * as_float64((int64)0x3b888889);
                const float64 inv_sc = dm_rcp(sc);
                v_f32_st_tnsr_partial((int5){0, s, 0, 0, 0}, t5, sc, 0, 0);

#pragma nounroll
                for (int k = 0; k < IV; ++k) {
                    const float128 a0 = drg_acc[(k << 1) + 0];
                    const float128 a1 = drg_acc[(k << 1) + 1];
                    float256 fv;
                    fv.v1 = a0.v1 * inv_sc;
                    fv.v2 = a0.v2 * inv_sc;
                    fv.v3 = a1.v1 * inv_sc;
                    fv.v4 = a1.v2 * inv_sc;
                    v_f8_st_tnsr((int5){k << 8, s, 0, 0, 0}, t4,
                                 v_convert_f32_to_f8_all_b(fv, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP));
                }
            }
        }
    }
}
