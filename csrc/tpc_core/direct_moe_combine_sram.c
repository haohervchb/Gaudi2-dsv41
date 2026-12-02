// Direct-SCAL Standalone TPC-C Kernel: Weighted FP4 MoE Combine + Shared Expert Add Directly in SRAM.
//
// Combines active-slot w2 direct_fp4_rgemv output (o * hs * rs2, rounded to BF16 and weighted by bf16(slot_w) in FP32,
// matching fp4f_combine.c bit-for-bit!) with optional Shared Expert output (already BF16 OR folded dequant via se_sa * se_sw2!)
// and optional accumulate_into_out (for Hot-Expert TP4 y_cold + y_hot in-place sum!).
//
// Tensors (dim 0 fastest):
//   0 o             F32  [H, S_slots]       output of w2 direct_fp4_rgemv in SRAM
//   1 hs            F32  [1, S_slots]       per-slot SwiGLU FP8 scale in SRAM
//   2 rs2           F32  [H, E_bank]        per-expert w2 output-row scales
//   3 plan1         I32  [1 + 2*S_slots]    plan1[0]=used, plan1[1..S]=expert, plan1[1+S..2S]=token row
//   4 slot_w        F32  [S_slots]          per-slot routing weight
//   5 expert_table  I32  [E_max]            optional remap table expert -> bank idx (unread if !(flags & 8))
//   6 se_in         BF16 [H, N_rows]        Shared Expert output (or raw w2 MME output if fold_se_dq); unread if !(flags & 1)
//   7 se_sa         F32  [1, N_rows]        Shared Expert w2 row scale; unread if !(flags & 2)
//   8 se_sw2        F32  [H]                Shared Expert w2 pre-interleaved [even 64, odd 64] col scales; unread if !(flags & 2)
//   9 out           BF16 [H, N_rows]        combined output in SRAM/HBM
// Scalar SRFs:
//   S0 int flags  (bit 0: add_shared_expert; bit 1: fold_se_dq; bit 2: accumulate_into_out; bit 3: use_expert_table)
// Index space: dim 1 = 128-channel tile t [0 .. H/128) (40 tiles for H=5120 -> 24 TPCs!).
#pragma clang fp contract(off)

#include "direct_math.h"

#define CB_ROW_STRIPE 24

__local__ float128 cb_acc[CB_ROW_STRIPE];

void main(tensor o, tensor hs, tensor rs2, tensor plan1, tensor slot_w, tensor expert_table,
          tensor se_in, tensor se_sa, tensor se_sw2, tensor out, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(out, 0);
    const int N_rows = get_dim_size(out, 1);
    const int S_slots = get_dim_size(slot_w, 0);
    const int NTILES = H >> 7;
    const int t_beg = start[1];
    int t_end = end[1];
    if (t_end > NTILES) t_end = NTILES;
    if (t_beg >= t_end) return;

    const int add_se = flags & 1;
    const int fold_se_dq = (flags >> 1) & 1;
    const int accum_out = (flags >> 2) & 1;
    const int use_etab = (flags >> 3) & 1;
    int used = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, plan1));
    if (used > S_slots) used = S_slots;

    for (int r0 = 0; r0 < N_rows; r0 += CB_ROW_STRIPE) {
        int rn = N_rows - r0;
        if (rn > CB_ROW_STRIPE) rn = CB_ROW_STRIPE;

        for (int t = t_beg; t < t_end; ++t) {
            const int col = t << 7;
            const float128 z_f = {0};

            // Initialize stripe accumulator (0, existing out, and/or Shared Expert output)
            float64 sw2_e = 1.0f, sw2_o = 1.0f;
            if (add_se && fold_se_dq) {
                sw2_e = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, se_sw2);
                sw2_o = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, se_sw2);
            }

#pragma nounroll
            for (int r = 0; r < rn; ++r) {
                float128 init = z_f;
                if (accum_out) {
                    init = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){col, r0 + r, 0, 0, 0}, out), SW_LINEAR);
                }
                if (add_se) {
                    const bfloat128 seb = v_bf16_ld_tnsr_b((int5){col, r0 + r, 0, 0, 0}, se_in);
                    if (fold_se_dq) {
                        const float64 a_se = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r0 + r, 0, 0, 0}, se_sa), 0);
                        float64_pair_t sf = v_convert_bf16_to_f32_all_b(seb);
                        sf.v1 = sf.v1 * (sw2_e * a_se);
                        sf.v2 = sf.v2 * (sw2_o * a_se);
                        // Round folded SE output to BF16 then convert to linear F32 to match reference exactly
                        const float128 se_lin = convert_bfloat128_to_float128(v_convert_f32_to_bf16_all_b(sf), SW_LINEAR);
                        init.v1 = init.v1 + se_lin.v1;
                        init.v2 = init.v2 + se_lin.v2;
                    } else {
                        const float128 se_lin = convert_bfloat128_to_float128(seb, SW_LINEAR);
                        init.v1 = init.v1 + se_lin.v1;
                        init.v2 = init.v2 + se_lin.v2;
                    }
                }
                cb_acc[r] = init;
            }

#pragma nounroll
            for (int s = 0; s < used; ++s) {
                const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_slots + s, 0, 0, 0, 0}, plan1)) - r0;
                if ((unsigned int)r >= (unsigned int)rn) continue;
                const int e_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, plan1));
                const int e = use_etab
                                  ? s_i32_ld_g((__global__ int*)gen_addr((int5){e_raw, 0, 0, 0, 0}, expert_table))
                                  : e_raw;
                if (e < 0) continue;

                const float h_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, s, 0, 0, 0}, hs));
                const float w_bf = dm_round_bf16_scalar(s_f32_ld_g((__global__ float*)gen_addr((int5){s, 0, 0, 0, 0}, slot_w)));
                const float64 o0 = v_f32_ld_tnsr_b((int5){col, s, 0, 0, 0}, o);
                const float64 o1 = v_f32_ld_tnsr_b((int5){col + 64, s, 0, 0, 0}, o);
                const float64 r_s0 = v_f32_ld_tnsr_b((int5){col, e, 0, 0, 0}, rs2);
                const float64 r_s1 = v_f32_ld_tnsr_b((int5){col + 64, e, 0, 0, 0}, rs2);

                float64_pair_t yf;
                yf.v1 = (o0 * h_sc) * r_s0;
                yf.v2 = (o1 * h_sc) * r_s1;
                // Zero-shuffle RHNE BF16 round-trip: v_convert_f32_to_bf16_all_b + v_convert_bf16_to_f32_all_b
                // preserves exact [0..63],[64..127] lane positions in 2 instructions (no SW_LINEAR shuffles!).
                const float64_pair_t y_f32 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf));

                float128 acc = cb_acc[r];
                acc.v1 = v_f32_mac_b(y_f32.v1, w_bf, acc.v1);
                acc.v2 = v_f32_mac_b(y_f32.v2, w_bf, acc.v2);
                cb_acc[r] = acc;
            }

#pragma nounroll
            for (int r = 0; r < rn; ++r) {
                v_bf16_st_tnsr((int5){col, r0 + r, 0, 0, 0}, out,
                               dm_f32_pair_to_bf16_linear(cb_acc[r].v1, cb_acc[r].v2));
            }
        }
    }
}
