// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Compact (<16 KiB .text) Fused MLA PV Finalize + Inverse RoPE + Output-Group FP8 Quant.
//
// Fuses `direct_mla_pv_accum_sram` (finalize + inv_rope) and `direct_o_group_quant_fp8` into ONE TPC launch:
//   - Eliminates `s_mla_done` SOB barrier + `direct_o_group_quant_fp8` kernel launch + `S.o_bf16` SRAM round-trip
//     across all 40 layers of decode (`attn_fast`)!
//   - Supports pre-inverted `l_in = 1/l` (`flags & 16`, fed by single-pass fused softmax `direct_fsel_m4`/`m5`)
//     to eliminate `dm_rcp` and `alpha_in` loads, plus Direct-FP32 InvRoPE + All-Interleaved VLM + 4-way FP8 deinterleave.
//   - 100% LUT-free (small_vlm = 0).
//
// Tensors (dim 0 fastest):
//   0 pv_in     F32  [512, 16*R]     final PV tile from MME in SRAM
//   1 o_acc     F32  [512, 16*R]     running F32 PV accumulator (unread when flags & 1)
//   2 alpha_in  F32  [1, 16*R]       rescale factor exp(m_old - m_new) (unread when flags & 1 or flags & 16)
//   3 l_in      F32  [1, 16*R]       finalized softmax denominator (or inv_l when flags & 16)
//   4 q_pos     I32  [R]             query positions for inverse RoPE
//   5 cos_tab   F32  [32, max_seq]   RoPE cos table
//   6 sin_tab   F32  [32, max_seq]   RoPE sin table
//   7 o_g0_q    F8   [4096, R]       group 0 FP8 codes in SRAM (heads 0..7)
//   8 o_g0_s    F32  [1, R]          group 0 F32 scale in SRAM
//   9 o_g1_q    F8   [4096, R]       group 1 FP8 codes in SRAM (heads 8..15)
//  10 o_g1_s    F32  [1, R]          group 1 F32 scale in SRAM
//
// Scalar SRFs:
//   S0 int flags  (bit 0: is_first; bit 1: use_pow2; bit 2: do_inv_rope; bit 4: is_inv_l)
// Index space: dim 1 = item in [0 .. 2 * R) where r = item >> 1, g = item & 1.
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 pvoq_vlm[32];  // 8 heads * 4 tiles = 32 * 256 B = 8 KiB VLM

void main(tensor pv_in, tensor o_acc, tensor alpha_in, tensor l_in,
          tensor q_pos, tensor cos_tab, tensor sin_tab,
          tensor o_g0_q, tensor o_g0_s, tensor o_g1_q, tensor o_g1_s,
          int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int is_first = flags & 1;
    const int use_pow2 = (flags >> 1) & 1;
    const int do_inv_rope = (flags >> 2) & 1;
    const int is_inv_l = (flags >> 4) & 1;
    const int R_eff = get_dim_size(pv_in, 1) >> 4;
    const int max_seq = do_inv_rope ? get_dim_size(cos_tab, 1) : 0;
    const int q_pos_len = do_inv_rope ? get_dim_size(q_pos, 0) : 0;
    const float64 v_one = 1.0f, v_zero = 0.0f;
    const uint64 lid = read_lane_id_4b_b();
    const uchar256 lane1b = read_lane_id_1b_b();
    const uchar256 swap1 = ((lane1b & (unsigned char)63u) ^ (unsigned char)4u) | (unsigned char)0x80u;
    const uchar256 dup2 = (((lane1b & (unsigned char)64u) >> 1) |
                           ((lane1b >> 1) & (unsigned char)28u) |
                           (lane1b & (unsigned char)3u)) | (unsigned char)0x80u;
    const uint64 even_sign_u = v_u32_sel_eq_u32_b(lid & 1u, 0u, (uint64)0x80000000u, (uint64)0u);

    int cached_r = -1;
    float64 cos64 = v_one, ssin64 = v_zero;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item >> 1;
        const int g = item & 1;

        if (r >= R_eff) {
            const minifloat256 z_f8 = (minifloat256)0;
            if (g == 0) {
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, o_g0_s, v_zero, 0, 0);
#pragma nounroll
                for (int k = 0; k < 16; ++k) v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, o_g0_q, z_f8);
            } else {
                v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, o_g1_s, v_zero, 0, 0);
#pragma nounroll
                for (int k = 0; k < 16; ++k) v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, o_g1_q, z_f8);
            }
            continue;
        }

        if (do_inv_rope && r != cached_r) {
            const int q_safe = ((unsigned int)r < (unsigned int)q_pos_len) ? r : 0;
            int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){q_safe, 0, 0, 0, 0}, q_pos));
            if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;
            const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, cos_tab, 31, 0, 0, v_one);
            const float64 s32 = -v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, sin_tab, 31, 0, 0, v_zero);
            const float64 cdg = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 0, 1, 1, DM_ALL_DG, c32);
            const float64 sdg = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 0, 1, 1, DM_ALL_DG, s32);
            const uchar256 cb = v_u8_shuffle_b(*((const uchar256*)&cdg), dup2, 0, *((const uchar256*)&cdg));
            const uchar256 sb = v_u8_shuffle_b(*((const uchar256*)&sdg), dup2, 0, *((const uchar256*)&sdg));
            cos64 = *((const float64*)&cb);
            ssin64 = as_float64((*((const uint64*)&sb)) ^ even_sign_u);
            cached_r = r;
        }

        const int row_base = (r << 4) + (g << 3);
        bfloat128 mb0 = (bfloat128)0, mb1 = (bfloat128)0, mb2 = (bfloat128)0, mb3 = (bfloat128)0;

        // 2-head unrolled Direct-FP32 InvRoPE + All-Interleaved VLM + 4-way FP8 deinterleave
#pragma nounroll
        for (int h = 0; h < 8; h += 2) {
            const int ra = row_base + h;
            const int rb = ra + 1;
            const int va = h << 2;
            const int vb = va + 4;
            const float64 ila = is_inv_l
                ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ra, 0, 0, 0}, l_in), 0)
                : dm_rcp(v_f32_max_b(v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ra, 0, 0, 0}, l_in), 0), 1.0e-30f));
            const float64 ilb = is_inv_l
                ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rb, 0, 0, 0}, l_in), 0)
                : dm_rcp(v_f32_max_b(v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rb, 0, 0, 0}, l_in), 0), 1.0e-30f));
            const float64 ala = is_first ? v_zero
                : (is_inv_l ? ila : (v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ra, 0, 0, 0}, alpha_in), 0) * ila));
            const float64 alb = is_first ? v_zero
                : (is_inv_l ? ilb : (v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, rb, 0, 0, 0}, alpha_in), 0) * ilb));

            float64 oa0 = v_f32_ld_tnsr_b((int5){0,   ra, 0, 0, 0}, pv_in) * ila;
            float64 oa1 = v_f32_ld_tnsr_b((int5){64,  ra, 0, 0, 0}, pv_in) * ila;
            float64 oa2 = v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, pv_in) * ila;
            float64 oa3 = v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, pv_in) * ila;
            float64 ob0 = v_f32_ld_tnsr_b((int5){0,   rb, 0, 0, 0}, pv_in) * ilb;
            float64 ob1 = v_f32_ld_tnsr_b((int5){64,  rb, 0, 0, 0}, pv_in) * ilb;
            float64 ob2 = v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, pv_in) * ilb;
            float64 ob3 = v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, pv_in) * ilb;
            if (!is_first) {
                oa0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   ra, 0, 0, 0}, o_acc), ala, oa0);
                oa1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  ra, 0, 0, 0}, o_acc), ala, oa1);
                oa2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, ra, 0, 0, 0}, o_acc), ala, oa2);
                oa3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, ra, 0, 0, 0}, o_acc), ala, oa3);
                ob0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0,   rb, 0, 0, 0}, o_acc), alb, ob0);
                ob1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64,  rb, 0, 0, 0}, o_acc), alb, ob1);
                ob2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){128, rb, 0, 0, 0}, o_acc), alb, ob2);
                ob3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){192, rb, 0, 0, 0}, o_acc), alb, ob3);
            }
            const bfloat128 ba0 = v_convert_f32_to_bf16_all_b((float64_pair_t){oa0, oa1});
            const bfloat128 ba1 = v_convert_f32_to_bf16_all_b((float64_pair_t){oa2, oa3});
            const bfloat128 bb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){ob0, ob1});
            const bfloat128 bb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){ob2, ob3});
            pvoq_vlm[va + 0] = ba0; pvoq_vlm[va + 1] = ba1;
            pvoq_vlm[vb + 0] = bb0; pvoq_vlm[vb + 1] = bb1;
            mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(ba0));
            mb1 = v_bf16_max_b(mb1, v_bf16_abs_b(ba1));
            mb2 = v_bf16_max_b(mb2, v_bf16_abs_b(bb0));
            mb3 = v_bf16_max_b(mb3, v_bf16_abs_b(bb1));

            float64 oa4 = v_f32_ld_tnsr_b((int5){256, ra, 0, 0, 0}, pv_in) * ila;
            float64 oa5 = v_f32_ld_tnsr_b((int5){320, ra, 0, 0, 0}, pv_in) * ila;
            float64 oa6 = v_f32_ld_tnsr_b((int5){384, ra, 0, 0, 0}, pv_in) * ila;
            float64 oa7 = v_f32_ld_tnsr_b((int5){448, ra, 0, 0, 0}, pv_in) * ila;
            float64 ob4 = v_f32_ld_tnsr_b((int5){256, rb, 0, 0, 0}, pv_in) * ilb;
            float64 ob5 = v_f32_ld_tnsr_b((int5){320, rb, 0, 0, 0}, pv_in) * ilb;
            float64 ob6 = v_f32_ld_tnsr_b((int5){384, rb, 0, 0, 0}, pv_in) * ilb;
            float64 ob7 = v_f32_ld_tnsr_b((int5){448, rb, 0, 0, 0}, pv_in) * ilb;
            if (!is_first) {
                oa4 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){256, ra, 0, 0, 0}, o_acc), ala, oa4);
                oa5 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){320, ra, 0, 0, 0}, o_acc), ala, oa5);
                oa6 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){384, ra, 0, 0, 0}, o_acc), ala, oa6);
                oa7 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){448, ra, 0, 0, 0}, o_acc), ala, oa7);
                ob4 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){256, rb, 0, 0, 0}, o_acc), alb, ob4);
                ob5 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){320, rb, 0, 0, 0}, o_acc), alb, ob5);
                ob6 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){384, rb, 0, 0, 0}, o_acc), alb, ob6);
                ob7 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){448, rb, 0, 0, 0}, o_acc), alb, ob7);
            }
            float64 ra7 = oa7, rb7 = ob7;
            if (do_inv_rope) {
                const float64_pair_t r7p = v_convert_bf16_to_f32_all_b(
                    v_convert_f32_to_bf16_all_b((float64_pair_t){oa7, ob7}));
                const uchar256 sa7_b = v_u8_shuffle_b(*((const uchar256*)&r7p.v1), swap1, 0, *((const uchar256*)&r7p.v1));
                const uchar256 sb7_b = v_u8_shuffle_b(*((const uchar256*)&r7p.v2), swap1, 0, *((const uchar256*)&r7p.v2));
                ra7 = v_f32_mac_b(*((const float64*)&sa7_b), ssin64, r7p.v1 * cos64);
                rb7 = v_f32_mac_b(*((const float64*)&sb7_b), ssin64, r7p.v2 * cos64);
            }
            const bfloat128 ba2 = v_convert_f32_to_bf16_all_b((float64_pair_t){oa4, oa5});
            const bfloat128 ba3 = v_convert_f32_to_bf16_all_b((float64_pair_t){oa6, ra7});
            const bfloat128 bb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){ob4, ob5});
            const bfloat128 bb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){ob6, rb7});
            pvoq_vlm[va + 2] = ba2; pvoq_vlm[va + 3] = ba3;
            pvoq_vlm[vb + 2] = bb2; pvoq_vlm[vb + 3] = bb3;
            mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(ba2));
            mb1 = v_bf16_max_b(mb1, v_bf16_abs_b(ba3));
            mb2 = v_bf16_max_b(mb2, v_bf16_abs_b(bb2));
            mb3 = v_bf16_max_b(mb3, v_bf16_abs_b(bb3));
        }

        const float64_pair_t mxp = v_convert_bf16_to_f32_all_b(
            v_bf16_max_b(v_bf16_max_b(mb0, mb1), v_bf16_max_b(mb2, mb3)));
        const float64 amax = dm_row_max(v_f32_max_b(mxp.v1, mxp.v2));
        const float64_pair_t sc_pair = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
        const float64 sc = sc_pair.v1;
        const float64 inv_sc = sc_pair.v2;
        const bfloat128 inv_sc_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_sc, inv_sc});

        if (g == 0) {
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, o_g0_s, sc, 0, 0);
#pragma nounroll
            for (int k = 0; k < 16; k += 2) {
                minifloat256 f0, f1;
                DM_BF16_ILV4_TO_F8_256_PAIR(
                    v_bf16_mul_b(pvoq_vlm[(k << 1) + 0], inv_sc_bf),
                    v_bf16_mul_b(pvoq_vlm[(k << 1) + 1], inv_sc_bf),
                    v_bf16_mul_b(pvoq_vlm[(k << 1) + 2], inv_sc_bf),
                    v_bf16_mul_b(pvoq_vlm[(k << 1) + 3], inv_sc_bf), f0, f1);
                v_f8_st_tnsr((int5){(k + 0) << 8, r, 0, 0, 0}, o_g0_q, f0);
                v_f8_st_tnsr((int5){(k + 1) << 8, r, 0, 0, 0}, o_g0_q, f1);
            }
        } else {
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, o_g1_s, sc, 0, 0);
#pragma nounroll
            for (int k = 0; k < 16; k += 2) {
                minifloat256 f0, f1;
                DM_BF16_ILV4_TO_F8_256_PAIR(
                    v_bf16_mul_b(pvoq_vlm[(k << 1) + 0], inv_sc_bf),
                    v_bf16_mul_b(pvoq_vlm[(k << 1) + 1], inv_sc_bf),
                    v_bf16_mul_b(pvoq_vlm[(k << 1) + 2], inv_sc_bf),
                    v_bf16_mul_b(pvoq_vlm[(k << 1) + 3], inv_sc_bf), f0, f1);
                v_f8_st_tnsr((int5){(k + 0) << 8, r, 0, 0, 0}, o_g1_q, f0);
                v_f8_st_tnsr((int5){(k + 1) << 8, r, 0, 0, 0}, o_g1_q, f1);
            }
        }
    }
}
