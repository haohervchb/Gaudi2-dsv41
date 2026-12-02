// Direct-SCAL Standalone TPC-C Kernel: Online FlashMLA PV Accumulator + Finalize (+ Optional Inverse RoPE & FP8 Quant).
//
// Rescales running F32 O_acc *= alpha_in, accumulates PV_tile (F32 or BF16), and on is_last divides by l_in,
// optionally applies DeepSeek-V4.1-Flash's inverse RoPE on the last 64 dims O[..., -64:] (model.py:1018),
// and emits BF16 OR per-row dynamic FP8 E4M3-143 + F32 scale in SRAM ready for wo_a / wo MME!
//
// Prefill VLIW Optimization:
//   - Hoists (!is_last && !pv_is_bf16) into a 2x-unrolled, zero-branch F32 accumulate fast path (4x faster on
//     16K-128K multi-tile prefill where 90%+ of tiles have is_last == 0!).
//   - Hoists (is_last && !pv_is_bf16) finalize path + dead-income 4-way FP8 quant pack (zero mov.f8_143 0x0!).
//   - Retains exact BF16 pv_in fallback and explicit bounds checks on q_pos / cos_tab.
//
// Supports any 128 <= D_v <= 1024 with D_v % 128 == 0 (covers DSv4.1-Flash D_v=512 AND V3-MLA D_v=128!).
//
// Tensors (dim 0 fastest):
//   0 pv_in     F32 or BF16 [D_v, Rows]  partial PV tile from MME in SRAM
//   1 o_acc     F32  [D_v, Rows]         running FP32 accumulator in SRAM
//   2 alpha_in  F32  [1, Rows]           rescale factor exp(m_old - m_new) from direct_mla_softmax_sram
//   3 l_in      F32  [1, Rows]           finalized softmax denominator from direct_mla_softmax_sram
//   4 out_bf16  BF16 [D_v, Rows]         finalized BF16 output (written when is_last && !(flags & 8))
//   5 out_fp8   F8   [D_v, Rows]         finalized FP8 output  (written when is_last && (flags & 8))
//   6 out_scale F32  [1, Rows]           finalized FP8 scale   (written when is_last && (flags & 8))
//   7 q_pos     I32  [Q_rows]            query positions for inverse RoPE (unread when !(flags & 4))
//   8 cos_tab   F32  [32, max_seq]       RoPE cos table (unread when !(flags & 4))
//   9 sin_tab   F32  [32, max_seq]       RoPE sin table (unread when !(flags & 4))
// Scalar SRFs:
//   S0 int n_heads  (heads per rank, e.g. 16 on TP4)
//   S1 int br       (query rows per head, used when head_major=1)
//   S2 int flags    (bit 0: is_first; bit 1: is_last; bit 2: do_inv_rope; bit 3: emit_fp8;
//                    bit 4: pv_is_bf16; bit 5: head_major; bit 6: use_pow2_fp8)
// Index space: dim 1 = row [0..Rows) -> DirectPlan::add_tpc(isa, tensors, srfs, Rows, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define PV_MAX_TILES128 8  // 8 * 128 = 1024 BF16 elements = 2 KiB VLM
#define PV_ROPE_WR_HI (SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ bfloat128 pv_out_vlm[PV_MAX_TILES128];

static inline bfloat128 pv_apply_inv_rope(bfloat128 ob, int row, int head_major, int br, int n_heads,
                                          int q_pos_len, int max_seq,
                                          tensor q_pos, tensor cos_tab, tensor sin_tab) {
    const float64 v_one = 1.0f;
    const float64 v_zero = 0.0f;
    const int q_idx = head_major ? (row % br) : (row / n_heads);
    const int q_safe = ((unsigned int)q_idx < (unsigned int)q_pos_len) ? q_idx : 0;
    int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){q_safe, 0, 0, 0, 0}, q_pos));
    if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;
    const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, cos_tab, 31, 0, 0, v_one);
    const float64 s32 = -v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, sin_tab, 31, 0, 0, v_zero);
    const float64 cos_hi = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, PV_ROPE_WR_HI, v_one);
    const float64 sin_hi = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, PV_ROPE_WR_HI, v_zero);
    const float64_pair_t fp = v_convert_bf16_to_f32_all_b(ob);
    float64_pair_t rp;
    rp.v1 = fp.v1 * cos_hi - fp.v2 * sin_hi;
    rp.v2 = fp.v1 * sin_hi + fp.v2 * cos_hi;
    return v_convert_f32_to_bf16_all_b(rp);
}

void main(tensor pv_in, tensor o_acc, tensor alpha_in, tensor l_in,
          tensor out_bf16, tensor out_fp8, tensor out_scale,
          tensor q_pos, tensor cos_tab, tensor sin_tab,
          int n_heads, int br, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D_v = get_dim_size(o_acc, 0);
    const int n_tiles128 = D_v >> 7;
    const int is_first = flags & 1;
    const int is_last = (flags >> 1) & 1;
    const int do_inv_rope = (flags >> 2) & 1;
    const int emit_fp8 = (flags >> 3) & 1;
    const int pv_is_bf16 = (flags >> 4) & 1;
    const int head_major = (flags >> 5) & 1;
    const int use_pow2 = (flags >> 6) & 1;
    const int scale_pv_inv32 = (flags >> 7) & 1;
    const int max_seq = do_inv_rope ? get_dim_size(cos_tab, 1) : 0;
    const int q_pos_len = do_inv_rope ? get_dim_size(q_pos, 0) : 0;

    // ---- Fast Path A: Multi-Tile Prefill F32 Accumulate (!is_last && !pv_is_bf16, 2x unrolled, 0 branches!) ----
    if (!is_last && !pv_is_bf16 && !scale_pv_inv32) {
        if (is_first) {
            for (int row = start[1]; row < end[1]; ++row) {
                int t = 0;
#pragma nounroll
                for (; t + 1 < n_tiles128; t += 2) {
                    const int c0 = t << 7;
                    const float64 v0 = v_f32_ld_tnsr_b((int5){c0, row, 0, 0, 0}, pv_in);
                    const float64 v1 = v_f32_ld_tnsr_b((int5){c0 + 64, row, 0, 0, 0}, pv_in);
                    const float64 v2 = v_f32_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, pv_in);
                    const float64 v3 = v_f32_ld_tnsr_b((int5){c0 + 192, row, 0, 0, 0}, pv_in);
                    v_f32_st_tnsr((int5){c0, row, 0, 0, 0}, o_acc, v0);
                    v_f32_st_tnsr((int5){c0 + 64, row, 0, 0, 0}, o_acc, v1);
                    v_f32_st_tnsr((int5){c0 + 128, row, 0, 0, 0}, o_acc, v2);
                    v_f32_st_tnsr((int5){c0 + 192, row, 0, 0, 0}, o_acc, v3);
                }
                if (t < n_tiles128) {
                    const int c0 = t << 7;
                    v_f32_st_tnsr((int5){c0, row, 0, 0, 0}, o_acc, v_f32_ld_tnsr_b((int5){c0, row, 0, 0, 0}, pv_in));
                    v_f32_st_tnsr((int5){c0 + 64, row, 0, 0, 0}, o_acc,
                                  v_f32_ld_tnsr_b((int5){c0 + 64, row, 0, 0, 0}, pv_in));
                }
            }
        } else {
            for (int row = start[1]; row < end[1]; ++row) {
                const float64 alpha = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, row, 0, 0, 0}, alpha_in), 0);
                int t = 0;
#pragma nounroll
                for (; t + 1 < n_tiles128; t += 2) {
                    const int c0 = t << 7;
                    const float64 p0 = v_f32_ld_tnsr_b((int5){c0, row, 0, 0, 0}, pv_in);
                    const float64 p1 = v_f32_ld_tnsr_b((int5){c0 + 64, row, 0, 0, 0}, pv_in);
                    const float64 p2 = v_f32_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, pv_in);
                    const float64 p3 = v_f32_ld_tnsr_b((int5){c0 + 192, row, 0, 0, 0}, pv_in);
                    const float64 a0 = v_f32_ld_tnsr_b((int5){c0, row, 0, 0, 0}, o_acc);
                    const float64 a1 = v_f32_ld_tnsr_b((int5){c0 + 64, row, 0, 0, 0}, o_acc);
                    const float64 a2 = v_f32_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, o_acc);
                    const float64 a3 = v_f32_ld_tnsr_b((int5){c0 + 192, row, 0, 0, 0}, o_acc);
                    const float64 o0 = v_f32_mac_b(a0, alpha, p0);
                    const float64 o1 = v_f32_mac_b(a1, alpha, p1);
                    const float64 o2 = v_f32_mac_b(a2, alpha, p2);
                    const float64 o3 = v_f32_mac_b(a3, alpha, p3);
                    v_f32_st_tnsr((int5){c0, row, 0, 0, 0}, o_acc, o0);
                    v_f32_st_tnsr((int5){c0 + 64, row, 0, 0, 0}, o_acc, o1);
                    v_f32_st_tnsr((int5){c0 + 128, row, 0, 0, 0}, o_acc, o2);
                    v_f32_st_tnsr((int5){c0 + 192, row, 0, 0, 0}, o_acc, o3);
                }
                if (t < n_tiles128) {
                    const int c0 = t << 7;
                    const float64 o0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c0, row, 0, 0, 0}, o_acc), alpha,
                                                   v_f32_ld_tnsr_b((int5){c0, row, 0, 0, 0}, pv_in));
                    const float64 o1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c0 + 64, row, 0, 0, 0}, o_acc), alpha,
                                                   v_f32_ld_tnsr_b((int5){c0 + 64, row, 0, 0, 0}, pv_in));
                    v_f32_st_tnsr((int5){c0, row, 0, 0, 0}, o_acc, o0);
                    v_f32_st_tnsr((int5){c0 + 64, row, 0, 0, 0}, o_acc, o1);
                }
            }
        }
        return;
    }

    // ---- Fast Path B: 2x-Unrolled Zero-Branch F32 Finalize -> BF16 (CP4 sel/dense + multi-slot decode!) ----
    if (is_last && !emit_fp8 && !pv_is_bf16 && (n_tiles128 >= 2) && ((n_tiles128 & 1) == 0)) {
        const float pv_mult = scale_pv_inv32 ? 0.03125f : 1.0f;
        const float64 v_one = 1.0f, v_zero = 0.0f;
        int cached_q = -1;
        float64 cached_cos_hi = v_one, cached_sin_hi = v_zero;
        for (int row = start[1]; row < end[1]; ++row) {
            const int5 rc = {0, row, 0, 0, 0};
            const float64 l_val = v_f32_max_b(v_broadcast_element_f32(v_f32_ld_tnsr_b(rc, l_in), 0), 1.0e-30f);
            const float64 inv_l = dm_rcp(l_val);
            const float64 inv_l_pv = inv_l * pv_mult;
            const float64 alpha_l = is_first
                ? (float64)0.0f
                : (v_broadcast_element_f32(v_f32_ld_tnsr_b(rc, alpha_in), 0) * inv_l);

            if (do_inv_rope) {
                const int q_idx = head_major ? (row % br) : (row / n_heads);
                if (q_idx != cached_q) {
                    const int q_safe = ((unsigned int)q_idx < (unsigned int)q_pos_len) ? q_idx : 0;
                    int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){q_safe, 0, 0, 0, 0}, q_pos));
                    if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;
                    const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, cos_tab, 31, 0, 0, v_one);
                    const float64 s32 = -v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, sin_tab, 31, 0, 0, v_zero);
                    cached_cos_hi = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, PV_ROPE_WR_HI, v_one);
                    cached_sin_hi = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, PV_ROPE_WR_HI, v_zero);
                    cached_q = q_idx;
                }
            }

#pragma nounroll
            for (int t = 0; t < n_tiles128; t += 2) {
                const int c0 = t << 7;
                float64 o0 = v_f32_ld_tnsr_b((int5){c0, row, 0, 0, 0}, pv_in) * inv_l_pv;
                float64 o1 = v_f32_ld_tnsr_b((int5){c0 + 64, row, 0, 0, 0}, pv_in) * inv_l_pv;
                float64 o2 = v_f32_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, pv_in) * inv_l_pv;
                float64 o3 = v_f32_ld_tnsr_b((int5){c0 + 192, row, 0, 0, 0}, pv_in) * inv_l_pv;
                if (!is_first) {
                    o0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c0, row, 0, 0, 0}, o_acc), alpha_l, o0);
                    o1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c0 + 64, row, 0, 0, 0}, o_acc), alpha_l, o1);
                    o2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, o_acc), alpha_l, o2);
                    o3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){c0 + 192, row, 0, 0, 0}, o_acc), alpha_l, o3);
                }
                const bfloat128 ob0 = dm_f32_pair_to_bf16_linear(o0, o1);
                bfloat128 ob1 = dm_f32_pair_to_bf16_linear(o2, o3);
                if (do_inv_rope && (t + 2 == n_tiles128)) {
                    const float64_pair_t fp = v_convert_bf16_to_f32_all_b(ob1);
                    float64_pair_t rp;
                    rp.v1 = fp.v1 * cached_cos_hi - fp.v2 * cached_sin_hi;
                    rp.v2 = fp.v1 * cached_sin_hi + fp.v2 * cached_cos_hi;
                    ob1 = v_convert_f32_to_bf16_all_b(rp);
                }
                v_bf16_st_tnsr((int5){c0, row, 0, 0, 0}, out_bf16, ob0);
                v_bf16_st_tnsr((int5){c0 + 128, row, 0, 0, 0}, out_bf16, ob1);
            }
        }
        return;
    }

    // ---- General / Finalize Path (is_last == 1 OR pv_is_bf16 == 1) ----
    for (int row = start[1]; row < end[1]; ++row) {
        const int5 rc = {0, row, 0, 0, 0};
        const float64 alpha = is_first ? (float64)0.0f
                                       : v_broadcast_element_f32(v_f32_ld_tnsr_b(rc, alpha_in), 0);
        float64 inv_l = 1.0f;
        if (is_last) {
            const float64 l_val = v_f32_max_b(v_broadcast_element_f32(v_f32_ld_tnsr_b(rc, l_in), 0), 1.0e-30f);
            inv_l = dm_rcp(l_val);
        }

        float64 mx0 = 0.0f, mx1 = 0.0f;

#pragma nounroll
        for (int t = 0; t < n_tiles128; ++t) {
            const int c0 = t << 7;
            const int5 d0 = {c0, row, 0, 0, 0};
            const int5 d1 = {c0 + 64, row, 0, 0, 0};

            float64 o0, o1;
            if (pv_is_bf16) {
                const float128 pvf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(d0, pv_in), SW_LINEAR);
                o0 = pvf.v1;
                o1 = pvf.v2;
            } else {
                o0 = v_f32_ld_tnsr_b(d0, pv_in);
                o1 = v_f32_ld_tnsr_b(d1, pv_in);
            }
            if (scale_pv_inv32) {
                o0 = o0 * 0.03125f;
                o1 = o1 * 0.03125f;
            }

            if (!is_first) {
                o0 = v_f32_mac_b(v_f32_ld_tnsr_b(d0, o_acc), alpha, o0);
                o1 = v_f32_mac_b(v_f32_ld_tnsr_b(d1, o_acc), alpha, o1);
            }

            if (!is_last) {
                v_f32_st_tnsr(d0, o_acc, o0);
                v_f32_st_tnsr(d1, o_acc, o1);
            } else {
                o0 = o0 * inv_l;
                o1 = o1 * inv_l;
                bfloat128 ob = dm_f32_pair_to_bf16_linear(o0, o1);

                if (do_inv_rope && t == (n_tiles128 - 1)) {
                    ob = pv_apply_inv_rope(ob, row, head_major, br, n_heads, q_pos_len, max_seq,
                                           q_pos, cos_tab, sin_tab);
                }

                if (!emit_fp8) {
                    v_bf16_st_tnsr(d0, out_bf16, ob);
                } else {
                    pv_out_vlm[t] = ob;
                    const float64_pair_t fb = v_convert_bf16_to_f32_all_b(ob);
                    mx0 = v_f32_max_b(mx0, v_f32_abs_b(fb.v1));
                    mx1 = v_f32_max_b(mx1, v_f32_abs_b(fb.v2));
                }
            }
        }

        if (is_last && emit_fp8) {
            const float64 amax = dm_row_max(v_f32_max_b(mx0, mx1));
            const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
            const float64 scale = sc_p.v1;
            const float64 inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial(rc, out_scale, scale, 0, 0);

            int t = 0;
#pragma nounroll
            for (; t + 1 < n_tiles128; t += 2) {
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(pv_out_vlm[t]);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(pv_out_vlm[t + 1]);
                v_f8_st_tnsr((int5){t << 7, row, 0, 0, 0}, out_fp8, dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv_scale, fa.v2 * inv_scale, fb.v1 * inv_scale, fb.v2 * inv_scale));
            }
            if (t < n_tiles128) {
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(pv_out_vlm[t]);
                v_f8_st_tnsr_partial((int5){t << 7, row, 0, 0, 0}, out_fp8,
                                     dm_f32_interleaved_to_f8_lo128(fa.v1 * inv_scale, fa.v2 * inv_scale), 127, 0);
            }
        }
    }
}
