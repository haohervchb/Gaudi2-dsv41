// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Compact (<8 KiB .text) Decode-Only FlashMLA Softmax (Binary 0/-inf Mask, BF16 P_out).
//
// Drop-in ABI match for `direct_mla_softmax_sram` when `use_mask=1, binary_mask=1, out_fp8=0`
// (all 40 backbone decode layers + 3 MTP layers across attn_fast, mla_bslot, mla_slot, mla_sel512).
// Eliminating unused prefill causal/FP8/additive-mask code slashes .text from 41 KiB -> ~7 KiB,
// cutting cold TPC I-cache refill stall from ~4.8 us to ~0.4 us!
#pragma clang fp contract(off)

#include "direct_math.h"

#define SMD_MAX_VECS 8  // 8 * 128 = 1024 BF16 scores (covers W=256 and W=512 with headroom)

__local__ bfloat128 smd_s_vlm[SMD_MAX_VECS];
__local__ bfloat128 smd_m_vlm[SMD_MAX_VECS];

#define SMD_EXP2_ESTRIN4(T0, T1, T2, T3, O0, O1, O2, O3) do {                                           \
    const float64 tc0_ = v_f32_max_b((T0), 0.0f);                                                       \
    const float64 tc1_ = v_f32_max_b((T1), 0.0f);                                                       \
    const float64 tc2_ = v_f32_max_b((T2), 0.0f);                                                       \
    const float64 tc3_ = v_f32_max_b((T3), 0.0f);                                                       \
    const int64 n0_ = v_convert_f32_to_i32_b(tc0_, SW_RHNE);                                            \
    const int64 n1_ = v_convert_f32_to_i32_b(tc1_, SW_RHNE);                                            \
    const int64 n2_ = v_convert_f32_to_i32_b(tc2_, SW_RHNE);                                            \
    const int64 n3_ = v_convert_f32_to_i32_b(tc3_, SW_RHNE);                                            \
    const float64 f0_ = tc0_ - v_convert_i32_to_f32_b(n0_, 0);                                          \
    const float64 f1_ = tc1_ - v_convert_i32_to_f32_b(n1_, 0);                                          \
    const float64 f2_ = tc2_ - v_convert_i32_to_f32_b(n2_, 0);                                          \
    const float64 f3_ = tc3_ - v_convert_i32_to_f32_b(n3_, 0);                                          \
    const float64 f2_0_ = f0_ * f0_;                                                                    \
    const float64 f2_1_ = f1_ * f1_;                                                                    \
    const float64 f2_2_ = f2_ * f2_;                                                                    \
    const float64 f2_3_ = f3_ * f3_;                                                                    \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.693147182f, (float64)1.0f);                                \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.693147182f, (float64)1.0f);                                \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555036739f, (float64)0.240224212f);                       \
    const float64 q2_0_ = v_f32_mac_b(f0_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_1_ = v_f32_mac_b(f1_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_2_ = v_f32_mac_b(f2_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 q2_3_ = v_f32_mac_b(f3_, 0.00133856502f, (float64)0.00966100488f);                    \
    const float64 hi0_ = v_f32_mac_b(q2_0_, f2_0_, q1_0_);                                              \
    const float64 hi1_ = v_f32_mac_b(q2_1_, f2_1_, q1_1_);                                              \
    const float64 hi2_ = v_f32_mac_b(q2_2_, f2_2_, q1_2_);                                              \
    const float64 hi3_ = v_f32_mac_b(q2_3_, f2_3_, q1_3_);                                              \
    const int64 b0_ = n0_ << 23;                                                                        \
    const int64 b1_ = n1_ << 23;                                                                        \
    const int64 b2_ = n2_ << 23;                                                                        \
    const int64 b3_ = n3_ << 23;                                                                        \
    const float64 p0_ = v_f32_mac_b(hi0_, f2_0_, q0_0_);                                                \
    const float64 p1_ = v_f32_mac_b(hi1_, f2_1_, q0_1_);                                                \
    const float64 p2_ = v_f32_mac_b(hi2_, f2_2_, q0_2_);                                                \
    const float64 p3_ = v_f32_mac_b(hi3_, f2_3_, q0_3_);                                                \
    (O0) = p0_ * as_float64(b0_);                                                                       \
    (O1) = p1_ * as_float64(b1_);                                                                       \
    (O2) = p2_ * as_float64(b2_);                                                                       \
    (O3) = p3_ * as_float64(b3_);                                                                       \
} while (0)

void main(tensor s_in, tensor mask_in, tensor q_pos, tensor attn_sink,
          tensor p_out, tensor m_state, tensor l_state, tensor alpha_out,
          float scale, int col_start, int n_heads, int br, int flags) {
    (void)q_pos;
    (void)col_start;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int Bc = get_dim_size(s_in, 0);
    const int total_vecs = Bc >> 7;
    const int is_first = flags & 1;
    const int is_last = (flags >> 1) & 1;
    const int use_sink = (flags >> 2) & 1;
    const int head_major = (flags >> 5) & 1;

    const float kl = scale * 1.44269504088896341f;
    const bfloat128 neg_bf = -3.0e38f;
    const ushort128 ninf_u16 = (unsigned short)0xff80u;
    const ushort128 mask_thr_u16 = (unsigned short)0xe000u;
    int cached_mask_q = -1;

    for (int row = start[1]; row < end[1]; ++row) {
        const int5 rc = {0, row, 0, 0, 0};
        const int q_idx = head_major ? (row % br) : (row / n_heads);
        const int h_idx = head_major ? (row / br) : (row - q_idx * n_heads);
        const float sink_s = (is_last && use_sink)
                                 ? s_f32_ld_g((__global__ float*)gen_addr((int5){h_idx, 0, 0, 0, 0}, attn_sink))
                                 : -1.0e30f;

        if (q_idx != cached_mask_q) {
#pragma nounroll
            for (int mi = 0; mi < total_vecs; ++mi) {
                const ushort128 mv_u = v_u16_ld_tnsr_b((int5){mi << 7, q_idx, 0, 0, 0}, mask_in);
                smd_m_vlm[mi] = *((const bfloat128*)&mv_u);
            }
            cached_mask_q = q_idx;
        }

        bfloat128 m0 = neg_bf, m1 = neg_bf;
#pragma nounroll
        for (int mv_i = 0; mv_i < total_vecs; mv_i += 2) {
            const int col0 = mv_i << 7;
            const int col1 = col0 + 128;
            const ushort128 sv0 = v_u16_ld_tnsr_b((int5){col0, row, 0, 0, 0}, s_in);
            const bfloat128 mb0 = smd_m_vlm[mv_i];
            const ushort128 mv0 = *((const ushort128*)&mb0);
            const ushort128 sv1 = v_u16_ld_tnsr_b((int5){col1, row, 0, 0, 0}, s_in);
            const bfloat128 mb1 = smd_m_vlm[mv_i + 1];
            const ushort128 mv1 = *((const ushort128*)&mb1);
            const ushort128 ms0_u = v_u16_sel_geq_u16_b(mv0, mask_thr_u16, ninf_u16, sv0);
            const ushort128 ms1_u = v_u16_sel_geq_u16_b(mv1, mask_thr_u16, ninf_u16, sv1);
            const bfloat128 ms0 = *((const bfloat128*)&ms0_u);
            const bfloat128 ms1 = *((const bfloat128*)&ms1_u);
            smd_s_vlm[mv_i] = ms0;
            smd_s_vlm[mv_i + 1] = ms1;
            m0 = v_bf16_max_b(m0, ms0);
            m1 = v_bf16_max_b(m1, ms1);
        }

        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m0, m1));
        const float64 m_tile = v_f32_max_b(dm_row_max(v_f32_max_b(mf.v1, mf.v2)) * scale, -1.0e30f);

        float64 m_new = m_tile;
        float64 m_old = -1.0e30f;
        float64 l_old = 0.0f;
        if (!is_first) {
            m_old = v_broadcast_element_f32(v_f32_ld_tnsr_b(rc, m_state), 0);
            l_old = v_broadcast_element_f32(v_f32_ld_tnsr_b(rc, l_state), 0);
            m_new = v_f32_max_b(m_old, m_tile);
        }
        if (is_last && use_sink) {
            m_new = v_f32_max_b(m_new, (float64)sink_s);
        }
        const float64 alpha = is_first ? (float64)0.0f : dm_exp_f32(m_old - m_new);
        const float64 l_prev = is_first ? (float64)0.0f : (l_old * alpha);
        v_f32_st_tnsr_partial(rc, m_state, m_new, 0, 0);
        v_f32_st_tnsr_partial(rc, alpha_out, alpha, 0, 0);

        const float64 nb = v_f32_mac_b(m_new, -1.44269504088896341f, (float64)127.0f);
        float64 sum_e = 0.0f, sum_o = 0.0f;
#pragma nounroll
        for (int v = 0; v < total_vecs; v += 2) {
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(smd_s_vlm[v]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(smd_s_vlm[v + 1]);
            const float64 t0 = v_f32_mac_b(f0.v1, kl, nb);
            const float64 t1 = v_f32_mac_b(f0.v2, kl, nb);
            const float64 t2 = v_f32_mac_b(f1.v1, kl, nb);
            const float64 t3 = v_f32_mac_b(f1.v2, kl, nb);
            float64 p0e, p0o, p1e, p1o;
            SMD_EXP2_ESTRIN4(t0, t1, t2, t3, p0e, p0o, p1e, p1o);
            sum_e = sum_e + p0e;
            sum_o = sum_o + p0o;
            sum_e = sum_e + p1e;
            sum_o = sum_o + p1o;
            float64_pair_t bp0 = {p0e, p0o}, bp1 = {p1e, p1o};
            v_bf16_st_tnsr((int5){v << 7, row, 0, 0, 0}, p_out, v_convert_f32_to_bf16_all_b(bp0));
            v_bf16_st_tnsr((int5){(v + 1) << 7, row, 0, 0, 0}, p_out, v_convert_f32_to_bf16_all_b(bp1));
        }

        float64 l_new = l_prev + dm_row_sum(sum_e + sum_o);
        if (is_last && use_sink) {
            l_new = l_new + dm_exp_f32((float64)sink_s - m_new);
        }
        v_f32_st_tnsr_partial(rc, l_state, l_new, 0, 0);
    }
}
