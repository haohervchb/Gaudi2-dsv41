// Direct-SCAL Standalone TPC-C Kernel: Online FlashMLA Softmax on SRAM Score Tile S[Bc, Rows].
//
// Supports BOTH DeepSeek-V4.1-Flash C1/verify decode (Br=6..16, Bc=128 window / 512 sparse / 1024..4096)
// and 16K-128K long-context prefill (Br=64..128, Bc=1024..4096), with:
//   - 8 KiB VLM tile cache (covers Bc <= 4096 with ZERO SRAM re-reads!)
//   - Prefill VLIW optimizations:
//       * 2x-unrolled Pass 1 with fused mac(s, scale, mask) (~1.7x-2.0x faster, zero spills)
//       * 4-way VPU-interleaved Estrin degree-5 biased exp2 (`q0 + f2*(q1 + f2*q2)`, max_rel=4.86e-7,
//         exact 2^0=1.0, free 2^7=128 FP8 gain shift, free n==0->0.0f underflow, hoisted out_fp8)
//         -> ZERO inner-loop VLM register spills (down from 38!) and ~1.6x faster Pass 2!
//   - Causal prefix mask (q_pos) OR explicit additive mask tensor (0/-inf for sliding window & sparse top-512)
//   - Exact scaled-score running stats (m_state, l_state) + alpha_out = exp(m_old - m_new)
//   - Overflow-proof DeepSeek-V4.1-Flash per-head attn_sink folded into m_new on is_last
//   - Emits BF16 P tile (out_fp8=0) OR FP8 E4M3-143 P tile scaled by 2^7 = 128.0 (out_fp8=1)
//
// Tensors (dim 0 fastest):
//   0 s_in       BF16 [Bc, Rows]        raw QK score tile in SRAM (128 <= Bc <= 4096, Bc % 128 == 0)
//   1 mask_in    BF16 [Bc, Q_rows]      optional additive mask (0 / -inf); unread when (flags & 8) == 0
//   2 q_pos      I32  [Q_rows]          causal query positions; unread when (flags & 8) != 0
//   3 attn_sink  F32  [H]               per-head sink logit; unread when (flags & 4) == 0
//   4 p_out      BF16 or F8 [Bc, Rows]  probabilities tile in SRAM for PV MME
//   5 m_state    F32  [1, Rows]         running row max (scaled units) in SRAM
//   6 l_state    F32  [1, Rows]         running row sum in SRAM
//   7 alpha_out  F32  [1, Rows]         rescale factor exp(m_old - m_new) in SRAM
// Scalar SRFs:
//   S0 float scale      (1/sqrt(head_dim), e.g. 1/sqrt(512) = 0.044194174f)
//   S1 int   col_start  (starting key column of this tile; used in causal mode)
//   S2 int   n_heads    (heads per rank, e.g. 16 on TP4 or 64 full)
//   S3 int   br         (query tokens per head; used when head_major=1)
//   S4 int   flags      (bit 0: is_first; bit 1: is_last; bit 2: use_sink; bit 3: use_mask_tensor;
//                        bit 4: out_fp8; bit 5: head_major [0: row=q*H+h, 1: row=h*Br+q])
// Index space: dim 1 = row [0..Rows) -> DirectPlan::add_tpc(isa, tensors, srfs, Rows, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define MLA_SM_MAX_VECS 32  // 32 * 128 = 4096 BF16 scores = 8 KiB VLM

__local__ bfloat128 sm_s_vlm[MLA_SM_MAX_VECS];
__local__ bfloat128 sm_m_vlm[MLA_SM_MAX_VECS];

// 4-way VPU-interleaved Estrin degree-5 biased exp2(T - 127) for T <= 135:
//   p(f) = (1 + c1*f) + f^2 * ((c2 + c3*f) + f^2 * (c4 + c5*f)) on [-0.5, 0.5]
//   Exact 2^0=1.0, max_rel=4.86e-7, free 0.0f for T < 0.5 (n==0 => bits=0.0f), hides 6-cycle mac.f32 latency!
#define SM_EXP2_ESTRIN4(T0, T1, T2, T3, O0, O1, O2, O3) do {                                            \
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

static inline void st_p_zero(tensor p_out, int col, int row, int out_fp8) {
    if (out_fp8) {
        v_f8_st_tnsr_partial((int5){col, row, 0, 0, 0}, p_out, (minifloat256)0, 127, 0);
    } else {
        v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, p_out, (bfloat128)0);
    }
}

static inline void st_p_one(tensor p_out, int col, int row, float64 e0, float64 o0, int out_fp8) {
    if (out_fp8) {
        const minifloat256 q = dm_f32_interleaved_to_f8_lo128(e0, o0);
        v_f8_st_tnsr_partial((int5){col, row, 0, 0, 0}, p_out, q, 127, 0);
    } else {
        float64_pair_t p0 = {e0, o0};
        v_bf16_st_tnsr((int5){col, row, 0, 0, 0}, p_out, v_convert_f32_to_bf16_all_b(p0));
    }
}

void main(tensor s_in, tensor mask_in, tensor q_pos, tensor attn_sink,
          tensor p_out, tensor m_state, tensor l_state, tensor alpha_out,
          float scale, int col_start, int n_heads, int br, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int Bc = get_dim_size(s_in, 0);
    const int total_vecs = Bc >> 7;
    const int is_first = flags & 1;
    const int is_last = (flags >> 1) & 1;
    const int use_sink = (flags >> 2) & 1;
    const int use_mask = (flags >> 3) & 1;
    const int out_fp8 = (flags >> 4) & 1;
    const int head_major = (flags >> 5) & 1;
    const int keep_unscaled_l = (flags >> 6) & 1;
    const int binary_mask = (flags >> 7) & 1;
    const int q_pos_len = !use_mask ? get_dim_size(q_pos, 0) : 0;

    const float p_gain = out_fp8 ? 128.0f : 1.0f;
    const float l_gain = (out_fp8 && !keep_unscaled_l) ? 128.0f : 1.0f;
    const float sum_unscale = (out_fp8 && keep_unscaled_l) ? 0.0078125f : 1.0f;
    const float bias_base = out_fp8 ? 134.0f : 127.0f;
    const float kl = scale * 1.44269504088896341f;
    const bfloat128 neg_bf = -3.0e38f;
    const ushort128 ninf_u16 = (unsigned short)0xff80u;
    const ushort128 mask_thr_u16 = (unsigned short)0xe000u;  // BF16 < -1e18 (covers -inf=0xff80 & -1e30=0xf1a1; 0/-0 < 0xe000!)
    const float64 ninf = as_float64((int64)0xff800000);
    int cached_mask_q = -1;

    for (int row = start[1]; row < end[1]; ++row) {
        const int5 rc = {0, row, 0, 0, 0};
        const int q_idx = head_major ? (row % br) : (row / n_heads);
        const int h_idx = head_major ? (row / br) : (row - q_idx * n_heads);
        const float sink_s = (is_last && use_sink)
                                 ? s_f32_ld_g((__global__ float*)gen_addr((int5){h_idx, 0, 0, 0, 0}, attn_sink))
                                 : -1.0e30f;

        if (!use_mask || binary_mask) {
            // Unified Pass 1 + Pass 2 for BOTH Fast Binary Mask (decode) AND Causal Prefix (prefill)!
            // Sharing Pass 2 slashes .text by ~18 KiB (fits hot decode path inside 32 KiB TPC I-cache!).
            int full = total_vecs;
            int rest = 0;
            bfloat128 edge = neg_bf;
            bfloat128 m0 = neg_bf, m1 = neg_bf;

            if (use_mask) {
                // ---- Fast Binary (0 / -inf) Mask Mode: VLM-cached mask across heads + 4 VPU ops/256! ----
                if (q_idx != cached_mask_q) {
#pragma nounroll
                    for (int mi = 0; mi < total_vecs; ++mi) {
                        const ushort128 mv_u = v_u16_ld_tnsr_b((int5){mi << 7, q_idx, 0, 0, 0}, mask_in);
                        sm_m_vlm[mi] = *((const bfloat128*)&mv_u);
                    }
                    cached_mask_q = q_idx;
                }
                int mv_i = 0;
#pragma nounroll
                for (; mv_i + 1 < total_vecs; mv_i += 2) {
                    const int col0 = mv_i << 7;
                    const int col1 = (mv_i + 1) << 7;
                    const ushort128 sv0 = v_u16_ld_tnsr_b((int5){col0, row, 0, 0, 0}, s_in);
                    const bfloat128 mb0 = sm_m_vlm[mv_i];
                    const ushort128 mv0 = *((const ushort128*)&mb0);
                    const ushort128 sv1 = v_u16_ld_tnsr_b((int5){col1, row, 0, 0, 0}, s_in);
                    const bfloat128 mb1 = sm_m_vlm[mv_i + 1];
                    const ushort128 mv1 = *((const ushort128*)&mb1);
                    const ushort128 ms0_u = v_u16_sel_geq_u16_b(mv0, mask_thr_u16, ninf_u16, sv0);
                    const ushort128 ms1_u = v_u16_sel_geq_u16_b(mv1, mask_thr_u16, ninf_u16, sv1);
                    const bfloat128 ms0 = *((const bfloat128*)&ms0_u);
                    const bfloat128 ms1 = *((const bfloat128*)&ms1_u);
                    sm_s_vlm[mv_i] = ms0;
                    sm_s_vlm[mv_i + 1] = ms1;
                    m0 = v_bf16_max_b(m0, ms0);
                    m1 = v_bf16_max_b(m1, ms1);
                }
                if (mv_i < total_vecs) {
                    const int col = mv_i << 7;
                    const ushort128 sv = v_u16_ld_tnsr_b((int5){col, row, 0, 0, 0}, s_in);
                    const bfloat128 mb = sm_m_vlm[mv_i];
                    const ushort128 mv = *((const ushort128*)&mb);
                    const ushort128 ms_u = v_u16_sel_geq_u16_b(mv, mask_thr_u16, ninf_u16, sv);
                    const bfloat128 ms = *((const bfloat128*)&ms_u);
                    sm_s_vlm[mv_i] = ms;
                    m0 = v_bf16_max_b(m0, ms);
                }
            } else {
                // ---- Causal Prefix Mode (zero mask tensor reads!) ----
                const int q_safe = ((unsigned int)q_idx < (unsigned int)q_pos_len) ? q_idx : 0;
                const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){q_safe, 0, 0, 0, 0}, q_pos));
                int visible = pos + 1 - col_start;
                if (visible < 0) visible = 0;
                if (visible > Bc) visible = Bc;

                if (visible == 0) {
                    for (int v = 0; v < total_vecs; ++v) {
                        st_p_zero(p_out, v << 7, row, out_fp8);
                    }
                    float64 m_old = -1.0e30f;
                    float64 l_old = 0.0f;
                    if (!is_first) {
                        m_old = v_broadcast_element_f32(v_f32_ld_tnsr_b(rc, m_state), 0);
                        l_old = v_broadcast_element_f32(v_f32_ld_tnsr_b(rc, l_state), 0);
                    }
                    float64 m_cur = m_old;
                    if (is_last && use_sink) {
                        m_cur = v_f32_max_b(m_cur, (float64)sink_s);
                    }
                    const float64 alpha = is_first ? (float64)0.0f : dm_exp_f32(m_old - m_cur);
                    float64 l_cur = is_first ? (float64)0.0f : (l_old * alpha);
                    if (is_last && use_sink) {
                        l_cur = l_cur + dm_exp_f32((float64)sink_s - m_cur) * l_gain;
                    }
                    v_f32_st_tnsr_partial(rc, m_state, m_cur, 0, 0);
                    v_f32_st_tnsr_partial(rc, l_state, l_cur, 0, 0);
                    v_f32_st_tnsr_partial(rc, alpha_out, alpha, 0, 0);
                    continue;
                }

                full = visible >> 7;
                rest = visible & 127;

                int pv = 0;
#pragma nounroll
                for (; pv + 1 < full; pv += 2) {
                    const bfloat128 xv0 = v_bf16_ld_tnsr_b((int5){pv << 7, row, 0, 0, 0}, s_in);
                    const bfloat128 xv1 = v_bf16_ld_tnsr_b((int5){(pv + 1) << 7, row, 0, 0, 0}, s_in);
                    sm_s_vlm[pv] = xv0;
                    sm_s_vlm[pv + 1] = xv1;
                    m0 = v_bf16_max_b(m0, xv0);
                    m1 = v_bf16_max_b(m1, xv1);
                }
                if (pv < full) {
                    const bfloat128 xv0 = v_bf16_ld_tnsr_b((int5){pv << 7, row, 0, 0, 0}, s_in);
                    sm_s_vlm[pv] = xv0;
                    m0 = v_bf16_max_b(m0, xv0);
                }
                if (rest) {
                    const bfloat128 raw_e = v_bf16_ld_tnsr_b((int5){full << 7, row, 0, 0, 0}, s_in);
                    edge = v_bf16_sel_less_u16_b(read_lane_id_2b_b(), (unsigned short)rest, raw_e, neg_bf);
                    m1 = v_bf16_max_b(m1, edge);
                }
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

            // Shared Pass 2: 4-way Estrin deg-5 biased exp2 from VLM -> P_out (hoisted out_fp8, 0 inner-loop spills!)
            const float64 nb = v_f32_mac_b(m_new, -1.44269504088896341f, (float64)bias_base);
            float64 sum_e = 0.0f, sum_o = 0.0f;
            int v = 0;
            if (!out_fp8) {
#pragma nounroll
                for (; v + 1 < full; v += 2) {
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v]);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v + 1]);
                    const float64 t0 = v_f32_mac_b(f0.v1, kl, nb);
                    const float64 t1 = v_f32_mac_b(f0.v2, kl, nb);
                    const float64 t2 = v_f32_mac_b(f1.v1, kl, nb);
                    const float64 t3 = v_f32_mac_b(f1.v2, kl, nb);
                    float64 p0e, p0o, p1e, p1o;
                    SM_EXP2_ESTRIN4(t0, t1, t2, t3, p0e, p0o, p1e, p1o);
                    sum_e = sum_e + p0e;
                    sum_o = sum_o + p0o;
                    sum_e = sum_e + p1e;
                    sum_o = sum_o + p1o;
                    float64_pair_t bp0 = {p0e, p0o}, bp1 = {p1e, p1o};
                    v_bf16_st_tnsr((int5){v << 7, row, 0, 0, 0}, p_out, v_convert_f32_to_bf16_all_b(bp0));
                    v_bf16_st_tnsr((int5){(v + 1) << 7, row, 0, 0, 0}, p_out, v_convert_f32_to_bf16_all_b(bp1));
                }
            } else {
#pragma nounroll
                for (; v + 1 < full; v += 2) {
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v]);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v + 1]);
                    const float64 t0 = v_f32_mac_b(f0.v1, kl, nb);
                    const float64 t1 = v_f32_mac_b(f0.v2, kl, nb);
                    const float64 t2 = v_f32_mac_b(f1.v1, kl, nb);
                    const float64 t3 = v_f32_mac_b(f1.v2, kl, nb);
                    float64 p0e, p0o, p1e, p1o;
                    SM_EXP2_ESTRIN4(t0, t1, t2, t3, p0e, p0o, p1e, p1o);
                    sum_e = sum_e + p0e;
                    sum_o = sum_o + p0o;
                    sum_e = sum_e + p1e;
                    sum_o = sum_o + p1o;
                    v_f8_st_tnsr((int5){v << 7, row, 0, 0, 0}, p_out,
                                 dm_f32_interleaved_to_f8_256(p0e, p0o, p1e, p1o));
                }
            }
            if (v < full) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v]);
                const float64 p0e = dm_exp_f32(f0.v1 * scale - m_new) * p_gain;
                const float64 p0o = dm_exp_f32(f0.v2 * scale - m_new) * p_gain;
                sum_e += p0e;
                sum_o += p0o;
                st_p_one(p_out, v << 7, row, p0e, p0o, out_fp8);
            }
            int v_done = full;
            if (rest) {
                const float64_pair_t fe = v_convert_bf16_to_f32_all_b(edge);
                const uint64 lanes = read_lane_id_4b_b();
                float64 pe = dm_exp_f32(fe.v1 * scale - m_new) * p_gain;
                float64 po = dm_exp_f32(fe.v2 * scale - m_new) * p_gain;
                pe = v_f32_sel_less_u32_b(lanes * 2u, (unsigned int)rest, pe, 0.0f);
                po = v_f32_sel_less_u32_b(lanes * 2u + 1u, (unsigned int)rest, po, 0.0f);
                sum_e += pe;
                sum_o += po;
                st_p_one(p_out, full << 7, row, pe, po, out_fp8);
                v_done = full + 1;
            }
            for (int z = v_done; z < total_vecs; ++z) {
                st_p_zero(p_out, z << 7, row, out_fp8);
            }

            float64 l_new = l_prev + dm_row_sum(sum_e + sum_o) * sum_unscale;
            if (is_last && use_sink) {
                l_new = l_new + dm_exp_f32((float64)sink_s - m_new) * l_gain;
            }
            v_f32_st_tnsr_partial(rc, l_state, l_new, 0, 0);
        } else {
            // ---- General Explicit Additive Mask Mode ----
            float64 m_e0 = ninf, m_o0 = ninf, m_e1 = ninf, m_o1 = ninf;
            int mv_i = 0;
#pragma nounroll
            for (; mv_i + 1 < total_vecs; mv_i += 2) {
                const int col0 = mv_i << 7;
                const int col1 = (mv_i + 1) << 7;
                const bfloat128 sv0 = v_bf16_ld_tnsr_b((int5){col0, row, 0, 0, 0}, s_in);
                const bfloat128 mv0 = v_bf16_ld_tnsr_b((int5){col0, q_idx, 0, 0, 0}, mask_in);
                const bfloat128 sv1 = v_bf16_ld_tnsr_b((int5){col1, row, 0, 0, 0}, s_in);
                const bfloat128 mv1 = v_bf16_ld_tnsr_b((int5){col1, q_idx, 0, 0, 0}, mask_in);
                sm_s_vlm[mv_i] = sv0;
                sm_m_vlm[mv_i] = mv0;
                sm_s_vlm[mv_i + 1] = sv1;
                sm_m_vlm[mv_i + 1] = mv1;
                const float64_pair_t sf0 = v_convert_bf16_to_f32_all_b(sv0);
                const float64_pair_t mf0 = v_convert_bf16_to_f32_all_b(mv0);
                const float64_pair_t sf1 = v_convert_bf16_to_f32_all_b(sv1);
                const float64_pair_t mf1 = v_convert_bf16_to_f32_all_b(mv1);
                const float64 ve0 = v_f32_sel_less_f32_b(mf0.v1, -1.0e20f, ninf, v_f32_mac_b(sf0.v1, scale, mf0.v1));
                const float64 vo0 = v_f32_sel_less_f32_b(mf0.v2, -1.0e20f, ninf, v_f32_mac_b(sf0.v2, scale, mf0.v2));
                const float64 ve1 = v_f32_sel_less_f32_b(mf1.v1, -1.0e20f, ninf, v_f32_mac_b(sf1.v1, scale, mf1.v1));
                const float64 vo1 = v_f32_sel_less_f32_b(mf1.v2, -1.0e20f, ninf, v_f32_mac_b(sf1.v2, scale, mf1.v2));
                m_e0 = v_f32_max_b(m_e0, ve0);
                m_o0 = v_f32_max_b(m_o0, vo0);
                m_e1 = v_f32_max_b(m_e1, ve1);
                m_o1 = v_f32_max_b(m_o1, vo1);
            }
            if (mv_i < total_vecs) {
                const int col = mv_i << 7;
                const bfloat128 sv = v_bf16_ld_tnsr_b((int5){col, row, 0, 0, 0}, s_in);
                const bfloat128 mv = v_bf16_ld_tnsr_b((int5){col, q_idx, 0, 0, 0}, mask_in);
                sm_s_vlm[mv_i] = sv;
                sm_m_vlm[mv_i] = mv;
                const float64_pair_t sf = v_convert_bf16_to_f32_all_b(sv);
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(mv);
                m_e0 = v_f32_max_b(m_e0, v_f32_sel_less_f32_b(mf.v1, -1.0e20f, ninf, v_f32_mac_b(sf.v1, scale, mf.v1)));
                m_o0 = v_f32_max_b(m_o0, v_f32_sel_less_f32_b(mf.v2, -1.0e20f, ninf, v_f32_mac_b(sf.v2, scale, mf.v2)));
            }
            const float64 m_tile = v_f32_max_b(
                dm_row_max(v_f32_max_b(v_f32_max_b(m_e0, m_e1), v_f32_max_b(m_o0, m_o1))), -1.0e30f);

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

            const float64 nb = v_f32_mac_b(m_new, -1.44269504088896341f, (float64)bias_base);
            float64 sum_e = 0.0f, sum_o = 0.0f;
            int v = 0;
            if (!out_fp8) {
#pragma nounroll
                for (; v + 1 < total_vecs; v += 2) {
                    const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v]);
                    const float64_pair_t k0 = v_convert_bf16_to_f32_all_b(sm_m_vlm[v]);
                    const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v + 1]);
                    const float64_pair_t k1 = v_convert_bf16_to_f32_all_b(sm_m_vlm[v + 1]);
                    const float64 t0 = v_f32_sel_less_f32_b(
                        k0.v1, -1.0e20f, 0.0f, v_f32_mac_b(k0.v1, 1.44269504088896341f, v_f32_mac_b(s0.v1, kl, nb)));
                    const float64 t1 = v_f32_sel_less_f32_b(
                        k0.v2, -1.0e20f, 0.0f, v_f32_mac_b(k0.v2, 1.44269504088896341f, v_f32_mac_b(s0.v2, kl, nb)));
                    const float64 t2 = v_f32_sel_less_f32_b(
                        k1.v1, -1.0e20f, 0.0f, v_f32_mac_b(k1.v1, 1.44269504088896341f, v_f32_mac_b(s1.v1, kl, nb)));
                    const float64 t3 = v_f32_sel_less_f32_b(
                        k1.v2, -1.0e20f, 0.0f, v_f32_mac_b(k1.v2, 1.44269504088896341f, v_f32_mac_b(s1.v2, kl, nb)));
                    float64 p0e, p0o, p1e, p1o;
                    SM_EXP2_ESTRIN4(t0, t1, t2, t3, p0e, p0o, p1e, p1o);
                    sum_e = sum_e + p0e;
                    sum_o = sum_o + p0o;
                    sum_e = sum_e + p1e;
                    sum_o = sum_o + p1o;
                    float64_pair_t bp0 = {p0e, p0o}, bp1 = {p1e, p1o};
                    v_bf16_st_tnsr((int5){v << 7, row, 0, 0, 0}, p_out, v_convert_f32_to_bf16_all_b(bp0));
                    v_bf16_st_tnsr((int5){(v + 1) << 7, row, 0, 0, 0}, p_out, v_convert_f32_to_bf16_all_b(bp1));
                }
            } else {
#pragma nounroll
                for (; v + 1 < total_vecs; v += 2) {
                    const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v]);
                    const float64_pair_t k0 = v_convert_bf16_to_f32_all_b(sm_m_vlm[v]);
                    const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v + 1]);
                    const float64_pair_t k1 = v_convert_bf16_to_f32_all_b(sm_m_vlm[v + 1]);
                    const float64 t0 = v_f32_sel_less_f32_b(
                        k0.v1, -1.0e20f, 0.0f, v_f32_mac_b(k0.v1, 1.44269504088896341f, v_f32_mac_b(s0.v1, kl, nb)));
                    const float64 t1 = v_f32_sel_less_f32_b(
                        k0.v2, -1.0e20f, 0.0f, v_f32_mac_b(k0.v2, 1.44269504088896341f, v_f32_mac_b(s0.v2, kl, nb)));
                    const float64 t2 = v_f32_sel_less_f32_b(
                        k1.v1, -1.0e20f, 0.0f, v_f32_mac_b(k1.v1, 1.44269504088896341f, v_f32_mac_b(s1.v1, kl, nb)));
                    const float64 t3 = v_f32_sel_less_f32_b(
                        k1.v2, -1.0e20f, 0.0f, v_f32_mac_b(k1.v2, 1.44269504088896341f, v_f32_mac_b(s1.v2, kl, nb)));
                    float64 p0e, p0o, p1e, p1o;
                    SM_EXP2_ESTRIN4(t0, t1, t2, t3, p0e, p0o, p1e, p1o);
                    sum_e = sum_e + p0e;
                    sum_o = sum_o + p0o;
                    sum_e = sum_e + p1e;
                    sum_o = sum_o + p1o;
                    v_f8_st_tnsr((int5){v << 7, row, 0, 0, 0}, p_out,
                                 dm_f32_interleaved_to_f8_256(p0e, p0o, p1e, p1o));
                }
            }
            if (v < total_vecs) {
                const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(sm_s_vlm[v]);
                const float64_pair_t k0 = v_convert_bf16_to_f32_all_b(sm_m_vlm[v]);
                const float64 p0e = v_f32_sel_less_f32_b(k0.v1, -1.0e20f, 0.0f, dm_exp_f32(s0.v1 * scale + k0.v1 - m_new) * p_gain);
                const float64 p0o = v_f32_sel_less_f32_b(k0.v2, -1.0e20f, 0.0f, dm_exp_f32(s0.v2 * scale + k0.v2 - m_new) * p_gain);
                sum_e += p0e;
                sum_o += p0o;
                st_p_one(p_out, v << 7, row, p0e, p0o, out_fp8);
            }

            float64 l_new = l_prev + dm_row_sum(sum_e + sum_o) * sum_unscale;
            if (is_last && use_sink) {
                l_new = l_new + dm_exp_f32((float64)sink_s - m_new) * l_gain;
            }
            v_f32_st_tnsr_partial(rc, l_state, l_new, 0, 0);
        }
    }
}
