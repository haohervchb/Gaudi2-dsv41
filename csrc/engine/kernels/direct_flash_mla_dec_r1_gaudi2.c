// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: 16-TPC Single-Pass Online R=1 FlashMLA-Decode
// (Window + Comp/Sel512 + Attention Sink + InvRoPE, 100% LUT-free, small_vlm = 0, ~4 KiB VLM).
//
// Replaces 4 MMEs (mla_qk_w256/w512 + mla_pv_w256/w512) + 2 softmax TPCs + 1 pvoq TPC + 7 SOB barriers at R=1
// with ONE 16-TPC dispatch (1 head/TPC), reading each UNMASKED KV row ONCE (2x less HBM bandwidth vs 2-pass)
// and skipping `-inf` masked KV rows completely!
//
// Tensors (dim 0 fastest):
//   0 q_all     BF16 [512, 16]       16 local heads of Q for R=1 (in SRAM)
//   1 win_kv    BF16 [512, 256]      sliding-window KV ring (in HBM)
//   2 win_mask  BF16 [256]           binary mask (0.0 valid, -inf [0xff80] masked)
//   3 comp_kv   BF16 [512, 512]      compressed or K6-selected KV (unread if !(flags & 1))
//   4 comp_mask BF16 [512]           binary mask (0.0 valid, -inf [0xff80] masked; unread if !(flags & 1))
//   5 attn_sink F32  [16]            per-head attention sink logit (unread if !(flags & 2))
//   6 q_pos     I32  [1]             query position for InvRoPE (unread if !(flags & 4))
//   7 cos_tab   F32  [32, max_seq]   RoPE cos table
//   8 sin_tab   F32  [32, max_seq]   RoPE sin table
//   9 o_out     BF16 [512, 16]       finalized BF16 attention output (in SRAM -> o_group_quant_fp8)
//
// Scalar SRFs:
//   S0 float scale  (softmax_scale = 1/sqrt(512) * yarn_mscale^2)
//   S1 int   flags  (bit 0: has_comp; bit 1: use_sink; bit 2: do_inv_rope)
// Index space: dim 1 = head h in [0..16) -> add_tpc(isa, t, srfs, 16, 16).
#pragma clang fp contract(off)

#include "direct_math.h"

#define FMD_ROPE_WR_HI (SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

// Per-TPC scratch in VLM (4 KiB total -> zero spill, small_vlm = 0!)
__local__ float64 fmd_q[8];
__local__ float64 fmd_acc[8];

#define FMD_ONLINE_STEP(K0, K1, K2, K3) {                                                             \
    const float64_pair_t p0_ = v_convert_bf16_to_f32_all_b(K0);                                       \
    const float64_pair_t p1_ = v_convert_bf16_to_f32_all_b(K1);                                       \
    const float64_pair_t p2_ = v_convert_bf16_to_f32_all_b(K2);                                       \
    const float64_pair_t p3_ = v_convert_bf16_to_f32_all_b(K3);                                       \
    float64 d0_ = fmd_q[0] * p0_.v1;                                                                  \
    float64 d1_ = fmd_q[1] * p0_.v2;                                                                  \
    d0_ = v_f32_mac_b(fmd_q[2], p1_.v1, d0_);                                                         \
    d1_ = v_f32_mac_b(fmd_q[3], p1_.v2, d1_);                                                         \
    d0_ = v_f32_mac_b(fmd_q[4], p2_.v1, d0_);                                                         \
    d1_ = v_f32_mac_b(fmd_q[5], p2_.v2, d1_);                                                         \
    d0_ = v_f32_mac_b(fmd_q[6], p3_.v1, d0_);                                                         \
    d1_ = v_f32_mac_b(fmd_q[7], p3_.v2, d1_);                                                         \
    const float64 s_ = dm_row_sum(d0_ + d1_) * vscale;                                                \
    if (first) {                                                                                      \
        first = 0;                                                                                    \
        m_cur = s_;                                                                                   \
        l_cur = (float64)1.0f;                                                                        \
        fmd_acc[0] = p0_.v1; fmd_acc[1] = p0_.v2;                                                     \
        fmd_acc[2] = p1_.v1; fmd_acc[3] = p1_.v2;                                                     \
        fmd_acc[4] = p2_.v1; fmd_acc[5] = p2_.v2;                                                     \
        fmd_acc[6] = p3_.v1; fmd_acc[7] = p3_.v2;                                                     \
    } else {                                                                                          \
        const float64 m_new_ = v_f32_max_b(m_cur, s_);                                                \
        const float64 alpha_ = dm_exp_f32(v_f32_max_b(m_cur - m_new_, (float64)(-88.0f)));            \
        const float64 w_ = dm_exp_f32(v_f32_max_b(s_ - m_new_, (float64)(-88.0f)));                   \
        m_cur = m_new_;                                                                               \
        l_cur = l_cur * alpha_ + w_;                                                                  \
        fmd_acc[0] = v_f32_mac_b(p0_.v1, w_, fmd_acc[0] * alpha_);                                    \
        fmd_acc[1] = v_f32_mac_b(p0_.v2, w_, fmd_acc[1] * alpha_);                                    \
        fmd_acc[2] = v_f32_mac_b(p1_.v1, w_, fmd_acc[2] * alpha_);                                    \
        fmd_acc[3] = v_f32_mac_b(p1_.v2, w_, fmd_acc[3] * alpha_);                                    \
        fmd_acc[4] = v_f32_mac_b(p2_.v1, w_, fmd_acc[4] * alpha_);                                    \
        fmd_acc[5] = v_f32_mac_b(p2_.v2, w_, fmd_acc[5] * alpha_);                                    \
        fmd_acc[6] = v_f32_mac_b(p3_.v1, w_, fmd_acc[6] * alpha_);                                    \
        fmd_acc[7] = v_f32_mac_b(p3_.v2, w_, fmd_acc[7] * alpha_);                                    \
    }                                                                                                 \
}

void main(tensor q_all, tensor win_kv, tensor win_mask,
          tensor comp_kv, tensor comp_mask,
          tensor attn_sink, tensor q_pos, tensor cos_tab, tensor sin_tab,
          tensor o_out,
          float scale, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int has_comp = flags & 1;
    const int use_sink = (flags >> 1) & 1;
    const int do_inv_rope = (flags >> 2) & 1;
    const int W_win = get_dim_size(win_mask, 0);
    const int W_comp = has_comp ? get_dim_size(comp_mask, 0) : 0;
    const float64 vscale = (float64)scale;

    float64 cos_hi = 1.0f, sin_hi = 0.0f;
    if (do_inv_rope) {
        int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, q_pos));
        const int max_seq = get_dim_size(cos_tab, 1);
        if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;
        const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, cos_tab, 31, 0, 0, (float64)1.0f);
        const float64 s32 = -v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, sin_tab, 31, 0, 0, (float64)0.0f);
        cos_hi = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, FMD_ROPE_WR_HI, (float64)1.0f);
        sin_hi = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, FMD_ROPE_WR_HI, (float64)0.0f);
    }

    for (int h = start[1]; h < end[1]; ++h) {
        // Load Q[512, h] once into VLM (interleaved F32 pairs matching v_convert_bf16_to_f32_all_b!)
        {
            const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0,   h, 0, 0, 0}, q_all));
            const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, h, 0, 0, 0}, q_all));
            const float64_pair_t q2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){256, h, 0, 0, 0}, q_all));
            const float64_pair_t q3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){384, h, 0, 0, 0}, q_all));
            fmd_q[0] = q0.v1; fmd_q[1] = q0.v2;
            fmd_q[2] = q1.v1; fmd_q[3] = q1.v2;
            fmd_q[4] = q2.v1; fmd_q[5] = q2.v2;
            fmd_q[6] = q3.v1; fmd_q[7] = q3.v2;
        }
        for (int a = 0; a < 8; ++a) fmd_acc[a] = (float64)0.0f;

        int first = 1;
        float64 m_cur = (float64)(-1.0e30f);
        float64 l_cur = (float64)0.0f;

        // Single-pass online FlashMLA over Window KV (skips -inf masked rows!)
#pragma nounroll
        for (int j = 0; j < W_win; ++j) {
            const unsigned short mk = s_u16_ld_g((__global__ unsigned short*)gen_addr((int5){j, 0, 0, 0, 0}, win_mask));
            if (mk == 0xff80u) continue;
            const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0,   j, 0, 0, 0}, win_kv);
            const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, j, 0, 0, 0}, win_kv);
            const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){256, j, 0, 0, 0}, win_kv);
            const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){384, j, 0, 0, 0}, win_kv);
            FMD_ONLINE_STEP(k0, k1, k2, k3)
        }

        // Single-pass online FlashMLA over Compressed / K6-Selected KV (skips -inf masked rows!)
        if (has_comp) {
#pragma nounroll
            for (int j = 0; j < W_comp; ++j) {
                const unsigned short mk = s_u16_ld_g((__global__ unsigned short*)gen_addr((int5){j, 0, 0, 0, 0}, comp_mask));
                if (mk == 0xff80u) continue;
                const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0,   j, 0, 0, 0}, comp_kv);
                const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, j, 0, 0, 0}, comp_kv);
                const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){256, j, 0, 0, 0}, comp_kv);
                const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){384, j, 0, 0, 0}, comp_kv);
                FMD_ONLINE_STEP(k0, k1, k2, k3)
            }
        }

        // Exact attention-sink merge + normalization factor (`inv_l = alpha / (l * alpha + exp(sink - m_new))`)
        float64 inv_l = (float64)0.0f;
        if (!first) {
            if (use_sink) {
                const float64 sk = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, attn_sink));
                const float64 m_new = v_f32_max_b(m_cur, sk);
                const float64 alpha = dm_exp_f32(v_f32_max_b(m_cur - m_new, (float64)(-88.0f)));
                const float64 p_sink = dm_exp_f32(v_f32_max_b(sk - m_new, (float64)(-88.0f)));
                const float64 l_tot = l_cur * alpha + p_sink;
                inv_l = alpha * dm_rcp(v_f32_max_b(l_tot, (float64)1.0e-30f));
            } else {
                inv_l = dm_rcp(v_f32_max_b(l_cur, (float64)1.0e-30f));
            }
        }

        const bfloat128 b0 = v_convert_f32_to_bf16_all_b((float64_pair_t){fmd_acc[0] * inv_l, fmd_acc[1] * inv_l});
        const bfloat128 b1 = v_convert_f32_to_bf16_all_b((float64_pair_t){fmd_acc[2] * inv_l, fmd_acc[3] * inv_l});
        const bfloat128 b2 = v_convert_f32_to_bf16_all_b((float64_pair_t){fmd_acc[4] * inv_l, fmd_acc[5] * inv_l});
        bfloat128 b3 = v_convert_f32_to_bf16_all_b((float64_pair_t){fmd_acc[6] * inv_l, fmd_acc[7] * inv_l});
        if (do_inv_rope) {
            const float64_pair_t fp = v_convert_bf16_to_f32_all_b(b3);
            float64_pair_t rp;
            rp.v1 = fp.v1 * cos_hi - fp.v2 * sin_hi;
            rp.v2 = fp.v1 * sin_hi + fp.v2 * cos_hi;
            b3 = v_convert_f32_to_bf16_all_b(rp);
        }
        v_bf16_st_tnsr((int5){0,   h, 0, 0, 0}, o_out, b0);
        v_bf16_st_tnsr((int5){128, h, 0, 0, 0}, o_out, b1);
        v_bf16_st_tnsr((int5){256, h, 0, 0, 0}, o_out, b2);
        v_bf16_st_tnsr((int5){384, h, 0, 0, 0}, o_out, b3);
    }
}
