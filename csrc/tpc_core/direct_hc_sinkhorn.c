// Direct-SCAL Standalone TPC-C Kernel: Dynamic 4-Stream mHC Hyper-Connection + 20-Iter Sinkhorn-Knopp.
//
// Exact DeepSeek-V4.1-Flash math (verified against engine_snap/model.py:Block.hc_mixes,
// and FP32 reference):
//   xf      = reshape(x_res, [R, 4*D]).float()
//   rrms    = rsqrt(mean(xf^2) + norm_eps)                         (norm_eps = 1e-20f)
//   mixes   = (xf @ hc_fn^T) * rrms                                (F32 [24, R])
//   pre[j]  = sigmoid(mixes[j] * s0 + base[j]) + hc_eps            (j = 0..3, hc_eps = 1e-6f)
//   post[j] = 2 * sigmoid(mixes[4 + j] * s1 + base[4 + j])         (j = 0..3)
//   comb[i, j]:
//     z[i, j] = mixes[8 + 4*i + j] * s2 + base[8 + 4*i + j]        (i = src 0..3, j = dst 0..3)
//     c[i, j] = softmax_j(z[i, :]) + hc_eps
//     c[i, j] /= (sum_i c[i, j] + hc_eps)
//     Repeat (sinkhorn_iters - 1) times:
//       c[i, j] /= (sum_j c[i, j] + hc_eps)
//       c[i, j] /= (sum_i c[i, j] + hc_eps)
//
// Supports TWO execution modes (100% LUT-free, pure VRF, zero V->S transfers):
//   - Mode 0 (flags & 1 == 0, Fused Decode): computes xf @ hc_fn^T + rrms + Sinkhorn in ONE TPC launch
//     directly from .ep4w F32 hc_{attn,ffn}_fn [20480, 24] (zero extra MME call or SOB!).
//   - Mode 1 (flags & 1 == 1, Post-MME Prefill): consumes precomputed raw_mixes [24, R] from MME GEMM,
//     multiplies by rrms from x_res (or skips x_res if flags & 2), and runs Sinkhorn-Knopp!
//
// Outputs match direct_hc_pre_rmsnorm_fp8 and direct_hc_post_res layouts 1:1 (hc_comb [4(j=dst), 4(i=src), R]).
//
// Tensors (dim 0 fastest):
//   0 x_res      BF16 [D, 4, R]    4-stream HC residual in SRAM (unread iff (flags & 3) == 3)
//   1 hc_fn      F32  [4*D, 24]    .ep4w hc_{attn,ffn}_fn weight (unread if flags & 1)
//   2 raw_mixes  F32  [24, R]      precomputed MME projection (unread if !(flags & 1))
//   3 hc_scale   F32  [3]          [s_pre, s_post, s_comb]
//   4 hc_base    F32  [24]         [base_pre(4), base_post(4), base_comb(16)]
//   5 hc_pre     F32  [4, R]       output pre-mix weights
//   6 hc_post    F32  [4, R]       output post-mix weights
//   7 hc_comb    F32  [4, 4, R]    output doubly-stochastic residual mix [j=dst, i=src, r]
// Scalar SRFs:
//   S0 float norm_eps        (1e-20f for DSv4.1-Flash)
//   S1 float hc_eps          (1e-6f for DSv4.1-Flash)
//   S2 int   sinkhorn_iters  (20 for DSv4.1-Flash)
//   S3 int   flags           (bit 0: use_precomputed_mixes; bit 1: mixes_already_rrms_scaled)
// Index space: dim 1 = row r [0..R) -> DirectPlan::add_tpc(isa, tensors, srfs, R, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ float64 hc_acc_vlm[24];
__local__ float64 hc_mix_vlm[24];

void main(tensor x_res, tensor hc_fn, tensor raw_mixes,
          tensor hc_scale, tensor hc_base,
          tensor hc_pre, tensor hc_post, tensor hc_comb,
          float norm_eps, float hc_eps, int sinkhorn_iters, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int use_precomp = flags & 1;
    const int already_scaled = (flags >> 1) & 1;
    const int D = (use_precomp && already_scaled) ? 0 : get_dim_size(x_res, 0);
    const float inv_4d = (D > 0) ? (1.0f / (float)(D << 2)) : 0.0f;

    const float s0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, hc_scale));
    const float s1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, 0, 0, 0, 0}, hc_scale));
    const float s2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, 0, 0, 0, 0}, hc_scale));

    const float64 b_pp = v_f32_ld_tnsr_partial_b((int5){0, 0, 0, 0, 0}, hc_base, 7, 0, 0, 0.0f);
    const float64 b_c0 = v_f32_ld_tnsr_partial_b((int5){8, 0, 0, 0, 0}, hc_base, 3, 0, 0, 0.0f);
    const float64 b_c1 = v_f32_ld_tnsr_partial_b((int5){12, 0, 0, 0, 0}, hc_base, 3, 0, 0, 0.0f);
    const float64 b_c2 = v_f32_ld_tnsr_partial_b((int5){16, 0, 0, 0, 0}, hc_base, 3, 0, 0, 0.0f);
    const float64 b_c3 = v_f32_ld_tnsr_partial_b((int5){20, 0, 0, 0, 0}, hc_base, 3, 0, 0, 0.0f);

    const uint64 lid = read_lane_id_4b_b();
    const int64 lanes = as_int64(lid);
    const bool64 is_l1 = v_i32_cmp_eq_b(lanes, 1);
    const bool64 is_l2 = v_i32_cmp_eq_b(lanes, 2);
    const bool64 is_l3 = v_i32_cmp_eq_b(lanes, 3);
    const bool64 is_l4 = v_i32_cmp_eq_b(lanes, 4);
    const bool64 is_l5 = v_i32_cmp_eq_b(lanes, 5);
    const bool64 is_l6 = v_i32_cmp_eq_b(lanes, 6);
    const bool64 is_l7 = v_i32_cmp_eq_b(lanes, 7);
    const bool64 is_post_lane = v_u32_cmp_geq_b(lid, 4u);
    const float64 sc_pp = v_f32_mov_vb((float64)s1, 0, (float64)s0, is_post_lane, 0);

    // Intra-g0 (lanes 0..7) shuffle masks for 4-lane horizontal reductions, lane-k broadcasts, and post [4..7]->[0..3]
    const uint64 l4 = lid & 3u;
    const uint64 sh1_u = ((l4 ^ 1u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u = ((l4 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh_hi4_u = ((l4 + 4u) | 0x80u) * 0x01010101u;
    const uint64 sh_b0_u = (0u | 0x80u) * 0x01010101u;
    const uint64 sh_b1_u = (1u | 0x80u) * 0x01010101u;
    const uint64 sh_b2_u = (2u | 0x80u) * 0x01010101u;
    const uint64 sh_b3_u = (3u | 0x80u) * 0x01010101u;
    const uchar256 sh1 = *((const uchar256*)&sh1_u);
    const uchar256 sh2 = *((const uchar256*)&sh2_u);
    const uchar256 sh_hi4 = *((const uchar256*)&sh_hi4_u);
    const uchar256 sh_b0 = *((const uchar256*)&sh_b0_u);
    const uchar256 sh_b1 = *((const uchar256*)&sh_b1_u);
    const uchar256 sh_b2 = *((const uchar256*)&sh_b2_u);
    const uchar256 sh_b3 = *((const uchar256*)&sh_b3_u);

    for (int r = start[1]; r < end[1]; ++r) {
        float64 m_pp, m_c0, m_c1, m_c2, m_c3;
        if (!use_precomp) {
            // Mode 0: Fused FP32 projection xf @ hc_fn^T + exact FP32 rrms over 4*D elements
#pragma nounroll
            for (int j = 0; j < 24; ++j) hc_acc_vlm[j] = 0.0f;
            float64 sq0 = 0.0f, sq1 = 0.0f;

#pragma nounroll
            for (int st = 0; st < 4; ++st) {
                const int s_base = st * D;
#pragma nounroll
                for (int c = 0; c < D; c += 128) {
                    const float128 xv = convert_bfloat128_to_float128(
                        v_bf16_ld_tnsr_b((int5){c, st, r, 0, 0}, x_res), SW_LINEAR);
                    sq0 = v_f32_mac_b(xv.v1, xv.v1, sq0);
                    sq1 = v_f32_mac_b(xv.v2, xv.v2, sq1);

                    const int cf0 = s_base + c;
                    const int cf1 = cf0 + 64;
#pragma nounroll
                    for (int j = 0; j < 24; j += 4) {
                        float64 a0 = hc_acc_vlm[j + 0];
                        float64 a1 = hc_acc_vlm[j + 1];
                        float64 a2 = hc_acc_vlm[j + 2];
                        float64 a3 = hc_acc_vlm[j + 3];
                        a0 = v_f32_mac_b(xv.v1, v_f32_ld_tnsr_b((int5){cf0, j + 0, 0, 0, 0}, hc_fn), a0);
                        a1 = v_f32_mac_b(xv.v1, v_f32_ld_tnsr_b((int5){cf0, j + 1, 0, 0, 0}, hc_fn), a1);
                        a2 = v_f32_mac_b(xv.v1, v_f32_ld_tnsr_b((int5){cf0, j + 2, 0, 0, 0}, hc_fn), a2);
                        a3 = v_f32_mac_b(xv.v1, v_f32_ld_tnsr_b((int5){cf0, j + 3, 0, 0, 0}, hc_fn), a3);
                        a0 = v_f32_mac_b(xv.v2, v_f32_ld_tnsr_b((int5){cf1, j + 0, 0, 0, 0}, hc_fn), a0);
                        a1 = v_f32_mac_b(xv.v2, v_f32_ld_tnsr_b((int5){cf1, j + 1, 0, 0, 0}, hc_fn), a1);
                        a2 = v_f32_mac_b(xv.v2, v_f32_ld_tnsr_b((int5){cf1, j + 2, 0, 0, 0}, hc_fn), a2);
                        a3 = v_f32_mac_b(xv.v2, v_f32_ld_tnsr_b((int5){cf1, j + 3, 0, 0, 0}, hc_fn), a3);
                        hc_acc_vlm[j + 0] = a0;
                        hc_acc_vlm[j + 1] = a1;
                        hc_acc_vlm[j + 2] = a2;
                        hc_acc_vlm[j + 3] = a3;
                    }
                }
            }

            const float64 rrms = dm_rsqrt(dm_row_sum(sq0 + sq1) * inv_4d + norm_eps);
#pragma nounroll
            for (int j = 0; j < 24; ++j) {
                hc_mix_vlm[j] = dm_row_sum(hc_acc_vlm[j]) * rrms;
            }
            m_pp = hc_mix_vlm[0];
            m_pp = v_f32_mov_vb(hc_mix_vlm[1], 0, m_pp, is_l1, 0);
            m_pp = v_f32_mov_vb(hc_mix_vlm[2], 0, m_pp, is_l2, 0);
            m_pp = v_f32_mov_vb(hc_mix_vlm[3], 0, m_pp, is_l3, 0);
            m_pp = v_f32_mov_vb(hc_mix_vlm[4], 0, m_pp, is_l4, 0);
            m_pp = v_f32_mov_vb(hc_mix_vlm[5], 0, m_pp, is_l5, 0);
            m_pp = v_f32_mov_vb(hc_mix_vlm[6], 0, m_pp, is_l6, 0);
            m_pp = v_f32_mov_vb(hc_mix_vlm[7], 0, m_pp, is_l7, 0);

            m_c0 = hc_mix_vlm[8];
            m_c0 = v_f32_mov_vb(hc_mix_vlm[9], 0, m_c0, is_l1, 0);
            m_c0 = v_f32_mov_vb(hc_mix_vlm[10], 0, m_c0, is_l2, 0);
            m_c0 = v_f32_mov_vb(hc_mix_vlm[11], 0, m_c0, is_l3, 0);

            m_c1 = hc_mix_vlm[12];
            m_c1 = v_f32_mov_vb(hc_mix_vlm[13], 0, m_c1, is_l1, 0);
            m_c1 = v_f32_mov_vb(hc_mix_vlm[14], 0, m_c1, is_l2, 0);
            m_c1 = v_f32_mov_vb(hc_mix_vlm[15], 0, m_c1, is_l3, 0);

            m_c2 = hc_mix_vlm[16];
            m_c2 = v_f32_mov_vb(hc_mix_vlm[17], 0, m_c2, is_l1, 0);
            m_c2 = v_f32_mov_vb(hc_mix_vlm[18], 0, m_c2, is_l2, 0);
            m_c2 = v_f32_mov_vb(hc_mix_vlm[19], 0, m_c2, is_l3, 0);

            m_c3 = hc_mix_vlm[20];
            m_c3 = v_f32_mov_vb(hc_mix_vlm[21], 0, m_c3, is_l1, 0);
            m_c3 = v_f32_mov_vb(hc_mix_vlm[22], 0, m_c3, is_l2, 0);
            m_c3 = v_f32_mov_vb(hc_mix_vlm[23], 0, m_c3, is_l3, 0);
        } else {
            // Mode 1: Post-MME Sinkhorn-only (4-way unrolled rrms + 1 vector load of all 24 raw_mixes!)
            float64 rrms = 1.0f;
            if (!already_scaled) {
                float128 sq0 = {0}, sq1 = {0}, sq2 = {0}, sq3 = {0};
#pragma nounroll
                for (int st = 0; st < 4; ++st) {
                    int c = 0;
#pragma nounroll
                    for (; c + 384 < D; c += 512) {
                        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c, st, r, 0, 0}, x_res);
                        const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c + 128, st, r, 0, 0}, x_res);
                        const bfloat128 x2 = v_bf16_ld_tnsr_b((int5){c + 256, st, r, 0, 0}, x_res);
                        const bfloat128 x3 = v_bf16_ld_tnsr_b((int5){c + 384, st, r, 0, 0}, x_res);
                        sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                        sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, (e_no_negation) << 1);
                        sq2 = v_bf16_mac_acc32_b(x2, x2, sq2, (e_no_negation) << 1);
                        sq3 = v_bf16_mac_acc32_b(x3, x3, sq3, (e_no_negation) << 1);
                    }
#pragma nounroll
                    for (; c < D; c += 128) {
                        const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c, st, r, 0, 0}, x_res);
                        sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                    }
                }
                const float64 sum_v = ((sq0.v1 + sq1.v1) + (sq2.v1 + sq3.v1)) +
                                      ((sq0.v2 + sq1.v2) + (sq2.v2 + sq3.v2));
                rrms = dm_rsqrt(dm_row_sum(sum_v) * inv_4d + norm_eps);
            }
            const float64 m24 = v_f32_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, raw_mixes, 23, 0, 0, 0.0f) * rrms;
            m_pp = m24;
            const float64 m_g1 = v_f32_mov_group_b(m24, DM_ALL_MASK, DM_SWAP_GRP, m24);
            m_c0 = m_g1;
            m_c1 = v_f32_shuffle_b(m_g1, sh_hi4, 0, m_g1);
            const float64 m_dg1 = v_f32_mov_dual_group_all_b(m24, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, m24);
            m_c2 = m_dg1;
            m_c3 = v_f32_shuffle_b(m_dg1, sh_hi4, 0, m_dg1);
        }

        // ---- Pre-mix (lanes 0..3) & Post-mix (lanes 4..7) in ONE dm_sigmoid_f32 call! ----
        const float64 sig_pp = dm_sigmoid_f32(m_pp * sc_pp + b_pp);
        const float64 pre_v = sig_pp + hc_eps;
        const float64 post_v = v_f32_shuffle_b(sig_pp, sh_hi4, 0, sig_pp) * 2.0f;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hc_pre, pre_v, 3, 0);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hc_post, post_v, 3, 0);

        // ---- 4-Lane Vectorized 4x4 Doubly-Stochastic Sinkhorn-Knopp (4x fewer exp/rcp/mul!) ----
        float64 r0 = m_c0 * s2 + b_c0;
        float64 r1 = m_c1 * s2 + b_c1;
        float64 r2 = m_c2 * s2 + b_c2;
        float64 r3 = m_c3 * s2 + b_c3;

        {
            float64 mx0 = v_f32_max_b(r0, v_f32_shuffle_b(r0, sh1, 0, r0));
            mx0 = v_f32_max_b(mx0, v_f32_shuffle_b(mx0, sh2, 0, mx0));
            float64 mx1 = v_f32_max_b(r1, v_f32_shuffle_b(r1, sh1, 0, r1));
            mx1 = v_f32_max_b(mx1, v_f32_shuffle_b(mx1, sh2, 0, mx1));
            float64 mx2 = v_f32_max_b(r2, v_f32_shuffle_b(r2, sh1, 0, r2));
            mx2 = v_f32_max_b(mx2, v_f32_shuffle_b(mx2, sh2, 0, mx2));
            float64 mx3 = v_f32_max_b(r3, v_f32_shuffle_b(r3, sh1, 0, r3));
            mx3 = v_f32_max_b(mx3, v_f32_shuffle_b(mx3, sh2, 0, mx3));
            r0 = dm_exp_f32(r0 - mx0);
            r1 = dm_exp_f32(r1 - mx1);
            r2 = dm_exp_f32(r2 - mx2);
            r3 = dm_exp_f32(r3 - mx3);

            float64 rs0 = r0 + v_f32_shuffle_b(r0, sh1, 0, r0); rs0 = rs0 + v_f32_shuffle_b(rs0, sh2, 0, rs0);
            float64 rs1 = r1 + v_f32_shuffle_b(r1, sh1, 0, r1); rs1 = rs1 + v_f32_shuffle_b(rs1, sh2, 0, rs1);
            float64 rs2 = r2 + v_f32_shuffle_b(r2, sh1, 0, r2); rs2 = rs2 + v_f32_shuffle_b(rs2, sh2, 0, rs2);
            float64 rs3 = r3 + v_f32_shuffle_b(r3, sh1, 0, r3); rs3 = rs3 + v_f32_shuffle_b(rs3, sh2, 0, rs3);
            float64 rs_pk = rs0;
            rs_pk = v_f32_mov_vb(rs1, 0, rs_pk, is_l1, 0);
            rs_pk = v_f32_mov_vb(rs2, 0, rs_pk, is_l2, 0);
            rs_pk = v_f32_mov_vb(rs3, 0, rs_pk, is_l3, 0);
            const float64 ri_pk = dm_rcp(rs_pk);
            r0 = r0 * v_f32_shuffle_b(ri_pk, sh_b0, 0, ri_pk) + hc_eps;
            r1 = r1 * v_f32_shuffle_b(ri_pk, sh_b1, 0, ri_pk) + hc_eps;
            r2 = r2 * v_f32_shuffle_b(ri_pk, sh_b2, 0, ri_pk) + hc_eps;
            r3 = r3 * v_f32_shuffle_b(ri_pk, sh_b3, 0, ri_pk) + hc_eps;
        }

#pragma nounroll
        for (int it = 0; it < sinkhorn_iters; ++it) {
            if (it > 0) {
                float64 rs0 = r0 + v_f32_shuffle_b(r0, sh1, 0, r0); rs0 = rs0 + v_f32_shuffle_b(rs0, sh2, 0, rs0);
                float64 rs1 = r1 + v_f32_shuffle_b(r1, sh1, 0, r1); rs1 = rs1 + v_f32_shuffle_b(rs1, sh2, 0, rs1);
                float64 rs2 = r2 + v_f32_shuffle_b(r2, sh1, 0, r2); rs2 = rs2 + v_f32_shuffle_b(rs2, sh2, 0, rs2);
                float64 rs3 = r3 + v_f32_shuffle_b(r3, sh1, 0, r3); rs3 = rs3 + v_f32_shuffle_b(rs3, sh2, 0, rs3);
                float64 rs_pk = rs0;
                rs_pk = v_f32_mov_vb(rs1, 0, rs_pk, is_l1, 0);
                rs_pk = v_f32_mov_vb(rs2, 0, rs_pk, is_l2, 0);
                rs_pk = v_f32_mov_vb(rs3, 0, rs_pk, is_l3, 0);
                const float64 ri_pk = dm_rcp(rs_pk + hc_eps);
                r0 = r0 * v_f32_shuffle_b(ri_pk, sh_b0, 0, ri_pk);
                r1 = r1 * v_f32_shuffle_b(ri_pk, sh_b1, 0, ri_pk);
                r2 = r2 * v_f32_shuffle_b(ri_pk, sh_b2, 0, ri_pk);
                r3 = r3 * v_f32_shuffle_b(ri_pk, sh_b3, 0, ri_pk);
            }
            const float64 ci = dm_rcp(((r0 + r1) + (r2 + r3)) + hc_eps);
            r0 = r0 * ci;
            r1 = r1 * ci;
            r2 = r2 * ci;
            r3 = r3 * ci;
        }

        // Emit comb [4(j=dst), 4(i=src), R] directly from lanes 0..3 of r0..r3 (zero packing!)
        v_f32_st_tnsr_partial((int5){0, 0, r, 0, 0}, hc_comb, r0, 3, 0);
        v_f32_st_tnsr_partial((int5){0, 1, r, 0, 0}, hc_comb, r1, 3, 0);
        v_f32_st_tnsr_partial((int5){0, 2, r, 0, 0}, hc_comb, r2, 3, 0);
        v_f32_st_tnsr_partial((int5){0, 3, r, 0, 0}, hc_comb, r3, 3, 0);
    }
}
