// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: 24-TPC Parallel mHC Projection + Fast Single-Register Sinkhorn-Knopp.
//
// Replaces MME hc_proj_bf16 + 1-TPC direct_hc_sinkhorn with:
//   - Mode 0 (24-TPC Parallel hc_proj + rrms):
//       Grid dim 1 = 24 (1 TPC per output channel j = 0..23).
//       Reads cur_li = layer_id_buf[0] (or 0 if flags & 4) so ONE plan serves all 40 layers with ZERO host patches!
//       Computes raw_mixes[j, r] = dot_f32(x_res[0..K-1, r], hc_fn_all[0..K-1, j, cur_li]) via v_bf16_mac_acc32_b.
//       Load-balanced rrms: TPC j also computes rrms_out[0, r] = rsqrt(mean(x_res[:, r]^2) + norm_eps) for all r
//       with (r % 24) == j in the EXACT SAME loop over x_res (at R=1 only TPC 0; at R=6 TPCs 0..5; at R>=24 all 24).
//   - Mode 1 (Single-Register 16-Lane Vectorized Sinkhorn-Knopp, zero VRF spills):
//       Grid dim 1 = R (min(R, 24) TPCs).
//       Reads raw_mixes[24, r] * rrms[r], hc_scale_all[3, cur_li], hc_base_all[24, cur_li] — ZERO reads of x_res
//       (unless flags & 2 requests on-the-fly rrms from x_res for MME hc_proj pairing at large R).
//       Packs the entire 4x4 Sinkhorn matrix into ONE float64 register (DG0.g0 = rows 0..1, DG1.g0 = rows 2..3),
//       fuses pre/post sigmoid + initial comb softmax into ONE dm_exp_f32 + ONE FMA rcp, uses 2-NR FMA rcp for
//       self-correcting inner Sinkhorn iterations 0..N-2 and full 24-bit 3-NR FMA rcp on final iteration N-1,
//       and dual-packs 2 tokens/register (DG0..DG3) whenever a TPC handles >= 2 rows (R=48, 96)!
//       Writes hc_pre[4, r], hc_post[4, r], hc_comb[4, 4, r] (or flat [16, r]).
//       If (flags & 1) and R == 1 (1 active TPC), safely auto-increments layer_id_buf[0] = (cur_li + 1) % n_layers.
//   - Mode 2 (1-TPC Race-Free Layer Index Increment):
//       Grid dim 1 = 1 (1 TPC). Atomically advances layer_id_buf[0] = (cur_li + 1) % n_layers via STU partial store
//       (coherently visible to all 24 TPCs after SOB + tpc_cmd = 0xf).
//
// 100% LUT-free (small_vlm = 0, 80 KiB Large-VLM), zero V->S transfers, main@0x0, .text <= 65,536 B.
//
// Tensors (dim 0 fastest):
//   0 x_res        BF16 [4*D, R]               flattened 4-stream residual (contiguous alias of [D, 4, R])
//   1 hc_fn_all    BF16 [4*D, 24, n_layers]    pre-converted BF16 mHC projection weights (unread in Mode 1/2)
//   2 raw_mixes    F32  [24, R]                Mode 0 output / Mode 1 input (unread in Mode 2)
//   3 rrms_out     F32  [1, R]                 Mode 0 output / Mode 1 input when !(flags & 2) (unread in Mode 2)
//   4 hc_scale_all F32  [3, n_layers]          [s_pre, s_post, s_comb] per layer (1D [3] works when cur_li == 0)
//   5 hc_base_all  F32  [24, n_layers]         [base_pre(4), base_post(4), base_comb(16)] per layer
//   6 hc_pre       F32  [4, R]                 Mode 1 output pre-mix weights
//   7 hc_post      F32  [4, R]                 Mode 1 output post-mix weights
//   8 hc_comb      F32  [4, 4, R] or [16, R]   Mode 1 output doubly-stochastic mix [j=dst, i=src, r]
//   9 layer_id_buf I32  [2]                    [0]=cur_li, [1]=n_layers (for wrap; <=0 means no wrap)
//
// Scalar SRFs:
//   S0 int   mode            (0 = 24-TPC hc_proj+rrms, 1 = fast Sinkhorn, 2 = 1-TPC inc layer_id_buf[0])
//   S1 float norm_eps        (1e-20f for DSv4.1-Flash)
//   S2 float hc_eps          (1e-6f for DSv4.1-Flash)
//   S3 int   sinkhorn_iters  (20 for DSv4.1-Flash)
//   S4 int   flags           (bit 0: auto-inc layer_id in Mode 1 when R==1;
//                             bit 1: compute rrms from x_res inside Mode 1;
//                             bit 2: force cur_li = 0 without reading layer_id_buf)
#pragma clang fp contract(off)

#include "direct_math.h"

#define HCPS_W_VLM_TILES 160  // 160 * 128 BF16 = 20480 elems = 40 KiB VLM (fits in 80 KiB Large-VLM)
#define HCPS_MAX_LOCAL_R 32   // up to 32 rows/TPC (R <= 768) for optional flags&2 rrms pre-pass

#if !defined(HCPS_MODE1_ONLY) && !defined(HCPS_R_SMALL_ONLY)
__local__ bfloat128 hcps_w_vlm[HCPS_W_VLM_TILES];
#endif
__local__ float64 hcps_red_vlm[HCPS_MAX_LOCAL_R];  // reused as rrms cache in Mode 1 flags&2, or dot staging in Mode 0

#ifndef HCPS_MODE0_ONLY
// Fast 2-NR FMA reciprocal (~1.5e-6 rel err, 28 cycles) for self-correcting inner Sinkhorn iterations.
static inline float64 hcps_rcp_2nr(float64 v) {
    const float64 nv = -v;
    float64 e = as_float64((int64)0x7ef311c3 - as_int64(v));
    e = e * v_f32_mac_b(nv, e, (float64)2.0f);
    e = e * v_f32_mac_b(nv, e, (float64)2.0f);
    return e;
}

// Full 24-bit 3-NR FMA reciprocal (~0.5 ULP, 40 cycles) for softmax/sigmoid & final Sinkhorn iter.
static inline float64 hcps_rcp_3nr(float64 v) {
    const float64 nv = -v;
    float64 e = as_float64((int64)0x7ef311c3 - as_int64(v));
    e = e * v_f32_mac_b(nv, e, (float64)2.0f);
    e = e * v_f32_mac_b(nv, e, (float64)2.0f);
    return v_f32_mac_b(e, v_f32_mac_b(nv, e, (float64)1.0f), e);
}

static inline float64 hcps_pack_comb_dg01(float64 m24) {
    const float64 sw = v_f32_mov_group_b(m24, DM_ALL_MASK, DM_SWAP_GRP, m24);
    return v_f32_mov_dual_group_b(m24, DM_ALL_MASK, 1, 1, MkWr(1, 0), sw);
}

static inline void hcps_store_comb_dg01(tensor hc_comb, int r, int flat16, float64 M, uchar256 sh_hi4, float64 v_zero) {
    if (flat16) {
        const float64 M_sw = v_f32_mov_group_b(M, DM_ALL_MASK, DM_SWAP_GRP, M);
        const float64 out16 = v_f32_mov_dual_group_b(M_sw, DM_ALL_MASK, 1, 0, MkWr(0, 1), M);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hc_comb, out16, 15, 0);
    } else {
        const float64 r1 = v_f32_shuffle_b(M, sh_hi4, 0, v_zero);
        const float64 M_dg1 = v_f32_mov_dual_group_all_b(M, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v_zero);
        const float64 r3 = v_f32_shuffle_b(M_dg1, sh_hi4, 0, v_zero);
        v_f32_st_tnsr_partial((int5){0, 0, r, 0, 0}, hc_comb, M, 3, 0);
        v_f32_st_tnsr_partial((int5){0, 1, r, 0, 0}, hc_comb, r1, 3, 0);
        v_f32_st_tnsr_partial((int5){0, 2, r, 0, 0}, hc_comb, M_dg1, 3, 0);
        v_f32_st_tnsr_partial((int5){0, 3, r, 0, 0}, hc_comb, r3, 3, 0);
    }
}
#endif

void main(tensor x_res, tensor hc_fn_all, tensor raw_mixes, tensor rrms_out,
          tensor hc_scale_all, tensor hc_base_all,
          tensor hc_pre, tensor hc_post, tensor hc_comb, tensor layer_id_buf,
          int mode, float norm_eps, float hc_eps, int sinkhorn_iters, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int force_li0 = (flags >> 2) & 1;

#ifndef HCPS_MODE0_ONLY
    if (mode == 2) {
        if (start[1] == 0) {
            const int cur_li = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, layer_id_buf));
            const int n_layers = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, 0, 0, 0}, layer_id_buf));
            int next_li = cur_li + 1;
            if (n_layers > 0 && next_li >= n_layers) next_li = 0;
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, layer_id_buf, (int64)next_li, 0, 0);
        }
        return;
    }
#endif

    const int cur_li = force_li0 ? 0 : s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, layer_id_buf));

#ifndef HCPS_MODE0_ONLY
    if (mode == 1) {
        // ---- Mode 1: Fast Zero-Spill Single-Register Vectorized 4x4 Sinkhorn-Knopp ----
        const int auto_inc = flags & 1;
        const int compute_rrms = (flags >> 1) & 1;
        const int R_tot = get_dim_size(raw_mixes, 1);
        const int flat16 = (get_dim_size(hc_comb, 0) >= 16);

        // Optional on-the-fly rrms pre-pass (only when paired with MME hc_proj_bf16 at large R):
        // Isolated BEFORE Sinkhorn so Sinkhorn VRF registers NEVER spill!
            if (compute_rrms) {
                const int K_rrms = get_dim_size(x_res, 0);
                const float inv_k = (K_rrms == 20480) ? (1.0f / 20480.0f) : (1.0f / (float)K_rrms);
#pragma nounroll
                for (int ri = start[1]; ri < end[1]; ++ri) {
                    float128 sq0 = {0}, sq1 = {0};
                    int5 ix0 = {0, ri, 0, 0, 0}, ix1 = {128, ri, 0, 0, 0};
                    int k = 0;
#pragma nounroll
                    for (; k + 128 < K_rrms; k += 256) {
                        const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, x_res); ix0[0] += 256;
                        const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, x_res); ix1[0] += 256;
                        sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                        sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, (e_no_negation) << 1);
                    }
                    if (k < K_rrms) {
                        const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, x_res);
                        sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                    }
                    hcps_red_vlm[ri - start[1]] = dm_rsqrt(dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2)) * inv_k + norm_eps);
                }
            }

        const float s0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, cur_li, 0, 0, 0}, hc_scale_all));
        const float s1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, cur_li, 0, 0, 0}, hc_scale_all));
        const float s2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, cur_li, 0, 0, 0}, hc_scale_all));

        const float64 b24 = v_f32_ld_tnsr_partial_b((int5){0, cur_li, 0, 0, 0}, hc_base_all, 23, 0, 0, 0.0f);
        const float64 b_comb = hcps_pack_comb_dg01(b24);
        const float64 v_zero = 0.0f;

        const uint64 lid = read_lane_id_4b_b();
        const uint64 l8 = lid & 7u;
        const uint64 sh_r1_u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uint64 sh_r2_u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 sh_c4_u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 sh_hi4_u = (((lid & 3u) + 4u) | 0x80u) * 0x01010101u;
        const uchar256 sh_r1 = *((const uchar256*)&sh_r1_u);
        const uchar256 sh_r2 = *((const uchar256*)&sh_r2_u);
        const uchar256 sh_c4 = *((const uchar256*)&sh_c4_u);
        const uchar256 sh_hi4 = *((const uchar256*)&sh_hi4_u);

        const bool64 is_post_lane = v_u32_cmp_geq_b(lid, 4u);
        const float64 sc_pp = v_f32_mov_vb((float64)s1, 0, (float64)s0, is_post_lane, 0);

        for (int r = start[1]; r < end[1]; r += 2) {
            const int has_b = (r + 1 < end[1]);
            const float64 rrms_a = compute_rrms
                ? hcps_red_vlm[r - start[1]]
                : v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, rrms_out), 0);
            const float64 m24_a = v_f32_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, raw_mixes, 23, 0, 0, 0.0f) * rrms_a;

            float64 M = hcps_pack_comb_dg01(m24_a) * s2 + b_comb;
            float64 log_ab = m24_a * sc_pp + b24;
            if (has_b) {
                const float64 rrms_b = compute_rrms
                    ? hcps_red_vlm[r + 1 - start[1]]
                    : v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r + 1, 0, 0, 0}, rrms_out), 0);
                const float64 m24_b = v_f32_ld_tnsr_partial_b((int5){0, r + 1, 0, 0, 0}, raw_mixes, 23, 0, 0, 0.0f) * rrms_b;
                const float64 Mb = hcps_pack_comb_dg01(m24_b) * s2 + b_comb;
                M = v_f32_mov_dual_group_b(Mb, DM_ALL_MASK, 0, 2, MkWr(1, 0), M);
                M = v_f32_mov_dual_group_b(Mb, DM_ALL_MASK, 1, 3, MkWr(1, 0), M);
                const float64 log_b = m24_b * sc_pp + b24;
                log_ab = v_f32_mov_dual_group_b(log_b, DM_ALL_MASK, 0, 1, MkWr(1, 0), log_ab);
            }

            float64 mx = v_f32_max_b(M, v_f32_shuffle_b(M, sh_r1, 0, v_zero));
            mx = v_f32_max_b(mx, v_f32_shuffle_b(mx, sh_r2, 0, v_zero));
            const float64 comb_sub = M - mx;
            const float64 neg_pp = -v_f32_min_b(v_f32_max_b(log_ab, -87.0f), 87.0f);

            // Unified 1-copy dm_exp_f32 + hcps_rcp_3nr for both single-row (1 pass: comb+pp fused!) & dual-row (2 passes):
            // keeps entire kernel solidly < 32 KiB TPC I-cache with ZERO extra calls at any R!
            const int n_passes = has_b ? 2 : 1;
#pragma nounroll
            for (int pass = 0; pass < n_passes; ++pass) {
                float64 ein;
                if (!has_b) {
                    ein = v_f32_mov_dual_group_b(neg_pp, DM_ALL_MASK, 0, 2, MkWr(1, 0), comb_sub);
                } else {
                    ein = (pass == 0) ? neg_pp : comb_sub;
                }
                const float64 eout = dm_exp_f32(ein);
                float64 den = eout + 1.0f;
                if (!has_b || pass != 0) {
                    float64 rs = eout + v_f32_shuffle_b(eout, sh_r1, 0, v_zero);
                    rs = rs + v_f32_shuffle_b(rs, sh_r2, 0, v_zero);
                    den = has_b ? rs : v_f32_mov_dual_group_b(den, DM_ALL_MASK, 2, 2, MkWr(1, 0), rs);
                }
                const float64 inv = hcps_rcp_3nr(den);
                if (!has_b) {
                    M = eout * inv + hc_eps;
                    const float64 sig_a = v_f32_mov_dual_group_all_b(inv, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v_zero);
                    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hc_pre, sig_a + hc_eps, 3, 0);
                    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hc_post, v_f32_shuffle_b(sig_a, sh_hi4, 0, v_zero) * 2.0f, 3, 0);
                } else if (pass == 0) {
                    const float64 sig_b = v_f32_mov_dual_group_all_b(inv, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v_zero);
                    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hc_pre, inv + hc_eps, 3, 0);
                    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hc_post, v_f32_shuffle_b(inv, sh_hi4, 0, v_zero) * 2.0f, 3, 0);
                    v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, hc_pre, sig_b + hc_eps, 3, 0);
                    v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, hc_post, v_f32_shuffle_b(sig_b, sh_hi4, 0, v_zero) * 2.0f, 3, 0);
                } else {
                    M = eout * inv + hc_eps;
                }
            }

            if (sinkhorn_iters > 0) {
                float64 cs = M + v_f32_shuffle_b(M, sh_c4, 0, v_zero);
                cs = cs + v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v_zero);
                M = M * hcps_rcp_2nr(cs + hc_eps);
            }
            const int last_it = sinkhorn_iters - 1;
#pragma nounroll
            for (int it = 1; it < last_it; ++it) {
                float64 rs = M + v_f32_shuffle_b(M, sh_r1, 0, v_zero);
                rs = rs + v_f32_shuffle_b(rs, sh_r2, 0, v_zero);
                M = M * hcps_rcp_2nr(rs + hc_eps);

                float64 cs = M + v_f32_shuffle_b(M, sh_c4, 0, v_zero);
                cs = cs + v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v_zero);
                M = M * hcps_rcp_2nr(cs + hc_eps);
            }
            if (sinkhorn_iters > 1) {
                float64 rs = M + v_f32_shuffle_b(M, sh_r1, 0, v_zero);
                rs = rs + v_f32_shuffle_b(rs, sh_r2, 0, v_zero);
                M = M * hcps_rcp_3nr(rs + hc_eps);

                float64 cs = M + v_f32_shuffle_b(M, sh_c4, 0, v_zero);
                cs = cs + v_f32_mov_dual_group_all_b(cs, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v_zero);
                M = M * hcps_rcp_3nr(cs + hc_eps);
            }

#pragma nounroll
            for (int sub = 0; sub <= has_b; ++sub) {
                const float64 M_cur = (sub == 0)
                    ? M
                    : v_f32_mov_dual_group_all_b(M, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v_zero);
                hcps_store_comb_dg01(hc_comb, r + sub, flat16, M_cur, sh_hi4, v_zero);
            }
        }

        if (auto_inc && !force_li0 && R_tot == 1 && start[1] == 0) {
            const int n_layers = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, 0, 0, 0}, layer_id_buf));
            int next_li = cur_li + 1;
            if (n_layers > 0 && next_li >= n_layers) next_li = 0;
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, layer_id_buf, (int64)next_li, 0, 0);
        }
        return;
    }
#endif

#ifndef HCPS_MODE1_ONLY
#ifdef HCPS_MODE0_ONLY
    (void)hc_scale_all; (void)hc_base_all; (void)hc_pre; (void)hc_post; (void)hc_comb;
    (void)mode; (void)hc_eps; (void)sinkhorn_iters;
#endif
    // ---- Mode 0: 24-TPC Parallel hc_proj (BF16 -> F32) + Load-Balanced rrms ----
    const int K = get_dim_size(hc_fn_all, 0);  // 20480
    const int R = get_dim_size(raw_mixes, 1);
    const int NT = K >> 7;                     // 160
    const float inv_k = (K == 20480) ? (1.0f / 20480.0f) : (1.0f / (float)K);
    const int skip_rrms = (flags >> 3) & 1;

    const uint64 lid_m0 = read_lane_id_4b_b() & 7u;
    const uint64 c4_u = ((lid_m0 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2_u = ((lid_m0 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1_u = ((lid_m0 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 m0_c4 = *((const uchar256*)&c4_u);
    const uchar256 m0_c2 = *((const uchar256*)&c2_u);
    const uchar256 m0_c1 = *((const uchar256*)&c1_u);

#define HCPS_SUM4(V0, V1, V2, V3) do {                                                                          \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V0));                         \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V1));                         \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V2));                         \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (V3));                         \
    (V0) += v_f32_mov_dual_group_all_b((V0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V0));                         \
    (V1) += v_f32_mov_dual_group_all_b((V1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V1));                         \
    (V2) += v_f32_mov_dual_group_all_b((V2), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V2));                         \
    (V3) += v_f32_mov_dual_group_all_b((V3), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (V3));                         \
    (V0) += v_f32_mov_group_b((V0), DM_ALL_MASK, DM_SWAP_GRP, (V0));                                            \
    (V1) += v_f32_mov_group_b((V1), DM_ALL_MASK, DM_SWAP_GRP, (V1));                                            \
    (V2) += v_f32_mov_group_b((V2), DM_ALL_MASK, DM_SWAP_GRP, (V2));                                            \
    (V3) += v_f32_mov_group_b((V3), DM_ALL_MASK, DM_SWAP_GRP, (V3));                                            \
    (V0) += v_f32_shuffle_b((V0), m0_c4, 0, (V0)); (V1) += v_f32_shuffle_b((V1), m0_c4, 0, (V1));               \
    (V2) += v_f32_shuffle_b((V2), m0_c4, 0, (V2)); (V3) += v_f32_shuffle_b((V3), m0_c4, 0, (V3));               \
    (V0) += v_f32_shuffle_b((V0), m0_c2, 0, (V0)); (V1) += v_f32_shuffle_b((V1), m0_c2, 0, (V1));               \
    (V2) += v_f32_shuffle_b((V2), m0_c2, 0, (V2)); (V3) += v_f32_shuffle_b((V3), m0_c2, 0, (V3));               \
    (V0) += v_f32_shuffle_b((V0), m0_c1, 0, (V0)); (V1) += v_f32_shuffle_b((V1), m0_c1, 0, (V1));               \
    (V2) += v_f32_shuffle_b((V2), m0_c1, 0, (V2)); (V3) += v_f32_shuffle_b((V3), m0_c1, 0, (V3));               \
} while (0)

    for (int j = start[1]; j < end[1]; ++j) {
        if (R == 1) {
            float128 a0 = {0}, a1 = {0};
            float128 sq0 = {0}, sq1 = {0};
            const int do_rrms1 = (j == 0) && !skip_rrms;
            int5 ix0 = {0, 0, 0, 0, 0}, ix1 = {128, 0, 0, 0, 0};
            int5 iw0 = {0, j, cur_li, 0, 0}, iw1 = {128, j, cur_li, 0, 0};
            int k = 0;
#pragma nounroll
            for (; k + 128 < K; k += 256) {
                const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, x_res); ix0[0] += 256;
                const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, x_res); ix1[0] += 256;
                const bfloat128 w0 = v_bf16_ld_tnsr_b(iw0, hc_fn_all); iw0[0] += 256;
                const bfloat128 w1 = v_bf16_ld_tnsr_b(iw1, hc_fn_all); iw1[0] += 256;
                a0 = v_bf16_mac_acc32_b(x0, w0, a0, (e_no_negation) << 1);
                a1 = v_bf16_mac_acc32_b(x1, w1, a1, (e_no_negation) << 1);
                if (do_rrms1) {
                    sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, (e_no_negation) << 1);
                }
            }
            if (k < K) {
                const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, x_res);
                const bfloat128 w0 = v_bf16_ld_tnsr_b(iw0, hc_fn_all);
                a0 = v_bf16_mac_acc32_b(x0, w0, a0, (e_no_negation) << 1);
                if (do_rrms1) sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
            }
            const float64 dot_v = dm_row_sum((a0.v1 + a1.v1) + (a0.v2 + a1.v2));
            v_f32_st_tnsr_partial((int5){j, 0, 0, 0, 0}, raw_mixes, dot_v, 0, 0);
            if (do_rrms1) {
                const float64 sq_v = dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2));
                v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, rrms_out, dm_rsqrt(sq_v * inv_k + norm_eps), 0, 0);
            }
        } else if (R == 6) {
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0};
            float128 sq = {0};
            const int do_rrms = (j < 6) && !skip_rrms;
            int5 iw = {0, j, cur_li, 0, 0};
            int5 ix0 = {0, 0, 0, 0, 0}, ix1 = {0, 1, 0, 0, 0}, ix2 = {0, 2, 0, 0, 0};
            int5 ix3 = {0, 3, 0, 0, 0}, ix4 = {0, 4, 0, 0, 0}, ix5 = {0, 5, 0, 0, 0};
            if (!do_rrms) {
#pragma nounroll
                for (int ti = 0; ti < NT; ++ti) {
                    const bfloat128 w = v_bf16_ld_tnsr_b(iw, hc_fn_all); iw[0] += 128;
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, x_res); ix0[0] += 128;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, x_res); ix1[0] += 128;
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, x_res); ix2[0] += 128;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, x_res); ix3[0] += 128;
                    const bfloat128 x4 = v_bf16_ld_tnsr_b(ix4, x_res); ix4[0] += 128;
                    const bfloat128 x5 = v_bf16_ld_tnsr_b(ix5, x_res); ix5[0] += 128;
                    a0 = v_bf16_mac_acc32_b(x0, w, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2, w, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3, w, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4, w, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5, w, a5, (e_no_negation) << 1);
                }
            } else {
                const bool is_j1 = (j == 1), is_j2 = (j == 2), is_j3 = (j == 3), is_j4 = (j == 4), is_j5 = (j == 5);
#pragma nounroll
                for (int ti = 0; ti < NT; ++ti) {
                    const bfloat128 w = v_bf16_ld_tnsr_b(iw, hc_fn_all); iw[0] += 128;
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, x_res); ix0[0] += 128;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, x_res); ix1[0] += 128;
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, x_res); ix2[0] += 128;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, x_res); ix3[0] += 128;
                    const bfloat128 x4 = v_bf16_ld_tnsr_b(ix4, x_res); ix4[0] += 128;
                    const bfloat128 x5 = v_bf16_ld_tnsr_b(ix5, x_res); ix5[0] += 128;
                    a0 = v_bf16_mac_acc32_b(x0, w, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2, w, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3, w, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4, w, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5, w, a5, (e_no_negation) << 1);
                    bfloat128 xr = x0;
                    xr = v_bf16_mov_b(x1, 0, xr, is_j1, 0);
                    xr = v_bf16_mov_b(x2, 0, xr, is_j2, 0);
                    xr = v_bf16_mov_b(x3, 0, xr, is_j3, 0);
                    xr = v_bf16_mov_b(x4, 0, xr, is_j4, 0);
                    xr = v_bf16_mov_b(x5, 0, xr, is_j5, 0);
                    sq = v_bf16_mac_acc32_b(xr, xr, sq, (e_no_negation) << 1);
                }
            }
            float64 r0 = a0.v1 + a0.v2, r1 = a1.v1 + a1.v2, r2 = a2.v1 + a2.v2, r3 = a3.v1 + a3.v2;
            HCPS_SUM4(r0, r1, r2, r3);
            v_f32_st_tnsr_partial((int5){j, 0, 0, 0, 0}, raw_mixes, r0, 0, 0);
            v_f32_st_tnsr_partial((int5){j, 1, 0, 0, 0}, raw_mixes, r1, 0, 0);
            v_f32_st_tnsr_partial((int5){j, 2, 0, 0, 0}, raw_mixes, r2, 0, 0);
            v_f32_st_tnsr_partial((int5){j, 3, 0, 0, 0}, raw_mixes, r3, 0, 0);
            float64 r4 = a4.v1 + a4.v2, r5 = a5.v1 + a5.v2, rs = sq.v1 + sq.v2, rz = 0.0f;
            HCPS_SUM4(r4, r5, rs, rz);
            v_f32_st_tnsr_partial((int5){j, 4, 0, 0, 0}, raw_mixes, r4, 0, 0);
            v_f32_st_tnsr_partial((int5){j, 5, 0, 0, 0}, raw_mixes, r5, 0, 0);
            if (do_rrms) {
                v_f32_st_tnsr_partial((int5){0, j, 0, 0, 0}, rrms_out, dm_rsqrt(rs * inv_k + norm_eps), 0, 0);
            }
        }
#ifndef HCPS_R_SMALL_ONLY
        else {
            int5 iw0 = {0, j, cur_li, 0, 0}, iw1 = {128, j, cur_li, 0, 0};
            int5 iw2 = {256, j, cur_li, 0, 0}, iw3 = {384, j, cur_li, 0, 0};
            int t = 0;
#pragma nounroll
            for (; t + 3 < NT; t += 4) {
                hcps_w_vlm[t + 0] = v_bf16_ld_tnsr_b(iw0, hc_fn_all); iw0[0] += 512;
                hcps_w_vlm[t + 1] = v_bf16_ld_tnsr_b(iw1, hc_fn_all); iw1[0] += 512;
                hcps_w_vlm[t + 2] = v_bf16_ld_tnsr_b(iw2, hc_fn_all); iw2[0] += 512;
                hcps_w_vlm[t + 3] = v_bf16_ld_tnsr_b(iw3, hc_fn_all); iw3[0] += 512;
            }
            for (; t < NT; ++t) {
                hcps_w_vlm[t] = v_bf16_ld_tnsr_b(iw0, hc_fn_all); iw0[0] += 128;
            }

            int r0_mod24 = 0;
            for (int r0 = 0; r0 < R; r0 += 4) {
                const int rn = (r0 + 4 <= R) ? 4 : (R - r0);
                const int r1 = (rn > 1) ? (r0 + 1) : r0;
                const int r2 = (rn > 2) ? (r0 + 2) : r0;
                const int r3 = (rn > 3) ? (r0 + 3) : r0;
                int dr_sq = -1;
                int m24 = r0_mod24;
                for (int dr = 0; dr < rn; ++dr) {
                    if (m24 == j) dr_sq = dr;
                    ++m24;
                    if (m24 == 24) m24 = 0;
                }
                r0_mod24 += 4;
                if (r0_mod24 >= 24) r0_mod24 -= 24;
                const int r_sq = (dr_sq >= 0) ? (r0 + dr_sq) : -1;
                const bool is_d1 = (dr_sq == 1), is_d2 = (dr_sq == 2), is_d3 = (dr_sq == 3);
                float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                float128 sq = {0};
                int5 ix0 = {0, r0, 0, 0, 0}, ix1 = {0, r1, 0, 0, 0};
                int5 ix2 = {0, r2, 0, 0, 0}, ix3 = {0, r3, 0, 0, 0};
                const int do_sq = (dr_sq >= 0);
#pragma nounroll
                for (int ti = 0; ti < NT; ++ti) {
                    const bfloat128 w = hcps_w_vlm[ti];
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, x_res); ix0[0] += 128;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, x_res); ix1[0] += 128;
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, x_res); ix2[0] += 128;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, x_res); ix3[0] += 128;
                    a0 = v_bf16_mac_acc32_b(x0, w, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2, w, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3, w, a3, (e_no_negation) << 1);
                    if (do_sq) {
                        bfloat128 xr = x0;
                        xr = v_bf16_mov_b(x1, 0, xr, is_d1, 0);
                        xr = v_bf16_mov_b(x2, 0, xr, is_d2, 0);
                        xr = v_bf16_mov_b(x3, 0, xr, is_d3, 0);
                        sq = v_bf16_mac_acc32_b(xr, xr, sq, (e_no_negation) << 1);
                    }
                }
                hcps_red_vlm[0] = a0.v1 + a0.v2;
                hcps_red_vlm[1] = a1.v1 + a1.v2;
                hcps_red_vlm[2] = a2.v1 + a2.v2;
                hcps_red_vlm[3] = a3.v1 + a3.v2;
#pragma nounroll
                for (int i = 0; i < rn; ++i) {
                    v_f32_st_tnsr_partial((int5){j, r0 + i, 0, 0, 0}, raw_mixes, dm_row_sum(hcps_red_vlm[i]), 0, 0);
                }
                if (do_sq) {
                    v_f32_st_tnsr_partial((int5){0, r_sq, 0, 0, 0}, rrms_out,
                                          dm_rsqrt(dm_row_sum(sq.v1 + sq.v2) * inv_k + norm_eps), 0, 0);
                }
            }
        }
#endif
    }
#undef HCPS_SUM4
#else
    (void)x_res; (void)hc_fn_all; (void)raw_mixes; (void)rrms_out;
    (void)hc_scale_all; (void)hc_base_all; (void)hc_pre; (void)hc_post; (void)hc_comb;
    (void)cur_li; (void)norm_eps; (void)hc_eps; (void)sinkhorn_iters; (void)end;
#endif
}
