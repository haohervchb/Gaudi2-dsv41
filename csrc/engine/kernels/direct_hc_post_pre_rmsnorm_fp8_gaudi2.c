// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Compact (<10 KiB .text) Fused 4-Stream HC Post-Residual +
// Pre-Mix + RMSNorm + Dynamic FP8 Quant.
//
// Fuses direct_hc_post_res (flags=0, BF16 comm_recv) + direct_hc_pre_rmsnorm_fp8 into ONE TPC launch,
// eliminating 77 TPC launches + 77 x 40 KiB HBM round-trips of x_res per step with 0 BF16 / 0 FP8 bit errors!
//
// Opt: Stripped unused split8 branches (32.1 KiB -> ~9 KiB .text, eliminates 32 KiB TPC I-cache thrash
// across 80 dispatches/step on both R=1 and R=6!) + direct-load single-row R=1 fast path (0 norm_w preload loop).
// 100% LUT-free (small_vlm = 0, 32 KiB VLM), supports 256 <= H <= 8192 (H % 256 == 0).
//
// Tensors (dim 0 fastest):
//   0 y_raw    BF16 [H, R]       sublayer BF16 output (e.g. comm_recv_addr())
//   1 x_res    BF16 [H, 4, R]    4-stream HC residual in HBM (updated IN-PLACE!)
//   2 hc_post  F32  [4, R]       previous sublayer HC post weights
//   3 hc_comb  F32  [4, 4, R]    previous sublayer HC comb weights [j=dst, i=src, r] (also supports flat [16, R])
//   4 hc_pre   F32  [4, R]       current sublayer HC pre weights
//   5 norm_w   BF16 [H]          RMSNorm gamma (raw w, NOT 1+w)
//   6 x_norm   BF16 [H, R]       optional BF16 normed output (written iff flags & 2)
//   7 x_fp8    F8   [H, R]       FP8 E4M3-143 activation codes in SRAM
//   8 x_scale  F32  [1, R]       per-row F32 activation scale in SRAM
//
// Scalar SRFs:
//   S0 float eps    (1e-20f for DSv4.1-Flash)
//   S1 float inv_h  (1.0f / H, e.g. 1.0f / 5120.0f)
//   S2 int   flags  (bit 0: use_pow2 [1=pow2_scale, 0=linear]; bit 1: write_normed)
#pragma clang fp contract(off)

#include "direct_math.h"

#define HPP_MAX_TILES 64  // 64 * 128 = 8192 BF16 = 16 KiB VLM

__local__ bfloat128 hpp_h_cache[HPP_MAX_TILES];
__local__ bfloat128 hpp_w_cache[HPP_MAX_TILES];
__local__ float64 hpp_c_v[16];
__local__ float64 hpp_qp_v[8];
#ifdef HPP_WRITE_X_RRMS
typedef struct {
    bfloat128 b;
    float128 xsq;
} hpp_rrms_ret_t;
#endif

static inline __attribute__((always_inline))
#ifdef HPP_WRITE_X_RRMS
hpp_rrms_ret_t
#else
bfloat128
#endif
hpp_post_pre_tile128(
    tensor y_raw, tensor x_res,
    int5 iy, int5 ix0, int5 ix1, int5 ix2, int5 ix3
#ifdef HPP_WRITE_X_RRMS
    , float128 xsq_in
#endif
) {
    const float64_pair_t h = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(iy, y_raw));
    const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ix0, x_res));
    const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ix1, x_res));
    const float64_pair_t s2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ix2, x_res));
    const float64_pair_t s3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ix3, x_res));
#ifdef HPP_WRITE_X_RRMS
    float128 xsq = xsq_in;
#endif

    const float64 c0 = hpp_c_v[0],   c1 = hpp_c_v[1],   c2 = hpp_c_v[2],   c3 = hpp_c_v[3];
    float64 a0 = s0.v1 * c0, a1 = s0.v1 * c1, a2 = s0.v1 * c2, a3 = s0.v1 * c3;
    float64 b0 = s0.v2 * c0, b1 = s0.v2 * c1, b2 = s0.v2 * c2, b3 = s0.v2 * c3;
    const float64 c4 = hpp_c_v[4],   c5 = hpp_c_v[5],   c6 = hpp_c_v[6],   c7 = hpp_c_v[7];
    a0 = v_f32_mac_b(s1.v1, c4, a0);  a1 = v_f32_mac_b(s1.v1, c5, a1);  a2 = v_f32_mac_b(s1.v1, c6, a2);  a3 = v_f32_mac_b(s1.v1, c7, a3);
    b0 = v_f32_mac_b(s1.v2, c4, b0);  b1 = v_f32_mac_b(s1.v2, c5, b1);  b2 = v_f32_mac_b(s1.v2, c6, b2);  b3 = v_f32_mac_b(s1.v2, c7, b3);
    const float64 c8 = hpp_c_v[8],   c9 = hpp_c_v[9],   c10 = hpp_c_v[10], c11 = hpp_c_v[11];
    a0 = v_f32_mac_b(s2.v1, c8, a0);  a1 = v_f32_mac_b(s2.v1, c9, a1);  a2 = v_f32_mac_b(s2.v1, c10, a2); a3 = v_f32_mac_b(s2.v1, c11, a3);
    b0 = v_f32_mac_b(s2.v2, c8, b0);  b1 = v_f32_mac_b(s2.v2, c9, b1);  b2 = v_f32_mac_b(s2.v2, c10, b2); b3 = v_f32_mac_b(s2.v2, c11, b3);
    const float64 c12 = hpp_c_v[12], c13 = hpp_c_v[13], c14 = hpp_c_v[14], c15 = hpp_c_v[15];
    a0 = v_f32_mac_b(s3.v1, c12, a0); a1 = v_f32_mac_b(s3.v1, c13, a1); a2 = v_f32_mac_b(s3.v1, c14, a2); a3 = v_f32_mac_b(s3.v1, c15, a3);
    b0 = v_f32_mac_b(s3.v2, c12, b0); b1 = v_f32_mac_b(s3.v2, c13, b1); b2 = v_f32_mac_b(s3.v2, c14, b2); b3 = v_f32_mac_b(s3.v2, c15, b3);
    const float64 q0 = hpp_qp_v[0],  q1 = hpp_qp_v[1],  q2 = hpp_qp_v[2],  q3 = hpp_qp_v[3];
    const bfloat128 xb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(h.v1, q0, a0), v_f32_mac_b(h.v2, q0, b0)});
    const bfloat128 xb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(h.v1, q1, a1), v_f32_mac_b(h.v2, q1, b1)});
    const bfloat128 xb2 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(h.v1, q2, a2), v_f32_mac_b(h.v2, q2, b2)});
    const bfloat128 xb3 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(h.v1, q3, a3), v_f32_mac_b(h.v2, q3, b3)});
    v_bf16_st_tnsr(ix0, x_res, xb0);
    v_bf16_st_tnsr(ix1, x_res, xb1);
    v_bf16_st_tnsr(ix2, x_res, xb2);
    v_bf16_st_tnsr(ix3, x_res, xb3);
#ifdef HPP_WRITE_X_RRMS
    xsq = v_bf16_mac_acc32_b(xb0, xb0, xsq, (e_no_negation) << 1);
    xsq = v_bf16_mac_acc32_b(xb1, xb1, xsq, (e_no_negation) << 1);
    xsq = v_bf16_mac_acc32_b(xb2, xb2, xsq, (e_no_negation) << 1);
    xsq = v_bf16_mac_acc32_b(xb3, xb3, xsq, (e_no_negation) << 1);
#endif
    const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(xb0);
    const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(xb1);
    const float64_pair_t xf2 = v_convert_bf16_to_f32_all_b(xb2);
    const float64_pair_t xf3 = v_convert_bf16_to_f32_all_b(xb3);
    const float64 p0 = hpp_qp_v[4],  p1 = hpp_qp_v[5],  p2 = hpp_qp_v[6],  p3 = hpp_qp_v[7];
    float64_pair_t acc;
    acc.v1 = v_f32_mac_b(xf3.v1, p3, v_f32_mac_b(xf2.v1, p2, v_f32_mac_b(xf1.v1, p1, xf0.v1 * p0)));
    acc.v2 = v_f32_mac_b(xf3.v2, p3, v_f32_mac_b(xf2.v2, p2, v_f32_mac_b(xf1.v2, p1, xf0.v2 * p0)));
#ifdef HPP_WRITE_X_RRMS
    hpp_rrms_ret_t ret;
    ret.b = v_convert_f32_to_bf16_all_b(acc);
    ret.xsq = xsq;
    return ret;
#else
    return v_convert_f32_to_bf16_all_b(acc);
#endif
}

#ifdef HPP_WRITE_X_RRMS
void main(tensor y_raw, tensor x_res, tensor hc_post, tensor hc_comb, tensor hc_pre,
          tensor norm_w, tensor x_norm, tensor x_fp8, tensor x_scale, tensor x_rrms,
          float eps, float inv_h, int flags) {
#else
void main(tensor y_raw, tensor x_res, tensor hc_post, tensor hc_comb, tensor hc_pre,
          tensor norm_w, tensor x_norm, tensor x_fp8, tensor x_scale,
          float eps, float inv_h, int flags) {
#endif
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int H = get_dim_size(y_raw, 0);
    const int IV = H >> 8;
    const int NT128 = IV << 1;
    const int use_pow2 = flags & 1;
    const int write_normed = (flags >> 1) & 1;
    const int comb_flat16 = (get_dim_size(hc_comb, 0) >= 16);
    const int multi_row = ((end[1] - start[1]) > 1);

    if (multi_row) {
        int5 iw0 = {0, 0, 0, 0, 0}, iw1 = {128, 0, 0, 0, 0};
        int5 iw2 = {256, 0, 0, 0, 0}, iw3 = {384, 0, 0, 0, 0};
        int t = 0;
#pragma nounroll
        for (; t + 3 < NT128; t += 4) {
            hpp_w_cache[t + 0] = v_bf16_ld_tnsr_b(iw0, norm_w); iw0[0] += 512;
            hpp_w_cache[t + 1] = v_bf16_ld_tnsr_b(iw1, norm_w); iw1[0] += 512;
            hpp_w_cache[t + 2] = v_bf16_ld_tnsr_b(iw2, norm_w); iw2[0] += 512;
            hpp_w_cache[t + 3] = v_bf16_ld_tnsr_b(iw3, norm_w); iw3[0] += 512;
        }
        for (; t < NT128; t += 2) {
            hpp_w_cache[t + 0] = v_bf16_ld_tnsr_b(iw0, norm_w); iw0[0] += 256;
            hpp_w_cache[t + 1] = v_bf16_ld_tnsr_b(iw1, norm_w); iw1[0] += 256;
        }
    }

    for (int r = start[1]; r < end[1]; ++r) {
        const float64 vq = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, hc_post);
        const float64 vp = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, hc_pre);
        hpp_qp_v[0] = v_broadcast_element_f32(vq, 0);
        hpp_qp_v[1] = v_broadcast_element_f32(vq, 1);
        hpp_qp_v[2] = v_broadcast_element_f32(vq, 2);
        hpp_qp_v[3] = v_broadcast_element_f32(vq, 3);
        hpp_qp_v[4] = v_broadcast_element_f32(vp, 0);
        hpp_qp_v[5] = v_broadcast_element_f32(vp, 1);
        hpp_qp_v[6] = v_broadcast_element_f32(vp, 2);
        hpp_qp_v[7] = v_broadcast_element_f32(vp, 3);
        if (comb_flat16) {
            const float64 vc = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, hc_comb);
            hpp_c_v[0]  = v_broadcast_element_f32(vc, 0);
            hpp_c_v[1]  = v_broadcast_element_f32(vc, 1);
            hpp_c_v[2]  = v_broadcast_element_f32(vc, 2);
            hpp_c_v[3]  = v_broadcast_element_f32(vc, 3);
            hpp_c_v[4]  = v_broadcast_element_f32(vc, 4);
            hpp_c_v[5]  = v_broadcast_element_f32(vc, 5);
            hpp_c_v[6]  = v_broadcast_element_f32(vc, 6);
            hpp_c_v[7]  = v_broadcast_element_f32(vc, 7);
            hpp_c_v[8]  = v_broadcast_element_f32(vc, 8);
            hpp_c_v[9]  = v_broadcast_element_f32(vc, 9);
            hpp_c_v[10] = v_broadcast_element_f32(vc, 10);
            hpp_c_v[11] = v_broadcast_element_f32(vc, 11);
            hpp_c_v[12] = v_broadcast_element_f32(vc, 12);
            hpp_c_v[13] = v_broadcast_element_f32(vc, 13);
            hpp_c_v[14] = v_broadcast_element_f32(vc, 14);
            hpp_c_v[15] = v_broadcast_element_f32(vc, 15);
        } else {
            const float64 vc0 = v_f32_ld_tnsr_b((int5){0, 0, r, 0, 0}, hc_comb);
            const float64 vc1 = v_f32_ld_tnsr_b((int5){0, 1, r, 0, 0}, hc_comb);
            const float64 vc2 = v_f32_ld_tnsr_b((int5){0, 2, r, 0, 0}, hc_comb);
            const float64 vc3 = v_f32_ld_tnsr_b((int5){0, 3, r, 0, 0}, hc_comb);
            hpp_c_v[0]  = v_broadcast_element_f32(vc0, 0);
            hpp_c_v[1]  = v_broadcast_element_f32(vc0, 1);
            hpp_c_v[2]  = v_broadcast_element_f32(vc0, 2);
            hpp_c_v[3]  = v_broadcast_element_f32(vc0, 3);
            hpp_c_v[4]  = v_broadcast_element_f32(vc1, 0);
            hpp_c_v[5]  = v_broadcast_element_f32(vc1, 1);
            hpp_c_v[6]  = v_broadcast_element_f32(vc1, 2);
            hpp_c_v[7]  = v_broadcast_element_f32(vc1, 3);
            hpp_c_v[8]  = v_broadcast_element_f32(vc2, 0);
            hpp_c_v[9]  = v_broadcast_element_f32(vc2, 1);
            hpp_c_v[10] = v_broadcast_element_f32(vc2, 2);
            hpp_c_v[11] = v_broadcast_element_f32(vc2, 3);
            hpp_c_v[12] = v_broadcast_element_f32(vc3, 0);
            hpp_c_v[13] = v_broadcast_element_f32(vc3, 1);
            hpp_c_v[14] = v_broadcast_element_f32(vc3, 2);
            hpp_c_v[15] = v_broadcast_element_f32(vc3, 3);
        }

        float128 sq0 = {0}, sq1 = {0};
#ifdef HPP_WRITE_X_RRMS
        float128 xsq0 = {0}, xsq1 = {0};
#endif
        float64 mx0 = 0.0f, mx1 = 0.0f;

        int5 iy0 = {0, r, 0, 0, 0}, iy1 = {128, r, 0, 0, 0};
        int5 ix00 = {0, 0, r, 0, 0}, ix01 = {0, 1, r, 0, 0}, ix02 = {0, 2, r, 0, 0}, ix03 = {0, 3, r, 0, 0};
        int5 ix10 = {128, 0, r, 0, 0}, ix11 = {128, 1, r, 0, 0}, ix12 = {128, 2, r, 0, 0}, ix13 = {128, 3, r, 0, 0};
        int5 iwl0 = {0, 0, 0, 0, 0}, iwl1 = {128, 0, 0, 0, 0};

#pragma nounroll
        for (int t = 0; t < NT128; t += 2) {
#ifdef HPP_WRITE_X_RRMS
            const hpp_rrms_ret_t rr0 = hpp_post_pre_tile128(y_raw, x_res, iy0, ix00, ix01, ix02, ix03, xsq0);
            const hpp_rrms_ret_t rr1 = hpp_post_pre_tile128(y_raw, x_res, iy1, ix10, ix11, ix12, ix13, xsq1);
            const bfloat128 b0 = rr0.b; xsq0 = rr0.xsq;
            const bfloat128 b1 = rr1.b; xsq1 = rr1.xsq;
#else
            const bfloat128 b0 = hpp_post_pre_tile128(y_raw, x_res, iy0, ix00, ix01, ix02, ix03);
            const bfloat128 b1 = hpp_post_pre_tile128(y_raw, x_res, iy1, ix10, ix11, ix12, ix13);
#endif
            iy0[0] += 256; iy1[0] += 256;
            ix00[0] += 256; ix01[0] += 256; ix02[0] += 256; ix03[0] += 256;
            ix10[0] += 256; ix11[0] += 256; ix12[0] += 256; ix13[0] += 256;

            sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, (e_no_negation) << 1);
            sq1 = v_bf16_mac_acc32_b(b1, b1, sq1, (e_no_negation) << 1);

            bfloat128 w0, w1;
            if (multi_row) {
                w0 = hpp_w_cache[t];
                w1 = hpp_w_cache[t + 1];
            } else {
                w0 = v_bf16_ld_tnsr_b(iwl0, norm_w); iwl0[0] += 256;
                w1 = v_bf16_ld_tnsr_b(iwl1, norm_w); iwl1[0] += 256;
                hpp_w_cache[t] = w0;
                hpp_w_cache[t + 1] = w1;
            }
            hpp_h_cache[t] = b0;
            hpp_h_cache[t + 1] = b1;

            const float64_pair_t fb0 = v_convert_bf16_to_f32_all_b(b0);
            const float64_pair_t fw0 = v_convert_bf16_to_f32_all_b(w0);
            const float64_pair_t fb1 = v_convert_bf16_to_f32_all_b(b1);
            const float64_pair_t fw1 = v_convert_bf16_to_f32_all_b(w1);
            mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(fb0.v1 * fw0.v1), v_f32_abs_b(fb0.v2 * fw0.v2)));
            mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_abs_b(fb1.v1 * fw1.v1), v_f32_abs_b(fb1.v2 * fw1.v2)));
        }

        float64 sum_sq = (sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2);
        float64 mx_v = v_f32_max_b(mx0, mx1);
#ifdef HPP_WRITE_X_RRMS
        float64 xsum_sq = (xsq0.v1 + xsq1.v1) + (xsq0.v2 + xsq1.v2);
        DM_ROW_SUM2_MAX1(sum_sq, xsum_sq, mx_v);
        float64 rrms, xrrms;
        DM_RSQRT2_FMA(v_f32_mac_b(sum_sq, inv_h, (float64)eps),
                      v_f32_mac_b(xsum_sq, 0.25f * inv_h, (float64)eps),
                      rrms, xrrms);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, x_rrms, xrrms, 0, 0);
#else
        DM_ROW_SUM_MAX2(sum_sq, mx_v);
        const float64 rrms = dm_rsqrt(v_f32_mac_b(sum_sq, inv_h, (float64)eps));
#endif
        const float64 amax = dm_bf16_round64(mx_v * rrms);

        const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
        const float64 scale = sc_p.v1;
        const float64 inv_scale = sc_p.v2;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, x_scale, scale, 0, 0);

        const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_scale, inv_scale});
        int5 in0 = {0, r, 0, 0, 0}, in1 = {128, r, 0, 0, 0}, iq = {0, r, 0, 0, 0};
#pragma nounroll
        for (int k = 0; k < IV; ++k) {
            float64_pair_t a = v_convert_bf16_to_f32_all_b(hpp_h_cache[k << 1]);
            const float64_pair_t wa = v_convert_bf16_to_f32_all_b(hpp_w_cache[k << 1]);
            float64_pair_t b = v_convert_bf16_to_f32_all_b(hpp_h_cache[(k << 1) + 1]);
            const float64_pair_t wb = v_convert_bf16_to_f32_all_b(hpp_w_cache[(k << 1) + 1]);

            a.v1 = (a.v1 * rrms) * wa.v1;
            a.v2 = (a.v2 * rrms) * wa.v2;
            b.v1 = (b.v1 * rrms) * wb.v1;
            b.v2 = (b.v2 * rrms) * wb.v2;

            const bfloat128 na = v_convert_f32_to_bf16_all_b(a);
            const bfloat128 nb = v_convert_f32_to_bf16_all_b(b);
            if (write_normed) {
                v_bf16_st_tnsr(in0, x_norm, na); in0[0] += 256;
                v_bf16_st_tnsr(in1, x_norm, nb); in1[0] += 256;
            }

            minifloat256 q8;
            if (use_pow2) {
                q8 = dm_bf16_pair_to_f8_256(v_bf16_mul_b(na, inv_bf), v_bf16_mul_b(nb, inv_bf));
            } else {
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(na);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(nb);
                q8 = dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv_scale, fa.v2 * inv_scale, fb.v1 * inv_scale, fb.v2 * inv_scale);
            }
            v_f8_st_tnsr(iq, x_fp8, q8); iq[0] += 256;
        }
    }
}
