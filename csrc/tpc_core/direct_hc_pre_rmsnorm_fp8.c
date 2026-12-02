// Direct-SCAL Standalone TPC-C Kernel: 4-Stream Hyper-Connection Pre-Mix + RMSNorm + Dynamic FP8 Quant.
//
// Exact DeepSeek-V4.1-Flash math (verified against metal_hc_rmsnorm_quant.c, pf_hc_pre.c, engine_snap/model.py):
//   1. h[r, d]      = bf16(((pre[r,0]*x[r,0,d] + pre[r,1]*x[r,1,d]) + pre[r,2]*x[r,2,d]) + pre[r,3]*x[r,3,d])
//   2. rrms[r]      = rsqrt(mean_d(h[r, d]^2) + eps)       (eps = 1e-20f for DSv4.1-Flash)
//   3. normed[r, d] = bf16(fp32(h[r, d]) * rrms[r] * fp32(weight[d]))
//   4. scale[r]     = pow2_scale(amax(|normed[r, :]|)) [use_pow2=1] OR max(amax, 1e-12)/240 [use_pow2=0]
//   5. xq[r, d]     = fp8_e4m3_143(clamp(fp32(normed[r, d]) * inv_scale[r], -240, 240))
//
// Zero-shuffle interleaved v_convert_bf16_to_f32_all_b + VLM cache (supports 256 <= D <= 8192, D % 256 == 0).
// Tensors (dim 0 fastest):
//   0 x       BF16 [D, 4, R]  4-stream HC residual in SRAM/HBM
//   1 pre     F32  [4, R]     HC pre-mix weights
//   2 weight  BF16 [D]        RMSNorm gamma (raw w, NOT 1+w)
//   3 normed  BF16 [D, R]     BF16 normed output (written iff flags & 2)
//   4 xq      F8   [D, R]     FP8 E4M3-143 activation codes in SRAM
//   5 sx      F32  [1, R]     per-row F32 activation scale in SRAM
// Scalar SRFs:
//   S0 float eps    (1e-20f for DSv4.1-Flash)
//   S1 float inv_d  (1.0f / D, e.g. 1.0f / 5120.0f)
//   S2 int   flags  (bit 0: use_pow2 [1=pow2_scale, 0=amax/240]; bit 1: write_normed)
// Index space: dim 1 = row [0..R) -> DirectPlan::add_tpc(isa, tensors, srfs, R, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define HC_PRE_MAX_TILES 64  // 64 * 128 = 8192 BF16 elems = 16 KiB VLM

__local__ bfloat128 hc_h_cache[HC_PRE_MAX_TILES];
__local__ bfloat128 hc_w_cache[HC_PRE_MAX_TILES];

void main(tensor x, tensor pre, tensor weight, tensor normed, tensor xq, tensor sx,
          float eps, float inv_d, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(x, 0);
    const int IV = D >> 8;       // number of 256-elem chunks
    const int NT128 = IV << 1;   // number of 128-elem bfloat128 tiles
    const int use_pow2 = flags & 1;
    const int write_normed = (flags >> 1) & 1;

    if (start[1] >= end[1]) return;

    // Preload RMSNorm gamma weight once per TPC core (eliminates up to 21x redundant HBM reads!)
#pragma nounroll
    for (int t = 0; t < NT128; t += 2) {
        const int c0 = t << 7;
        hc_w_cache[t] = v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, weight);
        hc_w_cache[t + 1] = v_bf16_ld_tnsr_b((int5){c0 + 128, 0, 0, 0, 0}, weight);
    }

    for (int r = start[1]; r < end[1]; ++r) {
        const float p0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, pre));
        const float p1 = s_f32_ld_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, pre));
        const float p2 = s_f32_ld_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, pre));
        const float p3 = s_f32_ld_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, pre));

        float128 sq0 = {0}, sq1 = {0};
        float64 mx0 = 0.0f, mx1 = 0.0f;

#pragma nounroll
        for (int t = 0; t < NT128; t += 2) {
            const int c0 = t << 7;
            const int c1 = c0 + 128;

            const float64_pair_t a00 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 0, r, 0, 0}, x));
            const float64_pair_t a01 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 1, r, 0, 0}, x));
            const float64_pair_t a02 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 2, r, 0, 0}, x));
            const float64_pair_t a03 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, 3, r, 0, 0}, x));
            float64_pair_t f0;
            f0.v1 = v_f32_mac_b(a03.v1, p3, v_f32_mac_b(a02.v1, p2, v_f32_mac_b(a01.v1, p1, a00.v1 * p0)));
            f0.v2 = v_f32_mac_b(a03.v2, p3, v_f32_mac_b(a02.v2, p2, v_f32_mac_b(a01.v2, p1, a00.v2 * p0)));
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(f0);

            const float64_pair_t a10 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, 0, r, 0, 0}, x));
            const float64_pair_t a11 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, 1, r, 0, 0}, x));
            const float64_pair_t a12 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, 2, r, 0, 0}, x));
            const float64_pair_t a13 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, 3, r, 0, 0}, x));
            float64_pair_t f1;
            f1.v1 = v_f32_mac_b(a13.v1, p3, v_f32_mac_b(a12.v1, p2, v_f32_mac_b(a11.v1, p1, a10.v1 * p0)));
            f1.v2 = v_f32_mac_b(a13.v2, p3, v_f32_mac_b(a12.v2, p2, v_f32_mac_b(a11.v2, p1, a10.v2 * p0)));
            const bfloat128 b1 = v_convert_f32_to_bf16_all_b(f1);

            sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, (e_no_negation) << 1);
            sq1 = v_bf16_mac_acc32_b(b1, b1, sq1, (e_no_negation) << 1);

            const bfloat128 w0 = hc_w_cache[t];
            const bfloat128 w1 = hc_w_cache[t + 1];
            hc_h_cache[t] = b0;
            hc_h_cache[t + 1] = b1;

            const float64_pair_t fb0 = v_convert_bf16_to_f32_all_b(b0);
            const float64_pair_t fw0 = v_convert_bf16_to_f32_all_b(w0);
            const float64_pair_t fb1 = v_convert_bf16_to_f32_all_b(b1);
            const float64_pair_t fw1 = v_convert_bf16_to_f32_all_b(w1);
            mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(fb0.v1 * fw0.v1), v_f32_abs_b(fb0.v2 * fw0.v2)));
            mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_abs_b(fb1.v1 * fw1.v1), v_f32_abs_b(fb1.v2 * fw1.v2)));
        }

        const float64 sum_sq = dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2));
        const float64 rrms = dm_rsqrt(sum_sq * inv_d + eps);
        const float64 amax = dm_bf16_round64(dm_row_max(v_f32_max_b(mx0, mx1)) * rrms);

        const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
        const float64 scale = sc_p.v1;
        const float64 inv_scale = sc_p.v2;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, sx, scale, 0, 0);

#pragma nounroll
        for (int k = 0; k < IV; ++k) {
            const int c0 = k << 8;
            float64_pair_t a = v_convert_bf16_to_f32_all_b(hc_h_cache[k << 1]);
            const float64_pair_t wa = v_convert_bf16_to_f32_all_b(hc_w_cache[k << 1]);
            float64_pair_t b = v_convert_bf16_to_f32_all_b(hc_h_cache[(k << 1) + 1]);
            const float64_pair_t wb = v_convert_bf16_to_f32_all_b(hc_w_cache[(k << 1) + 1]);

            a.v1 = (a.v1 * rrms) * wa.v1;
            a.v2 = (a.v2 * rrms) * wa.v2;
            b.v1 = (b.v1 * rrms) * wb.v1;
            b.v2 = (b.v2 * rrms) * wb.v2;

            const bfloat128 na = v_convert_f32_to_bf16_all_b(a);
            const bfloat128 nb = v_convert_f32_to_bf16_all_b(b);
            if (write_normed) {
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, normed, na);
                v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, normed, nb);
            }

            const float64_pair_t fa = v_convert_bf16_to_f32_all_b(na);
            const float64_pair_t fb = v_convert_bf16_to_f32_all_b(nb);
            const minifloat256 q = dm_f32_interleaved_to_f8_256(
                fa.v1 * inv_scale, fa.v2 * inv_scale, fb.v1 * inv_scale, fb.v2 * inv_scale);
            v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, xq, q);
        }
    }
}
