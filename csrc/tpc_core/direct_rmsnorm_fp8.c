// Direct-SCAL Standalone TPC-C Kernel: Standard RMSNorm + Dynamic Per-Row FP8 E4M3-143 Quant.
//
// Covers Q_a norm (D=1280 for DSv4.1-Flash, or D=1536), KV_a norm (D=512), Index K norm (D=128),
// and final LM-head norm (D=5120). Supports ANY 128 <= D <= 8192 with D % 128 == 0!
//
// Exact DeepSeek-V4.1-Flash math (matches metal_hc_rmsnorm_quant.c NQ_KIND=0 & engine_snap/model.py:RMSNorm):
//   rrms[r]      = rsqrt(mean_d(x[r, d]^2) + eps)           (eps = 1e-20f)
//   normed[r, d] = bf16(fp32(x[r, d]) * rrms[r] * fp32(weight[d]))
//   scale[r]     = pow2_scale(amax) [use_pow2=1] OR max(amax, 1e-12)/240 [use_pow2=0]
//   xq[r, d]     = fp8_e4m3_143(clamp(fp32(normed[r, d]) * inv_scale[r], -240, 240))
//
// Tensors (dim 0 fastest):
//   0 x       BF16 [D, R]   input activation in SRAM/HBM (128 <= D <= 8192, D % 128 == 0)
//   1 weight  BF16 [D]      RMSNorm gamma (raw w, NOT 1+w)
//   2 normed  BF16 [D, R]   optional BF16 normed output (written iff flags & 2)
//   3 xq      F8   [D, R]   FP8 E4M3-143 quantized output (written iff (flags & 4) == 0)
//   4 sx      F32  [1, R]   per-row F32 activation scale (written iff (flags & 4) == 0)
// Scalar SRFs:
//   S0 float eps    (1e-20f for DSv4.1-Flash)
//   S1 float inv_d  (1.0f / D)
//   S2 int   flags  (bit 0: use_pow2 [1=pow2_scale, 0=amax/240]; bit 1: write_normed; bit 2: skip_fp8_quant)
// Index space: dim 1 = row [0..R) -> DirectPlan::add_tpc(isa, tensors, srfs, R, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define RN_MAX_TILES 64  // 64 * 128 = 8192 BF16 elems = 16 KiB VLM

__local__ bfloat128 rn_x_cache[RN_MAX_TILES];
__local__ bfloat128 rn_w_cache[RN_MAX_TILES];

void main(tensor x, tensor weight, tensor normed, tensor xq, tensor sx,
          float eps, float inv_d, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(x, 0);
    const int NT128 = D >> 7;
    const int IV = NT128 >> 1;
    const int odd_tail = NT128 & 1;
    const int use_pow2 = flags & 1;
    const int write_normed = (flags >> 1) & 1;
    const int do_quant = ((flags >> 2) & 1) == 0;

    if (start[1] >= end[1]) return;

    // Preload RMSNorm gamma weight once per TPC core (eliminates up to 21x redundant HBM reads!)
#pragma nounroll
    for (int k = 0; k < IV; ++k) {
        const int t = k << 1;
        const int c0 = t << 7;
        rn_w_cache[t] = v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, weight);
        rn_w_cache[t + 1] = v_bf16_ld_tnsr_b((int5){c0 + 128, 0, 0, 0, 0}, weight);
    }
    if (odd_tail) {
        const int t = IV << 1;
        rn_w_cache[t] = v_bf16_ld_tnsr_b((int5){t << 7, 0, 0, 0, 0}, weight);
    }

    for (int r = start[1]; r < end[1]; ++r) {
        float128 sq0 = {0}, sq1 = {0};
        float64 mx0 = 0.0f, mx1 = 0.0f;

#pragma nounroll
        for (int k = 0; k < IV; ++k) {
            const int t = k << 1;
            const int c0 = t << 7;
            const int c1 = c0 + 128;
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x);
            const bfloat128 w0 = rn_w_cache[t];
            const bfloat128 w1 = rn_w_cache[t + 1];

            sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, (e_no_negation) << 1);
            sq1 = v_bf16_mac_acc32_b(b1, b1, sq1, (e_no_negation) << 1);
            rn_x_cache[t] = b0;
            rn_x_cache[t + 1] = b1;

            if (do_quant) {
                const float64_pair_t fb0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t fw0 = v_convert_bf16_to_f32_all_b(w0);
                const float64_pair_t fb1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t fw1 = v_convert_bf16_to_f32_all_b(w1);
                mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(fb0.v1 * fw0.v1), v_f32_abs_b(fb0.v2 * fw0.v2)));
                mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_abs_b(fb1.v1 * fw1.v1), v_f32_abs_b(fb1.v2 * fw1.v2)));
            }
        }
        if (odd_tail) {
            const int t = IV << 1;
            const int c0 = t << 7;
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x);
            const bfloat128 w0 = rn_w_cache[t];
            sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, (e_no_negation) << 1);
            rn_x_cache[t] = b0;
            if (do_quant) {
                const float64_pair_t fb0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t fw0 = v_convert_bf16_to_f32_all_b(w0);
                mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(fb0.v1 * fw0.v1), v_f32_abs_b(fb0.v2 * fw0.v2)));
            }
        }

        const float64 sum_sq = dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2));
        const float64 rrms = dm_rsqrt(sum_sq * inv_d + eps);

        float64 inv_scale = 1.0f;
        if (do_quant) {
            const float64 amax = dm_bf16_round64(dm_row_max(v_f32_max_b(mx0, mx1)) * rrms);
            const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
            const float64 scale = sc_p.v1;
            inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, sx, scale, 0, 0);
        }

#pragma nounroll
        for (int k = 0; k < IV; ++k) {
            const int c0 = k << 8;
            float64_pair_t a = v_convert_bf16_to_f32_all_b(rn_x_cache[k << 1]);
            const float64_pair_t wa = v_convert_bf16_to_f32_all_b(rn_w_cache[k << 1]);
            float64_pair_t b = v_convert_bf16_to_f32_all_b(rn_x_cache[(k << 1) + 1]);
            const float64_pair_t wb = v_convert_bf16_to_f32_all_b(rn_w_cache[(k << 1) + 1]);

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
            if (do_quant) {
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(na);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(nb);
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, xq, dm_f32_interleaved_to_f8_256(
                    fa.v1 * inv_scale, fa.v2 * inv_scale, fb.v1 * inv_scale, fb.v2 * inv_scale));
            }
        }
        if (odd_tail) {
            const int t = IV << 1;
            const int c0 = t << 7;
            float64_pair_t a = v_convert_bf16_to_f32_all_b(rn_x_cache[t]);
            const float64_pair_t wa = v_convert_bf16_to_f32_all_b(rn_w_cache[t]);
            a.v1 = (a.v1 * rrms) * wa.v1;
            a.v2 = (a.v2 * rrms) * wa.v2;
            const bfloat128 na = v_convert_f32_to_bf16_all_b(a);
            if (write_normed) {
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, normed, na);
            }
            if (do_quant) {
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(na);
                v_f8_st_tnsr_partial((int5){c0, r, 0, 0, 0}, xq,
                                     dm_f32_interleaved_to_f8_lo128(fa.v1 * inv_scale, fa.v2 * inv_scale), 127, 0);
            }
        }
    }
}
