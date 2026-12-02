// VLM-Resident 1-Pass (mHC-Collapse / Residual-Add) + RMSNorm + Pow2-Scale FP8 Quant for Gaudi2 (`libmetal_tpc.so`).
//
// Inspired by `flashinfer_gaudi/kernels/add_rmsnorm_quant_bf16_gaudi2.c` + exact 4-op bit-level `pow2_scale` (ZERO LUT/div):
//   - `-DNQ_KIND=0` (`custom_metal_rmsnorm_quant_bf16_gaudi2`):
//       `x bf16 [D, R], weight bf16 [D]` -> `normed bf16 [D, R], xq f8_143 [D, R], sx f32 [1, R]`
//   - `-DNQ_KIND=1` (`custom_metal_hc_pre_rmsnorm_quant_bf16_gaudi2`):
//       Fuses **8 TPC nodes** (`hc_pre [4-stream collapse] + RMSNorm + abs + amax + pow2_scale + mul + cast_fp8`) into **1 TPC node**!
//       `x bf16 [D, 4, R], pre f32 [4, R], weight bf16 [D]` -> `normed bf16 [D, R], xq f8_143 [D, R], sx f32 [1, R]`
//   - `-DNQ_KIND=2` (`custom_metal_add_rmsnorm_quant_bf16_gaudi2`):
//       `x bf16 [D, R], residual bf16 [D, R], weight bf16 [D]` -> `res_out bf16 [D, R], normed bf16 [D, R], xq f8_143 [D, R], sx f32 [1, R]`
//
// Supports any `D` with `256 <= D <= 8192` and `D % 256 == 0` (covers DSv4.1 `D = 512, 1280, 5120`!).
#pragma clang fp contract(off)

#ifndef NQ_KIND
#define NQ_KIND 0
#endif

#define NQ_MAX_TILES 64  // 64 * 128 = 8192 BF16 elements = 16 KiB VLM

__local__ bfloat128 nq_cache[NQ_MAX_TILES];
__local__ bfloat128 nq_wcache[NQ_MAX_TILES];

static inline float64 nq_rsqrt(float64 value) {
    float64 est = as_float64((int64)0x5f375a86 - (as_int64(value) >> 1));
    const float64 half_in = value * 0.5f;
    est = est * (1.5f - half_in * est * est);
    est = est * (1.5f - half_in * est * est);
    est = est * (1.5f - half_in * est * est);
    const float64 sq = est * est;
    const float64 sq_err = v_f32_mac_b(est, est, -sq);
    float64 corr = v_f32_mac_b(-value, sq, 1.0f);
    corr = v_f32_mac_b(-value, sq_err, corr);
    est = v_f32_mac_b(est * 0.5f, corr, est);
    return v_f32_sel_eq_f32_b(value, as_float64((int64)0x7f800000), 0.0f, est);
}

static inline float64 nq_row_sum(float64 v, const uchar256 p4, const uchar256 p2, const uchar256 p1) {
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_group_b(v, 0xffffffff, 63, 0);
    v += v_f32_shuffle_b(v, p4, 0, v);
    v += v_f32_shuffle_b(v, p2, 0, v);
    v += v_f32_shuffle_b(v, p1, 0, v);
    return v;
}

static inline float64 nq_row_max(float64 v, const uchar256 p4, const uchar256 p2, const uchar256 p1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), v));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, p4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, p2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, p1, 0, v));
    return v;
}

#if NQ_KIND == 0
void main(tensor x, tensor weight, tensor normed, tensor xq, tensor sx, int r_per_pt, float eps, float inv_d) {
    const int D = get_dim_size(x, 0);
    const int R = get_dim_size(x, 1);
#elif NQ_KIND == 1
void main(tensor x, tensor pre, tensor weight, tensor normed, tensor xq, tensor sx, int r_per_pt, float eps, float inv_d) {
    const int D = get_dim_size(x, 0);
    const int R = get_dim_size(x, 2);
#elif NQ_KIND == 2
void main(tensor x, tensor residual, tensor weight, tensor res_out, tensor normed, tensor xq, tensor sx, int r_per_pt, float eps, float inv_d) {
    const int D = get_dim_size(x, 0);
    const int R = get_dim_size(x, 1);
#endif
    const int5 beg = get_index_space_offset();
    const int5 end = beg + get_index_space_size();
    int r0 = beg[0] * r_per_pt;
    int r1 = end[0] * r_per_pt;
    if (r0 >= R) return;
    if (r1 > R) r1 = R;

    const int IV = D >> 8;       // number of 256-elem chunks
    const int NT128 = IV << 1;   // number of 128-elem tiles
    const int sentinel = -(R | 1);

    for (int r = r0; r < r1; ++r) {
#if NQ_KIND == 1
        const float p0_s = s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, pre));
        const float p1_s = s_f32_ld_g(gen_addr((int5){1, r, 0, 0, 0}, pre));
        const float p2_s = s_f32_ld_g(gen_addr((int5){2, r, 0, 0, 0}, pre));
        const float p3_s = s_f32_ld_g(gen_addr((int5){3, r, 0, 0, 0}, pre));
#endif
        float128 sq0 = {0}, sq1 = {0};
        float64 mx0 = 0.0f, mx1 = 0.0f;

#pragma nounroll
        for (int t = 0; t < NT128; t += 2) {
            const int c0 = t << 7;
            const int c1 = c0 + 128;

#if NQ_KIND == 0
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x);
#elif NQ_KIND == 1
            // Exact FP32 mHC collapse matching `hc_pre`: sum_{k=0..3} x[k] * pre[k], rounded once to BF16
            const float128 a00 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, 0, r, 0, 0}, x), SW_LINEAR);
            const float128 a01 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, 1, r, 0, 0}, x), SW_LINEAR);
            const float128 a02 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, 2, r, 0, 0}, x), SW_LINEAR);
            const float128 a03 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, 3, r, 0, 0}, x), SW_LINEAR);
            float128 f0;
            f0.v1 = v_f32_mac_b(a03.v1, p3_s, v_f32_mac_b(a02.v1, p2_s, v_f32_mac_b(a01.v1, p1_s, a00.v1 * p0_s, 0), 0), 0);
            f0.v2 = v_f32_mac_b(a03.v2, p3_s, v_f32_mac_b(a02.v2, p2_s, v_f32_mac_b(a01.v2, p1_s, a00.v2 * p0_s, 0), 0), 0);
            const bfloat128 b0 = convert_float128_to_bfloat128(f0, SW_RHNE | SW_LINEAR);

            const float128 a10 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, 0, r, 0, 0}, x), SW_LINEAR);
            const float128 a11 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, 1, r, 0, 0}, x), SW_LINEAR);
            const float128 a12 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, 2, r, 0, 0}, x), SW_LINEAR);
            const float128 a13 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, 3, r, 0, 0}, x), SW_LINEAR);
            float128 f1;
            f1.v1 = v_f32_mac_b(a13.v1, p3_s, v_f32_mac_b(a12.v1, p2_s, v_f32_mac_b(a11.v1, p1_s, a10.v1 * p0_s, 0), 0), 0);
            f1.v2 = v_f32_mac_b(a13.v2, p3_s, v_f32_mac_b(a12.v2, p2_s, v_f32_mac_b(a11.v2, p1_s, a10.v2 * p0_s, 0), 0), 0);
            const bfloat128 b1 = convert_float128_to_bfloat128(f1, SW_RHNE | SW_LINEAR);
#elif NQ_KIND == 2
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x) + v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, residual);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x) + v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, residual);
            v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, res_out, b0);
            v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, res_out, b1);
#endif
            sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, (e_no_negation) << 1);
            sq1 = v_bf16_mac_acc32_b(b1, b1, sq1, (e_no_negation) << 1);
            const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, weight);
            const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, weight);
            nq_cache[t] = b0;
            nq_cache[t + 1] = b1;
            nq_wcache[t] = w0;
            nq_wcache[t + 1] = w1;
            // Exact FP32 product `x.float() * weight.float()` for monotone amax (matches model.RMSNorm exactly!)
            const float128 fb0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
            const float128 fw0 = convert_bfloat128_to_float128(w0, SW_LINEAR);
            const float128 fb1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
            const float128 fw1 = convert_bfloat128_to_float128(w1, SW_LINEAR);
            mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(fb0.v1 * fw0.v1), v_f32_abs_b(fb0.v2 * fw0.v2)));
            mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_abs_b(fb1.v1 * fw1.v1), v_f32_abs_b(fb1.v2 * fw1.v2)));
        }

        const unsigned char zs = (unsigned char)(r == sentinel ? 0xff : 0);
        const uchar256 lane8 = ((V_LANE_ID_8 | zs) >> 2) & 7;
        const uchar256 p4 = 0x80 | (lane8 ^ 4);
        const uchar256 p2 = 0x80 | (lane8 ^ 2);
        const uchar256 p1 = 0x80 | (lane8 ^ 1);

        const float64 sum_sq = nq_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2), p4, p2, p1);
        const float64 rrms = nq_rsqrt(sum_sq * inv_d + eps);

        // Monotonicity: max(|bf16(x * rrms * w)|) == bf16(max(|x * w|) * rrms) -> exact pow2_scale with ZERO extra pass!
        const float64 amax_raw = nq_row_max(v_f32_max_b(mx0, mx1), p4, p2, p1) * rrms;
        const float128 am_p = {amax_raw, amax_raw};
        const float64 amax = convert_bfloat128_to_float128(convert_float128_to_bfloat128(am_p, SW_RHNE | SW_LINEAR), SW_LINEAR).v1;

        // Exact 4-op bit-level pow2_scale matching `dense_fp8.pow2_scale`
        const float64 tf = v_f32_max_b(
            v_f32_min_b(amax * as_float64((int64)0x3b888889), as_float64((int64)0x7b800000)),
            as_float64((int64)0x03800000));
        const int64 ti = as_int64(tf);
        const int64 carry = v_i32_sel_eq_i32_b(ti & (int64)0x7FFFFF, (int64)0, (int64)0, (int64)1);
        const int64 e = (ti >> 23) + carry;
        const float64 s = as_float64(e << 23);
        const float64 inv = as_float64(((int64)254 - e) << 23);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, sx, s, 0, 0);

#pragma nounroll
        for (int k = 0; k < IV; ++k) {
            const int c0 = k << 8;
            float128 a = convert_bfloat128_to_float128(nq_cache[k << 1], SW_LINEAR);
            float128 wa = convert_bfloat128_to_float128(nq_wcache[k << 1], SW_LINEAR);
            float128 b = convert_bfloat128_to_float128(nq_cache[(k << 1) + 1], SW_LINEAR);
            float128 wb = convert_bfloat128_to_float128(nq_wcache[(k << 1) + 1], SW_LINEAR);
            a.v1 = (a.v1 * rrms) * wa.v1;
            a.v2 = (a.v2 * rrms) * wa.v2;
            b.v1 = (b.v1 * rrms) * wb.v1;
            b.v2 = (b.v2 * rrms) * wb.v2;
            const bfloat128 na = convert_float128_to_bfloat128(a, SW_RHNE | SW_LINEAR);
            const bfloat128 nb = convert_float128_to_bfloat128(b, SW_RHNE | SW_LINEAR);
            v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, normed, na);
            v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, normed, nb);

            // Quantize exact BF16 normed value (matches `dense_fp8.quant_act(normed)` bit-for-bit!)
            const float128 fa = convert_bfloat128_to_float128(na, SW_LINEAR);
            const float128 fb = convert_bfloat128_to_float128(nb, SW_LINEAR);
            float256 sc;
            sc.v1 = v_f32_max_b(v_f32_min_b(fa.v1 * inv, 240.0f), -240.0f);
            sc.v2 = v_f32_max_b(v_f32_min_b(fa.v2 * inv, 240.0f), -240.0f);
            sc.v3 = v_f32_max_b(v_f32_min_b(fb.v1 * inv, 240.0f), -240.0f);
            sc.v4 = v_f32_max_b(v_f32_min_b(fb.v2 * inv, 240.0f), -240.0f);
            const minifloat256 q = v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP);
            v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, xq, q);
        }
    }
}
