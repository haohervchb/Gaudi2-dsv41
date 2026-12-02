// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Gaudi2 SRAM Kernel: Fused Dequant + SwiGLU(+limit) + Per-Row FP8 Quant for Shared Experts (shared_w13 -> shared_w2).
//
// Features:
//   - Pre-interleaved F32 weight scales [even 64, odd 64] per 128-col chunk matching v_convert_bf16_to_f32_all_b (zero shuffle stalls!).
//   - Supports TP4 (I=576 = 4*128 + 64), TP2 (I=1152 = 9*128), TP1/MoE (I=2304 = 18*128), up to I=4096.
//   - Trailing 64-col half-chunk (when I % 128 == 64, e.g. I=576) uses linear SW_LINEAR loads matching DirectRuntime::interleave_f32_scales().
//   - 100% LUT-free F32 SiLU + exact bit-level pow2_scale (matching dense_fp8.quant_act) + Gaudi2-safe E4M3 clipping (<= 240.0).
//
// Tensors (dim 0 fastest, matching DirectTpcTensor):
//   0 gu     BF16 [2*I, R]  raw MME output of shared_w13 ([gate | up]) in SRAM
//   1 sa     F32  [1, R]    input activation per-row scale in SRAM
//   2 swb_g  F32  [I]       pre-interleaved gate weight scales ([even 64, odd 64] per 128 cols; linear tail 64)
//   3 swb_u  F32  [I]       pre-interleaved up weight scales   ([even 64, odd 64] per 128 cols; linear tail 64)
//   4 output F8   [I, R]    quantized FP8 E4M3 codes in SRAM (ready for shared_w2 MME)
//   5 scales F32  [1, R]    output per-row FP8 scale in SRAM
// Scalar params (SRF 0..1):
//   0 limit    float        swiglu_limit (10.0f for DeepSeek-V4.1-Flash; <= 0.0f disables clamp)
//   1 use_pow2 int          1 = exact dense_fp8 pow2_scale, 0 = (amax + 1e-8) / 240.0
// Index space: dim 1 = row [0..R) (DirectPlan::add_tpc).
#pragma clang fp contract(off)

#define DQ_SMQ_MAX_TILES128 32  // 32 * 128 = 4096 elements (8 KiB VLM)

__local__ bfloat128 dq_act[DQ_SMQ_MAX_TILES128];

static inline float64 dq_rcp_no_lut(float64 v) {
    float64 e = as_float64((int64)0x7ef311c3 - as_int64(v));
    e = e * (2.0f - v * e);
    e = e * (2.0f - v * e);
    e = e * (2.0f - v * e);
    return v_f32_sel_eq_f32_b(v, as_float64((int64)0x7f800000), 0.0f, e);
}

static inline float64 dq_row_max(float64 value) {
    value = v_f32_max_b(value, v_f32_mov_dual_group_all_b(value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    value = v_f32_max_b(value, v_f32_mov_dual_group_all_b(value, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    value = v_f32_max_b(value, v_f32_mov_group_b(value, 0xffffffff, 63, 0));
    float64 result = 0.0f;
#pragma loop_unroll(8)
    for (int lane = 0; lane < 8; ++lane) {
        const uchar256 broadcast = 0x80 | lane;
        result = v_f32_max_b(result, v_f32_shuffle_b(value, broadcast, 0, value));
    }
    return result;
}

static inline float64 dq_silu_f32_1(float64 z) {
    const float64 zc = v_f32_min_b(v_f32_max_b(z, -87.0f), 87.0f);
    const float64 t = v_f32_mac_b(zc, -1.4426950408889634f, (float64)127.0f);
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0096181291f;
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const int64 b = n << 23;
    const float64 d = 1.0f + p * (*((const float64*)&b));
    float64 e = as_float64((int64)0x7ef311c3 - as_int64(d));
    e = e * (2.0f - d * e);
    e = e * (2.0f - d * e);
    e = e * (2.0f - d * e);
    return z * e;
}

#define SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                            \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                           \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                           \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                           \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                           \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                 \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                 \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                 \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                 \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                       \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                       \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                       \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                       \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                     \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                     \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                     \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                     \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f, p2_ = 0.0096181291f, p3_ = 0.0096181291f;   \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);       \
    p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); p3_ = v_f32_mac_b(p3_, f3_, 0.0555041087f);       \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);       \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);       \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);       \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);       \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;               \
    const float64 d0_ = 1.0f + p0_ * (*((const float64*)&b0_));                                   \
    const float64 d1_ = 1.0f + p1_ * (*((const float64*)&b1_));                                   \
    const float64 d2_ = 1.0f + p2_ * (*((const float64*)&b2_));                                   \
    const float64 d3_ = 1.0f + p3_ * (*((const float64*)&b3_));                                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                  \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                  \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                  \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                  \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                               \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                               \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                               \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                               \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                               \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                               \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_; (o2) = (z2) * e2_; (o3) = (z3) * e3_;                   \
} while (0)

void main(tensor gu, tensor sa, tensor swb_g, tensor swb_u, tensor output, tensor scales, float limit, int use_pow2) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int width = get_dim_size(output, 0);
    const int tiles128 = width >> 7;
    const int pairs128 = tiles128 & ~1;
    const int has_tail64 = (width & 64) != 0;
    const int do_clamp = (limit > 0.0f);
    const float neg_lim = -limit;

    for (int row = start[1]; row < end[1]; ++row) {
        const int5 sc = {0, row, 0, 0, 0};
        const float64 a = v_broadcast_element_f32(v_f32_ld_tnsr_b(sc, sa), 0);
        bfloat128 m0 = 0, m1 = 0;
        float64 tail_act = 0.0f;
        float64 m_tail = 0.0f;

        // 2-tile (256-elem = 4x float64) interleaved loop: 0 VPU RAW stalls, exact [even 64, odd 64] scale layout!
#pragma nounroll
        for (int tile = 0; tile < pairs128; tile += 2) {
            const int c0 = tile << 7;
            const int c1 = c0 + 128;

            const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, row, 0, 0, 0}, gu));
            const float64_pair_t g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, row, 0, 0, 0}, gu));
            const float64 kg0a = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, swb_g) * a;
            const float64 kg0b = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, swb_g) * a;
            const float64 kg1a = v_f32_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, swb_g) * a;
            const float64 kg1b = v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, swb_g) * a;

            float64_pair_t dg0 = {g0.v1 * kg0a, g0.v2 * kg0b};
            float64_pair_t dg1 = {g1.v1 * kg1a, g1.v2 * kg1b};
            float64_pair_t rg0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(dg0));
            float64_pair_t rg1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(dg1));

            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0 + width, row, 0, 0, 0}, gu));
            const float64_pair_t u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1 + width, row, 0, 0, 0}, gu));
            const float64 ku0a = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, swb_u) * a;
            const float64 ku0b = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, swb_u) * a;
            const float64 ku1a = v_f32_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, swb_u) * a;
            const float64 ku1b = v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, swb_u) * a;

            float64_pair_t du0 = {u0.v1 * ku0a, u0.v2 * ku0b};
            float64_pair_t du1 = {u1.v1 * ku1a, u1.v2 * ku1b};
            float64_pair_t ru0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(du0));
            float64_pair_t ru1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(du1));

            if (do_clamp) {
                rg0.v1 = v_f32_min_b(rg0.v1, limit);
                rg0.v2 = v_f32_min_b(rg0.v2, limit);
                rg1.v1 = v_f32_min_b(rg1.v1, limit);
                rg1.v2 = v_f32_min_b(rg1.v2, limit);
                ru0.v1 = v_f32_max_b(v_f32_min_b(ru0.v1, limit), neg_lim);
                ru0.v2 = v_f32_max_b(v_f32_min_b(ru0.v2, limit), neg_lim);
                ru1.v1 = v_f32_max_b(v_f32_min_b(ru1.v1, limit), neg_lim);
                ru1.v2 = v_f32_max_b(v_f32_min_b(ru1.v2, limit), neg_lim);
            }

            float64_pair_t sg0, sg1;
            SILU4_F32(rg0.v1, rg0.v2, rg1.v1, rg1.v2, sg0.v1, sg0.v2, sg1.v1, sg1.v2);

            float64_pair_t pr0 = {sg0.v1 * ru0.v1, sg0.v2 * ru0.v2};
            float64_pair_t pr1 = {sg1.v1 * ru1.v1, sg1.v2 * ru1.v2};
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(pr0);
            const bfloat128 b1 = v_convert_f32_to_bf16_all_b(pr1);

            dq_act[tile] = b0;
            dq_act[tile + 1] = b1;
            m0 = v_bf16_max_b(m0, v_bf16_abs_b(b0));
            m1 = v_bf16_max_b(m1, v_bf16_abs_b(b1));
        }

        // Optional odd 128-element tile (e.g. TP2 I=1152 = 9*128).
        if (tiles128 & 1) {
            const int tile = pairs128;
            const int c0 = tile << 7;
            const float64_pair_t g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, row, 0, 0, 0}, gu));
            const float64 kg0a = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, swb_g) * a;
            const float64 kg0b = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, swb_g) * a;
            float64_pair_t dg0 = {g0.v1 * kg0a, g0.v2 * kg0b};
            float64_pair_t rg0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(dg0));

            const float64_pair_t u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0 + width, row, 0, 0, 0}, gu));
            const float64 ku0a = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, swb_u) * a;
            const float64 ku0b = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, swb_u) * a;
            float64_pair_t du0 = {u0.v1 * ku0a, u0.v2 * ku0b};
            float64_pair_t ru0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(du0));

            if (do_clamp) {
                rg0.v1 = v_f32_min_b(rg0.v1, limit);
                rg0.v2 = v_f32_min_b(rg0.v2, limit);
                ru0.v1 = v_f32_max_b(v_f32_min_b(ru0.v1, limit), neg_lim);
                ru0.v2 = v_f32_max_b(v_f32_min_b(ru0.v2, limit), neg_lim);
            }
            float64_pair_t pr0 = {dq_silu_f32_1(rg0.v1) * ru0.v1, dq_silu_f32_1(rg0.v2) * ru0.v2};
            const bfloat128 b0 = v_convert_f32_to_bf16_all_b(pr0);
            dq_act[tile] = b0;
            m0 = v_bf16_max_b(m0, v_bf16_abs_b(b0));
        }

        // Optional trailing 64-element half-chunk (TP4 shared_w13 I=576 = 4*128 + 64; scales linear at tail_col).
        if (has_tail64) {
            const int tc = tiles128 << 7;
            const bfloat128 bg = v_bf16_ld_tnsr_partial_b((int5){tc, row, 0, 0, 0}, gu, 63, 0, 0, (bfloat128)0);
            const bfloat128 bu = v_bf16_ld_tnsr_partial_b((int5){tc + width, row, 0, 0, 0}, gu, 63, 0, 0, (bfloat128)0);
            const float64 fg = convert_bfloat128_to_float128(bg, SW_LINEAR).v1;
            const float64 fu = convert_bfloat128_to_float128(bu, SW_LINEAR).v1;
            const float64 kg = v_f32_ld_tnsr_b((int5){tc, 0, 0, 0, 0}, swb_g) * a;
            const float64 ku = v_f32_ld_tnsr_b((int5){tc, 0, 0, 0, 0}, swb_u) * a;
            float128 dgp = {fg * kg, fg * kg};
            float128 dup = {fu * ku, fu * ku};
            float64 rg = convert_bfloat128_to_float128(convert_float128_to_bfloat128(dgp, SW_RHNE | SW_LINEAR), SW_LINEAR).v1;
            float64 ru = convert_bfloat128_to_float128(convert_float128_to_bfloat128(dup, SW_RHNE | SW_LINEAR), SW_LINEAR).v1;
            if (do_clamp) {
                rg = v_f32_min_b(rg, limit);
                ru = v_f32_max_b(v_f32_min_b(ru, limit), neg_lim);
            }
            const float64 h_raw = dq_silu_f32_1(rg) * ru;
            float128 hp = {h_raw, h_raw};
            tail_act = convert_bfloat128_to_float128(convert_float128_to_bfloat128(hp, SW_RHNE | SW_LINEAR), SW_LINEAR).v1;
            m_tail = v_f32_abs_b(tail_act);
        }

        const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m0, m1));
        const float64 amax = dq_row_max(v_f32_max_b(v_f32_max_b(mf.v1, mf.v2), m_tail));

        float64 scale, inv_scale;
        if (use_pow2) {
            const float64 tf = v_f32_max_b(
                v_f32_min_b(amax * as_float64((int64)0x3b888889), as_float64((int64)0x7b800000)),
                as_float64((int64)0x03800000));
            const int64 ti = as_int64(tf);
            const int64 carry = v_i32_sel_eq_i32_b(ti & (int64)0x7FFFFF, (int64)0, (int64)0, (int64)1);
            const int64 e = (ti >> 23) + carry;
            scale = as_float64(e << 23);
            inv_scale = as_float64(((int64)254 - e) << 23);
        } else {
            scale = v_f32_max_b(amax, 1.0e-8f) * as_float64((int64)0x3b888889);
            inv_scale = dq_rcp_no_lut(scale);
        }
        v_f32_st_tnsr_partial(sc, scales, scale, 0, 0);

        // 256-byte full FP8 E4M3 stores (exact SW_FP8_BIAS7, clipped <= 240.0).
#pragma nounroll
        for (int tile = 0; tile < pairs128; tile += 2) {
            const float128 fa = convert_bfloat128_to_float128(dq_act[tile], SW_LINEAR);
            const float128 fb = convert_bfloat128_to_float128(dq_act[tile + 1], SW_LINEAR);
            float256 qin;
            qin.v1 = v_f32_max_b(v_f32_min_b(fa.v1 * inv_scale, 240.0f), -240.0f);
            qin.v2 = v_f32_max_b(v_f32_min_b(fa.v2 * inv_scale, 240.0f), -240.0f);
            qin.v3 = v_f32_max_b(v_f32_min_b(fb.v1 * inv_scale, 240.0f), -240.0f);
            qin.v4 = v_f32_max_b(v_f32_min_b(fb.v2 * inv_scale, 240.0f), -240.0f);
            const minifloat256 q = v_convert_f32_to_f8_all_b(qin, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP);
            v_f8_st_tnsr((int5){tile << 7, row, 0, 0, 0}, output, q);
        }
        if (tiles128 & 1) {
            const float128 fa = convert_bfloat128_to_float128(dq_act[pairs128], SW_LINEAR);
            float256 qin = {0};
            qin.v1 = v_f32_max_b(v_f32_min_b(fa.v1 * inv_scale, 240.0f), -240.0f);
            qin.v2 = v_f32_max_b(v_f32_min_b(fa.v2 * inv_scale, 240.0f), -240.0f);
            const minifloat256 q = v_convert_f32_to_f8_all_b(qin, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP);
            v_f8_st_tnsr_partial((int5){pairs128 << 7, row, 0, 0, 0}, output, q, 127, 0);
        }
        if (has_tail64) {
            float256 qin = {0};
            qin.v1 = v_f32_max_b(v_f32_min_b(tail_act * inv_scale, 240.0f), -240.0f);
            const minifloat256 q = v_convert_f32_to_f8_all_b(qin, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP);
            v_f8_st_tnsr_partial((int5){tiles128 << 7, row, 0, 0, 0}, output, q, 63, 0);
        }
    }
}
