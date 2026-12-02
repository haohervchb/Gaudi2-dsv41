// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Compact (<20 KiB .text, 9 KiB VLM -> 100% small_vlm=1 SAFE!) Decode RMW-SRAM MoE Aux Kernel (Decode RMW).
//
// Eliminates ALL 4 decode RMW bottlenecks:
//   1. Drops drm_rs[80] (20 KiB VLM) and trims drm_h to 36 (9 KiB <= 16 KiB) -> runs with small_vlm = 1 alongside
//      direct_fp4_expand_w13_w2 -> ZERO small_vlm transitions across the entire expert chain!
//   2. Mode 2 reads pre-deinterleaved fp4_rs13_interleaved directly -> ZERO drm_deinterleave_f32_128 shuffles!
//      Supports BOTH contiguous gu_raw [4608, cap] (mode bit 8 = 1, MME moe_w13_full) and split g_raw/u_raw (bit 8 = 0).
//   3. Modes 1 & 2 skip padded rows (r < 0) immediately -> ZERO wasted SRAM zeroing & ZERO rs loads on idle TPCs!
//   4. Modes 1 & 5 support column striping (`parts = mode >> 8`, e.g. parts = 4 for cap = 8 -> 32 items across 24 TPCs,
//      4x parallelism on small experts & 4x less L2 rs2 traffic per TPC!).
//
// 100% bit-exact with `direct_prefill_moe_gaudi2.c`!
#pragma clang fp contract(off)

#include "direct_math.h"

#ifndef DRM_SE_FIN_ONLY
#define DRM_MAX_VECS 36  // 36 * 64 = 2304 floats = 9 KiB VLM (<= 16 KiB -> 100% small_vlm = 1 SAFE!)

__local__ float64 drm_h[DRM_MAX_VECS];
#endif

#define DRM_SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                          \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                             \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                         \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                       \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                       \
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;       \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 p0_ = v_f32_mac_b(v_f32_mac_b(f2_0_, 0.0096181291f, q1_0_), f2_0_, q0_0_);        \
    const float64 p1_ = v_f32_mac_b(v_f32_mac_b(f2_1_, 0.0096181291f, q1_1_), f2_1_, q0_1_);        \
    const float64 p2_ = v_f32_mac_b(v_f32_mac_b(f2_2_, 0.0096181291f, q1_2_), f2_2_, q0_2_);        \
    const float64 p3_ = v_f32_mac_b(v_f32_mac_b(f2_3_, 0.0096181291f, q1_3_), f2_3_, q0_3_);        \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                 \
    const float64 d0_ = v_f32_mac_b(p0_, *((const float64*)&b0_), (float64)1.0f);                   \
    const float64 d1_ = v_f32_mac_b(p1_, *((const float64*)&b1_), (float64)1.0f);                   \
    const float64 d2_ = v_f32_mac_b(p2_, *((const float64*)&b2_), (float64)1.0f);                   \
    const float64 d3_ = v_f32_mac_b(p3_, *((const float64*)&b3_), (float64)1.0f);                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                    \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                    \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                                 \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                                 \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_; (o2) = (z2) * e2_; (o3) = (z3) * e3_;                     \
} while (0)

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6, tensor t7,
          int mode, float srf_f) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int op = mode & 0xff;
    const int sub = (mode >> 8) & 0xff;

#ifndef DRM_SE_FIN_ONLY
    if (op == 1) {
        // ---- Mode 1: Column-Striped 4x-Pipelined Gather FP8 Activations + Scales (ZERO pad zeroing!) ----
        // sub = parts (1 or 4 for H=5120 -> 5120/4 = 1280 = 5 * 256 B/part; grid = cap * parts)
        const int e_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        if (e_raw < 0) return;
        const int D = get_dim_size(t4, 0);
        const int Tp = get_dim_size(t0, 1);
        const int psh = (sub == 4) ? 2 : ((sub == 2) ? 1 : 0);
        const int pmask = (1 << psh) - 1;
        const int chunk = D >> psh;

        for (int item = start[1]; item < end[1]; ++item) {
            const int m = item >> psh;
            const int p = item & pmask;
            const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, t2));
            if ((unsigned int)r >= (unsigned int)Tp) continue;

            if (p == 0) {
                const float64 xs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t1);
                v_f32_st_tnsr_partial((int5){0, m, 0, 0, 0}, t5, xs, 0, 0);
            }
            const int c_beg = p * chunk;
            const int c_end = c_beg + chunk;
            if (c_beg + 1024 <= c_end) {
                minifloat256 p0 = v_f8_ld_tnsr_b((int5){c_beg + 0, r, 0, 0, 0}, t0);
                minifloat256 p1 = v_f8_ld_tnsr_b((int5){c_beg + 256, r, 0, 0, 0}, t0);
                minifloat256 p2 = v_f8_ld_tnsr_b((int5){c_beg + 512, r, 0, 0, 0}, t0);
                minifloat256 p3 = v_f8_ld_tnsr_b((int5){c_beg + 768, r, 0, 0, 0}, t0);
                int c = c_beg + 1024;
#pragma nounroll
                for (; c + 1023 < c_end; c += 1024) {
                    const minifloat256 n0 = v_f8_ld_tnsr_b((int5){c + 0, r, 0, 0, 0}, t0);
                    const minifloat256 n1 = v_f8_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, t0);
                    const minifloat256 n2 = v_f8_ld_tnsr_b((int5){c + 512, r, 0, 0, 0}, t0);
                    const minifloat256 n3 = v_f8_ld_tnsr_b((int5){c + 768, r, 0, 0, 0}, t0);
                    v_f8_st_tnsr((int5){c - 1024, m, 0, 0, 0}, t4, p0);
                    v_f8_st_tnsr((int5){c - 768, m, 0, 0, 0}, t4, p1);
                    v_f8_st_tnsr((int5){c - 512, m, 0, 0, 0}, t4, p2);
                    v_f8_st_tnsr((int5){c - 256, m, 0, 0, 0}, t4, p3);
                    p0 = n0; p1 = n1; p2 = n2; p3 = n3;
                }
                v_f8_st_tnsr((int5){c - 1024, m, 0, 0, 0}, t4, p0);
                v_f8_st_tnsr((int5){c - 768, m, 0, 0, 0}, t4, p1);
                v_f8_st_tnsr((int5){c - 512, m, 0, 0, 0}, t4, p2);
                v_f8_st_tnsr((int5){c - 256, m, 0, 0, 0}, t4, p3);
                for (; c < c_end; c += 256) {
                    v_f8_st_tnsr((int5){c, m, 0, 0, 0}, t4, v_f8_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                }
            } else {
                for (int c = c_beg; c < c_end; c += 256) {
                    v_f8_st_tnsr((int5){c, m, 0, 0, 0}, t4, v_f8_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                }
            }
        }
    } else if (op == 2) {
        // ---- Mode 2: Zero-Shuffle Pre-Deinterleaved rs13 + SwiGLU(limit) + FP8 Quant (9 KiB VLM, small_vlm=1 SAFE!) ----
        // sub == 1: contiguous gu_raw [2*I, cap] in t0 (from moe_w13_full); sub == 0: split g_raw in t0, u_raw in t1.
        // t3 = pre-deinterleaved rs13_interleaved F32 [2*I, E] ([even 0..63, odd 0..63] per 128-elem block).
        const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t4));
        if (e < 0) return;
        const int I = get_dim_size(t6, 0);
        const int IV = I >> 8;     // 9 for I=2304, 1 for I=288
        const int NT128 = IV << 1; // 18 or 2
        const int tail32 = (I & 255) ? 1 : 0;
        const int is_full_gu = sub & 1;
        const float limit = srf_f;
        const float neg_lim = -limit;

        for (int m = start[1]; m < end[1]; ++m) {
            const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, t5));
            if (r < 0) continue;

            const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m, 0, 0, 0}, t2), 0);
            float64 m0 = 0.0f, m1 = 0.0f;

#pragma nounroll
            for (int t = 0; t < NT128; t += 2) {
                const int c0 = t << 7;
                const int c1 = c0 + 128;
                const int v0 = t << 1;
                const int uc0 = is_full_gu ? (I + c0) : c0;
                const int uc1 = is_full_gu ? (I + c1) : c1;

                const float64 rg0 = v_f32_ld_tnsr_b((int5){c0, e, 0, 0, 0}, t3);
                const float64 rg1 = v_f32_ld_tnsr_b((int5){c0 + 64, e, 0, 0, 0}, t3);
                const float64 rg2 = v_f32_ld_tnsr_b((int5){c1, e, 0, 0, 0}, t3);
                const float64 rg3 = v_f32_ld_tnsr_b((int5){c1 + 64, e, 0, 0, 0}, t3);
                float64_pair_t gp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, m, 0, 0, 0}, t0));
                float64_pair_t gp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, m, 0, 0, 0}, t0));
                gp0.v1 = (gp0.v1 * xs) * rg0;
                gp0.v2 = (gp0.v2 * xs) * rg1;
                gp1.v1 = (gp1.v1 * xs) * rg2;
                gp1.v2 = (gp1.v2 * xs) * rg3;
                gp0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp0));
                gp1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp1));
                const float64 g0a = v_f32_min_b(gp0.v1, limit);
                const float64 g0b = v_f32_min_b(gp0.v2, limit);
                const float64 g1a = v_f32_min_b(gp1.v1, limit);
                const float64 g1b = v_f32_min_b(gp1.v2, limit);

                float64 s0a, s0b, s1a, s1b;
                DRM_SILU4_F32(g0a, g0b, g1a, g1b, s0a, s0b, s1a, s1b);

                const float64 ru0 = v_f32_ld_tnsr_b((int5){I + c0, e, 0, 0, 0}, t3);
                const float64 ru1 = v_f32_ld_tnsr_b((int5){I + c0 + 64, e, 0, 0, 0}, t3);
                const float64 ru2 = v_f32_ld_tnsr_b((int5){I + c1, e, 0, 0, 0}, t3);
                const float64 ru3 = v_f32_ld_tnsr_b((int5){I + c1 + 64, e, 0, 0, 0}, t3);
                const bfloat128 ub0 = is_full_gu ? v_bf16_ld_tnsr_b((int5){uc0, m, 0, 0, 0}, t0)
                                                 : v_bf16_ld_tnsr_b((int5){uc0, m, 0, 0, 0}, t1);
                const bfloat128 ub1 = is_full_gu ? v_bf16_ld_tnsr_b((int5){uc1, m, 0, 0, 0}, t0)
                                                 : v_bf16_ld_tnsr_b((int5){uc1, m, 0, 0, 0}, t1);
                float64_pair_t up0 = v_convert_bf16_to_f32_all_b(ub0);
                float64_pair_t up1 = v_convert_bf16_to_f32_all_b(ub1);
                up0.v1 = (up0.v1 * xs) * ru0;
                up0.v2 = (up0.v2 * xs) * ru1;
                up1.v1 = (up1.v1 * xs) * ru2;
                up1.v2 = (up1.v2 * xs) * ru3;
                up0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up0));
                up1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up1));
                const float64 h0a = s0a * v_f32_max_b(v_f32_min_b(up0.v1, limit), neg_lim);
                const float64 h0b = s0b * v_f32_max_b(v_f32_min_b(up0.v2, limit), neg_lim);
                const float64 h1a = s1a * v_f32_max_b(v_f32_min_b(up1.v1, limit), neg_lim);
                const float64 h1b = s1b * v_f32_max_b(v_f32_min_b(up1.v2, limit), neg_lim);

                drm_h[v0 + 0] = h0a;
                drm_h[v0 + 1] = h0b;
                drm_h[v0 + 2] = h1a;
                drm_h[v0 + 3] = h1b;
                m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(h0a), v_f32_abs_b(h0b)));
                m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(h1a), v_f32_abs_b(h1b)));
            }
            if (tail32) {
                const int c0 = IV << 8;
                const int uc0 = is_full_gu ? (I + c0) : c0;
                const bfloat128 bg = v_bf16_ld_tnsr_partial_b((int5){c0, m, 0, 0, 0}, t0, 31, 0, 0, (bfloat128)0);
                const bfloat128 bu = is_full_gu ? v_bf16_ld_tnsr_partial_b((int5){uc0, m, 0, 0, 0}, t0, 31, 0, 0, (bfloat128)0)
                                                : v_bf16_ld_tnsr_partial_b((int5){uc0, m, 0, 0, 0}, t1, 31, 0, 0, (bfloat128)0);
                const float64 fg = convert_bfloat128_to_float128(bg, SW_LINEAR).v1;
                const float64 fu = convert_bfloat128_to_float128(bu, SW_LINEAR).v1;
                const float64 rg = v_f32_ld_tnsr_partial_b((int5){c0, e, 0, 0, 0}, t3, 31, 0, 0, (float64)0.0f);
                const float64 ru = v_f32_ld_tnsr_partial_b((int5){I + c0, e, 0, 0, 0}, t3, 31, 0, 0, (float64)0.0f);
                float64_pair_t gup = {(fg * xs) * rg, (fu * xs) * ru};
                gup = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gup));
                const float64 ga = v_f32_min_b(gup.v1, limit);
                const float64 ua = v_f32_max_b(v_f32_min_b(gup.v2, limit), neg_lim);
                const float64 ht = (ga * dm_sigmoid_f32(ga)) * ua;
                drm_h[IV << 2] = ht;
                m0 = v_f32_max_b(m0, v_f32_abs_b(ht));
            }

            const float64 amax = dm_row_max(v_f32_max_b(m0, m1));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-30f);
            const float64 scale = sc_p.v1;
            const float64 inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, m, 0, 0, 0}, t7, scale, 0, 0);

#pragma nounroll
            for (int k = 0; k < IV; ++k) {
                const int v0 = k << 2;
                const minifloat256 q = dm_f32_interleaved_to_f8_256(
                    drm_h[v0 + 0] * inv_scale,
                    drm_h[v0 + 1] * inv_scale,
                    drm_h[v0 + 2] * inv_scale,
                    drm_h[v0 + 3] * inv_scale);
                v_f8_st_tnsr((int5){k << 8, m, 0, 0, 0}, t6, q);
            }
            if (tail32) {
                float256 fv = {0};
                fv.v1 = drm_h[IV << 2] * inv_scale;
                v_f8_st_tnsr_partial((int5){IV << 8, m, 0, 0, 0}, t6,
                                     v_convert_f32_to_f8_all_b(fv, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP),
                                     31, 0);
            }
        }
    } else
#endif
#ifdef DRM_SE_FIN_ONLY
    (void)t4; (void)t5; (void)t6; (void)t7; (void)srf_f;
#endif
    if (op == 4) {
        // ---- Mode 4: Column-Striped Shared Expert W2 Folded DQ -> Linear FP32 comm_acc_f32 (0 VLM, small_vlm=1 SAFE!) ----
        // sub = parts (1 or 4 for H=5120 -> 1280 = 5 * 256 elems/part; grid = R * parts)
        const int H = get_dim_size(t0, 0);
        const int psh = (sub == 4) ? 2 : ((sub == 2) ? 1 : 0);
        const int pmask = (1 << psh) - 1;
        const int chunk = H >> psh;
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> psh;
            const int p = item & pmask;
            const int c_beg = p * chunk;
            const int c_end = c_beg + chunk;
            const float64 a_se = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t1), 0);
#pragma nounroll
            for (int c = c_beg; c + 255 < c_end; c += 256) {
                const float64 r0 = v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2);
                const float64 r1 = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t2);
                const float64 r2 = v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, t2);
                const float64 r3 = v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, t2);
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                float64_pair_t sf0 = v_convert_bf16_to_f32_all_b(b0);
                float64_pair_t sf1 = v_convert_bf16_to_f32_all_b(b1);
                sf0.v1 = sf0.v1 * (r0 * a_se);
                sf0.v2 = sf0.v2 * (r1 * a_se);
                sf1.v1 = sf1.v1 * (r2 * a_se);
                sf1.v2 = sf1.v2 * (r3 * a_se);
                const float128 lin0 = convert_bfloat128_to_float128(v_convert_f32_to_bf16_all_b(sf0), SW_LINEAR);
                const float128 lin1 = convert_bfloat128_to_float128(v_convert_f32_to_bf16_all_b(sf1), SW_LINEAR);
                v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, lin0.v1);
                v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, lin0.v2);
                v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, t3, lin1.v1);
                v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, t3, lin1.v2);
            }
        }
#ifndef DRM_SE_FIN_ONLY
    } else if (op == 5) {
        // ---- Mode 5: Column-Striped Software-Pipelined W2 DQ + Routing Weight -> Linear FP32 comm_acc_f32 += ----
        // sub == 8: Part-major 4-part (grid = 4 * cap) with VLM-cached rs2[1280] in drm_h[0..19] (5 KiB <= 9 KiB, small_vlm=1 SAFE!)
        // sub == 1 or 4: Row-major parts (grid = cap * parts), zero VLM.
        const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        if (e < 0) return;
        const int H = get_dim_size(t6, 0);
        const int Tp = get_dim_size(t6, 1);

        if (sub == 8) {
            const int cap = get_dim_size(t0, 1);
            const int chunk = H >> 2;
            const int nv = chunk >> 6;
            int p = 0;
            int m = start[1];
            while (m >= cap) {
                m -= cap;
                ++p;
            }
            int cached_p = -1;
            for (int item = start[1]; item < end[1]; ++item) {
                const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, t4));
                if ((unsigned int)r < (unsigned int)Tp) {
                    const int c_beg = p * chunk;
                    if (p != cached_p) {
#pragma nounroll
                        for (int v = 0; v < nv; v += 4) {
                            drm_h[v + 0] = v_f32_ld_tnsr_b((int5){c_beg + ((v + 0) << 6), e, 0, 0, 0}, t2);
                            drm_h[v + 1] = v_f32_ld_tnsr_b((int5){c_beg + ((v + 1) << 6), e, 0, 0, 0}, t2);
                            drm_h[v + 2] = v_f32_ld_tnsr_b((int5){c_beg + ((v + 2) << 6), e, 0, 0, 0}, t2);
                            drm_h[v + 3] = v_f32_ld_tnsr_b((int5){c_beg + ((v + 3) << 6), e, 0, 0, 0}, t2);
                        }
                        cached_p = p;
                    }
                    const float h_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, m, 0, 0, 0}, t1));
                    const float w_bf = dm_round_bf16_scalar(s_f32_ld_g((__global__ float*)gen_addr((int5){m, 0, 0, 0, 0}, t5)));
                    const int c_end = c_beg + chunk;

                    bfloat128 ob0 = v_bf16_ld_tnsr_b((int5){c_beg, m, 0, 0, 0}, t0);
                    bfloat128 ob1 = v_bf16_ld_tnsr_b((int5){c_beg + 128, m, 0, 0, 0}, t0);
                    float64 a0 = v_f32_ld_tnsr_b((int5){c_beg, r, 0, 0, 0}, t6);
                    float64 a1 = v_f32_ld_tnsr_b((int5){c_beg + 64, r, 0, 0, 0}, t6);
                    float64 a2 = v_f32_ld_tnsr_b((int5){c_beg + 128, r, 0, 0, 0}, t6);
                    float64 a3 = v_f32_ld_tnsr_b((int5){c_beg + 192, r, 0, 0, 0}, t6);
                    int c = c_beg + 256;
                    int v = 0;
#pragma nounroll
                    for (; c + 255 < c_end; c += 256, v += 4) {
                        const int pc = c - 256;
                        const bfloat128 nob0 = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0);
                        const bfloat128 nob1 = v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, t0);
                        const float64 na0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6);
                        const float64 na1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t6);
                        const float64 na2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t6);
                        const float64 na3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t6);

                        const float128 of0 = convert_bfloat128_to_float128(ob0, SW_LINEAR);
                        const float128 of1 = convert_bfloat128_to_float128(ob1, SW_LINEAR);
                        float64_pair_t yf0, yf1;
                        yf0.v1 = (of0.v1 * h_sc) * drm_h[v + 0];
                        yf0.v2 = (of0.v2 * h_sc) * drm_h[v + 1];
                        yf1.v1 = (of1.v1 * h_sc) * drm_h[v + 2];
                        yf1.v2 = (of1.v2 * h_sc) * drm_h[v + 3];
                        const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf0));
                        const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf1));

                        v_f32_st_tnsr((int5){pc, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v1, w_bf, a0));
                        v_f32_st_tnsr((int5){pc + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v2, w_bf, a1));
                        v_f32_st_tnsr((int5){pc + 128, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v1, w_bf, a2));
                        v_f32_st_tnsr((int5){pc + 192, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v2, w_bf, a3));
                        ob0 = nob0; ob1 = nob1;
                        a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                    }
                    {
                        const int pc = c - 256;
                        const float128 of0 = convert_bfloat128_to_float128(ob0, SW_LINEAR);
                        const float128 of1 = convert_bfloat128_to_float128(ob1, SW_LINEAR);
                        float64_pair_t yf0, yf1;
                        yf0.v1 = (of0.v1 * h_sc) * drm_h[v + 0];
                        yf0.v2 = (of0.v2 * h_sc) * drm_h[v + 1];
                        yf1.v1 = (of1.v1 * h_sc) * drm_h[v + 2];
                        yf1.v2 = (of1.v2 * h_sc) * drm_h[v + 3];
                        const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf0));
                        const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf1));
                        v_f32_st_tnsr((int5){pc, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v1, w_bf, a0));
                        v_f32_st_tnsr((int5){pc + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v2, w_bf, a1));
                        v_f32_st_tnsr((int5){pc + 128, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v1, w_bf, a2));
                        v_f32_st_tnsr((int5){pc + 192, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v2, w_bf, a3));
                    }
                }
                ++m;
                if (m == cap) {
                    m = 0;
                    ++p;
                }
            }
            return;
        }

        const int psh = (sub == 4) ? 2 : ((sub == 2) ? 1 : 0);
        const int pmask = (1 << psh) - 1;
        const int chunk = H >> psh;

        for (int item = start[1]; item < end[1]; ++item) {
            const int m = item >> psh;
            const int p = item & pmask;
            const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, t4));
            if ((unsigned int)r >= (unsigned int)Tp) continue;

            const float h_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, m, 0, 0, 0}, t1));
            const float w_bf = dm_round_bf16_scalar(s_f32_ld_g((__global__ float*)gen_addr((int5){m, 0, 0, 0, 0}, t5)));
            const int c_beg = p * chunk;
            const int c_end = c_beg + chunk;

            bfloat128 ob0 = v_bf16_ld_tnsr_b((int5){c_beg, m, 0, 0, 0}, t0);
            bfloat128 ob1 = v_bf16_ld_tnsr_b((int5){c_beg + 128, m, 0, 0, 0}, t0);
            float64 a0 = v_f32_ld_tnsr_b((int5){c_beg, r, 0, 0, 0}, t6);
            float64 a1 = v_f32_ld_tnsr_b((int5){c_beg + 64, r, 0, 0, 0}, t6);
            float64 a2 = v_f32_ld_tnsr_b((int5){c_beg + 128, r, 0, 0, 0}, t6);
            float64 a3 = v_f32_ld_tnsr_b((int5){c_beg + 192, r, 0, 0, 0}, t6);
            float64 rs0 = v_f32_ld_tnsr_b((int5){c_beg, e, 0, 0, 0}, t2);
            float64 rs1 = v_f32_ld_tnsr_b((int5){c_beg + 64, e, 0, 0, 0}, t2);
            float64 rs2 = v_f32_ld_tnsr_b((int5){c_beg + 128, e, 0, 0, 0}, t2);
            float64 rs3 = v_f32_ld_tnsr_b((int5){c_beg + 192, e, 0, 0, 0}, t2);
            int c = c_beg + 256;
#pragma nounroll
            for (; c + 255 < c_end; c += 256) {
                const int pc = c - 256;
                const bfloat128 nob0 = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0);
                const bfloat128 nob1 = v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, t0);
                const float64 na0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6);
                const float64 na1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t6);
                const float64 na2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t6);
                const float64 na3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t6);
                const float64 nrs0 = v_f32_ld_tnsr_b((int5){c, e, 0, 0, 0}, t2);
                const float64 nrs1 = v_f32_ld_tnsr_b((int5){c + 64, e, 0, 0, 0}, t2);
                const float64 nrs2 = v_f32_ld_tnsr_b((int5){c + 128, e, 0, 0, 0}, t2);
                const float64 nrs3 = v_f32_ld_tnsr_b((int5){c + 192, e, 0, 0, 0}, t2);

                const float128 of0 = convert_bfloat128_to_float128(ob0, SW_LINEAR);
                const float128 of1 = convert_bfloat128_to_float128(ob1, SW_LINEAR);
                float64_pair_t yf0, yf1;
                yf0.v1 = (of0.v1 * h_sc) * rs0;
                yf0.v2 = (of0.v2 * h_sc) * rs1;
                yf1.v1 = (of1.v1 * h_sc) * rs2;
                yf1.v2 = (of1.v2 * h_sc) * rs3;
                const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf0));
                const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf1));

                v_f32_st_tnsr((int5){pc, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v1, w_bf, a0));
                v_f32_st_tnsr((int5){pc + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v2, w_bf, a1));
                v_f32_st_tnsr((int5){pc + 128, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v1, w_bf, a2));
                v_f32_st_tnsr((int5){pc + 192, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v2, w_bf, a3));
                ob0 = nob0; ob1 = nob1;
                a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                rs0 = nrs0; rs1 = nrs1; rs2 = nrs2; rs3 = nrs3;
            }
            {
                const int pc = c - 256;
                const float128 of0 = convert_bfloat128_to_float128(ob0, SW_LINEAR);
                const float128 of1 = convert_bfloat128_to_float128(ob1, SW_LINEAR);
                float64_pair_t yf0, yf1;
                yf0.v1 = (of0.v1 * h_sc) * rs0;
                yf0.v2 = (of0.v2 * h_sc) * rs1;
                yf1.v1 = (of1.v1 * h_sc) * rs2;
                yf1.v2 = (of1.v2 * h_sc) * rs3;
                const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf0));
                const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf1));
                v_f32_st_tnsr((int5){pc, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v1, w_bf, a0));
                v_f32_st_tnsr((int5){pc + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v2, w_bf, a1));
                v_f32_st_tnsr((int5){pc + 128, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v1, w_bf, a2));
                v_f32_st_tnsr((int5){pc + 192, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v2, w_bf, a3));
            }
        }
#endif
    } else if (op == 6) {
        // ---- Mode 6: Column-Striped Finalize Linear FP32 comm_acc_f32 [H, R] -> BF16 comm_send [H, R] (0 VLM, small_vlm=1 SAFE!) ----
        // sub = parts (1 or 4 for H=5120 -> 1280 = 5 * 256 elems/part; grid = R * parts)
        const int H = get_dim_size(t0, 0);
        const int psh = (sub == 4) ? 2 : ((sub == 2) ? 1 : 0);
        const int pmask = (1 << psh) - 1;
        const int chunk = H >> psh;
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = item >> psh;
            const int p = item & pmask;
            const int c_beg = p * chunk;
            const int c_end = c_beg + chunk;
#pragma nounroll
            for (int c = c_beg; c + 255 < c_end; c += 256) {
                float128 f0, f1;
                f0.v1 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                f0.v2 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t0);
                f1.v1 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                f1.v2 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t0);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t1,
                               convert_float128_to_bfloat128(f0, SW_RHNE | SW_LINEAR));
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, t1,
                               convert_float128_to_bfloat128(f1, SW_RHNE | SW_LINEAR));
            }
        }
    }
}
