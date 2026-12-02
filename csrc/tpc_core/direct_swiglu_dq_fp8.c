// Direct-SCAL Standalone TPC-C Kernel: Fused Dequant(w13_mme_out) + SwiGLU(+limit) + Per-Row FP8 Quant.
//
// Exact DeepSeek-V4.1-Flash math (verified against metal_se_swiglu_dq_quant.c & engine_snap/model.py:Expert.forward):
//   For Shared Expert TP4 (I=576), TP2 (I=1152), TP1 (I=2304), or dense FFN (any 64 <= I <= 2560, I % 64 == 0):
//     1. gate = bf16_round((fp32(gu[0..I-1]) * sx[r]) * sw13[0..I-1])
//     2. up   = bf16_round((fp32(gu[I..2I-1]) * sx[r]) * sw13[I..2I-1])
//     3. If limit > 0.0f (10.0f for DSv4.1-Flash):
//          gate = min(gate, limit);  up = clamp(up, -limit, limit)
//     4. h = SiLU(gate) * up       (4-way VPU-interleaved LUT-free SiLU)
//        If use_pow2: h = bf16_round(h)   (matches shared_expert (F.silu(g)*u).to(bf16) before quant_act!)
//     5. scale = pow2_scale(amax) [use_pow2=1] OR max(amax, 1e-12)/240 [use_pow2=0]
//     6. hq = fp8_e4m3_143(clamp(h * inv_scale, -240, 240))
//
// Full 256B loads for 128-element pairs + clean 64-element tail for odd multiples of 64 (I = 576 = 4*128 + 64!).
// Note: sw13 uses LINEAR F32 order [sw_gate[0..I-1], sw_up[0..I-1]] when (flags & 2) == 0 (supports I=576!),
// or pre-interleaved [even 64, odd 64] per 128 cols when (flags & 2) != 0 (requires I % 128 == 0, zero-shuffle!).
//
// Tensors (dim 0 fastest):
//   0 gu    BF16 [2*I, R]   raw unscaled MME output of fp8_gemm(xq, w13) in SRAM
//   1 sx    F32  [1, R]     input activation per-row scale in SRAM
//   2 sw13  F32  [2*I]      w13 per-row weight scales [sw_gate ; sw_up]
//   3 hq    F8   [I, R]     quantized FP8 E4M3-143 output ready for w2 MME in SRAM
//   4 hs    F32  [1, R]     per-row FP8 output scale in SRAM
// Scalar SRFs:
//   S0 float limit  (10.0f for DSv4.1-Flash; <= 0.0f disables clamp)
//   S1 int   flags  (bit 0: use_pow2 [1=Shared Expert pow2_scale, 0=amax/240];
//                    bit 1: sw13_interleaved [1=pre-interleaved even/odd 64, requires I % 128 == 0])
// Index space: dim 1 = row [0..R) -> DirectPlan::add_tpc(isa, tensors, srfs, R, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define SWD_MAX_VECS 40  // 40 * 64 = 2560 floats = 10 KiB VLM (covers I = 512, 576, 768, 1152, 2048, 2304!)
#define SWD_SW_VECS  40  // 40 * 64 = 2560 floats = 10 KiB VLM (caches full sw13[2*I] for I <= 1280, e.g. I=576!)

__local__ float64 swd_h[SWD_MAX_VECS];
__local__ float64 swd_sw[SWD_SW_VECS];

void main(tensor gu, tensor sx, tensor sw13, tensor hq, tensor hs, float limit, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int I = get_dim_size(hq, 0);
    const int N64 = I >> 6;          // 9 for I=576, 36 for I=2304
    const int N128 = N64 >> 1;       // 4 for I=576, 18 for I=2304
    const int tail64 = N64 & 1;      // 1 for I=576, 0 for I=2304
    const int use_pow2 = flags & 1;
    const int interleaved = (flags >> 1) & 1;
    const int has_limit = (limit > 0.0f);
    const float neg_lim = -limit;

    // Fast zero-shuffle VLM-cached path for linear sw13 when 2*N64 <= SWD_SW_VECS (e.g. Shared Expert I=576!)
    // and >=2 rows/TPC: pre-deinterleaves the N128 full 128-col chunks ONCE per TPC -> 0 shuffles in token loop!
    const int cache_ilv = (!interleaved) && (2 * N64 <= SWD_SW_VECS) && (end[1] - start[1] >= 2);
    if (cache_ilv) {
        const uint64 lid = read_lane_id_4b_b();
        const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
        const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
        const int64 pick_hi = (int64)((lid >> 2) & 1u);
#pragma nounroll
        for (int t = 0; t < N128; ++t) {
            const int c0 = t << 7;
            const int v0 = t << 1;
            const float64_pair_t gp = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, sw13),
                v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, sw13), shuf_eo, pick_hi);
            const float64_pair_t up = dm_deinterleave_f32_128(
                v_f32_ld_tnsr_b((int5){I + c0, 0, 0, 0, 0}, sw13),
                v_f32_ld_tnsr_b((int5){I + c0 + 64, 0, 0, 0, 0}, sw13), shuf_eo, pick_hi);
            swd_sw[v0 + 0] = gp.v1;
            swd_sw[v0 + 1] = gp.v2;
            swd_sw[N64 + v0 + 0] = up.v1;
            swd_sw[N64 + v0 + 1] = up.v2;
        }
        if (tail64) {
            const int v_idx = N128 << 1;
            const int c0 = v_idx << 6;
            swd_sw[v_idx] = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, sw13);
            swd_sw[N64 + v_idx] = v_f32_ld_tnsr_b((int5){I + c0, 0, 0, 0, 0}, sw13);
        }
    }

    for (int r = start[1]; r < end[1]; ++r) {
        const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sx), 0);
        float64 amax0 = 0.0f, amax1 = 0.0f;

        if (cache_ilv) {
            int t = 0;
#pragma nounroll
            for (; t + 1 < N128; t += 2) {
                const int c0 = t << 7, c1 = c0 + 128;
                const int v0 = t << 1;
                const int vu0 = N64 + v0;
                const float64_pair_t fg0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu));
                const float64_pair_t fu0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c0, r, 0, 0, 0}, gu));
                const float64_pair_t fg1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, gu));
                const float64_pair_t fu1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c1, r, 0, 0, 0}, gu));

                float64_pair_t g0 = {(fg0.v1 * xs) * swd_sw[v0 + 0], (fg0.v2 * xs) * swd_sw[v0 + 1]};
                float64_pair_t u0 = {(fu0.v1 * xs) * swd_sw[vu0 + 0], (fu0.v2 * xs) * swd_sw[vu0 + 1]};
                float64_pair_t g1 = {(fg1.v1 * xs) * swd_sw[v0 + 2], (fg1.v2 * xs) * swd_sw[v0 + 3]};
                float64_pair_t u1 = {(fu1.v1 * xs) * swd_sw[vu0 + 2], (fu1.v2 * xs) * swd_sw[vu0 + 3]};

                g0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g0));
                u0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u0));
                g1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g1));
                u1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u1));

                if (has_limit) {
                    g0.v1 = v_f32_min_b(g0.v1, limit); g0.v2 = v_f32_min_b(g0.v2, limit);
                    g1.v1 = v_f32_min_b(g1.v1, limit); g1.v2 = v_f32_min_b(g1.v2, limit);
                    u0.v1 = v_f32_max_b(v_f32_min_b(u0.v1, limit), neg_lim);
                    u0.v2 = v_f32_max_b(v_f32_min_b(u0.v2, limit), neg_lim);
                    u1.v1 = v_f32_max_b(v_f32_min_b(u1.v1, limit), neg_lim);
                    u1.v2 = v_f32_max_b(v_f32_min_b(u1.v2, limit), neg_lim);
                }

                float64 s0e, s0o, s1e, s1o;
                DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0e, s0o, s1e, s1o);
                float64_pair_t h0 = {s0e * u0.v1, s0o * u0.v2};
                float64_pair_t h1 = {s1e * u1.v1, s1o * u1.v2};
                if (use_pow2) {
                    h0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h0));
                    h1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h1));
                }
                swd_h[v0 + 0] = h0.v1;
                swd_h[v0 + 1] = h0.v2;
                swd_h[v0 + 2] = h1.v1;
                swd_h[v0 + 3] = h1.v2;
                amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2)));
                amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(h1.v1), v_f32_abs_b(h1.v2)));
            }
            if (t < N128) {
                const int c0 = t << 7;
                const int v0 = t << 1;
                const int vu0 = N64 + v0;
                const float64_pair_t fg0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu));
                const float64_pair_t fu0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c0, r, 0, 0, 0}, gu));
                float64_pair_t g0 = {(fg0.v1 * xs) * swd_sw[v0 + 0], (fg0.v2 * xs) * swd_sw[v0 + 1]};
                float64_pair_t u0 = {(fu0.v1 * xs) * swd_sw[vu0 + 0], (fu0.v2 * xs) * swd_sw[vu0 + 1]};
                g0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g0));
                u0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u0));
                if (has_limit) {
                    g0.v1 = v_f32_min_b(g0.v1, limit); g0.v2 = v_f32_min_b(g0.v2, limit);
                    u0.v1 = v_f32_max_b(v_f32_min_b(u0.v1, limit), neg_lim);
                    u0.v2 = v_f32_max_b(v_f32_min_b(u0.v2, limit), neg_lim);
                }
                float64_pair_t h0 = {(g0.v1 * dm_sigmoid_f32(g0.v1)) * u0.v1,
                                     (g0.v2 * dm_sigmoid_f32(g0.v2)) * u0.v2};
                if (use_pow2) {
                    h0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h0));
                }
                swd_h[v0 + 0] = h0.v1;
                swd_h[v0 + 1] = h0.v2;
                amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2)));
            }
            if (tail64) {
                const int v_idx = N128 << 1;
                const int c0 = v_idx << 6;
                const bfloat128 bg = v_bf16_ld_tnsr_partial_b((int5){c0, r, 0, 0, 0}, gu, 63, 0, 0, (bfloat128)0);
                const bfloat128 bu = v_bf16_ld_tnsr_partial_b((int5){I + c0, r, 0, 0, 0}, gu, 63, 0, 0, (bfloat128)0);
                const float64 fg = convert_bfloat128_to_float128(bg, SW_LINEAR).v1;
                const float64 fu = convert_bfloat128_to_float128(bu, SW_LINEAR).v1;
                float64_pair_t gu_t = {(fg * xs) * swd_sw[v_idx], (fu * xs) * swd_sw[N64 + v_idx]};
                gu_t = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gu_t));
                float64 ga = gu_t.v1, ua = gu_t.v2;
                if (has_limit) {
                    ga = v_f32_min_b(ga, limit);
                    ua = v_f32_max_b(v_f32_min_b(ua, limit), neg_lim);
                }
                float64 ha = (ga * dm_sigmoid_f32(ga)) * ua;
                if (use_pow2) ha = dm_bf16_round64(ha);
                swd_h[v_idx] = ha;
                amax0 = v_f32_max_b(amax0, v_f32_abs_b(ha));
            }

            const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
            const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
            const float64 scale = sc_p.v1;
            const float64 inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hs, scale, 0, 0);

            const int full256 = N128 >> 1;
#pragma nounroll
            for (int k = 0; k < full256; ++k) {
                const int v0 = k << 2;
                v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, hq,
                             dm_f32_interleaved_to_f8_256(swd_h[v0 + 0] * inv_scale, swd_h[v0 + 1] * inv_scale,
                                                          swd_h[v0 + 2] * inv_scale, swd_h[v0 + 3] * inv_scale));
            }
            int done64 = full256 << 2;
            if (N128 & 1) {
                v_f8_st_tnsr_partial((int5){done64 << 6, r, 0, 0, 0}, hq,
                                     dm_f32_interleaved_to_f8_lo128(swd_h[done64] * inv_scale,
                                                                    swd_h[done64 + 1] * inv_scale),
                                     127, 0);
                done64 += 2;
            }
            if (tail64) {
                float256 sc = {0};
                sc.v1 = swd_h[done64] * inv_scale;
                const minifloat256 q = v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP);
                v_f8_st_tnsr_partial((int5){done64 << 6, r, 0, 0, 0}, hq, q, 63, 0);
            }
        } else if (interleaved) {
            // Fast zero-shuffle path (I % 128 == 0, sw13 pre-interleaved as [even 64, odd 64] per 128 cols)
            int t = 0;
#pragma nounroll
            for (; t + 1 < N128; t += 2) {
                const int c0 = t << 7, c1 = c0 + 128;
                const float64_pair_t fg0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu));
                const float64_pair_t fu0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c0, r, 0, 0, 0}, gu));
                const float64_pair_t fg1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, gu));
                const float64_pair_t fu1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c1, r, 0, 0, 0}, gu));

                float64_pair_t g0 = {(fg0.v1 * xs) * v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, sw13),
                                     (fg0.v2 * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, sw13)};
                float64_pair_t u0 = {(fu0.v1 * xs) * v_f32_ld_tnsr_b((int5){I + c0, 0, 0, 0, 0}, sw13),
                                     (fu0.v2 * xs) * v_f32_ld_tnsr_b((int5){I + c0 + 64, 0, 0, 0, 0}, sw13)};
                float64_pair_t g1 = {(fg1.v1 * xs) * v_f32_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, sw13),
                                     (fg1.v2 * xs) * v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, sw13)};
                float64_pair_t u1 = {(fu1.v1 * xs) * v_f32_ld_tnsr_b((int5){I + c1, 0, 0, 0, 0}, sw13),
                                     (fu1.v2 * xs) * v_f32_ld_tnsr_b((int5){I + c1 + 64, 0, 0, 0, 0}, sw13)};

                g0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g0));
                u0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u0));
                g1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g1));
                u1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u1));

                if (has_limit) {
                    g0.v1 = v_f32_min_b(g0.v1, limit); g0.v2 = v_f32_min_b(g0.v2, limit);
                    g1.v1 = v_f32_min_b(g1.v1, limit); g1.v2 = v_f32_min_b(g1.v2, limit);
                    u0.v1 = v_f32_max_b(v_f32_min_b(u0.v1, limit), neg_lim);
                    u0.v2 = v_f32_max_b(v_f32_min_b(u0.v2, limit), neg_lim);
                    u1.v1 = v_f32_max_b(v_f32_min_b(u1.v1, limit), neg_lim);
                    u1.v2 = v_f32_max_b(v_f32_min_b(u1.v2, limit), neg_lim);
                }

                float64 s0e, s0o, s1e, s1o;
                DM_SILU4_F32(g0.v1, g0.v2, g1.v1, g1.v2, s0e, s0o, s1e, s1o);
                float64_pair_t h0 = {s0e * u0.v1, s0o * u0.v2};
                float64_pair_t h1 = {s1e * u1.v1, s1o * u1.v2};
                if (use_pow2) {
                    h0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h0));
                    h1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h1));
                }
                swd_h[(t << 1) + 0] = h0.v1;
                swd_h[(t << 1) + 1] = h0.v2;
                swd_h[(t << 1) + 2] = h1.v1;
                swd_h[(t << 1) + 3] = h1.v2;
                amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2)));
                amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(h1.v1), v_f32_abs_b(h1.v2)));
            }
            if (t < N128) {
                const int c0 = t << 7;
                const float64_pair_t fg0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu));
                const float64_pair_t fu0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){I + c0, r, 0, 0, 0}, gu));
                float64_pair_t g0 = {(fg0.v1 * xs) * v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, sw13),
                                     (fg0.v2 * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, sw13)};
                float64_pair_t u0 = {(fu0.v1 * xs) * v_f32_ld_tnsr_b((int5){I + c0, 0, 0, 0, 0}, sw13),
                                     (fu0.v2 * xs) * v_f32_ld_tnsr_b((int5){I + c0 + 64, 0, 0, 0, 0}, sw13)};
                g0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g0));
                u0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u0));
                if (has_limit) {
                    g0.v1 = v_f32_min_b(g0.v1, limit); g0.v2 = v_f32_min_b(g0.v2, limit);
                    u0.v1 = v_f32_max_b(v_f32_min_b(u0.v1, limit), neg_lim);
                    u0.v2 = v_f32_max_b(v_f32_min_b(u0.v2, limit), neg_lim);
                }
                float64_pair_t h0 = {(g0.v1 * dm_sigmoid_f32(g0.v1)) * u0.v1,
                                     (g0.v2 * dm_sigmoid_f32(g0.v2)) * u0.v2};
                if (use_pow2) {
                    h0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h0));
                }
                swd_h[(t << 1) + 0] = h0.v1;
                swd_h[(t << 1) + 1] = h0.v2;
                amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2)));
            }

            const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
            const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
            const float64 scale = sc_p.v1;
            const float64 inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hs, scale, 0, 0);

            int k = 0;
            const int full256 = N128 >> 1;
#pragma nounroll
            for (; k < full256; ++k) {
                const int v0 = k << 2;
                v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, hq,
                             dm_f32_interleaved_to_f8_256(swd_h[v0 + 0] * inv_scale, swd_h[v0 + 1] * inv_scale,
                                                          swd_h[v0 + 2] * inv_scale, swd_h[v0 + 3] * inv_scale));
            }
            if (N128 & 1) {
                const int v0 = full256 << 2;
                v_f8_st_tnsr_partial((int5){full256 << 8, r, 0, 0, 0}, hq,
                                     dm_f32_interleaved_to_f8_lo128(swd_h[v0 + 0] * inv_scale,
                                                                    swd_h[v0 + 1] * inv_scale),
                                     127, 0);
            }
        } else {
            // Linear sw13 path: supports ANY I % 64 == 0 (including Shared Expert TP4 I=576 = 9*64!)
            // Uses paired BF16 round-trips (2x fewer converts!) & SW_CLIP_FP (no redundant +-240 clamps).
            int t = 0;
#pragma nounroll
            for (; t + 1 < N128; t += 2) {
                const int c0 = t << 7, c1 = c0 + 128;
                const float128 fg0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu), SW_LINEAR);
                const float128 fu0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){I + c0, r, 0, 0, 0}, gu), SW_LINEAR);
                const float128 fg1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, gu), SW_LINEAR);
                const float128 fu1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){I + c1, r, 0, 0, 0}, gu), SW_LINEAR);

                float64_pair_t g0p = {(fg0.v1 * xs) * v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, sw13),
                                      (fg0.v2 * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, sw13)};
                float64_pair_t u0p = {(fu0.v1 * xs) * v_f32_ld_tnsr_b((int5){I + c0, 0, 0, 0, 0}, sw13),
                                      (fu0.v2 * xs) * v_f32_ld_tnsr_b((int5){I + c0 + 64, 0, 0, 0, 0}, sw13)};
                float64_pair_t g1p = {(fg1.v1 * xs) * v_f32_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, sw13),
                                      (fg1.v2 * xs) * v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, sw13)};
                float64_pair_t u1p = {(fu1.v1 * xs) * v_f32_ld_tnsr_b((int5){I + c1, 0, 0, 0, 0}, sw13),
                                      (fu1.v2 * xs) * v_f32_ld_tnsr_b((int5){I + c1 + 64, 0, 0, 0, 0}, sw13)};

                g0p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g0p));
                u0p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u0p));
                g1p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g1p));
                u1p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u1p));

                if (has_limit) {
                    g0p.v1 = v_f32_min_b(g0p.v1, limit); g0p.v2 = v_f32_min_b(g0p.v2, limit);
                    g1p.v1 = v_f32_min_b(g1p.v1, limit); g1p.v2 = v_f32_min_b(g1p.v2, limit);
                    u0p.v1 = v_f32_max_b(v_f32_min_b(u0p.v1, limit), neg_lim);
                    u0p.v2 = v_f32_max_b(v_f32_min_b(u0p.v2, limit), neg_lim);
                    u1p.v1 = v_f32_max_b(v_f32_min_b(u1p.v1, limit), neg_lim);
                    u1p.v2 = v_f32_max_b(v_f32_min_b(u1p.v2, limit), neg_lim);
                }

                float64 s0a, s0b, s1a, s1b;
                DM_SILU4_F32(g0p.v1, g0p.v2, g1p.v1, g1p.v2, s0a, s0b, s1a, s1b);
                float64_pair_t h0p = {s0a * u0p.v1, s0b * u0p.v2};
                float64_pair_t h1p = {s1a * u1p.v1, s1b * u1p.v2};
                if (use_pow2) {
                    h0p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h0p));
                    h1p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h1p));
                }
                swd_h[(t << 1) + 0] = h0p.v1;
                swd_h[(t << 1) + 1] = h0p.v2;
                swd_h[(t << 1) + 2] = h1p.v1;
                swd_h[(t << 1) + 3] = h1p.v2;
                amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(h0p.v1), v_f32_abs_b(h0p.v2)));
                amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(h1p.v1), v_f32_abs_b(h1p.v2)));
            }
            if (t < N128) {
                const int c0 = t << 7;
                const float128 fg0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, gu), SW_LINEAR);
                const float128 fu0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){I + c0, r, 0, 0, 0}, gu), SW_LINEAR);
                float64_pair_t g0p = {(fg0.v1 * xs) * v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, sw13),
                                      (fg0.v2 * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, sw13)};
                float64_pair_t u0p = {(fu0.v1 * xs) * v_f32_ld_tnsr_b((int5){I + c0, 0, 0, 0, 0}, sw13),
                                      (fu0.v2 * xs) * v_f32_ld_tnsr_b((int5){I + c0 + 64, 0, 0, 0, 0}, sw13)};
                g0p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(g0p));
                u0p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(u0p));
                if (has_limit) {
                    g0p.v1 = v_f32_min_b(g0p.v1, limit); g0p.v2 = v_f32_min_b(g0p.v2, limit);
                    u0p.v1 = v_f32_max_b(v_f32_min_b(u0p.v1, limit), neg_lim);
                    u0p.v2 = v_f32_max_b(v_f32_min_b(u0p.v2, limit), neg_lim);
                }
                float64_pair_t h0p = {(g0p.v1 * dm_sigmoid_f32(g0p.v1)) * u0p.v1,
                                      (g0p.v2 * dm_sigmoid_f32(g0p.v2)) * u0p.v2};
                if (use_pow2) {
                    h0p = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h0p));
                }
                swd_h[(t << 1) + 0] = h0p.v1;
                swd_h[(t << 1) + 1] = h0p.v2;
                amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(h0p.v1), v_f32_abs_b(h0p.v2)));
            }
            if (tail64) {
                const int v_idx = N128 << 1;
                const int c0 = v_idx << 6;
                const bfloat128 bg = v_bf16_ld_tnsr_partial_b((int5){c0, r, 0, 0, 0}, gu, 63, 0, 0, (bfloat128)0);
                const bfloat128 bu = v_bf16_ld_tnsr_partial_b((int5){I + c0, r, 0, 0, 0}, gu, 63, 0, 0, (bfloat128)0);
                const float64 fg = convert_bfloat128_to_float128(bg, SW_LINEAR).v1;
                const float64 fu = convert_bfloat128_to_float128(bu, SW_LINEAR).v1;
                float64_pair_t gup = {(fg * xs) * v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, sw13),
                                      (fu * xs) * v_f32_ld_tnsr_b((int5){I + c0, 0, 0, 0, 0}, sw13)};
                gup = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gup));
                float64 ga = gup.v1, ua = gup.v2;
                if (has_limit) {
                    ga = v_f32_min_b(ga, limit);
                    ua = v_f32_max_b(v_f32_min_b(ua, limit), neg_lim);
                }
                float64 ha = (ga * dm_sigmoid_f32(ga)) * ua;
                if (use_pow2) ha = dm_bf16_round64(ha);
                swd_h[v_idx] = ha;
                amax0 = v_f32_max_b(amax0, v_f32_abs_b(ha));
            }

            const float64 amax = dm_row_max(v_f32_max_b(amax0, amax1));
            const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
            const float64 scale = sc_p.v1;
            const float64 inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, hs, scale, 0, 0);

            const int full_256 = N64 >> 2;
#pragma nounroll
            for (int k = 0; k < full_256; ++k) {
                const int v0 = k << 2;
                float256 sc;
                sc.v1 = swd_h[v0 + 0] * inv_scale;
                sc.v2 = swd_h[v0 + 1] * inv_scale;
                sc.v3 = swd_h[v0 + 2] * inv_scale;
                sc.v4 = swd_h[v0 + 3] * inv_scale;
                const minifloat256 q = v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP);
                v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, hq, q);
            }
            const int rem64 = N64 & 3;
            if (rem64 > 0) {
                const int v0 = full_256 << 2;
                float256 sc = {0};
                sc.v1 = swd_h[v0 + 0] * inv_scale;
                if (rem64 > 1) sc.v2 = swd_h[v0 + 1] * inv_scale;
                if (rem64 > 2) sc.v3 = swd_h[v0 + 2] * inv_scale;
                const minifloat256 q = v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP);
                v_f8_st_tnsr_partial((int5){full_256 << 8, r, 0, 0, 0}, hq, q, (rem64 << 6) - 1, 0);
            }
        }
    }
}
