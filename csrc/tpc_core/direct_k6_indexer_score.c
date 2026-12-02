// Direct-SCAL Standalone TPC-C Kernel: Sparse K6 Indexer ReLU + Head-Weighted Score Reduction.
//
// Standalone Direct-SCAL port of pf_device/kernels/pf_headsum.c matching DeepSeek-V4.1-Flash Indexer.forward
// (engine_snap/model.py:701-709):
//   out[r, c] = bf16( sum_{h=0..H-1} fp32( bf16( relu(dots[r, h, c]) * (w[r, h] * w_scale) ) ) )
// with optional:
//   - Causal reach mask (flags & 1): columns c >= valid_len[r] are masked to -inf (0xff80)
//   - On-the-fly BF16 -> strictly order-preserving U16 key conversion (flags & 2), feeding directly
//     into direct_k6_threshold_emit (flags = 3) with zero redundant reads/conversions!
//   - Optional weight scaling by SRF w_scale (flags & 4, e.g. 128^-0.5 * 32^-0.5 = 0.015625f)
//   - Column partitioning via SRF n_parts >= 1 for full 24-TPC saturation at C1 (R = 6, n_parts = 4)
//     as well as long-context prefill (R = 128..8192, n_parts = 1).
//
// Uses zero-shuffle interleaved v_convert_bf16_to_f32_all_b / v_convert_f32_to_bf16_all_b (saving 256
// vector shuffles per 512 columns vs SW_LINEAR while preserving bit-exact per-lane FP32 head-sum order!).
//
// Tensors (dim 0 fastest):
//   0 dots       BF16     [L, H, R]  raw indexer Q @ K^T scores (H = 32 for DSv4.1-Flash)
//   1 wts        BF16     [H, R]     per-head indexer weights (pre-scaled or raw if flags & 4)
//   2 valid_len  I32      [R]        reachable compressed KV length per row (unread when !(flags & 1))
//   3 out        BF16/U16 [L, R]     reduced scores (BF16 if !(flags & 2), order-preserving U16 if flags & 2)
// Scalar SRFs:
//   S0 float w_scale  (e.g. 0.015625f = 1/64 when flags & 4; ignored when !(flags & 4))
//   S1 int flags      (bit 0: apply_reach_mask; bit 1: emit_u16_keys; bit 2: scale_wts)
//   S2 int n_parts    (>= 1; column chunks per row; work_items = R * n_parts)
// Index space: dim 1 = item [0..R * n_parts) -> DirectPlan::add_tpc(isa, tensors, srfs, R * n_parts, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 k6s_w_cache[64];  // Up to 64 heads pre-loaded & pre-scaled once per row (16 KiB VLM)

static inline bfloat128 k6s_finalize_tile(float64 ev, float64 od, int c, int len,
                                          int apply_mask, int emit_u16,
                                          short128 col_i16, ushort128 ninf_u16) {
    float64_pair_t p;
    p.v1 = ev;
    p.v2 = od;
    bfloat128 o = v_convert_f32_to_bf16_all_b(p);
    if (apply_mask || emit_u16) {
        ushort128 u = *((ushort128*)&o);
        if (apply_mask) {
            int k = len - c;
            k = k < 0 ? 0 : (k > 128 ? 128 : k);
            u = v_u16_sel_less_i16_b(col_i16, (short)k, u, ninf_u16);
        }
        if (emit_u16) {
            const short128 s = *((const short128*)&u);
            const short128 sg = s >> 15;
            const ushort128 mask = (*((const ushort128*)&sg)) | (unsigned short)0x8000u;
            u = u ^ mask;
        }
        o = *((bfloat128*)&u);
    }
    return o;
}

void main(tensor dots, tensor wts, tensor valid_len, tensor out,
          float w_scale, int flags, int n_parts) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int L = get_dim_size(dots, 0);
    const int H = get_dim_size(dots, 1);
    const int apply_mask = flags & 1;
    const int emit_u16 = (flags >> 1) & 1;
    const int scale_wts = (flags >> 2) & 1;
    const int use_fma = (flags >> 3) & 1;
    const int parts = (n_parts > 1) ? n_parts : 1;

    const bfloat128 zero_bf = 0;
    const short128 col_i16 = convert_ushort128_to_short128(read_lane_id_2b_b(), 0);
    const ushort128 ninf_u16 = (unsigned short)0xff80u;
    float64_pair_t wsp;
    wsp.v1 = (float64)(scale_wts ? w_scale : 1.0f);
    wsp.v2 = wsp.v1;
    const bfloat128 w_scale_bf = v_convert_f32_to_bf16_all_b(wsp);

    const int total_tiles128 = (L + 127) >> 7;
    const int cache_w = (H <= 64);
    const ushort128 masked_out_u16 = emit_u16 ? (unsigned short)0x007fu : ninf_u16;
    const bfloat128 masked_out_bf = *((const bfloat128*)&masked_out_u16);
    int prev_r = -1;
    int len = L;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = (parts == 1) ? item : (item / parts);
        const int part = (parts == 1) ? 0 : (item - r * parts);

        const int t_beg = (total_tiles128 * part) / parts;
        const int t_end = (total_tiles128 * (part + 1)) / parts;
        if (t_beg >= t_end) continue;

        if (r != prev_r) {
            len = apply_mask
                ? s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, valid_len))
                : L;
            if (cache_w) {
                for (int h = 0; h < H; ++h) {
                    bfloat128 w = v_bf16_ld_g((__global__ void*)gen_addr((int5){h, r, 0, 0, 0}, wts));
                    if (scale_wts) w = v_bf16_mul_b(w, w_scale_bf);
                    k6s_w_cache[h] = w;
                }
            }
            prev_r = r;
        }

        int t = t_beg;

        // Fast 512-column (4 x 128) vector tile loop
        if (use_fma && cache_w && ((H & 1) == 0)) {
#pragma nounroll
            for (; t + 4 <= t_end && ((t + 4) << 7) <= L; t += 4) {
                const int c0 = t << 7;
                const int c1 = c0 + 128;
                const int c2 = c0 + 256;
                const int c3 = c0 + 384;

                if (apply_mask && c0 >= len) {
                    v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out, masked_out_bf);
                    v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out, masked_out_bf);
                    v_bf16_st_tnsr((int5){c2, r, 0, 0, 0}, out, masked_out_bf);
                    v_bf16_st_tnsr((int5){c3, r, 0, 0, 0}, out, masked_out_bf);
                    continue;
                }

                float128 f0 = {0}, f1 = {0}, f2 = {0}, f3 = {0};

#pragma nounroll
                for (int h = 0; h < H; h += 2) {
                    const bfloat128 wa = k6s_w_cache[h];
                    const bfloat128 wb = k6s_w_cache[h + 1];

                    const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){c0, h, r, 0, 0}, dots);
                    const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){c1, h, r, 0, 0}, dots);
                    const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){c2, h, r, 0, 0}, dots);
                    const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){c3, h, r, 0, 0}, dots);
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0, h + 1, r, 0, 0}, dots);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c1, h + 1, r, 0, 0}, dots);
                    const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c2, h + 1, r, 0, 0}, dots);
                    const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c3, h + 1, r, 0, 0}, dots);

                    const bfloat128 ra0 = v_bf16_max_b(a0, zero_bf);
                    const bfloat128 ra1 = v_bf16_max_b(a1, zero_bf);
                    const bfloat128 ra2 = v_bf16_max_b(a2, zero_bf);
                    const bfloat128 ra3 = v_bf16_max_b(a3, zero_bf);
                    const bfloat128 rb0 = v_bf16_max_b(b0, zero_bf);
                    const bfloat128 rb1 = v_bf16_max_b(b1, zero_bf);
                    const bfloat128 rb2 = v_bf16_max_b(b2, zero_bf);
                    const bfloat128 rb3 = v_bf16_max_b(b3, zero_bf);

                    f0 = v_bf16_mac_acc32_b(ra0, wa, f0, 0);
                    f1 = v_bf16_mac_acc32_b(ra1, wa, f1, 0);
                    f2 = v_bf16_mac_acc32_b(ra2, wa, f2, 0);
                    f3 = v_bf16_mac_acc32_b(ra3, wa, f3, 0);
                    f0 = v_bf16_mac_acc32_b(rb0, wb, f0, 0);
                    f1 = v_bf16_mac_acc32_b(rb1, wb, f1, 0);
                    f2 = v_bf16_mac_acc32_b(rb2, wb, f2, 0);
                    f3 = v_bf16_mac_acc32_b(rb3, wb, f3, 0);
                }

                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out,
                               k6s_finalize_tile(f0.v1, f0.v2, c0, len, apply_mask, emit_u16, col_i16, ninf_u16));
                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out,
                               k6s_finalize_tile(f1.v1, f1.v2, c1, len, apply_mask, emit_u16, col_i16, ninf_u16));
                v_bf16_st_tnsr((int5){c2, r, 0, 0, 0}, out,
                               k6s_finalize_tile(f2.v1, f2.v2, c2, len, apply_mask, emit_u16, col_i16, ninf_u16));
                v_bf16_st_tnsr((int5){c3, r, 0, 0, 0}, out,
                               k6s_finalize_tile(f3.v1, f3.v2, c3, len, apply_mask, emit_u16, col_i16, ninf_u16));
            }
        } else {
#pragma nounroll
            for (; t + 4 <= t_end && ((t + 4) << 7) <= L; t += 4) {
                const int c0 = t << 7;
                const int c1 = c0 + 128;
                const int c2 = c0 + 256;
                const int c3 = c0 + 384;

                float64 e0 = 0.0f, o0 = 0.0f;
                float64 e1 = 0.0f, o1 = 0.0f;
                float64 e2 = 0.0f, o2 = 0.0f;
                float64 e3 = 0.0f, o3 = 0.0f;

#pragma nounroll
                for (int h = 0; h < H; ++h) {
                    bfloat128 w;
                    if (cache_w) {
                        w = k6s_w_cache[h];
                    } else {
                        w = v_bf16_ld_g((__global__ void*)gen_addr((int5){h, r, 0, 0, 0}, wts));
                        if (scale_wts) w = v_bf16_mul_b(w, w_scale_bf);
                    }

                    const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){c0, h, r, 0, 0}, dots);
                    const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){c1, h, r, 0, 0}, dots);
                    const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){c2, h, r, 0, 0}, dots);
                    const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){c3, h, r, 0, 0}, dots);

                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_mul_b(v_bf16_max_b(d0, zero_bf), w));
                    const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(v_bf16_mul_b(v_bf16_max_b(d1, zero_bf), w));
                    const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(v_bf16_mul_b(v_bf16_max_b(d2, zero_bf), w));
                    const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(v_bf16_mul_b(v_bf16_max_b(d3, zero_bf), w));

                    e0 = v_f32_add_b(e0, p0.v1); o0 = v_f32_add_b(o0, p0.v2);
                    e1 = v_f32_add_b(e1, p1.v1); o1 = v_f32_add_b(o1, p1.v2);
                    e2 = v_f32_add_b(e2, p2.v1); o2 = v_f32_add_b(o2, p2.v2);
                    e3 = v_f32_add_b(e3, p3.v1); o3 = v_f32_add_b(o3, p3.v2);
                }

                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out,
                               k6s_finalize_tile(e0, o0, c0, len, apply_mask, emit_u16, col_i16, ninf_u16));
                v_bf16_st_tnsr((int5){c1, r, 0, 0, 0}, out,
                               k6s_finalize_tile(e1, o1, c1, len, apply_mask, emit_u16, col_i16, ninf_u16));
                v_bf16_st_tnsr((int5){c2, r, 0, 0, 0}, out,
                               k6s_finalize_tile(e2, o2, c2, len, apply_mask, emit_u16, col_i16, ninf_u16));
                v_bf16_st_tnsr((int5){c3, r, 0, 0, 0}, out,
                               k6s_finalize_tile(e3, o3, c3, len, apply_mask, emit_u16, col_i16, ninf_u16));
            }
        }

        // Remaining 1..3 tiles (and partial final tile if L % 128 != 0)
#pragma nounroll
        for (; t < t_end; ++t) {
            const int c0 = t << 7;
            const int rem = L - c0;
            const int full = (rem >= 128);
            float128 f0 = {0};

#pragma nounroll
            for (int h = 0; h < H; ++h) {
                bfloat128 w;
                if (cache_w) {
                    w = k6s_w_cache[h];
                } else {
                    w = v_bf16_ld_g((__global__ void*)gen_addr((int5){h, r, 0, 0, 0}, wts));
                    if (scale_wts) w = v_bf16_mul_b(w, w_scale_bf);
                }

                const bfloat128 d0 = full
                    ? v_bf16_ld_tnsr_b((int5){c0, h, r, 0, 0}, dots)
                    : v_bf16_ld_tnsr_partial_b((int5){c0, h, r, 0, 0}, dots, rem - 1, 0, 0, zero_bf);
                if (use_fma) {
                    f0 = v_bf16_mac_acc32_b(v_bf16_max_b(d0, zero_bf), w, f0, 0);
                } else {
                    const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(v_bf16_mul_b(v_bf16_max_b(d0, zero_bf), w));
                    f0.v1 = v_f32_add_b(f0.v1, p0.v1);
                    f0.v2 = v_f32_add_b(f0.v2, p0.v2);
                }
            }

            const bfloat128 res = k6s_finalize_tile(f0.v1, f0.v2, c0, len, apply_mask, emit_u16, col_i16, ninf_u16);
            if (full) {
                v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out, res);
            } else {
                v_bf16_st_tnsr_partial((int5){c0, r, 0, 0, 0}, out, res, rem - 1, 0);
            }
        }
    }
}
