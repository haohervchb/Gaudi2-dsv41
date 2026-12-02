// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Multi-Mode Fused Attention Glue (qakv_dq_qnorm_kv_scatter + qb_dq_qrope).
//
// Two high-impact fused Attention stages in ONE LUT-free ELF (small_vlm = 0, main@0x0, 0 BF16/FP8 bit errors!):
//
//   Mode 0 (`qakv_dq_qnorm_kv_scatter`):
//     Fuses fp8_dq_add_bf16(S.qa_kv_raw[1792, R]) + rmsnorm_fp8(q_norm[1280]) + kv_norm+RoPE+win_kv_scatter([512])
//     into ONE TPC launch with ZERO intermediate S.qa_kv_dq SRAM round-trip!
//     - c = 0..1279:    dequant(qa_kv_raw, x_scale * qa_kv_s_ilv) -> BF16 -> q_norm RMSNorm -> FP8 quant -> qr_fp8, qr_s
//     - c = 1280..1791: dequant(qa_kv_raw, x_scale * qa_kv_s_ilv) -> BF16 -> kv_norm RMSNorm -> last-64 RoPE -> win_kv[slot, batch]
//     - Grid dim 1 = R (default, flags & 4 == 0) OR grid dim 1 = 2 * R (flags & 4 != 0: even items=Q, odd items=KV
//       for 2x parallelism at R=1, 2, 6!).
//
//   Mode 1 (`qb_dq_qrope`):
//     Fuses fp8_dq_add_bf16(S.q_raw[8192|12288, R]) + Q_RoPE into ONE 16-head-parallel TPC launch!
//     - Grid dim 1 = 16 * R (16 TPCs even at R=1!! 24 TPCs for R>=2!).
//     - Nested HEAD-MAJOR loop (outer head h, inner row r): loads all 8 F32 scale vectors (2 KiB) for head h
//       ONCE into VRF registers with ZERO inner-loop predicates and ZERO qb_s reloads across rows (up to 64x less
//       qb_s HBM traffic at R=96)!
//
// Unified 12-Tensor ABI (dim 0 fastest):
//   0  t_raw        M0: qa_kv_raw BF16 [1792, R]        | M1: q_raw BF16 [8192|12288, R]
//   1  t_row_s      M0: x_scale   F32  [1, R]           | M1: qr_s  F32  [1, R]
//   2  t_col_s      M0: qa_kv_s   F32  [1792] (ilv)     | M1: qb_s  F32  [8192|12288] (ilv)
//   3  t_q_norm_w   M0: q_norm_w  BF16 [1280]           | M1: unused
//   4  t_kv_norm_w  M0: kv_norm_w BF16 [512]            | M1: unused
//   5  t_out0       M0: qr_fp8    F8   [1280, R]        | M1: q_out BF16 [512, 16, R] (or [8192, R])
//   6  t_out1       M0: qr_s      F32  [1, R]           | M1: unused
//   7  t_win_kv     M0: win_kv    BF16 [512, cap, B]    | M1: unused
//   8  t_rope_pos   M0: rope_pos  I32  [R]              | M1: rope_pos I32 [R]
//   9  t_kv_slots   M0: kv_slots  I32  [2, R]           | M1: unused
//   10 t_cos_tab    M0: cos_tab   F32  [32, max_seq]    | M1: cos_tab  F32 [32, max_seq]
//   11 t_sin_tab    M0: sin_tab   F32  [32, max_seq]    | M1: sin_tab  F32 [32, max_seq]
//
// Scalar SRFs:
//   S0 int   mode    (0 = qakv_dq_qnorm_kv_scatter, 1 = qb_dq_qrope)
//   S1 float eps     (1e-20f for DSv4.1-Flash, used in Mode 0)
//   S2 float inv_dq  (1.0f / 1280.0f for DSv4.1-Flash, used in Mode 0)
//   S3 int   flags   (bit 0: use_pow2 [Mode 0];
//                     bit 1: inverse_rope [Mode 0 & 1];
//                     bit 2: split_qkv [Mode 0: grid=2*R, even=Q, odd=KV];
//                     bit 3: skip_kv_scatter [Mode 0: Q path only])
#pragma clang fp contract(off)

#include "direct_math.h"

#define AG_ROPE_WR_HI (SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)
#define AG_MAX_Q_TILES 16  // supports D_q up to 2048 (1280 = 10 tiles)
#define AG_MAX_S_VECS  40  // supports up to 2560 interleaved F32 scales (1792 = 28 vecs = 7 KiB VLM)

__local__ bfloat128 ag_q_cache[AG_MAX_Q_TILES];
__local__ bfloat128 ag_qw_cache[AG_MAX_Q_TILES];
__local__ float64 ag_col_s_cache[AG_MAX_S_VECS];

static inline bfloat128 ag_rope_last64_in_128(bfloat128 tile, float64 cos_hi, float64 sin_hi) {
    const float64_pair_t f = v_convert_bf16_to_f32_all_b(tile);
    float64_pair_t o;
    o.v1 = v_f32_mac_b(-f.v2, sin_hi, f.v1 * cos_hi);
    o.v2 = v_f32_mac_b(f.v2, cos_hi, f.v1 * sin_hi);
    return v_convert_f32_to_bf16_all_b(o);
}

static inline bfloat128 ag_dq_tile128_direct(tensor t_raw, tensor t_col_s, int c, int r, float64 a) {
    const float64_pair_t rv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t_raw));
    const float64 ke = v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t_col_s) * a;
    const float64 ko = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t_col_s) * a;
    float64_pair_t dq = {rv.v1 * ke, rv.v2 * ko};
    return v_convert_f32_to_bf16_all_b(dq);
}

static inline bfloat128 ag_dq_tile128_cached(tensor t_raw, int c, int s_idx, int r, float64 a) {
    const float64_pair_t rv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t_raw));
    const float64 ke = ag_col_s_cache[s_idx] * a;
    const float64 ko = ag_col_s_cache[s_idx + 1] * a;
    float64_pair_t dq = {rv.v1 * ke, rv.v2 * ko};
    return v_convert_f32_to_bf16_all_b(dq);
}

void main(tensor t_raw, tensor t_row_s, tensor t_col_s, tensor t_q_norm_w, tensor t_kv_norm_w,
          tensor t_out0, tensor t_out1, tensor t_win_kv,
          tensor t_rope_pos, tensor t_kv_slots, tensor t_cos_tab, tensor t_sin_tab,
          int mode, float eps, float inv_dq, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int inv_rope = (flags >> 1) & 1;
    const int max_seq = get_dim_size(t_cos_tab, 1);
    const float64 v_one = 1.0f;
    const float64 v_zero = 0.0f;

    if (mode == 1) {
        // ---- Mode 1: 16-Head-Parallel Nested HEAD-MAJOR Fused qb_dq + Q_RoPE ----
        const int R = get_dim_size(t_raw, 1);
        const int out_is_3d = (get_dim_size(t_out0, 0) == 512);
        int cur = start[1];
        const int item_end = end[1];
        int h = (R == 1) ? cur : (cur / R);
        int r = (R == 1) ? 0 : (cur - h * R);

        while (cur < item_end) {
            const int rem_h = R - r;
            const int rem_tot = item_end - cur;
            const int n_r = (rem_h < rem_tot) ? rem_h : rem_tot;
            const int c_base = h << 9;  // h * 512

            // Overlap first rope_pos scalar HBM load with the 8 qb_s vector HBM loads!
            int pos_next = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t_rope_pos));
            const float64 s0e = v_f32_ld_tnsr_b((int5){c_base + 0,   0, 0, 0, 0}, t_col_s);
            const float64 s0o = v_f32_ld_tnsr_b((int5){c_base + 64,  0, 0, 0, 0}, t_col_s);
            const float64 s1e = v_f32_ld_tnsr_b((int5){c_base + 128, 0, 0, 0, 0}, t_col_s);
            const float64 s1o = v_f32_ld_tnsr_b((int5){c_base + 192, 0, 0, 0, 0}, t_col_s);
            const float64 s2e = v_f32_ld_tnsr_b((int5){c_base + 256, 0, 0, 0, 0}, t_col_s);
            const float64 s2o = v_f32_ld_tnsr_b((int5){c_base + 320, 0, 0, 0, 0}, t_col_s);
            const float64 s3e = v_f32_ld_tnsr_b((int5){c_base + 384, 0, 0, 0, 0}, t_col_s);
            const float64 s3o = v_f32_ld_tnsr_b((int5){c_base + 448, 0, 0, 0, 0}, t_col_s);

            int5 ir0 = {c_base + 0,   r, 0, 0, 0}, ir1 = {c_base + 128, r, 0, 0, 0};
            int5 ir2 = {c_base + 256, r, 0, 0, 0}, ir3 = {c_base + 384, r, 0, 0, 0};
            int5 ia  = {0, r, 0, 0, 0};
            int5 io0 = out_is_3d ? (int5){0,   h, r, 0, 0} : (int5){c_base + 0,   r, 0, 0, 0};
            int5 io1 = out_is_3d ? (int5){128, h, r, 0, 0} : (int5){c_base + 128, r, 0, 0, 0};
            int5 io2 = out_is_3d ? (int5){256, h, r, 0, 0} : (int5){c_base + 256, r, 0, 0, 0};
            int5 io3 = out_is_3d ? (int5){384, h, r, 0, 0} : (int5){c_base + 384, r, 0, 0, 0};
            const int5 io_step = out_is_3d ? (int5){0, 0, 1, 0, 0} : (int5){0, 1, 0, 0, 0};

#pragma nounroll
            for (int k = 0; k < n_r; ++k) {
                int pos = pos_next;
                if (k + 1 < n_r) {
                    pos_next = s_i32_ld_g((__global__ int*)gen_addr((int5){r + 1, 0, 0, 0, 0}, t_rope_pos));
                }
                if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;

                const float64 a = v_broadcast_element_f32(v_f32_ld_tnsr_b(ia, t_row_s), 0);
                const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t_cos_tab, 31, 0, 0, v_one);
                float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t_sin_tab, 31, 0, 0, v_zero);
                if (inv_rope) s32 = -s32;

                const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ir0, t_raw));
                const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ir1, t_raw));
                const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ir2, t_raw));
                const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ir3, t_raw));

                const float64 cos_hi = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, AG_ROPE_WR_HI, v_one);
                const float64 sin_hi = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, AG_ROPE_WR_HI, v_zero);

                float64_pair_t d0 = {r0.v1 * (s0e * a), r0.v2 * (s0o * a)};
                float64_pair_t d1 = {r1.v1 * (s1e * a), r1.v2 * (s1o * a)};
                float64_pair_t d2 = {r2.v1 * (s2e * a), r2.v2 * (s2o * a)};
                float64_pair_t d3 = {r3.v1 * (s3e * a), r3.v2 * (s3o * a)};

                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(d0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(d1);
                const bfloat128 b2 = v_convert_f32_to_bf16_all_b(d2);
                const bfloat128 b3 = ag_rope_last64_in_128(v_convert_f32_to_bf16_all_b(d3), cos_hi, sin_hi);

                v_bf16_st_tnsr(io0, t_out0, b0);
                v_bf16_st_tnsr(io1, t_out0, b1);
                v_bf16_st_tnsr(io2, t_out0, b2);
                v_bf16_st_tnsr(io3, t_out0, b3);

                ++r;
                ir0[1] += 1; ir1[1] += 1; ir2[1] += 1; ir3[1] += 1; ia[1] += 1;
                io0 += io_step; io1 += io_step; io2 += io_step; io3 += io_step;
            }
            cur += n_r;
            ++h;
            r = 0;
        }
        return;
    }

    // ---- Mode 0: Fused qakv_dq + q_norm_fp8 + kv_norm_rope_win_scatter ----
    const int use_pow2 = flags & 1;
    const int split_qkv = (flags >> 2) & 1;
    const int skip_kv = (flags >> 3) & 1;
    const int D_q = get_dim_size(t_q_norm_w, 0);   // 1280
    const int D_kv = 512;
    const float inv_dkv = 0.001953125f;            // exact 1.0f / 512.0f
    const int NT_q = D_q >> 7;                     // 10
    const int IV_q = NT_q >> 1;                    // 5
    const int kv_cap = skip_kv ? 0 : get_dim_size(t_win_kv, 1);
    const int kv_B = skip_kv ? 0 : get_dim_size(t_win_kv, 2);

    const int n_items = end[1] - start[1];
    const int cache_scales = (!split_qkv && n_items >= 2) || (split_qkv && n_items >= 4);
    const int n_s_vecs = (D_q + (skip_kv ? 0 : D_kv)) >> 6;  // 28 for 1792

    if (cache_scales) {
        int sv = 0;
#pragma nounroll
        for (; sv + 3 < n_s_vecs; sv += 4) {
            ag_col_s_cache[sv + 0] = v_f32_ld_tnsr_b((int5){(sv + 0) << 6, 0, 0, 0, 0}, t_col_s);
            ag_col_s_cache[sv + 1] = v_f32_ld_tnsr_b((int5){(sv + 1) << 6, 0, 0, 0, 0}, t_col_s);
            ag_col_s_cache[sv + 2] = v_f32_ld_tnsr_b((int5){(sv + 2) << 6, 0, 0, 0, 0}, t_col_s);
            ag_col_s_cache[sv + 3] = v_f32_ld_tnsr_b((int5){(sv + 3) << 6, 0, 0, 0, 0}, t_col_s);
        }
        for (; sv < n_s_vecs; ++sv) {
            ag_col_s_cache[sv] = v_f32_ld_tnsr_b((int5){sv << 6, 0, 0, 0, 0}, t_col_s);
        }
    }

    int qw_loaded = 0;
    int kw_loaded = 0;
    bfloat128 kw0 = 0, kw1 = 0, kw2 = 0, kw3 = 0;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = split_qkv ? (item >> 1) : item;
        const int do_q = split_qkv ? ((item & 1) == 0) : 1;
        const int do_kv = (!skip_kv) && (split_qkv ? ((item & 1) == 1) : 1);

        const float64 a = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t_row_s), 0);

        if (do_q) {
            float128 sq0 = {0}, sq1 = {0};
            float64 mx0 = 0.0f, mx1 = 0.0f;

#pragma nounroll
            for (int k = 0; k < IV_q; ++k) {
                const int t = k << 1;
                const int c0 = t << 7;
                const int c1 = c0 + 128;
                const bfloat128 b0 = cache_scales
                    ? ag_dq_tile128_cached(t_raw, c0, t << 1, r, a)
                    : ag_dq_tile128_direct(t_raw, t_col_s, c0, r, a);
                const bfloat128 b1 = cache_scales
                    ? ag_dq_tile128_cached(t_raw, c1, (t + 1) << 1, r, a)
                    : ag_dq_tile128_direct(t_raw, t_col_s, c1, r, a);

                bfloat128 w0, w1;
                if (!qw_loaded) {
                    w0 = v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, t_q_norm_w);
                    w1 = v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, t_q_norm_w);
                    ag_qw_cache[t] = w0;
                    ag_qw_cache[t + 1] = w1;
                } else {
                    w0 = ag_qw_cache[t];
                    w1 = ag_qw_cache[t + 1];
                }

                sq0 = v_bf16_mac_acc32_b(b0, b0, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(b1, b1, sq1, (e_no_negation) << 1);
                ag_q_cache[t] = b0;
                ag_q_cache[t + 1] = b1;

                const float64_pair_t fb0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t fw0 = v_convert_bf16_to_f32_all_b(w0);
                const float64_pair_t fb1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t fw1 = v_convert_bf16_to_f32_all_b(w1);
                mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(fb0.v1 * fw0.v1), v_f32_abs_b(fb0.v2 * fw0.v2)));
                mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_abs_b(fb1.v1 * fw1.v1), v_f32_abs_b(fb1.v2 * fw1.v2)));
            }
            qw_loaded = 1;

            float64 sum_sq = (sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2);
            float64 mx_v = v_f32_max_b(mx0, mx1);
            DM_ROW_SUM_MAX2(sum_sq, mx_v);
            const float64 rrms = dm_rsqrt(v_f32_mac_b(sum_sq, inv_dq, (float64)eps));
            const float64 amax = dm_bf16_round64(mx_v * rrms);
            const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
            const float64 scale = sc_p.v1;
            const float64 inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t_out1, scale, 0, 0);

            const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_scale, inv_scale});
#pragma nounroll
            for (int k = 0; k < IV_q; ++k) {
                const int c0 = k << 8;
                float64_pair_t x0 = v_convert_bf16_to_f32_all_b(ag_q_cache[k << 1]);
                const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(ag_qw_cache[k << 1]);
                float64_pair_t x1 = v_convert_bf16_to_f32_all_b(ag_q_cache[(k << 1) + 1]);
                const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(ag_qw_cache[(k << 1) + 1]);

                x0.v1 = (x0.v1 * rrms) * w0.v1;
                x0.v2 = (x0.v2 * rrms) * w0.v2;
                x1.v1 = (x1.v1 * rrms) * w1.v1;
                x1.v2 = (x1.v2 * rrms) * w1.v2;

                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(x0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(x1);
                minifloat256 q8;
                if (use_pow2) {
                    q8 = dm_bf16_pair_to_f8_256(v_bf16_mul_b(b0, inv_bf), v_bf16_mul_b(b1, inv_bf));
                } else {
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
                    q8 = dm_f32_interleaved_to_f8_256(
                        f0.v1 * inv_scale, f0.v2 * inv_scale, f1.v1 * inv_scale, f1.v2 * inv_scale);
                }
                v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, t_out0, q8);
            }
        }

        if (do_kv) {
            const int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, t_kv_slots));
            if ((unsigned int)slot < (unsigned int)kv_cap) {
                const int batch = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, t_kv_slots));
                if ((unsigned int)batch < (unsigned int)kv_B) {
                    if (!kw_loaded) {
                        kw0 = v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, t_kv_norm_w);
                        kw1 = v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, t_kv_norm_w);
                        kw2 = v_bf16_ld_tnsr_b((int5){256, 0, 0, 0, 0}, t_kv_norm_w);
                        kw3 = v_bf16_ld_tnsr_b((int5){384, 0, 0, 0, 0}, t_kv_norm_w);
                        kw_loaded = 1;
                    }
                    int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t_rope_pos));
                    if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;
                    const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t_cos_tab, 31, 0, 0, v_one);
                    float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t_sin_tab, 31, 0, 0, v_zero);
                    if (inv_rope) s32 = -s32;

                    bfloat128 k0, k1, k2, k3;
                    if (cache_scales) {
                        const int sb = D_q >> 6;
                        k0 = ag_dq_tile128_cached(t_raw, D_q + 0,   sb + 0, r, a);
                        k1 = ag_dq_tile128_cached(t_raw, D_q + 128, sb + 2, r, a);
                        k2 = ag_dq_tile128_cached(t_raw, D_q + 256, sb + 4, r, a);
                        k3 = ag_dq_tile128_cached(t_raw, D_q + 384, sb + 6, r, a);
                    } else {
                        k0 = ag_dq_tile128_direct(t_raw, t_col_s, D_q + 0,   r, a);
                        k1 = ag_dq_tile128_direct(t_raw, t_col_s, D_q + 128, r, a);
                        k2 = ag_dq_tile128_direct(t_raw, t_col_s, D_q + 256, r, a);
                        k3 = ag_dq_tile128_direct(t_raw, t_col_s, D_q + 384, r, a);
                    }

                    float128 sq0 = {0}, sq1 = {0};
                    sq0 = v_bf16_mac_acc32_b(k0, k0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(k1, k1, sq1, (e_no_negation) << 1);
                    sq0 = v_bf16_mac_acc32_b(k2, k2, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(k3, k3, sq1, (e_no_negation) << 1);
                    const float64 rrms = dm_rsqrt(dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2)) * inv_dkv + eps);

                    const float64 cos_hi = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, AG_ROPE_WR_HI, v_one);
                    const float64 sin_hi = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, AG_ROPE_WR_HI, v_zero);

                    float64_pair_t f0 = v_convert_bf16_to_f32_all_b(k0);
                    float64_pair_t f1 = v_convert_bf16_to_f32_all_b(k1);
                    float64_pair_t f2 = v_convert_bf16_to_f32_all_b(k2);
                    float64_pair_t f3 = v_convert_bf16_to_f32_all_b(k3);
                    const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(kw0);
                    const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(kw1);
                    const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(kw2);
                    const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(kw3);

                    f0.v1 = (f0.v1 * rrms) * w0.v1; f0.v2 = (f0.v2 * rrms) * w0.v2;
                    f1.v1 = (f1.v1 * rrms) * w1.v1; f1.v2 = (f1.v2 * rrms) * w1.v2;
                    f2.v1 = (f2.v1 * rrms) * w2.v1; f2.v2 = (f2.v2 * rrms) * w2.v2;
                    f3.v1 = (f3.v1 * rrms) * w3.v1; f3.v2 = (f3.v2 * rrms) * w3.v2;

                    const bfloat128 n0 = v_convert_f32_to_bf16_all_b(f0);
                    const bfloat128 n1 = v_convert_f32_to_bf16_all_b(f1);
                    const bfloat128 n2 = v_convert_f32_to_bf16_all_b(f2);
                    const bfloat128 n3 = ag_rope_last64_in_128(v_convert_f32_to_bf16_all_b(f3), cos_hi, sin_hi);

                    v_bf16_st_tnsr((int5){0,   slot, batch, 0, 0}, t_win_kv, n0);
                    v_bf16_st_tnsr((int5){128, slot, batch, 0, 0}, t_win_kv, n1);
                    v_bf16_st_tnsr((int5){256, slot, batch, 0, 0}, t_win_kv, n2);
                    v_bf16_st_tnsr((int5){384, slot, batch, 0, 0}, t_win_kv, n3);
                }
            }
        }
    }
}
