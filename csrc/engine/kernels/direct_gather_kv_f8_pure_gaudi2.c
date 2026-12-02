// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Pre-Quantized Static-FP8 Compressed KV + Pipelined Pure-FP8 Gather
// (`direct_gather_kv_f8_pure_gaudi2.c`).
//
// Eliminates redundant BF16 HBM read bandwidth and repeated BF16->F32->FP8 conversions:
//   - op 0 (`quant_comp_bf16_to_f8`): Quantizes `comp_kv[0..n_rows) BF16 [512, cap]` -> `comp_kv_f8 F8 [512, cap]`
//     once per KV pool (static scale 0.25f).
//   - op 2 (`stage_comp_f8_sram`): 24-TPC 2x-unrolled sequential stream copy `comp_kv_f8` HBM -> SRAM.
//   - op 1 (`gather_kv_f8_pure`): Parallel per-part vectorized BF16 `sel_mask` generation + 2-stage
//     software-pipelined 8-row SLM-prefetched pure-FP8 gather.
//
// 100% LUT-free (`small_vlm = 0`).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ int gkv_idx[128];  // 512 B SLM index prefetch buffer

static inline __attribute__((always_inline)) minifloat256 gkv_bf16_256_to_f8(
    bfloat128 v0, bfloat128 v1, float scale) {
    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v0);
    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v1);
    return dm_f32_interleaved_to_f8_256(f0.v1 * scale, f0.v2 * scale, f1.v1 * scale, f1.v2 * scale);
}

static inline __attribute__((always_inline)) void gkv_copy_one_f8(
    tensor t0, tensor t2, int src, int k, int r, minifloat256 z_f8) {
    if (src >= 0) {
        const minifloat256 v0 = v_f8_ld_tnsr_b((int5){0, src, 0, 0, 0}, t0);
        const minifloat256 v1 = v_f8_ld_tnsr_b((int5){256, src, 0, 0, 0}, t0);
        v_f8_st_tnsr((int5){0, k, r, 0, 0}, t2, v0);
        v_f8_st_tnsr((int5){256, k, r, 0, 0}, t2, v1);
    } else {
        v_f8_st_tnsr((int5){0, k, r, 0, 0}, t2, z_f8);
        v_f8_st_tnsr((int5){256, k, r, 0, 0}, t2, z_f8);
    }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4,
          int mode, int n_rows_srf, float scale) {
    (void)t4;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int op = mode & 0xff;
    const int m_arg = mode >> 8;

    if (op == 0) {
        const int n_rows = n_rows_srf;
        const int tid = start[1];
        if (tid < 0 || tid >= 24 || n_rows <= 0) return;
        if (scale == 0.25f) {
            const float64 sc_f = 0.25f;
            const bfloat128 sc_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){sc_f, sc_f});
#pragma nounroll
            for (int r = tid; r < n_rows; r += 24) {
                const bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0,   r, 0, 0, 0}, t0), sc_bf);
                const bfloat128 v1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, t0), sc_bf);
                const bfloat128 v2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, t0), sc_bf);
                const bfloat128 v3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, t0), sc_bf);
                v_f8_st_tnsr((int5){0,   r, 0, 0, 0}, t1, dm_bf16_pair_to_f8_256(v0, v1));
                v_f8_st_tnsr((int5){256, r, 0, 0, 0}, t1, dm_bf16_pair_to_f8_256(v2, v3));
            }
            return;
        }
#pragma nounroll
        for (int r = tid; r < n_rows; r += 24) {
            const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, r, 0, 0, 0}, t0);
            const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, t0);
            const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, t0);
            const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, t0);
            v_f8_st_tnsr((int5){0, r, 0, 0, 0}, t1, gkv_bf16_256_to_f8(v0, v1, scale));
            v_f8_st_tnsr((int5){256, r, 0, 0, 0}, t1, gkv_bf16_256_to_f8(v2, v3, scale));
        }
        return;
    }

    if (op == 2) {
        // Fast 24-TPC 2x-unrolled sequential stream copy of comp_kv_f8 [512, n_rows] HBM -> SRAM
        const int n_rows = n_rows_srf;
        const int tid = start[1];
        if (tid < 0 || tid >= 24 || n_rows <= 0) return;
        int r = tid;
#pragma nounroll
        for (; r + 24 < n_rows; r += 48) {
            const minifloat256 a0 = v_f8_ld_tnsr_b((int5){0,   r,      0, 0, 0}, t0);
            const minifloat256 a1 = v_f8_ld_tnsr_b((int5){256, r,      0, 0, 0}, t0);
            const minifloat256 b0 = v_f8_ld_tnsr_b((int5){0,   r + 24, 0, 0, 0}, t0);
            const minifloat256 b1 = v_f8_ld_tnsr_b((int5){256, r + 24, 0, 0, 0}, t0);
            v_f8_st_tnsr((int5){0,   r,      0, 0, 0}, t1, a0);
            v_f8_st_tnsr((int5){256, r,      0, 0, 0}, t1, a1);
            v_f8_st_tnsr((int5){0,   r + 24, 0, 0, 0}, t1, b0);
            v_f8_st_tnsr((int5){256, r + 24, 0, 0, 0}, t1, b1);
        }
        if (r < n_rows) {
            const minifloat256 a0 = v_f8_ld_tnsr_b((int5){0,   r, 0, 0, 0}, t0);
            const minifloat256 a1 = v_f8_ld_tnsr_b((int5){256, r, 0, 0, 0}, t0);
            v_f8_st_tnsr((int5){0,   r, 0, 0, 0}, t1, a0);
            v_f8_st_tnsr((int5){256, r, 0, 0, 0}, t1, a1);
        }
        return;
    }

    if (op == 1) {
        const int K = get_dim_size(t1, 0);
        const int parts = (m_arg > 1) ? m_arg : 1;
        const minifloat256 z_f8 = (minifloat256)0;

        for (int item = start[1]; item < end[1]; ++item) {
            const int r = (parts == 1) ? item : (item / parts);
            const int p = (parts == 1) ? 0 : (item - r * parts);
            const int k_beg = (K * p) / parts;
            const int k_end = (K * (p + 1)) / parts;

            // Non-blocking scalar L1 D$ prefetch of idx_topk cache lines (64B = 16 ints)
#pragma nounroll
            for (int kp = k_beg; kp < k_end; kp += 16) {
                prefetch(gen_addr((int5){kp, r, 0, 0, 0}, t1), 0, 1, 0);
            }

            // Parallel per-part vectorized BF16 sel_mask store
            for (int km = k_beg; km + 127 < k_end; km += 128) {
                const int64 i0 = v_i32_ld_tnsr_b((int5){km, r, 0, 0, 0}, t1);
                const int64 i1 = v_i32_ld_tnsr_b((int5){km + 64, r, 0, 0, 0}, t1);
                const uint64 m0 = v_u32_sel_less_i32_b(i0, 0, (uint64)0xff80u, (uint64)0u);
                const uint64 m1 = v_u32_sel_less_i32_b(i1, 0, (uint64)0xff80u, (uint64)0u);
                const ushort128 mv = convert_uint128_to_ushort128((uint128){m0, m1}, SW_LINEAR);
                v_u16_st_tnsr((int5){km, r, 0, 0, 0}, t3, mv);
            }

            // Preload up to 128 indices into 1-cycle SLM + 2-stage software-pipelined 8-row gather
            const int n_k = k_end - k_beg;
            if (n_k <= 128 && (n_k & 7) == 0 && n_k >= 16) {
                int all_or = 0;
#pragma nounroll
                for (int j = 0; j < n_k; j += 8) {
                    const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k_beg + j + 0, r, 0, 0, 0}, t1));
                    const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k_beg + j + 1, r, 0, 0, 0}, t1));
                    const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){k_beg + j + 2, r, 0, 0, 0}, t1));
                    const int s3 = s_i32_ld_g((__global__ int*)gen_addr((int5){k_beg + j + 3, r, 0, 0, 0}, t1));
                    const int s4 = s_i32_ld_g((__global__ int*)gen_addr((int5){k_beg + j + 4, r, 0, 0, 0}, t1));
                    const int s5 = s_i32_ld_g((__global__ int*)gen_addr((int5){k_beg + j + 5, r, 0, 0, 0}, t1));
                    const int s6 = s_i32_ld_g((__global__ int*)gen_addr((int5){k_beg + j + 6, r, 0, 0, 0}, t1));
                    const int s7 = s_i32_ld_g((__global__ int*)gen_addr((int5){k_beg + j + 7, r, 0, 0, 0}, t1));
                    gkv_idx[j + 0] = s0; gkv_idx[j + 1] = s1; gkv_idx[j + 2] = s2; gkv_idx[j + 3] = s3;
                    gkv_idx[j + 4] = s4; gkv_idx[j + 5] = s5; gkv_idx[j + 6] = s6; gkv_idx[j + 7] = s7;
                    all_or |= (s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7);
                }
                if (all_or >= 0) {
                    int s0 = gkv_idx[0], s1 = gkv_idx[1], s2 = gkv_idx[2], s3 = gkv_idx[3];
                    int s4 = gkv_idx[4], s5 = gkv_idx[5], s6 = gkv_idx[6], s7 = gkv_idx[7];
                    minifloat256 a0 = v_f8_ld_tnsr_b((int5){0,   s0, 0, 0, 0}, t0);
                    minifloat256 a1 = v_f8_ld_tnsr_b((int5){256, s0, 0, 0, 0}, t0);
                    minifloat256 b0 = v_f8_ld_tnsr_b((int5){0,   s1, 0, 0, 0}, t0);
                    minifloat256 b1 = v_f8_ld_tnsr_b((int5){256, s1, 0, 0, 0}, t0);
                    minifloat256 c0 = v_f8_ld_tnsr_b((int5){0,   s2, 0, 0, 0}, t0);
                    minifloat256 c1 = v_f8_ld_tnsr_b((int5){256, s2, 0, 0, 0}, t0);
                    minifloat256 d0 = v_f8_ld_tnsr_b((int5){0,   s3, 0, 0, 0}, t0);
                    minifloat256 d1 = v_f8_ld_tnsr_b((int5){256, s3, 0, 0, 0}, t0);
                    minifloat256 e0 = v_f8_ld_tnsr_b((int5){0,   s4, 0, 0, 0}, t0);
                    minifloat256 e1 = v_f8_ld_tnsr_b((int5){256, s4, 0, 0, 0}, t0);
                    minifloat256 f0 = v_f8_ld_tnsr_b((int5){0,   s5, 0, 0, 0}, t0);
                    minifloat256 f1 = v_f8_ld_tnsr_b((int5){256, s5, 0, 0, 0}, t0);
                    minifloat256 g0 = v_f8_ld_tnsr_b((int5){0,   s6, 0, 0, 0}, t0);
                    minifloat256 g1 = v_f8_ld_tnsr_b((int5){256, s6, 0, 0, 0}, t0);
                    minifloat256 h0 = v_f8_ld_tnsr_b((int5){0,   s7, 0, 0, 0}, t0);
                    minifloat256 h1 = v_f8_ld_tnsr_b((int5){256, s7, 0, 0, 0}, t0);
#pragma nounroll
                    for (int j = 8; j < n_k; j += 8) {
                        const int kp = k_beg + j - 8;
                        s0 = gkv_idx[j + 0]; s1 = gkv_idx[j + 1]; s2 = gkv_idx[j + 2]; s3 = gkv_idx[j + 3];
                        s4 = gkv_idx[j + 4]; s5 = gkv_idx[j + 5]; s6 = gkv_idx[j + 6]; s7 = gkv_idx[j + 7];
                        const minifloat256 na0 = v_f8_ld_tnsr_b((int5){0,   s0, 0, 0, 0}, t0);
                        const minifloat256 na1 = v_f8_ld_tnsr_b((int5){256, s0, 0, 0, 0}, t0);
                        const minifloat256 nb0 = v_f8_ld_tnsr_b((int5){0,   s1, 0, 0, 0}, t0);
                        const minifloat256 nb1 = v_f8_ld_tnsr_b((int5){256, s1, 0, 0, 0}, t0);
                        const minifloat256 nc0 = v_f8_ld_tnsr_b((int5){0,   s2, 0, 0, 0}, t0);
                        const minifloat256 nc1 = v_f8_ld_tnsr_b((int5){256, s2, 0, 0, 0}, t0);
                        const minifloat256 nd0 = v_f8_ld_tnsr_b((int5){0,   s3, 0, 0, 0}, t0);
                        const minifloat256 nd1 = v_f8_ld_tnsr_b((int5){256, s3, 0, 0, 0}, t0);
                        const minifloat256 ne0 = v_f8_ld_tnsr_b((int5){0,   s4, 0, 0, 0}, t0);
                        const minifloat256 ne1 = v_f8_ld_tnsr_b((int5){256, s4, 0, 0, 0}, t0);
                        const minifloat256 nf0 = v_f8_ld_tnsr_b((int5){0,   s5, 0, 0, 0}, t0);
                        const minifloat256 nf1 = v_f8_ld_tnsr_b((int5){256, s5, 0, 0, 0}, t0);
                        const minifloat256 ng0 = v_f8_ld_tnsr_b((int5){0,   s6, 0, 0, 0}, t0);
                        const minifloat256 ng1 = v_f8_ld_tnsr_b((int5){256, s6, 0, 0, 0}, t0);
                        const minifloat256 nh0 = v_f8_ld_tnsr_b((int5){0,   s7, 0, 0, 0}, t0);
                        const minifloat256 nh1 = v_f8_ld_tnsr_b((int5){256, s7, 0, 0, 0}, t0);
                        v_f8_st_tnsr((int5){0,   kp + 0, r, 0, 0}, t2, a0);
                        v_f8_st_tnsr((int5){256, kp + 0, r, 0, 0}, t2, a1);
                        v_f8_st_tnsr((int5){0,   kp + 1, r, 0, 0}, t2, b0);
                        v_f8_st_tnsr((int5){256, kp + 1, r, 0, 0}, t2, b1);
                        v_f8_st_tnsr((int5){0,   kp + 2, r, 0, 0}, t2, c0);
                        v_f8_st_tnsr((int5){256, kp + 2, r, 0, 0}, t2, c1);
                        v_f8_st_tnsr((int5){0,   kp + 3, r, 0, 0}, t2, d0);
                        v_f8_st_tnsr((int5){256, kp + 3, r, 0, 0}, t2, d1);
                        v_f8_st_tnsr((int5){0,   kp + 4, r, 0, 0}, t2, e0);
                        v_f8_st_tnsr((int5){256, kp + 4, r, 0, 0}, t2, e1);
                        v_f8_st_tnsr((int5){0,   kp + 5, r, 0, 0}, t2, f0);
                        v_f8_st_tnsr((int5){256, kp + 5, r, 0, 0}, t2, f1);
                        v_f8_st_tnsr((int5){0,   kp + 6, r, 0, 0}, t2, g0);
                        v_f8_st_tnsr((int5){256, kp + 6, r, 0, 0}, t2, g1);
                        v_f8_st_tnsr((int5){0,   kp + 7, r, 0, 0}, t2, h0);
                        v_f8_st_tnsr((int5){256, kp + 7, r, 0, 0}, t2, h1);
                        a0 = na0; a1 = na1; b0 = nb0; b1 = nb1;
                        c0 = nc0; c1 = nc1; d0 = nd0; d1 = nd1;
                        e0 = ne0; e1 = ne1; f0 = nf0; f1 = nf1;
                        g0 = ng0; g1 = ng1; h0 = nh0; h1 = nh1;
                    }
                    const int kl = k_beg + n_k - 8;
                    v_f8_st_tnsr((int5){0,   kl + 0, r, 0, 0}, t2, a0);
                    v_f8_st_tnsr((int5){256, kl + 0, r, 0, 0}, t2, a1);
                    v_f8_st_tnsr((int5){0,   kl + 1, r, 0, 0}, t2, b0);
                    v_f8_st_tnsr((int5){256, kl + 1, r, 0, 0}, t2, b1);
                    v_f8_st_tnsr((int5){0,   kl + 2, r, 0, 0}, t2, c0);
                    v_f8_st_tnsr((int5){256, kl + 2, r, 0, 0}, t2, c1);
                    v_f8_st_tnsr((int5){0,   kl + 3, r, 0, 0}, t2, d0);
                    v_f8_st_tnsr((int5){256, kl + 3, r, 0, 0}, t2, d1);
                    v_f8_st_tnsr((int5){0,   kl + 4, r, 0, 0}, t2, e0);
                    v_f8_st_tnsr((int5){256, kl + 4, r, 0, 0}, t2, e1);
                    v_f8_st_tnsr((int5){0,   kl + 5, r, 0, 0}, t2, f0);
                    v_f8_st_tnsr((int5){256, kl + 5, r, 0, 0}, t2, f1);
                    v_f8_st_tnsr((int5){0,   kl + 6, r, 0, 0}, t2, g0);
                    v_f8_st_tnsr((int5){256, kl + 6, r, 0, 0}, t2, g1);
                    v_f8_st_tnsr((int5){0,   kl + 7, r, 0, 0}, t2, h0);
                    v_f8_st_tnsr((int5){256, kl + 7, r, 0, 0}, t2, h1);
                    continue;
                }
            }

            int k = k_beg;
#pragma nounroll
            for (; k + 7 < k_end; k += 8) {
                const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 0, r, 0, 0, 0}, t1));
                const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 1, r, 0, 0, 0}, t1));
                const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 2, r, 0, 0, 0}, t1));
                const int s3 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 3, r, 0, 0, 0}, t1));
                const int s4 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 4, r, 0, 0, 0}, t1));
                const int s5 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 5, r, 0, 0, 0}, t1));
                const int s6 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 6, r, 0, 0, 0}, t1));
                const int s7 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 7, r, 0, 0, 0}, t1));
                if ((s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7) >= 0) {
                    const minifloat256 a0 = v_f8_ld_tnsr_b((int5){0,   s0, 0, 0, 0}, t0);
                    const minifloat256 a1 = v_f8_ld_tnsr_b((int5){256, s0, 0, 0, 0}, t0);
                    const minifloat256 b0 = v_f8_ld_tnsr_b((int5){0,   s1, 0, 0, 0}, t0);
                    const minifloat256 b1 = v_f8_ld_tnsr_b((int5){256, s1, 0, 0, 0}, t0);
                    const minifloat256 c0 = v_f8_ld_tnsr_b((int5){0,   s2, 0, 0, 0}, t0);
                    const minifloat256 c1 = v_f8_ld_tnsr_b((int5){256, s2, 0, 0, 0}, t0);
                    const minifloat256 d0 = v_f8_ld_tnsr_b((int5){0,   s3, 0, 0, 0}, t0);
                    const minifloat256 d1 = v_f8_ld_tnsr_b((int5){256, s3, 0, 0, 0}, t0);
                    const minifloat256 e0 = v_f8_ld_tnsr_b((int5){0,   s4, 0, 0, 0}, t0);
                    const minifloat256 e1 = v_f8_ld_tnsr_b((int5){256, s4, 0, 0, 0}, t0);
                    const minifloat256 f0 = v_f8_ld_tnsr_b((int5){0,   s5, 0, 0, 0}, t0);
                    const minifloat256 f1 = v_f8_ld_tnsr_b((int5){256, s5, 0, 0, 0}, t0);
                    const minifloat256 g0 = v_f8_ld_tnsr_b((int5){0,   s6, 0, 0, 0}, t0);
                    const minifloat256 g1 = v_f8_ld_tnsr_b((int5){256, s6, 0, 0, 0}, t0);
                    const minifloat256 h0 = v_f8_ld_tnsr_b((int5){0,   s7, 0, 0, 0}, t0);
                    const minifloat256 h1 = v_f8_ld_tnsr_b((int5){256, s7, 0, 0, 0}, t0);
                    v_f8_st_tnsr((int5){0,   k + 0, r, 0, 0}, t2, a0);
                    v_f8_st_tnsr((int5){256, k + 0, r, 0, 0}, t2, a1);
                    v_f8_st_tnsr((int5){0,   k + 1, r, 0, 0}, t2, b0);
                    v_f8_st_tnsr((int5){256, k + 1, r, 0, 0}, t2, b1);
                    v_f8_st_tnsr((int5){0,   k + 2, r, 0, 0}, t2, c0);
                    v_f8_st_tnsr((int5){256, k + 2, r, 0, 0}, t2, c1);
                    v_f8_st_tnsr((int5){0,   k + 3, r, 0, 0}, t2, d0);
                    v_f8_st_tnsr((int5){256, k + 3, r, 0, 0}, t2, d1);
                    v_f8_st_tnsr((int5){0,   k + 4, r, 0, 0}, t2, e0);
                    v_f8_st_tnsr((int5){256, k + 4, r, 0, 0}, t2, e1);
                    v_f8_st_tnsr((int5){0,   k + 5, r, 0, 0}, t2, f0);
                    v_f8_st_tnsr((int5){256, k + 5, r, 0, 0}, t2, f1);
                    v_f8_st_tnsr((int5){0,   k + 6, r, 0, 0}, t2, g0);
                    v_f8_st_tnsr((int5){256, k + 6, r, 0, 0}, t2, g1);
                    v_f8_st_tnsr((int5){0,   k + 7, r, 0, 0}, t2, h0);
                    v_f8_st_tnsr((int5){256, k + 7, r, 0, 0}, t2, h1);
                } else {
                    gkv_copy_one_f8(t0, t2, s0, k + 0, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s1, k + 1, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s2, k + 2, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s3, k + 3, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s4, k + 4, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s5, k + 5, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s6, k + 6, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s7, k + 7, r, z_f8);
                }
            }
            for (; k + 3 < k_end; k += 4) {
                const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 0, r, 0, 0, 0}, t1));
                const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 1, r, 0, 0, 0}, t1));
                const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 2, r, 0, 0, 0}, t1));
                const int s3 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 3, r, 0, 0, 0}, t1));
                if ((s0 | s1 | s2 | s3) >= 0) {
                    const minifloat256 a0 = v_f8_ld_tnsr_b((int5){0,   s0, 0, 0, 0}, t0);
                    const minifloat256 a1 = v_f8_ld_tnsr_b((int5){256, s0, 0, 0, 0}, t0);
                    const minifloat256 b0 = v_f8_ld_tnsr_b((int5){0,   s1, 0, 0, 0}, t0);
                    const minifloat256 b1 = v_f8_ld_tnsr_b((int5){256, s1, 0, 0, 0}, t0);
                    const minifloat256 c0 = v_f8_ld_tnsr_b((int5){0,   s2, 0, 0, 0}, t0);
                    const minifloat256 c1 = v_f8_ld_tnsr_b((int5){256, s2, 0, 0, 0}, t0);
                    const minifloat256 d0 = v_f8_ld_tnsr_b((int5){0,   s3, 0, 0, 0}, t0);
                    const minifloat256 d1 = v_f8_ld_tnsr_b((int5){256, s3, 0, 0, 0}, t0);
                    v_f8_st_tnsr((int5){0,   k + 0, r, 0, 0}, t2, a0);
                    v_f8_st_tnsr((int5){256, k + 0, r, 0, 0}, t2, a1);
                    v_f8_st_tnsr((int5){0,   k + 1, r, 0, 0}, t2, b0);
                    v_f8_st_tnsr((int5){256, k + 1, r, 0, 0}, t2, b1);
                    v_f8_st_tnsr((int5){0,   k + 2, r, 0, 0}, t2, c0);
                    v_f8_st_tnsr((int5){256, k + 2, r, 0, 0}, t2, c1);
                    v_f8_st_tnsr((int5){0,   k + 3, r, 0, 0}, t2, d0);
                    v_f8_st_tnsr((int5){256, k + 3, r, 0, 0}, t2, d1);
                } else {
                    gkv_copy_one_f8(t0, t2, s0, k + 0, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s1, k + 1, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s2, k + 2, r, z_f8);
                    gkv_copy_one_f8(t0, t2, s3, k + 3, r, z_f8);
                }
            }
            for (; k < k_end; ++k) {
                const int src = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, t1));
                gkv_copy_one_f8(t0, t2, src, k, r, z_f8);
            }
        }
        return;
    }
}
