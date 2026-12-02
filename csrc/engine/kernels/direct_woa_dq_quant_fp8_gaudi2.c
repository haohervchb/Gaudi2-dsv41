// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL TPC-C Kernel: Fused Dequant(wo_a g0 & g1) + Concat [2048, R] + Dynamic FP8 Quant -> wob input in SRAM.
//
// V2: Caches BF16 `wdq_b[16]` (4 KiB instead of 8 KiB F32) and computes Pass-1 amax directly in BF16 (ZERO F32
// round-trips or F32 abs/max in Pass 1 -> ~30% fewer VPU ops, 100% bit-exact!).
//
// Tensors (dim 0 fastest):
//   0 raw_g0   BF16 [1024, R]   wo_a group 0 raw MME output in SRAM
//   1 raw_g1   BF16 [1024, R]   wo_a group 1 raw MME output in SRAM
//   2 sa0      F32  [1, R]      group 0 activation scale
//   3 sa1      F32  [1, R]      group 1 activation scale
//   4 swa      F32  [2048]      pre-interleaved [even 64, odd 64] per 128 cols weight scales for [g0; g1]
//   5 wob_q    F8   [2048, R]   quantized FP8 input for wo_b MME in SRAM
//   6 wob_s    F32  [1, R]      per-row FP8 scale for wo_b in SRAM
// Scalar SRFs:
//   S0 int flags   (bit 0: use_pow2 [1=pow2_scale, 0=max(amax,1e-12)/240])
// Index space: dim 1 = row r in [0 .. R) -> add_tpc(isa, ..., R, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 wdq_b[16];  // 16 * 128 BF16 = 2048 elems (4 KiB VLM)
__local__ float64 wdq_swa[32];  // 32 * 64 F32   = 2048 cached swa (8 KiB VLM)

void main(tensor raw_g0, tensor raw_g1, tensor sa0, tensor sa1, tensor swa,
          tensor wob_q, tensor wob_s, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int use_pow2 = flags & 1;
    const int cache_swa = (end[1] - start[1] >= 2);
    if (cache_swa) {
#pragma nounroll
        for (int v = 0; v < 32; v += 4) {
            wdq_swa[v + 0] = v_f32_ld_tnsr_b((int5){(v + 0) << 6, 0, 0, 0, 0}, swa);
            wdq_swa[v + 1] = v_f32_ld_tnsr_b((int5){(v + 1) << 6, 0, 0, 0, 0}, swa);
            wdq_swa[v + 2] = v_f32_ld_tnsr_b((int5){(v + 2) << 6, 0, 0, 0, 0}, swa);
            wdq_swa[v + 3] = v_f32_ld_tnsr_b((int5){(v + 3) << 6, 0, 0, 0, 0}, swa);
        }
    }

    for (int r = start[1]; r < end[1]; ++r) {
        const float64 a0 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sa0), 0);
        const float64 a1 = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sa1), 0);
        bfloat128 mb0 = (bfloat128)0, mb1 = (bfloat128)0;

        if (cache_swa) {
#pragma nounroll
            for (int t = 0; t < 8; t += 2) {
                const int c0 = t << 7, c1 = c0 + 128;
                const int s0 = t << 1;
                const float64_pair_t v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, raw_g0));
                const float64_pair_t v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, raw_g0));
                float64_pair_t d0 = {v0.v1 * (wdq_swa[s0 + 0] * a0), v0.v2 * (wdq_swa[s0 + 1] * a0)};
                float64_pair_t d1 = {v1.v1 * (wdq_swa[s0 + 2] * a0), v1.v2 * (wdq_swa[s0 + 3] * a0)};
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(d0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(d1);
                wdq_b[t + 0] = b0; wdq_b[t + 1] = b1;
                mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(b0));
                mb1 = v_bf16_max_b(mb1, v_bf16_abs_b(b1));
            }
#pragma nounroll
            for (int t = 0; t < 8; t += 2) {
                const int c0 = t << 7, c1 = c0 + 128;
                const int s0 = 16 + (t << 1);
                const float64_pair_t v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, raw_g1));
                const float64_pair_t v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, raw_g1));
                float64_pair_t d0 = {v0.v1 * (wdq_swa[s0 + 0] * a1), v0.v2 * (wdq_swa[s0 + 1] * a1)};
                float64_pair_t d1 = {v1.v1 * (wdq_swa[s0 + 2] * a1), v1.v2 * (wdq_swa[s0 + 3] * a1)};
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(d0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(d1);
                wdq_b[8 + t + 0] = b0; wdq_b[8 + t + 1] = b1;
                mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(b0));
                mb1 = v_bf16_max_b(mb1, v_bf16_abs_b(b1));
            }
        } else {
#pragma nounroll
            for (int t = 0; t < 8; t += 2) {
                const int c0 = t << 7, c1 = c0 + 128;
                const float64_pair_t v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, raw_g0));
                const float64_pair_t v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, raw_g0));
                float64_pair_t d0 = {v0.v1 * (v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, swa) * a0),
                                     v0.v2 * (v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, swa) * a0)};
                float64_pair_t d1 = {v1.v1 * (v_f32_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, swa) * a0),
                                     v1.v2 * (v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, swa) * a0)};
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(d0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(d1);
                wdq_b[t + 0] = b0; wdq_b[t + 1] = b1;
                mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(b0));
                mb1 = v_bf16_max_b(mb1, v_bf16_abs_b(b1));
            }
#pragma nounroll
            for (int t = 0; t < 8; t += 2) {
                const int c0 = t << 7, c1 = c0 + 128;
                const int sc0 = 1024 + c0, sc1 = 1024 + c1;
                const float64_pair_t v0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, raw_g1));
                const float64_pair_t v1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, raw_g1));
                float64_pair_t d0 = {v0.v1 * (v_f32_ld_tnsr_b((int5){sc0, 0, 0, 0, 0}, swa) * a1),
                                     v0.v2 * (v_f32_ld_tnsr_b((int5){sc0 + 64, 0, 0, 0, 0}, swa) * a1)};
                float64_pair_t d1 = {v1.v1 * (v_f32_ld_tnsr_b((int5){sc1, 0, 0, 0, 0}, swa) * a1),
                                     v1.v2 * (v_f32_ld_tnsr_b((int5){sc1 + 64, 0, 0, 0, 0}, swa) * a1)};
                const bfloat128 b0 = v_convert_f32_to_bf16_all_b(d0);
                const bfloat128 b1 = v_convert_f32_to_bf16_all_b(d1);
                wdq_b[8 + t + 0] = b0; wdq_b[8 + t + 1] = b1;
                mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(b0));
                mb1 = v_bf16_max_b(mb1, v_bf16_abs_b(b1));
            }
        }

        const float64_pair_t mxp = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mb0, mb1));
        const float64 amax = dm_row_max(v_f32_max_b(mxp.v1, mxp.v2));
        const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
        const float64 sc = sc_p.v1;
        const float64 inv_sc = sc_p.v2;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, wob_s, sc, 0, 0);

        if (use_pow2) {
            const bfloat128 inv_bf = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_sc, inv_sc});
#pragma nounroll
            for (int k = 0; k < 8; k += 2) {
                const int b = k << 1;
                minifloat256 q0, q1;
                DM_BF16_QUAD_TO_F8_256(v_bf16_mul_b(wdq_b[b + 0], inv_bf), v_bf16_mul_b(wdq_b[b + 1], inv_bf),
                                       v_bf16_mul_b(wdq_b[b + 2], inv_bf), v_bf16_mul_b(wdq_b[b + 3], inv_bf), q0, q1);
                v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, wob_q, q0);
                v_f8_st_tnsr((int5){(k + 1) << 8, r, 0, 0, 0}, wob_q, q1);
            }
        } else {
#pragma nounroll
            for (int k = 0; k < 8; ++k) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(wdq_b[k << 1]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(wdq_b[(k << 1) + 1]);
                v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, wob_q,
                             dm_f32_interleaved_to_f8_256(f0.v1 * inv_sc, f0.v2 * inv_sc,
                                                          f1.v1 * inv_sc, f1.v2 * inv_sc));
            }
        }
    }
}
