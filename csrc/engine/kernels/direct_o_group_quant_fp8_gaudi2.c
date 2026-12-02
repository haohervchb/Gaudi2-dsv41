// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL TPC-C Kernel: Split Attention Output BF16 [4096, 2, R] -> Two Group FP8 Inputs + Per-Row Scales in SRAM.
//
// DeepSeek-V4.1-Flash TP4 Attention Output LoRA:
//   o_bf16 has 16 heads/card x 512 head_dim = [4096, 2, R] (group 0 = heads 0..7, group 1 = heads 8..15).
//   Each group g in {0, 1} is dynamically FP8-quantized over its 4096-dim vector into contiguous [4096, R] F8
//   so DirectPlan::add_mme_pair(woa_1g, ...) runs both groups simultaneously on DCORE0_MME_0 and DCORE2_MME_0!
//
// Tensors (dim 0 fastest):
//   0 o_in     BF16 [4096, 2, R]   finalized attention output in SRAM
//   1 o_g0_q   F8   [4096, R]      group 0 FP8 codes in SRAM
//   2 o_g0_s   F32  [1, R]         group 0 per-row F32 scale in SRAM
//   3 o_g1_q   F8   [4096, R]      group 1 FP8 codes in SRAM
//   4 o_g1_s   F32  [1, R]         group 1 per-row F32 scale in SRAM
// Scalar SRFs:
//   S0 int flags   (bit 0: use_pow2 [1=pow2_scale, 0=max(amax,1e-12)/240])
// Index space: dim 1 = item in [0 .. 2 * R) where r = item >> 1, g = item & 1 -> add_tpc(isa, ..., 2 * R, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define OGQ_VLM_TILES 32  // 32 * 128 = 4096 BF16 = 8 KiB VLM

__local__ bfloat128 ogq_vlm[OGQ_VLM_TILES];

void main(tensor o_in, tensor o_g0_q, tensor o_g0_s, tensor o_g1_q, tensor o_g1_s, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(o_in, 0);  // 4096
    const int NT128 = D >> 7;             // 32
    const int IV = NT128 >> 1;            // 16
    const int use_pow2 = flags & 1;
    const int g_base = (flags >> 8) << 1;  // 0 for TP4 [4096,2,R]; 2*shard for CP4 [4096,8,R]

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item >> 1;
        const int g = item & 1;
        const int g_in = g_base + g;

        // 4-way BF16 abs/max directly in BF16 (0 bf16->f32 converts in Pass 1; 100% bit-exact!)
        bfloat128 mb0 = (bfloat128)0, mb1 = (bfloat128)0, mb2 = (bfloat128)0, mb3 = (bfloat128)0;
        int t = 0;
#pragma nounroll
        for (; t + 3 < NT128; t += 4) {
            const int c0 = t << 7;
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c0, g_in, r, 0, 0}, o_in);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c0 + 128, g_in, r, 0, 0}, o_in);
            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){c0 + 256, g_in, r, 0, 0}, o_in);
            const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){c0 + 384, g_in, r, 0, 0}, o_in);
            ogq_vlm[t + 0] = b0;
            ogq_vlm[t + 1] = b1;
            ogq_vlm[t + 2] = b2;
            ogq_vlm[t + 3] = b3;
            mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(b0));
            mb1 = v_bf16_max_b(mb1, v_bf16_abs_b(b1));
            mb2 = v_bf16_max_b(mb2, v_bf16_abs_b(b2));
            mb3 = v_bf16_max_b(mb3, v_bf16_abs_b(b3));
        }
        for (; t < NT128; ++t) {
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){t << 7, g_in, r, 0, 0}, o_in);
            ogq_vlm[t] = b0;
            mb0 = v_bf16_max_b(mb0, v_bf16_abs_b(b0));
        }

        const float64_pair_t mxp = v_convert_bf16_to_f32_all_b(
            v_bf16_max_b(v_bf16_max_b(mb0, mb1), v_bf16_max_b(mb2, mb3)));
        const float64 amax = dm_row_max(v_f32_max_b(mxp.v1, mxp.v2));
        const float64_pair_t sc_pair = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-12f);
        const float64 sc = sc_pair.v1;
        const float64 inv_sc = sc_pair.v2;

        if (g == 0) {
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, o_g0_s, sc, 0, 0);
#pragma nounroll
            for (int k = 0; k < IV; ++k) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(ogq_vlm[k << 1]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(ogq_vlm[(k << 1) + 1]);
                v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, o_g0_q,
                             dm_f32_interleaved_to_f8_256(f0.v1 * inv_sc, f0.v2 * inv_sc,
                                                          f1.v1 * inv_sc, f1.v2 * inv_sc));
            }
        } else {
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, o_g1_s, sc, 0, 0);
#pragma nounroll
            for (int k = 0; k < IV; ++k) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(ogq_vlm[k << 1]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(ogq_vlm[(k << 1) + 1]);
                v_f8_st_tnsr((int5){k << 8, r, 0, 0, 0}, o_g1_q,
                             dm_f32_interleaved_to_f8_256(f0.v1 * inv_sc, f0.v2 * inv_sc,
                                                          f1.v1 * inv_sc, f1.v2 * inv_sc));
            }
        }
    }
}
