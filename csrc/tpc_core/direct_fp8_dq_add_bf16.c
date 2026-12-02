// Direct-SCAL Standalone TPC-C Kernel: Folded MME FP8 Output Dequant + Optional Residual Add -> BF16 in SRAM.
//
// Uses pre-interleaved F32 weight column scales [even 64, odd 64] per 128 cols (matching DirectRuntime::interleave_f32_scales
// and v_convert_bf16_to_f32_all_b lane order with ZERO shuffle cost!), 4-way VPU-interleaved!
//
// Math:
//   dq[r, c]  = bf16(fp32(raw[r, c]) * (swb[c] * (sa[r] * alpha)))
//   out[r, c] = do_add_res ? (dq[r, c] + residual[r, c]) : dq[r, c]
//
// Tensors (dim 0 fastest):
//   0 raw       BF16 [N, R]  unscaled MME FP8 GEMM output in SRAM (N % 128 == 0)
//   1 sa        F32  [1, R]  per-row activation scale in SRAM
//   2 swb       F32  [N]     pre-interleaved [even 64, odd 64] per 128 cols weight scales
//   3 residual  BF16 [N, R]  optional residual in SRAM/HBM (unread when (flags & 1) == 0)
//   4 out       BF16 [N, R]  dequantized BF16 output in SRAM/HBM
// Scalar SRFs:
//   S0 int   flags    (bit 0: do_add_res; bit 1: use_alpha)
//   S1 float alpha    (optional scalar multiplier when flags & 2; e.g. 1.0f)
//   S2 int   n_parts  (column partitions per row >= 1; e.g. 4 for C1 R=6 -> grid R*4=24, 1 for R>=24)
// Index space: dim 1 = item [0 .. R * n_parts) -> DirectPlan::add_tpc(isa, tensors, srfs, R * n_parts, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor raw, tensor sa, tensor swb, tensor residual, tensor out,
          int flags, float alpha, int n_parts) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(raw, 0);
    const int total_tiles = N >> 7;  // 128 BF16 elements per tile
    const int do_add_res = flags & 1;
    const int use_alpha = (flags >> 1) & 1;
    const int parts = (n_parts > 1) ? n_parts : 1;

    int prev_r = -1;
    float64 a = 1.0f;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = (parts == 1) ? item : (item / parts);
        const int part = (parts == 1) ? 0 : (item - r * parts);
        const int t_beg = (total_tiles * part) / parts;
        const int t_end = (total_tiles * (part + 1)) / parts;

        if (r != prev_r) {
            a = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sa), 0);
            if (use_alpha) a = a * alpha;
            prev_r = r;
        }

        int t = t_beg;
#pragma nounroll
        for (; t + 3 < t_end; t += 4) {
            const int c0 = t << 7, c1 = c0 + 128, c2 = c0 + 256, c3 = c0 + 384;
            const int5 ic0 = {c0, r, 0, 0, 0}, ic1 = {c1, r, 0, 0, 0};
            const int5 ic2 = {c2, r, 0, 0, 0}, ic3 = {c3, r, 0, 0, 0};

            const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic0, raw));
            const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic1, raw));
            const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic2, raw));
            const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic3, raw));

            const float64 k0e = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, swb) * a;
            const float64 k0o = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, swb) * a;
            const float64 k1e = v_f32_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, swb) * a;
            const float64 k1o = v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, swb) * a;
            const float64 k2e = v_f32_ld_tnsr_b((int5){c2, 0, 0, 0, 0}, swb) * a;
            const float64 k2o = v_f32_ld_tnsr_b((int5){c2 + 64, 0, 0, 0, 0}, swb) * a;
            const float64 k3e = v_f32_ld_tnsr_b((int5){c3, 0, 0, 0, 0}, swb) * a;
            const float64 k3o = v_f32_ld_tnsr_b((int5){c3 + 64, 0, 0, 0, 0}, swb) * a;

            float64_pair_t d0 = {r0.v1 * k0e, r0.v2 * k0o};
            float64_pair_t d1 = {r1.v1 * k1e, r1.v2 * k1o};
            float64_pair_t d2 = {r2.v1 * k2e, r2.v2 * k2o};
            float64_pair_t d3 = {r3.v1 * k3e, r3.v2 * k3o};

            bfloat128 b0 = v_convert_f32_to_bf16_all_b(d0);
            bfloat128 b1 = v_convert_f32_to_bf16_all_b(d1);
            bfloat128 b2 = v_convert_f32_to_bf16_all_b(d2);
            bfloat128 b3 = v_convert_f32_to_bf16_all_b(d3);

            if (do_add_res) {
                b0 = b0 + v_bf16_ld_tnsr_b(ic0, residual);
                b1 = b1 + v_bf16_ld_tnsr_b(ic1, residual);
                b2 = b2 + v_bf16_ld_tnsr_b(ic2, residual);
                b3 = b3 + v_bf16_ld_tnsr_b(ic3, residual);
            }
            v_bf16_st_tnsr(ic0, out, b0);
            v_bf16_st_tnsr(ic1, out, b1);
            v_bf16_st_tnsr(ic2, out, b2);
            v_bf16_st_tnsr(ic3, out, b3);
        }

#pragma nounroll
        for (; t < t_end; ++t) {
            const int c0 = t << 7;
            const int5 ic0 = {c0, r, 0, 0, 0};
            const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic0, raw));
            const float64 k0e = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, swb) * a;
            const float64 k0o = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, swb) * a;
            float64_pair_t d0 = {r0.v1 * k0e, r0.v2 * k0o};
            bfloat128 b0 = v_convert_f32_to_bf16_all_b(d0);
            if (do_add_res) {
                b0 = b0 + v_bf16_ld_tnsr_b(ic0, residual);
            }
            v_bf16_st_tnsr(ic0, out, b0);
        }
    }
}
