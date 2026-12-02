// SPDX-License-Identifier: Apache-2.0
// Tiny Direct-SCAL self-test TPC kernel: dst[col, row] = bf16(f32(src[col, row]) + delta).
// Used by bench_direct_bringup (--test init, --test hccl) to verify ELF loading, address/SRF patching,
// run_chain() on-device SOB -> FENCE_WAIT(63) chaining, and DirectPlan -> HCCL handoff.
// Tensors (dim 0 fastest):
//   0 src   BF16 [W, R]  (W multiple of 128)
//   1 dst   BF16 [W, R]
// Scalar params (SRF 0): float delta.
// Index space: dim 1 = row [0..R).
#pragma clang fp contract(off)

void main(tensor src, tensor dst, float delta) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int width = get_dim_size(src, 0);
    const float64 dv = (float64)delta;

    for (int row = start[1]; row < end[1]; ++row) {
        for (int col = 0; col < width; col += 128) {
            const int5 coord = {col, row, 0, 0, 0};
            const bfloat128 x = v_bf16_ld_tnsr_b(coord, src);
            float128 fx = convert_bfloat128_to_float128(x, SW_LINEAR);
            fx.v1 = fx.v1 + dv;
            fx.v2 = fx.v2 + dv;
            const bfloat128 y = convert_float128_to_bfloat128(fx, SW_RHNE | SW_LINEAR);
            v_bf16_st_tnsr(coord, dst, y);
        }
    }
}
