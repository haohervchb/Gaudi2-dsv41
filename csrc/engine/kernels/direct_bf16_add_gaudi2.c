// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL TPC-C Kernel: Vectorized BF16 Elementwise Add (out = a + b) for merging Hot-TP4 + EP4 MoE outputs.
// Tensors (dim 0 fastest): 0 a BF16 [D, R], 1 b BF16 [D, R], 2 out BF16 [D, R] (may alias a or b).
// Index space: dim 1 = row [0..R) -> add_tpc(isa, tensors, {}, R, 24).
#pragma clang fp contract(off)

void main(tensor a, tensor b, tensor out) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(a, 0);
    for (int r = start[1]; r < end[1]; ++r) {
#pragma nounroll
        for (int c = 0; c < D; c += 256) {
            const int5 c0 = {c, r, 0, 0, 0};
            const int5 c1 = {c + 128, r, 0, 0, 0};
            v_bf16_st_tnsr(c0, out, v_bf16_ld_tnsr_b(c0, a) + v_bf16_ld_tnsr_b(c0, b));
            v_bf16_st_tnsr(c1, out, v_bf16_ld_tnsr_b(c1, a) + v_bf16_ld_tnsr_b(c1, b));
        }
    }
}
