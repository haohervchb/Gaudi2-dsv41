// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: 24-TPC Direct-Mesh AllGather4 -> Local BF16 Sum Reduction.
//
// Pairs with `EP4_DIRECT_HCCL_MODE=ag_local` (1-hop full-mesh hcclAllGather + 1.2 us local F32 reduction)
// to test beating Ring/Tree hcclAllReduce on tiny R=1..6 messages (10-60 KiB) over HLS2 4-card full mesh!
//
// Tensors (dim 0 fastest):
//   0 ag_in    BF16 [H, R, world]   contiguous AllGather output (`world` == 4)
//   1 sum_out  BF16 [H, R]          reduced BF16 sum (`bf16((r0 + r1) + (r2 + r3))` in F32)
// Scalar SRFs:
//   S0 int world_size  (4)
// Index space: dim 1 = tile in [0 .. R * (H / 128)) -> 24 TPCs saturated even at R=1 (40 tiles for H=5120)!
#pragma clang fp contract(off)

void main(tensor ag_in, tensor sum_out, int world_size) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    const int H = get_dim_size(sum_out, 0);
    const int n_tiles_h = H >> 7;  // 40 for H = 5120

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item / n_tiles_h;
        const int t = item - r * n_tiles_h;
        const int c = t << 7;

        if (world_size == 4) {
            const float64_pair_t a0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, ag_in));
            const float64_pair_t a1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 1, 0, 0}, ag_in));
            const float64_pair_t a2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 2, 0, 0}, ag_in));
            const float64_pair_t a3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 3, 0, 0}, ag_in));
            float64_pair_t s;
            s.v1 = (a0.v1 + a1.v1) + (a2.v1 + a3.v1);
            s.v2 = (a0.v2 + a1.v2) + (a2.v2 + a3.v2);
            v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, sum_out, v_convert_f32_to_bf16_all_b(s));
        } else {
            float64_pair_t s = {(float64)0.0f, (float64)0.0f};
            for (int rk = 0; rk < world_size; ++rk) {
                const float64_pair_t ak = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, rk, 0, 0}, ag_in));
                s.v1 += ak.v1;
                s.v2 += ak.v2;
            }
            v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, sum_out, v_convert_f32_to_bf16_all_b(s));
        }
    }
}
