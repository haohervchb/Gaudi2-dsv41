// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Ultra-Compact (<10 KiB .text) Batched-Slot KV Gather + Layer-ID Auto-Increment Kernel.
//
// Specialized subset of `direct_aux_ops_gaudi2.c` (91.6 KiB -> ~8 KiB) for `build_plan_mla_bslot`:
//   Mode 7: 4-Row Software-Pipelined Batched-Slot KV Gather [512, W_src, B_src] -> [512, W_dst, B_dst] + sink copy
//   Mode 8: 1-TPC Increment bslot_layer_id_hbm_[0] via STU
//
// 100% LUT-free (small_vlm = 0), zero VLM arrays, 100% bit-exact with `direct_aux_ops_gaudi2.c`!
#pragma clang fp contract(off)

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6,
          int mode, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[1] >= end[1]) return;

    if (mode == 7) {
        const int W = get_dim_size(t2, 1);
        const int parts_raw = flags & 0xffff;
        const int parts = (parts_raw > 1) ? parts_raw : 1;
        const int use_layer_off = (flags >> 16) & 1;
        int layer_base = 0;
        if (use_layer_off) {
            const int li = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t5));
            const int max_b = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, 0, 0, 0}, t5));
            layer_base = li * max_b;
            if (start[1] == 0) {
                const float64 sink16 = v_f32_ld_tnsr_partial_b((int5){0, li, 0, 0, 0}, t3, 15, 0, 0, (float64)0.0f);
                v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, t4, sink16, 15, 0);
            }
        }
        for (int item = start[1]; item < end[1]; ++item) {
            const int b = (parts == 1) ? item : (item / parts);
            const int p = (parts == 1) ? 0 : (item - b * parts);
            const int r_beg = (W * p) / parts;
            const int r_end = (W * (p + 1)) / parts;
            const int src_b = layer_base + s_i32_ld_g((__global__ int*)gen_addr((int5){b, 0, 0, 0, 0}, t1));
            int k = r_beg;
#pragma nounroll
            for (; k + 3 < r_end; k += 4) {
                const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, k + 0, src_b, 0, 0}, t0);
                const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, k + 0, src_b, 0, 0}, t0);
                const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){256, k + 0, src_b, 0, 0}, t0);
                const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){384, k + 0, src_b, 0, 0}, t0);
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, k + 1, src_b, 0, 0}, t0);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, k + 1, src_b, 0, 0}, t0);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){256, k + 1, src_b, 0, 0}, t0);
                const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){384, k + 1, src_b, 0, 0}, t0);
                v_bf16_st_tnsr((int5){0, k + 0, b, 0, 0}, t2, a0);
                v_bf16_st_tnsr((int5){128, k + 0, b, 0, 0}, t2, a1);
                v_bf16_st_tnsr((int5){256, k + 0, b, 0, 0}, t2, a2);
                v_bf16_st_tnsr((int5){384, k + 0, b, 0, 0}, t2, a3);

                const bfloat128 c0 = v_bf16_ld_tnsr_b((int5){0, k + 2, src_b, 0, 0}, t0);
                const bfloat128 c1 = v_bf16_ld_tnsr_b((int5){128, k + 2, src_b, 0, 0}, t0);
                const bfloat128 c2 = v_bf16_ld_tnsr_b((int5){256, k + 2, src_b, 0, 0}, t0);
                const bfloat128 c3 = v_bf16_ld_tnsr_b((int5){384, k + 2, src_b, 0, 0}, t0);
                v_bf16_st_tnsr((int5){0, k + 1, b, 0, 0}, t2, b0);
                v_bf16_st_tnsr((int5){128, k + 1, b, 0, 0}, t2, b1);
                v_bf16_st_tnsr((int5){256, k + 1, b, 0, 0}, t2, b2);
                v_bf16_st_tnsr((int5){384, k + 1, b, 0, 0}, t2, b3);

                const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){0, k + 3, src_b, 0, 0}, t0);
                const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){128, k + 3, src_b, 0, 0}, t0);
                const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){256, k + 3, src_b, 0, 0}, t0);
                const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){384, k + 3, src_b, 0, 0}, t0);
                v_bf16_st_tnsr((int5){0, k + 2, b, 0, 0}, t2, c0);
                v_bf16_st_tnsr((int5){128, k + 2, b, 0, 0}, t2, c1);
                v_bf16_st_tnsr((int5){256, k + 2, b, 0, 0}, t2, c2);
                v_bf16_st_tnsr((int5){384, k + 2, b, 0, 0}, t2, c3);

                v_bf16_st_tnsr((int5){0, k + 3, b, 0, 0}, t2, d0);
                v_bf16_st_tnsr((int5){128, k + 3, b, 0, 0}, t2, d1);
                v_bf16_st_tnsr((int5){256, k + 3, b, 0, 0}, t2, d2);
                v_bf16_st_tnsr((int5){384, k + 3, b, 0, 0}, t2, d3);
            }
#pragma nounroll
            for (; k < r_end; ++k) {
                v_bf16_st_tnsr((int5){0, k, b, 0, 0}, t2, v_bf16_ld_tnsr_b((int5){0, k, src_b, 0, 0}, t0));
                v_bf16_st_tnsr((int5){128, k, b, 0, 0}, t2, v_bf16_ld_tnsr_b((int5){128, k, src_b, 0, 0}, t0));
                v_bf16_st_tnsr((int5){256, k, b, 0, 0}, t2, v_bf16_ld_tnsr_b((int5){256, k, src_b, 0, 0}, t0));
                v_bf16_st_tnsr((int5){384, k, b, 0, 0}, t2, v_bf16_ld_tnsr_b((int5){384, k, src_b, 0, 0}, t0));
            }
        }
    } else if (mode == 8) {
        if (start[1] == 0) {
            const int li = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t0));
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, t0, (int64)(li + 1), 0, 0);
        }
    }
}
