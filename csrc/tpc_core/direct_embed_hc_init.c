// Direct-SCAL Standalone TPC-C Kernel: Token Embedding Gather + 4-Stream Hyper-Connection Residual Init.
//
// Exact DeepSeek-V4.1-Flash math (verified against engine_snap/model.py:Transformer._core & DSparkBlock.forward_embed):
//   h[r, d]            = emb_table[token_ids[r], d]     (BF16, D = 5120)
//   x_out[r, 0..3, d]  = h[r, d]                        (all 4 HC streams initialized identically!)
//   pre_mix_out[r, :]  = {1.0f, 0.0f, 0.0f, 0.0f}       (identity one-hot pre_mix, written iff flags & 1)
//
// Supports n_parts column splitting along dim 1 for 100% 24-TPC saturation even at C1 decode (R=6, n_parts=4 -> 24 items!).
//
// Tensors (dim 0 fastest):
//   0 emb_table    BF16 [D, vocab]   HBM token embedding table (D % 128 == 0, e.g. 5120)
//   1 token_ids    I32  [R]          input token IDs
//   2 x_out        BF16 [D, 4, R]    initialized 4-stream HC residual in SRAM/HBM
//   3 pre_mix_out  F32  [4, R]       identity pre_mix [1, 0, 0, 0] (unread/unwritten if !(flags & 1))
// Scalar SRFs:
//   S0 int flags    (bit 0: write_identity_pre_mix; bit 1: clamp_oob_zero)
//   S1 int n_parts  (column partitions per row >= 1; e.g. 4 for C1 R=6 -> grid 24, 1 for R >= 24)
// Index space: dim 1 = item [0 .. R * n_parts) -> DirectPlan::add_tpc(isa, tensors, srfs, R * n_parts, 24).
#pragma clang fp contract(off)

void main(tensor emb_table, tensor token_ids, tensor x_out, tensor pre_mix_out, int flags, int n_parts) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(emb_table, 0);
    const int vocab = get_dim_size(emb_table, 1);
    const int total_tiles = D >> 7;  // 5120 / 128 = 40 tiles
    const int write_pre = flags & 1;
    const int clamp_oob = (flags >> 1) & 1;
    const int parts = (n_parts > 1) ? n_parts : 1;
    const bfloat128 z_bf = (bfloat128)0;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = (parts == 1) ? item : (item / parts);
        const int part = (parts == 1) ? 0 : (item - r * parts);
        const int t_beg = (total_tiles * part) / parts;
        const int t_end = (total_tiles * (part + 1)) / parts;

        if (write_pre && part == 0) {
            s_f32_st_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, pre_mix_out), 1.0f);
            s_f32_st_g((__global__ float*)gen_addr((int5){1, r, 0, 0, 0}, pre_mix_out), 0.0f);
            s_f32_st_g((__global__ float*)gen_addr((int5){2, r, 0, 0, 0}, pre_mix_out), 0.0f);
            s_f32_st_g((__global__ float*)gen_addr((int5){3, r, 0, 0, 0}, pre_mix_out), 0.0f);
        }

        const int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, token_ids));
        const int oob = clamp_oob && ((unsigned int)tok >= (unsigned int)vocab);

        int t = t_beg;
        if (oob) {
#pragma nounroll
            for (; t < t_end; ++t) {
                const int col = t << 7;
                v_bf16_st_tnsr((int5){col, 0, r, 0, 0}, x_out, z_bf);
                v_bf16_st_tnsr((int5){col, 1, r, 0, 0}, x_out, z_bf);
                v_bf16_st_tnsr((int5){col, 2, r, 0, 0}, x_out, z_bf);
                v_bf16_st_tnsr((int5){col, 3, r, 0, 0}, x_out, z_bf);
            }
            continue;
        }

#pragma nounroll
        for (; t + 3 < t_end; t += 4) {
            const int c0 = t << 7, c1 = c0 + 128, c2 = c0 + 256, c3 = c0 + 384;
            const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c0, tok, 0, 0, 0}, emb_table);
            const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c1, tok, 0, 0, 0}, emb_table);
            const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c2, tok, 0, 0, 0}, emb_table);
            const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c3, tok, 0, 0, 0}, emb_table);
#pragma loop_unroll(4)
            for (int k = 0; k < 4; ++k) {
                v_bf16_st_tnsr((int5){c0, k, r, 0, 0}, x_out, v0);
                v_bf16_st_tnsr((int5){c1, k, r, 0, 0}, x_out, v1);
                v_bf16_st_tnsr((int5){c2, k, r, 0, 0}, x_out, v2);
                v_bf16_st_tnsr((int5){c3, k, r, 0, 0}, x_out, v3);
            }
        }
#pragma nounroll
        for (; t < t_end; ++t) {
            const int c0 = t << 7;
            const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c0, tok, 0, 0, 0}, emb_table);
            v_bf16_st_tnsr((int5){c0, 0, r, 0, 0}, x_out, v0);
            v_bf16_st_tnsr((int5){c0, 1, r, 0, 0}, x_out, v0);
            v_bf16_st_tnsr((int5){c0, 2, r, 0, 0}, x_out, v0);
            v_bf16_st_tnsr((int5){c0, 3, r, 0, 0}, x_out, v0);
        }
    }
}
