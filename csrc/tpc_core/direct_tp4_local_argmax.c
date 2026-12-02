// Direct-SCAL Standalone TPC-C Kernel: Distributed TP4 Local & Global Logits Argmax (8 Bytes/Token!).
//
// Fast 24-TPC pure-VRF (zero V->S transfer) reduction over a TP4 local logits shard [V_local, R]
// (BF16 or FP32) -> emits per-row (max_val_f32, global_argmax_i32) with exact lowest-index tie-breaking
// matching torch.argmax bit-for-bit!
//
// Handles:
//   - DSv4.1-Flash TP4 vocab shard: V_local = 32320 (= 129280 / 4 = 252*128 + 64, odd multiple of 64!)
//   - DSpark draft vocab head:      V_local = 32768 (full) or 8192 (TP4 shard)
//   - Any arbitrary V_local >= 1 (including non-multiple-of-64 tails)
//   - Optional multi-part split (n_parts > 1) for full 24-TPC saturation at C1 (R = 1..6)
//   - Built-in Stage-2 / Post-AllGather global reduce mode (flags & 2): reduces K (e.g. 4 ranks or n_parts)
//     (val_f32[K, R], idx_i32[K, R]) pairs -> (global_max[1, R], global_token_id[1, R]) on-device!
//
// Tensors (dim 0 fastest):
//   0 logits_or_vals  BF16 or F32 [V_local, R] (or F32 [K, R] when flags & 2)
//   1 in_indices      I32         [K, R]       (ONLY read when flags & 2; pass dummy tensor otherwise)
//   2 max_val_out     F32         [n_parts, R] ([1, R] when n_parts == 1)
//   3 argmax_out      I32         [n_parts, R] ([1, R] when n_parts == 1)
// Scalar SRFs:
//   S0 int vocab_offset  (added to local argmax index in logits mode, e.g. rank * 32320; ignored in flags & 2)
//   S1 int flags         (bit 0: logits_is_f32 [0=BF16, 1=F32]; bit 1: reduce_partials)
//   S2 int n_parts       (>= 1; default 1; splits V_local across n_parts work-items per row; must be 1 if flags & 2)
// Index space: dim 1 = item [0..R * n_parts) -> DirectPlan::add_tpc(isa, tensors, srfs, R * n_parts, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor logits_or_vals, tensor in_indices,
          tensor max_val_out, tensor argmax_out,
          int vocab_offset, int flags, int n_parts) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int V = get_dim_size(logits_or_vals, 0);
    const int is_f32 = flags & 1;
    const int reduce_partials = (flags >> 1) & 1;
    const int parts = (reduce_partials || n_parts <= 1) ? 1 : n_parts;

    const float64 v_ninf = as_float64((int64)0xff800000);
    const int64 v_imax = (int64)0x7fffffff;
    const int64 lane64 = as_int64(read_lane_id_4b_b());
    const int64 lane2x = lane64 << 1;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = (parts == 1) ? item : (item / parts);
        const int part = (parts == 1) ? 0 : (item - r * parts);

        float64 bv = v_ninf;
        int64 bi = v_imax;

        if (reduce_partials) {
            // Stage-2 / Post-AllGather reduction over K (val, idx) pairs with lowest global-index tie-break.
#pragma nounroll
            for (int c = 0; c < V; c += 64) {
                const int rem = V - c;
                const int5 coord = {c, r, 0, 0, 0};
                float64 lv;
                int64 li;
                if (rem >= 64) {
                    lv = v_f32_ld_tnsr_b(coord, logits_or_vals);
                    li = v_i32_ld_tnsr_b(coord, in_indices);
                } else {
                    lv = v_f32_ld_tnsr_partial_b(coord, logits_or_vals, rem - 1, 0, 0, v_ninf);
                    li = v_i32_ld_tnsr_partial_b(coord, in_indices, rem - 1, 0, 0, v_imax);
                    const bool64 oob = v_i32_cmp_geq_b(lane64, rem);
                    lv = v_f32_mov_vb(v_ninf, 0, lv, oob, 0);
                    li = v_i32_mov_vb(v_imax, 0, li, oob, 0);
                }
                const float64 nbv = v_f32_max_b(bv, lv);
                const int64 c_old = v_i32_sel_eq_f32_b(bv, nbv, bi, v_imax);
                const int64 c_new = v_i32_sel_eq_f32_b(lv, nbv, li, v_imax);
                bv = nbv;
                bi = v_i32_min_b(c_old, c_new);
            }
        } else {
            // Partition [0, V) aligned to 128 elements for BF16 (64 for F32) so inner loop stays aligned!
            const int blk = is_f32 ? 64 : 128;
            const int n_blks = (V + blk - 1) / blk;
            const int b_beg = (n_blks * part) / parts;
            const int b_end = (n_blks * (part + 1)) / parts;
            const int c_beg = b_beg * blk;
            const int c_end_raw = b_end * blk;
            const int c_end = (c_end_raw < V) ? c_end_raw : V;

            if (c_beg < c_end) {
                if (!is_f32) {
                    // BF16 zero-shuffle dual-pipeline scan (even 64 + odd 64 in parallel!)
                    float64 bv_e = v_ninf, bv_o = v_ninf;
                    int64 bi_e = v_imax, bi_o = v_imax;

                    // Peel first tile so even all-(-inf) inputs return lowest valid column index.
                    {
                        const int rem0 = c_end - c_beg;
                        const int5 coord0 = {c_beg, r, 0, 0, 0};
                        const bfloat128 lb0 = (rem0 >= 128)
                            ? v_bf16_ld_tnsr_b(coord0, logits_or_vals)
                            : v_bf16_ld_tnsr_partial_b(coord0, logits_or_vals, rem0 - 1, 0, 0, (bfloat128)0);
                        const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(lb0);
                        const int64 ce0 = (int64)c_beg + lane2x;
                        const int64 co0 = ce0 + 1;
                        if (rem0 >= 128) {
                            bv_e = p0.v1; bi_e = ce0;
                            bv_o = p0.v2; bi_o = co0;
                        } else {
                            const bool64 ve = v_i32_cmp_less_b(ce0, c_end);
                            const bool64 vo = v_i32_cmp_less_b(co0, c_end);
                            bv_e = v_f32_mov_vb(p0.v1, 0, v_ninf, ve, 0);
                            bi_e = v_i32_mov_vb(ce0, 0, v_imax, ve, 0);
                            bv_o = v_f32_mov_vb(p0.v2, 0, v_ninf, vo, 0);
                            bi_o = v_i32_mov_vb(co0, 0, v_imax, vo, 0);
                        }
                    }

                    const int c_full_end = c_end & ~127;
#pragma nounroll
                    for (int c = c_beg + 128; c < c_full_end; c += 128) {
                        const float64_pair_t p = v_convert_bf16_to_f32_all_b(
                            v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, logits_or_vals));
                        const int64 ce = (int64)c + lane2x;
                        const int64 co = ce + 1;
                        bi_e = v_i32_sel_grt_f32_b(p.v1, bv_e, ce, bi_e);
                        bv_e = v_f32_max_b(bv_e, p.v1);
                        bi_o = v_i32_sel_grt_f32_b(p.v2, bv_o, co, bi_o);
                        bv_o = v_f32_max_b(bv_o, p.v2);
                    }

                    if (c_full_end > c_beg && c_full_end < c_end) {
                        const int rem = c_end - c_full_end;
                        const bfloat128 lb = v_bf16_ld_tnsr_partial_b(
                            (int5){c_full_end, r, 0, 0, 0}, logits_or_vals, rem - 1, 0, 0, (bfloat128)0);
                        const float64_pair_t p = v_convert_bf16_to_f32_all_b(lb);
                        const int64 ce = (int64)c_full_end + lane2x;
                        const int64 co = ce + 1;
                        const bool64 ve = v_i32_cmp_less_b(ce, c_end);
                        const bool64 vo = v_i32_cmp_less_b(co, c_end);
                        const float64 ev = v_f32_mov_vb(p.v1, 0, v_ninf, ve, 0);
                        const float64 od = v_f32_mov_vb(p.v2, 0, v_ninf, vo, 0);
                        bi_e = v_i32_sel_grt_f32_b(ev, bv_e, ce, bi_e);
                        bv_e = v_f32_max_b(bv_e, ev);
                        bi_o = v_i32_sel_grt_f32_b(od, bv_o, co, bi_o);
                        bv_o = v_f32_max_b(bv_o, od);
                    }

                    // Merge even and odd pipelines with exact lowest-index tie-breaking
                    bv = v_f32_max_b(bv_e, bv_o);
                    const int64 ce_win = v_i32_sel_eq_f32_b(bv_e, bv, bi_e, v_imax);
                    const int64 co_win = v_i32_sel_eq_f32_b(bv_o, bv, bi_o, v_imax);
                    bi = v_i32_min_b(ce_win, co_win);
                } else {
                    // FP32 scan with peeled first tile + tail mask
                    {
                        const int rem0 = c_end - c_beg;
                        const int5 coord0 = {c_beg, r, 0, 0, 0};
                        const int64 col0 = (int64)c_beg + lane64;
                        if (rem0 >= 64) {
                            bv = v_f32_ld_tnsr_b(coord0, logits_or_vals);
                            bi = col0;
                        } else {
                            const float64 lv0 = v_f32_ld_tnsr_partial_b(coord0, logits_or_vals, rem0 - 1, 0, 0, v_ninf);
                            const bool64 v0 = v_i32_cmp_less_b(col0, c_end);
                            bv = v_f32_mov_vb(lv0, 0, v_ninf, v0, 0);
                            bi = v_i32_mov_vb(col0, 0, v_imax, v0, 0);
                        }
                    }

                    const int c_full_end = c_end & ~63;
#pragma nounroll
                    for (int c = c_beg + 64; c < c_full_end; c += 64) {
                        const float64 lv = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, logits_or_vals);
                        const int64 col = (int64)c + lane64;
                        bi = v_i32_sel_grt_f32_b(lv, bv, col, bi);
                        bv = v_f32_max_b(bv, lv);
                    }

                    if (c_full_end > c_beg && c_full_end < c_end) {
                        const int rem = c_end - c_full_end;
                        const float64 lv_raw = v_f32_ld_tnsr_partial_b(
                            (int5){c_full_end, r, 0, 0, 0}, logits_or_vals, rem - 1, 0, 0, v_ninf);
                        const int64 col = (int64)c_full_end + lane64;
                        const bool64 vmask = v_i32_cmp_less_b(col, c_end);
                        const float64 lv = v_f32_mov_vb(lv_raw, 0, v_ninf, vmask, 0);
                        bi = v_i32_sel_grt_f32_b(lv, bv, col, bi);
                        bv = v_f32_max_b(bv, lv);
                    }
                }
            }
        }

        // Pure-VRF horizontal reduction: global max + lowest winning index
        const float64 gmax = dm_row_max(bv);
        const int64 win_cand = v_i32_sel_eq_f32_b(bv, gmax, bi, v_imax);
        int64 gmin_idx = dm_row_min_i32(win_cand);
        if (!reduce_partials) {
            gmin_idx = v_i32_sel_eq_i32_b(gmin_idx, v_imax, v_imax, gmin_idx + vocab_offset);
        }

        const int5 out_c = {part, r, 0, 0, 0};
        v_f32_st_tnsr_partial(out_c, max_val_out, gmax, 0, 0);
        v_i32_st_tnsr_partial(out_c, argmax_out, gmin_idx, 0, 0);
    }
}
