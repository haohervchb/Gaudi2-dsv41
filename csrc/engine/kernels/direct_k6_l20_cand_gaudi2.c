// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone TPC-C Kernel: On-Device L20 Block-8 Candidate Selection & In-Place Score Masking
// (L <= 1,048,576 [1M!], block_size = 8, topk_blocks = 2048 -> eliminates ALL D2H/CPU/H2D round-trips up to 1M!).
//
//   - valid <= 262,144 (<= 32,768 blocks): 100% VLM-resident (`l20c_bmax[256]`, 64 KiB VLM, zero HBM scratch!).
//   - 262,144 < valid <= 1,048,576 (<= 131,072 blocks): streams block maxes through tensor slot 4 `bmax_scratch`
//     (aliases `idx_meta_hbm_`, 0 extra HBM allocation!) with exact same radix-4 threshold & SWAR prefix-popcnt!
//
// 100% vectorized single-dispatch kernel (zero SLM arrays, zero STU->SLD hazards!), 100% mathematically bit-exact
// with `dsv41_engine.cpp:select_l20_candidate_mask_cpu` (including forced last_blk=+inf, > -inf filtering,
// lowest-block-index tie-breaking via 64-lane SWAR prefix-popcnt, and kBf16Neg1e30 = 0xf1a1u masking).
//
// Tensors (dim 0 fastest):
//   0 valid_t      I32  [R]            per-row compressed valid_len
//   1 scores       BF16 [L, R]         K6 indexer scores (dim-1 stride = max_idx_L)
//   2 cand_bits    I32  [4096, R]      1 bit/block bitmap (up to 131,072 blocks = 1,048,576 keys; 16 KiB/row)
//   3 cand_hdr     I32  [64, R]        256B-aligned per-row header ([0, row] = 1 active, 0 bypass)
//   4 bmax_scratch I16  [131072, R]    HBM scratch for ordered-u16 block maxes (used ONLY when valid > 262,144!)
// Scalar SRFs:
//   S0 int mode         (0 = build L20 bitmap from scores; 1 = apply bitmap in-place to scores)
//   S1 int topk_blocks  (2048 for DeepSeek-V4.1)
// Index space: dim 1 = row [0..R) -> DirectPlan::add_tpc(isa, tensors, srfs, R, active_tpc_count(R)).
#pragma clang fp contract(off)

#define L20C_MAX_TILES 256  // 256 * 128 = 32,768 blocks = 262,144 keys (64 KiB VLM)
#define L20C_MAX_KEYS 1048576

__local__ ushort128 l20c_bmax[L20C_MAX_TILES];

static inline ushort128 l20c_bf16_to_u16(ushort128 u) {
    const short128 s = *((const short128*)&u);
    const short128 sg = s >> 15;
    const ushort128 mask = (*((const ushort128*)&sg)) | (unsigned short)0x8000u;
    return u ^ mask;
}

static inline ushort128 l20c_key_tile(tensor scores, int row, int tile, int columns) {
    const int col = tile << 7;
    ushort128 u;
    if (col + 128 <= columns) {
        u = v_u16_ld_tnsr_b((int5){col, row, 0, 0, 0}, scores);
    } else {
        u = v_u16_ld_tnsr_partial_b((int5){col, row, 0, 0, 0}, scores, columns - col - 1, 0, 0, (ushort128)0xff80u);
    }
    return l20c_bf16_to_u16(u);
}

static inline uint64 l20c_sum_broadcast(int64 value) {
    value += v_i32_mov_dual_group_all_b(value, 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    value += v_i32_mov_dual_group_all_b(value, 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    value += v_i32_mov_group_b(value, 0xffffffffu, 63, 0);
#pragma loop_unroll(3)
    for (int shift = 4; shift > 0; shift >>= 1) {
        const uint64 mask = ((((uint64)V_LANE_ID_32 & 7u) ^ (unsigned int)shift) | 0x80u) * 0x01010101u;
        value += v_i32_shuffle_b(value, *((const uchar256*)&mask), 0, 0);
    }
    return (uint64)value;
}

static inline int64 l20c_sum16(short128 value) {
    const int128 wide = convert_short128_to_int128(value, SW_LINEAR);
    return (int64)l20c_sum_broadcast(wide.v1 + wide.v2);
}

static inline uint64 l20c_pack_half(bool64 predicate) {
    const uint64 lanes = (uint64)V_LANE_ID_32;
    uint64 bits = v_u32_mov_vb((uint64)1u << (lanes & 31u), 0, (uint64)0u, predicate, 0);
    bits |= v_u32_mov_dual_group_all_b(bits, 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    bits |= v_u32_mov_group_b(bits, 0xffffffffu, 63, 0);
#pragma loop_unroll(3)
    for (int shift = 4; shift > 0; shift >>= 1) {
        const uint64 mask = (((lanes & 7u) ^ (unsigned int)shift) | 0x80u) * 0x01010101u;
        bits |= v_u32_shuffle_b(bits, *((const uchar256*)&mask), 0, 0);
    }
    return bits;
}

static inline uint64 l20c_insert_4w(uint64 buf, uint64 p0, uint64 p1, int slot4, int64 lane_i) {
    const uint64 w0 = v_u32_mov_dual_group_all_b(p0, 0xffffffffu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), p0);
    const uint64 w1 = v_u32_mov_dual_group_all_b(p0, 0xffffffffu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), p0);
    const uint64 w2 = v_u32_mov_dual_group_all_b(p1, 0xffffffffu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), p1);
    const uint64 w3 = v_u32_mov_dual_group_all_b(p1, 0xffffffffu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), p1);
    buf = v_u32_mov_vb(w0, 0, buf, v_i32_cmp_eq_b(lane_i, slot4 + 0), 0);
    buf = v_u32_mov_vb(w1, 0, buf, v_i32_cmp_eq_b(lane_i, slot4 + 1), 0);
    buf = v_u32_mov_vb(w2, 0, buf, v_i32_cmp_eq_b(lane_i, slot4 + 2), 0);
    buf = v_u32_mov_vb(w3, 0, buf, v_i32_cmp_eq_b(lane_i, slot4 + 3), 0);
    return buf;
}

static inline uint64 l20c_swar_popcnt(uint64 x) {
    x = x - ((x >> 1) & (uint64)0x55555555u);
    x = (x & (uint64)0x33333333u) + ((x >> 2) & (uint64)0x33333333u);
    x = (x + (x >> 4)) & (uint64)0x0f0f0f0fu;
    x = x + (x >> 8);
    return (x + (x >> 16)) & (uint64)0x3fu;
}

static inline ushort128 l20c_bmax8_to_dg0(ushort128 u,
                                          uchar256 sel_x2, uchar256 sel_x4, uchar256 sel_x8,
                                          uchar256 sel_rep2, ushort128 lane32, ushort128 lane4) {
    uchar256 b = *((const uchar256*)&u);
    uchar256 sh = v_u8_shuffle_b(b, sel_x2, 0, b);
    u = v_u16_max_b(u, *((const ushort128*)&sh));
    b = *((const uchar256*)&u);
    sh = v_u8_shuffle_b(b, sel_x4, 0, b);
    u = v_u16_max_b(u, *((const ushort128*)&sh));
    b = *((const uchar256*)&u);
    sh = v_u8_shuffle_b(b, sel_x8, 0, b);
    u = v_u16_max_b(u, *((const ushort128*)&sh));

    const uchar256 c_b = v_u8_shuffle_b(*((const uchar256*)&u), sel_rep2, 0, *((const uchar256*)&u));
    const ushort128 c_u16 = *((const ushort128*)&c_b);
    const ushort128 sw_u16 = v_u16_mov_group_b(c_u16, 0xffffffffu, 63, 0);
    const ushort128 g4_u16 = v_u16_sel_less_u16_b(lane4, (unsigned short)2u, c_u16, sw_u16);
    const uint64 g4_u = *((const uint64*)&g4_u16);
    const uint64 t1_u = v_u32_mov_dual_group_b(g4_u, 0xffffffffu, 1, 0, MkWr(1, 1), g4_u);
    const uint64 t2_u = v_u32_mov_dual_group_b(g4_u, 0xffffffffu, 2, 0, MkWr(1, 1), g4_u);
    const uint64 t3_u = v_u32_mov_dual_group_b(g4_u, 0xffffffffu, 3, 0, MkWr(1, 1), g4_u);
    const ushort128 p01 = v_u16_sel_less_u16_b(lane32, (unsigned short)4u, g4_u16, *((const ushort128*)&t1_u));
    const ushort128 p23 = v_u16_sel_less_u16_b(lane32, (unsigned short)12u, *((const ushort128*)&t2_u), *((const ushort128*)&t3_u));
    return v_u16_sel_less_u16_b(lane32, (unsigned short)8u, p01, p23);
}

static inline ushort128 l20c_load_bmax(int use_hbm, tensor bmax_scratch, int row, int tile) {
    return use_hbm ? v_u16_ld_tnsr_b((int5){tile << 7, row, 0, 0, 0}, bmax_scratch) : l20c_bmax[tile];
}

static inline void l20c_store_bmax(int use_hbm, tensor bmax_scratch, int row, int tile, ushort128 val) {
    if (use_hbm) {
        v_u16_st_tnsr((int5){tile << 7, row, 0, 0, 0}, bmax_scratch, val);
    } else {
        l20c_bmax[tile] = val;
    }
}

static inline uint64 l20c_radix4_thresh(int n_items, int width, ushort128 lane_u16,
                                        int use_hbm, tensor bmax_scratch, int row) {
    const int full_tiles = n_items >> 7;
    const int rem = n_items & 127;
    const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);
    uint64 threshold = 0;
#pragma loop_unroll(1)
    for (int shift = 14; shift >= 0; shift -= 2) {
        const uint64 t1_32 = threshold | ((uint64)1u << shift);
        const uint64 t2_32 = threshold | ((uint64)2u << shift);
        const uint64 t3_32 = threshold | ((uint64)3u << shift);
        const ushort128 tr1 = convert_uint128_to_ushort128((uint128){t1_32, t1_32}, SW_LINEAR);
        const ushort128 tr2 = convert_uint128_to_ushort128((uint128){t2_32, t2_32}, SW_LINEAR);
        const ushort128 tr3 = convert_uint128_to_ushort128((uint128){t3_32, t3_32}, SW_LINEAR);
        short128 c1a = 0, c2a = 0, c3a = 0;
        short128 c1b = 0, c2b = 0, c3b = 0;
        int tile = 0;
#pragma loop_unroll(1)
        for (; tile + 1 < full_tiles; tile += 2) {
            const ushort128 ka = l20c_load_bmax(use_hbm, bmax_scratch, row, tile);
            const ushort128 kb = l20c_load_bmax(use_hbm, bmax_scratch, row, tile + 1);
            c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(ka, tr1), 0);
            c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(ka, tr2), 0);
            c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(ka, tr3), 0);
            c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(kb, tr1), 0);
            c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(kb, tr2), 0);
            c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(kb, tr3), 0);
        }
        if (tile < full_tiles) {
            const ushort128 k = l20c_load_bmax(use_hbm, bmax_scratch, row, tile);
            c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1), 0);
            c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2), 0);
            c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3), 0);
        }
        if (rem) {
            const ushort128 k = l20c_load_bmax(use_hbm, bmax_scratch, row, full_tiles);
            c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1) & rem_ok, 0);
            c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2) & rem_ok, 0);
            c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3) & rem_ok, 0);
        }
        threshold = v_u32_sel_geq_i32_b(l20c_sum16(c1a + c1b), width, t1_32, threshold);
        threshold = v_u32_sel_geq_i32_b(l20c_sum16(c2a + c2b), width, t2_32, threshold);
        threshold = v_u32_sel_geq_i32_b(l20c_sum16(c3a + c3b), width, t3_32, threshold);
    }
    return threshold;
}

void main(tensor valid_t, tensor scores, tensor cand_bits, tensor cand_hdr, tensor bmax_scratch,
          int mode, int topk_blocks) {
    const int columns = get_dim_size(scores, 0);
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const ushort128 lane_u16 = read_lane_id_2b_b();

    if (mode == 0) {
        const uint64 lanes = (uint64)V_LANE_ID_32;
        const int64 lane_i = (int64)V_LANE_ID_32;
        const uint64 mask_incl = v_u32_shr_b((uint64)0xffffffffu, (int64)(31u - (lanes & 31u)));
        const bool64 hi_half = v_u32_cmp_geq_b(lanes, 32u);
        const uchar256 lane_1b = read_lane_id_1b_b();
        const ushort128 lane32 = lane_u16 & (unsigned short)31u;
        const ushort128 lane4 = lane_u16 & (unsigned short)3u;
        const uchar256 sel_x2 = ((lane_1b ^ (unsigned char)2u) & (unsigned char)31u) | (unsigned char)0x80u;
        const uchar256 sel_x4 = ((lane_1b ^ (unsigned char)4u) & (unsigned char)31u) | (unsigned char)0x80u;
        const uchar256 sel_x8 = ((lane_1b ^ (unsigned char)8u) & (unsigned char)31u) | (unsigned char)0x80u;
        const uchar256 sel_rep2 = ((lane_1b & (unsigned char)1u) | ((lane_1b & (unsigned char)2u) << 3)) | (unsigned char)0x80u;
        const int min_active = topk_blocks << 3;  // 16384 for topk_blocks=2048
        const int scratch_cap = get_dim_size(bmax_scratch, 0);

        for (int row = begin[1]; row < end[1]; ++row) {
            int valid = s_i32_ld_g((__global__ int*)gen_addr((int5){row, 0, 0, 0, 0}, valid_t));
            if (valid > columns) valid = columns;
            const int n_blks = (valid + 7) >> 3;
            const int use_hbm = (valid > 262144);
            if (valid <= min_active || valid > L20C_MAX_KEYS || (use_hbm && scratch_cap < n_blks)) {
                v_i32_st_tnsr_partial((int5){0, row, 0, 0, 0}, cand_hdr, (int64)0, 0, 0);
                continue;
            }

            const int last_blk = (valid - 1) >> 3;
            const int blk_tiles = (n_blks + 127) >> 7;
            const int full_bt = valid >> 10;

#pragma loop_unroll(1)
            for (int bt = 0; bt < blk_tiles; ++bt) {
                const int t0 = bt << 3;
                ushort128 dgs[4];
                if (bt < full_bt) {
                    const int c0 = t0 << 7;
                    const ushort128 us[8] = {
                        l20c_bf16_to_u16(v_u16_ld_tnsr_b((int5){c0 + 0, row, 0, 0, 0}, scores)),
                        l20c_bf16_to_u16(v_u16_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, scores)),
                        l20c_bf16_to_u16(v_u16_ld_tnsr_b((int5){c0 + 256, row, 0, 0, 0}, scores)),
                        l20c_bf16_to_u16(v_u16_ld_tnsr_b((int5){c0 + 384, row, 0, 0, 0}, scores)),
                        l20c_bf16_to_u16(v_u16_ld_tnsr_b((int5){c0 + 512, row, 0, 0, 0}, scores)),
                        l20c_bf16_to_u16(v_u16_ld_tnsr_b((int5){c0 + 640, row, 0, 0, 0}, scores)),
                        l20c_bf16_to_u16(v_u16_ld_tnsr_b((int5){c0 + 768, row, 0, 0, 0}, scores)),
                        l20c_bf16_to_u16(v_u16_ld_tnsr_b((int5){c0 + 896, row, 0, 0, 0}, scores)),
                    };
#pragma loop_unroll(1)
                    for (int d = 0; d < 4; ++d) {
                        const ushort128 ma = l20c_bmax8_to_dg0(us[d << 1], sel_x2, sel_x4, sel_x8, sel_rep2, lane32, lane4);
                        const ushort128 mb = l20c_bmax8_to_dg0(us[(d << 1) + 1], sel_x2, sel_x4, sel_x8, sel_rep2, lane32, lane4);
                        dgs[d] = v_u16_sel_less_u16_b(lane32, (unsigned short)16u, ma, v_u16_mov_group_b(mb, 0xffffffffu, 63, 0));
                    }
                } else {
#pragma loop_unroll(1)
                    for (int d = 0; d < 4; ++d) {
                        const int ta = t0 + (d << 1);
                        const int tb = ta + 1;
                        ushort128 ua = (ushort128)0;
                        ushort128 ub = (ushort128)0;
                        if ((ta << 7) < valid) {
                            ua = l20c_key_tile(scores, row, ta, columns);
                            const int rem_a = valid - (ta << 7);
                            if (rem_a < 128) ua = v_u16_sel_less_u16_b(lane_u16, (unsigned short)rem_a, ua, (ushort128)0);
                        }
                        if ((tb << 7) < valid) {
                            ub = l20c_key_tile(scores, row, tb, columns);
                            const int rem_b = valid - (tb << 7);
                            if (rem_b < 128) ub = v_u16_sel_less_u16_b(lane_u16, (unsigned short)rem_b, ub, (ushort128)0);
                        }
                        const ushort128 ma = l20c_bmax8_to_dg0(ua, sel_x2, sel_x4, sel_x8, sel_rep2, lane32, lane4);
                        const ushort128 mb = l20c_bmax8_to_dg0(ub, sel_x2, sel_x4, sel_x8, sel_rep2, lane32, lane4);
                        dgs[d] = v_u16_sel_less_u16_b(lane32, (unsigned short)16u, ma, v_u16_mov_group_b(mb, 0xffffffffu, 63, 0));
                    }
                }
                uint64 packed = *((const uint64*)&dgs[0]);
                packed = v_u32_mov_dual_group_b(*((const uint64*)&dgs[1]), 0xffffffffu, 0, 1, MkWr(1, 1), packed);
                packed = v_u32_mov_dual_group_b(*((const uint64*)&dgs[2]), 0xffffffffu, 0, 2, MkWr(1, 1), packed);
                packed = v_u32_mov_dual_group_b(*((const uint64*)&dgs[3]), 0xffffffffu, 0, 3, MkWr(1, 1), packed);
                l20c_store_bmax(use_hbm, bmax_scratch, row, bt, *((const ushort128*)&packed));
            }

            // Force last_blk = +inf (ordered u16 0xffff > +inf 0xff80), matching select_l20_candidate_mask_cpu!
            {
                const int bt_last = last_blk >> 7;
                const unsigned short ln_last = (unsigned short)(last_blk & 127);
                const ushort128 prev = l20c_load_bmax(use_hbm, bmax_scratch, row, bt_last);
                const ushort128 forced = v_u16_sel_eq_u16_b(lane_u16, ln_last, (ushort128)0xffffu, prev);
                l20c_store_bmax(use_hbm, bmax_scratch, row, bt_last, forced);
            }

            const uint64 th_val = l20c_radix4_thresh(n_blks, topk_blocks, lane_u16, use_hbm, bmax_scratch, row);
            const uint64 neg_inf_u16 = (uint64)0x007fu;  // ordered u16 for BF16 -inf (0xff80)
            const uint64 gt_thr = v_u32_max_b(th_val, neg_inf_u16);

            // Pass 1: count strictly greater (> max(th_val, -inf))
            int64 gt_acc = 0;
#pragma loop_unroll(1)
            for (int t = 0; t < blk_tiles; ++t) {
                const uint128 bw = convert_ushort128_to_uint128(l20c_load_bmax(use_hbm, bmax_scratch, row, t), SW_LINEAR);
                const int base = t << 7;
                const bool64 g0 = v_i32_cmp_less_b(lane_i + base, n_blks) & v_u32_cmp_grt_b(bw.v1, gt_thr);
                const bool64 g1 = v_i32_cmp_less_b(lane_i + base + 64, n_blks) & v_u32_cmp_grt_b(bw.v2, gt_thr);
                gt_acc = v_i32_add_vb(gt_acc, 1, 0, gt_acc, g0, 0);
                gt_acc = v_i32_add_vb(gt_acc, 1, 0, gt_acc, g1, 0);
            }
            int64 eq_rem = v_i32_max_b((int64)topk_blocks - (int64)l20c_sum_broadcast(gt_acc), (int64)0);

            // Pass 2: exact lowest-index eq tie-breaking via 64-lane SWAR prefix-popcnt + coalesced 256B bitmap stores!
            uint64 keep_buf = 0;
#pragma loop_unroll(1)
            for (int t = 0; t < blk_tiles; ++t) {
                const uint128 bw = convert_ushort128_to_uint128(l20c_load_bmax(use_hbm, bmax_scratch, row, t), SW_LINEAR);
                const int base = t << 7;
                const bool64 v0 = v_i32_cmp_less_b(lane_i + base, n_blks) & v_u32_cmp_grt_b(bw.v1, neg_inf_u16);
                const bool64 v1 = v_i32_cmp_less_b(lane_i + base + 64, n_blks) & v_u32_cmp_grt_b(bw.v2, neg_inf_u16);
                const bool64 g0 = v0 & v_u32_cmp_grt_b(bw.v1, th_val);
                const bool64 g1 = v1 & v_u32_cmp_grt_b(bw.v2, th_val);
                const bool64 e0 = v0 & v_u32_cmp_eq_b(bw.v1, th_val);
                const bool64 e1 = v1 & v_u32_cmp_eq_b(bw.v2, th_val);

                // Half 0 (lanes 0..63)
                const uint64 ep0 = l20c_pack_half(e0);
                const uint64 ep0_lo = v_u32_mov_dual_group_all_b(ep0, 0xffffffffu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ep0);
                const uint64 ep0_hi = v_u32_mov_dual_group_all_b(ep0, 0xffffffffu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), ep0);
                const int64 c0_lo = (int64)l20c_swar_popcnt(ep0_lo);
                const int64 c0_hi = (int64)l20c_swar_popcnt(ep0_hi);
                const int64 pref0 = (int64)l20c_swar_popcnt(ep0 & mask_incl) + v_i32_mov_vb(c0_lo, 0, (int64)0, hi_half, 0);
                const bool64 take0 = g0 | (e0 & v_i32_cmp_leq_b(pref0, eq_rem));
                eq_rem = v_i32_max_b(eq_rem - (c0_lo + c0_hi), (int64)0);

                // Half 1 (lanes 64..127)
                const uint64 ep1 = l20c_pack_half(e1);
                const uint64 ep1_lo = v_u32_mov_dual_group_all_b(ep1, 0xffffffffu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), ep1);
                const uint64 ep1_hi = v_u32_mov_dual_group_all_b(ep1, 0xffffffffu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), ep1);
                const int64 c1_lo = (int64)l20c_swar_popcnt(ep1_lo);
                const int64 c1_hi = (int64)l20c_swar_popcnt(ep1_hi);
                const int64 pref1 = (int64)l20c_swar_popcnt(ep1 & mask_incl) + v_i32_mov_vb(c1_lo, 0, (int64)0, hi_half, 0);
                const bool64 take1 = g1 | (e1 & v_i32_cmp_leq_b(pref1, eq_rem));
                eq_rem = v_i32_max_b(eq_rem - (c1_lo + c1_hi), (int64)0);

                const uint64 kp0 = l20c_pack_half(take0);
                const uint64 kp1 = l20c_pack_half(take1);
                keep_buf = l20c_insert_4w(keep_buf, kp0, kp1, (t & 15) << 2, lane_i);
                if ((t & 15) == 15) {
                    v_u32_st_tnsr((int5){(t & ~15) << 2, row, 0, 0, 0}, cand_bits, keep_buf);
                }
            }
            if (blk_tiles & 15) {
                const int woff = (blk_tiles & ~15) << 2;
                const int rem_w = (blk_tiles & 15) << 2;
                v_u32_st_tnsr_partial((int5){woff, row, 0, 0, 0}, cand_bits, keep_buf, rem_w - 1, 0);
            }
            v_i32_st_tnsr_partial((int5){0, row, 0, 0, 0}, cand_hdr, (int64)1, 0, 0);
        }
        return;
    }

    if (mode == 1) {
        const short128 blk_in_tile = *((const short128*)&lane_u16) >> 3;  // 0..15
        const ushort128 neg1e30 = (ushort128)0xf1a1u;                     // ~ -1e30 in BF16

        for (int row = begin[1]; row < end[1]; ++row) {
            const int active = s_i32_ld_g((__global__ int*)gen_addr((int5){0, row, 0, 0, 0}, cand_hdr));
            if (!active) continue;
            int valid = s_i32_ld_g((__global__ int*)gen_addr((int5){row, 0, 0, 0, 0}, valid_t));
            if (valid > columns) valid = columns;
            if (valid <= 0) continue;

            const int n_tiles = (valid + 127) >> 7;
#pragma loop_unroll(1)
            for (int t = 0; t < n_tiles; ++t) {
                const unsigned int w32 =
                    s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){t >> 1, row, 0, 0, 0}, cand_bits));
                const unsigned int m16 = (t & 1) ? (w32 >> 16) : (w32 & 0xffffu);
                if (m16 == 0xffffu) continue;
                const int col = t << 7;
                if (m16 == 0u && col + 128 <= valid) {
                    v_u16_st_tnsr((int5){col, row, 0, 0, 0}, scores, neg1e30);
                    continue;
                }
                const int full_col = (col + 128 <= columns);
                const ushort128 u = full_col
                                        ? v_u16_ld_tnsr_b((int5){col, row, 0, 0, 0}, scores)
                                        : v_u16_ld_tnsr_partial_b((int5){col, row, 0, 0, 0}, scores,
                                                                  columns - col - 1, 0, 0, (ushort128)0);
                const ushort128 bit = v_u16_shr_b((ushort128)(unsigned short)m16, blk_in_tile) & (unsigned short)1u;
                ushort128 out = v_u16_sel_eq_u16_b(bit, (unsigned short)0u, neg1e30, u);
                const int rem = valid - col;
                if (rem < 128) {
                    out = v_u16_sel_less_u16_b(lane_u16, (unsigned short)rem, out, u);
                }
                if (full_col) {
                    v_u16_st_tnsr((int5){col, row, 0, 0, 0}, scores, out);
                } else {
                    v_u16_st_tnsr_partial((int5){col, row, 0, 0, 0}, scores, out, columns - col - 1, 0);
                }
            }
        }
    }
}
