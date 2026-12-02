// Direct-SCAL Standalone TPC-C Kernel: Fused Sparse K6 Top-K Threshold (Radix-16/4) + Hybrid Dense/Sparse Emit.
//
// Clean standalone port of silicon-proven ep4/metal/kernels/metal_k6_threshold16.c + metal_k6_emit.c:
//   Because every query row r is 100% independent, Stage 1 (threshold + bitmap metadata) and Stage 2
//   (ascending top-K index emission with -1 padding) run back-to-back on the SAME TPC core per row (mode=3),
//   eliminating an entire inter-kernel SOB barrier while keeping metadata hot in SRAM/L1D!
//   Also supports split execution via flags (mode=1 threshold-only, mode=2 emit-only) and optional on-the-fly
//   raw BF16 -> order-preserving U16 key conversion (flags & 4)!
//
// Tensors (dim 0 fastest):
//   0 valid_t   I32  [R]       number of reachable compressed positions per query row
//   1 keys      BF16/U16 [L,R] indexer score keys (pre-encoded U16 if !(flags&4), or raw BF16 if (flags&4))
//   2 metadata  I32  [M, R]    scratch metadata workspace in SRAM/HBM (M = 64 + ceil(ceil(L/2048)/64)*64 + 2*(L/32))
//   3 indices   I32  [K, R]    ascending selected compressed indices (-1 padded; K=512 for DSv4.1-Flash!)
// Scalar SRFs:
//   S0 int flags  (bit 0: run_threshold; bit 1: run_emit; bit 2: raw_bf16_scores)
//                 (default 3 = fused threshold + emit on pre-encoded U16 keys; 7 = fused on raw BF16 scores!)
// Index space: dim 1 = row [0..R) -> DirectPlan::add_tpc(isa, tensors, srfs, R, 24).
#pragma clang fp contract(off)

#define K6_META_VALID 20
#define K6_META_CHUNKS 64
#define K6_KEY_TILES 256  // 32768 u16 keys = 64 KiB VLM

__local__ ushort128 k6_key_cache[K6_KEY_TILES];
__local__ int64 k6_wg_v[8];
__local__ int64 k6_we_v[8];

static inline uint64 k6_sum_broadcast(int64 value) {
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

static inline uint64 k6_pack_half(bool64 predicate) {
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

static inline uint64 k6_pack_words(uint64 first, uint64 second) {
    uint64 words = v_u32_mov_dual_group_b(first, 0x000000f0u, 2, 0, SW_WR_LOWER_GROUP, first);
    words = v_u32_mov_dual_group_b(second, 0x00000f00u, 0, 0, SW_WR_LOWER_GROUP, words);
    return v_u32_mov_dual_group_b(second, 0x0000f000u, 2, 0, SW_WR_LOWER_GROUP, words);
}

static inline int64 k6_sum16(short128 value) {
    const int128 wide = convert_short128_to_int128(value, SW_LINEAR);
    return (int64)k6_sum_broadcast(wide.v1 + wide.v2);
}

static inline ushort128 k6_narrow(uint64 value) {
    return convert_uint128_to_ushort128((uint128){value, value}, SW_LINEAR);
}

static inline ushort128 k6_key_tile(tensor keys, int row, int tile, int columns, int raw_bf16) {
    const int col = tile * 128;
    ushort128 u;
    if (col + 128 <= columns) {
        u = v_u16_ld_tnsr_b((int5){col, row, 0, 0, 0}, keys);
    } else {
        u = v_u16_ld_tnsr_partial_b((int5){col, row, 0, 0, 0}, keys, columns - col - 1, 0, 0, (ushort128)0);
    }
    if (raw_bf16) {
        // Strictly order-preserving BF16 -> U16 key in 2 vector ops:
        //   pos (bit15=0) -> u ^ 0x8000; neg (bit15=1) -> u ^ 0xffff.
        const short128 s = *((const short128*)&u);
        const ushort128 mask = (*((const ushort128*)&(short128){s >> 15})) | (unsigned short)0x8000u;
        u = u ^ mask;
    }
    return u;
}

static inline uint64 k6_popcnt32(uint64 x) {
    const uchar256 c = v_u32_popcnt_b(x, SW_COUNT_ONES);
    return *((const uint64*)&c) & 0xffu;
}

#define K6_EM_STEP(s)                                                   \
    {                                                                   \
        const uint64 q_ = p_ + (s);                                     \
        const uint64 c_ = k6_popcnt32(m_ & (((uint64)1u << q_) - 1u));  \
        p_ = v_u32_sel_leq_u32_b(c_, ip_, q_, p_);                      \
    }

#define K6_EM_PUSH(val)                                                                             \
    {                                                                                               \
        buffer = v_i32_mov_vb((int64)(val), 0, buffer, v_i32_cmp_eq_b(lane_i, fill), 0);            \
        if (++fill == 64) {                                                                         \
            v_i32_st_tnsr((int5){written, row, 0, 0, 0}, indices, buffer);                          \
            written += 64;                                                                          \
            fill = 0;                                                                               \
        }                                                                                           \
    }

#define K6_EM_WORD(bits, word_idx)                                                                  \
    {                                                                                               \
        unsigned int left_ = (bits);                                                                \
        const int base_ = (word_idx) * 32;                                                          \
        while (left_) {                                                                             \
            K6_EM_PUSH(base_ + (int)s_u32_find_first(left_, SW_FIND_ONE | SW_LSB))                  \
            left_ &= left_ - 1u;                                                                    \
        }                                                                                           \
    }

#define K6_EM_FLUSH()                                                                               \
    if (fill) {                                                                                     \
        v_i32_st_tnsr_partial((int5){written, row, 0, 0, 0}, indices, buffer, fill - 1, 0);         \
        written += fill;                                                                            \
        fill = 0;                                                                                   \
    }

void main(tensor valid_t, tensor keys, tensor metadata, tensor indices, int flags) {
    const int columns = get_dim_size(keys, 0);
    const int width = get_dim_size(indices, 0);
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int chunks = (columns + 2047) / 2048;
    const int words = columns / 32;
    const int bitmap0 = K6_META_CHUNKS + ((chunks + 63) / 64) * 64;

    const int do_thresh = flags & 1;
    const int do_emit = (flags >> 1) & 1;
    const int raw_bf16 = (flags >> 2) & 1;

    const uint64 lane_u = (uint64)V_LANE_ID_32;
    const int64 lane_i = (int64)V_LANE_ID_32;

    for (int row = begin[1]; row < end[1]; ++row) {
        // ---- Stage 1: Radix-16 / Radix-4 Threshold + Single-Pass Merged Bitmap & Worker Prefix Metadata ----
        if (do_thresh) {
            int valid = s_i32_ld_g((__global__ int*)gen_addr((int5){row, 0, 0, 0, 0}, valid_t));
            if (valid > columns) valid = columns;
            if (valid < 0) valid = 0;
            const int tiles = (valid + 127) / 128;
            const int cached = tiles <= K6_KEY_TILES;
            if (cached) {
                const int full_tiles_128 = valid >> 7;
                int lt = 0;
#pragma nounroll
                for (; lt + 3 < full_tiles_128; lt += 4) {
                    const int c0 = lt << 7;
                    ushort128 u0 = v_u16_ld_tnsr_b((int5){c0, row, 0, 0, 0}, keys);
                    ushort128 u1 = v_u16_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, keys);
                    ushort128 u2 = v_u16_ld_tnsr_b((int5){c0 + 256, row, 0, 0, 0}, keys);
                    ushort128 u3 = v_u16_ld_tnsr_b((int5){c0 + 384, row, 0, 0, 0}, keys);
                    if (raw_bf16) {
                        const short128 s0 = *((const short128*)&u0);
                        const short128 s1 = *((const short128*)&u1);
                        const short128 s2 = *((const short128*)&u2);
                        const short128 s3 = *((const short128*)&u3);
                        u0 ^= (*((const ushort128*)&(short128){s0 >> 15})) | (unsigned short)0x8000u;
                        u1 ^= (*((const ushort128*)&(short128){s1 >> 15})) | (unsigned short)0x8000u;
                        u2 ^= (*((const ushort128*)&(short128){s2 >> 15})) | (unsigned short)0x8000u;
                        u3 ^= (*((const ushort128*)&(short128){s3 >> 15})) | (unsigned short)0x8000u;
                    }
                    k6_key_cache[lt + 0] = u0;
                    k6_key_cache[lt + 1] = u1;
                    k6_key_cache[lt + 2] = u2;
                    k6_key_cache[lt + 3] = u3;
                }
                for (; lt < tiles; ++lt) {
                    k6_key_cache[lt] = k6_key_tile(keys, row, lt, columns, raw_bf16);
                }
            }

            uint64 threshold = 0;
            if (valid >= width) {
                if (cached) {
                    for (int shift = 14; shift >= 0; shift -= 2) {
                        const uint64 t1_32 = threshold | ((uint64)1u << shift);
                        const uint64 t2_32 = threshold | ((uint64)2u << shift);
                        const uint64 t3_32 = threshold | ((uint64)3u << shift);
                        const ushort128 tr1 = k6_narrow(t1_32);
                        const ushort128 tr2 = k6_narrow(t2_32);
                        const ushort128 tr3 = k6_narrow(t3_32);
                        short128 c1a = 0, c2a = 0, c3a = 0;
                        short128 c1b = 0, c2b = 0, c3b = 0;
                        int tile = 0;
#pragma nounroll
                        for (; tile + 1 < tiles; tile += 2) {
                            const ushort128 ka = k6_key_cache[tile];
                            const ushort128 kb = k6_key_cache[tile + 1];
                            c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(ka, tr1), 0);
                            c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(ka, tr2), 0);
                            c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(ka, tr3), 0);
                            c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(kb, tr1), 0);
                            c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(kb, tr2), 0);
                            c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(kb, tr3), 0);
                        }
                        if (tile < tiles) {
                            const ushort128 k = k6_key_cache[tile];
                            c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1), 0);
                            c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2), 0);
                            c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3), 0);
                        }
                        threshold = v_u32_sel_geq_i32_b(k6_sum16(c1a + c1b), width, t1_32, threshold);
                        threshold = v_u32_sel_geq_i32_b(k6_sum16(c2a + c2b), width, t2_32, threshold);
                        threshold = v_u32_sel_geq_i32_b(k6_sum16(c3a + c3b), width, t3_32, threshold);
                    }
                } else {
                    for (int shift = 12; shift >= 0; shift -= 4) {
#define MK_TR(j) const uint64 tv##j = threshold | ((uint64)(j) << shift); const ushort128 tr##j = k6_narrow(tv##j);
                        MK_TR(1) MK_TR(2) MK_TR(3) MK_TR(4) MK_TR(5) MK_TR(6) MK_TR(7) MK_TR(8)
                        MK_TR(9) MK_TR(10) MK_TR(11) MK_TR(12) MK_TR(13) MK_TR(14) MK_TR(15)
#undef MK_TR
                        short128 c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0, c8 = 0;
                        short128 c9 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0, c14 = 0, c15 = 0;
#pragma nounroll
                        for (int tile = 0; tile < tiles; ++tile) {
                            const ushort128 k = k6_key_tile(keys, row, tile, columns, raw_bf16);
#define ACC_C(j) c##j = v_i16_add_vb(c##j, 1, 0, c##j, v_u16_cmp_geq_b(k, tr##j), 0);
                            ACC_C(1) ACC_C(2) ACC_C(3) ACC_C(4) ACC_C(5) ACC_C(6) ACC_C(7) ACC_C(8)
                            ACC_C(9) ACC_C(10) ACC_C(11) ACC_C(12) ACC_C(13) ACC_C(14) ACC_C(15)
#undef ACC_C
                        }
                        uint64 next_th = threshold;
#define SEL_D(j) next_th = v_u32_sel_geq_i32_b(k6_sum16(c##j), width, tv##j, next_th);
                        SEL_D(1) SEL_D(2) SEL_D(3) SEL_D(4) SEL_D(5) SEL_D(6) SEL_D(7) SEL_D(8)
                        SEL_D(9) SEL_D(10) SEL_D(11) SEL_D(12) SEL_D(13) SEL_D(14) SEL_D(15)
#undef SEL_D
                        threshold = next_th;
                    }
                }
            }

            int wb[9];
            for (int w = 0; w <= 8; ++w) wb[w] = (valid * w) / 8;
            for (int w = 0; w < 8; ++w) { k6_wg_v[w] = 0; k6_we_v[w] = 0; }
            int cur_w = 0;
            int64 cur_lg = 0, cur_le = 0;
            int64 hit_lanes = 0;

            const int active_chunks = (valid + 2047) / 2048;
            for (int chunk = 0; chunk < active_chunks; ++chunk) {
                int64 hits = 0;
                const int c0 = chunk * 2048;
                const int c1 = (c0 + 2048 < valid) ? (c0 + 2048) : valid;
                for (int col = c0; col < c1; col += 128) {
                    const int tile = col >> 7;
                    const int two = (col + 64 < c1);
                    const ushort128 key = (tile >= tiles)
                                              ? (ushort128)0
                                              : (cached ? k6_key_cache[tile] : k6_key_tile(keys, row, tile, columns, raw_bf16));
                    const uint128 wide = convert_ushort128_to_uint128(key, SW_LINEAR);
                    const int64 lane0 = lane_i + col;
                    const int64 lane1 = lane0 + 64;
                    const bool64 v0 = v_i32_cmp_less_b(lane0, valid);
                    const bool64 v1 = v_i32_cmp_less_b(lane1, valid);
                    const bool64 g0 = v0 & v_u32_cmp_grt_b(wide.v1, threshold);
                    const bool64 g1 = v1 & v_u32_cmp_grt_b(wide.v2, threshold);
                    const bool64 e0 = v0 & v_u32_cmp_eq_b(wide.v1, threshold);
                    const bool64 e1 = v1 & v_u32_cmp_eq_b(wide.v2, threshold);
                    const int nw = two ? 3 : 1;
                    v_u32_st_tnsr_partial((int5){bitmap0 + (col >> 5), row, 0, 0, 0}, metadata,
                                          k6_pack_words(k6_pack_half(g0), k6_pack_half(g1)), nw, 0);
                    v_u32_st_tnsr_partial((int5){bitmap0 + words + (col >> 5), row, 0, 0, 0}, metadata,
                                          k6_pack_words(k6_pack_half(g0 | e0), k6_pack_half(g1 | e1)), nw, 0);
                    hits = v_i32_add_vb(hits, 1, 0, hits, g0 | e0, 0);
                    hits = v_i32_add_vb(hits, 1, 0, hits, g1 | e1, 0);

                    if (col < valid) {
                        while (cur_w < 7 && col >= wb[cur_w + 1]) {
                            k6_wg_v[cur_w] += cur_lg;
                            k6_we_v[cur_w] += cur_le;
                            cur_lg = 0;
                            cur_le = 0;
                            ++cur_w;
                        }
                        const int tile_end = col + 128;
                        if (tile_end <= wb[cur_w + 1]) {
                            cur_lg = v_i32_add_vb(cur_lg, 1, 0, cur_lg, g0, 0);
                            cur_lg = v_i32_add_vb(cur_lg, 1, 0, cur_lg, g1, 0);
                            cur_le = v_i32_add_vb(cur_le, 1, 0, cur_le, e0, 0);
                            cur_le = v_i32_add_vb(cur_le, 1, 0, cur_le, e1, 0);
                        } else {
                            k6_wg_v[cur_w] += cur_lg;
                            k6_we_v[cur_w] += cur_le;
                            cur_lg = 0;
                            cur_le = 0;
                            int w = cur_w;
                            while (w < 8 && wb[w] < tile_end) {
                                const int f_w = wb[w];
                                const int l_w = wb[w + 1];
                                if (l_w > col && f_w < tile_end) {
                                    const bool64 in0 = v_i32_cmp_geq_b(lane0, f_w) & v_i32_cmp_less_b(lane0, l_w);
                                    const bool64 in1 = v_i32_cmp_geq_b(lane1, f_w) & v_i32_cmp_less_b(lane1, l_w);
                                    int64 bg = k6_wg_v[w];
                                    bg = v_i32_add_vb(bg, 1, 0, bg, in0 & g0, 0);
                                    bg = v_i32_add_vb(bg, 1, 0, bg, in1 & g1, 0);
                                    k6_wg_v[w] = bg;
                                    int64 be = k6_we_v[w];
                                    be = v_i32_add_vb(be, 1, 0, be, in0 & e0, 0);
                                    be = v_i32_add_vb(be, 1, 0, be, in1 & e1, 0);
                                    k6_we_v[w] = be;
                                }
                                ++w;
                            }
                            while (cur_w < 7 && tile_end >= wb[cur_w + 1]) ++cur_w;
                        }
                    }
                }
                hit_lanes = v_i32_mov_vb((int64)k6_sum_broadcast(hits), 0, hit_lanes,
                                         v_i32_cmp_eq_b(lane_i, chunk & 63), 0);
                if ((chunk & 63) == 63 || chunk == active_chunks - 1) {
                    v_i32_st_tnsr((int5){K6_META_CHUNKS + (chunk & ~63), row, 0, 0, 0}, metadata, hit_lanes);
                    hit_lanes = 0;
                }
            }
            k6_wg_v[cur_w] += cur_lg;
            k6_we_v[cur_w] += cur_le;

#define M_PUT(i, v) meta = v_i32_mov_vb((int64)(v), 0, meta, v_i32_cmp_eq_b(lane_i, i), 0)
            int64 meta = 0;
            int64 greater = 0, equal = 0;
            for (int w = 0; w < 8; ++w) {
                M_PUT(2 + w * 2, greater);
                M_PUT(3 + w * 2, equal);
                greater += (int64)k6_sum_broadcast(k6_wg_v[w]);
                equal += (int64)k6_sum_broadcast(k6_we_v[w]);
            }
            M_PUT(18, greater);
            M_PUT(19, equal);
            M_PUT(0, (int64)threshold);
            M_PUT(1, greater);
            M_PUT(K6_META_VALID, valid);
#undef M_PUT
            v_i32_st_tnsr((int5){0, row, 0, 0, 0}, metadata, meta);
        }

        // ---- Stage 2: Hybrid Dense-Popcnt / Sparse-4Word Ascending Index Emit ----
        if (do_emit) {
            const int greater_total = s_i32_ld_g((__global__ int*)gen_addr((int5){1, row, 0, 0, 0}, metadata));
            const int valid = s_i32_ld_g((__global__ int*)gen_addr((int5){K6_META_VALID, row, 0, 0, 0}, metadata));
            const int budget = width - greater_total;

            for (int worker = 0; worker < 8; ++worker) {
                const int greater = s_i32_ld_g((__global__ int*)gen_addr((int5){2 + worker * 2, row, 0, 0, 0}, metadata));
                int equal = s_i32_ld_g((__global__ int*)gen_addr((int5){3 + worker * 2, row, 0, 0, 0}, metadata));
                const int equal_end = s_i32_ld_g((__global__ int*)gen_addr((int5){5 + worker * 2, row, 0, 0, 0}, metadata));
                int written = greater + (equal < budget ? equal : budget);
                int fill = 0;
                int64 buffer = 0;

                const int mode = (equal >= budget) ? 0 : (equal_end <= budget ? 1 : 2);
                const int first = (valid * worker) / 8;
                const int last = (valid * (worker + 1)) / 8;
                const int map = bitmap0 + (mode == 1 ? words : 0);

                for (int chunk = first / 2048; chunk * 2048 < last; ++chunk) {
                    const int ch_hits = s_i32_ld_g((__global__ int*)gen_addr((int5){K6_META_CHUNKS + chunk, row, 0, 0, 0}, metadata));
                    if (ch_hits == 0) continue;

                    const int w0 = (chunk * 64 > first / 32) ? (chunk * 64) : (first / 32);
                    const int w1 = ((chunk + 1) * 64 < (last + 31) / 32) ? ((chunk + 1) * 64) : ((last + 31) / 32);

                    if (mode != 2 && ch_hits >= 160) {
                        K6_EM_FLUSH()
                        const int b0 = (chunk * 32 > first / 64) ? (chunk * 32) : (first / 64);
                        const int b1 = ((chunk + 1) * 32 < (last + 63) / 64) ? ((chunk + 1) * 32) : ((last + 63) / 64);
                        for (int g0 = b0; g0 < b1; g0 += 4) {
                            unsigned int lo[4], hi[4];
                            int nb[4], cb[4];
                            for (int u = 0; u < 4; ++u) {
                                const int blk = g0 + u;
                                lo[u] = 0u;
                                hi[u] = 0u;
                                if (blk < b1) {
                                    const int col0 = blk * 64;
                                    unsigned int l = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){map + 2 * blk, row, 0, 0, 0}, metadata));
                                    unsigned int h = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){map + 2 * blk + 1, row, 0, 0, 0}, metadata));
                                    if (col0 < first) {
                                        const int sft = first - col0;
                                        if (sft >= 32) { l = 0u; h &= 0xffffffffu << (sft - 32); }
                                        else l &= 0xffffffffu << sft;
                                    }
                                    if (col0 + 64 > last) {
                                        const int t = last - col0;
                                        if (t <= 32) { h = 0u; if (t < 32) l &= t ? (0xffffffffu >> (32 - t)) : 0u; }
                                        else h &= 0xffffffffu >> (64 - t);
                                    }
                                    lo[u] = l;
                                    hi[u] = h;
                                }
                                cb[u] = (int)s_u32_popcnt(lo[u], SW_COUNT_ONES);
                                nb[u] = cb[u] + (int)s_u32_popcnt(hi[u], SW_COUNT_ONES);
                            }
                            if ((nb[0] | nb[1] | nb[2] | nb[3]) == 0) continue;
                            uint64 col[4];
                            for (int u = 0; u < 4; ++u) {
                                const bool64 upper = v_u32_cmp_geq_b(lane_u, (unsigned int)cb[u]);
                                const uint64 m_ = v_u32_mov_vb((uint64)hi[u], 0, (uint64)lo[u], upper, 0);
                                const uint64 ip_ = v_u32_mov_vb(lane_u - (unsigned int)cb[u], 0, lane_u, upper, 0);
                                uint64 p_ = 0;
                                K6_EM_STEP(16) K6_EM_STEP(8) K6_EM_STEP(4) K6_EM_STEP(2) K6_EM_STEP(1)
                                col[u] = p_ + (unsigned int)((g0 + u) * 64) + v_u32_mov_vb((uint64)32u, 0, (uint64)0u, upper, 0);
                            }
                            for (int u = 0; u < 4; ++u) {
                                if (nb[u]) {
                                    v_i32_st_tnsr_partial((int5){written, row, 0, 0, 0}, indices, *((const int64*)&col[u]), nb[u] - 1, 0);
                                    written += nb[u];
                                }
                            }
                        }
                        continue;
                    }

                    int word = w0;
                    if (mode != 2) {
                        for (; word < w1 && (word * 32 < first || (word & 3)); ++word) {
                            unsigned int active = 0xffffffffu;
                            if (word == first / 32) active <<= first % 32;
                            if ((word + 1) * 32 > last) active &= 0xffffffffu >> (32 - last % 32);
                            const unsigned int b = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){map + word, row, 0, 0, 0}, metadata)) & active;
                            if (b) K6_EM_WORD(b, word)
                        }
                        for (; word + 4 <= w1 && (word + 4) * 32 <= last; word += 4) {
                            const unsigned int b0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){map + word, row, 0, 0, 0}, metadata));
                            const unsigned int b1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){map + word + 1, row, 0, 0, 0}, metadata));
                            const unsigned int b2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){map + word + 2, row, 0, 0, 0}, metadata));
                            const unsigned int b3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){map + word + 3, row, 0, 0, 0}, metadata));
                            if ((b0 | b1 | b2 | b3) == 0u) continue;
                            if (b0) K6_EM_WORD(b0, word)
                            if (b1) K6_EM_WORD(b1, word + 1)
                            if (b2) K6_EM_WORD(b2, word + 2)
                            if (b3) K6_EM_WORD(b3, word + 3)
                        }
                    }
                    for (; word < w1; ++word) {
                        unsigned int active = 0xffffffffu;
                        if (word == first / 32) active <<= first % 32;
                        if ((word + 1) * 32 > last) active &= 0xffffffffu >> (32 - last % 32);
                        unsigned int keep;
                        if (mode == 2) {
                            const unsigned int gb = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){bitmap0 + word, row, 0, 0, 0}, metadata));
                            unsigned int eb = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){bitmap0 + words + word, row, 0, 0, 0}, metadata)) & ~gb & active;
                            keep = gb & active;
                            while (eb && equal < budget) {
                                keep |= eb & (0u - eb);
                                eb &= eb - 1u;
                                ++equal;
                            }
                        } else {
                            keep = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){map + word, row, 0, 0, 0}, metadata)) & active;
                        }
                        if (keep) K6_EM_WORD(keep, word)
                    }
                }

                if (worker == 7 && written + fill < width) {
                    K6_EM_FLUSH()
                    const int64 neg1 = -1;
                    while (written < width) {
                        const int left = width - written;
                        v_i32_st_tnsr_partial((int5){written, row, 0, 0, 0}, indices, neg1, (left < 64 ? left : 64) - 1, 0);
                        written += 64;
                    }
                }
                K6_EM_FLUSH()
            }
        }
    }
}
