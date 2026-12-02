// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone TPC-C Kernel: 3-Stage Exact Block-8 VLM + On-Chip SRAM K6 Top-K (L <= 262,144, K <= 512).
//
// Cuts long-context 131K K6 top-K HBM reads from 5.0x -> 1.03x (1 streaming bmax8 pass +
// vector gather of <=512 surviving 8-key blocks = <=4,096 keys!), with all intermediate bitmaps (736 KiB for 64 rows)
// resident in Gaudi2 on-chip SRAM. 100% mathematically bit-exact including lowest-index tie-breaking.
//
// Tensors (dim 0 fastest):
//   0 valid_t   I32      [R]
//   1 keys      BF16/U16 [L, R]
//   2 metadata  I32      [2944, R]  (on-chip SRAM scratch: 11.5 KiB/row -> 736 KiB for R=64)
//   3 indices   I32      [K, R]     (ascending top-K indices, -1 padded; K <= 512)
// Scalar SRFs:
//   S0 int flags:
//     bit 0: stage 1 (b8_filter: 1 streaming read of keys -> bmax8 VLM radix-4 -> SRAM blk bitmaps)
//     bit 1: stage 2 (b8_load:   read <=4 KiB SRAM blk bitmaps -> gather <=512 blocks -> SRAM key bitmaps)
//     bit 2: stage 3 (b8_emit:   read <=3 KiB SRAM key bitmaps + blk_ids -> emit ascending top-K)
//     bit 3: raw_bf16_scores (on-the-fly order-preserving BF16 -> U16 key conversion)
// Index space: dim 1 = row [0..R) -> DirectPlan::add_tpc(isa, tensors, srfs, R, 24).
#pragma clang fp contract(off)

#define K6_B8_TILES    256  // 32768 u16 block-maxes = 64 KiB VLM (covers L <= 262,144)
#define K6_B8_CHUNKS   64
#define K6_B8_CHUNKS_GT 72  // 8 words (256 bits) of tile-has-gt (> th) mask for instant eq_rem==0 skip
#define K6_B8_BLK_IDS  128
#define K6_B8_KEY_GT   640
#define K6_B8_KEY_GE   768
#define K6_B8_BLK_GT   896
#define K6_B8_BLK_GE   1920

#ifndef K6_B8_DIRECT_S3_ONLY
__local__ ushort128 k6b8_cache[K6_B8_TILES];
#endif
#if !defined(K6_B8_DIRECT_S1_ONLY) && !defined(K6_B8_DIRECT_S3_ONLY)
__local__ int k6b8_blk_ids[512];
__local__ unsigned int k6b8_slm_gt[128];
__local__ unsigned int k6b8_slm_ge[128];
#endif
#ifndef K6_B8_DIRECT_S1_ONLY
__local__ int k6b8_out_ids[512];
#endif

#ifndef K6_B8_DIRECT_S3_ONLY
static inline ushort128 k6b8_bf16_to_u16(ushort128 u) {
    const short128 s = *((const short128*)&u);
    const short128 sg = s >> 15;
    const ushort128 mask = (*((const ushort128*)&sg)) | (unsigned short)0x8000u;
    return u ^ mask;
}

static inline ushort128 k6b8_key_tile(tensor keys, int row, int tile, int columns, int raw_bf16) {
    const int col = tile << 7;
    ushort128 u;
    if (col + 128 <= columns) {
        u = v_u16_ld_tnsr_b((int5){col, row, 0, 0, 0}, keys);
    } else {
        u = v_u16_ld_tnsr_partial_b((int5){col, row, 0, 0, 0}, keys, columns - col - 1, 0, 0, (ushort128)0);
    }
    if (raw_bf16) u = k6b8_bf16_to_u16(u);
    return u;
}

static inline uint64 k6b8_sum_broadcast(int64 value, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    value += v_i32_mov_dual_group_all_b(value, 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    value += v_i32_mov_dual_group_all_b(value, 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    value += v_i32_mov_group_b(value, 0xffffffffu, 63, 0);
    value += v_i32_shuffle_b(value, sh4, 0, 0);
    value += v_i32_shuffle_b(value, sh2, 0, 0);
    value += v_i32_shuffle_b(value, sh1, 0, 0);
    return (uint64)value;
}
#endif

#define K6B8_SUM_BCAST3(V0, V1, V2, SH4, SH2, SH1) do {                                                         \
    (V0) += v_i32_mov_dual_group_all_b((V0), 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);                    \
    (V1) += v_i32_mov_dual_group_all_b((V1), 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);                    \
    (V2) += v_i32_mov_dual_group_all_b((V2), 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);                    \
    (V0) += v_i32_mov_dual_group_all_b((V0), 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);                    \
    (V1) += v_i32_mov_dual_group_all_b((V1), 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);                    \
    (V2) += v_i32_mov_dual_group_all_b((V2), 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);                    \
    (V0) += v_i32_mov_group_b((V0), 0xffffffffu, 63, 0);                                                        \
    (V1) += v_i32_mov_group_b((V1), 0xffffffffu, 63, 0);                                                        \
    (V2) += v_i32_mov_group_b((V2), 0xffffffffu, 63, 0);                                                        \
    (V0) += v_i32_shuffle_b((V0), (SH4), 0, 0);                                                                 \
    (V1) += v_i32_shuffle_b((V1), (SH4), 0, 0);                                                                 \
    (V2) += v_i32_shuffle_b((V2), (SH4), 0, 0);                                                                 \
    (V0) += v_i32_shuffle_b((V0), (SH2), 0, 0);                                                                 \
    (V1) += v_i32_shuffle_b((V1), (SH2), 0, 0);                                                                 \
    (V2) += v_i32_shuffle_b((V2), (SH2), 0, 0);                                                                 \
    (V0) += v_i32_shuffle_b((V0), (SH1), 0, 0);                                                                 \
    (V1) += v_i32_shuffle_b((V1), (SH1), 0, 0);                                                                 \
    (V2) += v_i32_shuffle_b((V2), (SH1), 0, 0);                                                                 \
} while (0)

#define K6B8_PACK16_PAIR(G16, GE16, GT_W, GE_W, BIT16, SH8, SH4, SH2, SH1, PICK_MG) do {                        \
    ushort128 mg_ = v_u16_mov_vb((BIT16), 0, (ushort128)0u, (G16), 0);                                          \
    ushort128 me_ = v_u16_mov_vb((BIT16), 0, (ushort128)0u, (GE16), 0);                                         \
    uchar256 s0_, s1_;                                                                                           \
    s0_ = v_u8_shuffle_b(*((const uchar256*)&mg_), (SH8), 0, *((const uchar256*)&mg_));                         \
    s1_ = v_u8_shuffle_b(*((const uchar256*)&me_), (SH8), 0, *((const uchar256*)&me_));                         \
    mg_ |= *((const ushort128*)&s0_);                                                                            \
    me_ |= *((const ushort128*)&s1_);                                                                            \
    s0_ = v_u8_shuffle_b(*((const uchar256*)&mg_), (SH4), 0, *((const uchar256*)&mg_));                         \
    s1_ = v_u8_shuffle_b(*((const uchar256*)&me_), (SH4), 0, *((const uchar256*)&me_));                         \
    mg_ |= *((const ushort128*)&s0_);                                                                            \
    me_ |= *((const ushort128*)&s1_);                                                                            \
    s0_ = v_u8_shuffle_b(*((const uchar256*)&mg_), (SH2), 0, *((const uchar256*)&mg_));                         \
    s1_ = v_u8_shuffle_b(*((const uchar256*)&me_), (SH2), 0, *((const uchar256*)&me_));                         \
    mg_ |= *((const ushort128*)&s0_);                                                                            \
    me_ |= *((const ushort128*)&s1_);                                                                            \
    s0_ = v_u8_shuffle_b(*((const uchar256*)&mg_), (SH1), 0, *((const uchar256*)&mg_));                         \
    s1_ = v_u8_shuffle_b(*((const uchar256*)&me_), (SH1), 0, *((const uchar256*)&me_));                         \
    mg_ |= *((const ushort128*)&s0_);                                                                            \
    me_ |= *((const ushort128*)&s1_);                                                                            \
    const ushort128 mg_sw_ = v_u16_mov_group_b(mg_, 0xffffffffu, 63, 0);                                         \
    const ushort128 me_sw_ = v_u16_mov_group_b(me_, 0xffffffffu, 63, 0);                                         \
    const ushort128 gtc_ = v_u16_sel_eq_u16_b((PICK_MG), (unsigned short)0u, mg_, mg_sw_);                       \
    const ushort128 gec_ = v_u16_sel_eq_u16_b((PICK_MG), (unsigned short)0u, me_, me_sw_);                       \
    (GT_W) = *((const uint64*)&gtc_);                                                                            \
    (GE_W) = *((const uint64*)&gec_);                                                                            \
} while (0)

#ifndef K6_B8_DIRECT_S1_ONLY
static inline void k6b8_vec_store_slm(tensor dst, int col_base, int row, __local__ int* src, int count, int64 lane_i) {
    int base = 0;
#pragma loop_unroll(1)
    for (; base < count; base += 64) {
        const int rem = count - base;
        int64 v0 = 0, v1 = 0;
#pragma loop_unroll(1)
        for (int j = 0; j < 64; j += 2) {
            const int s0 = src[base + j + 0];
            const int s1 = src[base + j + 1];
            const bool64 m0 = v_i32_cmp_eq_b(lane_i, j + 0);
            const bool64 m1 = v_i32_cmp_eq_b(lane_i, j + 1);
            v0 = v_i32_mov_vb((int64)s0, 0, v0, m0, 0);
            v1 = v_i32_mov_vb((int64)s1, 0, v1, m1, 0);
        }
        const int64 vec = v0 | v1;
        if (rem >= 64) {
            v_i32_st_tnsr((int5){col_base + base, row, 0, 0, 0}, dst, vec);
        } else {
            v_i32_st_tnsr_partial((int5){col_base + base, row, 0, 0, 0}, dst, vec, rem - 1, 0);
        }
    }
}
#endif

#if !defined(K6_B8_DIRECT_S1_ONLY) && !defined(K6_B8_DIRECT_S3_ONLY)
// Reduce each aligned 8-element u16 block inside `u` to its max, then compact all 16 block-maxes into DG0 lanes [0..15].
static inline ushort128 k6b8_bmax8_to_dg0(ushort128 u,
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
#endif

#ifndef K6_B8_DIRECT_S3_ONLY
static inline uint64 k6b8_radix4_thresh(int n_items, int width, ushort128 lane_u16,
                                        uchar256 sh4, uchar256 sh2, uchar256 sh1,
                                        short128 r1_14, short128 r2_14, short128 r3_14, int has_init14) {
    const int full_tiles = n_items >> 7;
    const int rem = n_items & 127;
    const bool128 rem_ok = v_u16_cmp_less_b(lane_u16, (unsigned short)rem);
    uint64 threshold = 0;
#pragma loop_unroll(1)
    for (int shift = 14; shift >= 0; shift -= 2) {
        const uint64 t1_32 = threshold | ((uint64)1u << shift);
        const uint64 t2_32 = threshold | ((uint64)2u << shift);
        const uint64 t3_32 = threshold | ((uint64)3u << shift);
        short128 c1a = 0, c2a = 0, c3a = 0;
        short128 c1b = 0, c2b = 0, c3b = 0;
        if (shift == 14 && has_init14) {
            c1a = r1_14;
            c2a = r2_14;
            c3a = r3_14;
        } else {
            const uint64 t1_d = t1_32 | (t1_32 << 16);
            const uint64 t2_d = t2_32 | (t2_32 << 16);
            const uint64 t3_d = t3_32 | (t3_32 << 16);
            const ushort128 tr1 = *((const ushort128*)&t1_d);
            const ushort128 tr2 = *((const ushort128*)&t2_d);
            const ushort128 tr3 = *((const ushort128*)&t3_d);
            int tile = 0;
#pragma loop_unroll(1)
            for (; tile + 7 < full_tiles; tile += 8) {
                const ushort128 k0 = k6b8_cache[tile + 0];
                const ushort128 k1 = k6b8_cache[tile + 1];
                const ushort128 k2 = k6b8_cache[tile + 2];
                const ushort128 k3 = k6b8_cache[tile + 3];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k0, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k0, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k0, tr3), 0);
                c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k1, tr1), 0);
                c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k1, tr2), 0);
                c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k1, tr3), 0);
                const ushort128 k4 = k6b8_cache[tile + 4];
                const ushort128 k5 = k6b8_cache[tile + 5];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k2, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k2, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k2, tr3), 0);
                c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k3, tr1), 0);
                c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k3, tr2), 0);
                c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k3, tr3), 0);
                const ushort128 k6 = k6b8_cache[tile + 6];
                const ushort128 k7 = k6b8_cache[tile + 7];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k4, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k4, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k4, tr3), 0);
                c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k5, tr1), 0);
                c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k5, tr2), 0);
                c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k5, tr3), 0);
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k6, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k6, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k6, tr3), 0);
                c1b = v_i16_add_vb(c1b, 1, 0, c1b, v_u16_cmp_geq_b(k7, tr1), 0);
                c2b = v_i16_add_vb(c2b, 1, 0, c2b, v_u16_cmp_geq_b(k7, tr2), 0);
                c3b = v_i16_add_vb(c3b, 1, 0, c3b, v_u16_cmp_geq_b(k7, tr3), 0);
            }
#pragma loop_unroll(1)
            for (; tile < full_tiles; ++tile) {
                const ushort128 k = k6b8_cache[tile];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1), 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2), 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3), 0);
            }
            if (rem) {
                const ushort128 k = k6b8_cache[full_tiles];
                c1a = v_i16_add_vb(c1a, 1, 0, c1a, v_u16_cmp_geq_b(k, tr1) & rem_ok, 0);
                c2a = v_i16_add_vb(c2a, 1, 0, c2a, v_u16_cmp_geq_b(k, tr2) & rem_ok, 0);
                c3a = v_i16_add_vb(c3a, 1, 0, c3a, v_u16_cmp_geq_b(k, tr3) & rem_ok, 0);
            }
        }
        const int128 w1 = convert_short128_to_int128(c1a + c1b, 0);
        const int128 w2 = convert_short128_to_int128(c2a + c2b, 0);
        const int128 w3 = convert_short128_to_int128(c3a + c3b, 0);
        int64 s1 = w1.v1 + w1.v2;
        int64 s2 = w2.v1 + w2.v2;
        int64 s3 = w3.v1 + w3.v2;
        K6B8_SUM_BCAST3(s1, s2, s3, sh4, sh2, sh1);
        threshold = v_u32_sel_geq_i32_b(s1, width, t1_32, threshold);
        threshold = v_u32_sel_geq_i32_b(s2, width, t2_32, threshold);
        threshold = v_u32_sel_geq_i32_b(s3, width, t3_32, threshold);
    }
    return threshold;
}
#endif

void main(tensor valid_t, tensor keys, tensor metadata, tensor indices, int flags) {
    const int columns = get_dim_size(keys, 0);
    const int width = get_dim_size(indices, 0);
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();

    const int stage1 = flags & 1;
    const int stage2 = (flags >> 1) & 1;
    const int stage3 = (flags >> 2) & 1;
    const int raw_bf16 = (flags >> 3) & 1;
    (void)valid_t; (void)columns; (void)stage1; (void)stage2; (void)stage3; (void)raw_bf16;

    const int64 lane_i = (int64)V_LANE_ID_32;
#ifndef K6_B8_DIRECT_S3_ONLY
    const int64 lane16 = lane_i & 15;
    const uint64 lanes_u = (uint64)lane_i;
    const uint64 l8_u = lanes_u & 7u;
    const uint64 sh4_u = ((l8_u ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 sh2_u = ((l8_u ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 sh1_u = ((l8_u ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 sh4 = *((const uchar256*)&sh4_u);
    const uchar256 sh2 = *((const uchar256*)&sh2_u);
    const uchar256 sh1 = *((const uchar256*)&sh1_u);

    if (stage1) {
        const uchar256 lane_1b = read_lane_id_1b_b();
        const ushort128 lane_u16 = read_lane_id_2b_b();
        const ushort128 bit16 = (ushort128)1u << (lane_u16 & (unsigned short)15u);
        const uchar256 sh16_8 = ((lane_1b ^ (unsigned char)16u) & (unsigned char)63u) | (unsigned char)0x80u;
        const uchar256 sh16_4 = ((lane_1b ^ (unsigned char)8u) & (unsigned char)63u) | (unsigned char)0x80u;
        const uchar256 sh16_2 = ((lane_1b ^ (unsigned char)4u) & (unsigned char)63u) | (unsigned char)0x80u;
        const uchar256 sh16_1 = ((lane_1b ^ (unsigned char)2u) & (unsigned char)63u) | (unsigned char)0x80u;
        const ushort128 pick_mg =
            (lane_u16 & (unsigned short)1u) ^ ((lane_u16 >> 4) & (unsigned short)1u);
#ifndef K6_B8_DIRECT_S1_ONLY
        const ushort128 lane32 = lane_u16 & (unsigned short)31u;
        const ushort128 lane4 = lane_u16 & (unsigned short)3u;
        const uchar256 sel_x2 = sh16_1;
        const uchar256 sel_x4 = sh16_2;
        const uchar256 sel_x8 = sh16_4;
        const uchar256 sel_rep2 =
            ((lane_1b & (unsigned char)1u) | ((lane_1b & (unsigned char)2u) << 3) | (lane_1b & (unsigned char)32u)) |
            (unsigned char)0x80u;
#endif
        const ushort128 tr1_14 = (ushort128)0x4000u;
        const ushort128 tr2_14 = (ushort128)0x8000u;
        const ushort128 tr3_14 = (ushort128)0xc000u;

        for (int row = begin[1]; row < end[1]; ++row) {
            int valid = s_i32_ld_g((__global__ int*)gen_addr((int5){row, 0, 0, 0, 0}, valid_t));
            if (valid > columns) valid = columns;
            if (valid < 0) valid = 0;

            int64 hdr = 0;
#define B8_PUT(i, v) hdr = v_i32_mov_vb((int64)(v), 0, hdr, v_i32_cmp_eq_b(lane_i, (i)), 0)

            if (valid <= width) {
                for (int w = 0; w < width; w += 64) {
                    const int64 col_v = lane_i + w;
                    const int64 out_v = v_i32_sel_less_i32_b(col_v, valid, col_v, (int64)-1);
                    const int left = width - w;
                    if (left >= 64) {
                        v_i32_st_tnsr((int5){w, row, 0, 0, 0}, indices, out_v);
                    } else {
                        v_i32_st_tnsr_partial((int5){w, row, 0, 0, 0}, indices, out_v, left - 1, 0);
                    }
                }
                B8_PUT(0, 1);
                B8_PUT(1, valid);
                v_i32_st_tnsr_partial((int5){0, row, 0, 0, 0}, metadata, hdr, 15, 0);
                continue;
            }

#ifdef K6_B8_DIRECT_S1_ONLY
            const int is_direct = 1;
#else
            const int is_direct = (valid <= 32768);
#endif
            int n_emit = 0;
            short128 r1_14 = 0, r2_14 = 0, r3_14 = 0;
            if (is_direct) {
                // Case B: Direct VLM (<= 256 tiles = 64 KiB): 4-wide pipelined HBM read + fused shift=14 radix pass
                const int tiles = (valid + 127) >> 7;
                const int full_tiles_128 = valid >> 7;
                const int rem_b = valid & 127;
                const bool128 rem_ok_b = v_u16_cmp_less_b(lane_u16, (unsigned short)rem_b);
                short128 r1b = 0, r2b = 0, r3b = 0;
                int lt = 0;
#pragma loop_unroll(1)
                for (; lt + 3 < full_tiles_128; lt += 4) {
                    const int c0 = lt << 7;
                    ushort128 u0 = v_u16_ld_tnsr_b((int5){c0 + 0, row, 0, 0, 0}, keys);
                    ushort128 u1 = v_u16_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, keys);
                    ushort128 u2 = v_u16_ld_tnsr_b((int5){c0 + 256, row, 0, 0, 0}, keys);
                    ushort128 u3 = v_u16_ld_tnsr_b((int5){c0 + 384, row, 0, 0, 0}, keys);
                    if (raw_bf16) {
                        u0 = k6b8_bf16_to_u16(u0); u1 = k6b8_bf16_to_u16(u1);
                        u2 = k6b8_bf16_to_u16(u2); u3 = k6b8_bf16_to_u16(u3);
                    }
                    k6b8_cache[lt + 0] = u0; k6b8_cache[lt + 1] = u1;
                    k6b8_cache[lt + 2] = u2; k6b8_cache[lt + 3] = u3;
                    r1_14 = v_i16_add_vb(r1_14, 1, 0, r1_14, v_u16_cmp_geq_b(u0, tr1_14), 0);
                    r2_14 = v_i16_add_vb(r2_14, 1, 0, r2_14, v_u16_cmp_geq_b(u0, tr2_14), 0);
                    r3_14 = v_i16_add_vb(r3_14, 1, 0, r3_14, v_u16_cmp_geq_b(u0, tr3_14), 0);
                    r1b = v_i16_add_vb(r1b, 1, 0, r1b, v_u16_cmp_geq_b(u1, tr1_14), 0);
                    r2b = v_i16_add_vb(r2b, 1, 0, r2b, v_u16_cmp_geq_b(u1, tr2_14), 0);
                    r3b = v_i16_add_vb(r3b, 1, 0, r3b, v_u16_cmp_geq_b(u1, tr3_14), 0);
                    r1_14 = v_i16_add_vb(r1_14, 1, 0, r1_14, v_u16_cmp_geq_b(u2, tr1_14), 0);
                    r2_14 = v_i16_add_vb(r2_14, 1, 0, r2_14, v_u16_cmp_geq_b(u2, tr2_14), 0);
                    r3_14 = v_i16_add_vb(r3_14, 1, 0, r3_14, v_u16_cmp_geq_b(u2, tr3_14), 0);
                    r1b = v_i16_add_vb(r1b, 1, 0, r1b, v_u16_cmp_geq_b(u3, tr1_14), 0);
                    r2b = v_i16_add_vb(r2b, 1, 0, r2b, v_u16_cmp_geq_b(u3, tr2_14), 0);
                    r3b = v_i16_add_vb(r3b, 1, 0, r3b, v_u16_cmp_geq_b(u3, tr3_14), 0);
                }
#pragma loop_unroll(1)
                for (; lt < tiles; ++lt) {
                    const ushort128 u = k6b8_key_tile(keys, row, lt, columns, raw_bf16);
                    k6b8_cache[lt] = u;
                    bool128 p1 = v_u16_cmp_geq_b(u, tr1_14);
                    bool128 p2 = v_u16_cmp_geq_b(u, tr2_14);
                    bool128 p3 = v_u16_cmp_geq_b(u, tr3_14);
                    if (lt == full_tiles_128) { p1 &= rem_ok_b; p2 &= rem_ok_b; p3 &= rem_ok_b; }
                    r1_14 = v_i16_add_vb(r1_14, 1, 0, r1_14, p1, 0);
                    r2_14 = v_i16_add_vb(r2_14, 1, 0, r2_14, p2, 0);
                    r3_14 = v_i16_add_vb(r3_14, 1, 0, r3_14, p3, 0);
                }
                r1_14 += r1b;
                r2_14 += r2b;
                r3_14 += r3b;
                n_emit = valid;
            }
#ifndef K6_B8_DIRECT_S1_ONLY
            else {
                const int n_blks = (valid + 7) >> 3;
                const int blk_tiles = (n_blks + 127) >> 7;
                const int full_bt = valid >> 10;
#pragma loop_unroll(1)
                for (int bt = 0; bt < blk_tiles; ++bt) {
                    const int t0 = bt << 3;
                    ushort128 dgs[4];
                    if (bt < full_bt) {
                        const int c0 = t0 << 7;
                        ushort128 u0 = v_u16_ld_tnsr_b((int5){c0 + 0, row, 0, 0, 0}, keys);
                        ushort128 u1 = v_u16_ld_tnsr_b((int5){c0 + 128, row, 0, 0, 0}, keys);
                        ushort128 u2 = v_u16_ld_tnsr_b((int5){c0 + 256, row, 0, 0, 0}, keys);
                        ushort128 u3 = v_u16_ld_tnsr_b((int5){c0 + 384, row, 0, 0, 0}, keys);
                        ushort128 u4 = v_u16_ld_tnsr_b((int5){c0 + 512, row, 0, 0, 0}, keys);
                        ushort128 u5 = v_u16_ld_tnsr_b((int5){c0 + 640, row, 0, 0, 0}, keys);
                        ushort128 u6 = v_u16_ld_tnsr_b((int5){c0 + 768, row, 0, 0, 0}, keys);
                        ushort128 u7 = v_u16_ld_tnsr_b((int5){c0 + 896, row, 0, 0, 0}, keys);
                        if (raw_bf16) {
                            u0 = k6b8_bf16_to_u16(u0); u1 = k6b8_bf16_to_u16(u1);
                            u2 = k6b8_bf16_to_u16(u2); u3 = k6b8_bf16_to_u16(u3);
                            u4 = k6b8_bf16_to_u16(u4); u5 = k6b8_bf16_to_u16(u5);
                            u6 = k6b8_bf16_to_u16(u6); u7 = k6b8_bf16_to_u16(u7);
                        }
                        const ushort128 us[8] = {u0, u1, u2, u3, u4, u5, u6, u7};
#pragma nounroll
                        for (int d = 0; d < 4; ++d) {
                            const ushort128 ma = k6b8_bmax8_to_dg0(us[d << 1], sel_x2, sel_x4, sel_x8, sel_rep2, lane32, lane4);
                            const ushort128 mb = k6b8_bmax8_to_dg0(us[(d << 1) + 1], sel_x2, sel_x4, sel_x8, sel_rep2, lane32, lane4);
                            dgs[d] = v_u16_sel_less_u16_b(lane32, (unsigned short)16u, ma, v_u16_mov_group_b(mb, 0xffffffffu, 63, 0));
                        }
                    } else {
#pragma nounroll
                        for (int d = 0; d < 4; ++d) {
                            const int ta = t0 + (d << 1);
                            const int tb = ta + 1;
                            ushort128 ua = (ushort128)0;
                            ushort128 ub = (ushort128)0;
                            if ((ta << 7) < valid) {
                                ua = k6b8_key_tile(keys, row, ta, columns, raw_bf16);
                                const int rem_a = valid - (ta << 7);
                                if (rem_a < 128) ua = v_u16_sel_less_u16_b(lane_u16, (unsigned short)rem_a, ua, (ushort128)0);
                            }
                            if ((tb << 7) < valid) {
                                ub = k6b8_key_tile(keys, row, tb, columns, raw_bf16);
                                const int rem_b = valid - (tb << 7);
                                if (rem_b < 128) ub = v_u16_sel_less_u16_b(lane_u16, (unsigned short)rem_b, ub, (ushort128)0);
                            }
                            const ushort128 ma = k6b8_bmax8_to_dg0(ua, sel_x2, sel_x4, sel_x8, sel_rep2, lane32, lane4);
                            const ushort128 mb = k6b8_bmax8_to_dg0(ub, sel_x2, sel_x4, sel_x8, sel_rep2, lane32, lane4);
                            dgs[d] = v_u16_sel_less_u16_b(lane32, (unsigned short)16u, ma, v_u16_mov_group_b(mb, 0xffffffffu, 63, 0));
                        }
                    }
                    uint64 packed = *((const uint64*)&dgs[0]);
                    packed = v_u32_mov_dual_group_b(*((const uint64*)&dgs[1]), 0xffffffffu, 0, 1, MkWr(1, 1), packed);
                    packed = v_u32_mov_dual_group_b(*((const uint64*)&dgs[2]), 0xffffffffu, 0, 2, MkWr(1, 1), packed);
                    packed = v_u32_mov_dual_group_b(*((const uint64*)&dgs[3]), 0xffffffffu, 0, 3, MkWr(1, 1), packed);
                    k6b8_cache[bt] = *((const ushort128*)&packed);
                }
                n_emit = n_blks;
            }
#endif

            const uint64 th_val = k6b8_radix4_thresh(n_emit, width, lane_u16, sh4, sh2, sh1, r1_14, r2_14, r3_14, is_direct);
            const uint64 th_d = th_val | (th_val << 16);
            const ushort128 th16 = *((const ushort128*)&th_d);
            const int emit_tiles = (n_emit + 127) >> 7;
            const int full_emit = n_emit >> 7;
            const int rem_emit = n_emit & 127;
            const bool128 rem_ok_e = v_u16_cmp_less_b(lane_u16, (unsigned short)rem_emit);
            short128 gt_acc16 = 0;
            uint64 gt_buf = 0, ge_buf = 0;
            uint64 nz_mask = 0;
            uint64 nz_gt_mask = 0;
#pragma loop_unroll(1)
            for (int t = 0; t < emit_tiles; ++t) {
                if ((t & 15) == 0) { gt_buf = 0; ge_buf = 0; }
                const ushort128 kv = k6b8_cache[t];
                bool128 g16 = v_u16_cmp_grt_b(kv, th16);
                bool128 ge16 = v_u16_cmp_geq_b(kv, th16);
                if (t == full_emit) { g16 &= rem_ok_e; ge16 &= rem_ok_e; }
                gt_acc16 = v_i16_add_vb(gt_acc16, 1, 0, gt_acc16, g16, 0);
                uint64 gt_w, ge_w;
                K6B8_PACK16_PAIR(g16, ge16, gt_w, ge_w, bit16, sh16_8, sh16_4, sh16_2, sh16_1, pick_mg);
                const bool64 m_slot = v_i32_cmp_eq_b(lane16, t & 15);
                gt_buf = v_u32_mov_vb(gt_w, 0, gt_buf, m_slot, 0);
                ge_buf = v_u32_mov_vb(ge_w, 0, ge_buf, m_slot, 0);
                if ((t & 15) == 15) {
                    const int woff = (t & ~15) << 2;
                    v_u32_st_tnsr((int5){K6_B8_BLK_GT + woff, row, 0, 0, 0}, metadata, gt_buf);
                    v_u32_st_tnsr((int5){K6_B8_BLK_GE + woff, row, 0, 0, 0}, metadata, ge_buf);
                }
                uint64 ge_any = ge_w | v_u32_mov_dual_group_all_b(ge_w, 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                uint64 gt_any = gt_w | v_u32_mov_dual_group_all_b(gt_w, 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                ge_any |= v_u32_mov_dual_group_all_b(ge_any, 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                gt_any |= v_u32_mov_dual_group_all_b(gt_any, 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                const bool64 lane_sw = v_i32_cmp_eq_b(lane_i, t >> 5);
                const unsigned int tbit = (unsigned int)(1u << (t & 31));
                nz_mask = v_u32_or_vb(nz_mask, tbit, 0, nz_mask, v_u32_cmp_neq_b(ge_any, 0u) & lane_sw, 0);
                nz_gt_mask = v_u32_or_vb(nz_gt_mask, tbit, 0, nz_gt_mask, v_u32_cmp_neq_b(gt_any, 0u) & lane_sw, 0);
            }
            if (emit_tiles & 15) {
                const int woff = (emit_tiles & ~15) << 2;
                v_u32_st_tnsr((int5){K6_B8_BLK_GT + woff, row, 0, 0, 0}, metadata, gt_buf);
                v_u32_st_tnsr((int5){K6_B8_BLK_GE + woff, row, 0, 0, 0}, metadata, ge_buf);
            }
            v_u32_st_tnsr_partial((int5){K6_B8_CHUNKS, row, 0, 0, 0}, metadata, nz_mask, 7, 0);
            v_u32_st_tnsr_partial((int5){K6_B8_CHUNKS_GT, row, 0, 0, 0}, metadata, nz_gt_mask, 7, 0);
            const int128 gt_w128 = convert_short128_to_int128(gt_acc16, SW_LINEAR);
            const int64 gt_sum = (int64)k6b8_sum_broadcast(gt_w128.v1 + gt_w128.v2, sh4, sh2, sh1);
            B8_PUT(0, 0);
            B8_PUT(1, valid);
            if (is_direct) {
                B8_PUT(5, valid);
                B8_PUT(6, gt_sum);
                B8_PUT(7, 1);
            } else {
                B8_PUT(2, n_emit);
                B8_PUT(3, gt_sum);
                B8_PUT(7, 0);
            }
            v_i32_st_tnsr_partial((int5){0, row, 0, 0, 0}, metadata, hdr, 15, 0);
#undef B8_PUT
        }
        return;
    }
#endif

#if !defined(K6_B8_DIRECT_S1_ONLY) && !defined(K6_B8_DIRECT_S3_ONLY)
    if (stage2) {
        const uchar256 lane_1b = read_lane_id_1b_b();
        const ushort128 lane_u16 = read_lane_id_2b_b();
        const ushort128 lane32 = lane_u16 & (unsigned short)31u;
        const uchar256 sel_dup16 = (lane_1b & (unsigned char)15u) | (unsigned char)0x80u;
        const ushort128 bit16 = (ushort128)1u << (lane_u16 & (unsigned short)15u);
        const uchar256 sh16_8 = ((lane_1b ^ (unsigned char)16u) & (unsigned char)63u) | (unsigned char)0x80u;
        const uchar256 sh16_4 = ((lane_1b ^ (unsigned char)8u) & (unsigned char)63u) | (unsigned char)0x80u;
        const uchar256 sh16_2 = ((lane_1b ^ (unsigned char)4u) & (unsigned char)63u) | (unsigned char)0x80u;
        const uchar256 sh16_1 = ((lane_1b ^ (unsigned char)2u) & (unsigned char)63u) | (unsigned char)0x80u;
        const ushort128 pick_mg =
            (lane_u16 & (unsigned short)1u) ^ ((lane_u16 >> 4) & (unsigned short)1u);

        for (int row = begin[1]; row < end[1]; ++row) {
            const int done = s_i32_ld_g((__global__ int*)gen_addr((int5){0, row, 0, 0, 0}, metadata));
            const int is_direct = s_i32_ld_g((__global__ int*)gen_addr((int5){7, row, 0, 0, 0}, metadata));
            if (done || is_direct) continue;

            const int valid = s_i32_ld_g((__global__ int*)gen_addr((int5){1, row, 0, 0, 0}, metadata));
            const int n_blks = s_i32_ld_g((__global__ int*)gen_addr((int5){2, row, 0, 0, 0}, metadata));
            const int gt_blks = s_i32_ld_g((__global__ int*)gen_addr((int5){3, row, 0, 0, 0}, metadata));
            int eq_blk_rem = width - gt_blks;
            const int blk_tiles = (n_blks + 127) >> 7;
            const int n_sw = (blk_tiles + 31) >> 5;
            const int n_bwords = (n_blks + 31) >> 5;

            int n_sel = 0;

            for (int sw = 0; sw < n_sw; ++sw) {
                unsigned int tm = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_CHUNKS + sw, row, 0, 0, 0}, metadata));
                while (tm) {
                    const int bt = (sw << 5) + (int)s_u32_find_first(tm, SW_FIND_ONE | SW_LSB);
                    tm &= tm - 1u;
                    const int w = bt << 2;
                    const int bbase = ((bt & ~15) << 2) + (bt & 15);
                    const int src_off = (eq_blk_rem > 0) ? K6_B8_BLK_GE : K6_B8_BLK_GT;
                    const unsigned int ge0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 0, row, 0, 0, 0}, metadata));
                    const unsigned int ge1 = (w + 1 < n_bwords) ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 16, row, 0, 0, 0}, metadata)) : 0u;
                    const unsigned int ge2 = (w + 2 < n_bwords) ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 32, row, 0, 0, 0}, metadata)) : 0u;
                    const unsigned int ge3 = (w + 3 < n_bwords) ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 48, row, 0, 0, 0}, metadata)) : 0u;
                    if ((ge0 | ge1 | ge2 | ge3) == 0u) continue;
                    unsigned int gt0 = ge0, gt1 = ge1, gt2 = ge2, gt3 = ge3;
                    if (eq_blk_rem > 0) {
                        gt0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 0, row, 0, 0, 0}, metadata));
                        gt1 = (w + 1 < n_bwords) ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 16, row, 0, 0, 0}, metadata)) : 0u;
                        gt2 = (w + 2 < n_bwords) ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 32, row, 0, 0, 0}, metadata)) : 0u;
                        gt3 = (w + 3 < n_bwords) ? s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 48, row, 0, 0, 0}, metadata)) : 0u;
                    }
                    const unsigned int ge_a[4] = {ge0, ge1, ge2, ge3};
                    const unsigned int gt_a[4] = {gt0, gt1, gt2, gt3};
#pragma loop_unroll(1)
                    for (int j = 0; j < 4; ++j) {
                        if (!ge_a[j]) continue;
                        unsigned int bits = gt_a[j];
                        unsigned int eb = ge_a[j] & ~bits;
                        while (eb && eq_blk_rem > 0) {
                            bits |= eb & (0u - eb);
                            eb &= eb - 1u;
                            --eq_blk_rem;
                        }
                        const int wbase = (w + j) << 5;
                        while (bits) {
                            const int blk = wbase + (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                            bits &= bits - 1u;
                            k6b8_blk_ids[n_sel++] = blk;
                        }
                    }
                }
            }
            k6b8_vec_store_slm(metadata, K6_B8_BLK_IDS, row, k6b8_blk_ids, n_sel, lane_i);

            const int n_sub_tiles = (n_sel + 15) >> 4;
            const int pad_end = n_sub_tiles << 4;
            for (int pi = n_sel; pi < pad_end; ++pi) k6b8_blk_ids[pi] = 0;
#pragma nounroll
            for (int st = 0; st < n_sub_tiles; ++st) {
                ushort128 dgs[4];
#pragma nounroll
                for (int dg = 0; dg < 4; ++dg) {
                    const int i0 = (st << 4) + (dg << 2);
                    const int b0 = k6b8_blk_ids[i0 + 0], b1 = k6b8_blk_ids[i0 + 1];
                    const int b2 = k6b8_blk_ids[i0 + 2], b3 = k6b8_blk_ids[i0 + 3];
                    const ushort128 v0 = v_u16_ld_tnsr_partial_b((int5){b0 << 3, row, 0, 0, 0}, keys, 7, 0, 0, (ushort128)0);
                    const ushort128 v1 = v_u16_ld_tnsr_partial_b((int5){b1 << 3, row, 0, 0, 0}, keys, 7, 0, 0, (ushort128)0);
                    const ushort128 v2 = v_u16_ld_tnsr_partial_b((int5){b2 << 3, row, 0, 0, 0}, keys, 7, 0, 0, (ushort128)0);
                    const ushort128 v3 = v_u16_ld_tnsr_partial_b((int5){b3 << 3, row, 0, 0, 0}, keys, 7, 0, 0, (ushort128)0);
                    const ushort128 p01 = v_u16_sel_less_u16_b(lane32, (unsigned short)8u, v0,
                        *((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&v1), sel_dup16, 0, *((const uchar256*)&v1))}));
                    const ushort128 p23 = v_u16_sel_less_u16_b(lane32, (unsigned short)8u, v2,
                        *((const ushort128*)&(uchar256){v_u8_shuffle_b(*((const uchar256*)&v3), sel_dup16, 0, *((const uchar256*)&v3))}));
                    dgs[dg] = v_u16_sel_less_u16_b(lane32, (unsigned short)16u, p01, v_u16_mov_group_b(p23, 0xffffffffu, 63, 0));
                }
                uint64 packed = *((const uint64*)&dgs[0]);
                packed = v_u32_mov_dual_group_b(*((const uint64*)&dgs[1]), 0xffffffffu, 0, 1, MkWr(1, 1), packed);
                packed = v_u32_mov_dual_group_b(*((const uint64*)&dgs[2]), 0xffffffffu, 0, 2, MkWr(1, 1), packed);
                packed = v_u32_mov_dual_group_b(*((const uint64*)&dgs[3]), 0xffffffffu, 0, 3, MkWr(1, 1), packed);
                ushort128 u = *((const ushort128*)&packed);
                if (raw_bf16) u = k6b8_bf16_to_u16(u);
                k6b8_cache[st] = u;
            }

            int sub_items = n_sel << 3;
            if (n_sel > 0 && k6b8_blk_ids[n_sel - 1] == n_blks - 1 && (valid & 7)) {
                sub_items -= (8 - (valid & 7));
            }

            const uint64 th_key = k6b8_radix4_thresh(sub_items, width, lane_u16, sh4, sh2, sh1, (short128)0, (short128)0, (short128)0, 0);
            const uint64 th_kd = th_key | (th_key << 16);
            const ushort128 th16 = *((const ushort128*)&th_kd);
            const int sub_tiles = (sub_items + 127) >> 7;
            const int full_sub = sub_items >> 7;
            const int rem_sub = sub_items & 127;
            const bool128 rem_ok_s = v_u16_cmp_less_b(lane_u16, (unsigned short)rem_sub);
            short128 gt_acc16 = 0;
            uint64 gt_buf = 0, ge_buf = 0;
#pragma loop_unroll(1)
            for (int st = 0; st < sub_tiles; ++st) {
                if ((st & 15) == 0) { gt_buf = 0; ge_buf = 0; }
                const ushort128 kv = k6b8_cache[st];
                bool128 g16 = v_u16_cmp_grt_b(kv, th16);
                bool128 ge16 = v_u16_cmp_geq_b(kv, th16);
                if (st == full_sub) { g16 &= rem_ok_s; ge16 &= rem_ok_s; }
                gt_acc16 = v_i16_add_vb(gt_acc16, 1, 0, gt_acc16, g16, 0);
                uint64 gt_w, ge_w;
                K6B8_PACK16_PAIR(g16, ge16, gt_w, ge_w, bit16, sh16_8, sh16_4, sh16_2, sh16_1, pick_mg);
                const bool64 m_slot = v_i32_cmp_eq_b(lane16, st & 15);
                gt_buf = v_u32_mov_vb(gt_w, 0, gt_buf, m_slot, 0);
                ge_buf = v_u32_mov_vb(ge_w, 0, ge_buf, m_slot, 0);
                if ((st & 15) == 15) {
                    const int woff = (st & ~15) << 2;
                    v_u32_st_tnsr((int5){K6_B8_KEY_GT + woff, row, 0, 0, 0}, metadata, gt_buf);
                    v_u32_st_tnsr((int5){K6_B8_KEY_GE + woff, row, 0, 0, 0}, metadata, ge_buf);
                }
            }
            if (sub_tiles & 15) {
                const int woff = (sub_tiles & ~15) << 2;
                v_u32_st_tnsr((int5){K6_B8_KEY_GT + woff, row, 0, 0, 0}, metadata, gt_buf);
                v_u32_st_tnsr((int5){K6_B8_KEY_GE + woff, row, 0, 0, 0}, metadata, ge_buf);
            }

            const int128 gt_w128 = convert_short128_to_int128(gt_acc16, SW_LINEAR);
            int64 hdr2 = 0;
            hdr2 = v_i32_mov_vb((int64)n_sel, 0, hdr2, v_i32_cmp_eq_b(lane_i, 0), 0);
            hdr2 = v_i32_mov_vb((int64)sub_items, 0, hdr2, v_i32_cmp_eq_b(lane_i, 1), 0);
            hdr2 = v_i32_mov_vb((int64)k6b8_sum_broadcast(gt_w128.v1 + gt_w128.v2, sh4, sh2, sh1), 0, hdr2, v_i32_cmp_eq_b(lane_i, 2), 0);
            v_i32_st_tnsr_partial((int5){16, row, 0, 0, 0}, metadata, hdr2, 15, 0);
        }
        return;
    }
#endif

#ifndef K6_B8_DIRECT_S1_ONLY
    if (stage3) {
        for (int row = begin[1]; row < end[1]; ++row) {
#ifdef K6_B8_DIRECT_S3_ONLY
            const int done = s_i32_ld_g((__global__ int*)gen_addr((int5){0, row, 0, 0, 0}, metadata));
            if (done) continue;
            const int sub_items = s_i32_ld_g((__global__ int*)gen_addr((int5){5, row, 0, 0, 0}, metadata));
            const int gt_keys = s_i32_ld_g((__global__ int*)gen_addr((int5){6, row, 0, 0, 0}, metadata));
            int eq_rem = width - gt_keys;
            int out_n = 0;
            const int tiles = (sub_items + 127) >> 7;
            const int n_sw = (tiles + 31) >> 5;
#pragma nounroll
            for (int sw = 0; sw < n_sw && out_n < width; ++sw) {
                const unsigned int tm_ge = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_CHUNKS + sw, row, 0, 0, 0}, metadata));
                const unsigned int tm_gt = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_CHUNKS_GT + sw, row, 0, 0, 0}, metadata));
                unsigned int tm = (eq_rem > 0) ? tm_ge : tm_gt;
                while (tm && out_n < width) {
                    const int t = (sw << 5) + (int)s_u32_find_first(tm, SW_FIND_ONE | SW_LSB);
                    tm &= tm - 1u;
                    const int w = t << 2;
                    const int bbase = ((t & ~15) << 2) + (t & 15);
                    const int src_off = (eq_rem > 0) ? K6_B8_BLK_GE : K6_B8_BLK_GT;
                    const unsigned int ge0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 0, row, 0, 0, 0}, metadata));
                    const unsigned int ge1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 16, row, 0, 0, 0}, metadata));
                    const unsigned int ge2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 32, row, 0, 0, 0}, metadata));
                    const unsigned int ge3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 48, row, 0, 0, 0}, metadata));
                    if ((ge0 | ge1 | ge2 | ge3) == 0u) continue;
                    unsigned int gt0 = ge0, gt1 = ge1, gt2 = ge2, gt3 = ge3;
                    if (eq_rem > 0) {
                        gt0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 0, row, 0, 0, 0}, metadata));
                        gt1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 16, row, 0, 0, 0}, metadata));
                        gt2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 32, row, 0, 0, 0}, metadata));
                        gt3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 48, row, 0, 0, 0}, metadata));
                    }
                    const unsigned int ge_a[4] = {ge0, ge1, ge2, ge3};
                    const unsigned int gt_a[4] = {gt0, gt1, gt2, gt3};
#pragma loop_unroll(1)
                    for (int j = 0; j < 4; ++j) {
                        if (!ge_a[j]) continue;
                        unsigned int bits = gt_a[j];
                        unsigned int eb = ge_a[j] & ~bits;
                        while (eb && eq_rem > 0) {
                            bits |= eb & (0u - eb);
                            eb &= eb - 1u;
                            --eq_rem;
                        }
                        const int wbase = (w + j) << 5;
                        while (bits & (bits - 1u)) {
                            const int b0 = (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                            bits &= bits - 1u;
                            const int b1 = (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                            bits &= bits - 1u;
                            k6b8_out_ids[out_n + 0] = wbase + b0;
                            k6b8_out_ids[out_n + 1] = wbase + b1;
                            out_n += 2;
                        }
                        if (bits) {
                            k6b8_out_ids[out_n++] = wbase + (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                        }
                    }
                    if (eq_rem == 0) tm &= tm_gt;
                }
            }
#else
            const int done = s_i32_ld_g((__global__ int*)gen_addr((int5){0, row, 0, 0, 0}, metadata));
            if (done) continue;
            const int is_direct = s_i32_ld_g((__global__ int*)gen_addr((int5){7, row, 0, 0, 0}, metadata));
            const int sub_items = s_i32_ld_g((__global__ int*)gen_addr((int5){is_direct ? 5 : 17, row, 0, 0, 0}, metadata));
            const int gt_keys = s_i32_ld_g((__global__ int*)gen_addr((int5){is_direct ? 6 : 18, row, 0, 0, 0}, metadata));
            int eq_rem = width - gt_keys;
            const int n_words = (sub_items + 31) >> 5;
            int out_n = 0;

            if (is_direct) {
                const int tiles = (sub_items + 127) >> 7;
                const int n_sw = (tiles + 31) >> 5;
                for (int sw = 0; sw < n_sw && out_n < width; ++sw) {
                    const unsigned int tm_ge = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_CHUNKS + sw, row, 0, 0, 0}, metadata));
                    const unsigned int tm_gt = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_CHUNKS_GT + sw, row, 0, 0, 0}, metadata));
                    unsigned int tm = (eq_rem > 0) ? tm_ge : tm_gt;
                    while (tm && out_n < width) {
                        const int t = (sw << 5) + (int)s_u32_find_first(tm, SW_FIND_ONE | SW_LSB);
                        tm &= tm - 1u;
                        const int w = t << 2;
                        const int bbase = ((t & ~15) << 2) + (t & 15);
                        const int src_off = (eq_rem > 0) ? K6_B8_BLK_GE : K6_B8_BLK_GT;
                        const unsigned int ge0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 0, row, 0, 0, 0}, metadata));
                        const unsigned int ge1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 16, row, 0, 0, 0}, metadata));
                        const unsigned int ge2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 32, row, 0, 0, 0}, metadata));
                        const unsigned int ge3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){src_off + bbase + 48, row, 0, 0, 0}, metadata));
                        if ((ge0 | ge1 | ge2 | ge3) == 0u) continue;
                        unsigned int gt0 = ge0, gt1 = ge1, gt2 = ge2, gt3 = ge3;
                        if (eq_rem > 0) {
                            gt0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 0, row, 0, 0, 0}, metadata));
                            gt1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 16, row, 0, 0, 0}, metadata));
                            gt2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 32, row, 0, 0, 0}, metadata));
                            gt3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){K6_B8_BLK_GT + bbase + 48, row, 0, 0, 0}, metadata));
                        }
                        const unsigned int ge_a[4] = {ge0, ge1, ge2, ge3};
                        const unsigned int gt_a[4] = {gt0, gt1, gt2, gt3};
#pragma loop_unroll(1)
                        for (int j = 0; j < 4; ++j) {
                            if (!ge_a[j]) continue;
                            unsigned int bits = gt_a[j];
                            unsigned int eb = ge_a[j] & ~bits;
                            while (eb && eq_rem > 0) {
                                bits |= eb & (0u - eb);
                                eb &= eb - 1u;
                                --eq_rem;
                            }
                            const int wbase = (w + j) << 5;
                            while (bits & (bits - 1u)) {
                                const int b0 = (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                                bits &= bits - 1u;
                                const int b1 = (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                                bits &= bits - 1u;
                                k6b8_out_ids[out_n + 0] = wbase + b0;
                                k6b8_out_ids[out_n + 1] = wbase + b1;
                                out_n += 2;
                            }
                            if (bits) {
                                k6b8_out_ids[out_n++] = wbase + (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                            }
                        }
                        if (eq_rem == 0) tm &= tm_gt;
                    }
                }
            } else {
                const int n_sel = s_i32_ld_g((__global__ int*)gen_addr((int5){16, row, 0, 0, 0}, metadata));
                const int pref_words = ((sub_items + 2047) >> 11) << 6;
                {
                    const int has_eq = (eq_rem > 0);
#pragma nounroll
                    for (int pass = 0; pass < 3; ++pass) {
                        if (pass == 1 && !has_eq) continue;
                        const int col_base = (pass == 0) ? (has_eq ? K6_B8_KEY_GE : K6_B8_KEY_GT)
                                           : (pass == 1) ? K6_B8_KEY_GT : K6_B8_BLK_IDS;
                        const int cnt = (pass == 2) ? n_sel : pref_words;
                        __local__ unsigned int* dst = (pass == 0) ? k6b8_slm_ge
                                                    : (pass == 1) ? k6b8_slm_gt
                                                    : (__local__ unsigned int*)k6b8_blk_ids;
                        int i = 0;
#pragma loop_unroll(1)
                        for (; i + 7 < cnt; i += 8) {
                            const unsigned int v0 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){col_base + i + 0, row, 0, 0, 0}, metadata));
                            const unsigned int v1 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){col_base + i + 1, row, 0, 0, 0}, metadata));
                            const unsigned int v2 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){col_base + i + 2, row, 0, 0, 0}, metadata));
                            const unsigned int v3 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){col_base + i + 3, row, 0, 0, 0}, metadata));
                            const unsigned int v4 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){col_base + i + 4, row, 0, 0, 0}, metadata));
                            const unsigned int v5 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){col_base + i + 5, row, 0, 0, 0}, metadata));
                            const unsigned int v6 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){col_base + i + 6, row, 0, 0, 0}, metadata));
                            const unsigned int v7 = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){col_base + i + 7, row, 0, 0, 0}, metadata));
                            dst[i + 0] = v0; dst[i + 1] = v1; dst[i + 2] = v2; dst[i + 3] = v3;
                            dst[i + 4] = v4; dst[i + 5] = v5; dst[i + 6] = v6; dst[i + 7] = v7;
                        }
                        for (; i < cnt; ++i) {
                            dst[i] = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){col_base + i, row, 0, 0, 0}, metadata));
                        }
                    }
                    int bi = 0;
#pragma loop_unroll(1)
                    for (; bi + 3 < n_sel; bi += 4) {
                        k6b8_blk_ids[bi + 0] <<= 3;
                        k6b8_blk_ids[bi + 1] <<= 3;
                        k6b8_blk_ids[bi + 2] <<= 3;
                        k6b8_blk_ids[bi + 3] <<= 3;
                    }
                    for (; bi < n_sel; ++bi) k6b8_blk_ids[bi] <<= 3;
                }
                const int had_eq = (eq_rem > 0);
#pragma loop_unroll(1)
                for (int w = 0; w < n_words; ++w) {
                    const int pw = (w & ~63) | ((w & 3) << 4) | ((w >> 2) & 15);
                    const unsigned int ge = k6b8_slm_ge[pw];
                    if (!ge) continue;
                    unsigned int bits = had_eq ? k6b8_slm_gt[pw] : ge;
                    unsigned int eb = ge & ~bits;
                    while (eb && eq_rem > 0) {
                        bits |= eb & (0u - eb);
                        eb &= eb - 1u;
                        --eq_rem;
                    }
                    const int wbase = w << 5;
                    while (bits & (bits - 1u)) {
                        const int loc0 = wbase + (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                        bits &= bits - 1u;
                        const int loc1 = wbase + (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                        bits &= bits - 1u;
                        k6b8_out_ids[out_n + 0] = k6b8_blk_ids[loc0 >> 3] | (loc0 & 7);
                        k6b8_out_ids[out_n + 1] = k6b8_blk_ids[loc1 >> 3] | (loc1 & 7);
                        out_n += 2;
                    }
                    if (bits) {
                        const int loc = wbase + (int)s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
                        k6b8_out_ids[out_n++] = k6b8_blk_ids[loc >> 3] | (loc & 7);
                    }
                }
            }
#endif
            for (; out_n < width; ++out_n) k6b8_out_ids[out_n] = -1;
            k6b8_vec_store_slm(indices, 0, row, k6b8_out_ids, width, lane_i);
        }
    }
#endif
}
