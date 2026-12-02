// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Auxiliary Kernel for Full-Model DSv4.1-Flash Execution.
// 100% LUT-free (small_vlm = 0), zero VLM arrays, zero V->S transfers, unified 7-tensor / 2-SRF ABI:
//
//   Mode 0 (BF16 -> F32 Cast):
//     t0=in BF16[D, R], t1=out F32[D, R]  (D % 128 == 0; used for x_norm -> x_f32 before comp_wkv/wgate)
//
//   Mode 1 (Dynamic Per-Row FP8 E4M3-143 Quant, No RMSNorm):
//     t0=in BF16[D, R], t1=out_q F8[D, R], t2=out_s F32[1, R]  (D % 256 == 0; flags&1: pow2_scale)
//     Used for Engram decoded [6144, R] -> engram_wkv MME and MTP wo_a -> wo_b [8192, R]!
//
//   Mode 2 (Split Fused qb_idx [12288, R] -> q_main [8192, R] + idx_q [4096, R]):
//     t0=in BF16[12288, R], t1=q_main BF16[8192, R], t2=idx_q BF16[4096, R]
//
//   Mode 3 (Post-Norm Last-64 RoPE + Conditional Cache Scatter, D in {128, 512}):
//     t0=in BF16[D, R], t1=cache BF16[D, cap, B], t2=gpos I32[R], t3=slots I32[2, R] ([0,r]<0 skip, [1,r]=batch),
//     t4=valid I32[R] (unread if flags&1 always_valid), t5=cos F32[32, max_seq], t6=sin F32[32, max_seq]
//     When slots[0, r] >= 0: rotates last 64 dims at gpos[r] and writes to (valid ? slots[0,r] : cap-1, batch).
//
//   Mode 4 (4-Stream HC Mean Capture for DSpark Target Layers L37/L38/L39):
//     t0=x_res BF16[D, 4, R], t1=h_avg BF16[D, R]  (h_avg = bf16(0.25 * sum_{s=0..3} x_res[:, s, r]))
//
//   Mode 5 (Gather Selected Top-K Compressed KV Rows + Additive Mask for Long-Context K6 Attention):
//     t0=comp_kv BF16[512, cap, B], t1=topk_idx I32[K, R], t2=batch_idx I32[R],
//     t3=out_kv BF16[512, K, R], t4=out_mask BF16[K, R]
//     flags = n_parts (>= 1, divides K into n_parts chunks per row; grid dim 1 = R * n_parts).
//     4-row software-pipelined fast path keeps 8 vector HBM loads (2 KiB/TPC = 48 KiB aggregate) in flight!
//
//   Mode 6 (Copy 2D BF16 Matrix with Optional Stride/Offset for MTP 8-group wo_a Pack / Slice):
//     t0=in BF16[D_in, R], t1=out BF16[D_out, R]  (flags = col_offset in out; copies D_in cols at out[col_offset..])
#pragma clang fp contract(off)

#define P3_ALL_MASK 0xffffffffu
#define P3_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                   SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)
#define P3_SWAP_GRP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | \
                     SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define P3_ROPE_WR_HI (SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)
#define P3_ACC_STRIPE 48

__local__ float128 p3_acc[P3_ACC_STRIPE];

static inline float p3_round_bf16_scalar(float x) {
    union { float f; unsigned int u; } v;
    v.f = x;
    v.u = (v.u + 0x7fffu + ((v.u >> 16) & 1u)) & 0xffff0000u;
    return v.f;
}

#define P3_SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                           \
    const float64 zc0_ = v_f32_min_b(v_f32_max_b((z0), -87.0f), 87.0f);                             \
    const float64 zc1_ = v_f32_min_b(v_f32_max_b((z1), -87.0f), 87.0f);                             \
    const float64 zc2_ = v_f32_min_b(v_f32_max_b((z2), -87.0f), 87.0f);                             \
    const float64 zc3_ = v_f32_min_b(v_f32_max_b((z3), -87.0f), 87.0f);                             \
    const float64 t0_ = v_f32_mac_b(zc0_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t1_ = v_f32_mac_b(zc1_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t2_ = v_f32_mac_b(zc2_, -1.4426950408889634f, (float64)127.0f);                   \
    const float64 t3_ = v_f32_mac_b(zc3_, -1.4426950408889634f, (float64)127.0f);                   \
    const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE);                                         \
    const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE);                                         \
    const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE);                                         \
    const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE);                                         \
    const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0);                                       \
    const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0);                                       \
    const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0);                                       \
    const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0);                                       \
    float64 p0_ = 0.0096181291f, p1_ = 0.0096181291f, p2_ = 0.0096181291f, p3_ = 0.0096181291f;     \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); p3_ = v_f32_mac_b(p3_, f3_, 0.0555041087f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);         \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);         \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);                  \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);                  \
    const int64 b0_ = n0_ << 23, b1_ = n1_ << 23, b2_ = n2_ << 23, b3_ = n3_ << 23;                 \
    const float64 d0_ = v_f32_mac_b(p0_, *((const float64*)&b0_), (float64)1.0f);                   \
    const float64 d1_ = v_f32_mac_b(p1_, *((const float64*)&b1_), (float64)1.0f);                   \
    const float64 d2_ = v_f32_mac_b(p2_, *((const float64*)&b2_), (float64)1.0f);                   \
    const float64 d3_ = v_f32_mac_b(p3_, *((const float64*)&b3_), (float64)1.0f);                   \
    float64 e0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_));                                    \
    float64 e1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_));                                    \
    float64 e2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_));                                    \
    float64 e3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_));                                    \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                                 \
    e0_ = e0_ * (2.0f - d0_ * e0_); e1_ = e1_ * (2.0f - d1_ * e1_);                                 \
    e2_ = e2_ * (2.0f - d2_ * e2_); e3_ = e3_ * (2.0f - d3_ * e3_);                                 \
    e0_ = e0_ + e0_ * (1.0f - d0_ * e0_); e1_ = e1_ + e1_ * (1.0f - d1_ * e1_);                     \
    e2_ = e2_ + e2_ * (1.0f - d2_ * e2_); e3_ = e3_ + e3_ * (1.0f - d3_ * e3_);                     \
    (o0) = (z0) * e0_; (o1) = (z1) * e1_; (o2) = (z2) * e2_; (o3) = (z3) * e3_;                     \
} while (0)

static inline float64 p3_row_max(float64 v) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, P3_ALL_MASK, 1, 0, 3, 2, P3_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, P3_ALL_MASK, 2, 3, 0, 1, P3_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, P3_ALL_MASK, P3_SWAP_GRP, v));
    const uint64 lanes = read_lane_id_4b_b() & 7u;
    const uint64 c4 = ((lanes ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2 = ((lanes ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1 = ((lanes ^ 1u) | 0x80u) * 0x01010101u;
    v = v_f32_max_b(v, v_f32_shuffle_b(v, *((const uchar256*)&c4), 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, *((const uchar256*)&c2), 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, *((const uchar256*)&c1), 0, v));
    return v;
}

static inline float64 p3_rcp(float64 v) {
    float64 e = as_float64((int64)0x7ef311c3 - as_int64(v));
    e = e * (2.0f - v * e);
    e = e * (2.0f - v * e);
    e = e + e * (1.0f - v * e);
    return e;
}

static inline float64_pair_t p3_scale(float64 amax, int use_pow2) {
    float64_pair_t r;
    if (use_pow2) {
        const float64 tf = v_f32_max_b(
            v_f32_min_b(amax * as_float64((int64)0x3b888889), as_float64((int64)0x7b800000)),
            as_float64((int64)0x03800000));
        const int64 ti = as_int64(tf);
        const int64 carry = v_i32_sel_eq_i32_b(ti & (int64)0x7fffff, (int64)0, (int64)0, (int64)1);
        const int64 e = (ti >> 23) + carry;
        r.v1 = as_float64(e << 23);
        r.v2 = as_float64(((int64)254 - e) << 23);
    } else {
        const float64 sc = v_f32_max_b(amax, 1.0e-12f) * as_float64((int64)0x3b888889);
        r.v1 = sc;
        r.v2 = p3_rcp(sc);
    }
    return r;
}

static inline minifloat256 p3_f32_interleaved_to_f8_lo128(float64 ev, float64 od) {
    minifloat256 sp = 0;
    sp = v_convert_f32_to_f8_b(ev, 0, SW_CLIP_FP, sp);
    sp = v_convert_f32_to_f8_b(od, 2, SW_CLIP_FP, sp);
    minifloat256 pk = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    pk = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_f8_mov_dual_group_pack_b(pk, SW_PACK21, (minifloat256)0);
}

static inline minifloat256 p3_f32_interleaved_to_f8_256(float64 e0, float64 o0, float64 e1, float64 o1) {
    minifloat256 q0 = p3_f32_interleaved_to_f8_lo128(e0, o0);
    const minifloat256 q1 = p3_f32_interleaved_to_f8_lo128(e1, o1);
    q0 = v_f8_mov_dual_group_b(q1, P3_ALL_MASK, 0, 2, MkWr(1, 1), q0);
    q0 = v_f8_mov_dual_group_b(q1, P3_ALL_MASK, 1, 3, MkWr(1, 1), q0);
    return q0;
}

static inline bfloat128 p3_rope_last64_in_128(bfloat128 tile, float64 cos_hi, float64 sin_hi) {
    const float64_pair_t f = v_convert_bf16_to_f32_all_b(tile);
    float64_pair_t o;
    o.v1 = f.v1 * cos_hi - f.v2 * sin_hi;
    o.v2 = f.v1 * sin_hi + f.v2 * cos_hi;
    return v_convert_f32_to_bf16_all_b(o);
}

static inline __attribute__((always_inline)) void p3_gather_one_row(
    tensor t0, tensor t3, tensor t4, int src, int batch, int unit_sh, int unit_mask, int k, int r,
    bfloat128 z_bf, unsigned short zero_bf16, unsigned short ninf_bf16) {
    if (src >= 0) {
        const int row_i = (unit_sh > 0) ? (src & unit_mask) : src;
        const int bat_i = (unit_sh > 0) ? (batch + (src >> unit_sh)) : batch;
        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, row_i, bat_i, 0, 0}, t0);
        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, row_i, bat_i, 0, 0}, t0);
        const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){256, row_i, bat_i, 0, 0}, t0);
        const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){384, row_i, bat_i, 0, 0}, t0);
        v_bf16_st_tnsr((int5){0, k, r, 0, 0}, t3, v0);
        v_bf16_st_tnsr((int5){128, k, r, 0, 0}, t3, v1);
        v_bf16_st_tnsr((int5){256, k, r, 0, 0}, t3, v2);
        v_bf16_st_tnsr((int5){384, k, r, 0, 0}, t3, v3);
        s_u16_st_g((__global__ unsigned short*)gen_addr((int5){k, r, 0, 0, 0}, t4), zero_bf16);
    } else {
        v_bf16_st_tnsr((int5){0, k, r, 0, 0}, t3, z_bf);
        v_bf16_st_tnsr((int5){128, k, r, 0, 0}, t3, z_bf);
        v_bf16_st_tnsr((int5){256, k, r, 0, 0}, t3, z_bf);
        v_bf16_st_tnsr((int5){384, k, r, 0, 0}, t3, z_bf);
        s_u16_st_g((__global__ unsigned short*)gen_addr((int5){k, r, 0, 0, 0}, t4), ninf_bf16);
    }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6,
          int mode, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    if (mode == 0) {
        // ---- Mode 0: BF16 [D, R] -> F32 [D, R] (2x unrolled pipelined) ----
        const int D = get_dim_size(t0, 0);
        for (int r = start[1]; r < end[1]; ++r) {
            int c = 0;
#pragma nounroll
            for (; c + 255 < D; c += 256) {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
                const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
                v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t1, f0.v1);
                v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t1, f0.v2);
                v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, t1, f1.v1);
                v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, t1, f1.v2);
            }
            for (; c < D; c += 128) {
                const float128 f = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0), SW_LINEAR);
                v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t1, f.v1);
                v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t1, f.v2);
            }
        }
    } else if (mode == 1) {
        // ---- Mode 1: Dynamic FP8 Quant without RMSNorm (D % 256 == 0, e.g. 6144 Engram / 8192 MTP wo_b) ----
        const int D = get_dim_size(t0, 0);
        const int use_pow2 = flags & 1;
        for (int r = start[1]; r < end[1]; ++r) {
            float64 mx0 = 0.0f, mx1 = 0.0f;
#pragma nounroll
            for (int c = 0; c < D; c += 256) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0));
                mx0 = v_f32_max_b(mx0, v_f32_max_b(v_f32_abs_b(f0.v1), v_f32_abs_b(f0.v2)));
                mx1 = v_f32_max_b(mx1, v_f32_max_b(v_f32_abs_b(f1.v1), v_f32_abs_b(f1.v2)));
            }
            const float64 amax = p3_row_max(v_f32_max_b(mx0, mx1));
            const float64_pair_t sc_pair = p3_scale(amax, use_pow2);
            const float64 sc = sc_pair.v1;
            const float64 inv_sc = sc_pair.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t2, sc, 0, 0);

#pragma nounroll
            for (int c = 0; c < D; c += 256) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0));
                const float64 e0 = v_f32_max_b(v_f32_min_b(f0.v1 * inv_sc, 240.0f), -240.0f);
                const float64 o0 = v_f32_max_b(v_f32_min_b(f0.v2 * inv_sc, 240.0f), -240.0f);
                const float64 e1 = v_f32_max_b(v_f32_min_b(f1.v1 * inv_sc, 240.0f), -240.0f);
                const float64 o1 = v_f32_max_b(v_f32_min_b(f1.v2 * inv_sc, 240.0f), -240.0f);
                v_f8_st_tnsr((int5){c, r, 0, 0, 0}, t1, p3_f32_interleaved_to_f8_256(e0, o0, e1, o1));
            }
        }
    } else if (mode == 2) {
        // ---- Mode 2: Split qb_idx [12288, R] -> q_main [8192, R] + idx_q [4096, R] (4x unrolled pipelined!) ----
        const int D_main = get_dim_size(t1, 0);  // 8192
        const int D_idx = get_dim_size(t2, 0);   // 4096
        for (int r = start[1]; r < end[1]; ++r) {
            int c = 0;
#pragma nounroll
            for (; c + 511 < D_main; c += 512) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, t0);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, t0);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t1, v0);
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, t1, v1);
                v_bf16_st_tnsr((int5){c + 256, r, 0, 0, 0}, t1, v2);
                v_bf16_st_tnsr((int5){c + 384, r, 0, 0, 0}, t1, v3);
            }
            for (; c < D_main; c += 128) {
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t1, v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
            }
            c = 0;
#pragma nounroll
            for (; c + 511 < D_idx; c += 512) {
                const int src_c = D_main + c;
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){src_c, r, 0, 0, 0}, t0);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){src_c + 128, r, 0, 0, 0}, t0);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){src_c + 256, r, 0, 0, 0}, t0);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){src_c + 384, r, 0, 0, 0}, t0);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t2, v0);
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, t2, v1);
                v_bf16_st_tnsr((int5){c + 256, r, 0, 0, 0}, t2, v2);
                v_bf16_st_tnsr((int5){c + 384, r, 0, 0, 0}, t2, v3);
            }
            for (; c < D_idx; c += 128) {
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t2, v_bf16_ld_tnsr_b((int5){D_main + c, r, 0, 0, 0}, t0));
            }
        }
    } else if (mode == 3) {
        // ---- Mode 3: Post-Norm Last-64 RoPE + Conditional Cache Scatter (D = 128 or 512) ----
        const int D = get_dim_size(t0, 0);
        const int always_valid = flags & 1;
        const int last_col = D - 128;
        const float64 v_one = 1.0f;
        const float64 v_zero = 0.0f;

        for (int r = start[1]; r < end[1]; ++r) {
            const int base_slot = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, t3));
            if (base_slot < 0) continue;
            const int batch = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, t3));
            const int is_valid = always_valid
                ? 1
                : (s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t4)) != 0);
            if (!is_valid) continue;
            const int dst_slot = base_slot;
            const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t2));

            const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t5, 31, 0, 0, v_one);
            const float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t6, 31, 0, 0, v_zero);
            const float64 cos_hi = v_f32_mov_dual_group_all_b(c32, P3_ALL_MASK, 0, 1, 0, 1, P3_ROPE_WR_HI, v_one);
            const float64 sin_hi = v_f32_mov_dual_group_all_b(s32, P3_ALL_MASK, 0, 1, 0, 1, P3_ROPE_WR_HI, v_zero);

#pragma nounroll
            for (int c = 0; c < last_col; c += 128) {
                v_bf16_st_tnsr((int5){c, dst_slot, batch, 0, 0}, t1, v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
            }
            const bfloat128 tail = v_bf16_ld_tnsr_b((int5){last_col, r, 0, 0, 0}, t0);
            v_bf16_st_tnsr((int5){last_col, dst_slot, batch, 0, 0}, t1, p3_rope_last64_in_128(tail, cos_hi, sin_hi));
        }
    } else if (mode == 4) {
        // ---- Mode 4: 4-Stream HC Mean Capture x_res [D, 4, R] -> h_avg [D, R] ----
        const int D = get_dim_size(t0, 0);
        for (int r = start[1]; r < end[1]; ++r) {
#pragma nounroll
            for (int c = 0; c < D; c += 128) {
                const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 0, r, 0, 0}, t0));
                const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 1, r, 0, 0}, t0));
                const float64_pair_t s2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 2, r, 0, 0}, t0));
                const float64_pair_t s3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 3, r, 0, 0}, t0));
                float64_pair_t m;
                m.v1 = ((s0.v1 + s1.v1) + (s2.v1 + s3.v1)) * 0.25f;
                m.v2 = ((s0.v2 + s1.v2) + (s2.v2 + s3.v2)) * 0.25f;
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t1, v_convert_f32_to_bf16_all_b(m));
            }
        }
    } else if (mode == 5) {
        // ---- Mode 5: 4-Row Software-Pipelined Gather Top-K Compressed KV Rows [512, unit_rows, units] -> [512, K, R] + mask [K, R] ----
        // Supports BOTH flat single-slot views (depth == 1) and power-of-2 asymmetric virtual-unit pools
        // (depth > 1, unit_rows in {8192, 16384} -> row = s & (unit_rows - 1), unit = base_u + (s >> sh))!
        const int K = get_dim_size(t1, 0);
        const int unit_rows = get_dim_size(t0, 1);
        const int depth = get_dim_size(t0, 2);
        const int unit_sh = (depth > 1) ? ((unit_rows == 8192) ? 13 : ((unit_rows == 16384) ? 14 : 0)) : 0;
        const int unit_mask = unit_rows - 1;
        const int parts = (flags > 1) ? flags : 1;
        const bfloat128 z_bf = (bfloat128)0;
        const unsigned short zero_bf16 = 0x0000u;
        const unsigned short ninf_bf16 = 0xff80u;

        for (int item = start[1]; item < end[1]; ++item) {
            const int r = (parts == 1) ? item : (item / parts);
            const int p = (parts == 1) ? 0 : (item - r * parts);
            const int k_beg = (K * p) / parts;
            const int k_end = (K * (p + 1)) / parts;
            const int batch = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t2));

            int k = k_beg;
#pragma nounroll
            for (; k + 3 < k_end; k += 4) {
                const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 0, r, 0, 0, 0}, t1));
                const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 1, r, 0, 0, 0}, t1));
                const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 2, r, 0, 0, 0}, t1));
                const int s3 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 3, r, 0, 0, 0}, t1));
                if ((s0 | s1 | s2 | s3) >= 0) {
                    const int r0 = (unit_sh > 0) ? (s0 & unit_mask) : s0;
                    const int b0_u = (unit_sh > 0) ? (batch + (s0 >> unit_sh)) : batch;
                    const int r1 = (unit_sh > 0) ? (s1 & unit_mask) : s1;
                    const int b1_u = (unit_sh > 0) ? (batch + (s1 >> unit_sh)) : batch;
                    const int r2 = (unit_sh > 0) ? (s2 & unit_mask) : s2;
                    const int b2_u = (unit_sh > 0) ? (batch + (s2 >> unit_sh)) : batch;
                    const int r3 = (unit_sh > 0) ? (s3 & unit_mask) : s3;
                    const int b3_u = (unit_sh > 0) ? (batch + (s3 >> unit_sh)) : batch;

                    // 99%+ fast path (clen > 512): branch-free 4-row pipelined gather keeping 2 KiB HBM reads in flight!
                    const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r0, b0_u, 0, 0}, t0);
                    const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, r0, b0_u, 0, 0}, t0);
                    const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){256, r0, b0_u, 0, 0}, t0);
                    const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){384, r0, b0_u, 0, 0}, t0);
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, r1, b1_u, 0, 0}, t0);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, r1, b1_u, 0, 0}, t0);
                    const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){256, r1, b1_u, 0, 0}, t0);
                    const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){384, r1, b1_u, 0, 0}, t0);
                    v_bf16_st_tnsr((int5){0, k + 0, r, 0, 0}, t3, a0);
                    v_bf16_st_tnsr((int5){128, k + 0, r, 0, 0}, t3, a1);
                    v_bf16_st_tnsr((int5){256, k + 0, r, 0, 0}, t3, a2);
                    v_bf16_st_tnsr((int5){384, k + 0, r, 0, 0}, t3, a3);
                    s_u16_st_g((__global__ unsigned short*)gen_addr((int5){k + 0, r, 0, 0, 0}, t4), zero_bf16);

                    const bfloat128 c0 = v_bf16_ld_tnsr_b((int5){0, r2, b2_u, 0, 0}, t0);
                    const bfloat128 c1 = v_bf16_ld_tnsr_b((int5){128, r2, b2_u, 0, 0}, t0);
                    const bfloat128 c2 = v_bf16_ld_tnsr_b((int5){256, r2, b2_u, 0, 0}, t0);
                    const bfloat128 c3 = v_bf16_ld_tnsr_b((int5){384, r2, b2_u, 0, 0}, t0);
                    v_bf16_st_tnsr((int5){0, k + 1, r, 0, 0}, t3, b0);
                    v_bf16_st_tnsr((int5){128, k + 1, r, 0, 0}, t3, b1);
                    v_bf16_st_tnsr((int5){256, k + 1, r, 0, 0}, t3, b2);
                    v_bf16_st_tnsr((int5){384, k + 1, r, 0, 0}, t3, b3);
                    s_u16_st_g((__global__ unsigned short*)gen_addr((int5){k + 1, r, 0, 0, 0}, t4), zero_bf16);

                    const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){0, r3, b3_u, 0, 0}, t0);
                    const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){128, r3, b3_u, 0, 0}, t0);
                    const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){256, r3, b3_u, 0, 0}, t0);
                    const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){384, r3, b3_u, 0, 0}, t0);
                    v_bf16_st_tnsr((int5){0, k + 2, r, 0, 0}, t3, c0);
                    v_bf16_st_tnsr((int5){128, k + 2, r, 0, 0}, t3, c1);
                    v_bf16_st_tnsr((int5){256, k + 2, r, 0, 0}, t3, c2);
                    v_bf16_st_tnsr((int5){384, k + 2, r, 0, 0}, t3, c3);
                    s_u16_st_g((__global__ unsigned short*)gen_addr((int5){k + 2, r, 0, 0, 0}, t4), zero_bf16);

                    v_bf16_st_tnsr((int5){0, k + 3, r, 0, 0}, t3, d0);
                    v_bf16_st_tnsr((int5){128, k + 3, r, 0, 0}, t3, d1);
                    v_bf16_st_tnsr((int5){256, k + 3, r, 0, 0}, t3, d2);
                    v_bf16_st_tnsr((int5){384, k + 3, r, 0, 0}, t3, d3);
                    s_u16_st_g((__global__ unsigned short*)gen_addr((int5){k + 3, r, 0, 0, 0}, t4), zero_bf16);
                } else {
                    p3_gather_one_row(t0, t3, t4, s0, batch, unit_sh, unit_mask, k + 0, r, z_bf, zero_bf16, ninf_bf16);
                    p3_gather_one_row(t0, t3, t4, s1, batch, unit_sh, unit_mask, k + 1, r, z_bf, zero_bf16, ninf_bf16);
                    p3_gather_one_row(t0, t3, t4, s2, batch, unit_sh, unit_mask, k + 2, r, z_bf, zero_bf16, ninf_bf16);
                    p3_gather_one_row(t0, t3, t4, s3, batch, unit_sh, unit_mask, k + 3, r, z_bf, zero_bf16, ninf_bf16);
                }
            }
#pragma nounroll
            for (; k < k_end; ++k) {
                const int src = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, t1));
                p3_gather_one_row(t0, t3, t4, src, batch, unit_sh, unit_mask, k, r, z_bf, zero_bf16, ninf_bf16);
            }
        }
    } else if (mode == 6) {
        // ---- Mode 6: Copy BF16 [D_in, R] into out[col_offset .. col_offset + D_in, R] ----
        const int D_in = get_dim_size(t0, 0);
        const int col_off = flags;
        for (int r = start[1]; r < end[1]; ++r) {
#pragma nounroll
            for (int c = 0; c < D_in; c += 128) {
                v_bf16_st_tnsr((int5){col_off + c, r, 0, 0, 0}, t1, v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
            }
        }
    } else if (mode == 7) {
        // ---- Mode 7: 4-Row Software-Pipelined Batched-Slot KV Gather [512, W_src, B_src] -> [512, W_dst, B_dst] ----
        // t0 = src_kv BF16[512, W_src, B_src], t1 = slot_ids I32[B_dst], t2 = dst_kv BF16[512, W_dst, B_dst]
        // flags[15:0] = n_parts (>= 1, divides W_dst across grid dim 1 = B_dst * n_parts)
        // flags[16]   = use_layer_offset: reads li = t5[0], max_b = t5[1], adds li*max_b to src_b, AND on item==0
        //               copies 16-head attn_sink t3[0..15, li] -> t4[0..15] via STU partial store!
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
        // ---- Mode 8: 1-TPC Increment bslot_layer_id_hbm_[0] via STU (coherently visible after SOB + tpc_cmd=0xf!) ----
        if (start[1] == 0) {
            const int li = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t0));
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, t0, (int64)(li + 1), 0, 0);
        }
    } else if (mode == 9) {
        // ---- Mode 9: FP4 RGEMV Output DQ + Routing Weight + VLM-Striped FP32 Scatter-Add into comm_acc_f32 ----
        // t0 = rg_y2 F32[H, S_max] (SRAM), t1 = rg_hs F32[1, S_max] (SRAM), t2 = rs2 F32[H, E_local] (HBM),
        // t3 = rg_plan1 I32[1+2*S_max], t4 = rg_slot_w F32[S_max], t5 = comm_acc_f32 F32[H, Tp] (HBM, in-place +=).
        // Index space: dim 1 = 128-channel tile t [0..H/128) across 24 TPCs (disjoint cols -> 100% race-free!).
        const int S_max = get_dim_size(t4, 0);
        int used = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        if (used <= 0) return;
        if (used > S_max) used = S_max;

        const int H = get_dim_size(t5, 0);
        const int Tp = get_dim_size(t5, 1);
        const int NTILES = H >> 7;
        const int t_beg = start[1];
        int t_end = end[1];
        if (t_end > NTILES) t_end = NTILES;
        if (t_beg >= t_end) return;

        int r_lim = 0;
#pragma nounroll
        for (int s = 0; s < used; ++s) {
            const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_max + s, 0, 0, 0, 0}, t3));
            if ((unsigned int)r < (unsigned int)Tp && (r + 1) > r_lim) r_lim = r + 1;
        }
        if (r_lim <= 0) return;

        for (int t = t_beg; t < t_end; ++t) {
            const int col = t << 7;
            int cur_e = -1;
            float64 r_s0 = 0.0f, r_s1 = 0.0f;

            for (int r0 = 0; r0 < r_lim; r0 += P3_ACC_STRIPE) {
                int rn = r_lim - r0;
                if (rn > P3_ACC_STRIPE) rn = P3_ACC_STRIPE;

                int r = 0;
#pragma nounroll
                for (; r + 1 < rn; r += 2) {
                    float128 a0, a1;
                    a0.v1 = v_f32_ld_tnsr_b((int5){col, r0 + r, 0, 0, 0}, t5);
                    a0.v2 = v_f32_ld_tnsr_b((int5){col + 64, r0 + r, 0, 0, 0}, t5);
                    a1.v1 = v_f32_ld_tnsr_b((int5){col, r0 + r + 1, 0, 0, 0}, t5);
                    a1.v2 = v_f32_ld_tnsr_b((int5){col + 64, r0 + r + 1, 0, 0, 0}, t5);
                    p3_acc[r + 0] = a0;
                    p3_acc[r + 1] = a1;
                }
                for (; r < rn; ++r) {
                    float128 a;
                    a.v1 = v_f32_ld_tnsr_b((int5){col, r0 + r, 0, 0, 0}, t5);
                    a.v2 = v_f32_ld_tnsr_b((int5){col + 64, r0 + r, 0, 0, 0}, t5);
                    p3_acc[r] = a;
                }

#pragma nounroll
                for (int s = 0; s < used; ++s) {
                    const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_max + s, 0, 0, 0, 0}, t3)) - r0;
                    if ((unsigned int)r >= (unsigned int)rn) continue;
                    const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, t3));
                    if (e < 0) continue;
                    if (e != cur_e) {
                        r_s0 = v_f32_ld_tnsr_b((int5){col, e, 0, 0, 0}, t2);
                        r_s1 = v_f32_ld_tnsr_b((int5){col + 64, e, 0, 0, 0}, t2);
                        cur_e = e;
                    }
                    const float h_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, s, 0, 0, 0}, t1));
                    const float w_bf = p3_round_bf16_scalar(
                        s_f32_ld_g((__global__ float*)gen_addr((int5){s, 0, 0, 0, 0}, t4)));
                    const float64 o0 = v_f32_ld_tnsr_b((int5){col, s, 0, 0, 0}, t0);
                    const float64 o1 = v_f32_ld_tnsr_b((int5){col + 64, s, 0, 0, 0}, t0);

                    float128 yf;
                    yf.v1 = (o0 * h_sc) * r_s0;
                    yf.v2 = (o1 * h_sc) * r_s1;
                    const float128 y_f32 = convert_bfloat128_to_float128(
                        convert_float128_to_bfloat128(yf, SW_RHNE | SW_LINEAR), SW_LINEAR);

                    float128 acc = p3_acc[r];
                    acc.v1 = v_f32_mac_b(y_f32.v1, w_bf, acc.v1);
                    acc.v2 = v_f32_mac_b(y_f32.v2, w_bf, acc.v2);
                    p3_acc[r] = acc;
                }

                int rs = 0;
#pragma nounroll
                for (; rs + 1 < rn; rs += 2) {
                    const float128 a0 = p3_acc[rs + 0];
                    const float128 a1 = p3_acc[rs + 1];
                    v_f32_st_tnsr((int5){col, r0 + rs, 0, 0, 0}, t5, a0.v1);
                    v_f32_st_tnsr((int5){col + 64, r0 + rs, 0, 0, 0}, t5, a0.v2);
                    v_f32_st_tnsr((int5){col, r0 + rs + 1, 0, 0, 0}, t5, a1.v1);
                    v_f32_st_tnsr((int5){col + 64, r0 + rs + 1, 0, 0, 0}, t5, a1.v2);
                }
                for (; rs < rn; ++rs) {
                    const float128 a = p3_acc[rs];
                    v_f32_st_tnsr((int5){col, r0 + rs, 0, 0, 0}, t5, a.v1);
                    v_f32_st_tnsr((int5){col + 64, r0 + rs, 0, 0, 0}, t5, a.v2);
                }
            }
        }
    } else if (mode == 10) {
        // ---- Mode 10: 24-TPC Strided Active-Slot FP4 SwiGLU + FP8 Quant (fixes 4x-16x TPC load imbalance!) ----
        // t0 = g F32[2*I, S_slots] (SRAM), t1 = x_scale F32[1, N_rows], t2 = rs13 F32[2*I, E_bank] (HBM),
        // t3 = plan1 I32[1+2*S_slots], t4 = hq F8[I, S_slots] (SRAM), t5 = hs F32[1, S_slots] (SRAM), t6 = unused.
        // flags = bitcast<int>(limit) (e.g. 10.0f). Grid dim 1 = 24 (1 item/TPC, strided s = tid; s < used; s += 24!).
        const int used = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        if (used <= 0) return;
        const int I = get_dim_size(t4, 0);
        const int S_slots = get_dim_size(t4, 1);
        const int IV = I >> 8;
        const int NT128 = IV << 1;
        union { int i; float f; } lim_u;
        lim_u.i = flags;
        const float limit = lim_u.f;
        const int has_limit = (limit > 0.0f);
        const float neg_lim = -limit;

        for (int tid = start[1]; tid < end[1]; ++tid) {
#pragma nounroll
            for (int s = tid; s < used; s += 24) {
                const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, t3));
                if (e < 0) continue;
                const int ra = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_slots + s, 0, 0, 0, 0}, t3));
                const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ra, 0, 0, 0}, t1), 0);

                float64 m0 = 0.0f, m1 = 0.0f;
#pragma nounroll
                for (int t = 0; t < NT128; t += 2) {
                    const int c0 = t << 7, c1 = c0 + 128;
                    const int u0 = I + c0, u1 = I + c1;

                    // Compute Gate + SiLU FIRST (frees 4 VRF regs during P3_SILU4_F32 -> zero spills!)
                    float128 gf0, gf1;
                    gf0.v1 = (v_f32_ld_tnsr_b((int5){c0, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){c0, e, 0, 0, 0}, t2);
                    gf0.v2 = (v_f32_ld_tnsr_b((int5){c0 + 64, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, e, 0, 0, 0}, t2);
                    gf1.v1 = (v_f32_ld_tnsr_b((int5){c1, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){c1, e, 0, 0, 0}, t2);
                    gf1.v2 = (v_f32_ld_tnsr_b((int5){c1 + 64, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){c1 + 64, e, 0, 0, 0}, t2);
                    float128 gr0 = convert_bfloat128_to_float128(convert_float128_to_bfloat128(gf0, SW_RHNE | SW_LINEAR), SW_LINEAR);
                    float128 gr1 = convert_bfloat128_to_float128(convert_float128_to_bfloat128(gf1, SW_RHNE | SW_LINEAR), SW_LINEAR);
                    if (has_limit) {
                        gr0.v1 = v_f32_min_b(gr0.v1, limit); gr0.v2 = v_f32_min_b(gr0.v2, limit);
                        gr1.v1 = v_f32_min_b(gr1.v1, limit); gr1.v2 = v_f32_min_b(gr1.v2, limit);
                    }
                    float64 s0a, s0b, s1a, s1b;
                    P3_SILU4_F32(gr0.v1, gr0.v2, gr1.v1, gr1.v2, s0a, s0b, s1a, s1b);

                    float128 uf0, uf1;
                    uf0.v1 = (v_f32_ld_tnsr_b((int5){u0, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){u0, e, 0, 0, 0}, t2);
                    uf0.v2 = (v_f32_ld_tnsr_b((int5){u0 + 64, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){u0 + 64, e, 0, 0, 0}, t2);
                    uf1.v1 = (v_f32_ld_tnsr_b((int5){u1, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){u1, e, 0, 0, 0}, t2);
                    uf1.v2 = (v_f32_ld_tnsr_b((int5){u1 + 64, s, 0, 0, 0}, t0) * xs) * v_f32_ld_tnsr_b((int5){u1 + 64, e, 0, 0, 0}, t2);
                    float128 ur0 = convert_bfloat128_to_float128(convert_float128_to_bfloat128(uf0, SW_RHNE | SW_LINEAR), SW_LINEAR);
                    float128 ur1 = convert_bfloat128_to_float128(convert_float128_to_bfloat128(uf1, SW_RHNE | SW_LINEAR), SW_LINEAR);
                    if (has_limit) {
                        ur0.v1 = v_f32_max_b(v_f32_min_b(ur0.v1, limit), neg_lim);
                        ur0.v2 = v_f32_max_b(v_f32_min_b(ur0.v2, limit), neg_lim);
                        ur1.v1 = v_f32_max_b(v_f32_min_b(ur1.v1, limit), neg_lim);
                        ur1.v2 = v_f32_max_b(v_f32_min_b(ur1.v2, limit), neg_lim);
                    }
                    float128 h0, h1;
                    h0.v1 = s0a * ur0.v1; h0.v2 = s0b * ur0.v2;
                    h1.v1 = s1a * ur1.v1; h1.v2 = s1b * ur1.v2;
                    p3_acc[t + 0] = h0;
                    p3_acc[t + 1] = h1;
                    m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(h0.v1), v_f32_abs_b(h0.v2)));
                    m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(h1.v1), v_f32_abs_b(h1.v2)));
                }

                const float64 amax = p3_row_max(v_f32_max_b(m0, m1));
                const float64 sc = v_f32_max_b(amax, 1.0e-30f) * as_float64((int64)0x3b888889);
                const float64 inv_sc = p3_rcp(sc);
                v_f32_st_tnsr_partial((int5){0, s, 0, 0, 0}, t5, sc, 0, 0);

#pragma nounroll
                for (int k = 0; k < IV; ++k) {
                    const float128 a0 = p3_acc[(k << 1) + 0];
                    const float128 a1 = p3_acc[(k << 1) + 1];
                    float256 fv;
                    fv.v1 = a0.v1 * inv_sc;
                    fv.v2 = a0.v2 * inv_sc;
                    fv.v3 = a1.v1 * inv_sc;
                    fv.v4 = a1.v2 * inv_sc;
                    v_f8_st_tnsr((int5){k << 8, s, 0, 0, 0}, t4,
                                 v_convert_f32_to_f8_all_b(fv, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP));
                }
            }
        }
    }
}
