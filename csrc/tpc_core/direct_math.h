// Shared LUT-free Gaudi2 TPC-C math & packing primitives for Direct-SCAL standalone kernels.
// Target: tpc-clang -march=gaudi2 -O2 -Wall -Werror -c
#pragma once

#define DM_ALL_MASK 0xffffffffu
#define DM_ALL_DG (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                   SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)
#define DM_SWAP_GRP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | \
                     SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// LUT-free FP32 reciprocal square root with error-free residual correction (0-ULP BF16/FP8 tie exactness).
static inline float64 dm_rsqrt(float64 value) {
    float64 est = as_float64((int64)0x5f375a86 - (as_int64(value) >> 1));
    const float64 half_in = value * 0.5f;
    const float64 neg_half = -half_in;
    est = est * v_f32_mac_b(neg_half, est * est, (float64)1.5f);
    est = est * v_f32_mac_b(neg_half, est * est, (float64)1.5f);
    est = est * v_f32_mac_b(neg_half, est * est, (float64)1.5f);
    const float64 sq = est * est;
    const float64 sq_err = v_f32_mac_b(est, est, -sq);
    float64 corr = v_f32_mac_b(-value, sq, 1.0f);
    corr = v_f32_mac_b(-value, sq_err, corr);
    est = v_f32_mac_b(est * 0.5f, corr, est);
    return v_f32_sel_eq_f32_b(value, as_float64((int64)0x7f800000), 0.0f, est);
}

// 2-way interleaved 0-ULP FMA reciprocal square root (hides VPU latency when computing 2 rrms simultaneously).
#define DM_RSQRT2_FMA(V0, V1, O0, O1) do {                                                              \
    const float64 vv0_ = (V0), vv1_ = (V1);                                                             \
    float64 e0_ = as_float64((int64)0x5f375a86 - (as_int64(vv0_) >> 1));                                \
    float64 e1_ = as_float64((int64)0x5f375a86 - (as_int64(vv1_) >> 1));                                \
    const float64 nh0_ = -(vv0_ * 0.5f), nh1_ = -(vv1_ * 0.5f);                                         \
    e0_ = e0_ * v_f32_mac_b(nh0_, e0_ * e0_, (float64)1.5f);                                            \
    e1_ = e1_ * v_f32_mac_b(nh1_, e1_ * e1_, (float64)1.5f);                                            \
    e0_ = e0_ * v_f32_mac_b(nh0_, e0_ * e0_, (float64)1.5f);                                            \
    e1_ = e1_ * v_f32_mac_b(nh1_, e1_ * e1_, (float64)1.5f);                                            \
    e0_ = e0_ * v_f32_mac_b(nh0_, e0_ * e0_, (float64)1.5f);                                            \
    e1_ = e1_ * v_f32_mac_b(nh1_, e1_ * e1_, (float64)1.5f);                                            \
    const float64 sq0_ = e0_ * e0_, sq1_ = e1_ * e1_;                                                   \
    const float64 se0_ = v_f32_mac_b(e0_, e0_, -sq0_), se1_ = v_f32_mac_b(e1_, e1_, -sq1_);             \
    float64 cr0_ = v_f32_mac_b(-vv0_, sq0_, (float64)1.0f);                                             \
    float64 cr1_ = v_f32_mac_b(-vv1_, sq1_, (float64)1.0f);                                             \
    cr0_ = v_f32_mac_b(-vv0_, se0_, cr0_);                                                              \
    cr1_ = v_f32_mac_b(-vv1_, se1_, cr1_);                                                              \
    e0_ = v_f32_mac_b(e0_ * 0.5f, cr0_, e0_);                                                           \
    e1_ = v_f32_mac_b(e1_ * 0.5f, cr1_, e1_);                                                           \
    (O0) = v_f32_sel_eq_f32_b(vv0_, as_float64((int64)0x7f800000), 0.0f, e0_);                          \
    (O1) = v_f32_sel_eq_f32_b(vv1_, as_float64((int64)0x7f800000), 0.0f, e1_);                          \
} while (0)

// LUT-free FP32 reciprocal (~0.5 ULP across [4e-33, 1e35]); maps +inf -> 0.0f.
static inline float64 dm_rcp(float64 value) {
    const float64 nv = -value;
    float64 est = as_float64((int64)0x7ef311c3 - as_int64(value));
    est = est * v_f32_mac_b(nv, est, (float64)2.0f);
    est = est * v_f32_mac_b(nv, est, (float64)2.0f);
    est = v_f32_mac_b(est, v_f32_mac_b(nv, est, (float64)1.0f), est);
    return v_f32_sel_eq_f32_b(value, as_float64((int64)0x7f800000), 0.0f, est);
}

// Fast 2-iter FMA reciprocal (~3.7e-6 rel err).
static inline float64 dm_rcp_2nr(float64 value) {
    const float64 nv = -value;
    float64 est = as_float64((int64)0x7ef311c3 - as_int64(value));
    est = est * v_f32_mac_b(nv, est, (float64)2.0f);
    est = est * v_f32_mac_b(nv, est, (float64)2.0f);
    return v_f32_sel_eq_f32_b(value, as_float64((int64)0x7f800000), 0.0f, est);
}

// 2-way interleaved 64-lane horizontal (sum, max) reduction.
#define DM_ROW_SUM_MAX2(VS, VM) do {                                                                    \
    (VS) += v_f32_mov_dual_group_all_b((VS), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (VS));                 \
    (VM) = v_f32_max_b((VM), v_f32_mov_dual_group_all_b((VM), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (VM))); \
    (VS) += v_f32_mov_dual_group_all_b((VS), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (VS));                 \
    (VM) = v_f32_max_b((VM), v_f32_mov_dual_group_all_b((VM), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (VM))); \
    (VS) += v_f32_mov_group_b((VS), DM_ALL_MASK, DM_SWAP_GRP, (VS));                                    \
    (VM) = v_f32_max_b((VM), v_f32_mov_group_b((VM), DM_ALL_MASK, DM_SWAP_GRP, (VM)));                  \
    const uint64 lanes_ = read_lane_id_4b_b() & 7u;                                                     \
    const uint64 c4_u_ = ((lanes_ ^ 4u) | 0x80u) * 0x01010101u;                                         \
    const uint64 c2_u_ = ((lanes_ ^ 2u) | 0x80u) * 0x01010101u;                                         \
    const uint64 c1_u_ = ((lanes_ ^ 1u) | 0x80u) * 0x01010101u;                                         \
    (VS) += v_f32_shuffle_b((VS), *((const uchar256*)&c4_u_), 0, (VS));                                 \
    (VM) = v_f32_max_b((VM), v_f32_shuffle_b((VM), *((const uchar256*)&c4_u_), 0, (VM)));               \
    (VS) += v_f32_shuffle_b((VS), *((const uchar256*)&c2_u_), 0, (VS));                                 \
    (VM) = v_f32_max_b((VM), v_f32_shuffle_b((VM), *((const uchar256*)&c2_u_), 0, (VM)));               \
    (VS) += v_f32_shuffle_b((VS), *((const uchar256*)&c1_u_), 0, (VS));                                 \
    (VM) = v_f32_max_b((VM), v_f32_shuffle_b((VM), *((const uchar256*)&c1_u_), 0, (VM)));               \
} while (0)

// 3-way interleaved 64-lane horizontal (sum0, sum1, max) reduction.
#define DM_ROW_SUM2_MAX1(VS0, VS1, VM) do {                                                             \
    (VS0) += v_f32_mov_dual_group_all_b((VS0), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (VS0));              \
    (VS1) += v_f32_mov_dual_group_all_b((VS1), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (VS1));              \
    (VM) = v_f32_max_b((VM), v_f32_mov_dual_group_all_b((VM), DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, (VM))); \
    (VS0) += v_f32_mov_dual_group_all_b((VS0), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (VS0));              \
    (VS1) += v_f32_mov_dual_group_all_b((VS1), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (VS1));              \
    (VM) = v_f32_max_b((VM), v_f32_mov_dual_group_all_b((VM), DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, (VM))); \
    (VS0) += v_f32_mov_group_b((VS0), DM_ALL_MASK, DM_SWAP_GRP, (VS0));                                 \
    (VS1) += v_f32_mov_group_b((VS1), DM_ALL_MASK, DM_SWAP_GRP, (VS1));                                 \
    (VM) = v_f32_max_b((VM), v_f32_mov_group_b((VM), DM_ALL_MASK, DM_SWAP_GRP, (VM)));                  \
    const uint64 lanes_ = read_lane_id_4b_b() & 7u;                                                     \
    const uint64 c4_u_ = ((lanes_ ^ 4u) | 0x80u) * 0x01010101u;                                         \
    const uint64 c2_u_ = ((lanes_ ^ 2u) | 0x80u) * 0x01010101u;                                         \
    const uint64 c1_u_ = ((lanes_ ^ 1u) | 0x80u) * 0x01010101u;                                         \
    (VS0) += v_f32_shuffle_b((VS0), *((const uchar256*)&c4_u_), 0, (VS0));                              \
    (VS1) += v_f32_shuffle_b((VS1), *((const uchar256*)&c4_u_), 0, (VS1));                              \
    (VM) = v_f32_max_b((VM), v_f32_shuffle_b((VM), *((const uchar256*)&c4_u_), 0, (VM)));               \
    (VS0) += v_f32_shuffle_b((VS0), *((const uchar256*)&c2_u_), 0, (VS0));                              \
    (VS1) += v_f32_shuffle_b((VS1), *((const uchar256*)&c2_u_), 0, (VS1));                              \
    (VM) = v_f32_max_b((VM), v_f32_shuffle_b((VM), *((const uchar256*)&c2_u_), 0, (VM)));               \
    (VS0) += v_f32_shuffle_b((VS0), *((const uchar256*)&c1_u_), 0, (VS0));                              \
    (VS1) += v_f32_shuffle_b((VS1), *((const uchar256*)&c1_u_), 0, (VS1));                              \
    (VM) = v_f32_max_b((VM), v_f32_shuffle_b((VM), *((const uchar256*)&c1_u_), 0, (VM)));               \
} while (0)

// 6-op LUT-free 64-lane horizontal FP32 sum (broadcast to all 64 lanes).
static inline float64 dm_row_sum(float64 v) {
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v);
    v += v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v);
    v += v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v);
    const uint64 lanes = read_lane_id_4b_b() & 7u;
    const uint64 c4 = ((lanes ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2 = ((lanes ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1 = ((lanes ^ 1u) | 0x80u) * 0x01010101u;
    v += v_f32_shuffle_b(v, *((const uchar256*)&c4), 0, v);
    v += v_f32_shuffle_b(v, *((const uchar256*)&c2), 0, v);
    v += v_f32_shuffle_b(v, *((const uchar256*)&c1), 0, v);
    return v;
}

// 6-op LUT-free 64-lane horizontal FP32 max (broadcast to all 64 lanes).
static inline float64 dm_row_max(float64 v) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    const uint64 lanes = read_lane_id_4b_b() & 7u;
    const uint64 c4 = ((lanes ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2 = ((lanes ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1 = ((lanes ^ 1u) | 0x80u) * 0x01010101u;
    v = v_f32_max_b(v, v_f32_shuffle_b(v, *((const uchar256*)&c4), 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, *((const uchar256*)&c2), 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, *((const uchar256*)&c1), 0, v));
    return v;
}

// 6-op LUT-free 64-lane horizontal I32 min (broadcast to all 64 lanes).
static inline int64 dm_row_min_i32(int64 v) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 1, 0, 3, 2, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, DM_ALL_MASK, 2, 3, 0, 1, DM_ALL_DG, v));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, DM_ALL_MASK, DM_SWAP_GRP, v));
    const uint64 lanes = read_lane_id_4b_b() & 7u;
    const uint64 c4 = ((lanes ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2 = ((lanes ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1 = ((lanes ^ 1u) | 0x80u) * 0x01010101u;
    v = v_i32_min_b(v, v_i32_shuffle_b(v, *((const uchar256*)&c4), 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, *((const uchar256*)&c2), 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, *((const uchar256*)&c1), 0, v));
    return v;
}

// Round a 64-lane FP32 vector to BF16 and back to FP32 (preserving lane order).
static inline float64 dm_bf16_round64(float64 v) {
    float64_pair_t p;
    p.v1 = v;
    p.v2 = v;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

// Convert linear FP32 pair ([0..63], [64..127]) -> interleaved ([0,2..126], [1,3..127]) matching v_convert_bf16_to_f32_all_b.
// Precompute once before loop:
//   const uint64 lid = read_lane_id_4b_b();
//   const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
//   const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
//   const int64 pick_hi = (int64)((lid >> 2) & 1u);
static inline float64_pair_t dm_deinterleave_f32_128(
    float64 lo, float64 hi, uchar256 shuf_eo, int64 pick_hi) {
    const float64 a_lo = v_f32_shuffle_b(lo, shuf_eo, 0, lo);
    const float64 b_lo = v_f32_shuffle_b(v_f32_mov_group_b(lo, DM_ALL_MASK, DM_SWAP_GRP, lo), shuf_eo, 0, lo);
    const float64 m_lo = as_float64(v_i32_sel_eq_i32_b(pick_hi, (int64)1, as_int64(b_lo), as_int64(a_lo)));
    const float64 a_hi = v_f32_shuffle_b(hi, shuf_eo, 0, hi);
    const float64 b_hi = v_f32_shuffle_b(v_f32_mov_group_b(hi, DM_ALL_MASK, DM_SWAP_GRP, hi), shuf_eo, 0, hi);
    const float64 m_hi = as_float64(v_i32_sel_eq_i32_b(pick_hi, (int64)1, as_int64(b_hi), as_int64(a_hi)));
    const float64 sw_lo = v_f32_mov_group_b(m_lo, DM_ALL_MASK, DM_SWAP_GRP, m_lo);
    const float64 sw_hi = v_f32_mov_group_b(m_hi, DM_ALL_MASK, DM_SWAP_GRP, m_hi);

    float64 ev = m_lo;
    ev = v_f32_mov_dual_group_b(sw_lo, DM_ALL_MASK, 1, 0, MkWr(0, 1), ev);
    ev = v_f32_mov_dual_group_b(m_lo,  DM_ALL_MASK, 2, 1, MkWr(1, 0), ev);
    ev = v_f32_mov_dual_group_b(sw_lo, DM_ALL_MASK, 3, 1, MkWr(0, 1), ev);
    ev = v_f32_mov_dual_group_b(m_hi,  DM_ALL_MASK, 0, 2, MkWr(1, 0), ev);
    ev = v_f32_mov_dual_group_b(sw_hi, DM_ALL_MASK, 1, 2, MkWr(0, 1), ev);
    ev = v_f32_mov_dual_group_b(m_hi,  DM_ALL_MASK, 2, 3, MkWr(1, 0), ev);
    ev = v_f32_mov_dual_group_b(sw_hi, DM_ALL_MASK, 3, 3, MkWr(0, 1), ev);

    float64 od = sw_lo;
    od = v_f32_mov_dual_group_b(m_lo,  DM_ALL_MASK, 1, 0, MkWr(0, 1), od);
    od = v_f32_mov_dual_group_b(sw_lo, DM_ALL_MASK, 2, 1, MkWr(1, 0), od);
    od = v_f32_mov_dual_group_b(m_lo,  DM_ALL_MASK, 3, 1, MkWr(0, 1), od);
    od = v_f32_mov_dual_group_b(sw_hi, DM_ALL_MASK, 0, 2, MkWr(1, 0), od);
    od = v_f32_mov_dual_group_b(m_hi,  DM_ALL_MASK, 1, 2, MkWr(0, 1), od);
    od = v_f32_mov_dual_group_b(sw_hi, DM_ALL_MASK, 2, 3, MkWr(1, 0), od);
    od = v_f32_mov_dual_group_b(m_hi,  DM_ALL_MASK, 3, 3, MkWr(0, 1), od);

    float64_pair_t res;
    res.v1 = ev;
    res.v2 = od;
    return res;
}

// Scalar round-to-nearest-even FP32 -> BF16 (returned as FP32 value).
static inline float dm_round_bf16_scalar(float x) {
    union { float f; unsigned int u; } v;
    v.f = x;
    v.u = (v.u + 0x7fffu + ((v.u >> 16) & 1u)) & 0xffff0000u;
    return v.f;
}

// Exact 4-op bit-level pow2_scale matching DeepSeek-V4.1-Flash dense_fp8.pow2_scale:
//   returns {v1 = scale = 2^ceil(log2(clamp(amax / 240, 2^-120, 2^120))), v2 = inv = 2^(254 - e)}.
static inline float64_pair_t dm_pow2_scale(float64 amax) {
    const float64 tf = v_f32_max_b(
        v_f32_min_b(amax * as_float64((int64)0x3b888889), as_float64((int64)0x7b800000)),
        as_float64((int64)0x03800000));
    const int64 ti = as_int64(tf);
    const int64 carry = v_i32_sel_eq_i32_b(ti & (int64)0x7fffff, (int64)0, (int64)0, (int64)1);
    const int64 e = (ti >> 23) + carry;
    float64_pair_t r;
    r.v1 = as_float64(e << 23);
    r.v2 = as_float64(((int64)254 - e) << 23);
    return r;
}

// Linear FP8 scale matching routed MoE: returns {v1 = max(amax, floor_val) * (1/240), v2 = rcp(scale)}.
static inline float64_pair_t dm_linear_scale(float64 amax, float floor_val) {
    const float64 s = v_f32_max_b(amax, floor_val) * as_float64((int64)0x3b888889);
    float64_pair_t r;
    r.v1 = s;
    r.v2 = dm_rcp(s);
    return r;
}

// Pack interleaved {even 64, odd 64} FP32 pair into low 128 bytes of minifloat256 (E4M3-143 bias 7, clipped).
// Uses live-then-dead registers as tied incomes to avoid unnecessary mov.f8_143 0x0 instructions.
static inline minifloat256 dm_f32_interleaved_to_f8_lo128(float64 ev, float64 od) {
    minifloat256 sp = v_convert_f32_to_f8_b(ev, 0, SW_CLIP_FP, *((const minifloat256*)&ev));
    sp = v_convert_f32_to_f8_b(od, 2, SW_CLIP_FP, sp);
    minifloat256 pk = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, *((const minifloat256*)&od));
    pk = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_f8_mov_dual_group_pack_b(pk, SW_PACK21, pk);
}

// Pack two interleaved {even 64, odd 64} FP32 pairs (256 linear elements) into one 256B minifloat256 (4-way interleaved).
static inline minifloat256 dm_f32_interleaved_to_f8_256(float64 e0, float64 o0, float64 e1, float64 o1) {
    minifloat256 sp0 = v_convert_f32_to_f8_b(e0, 0, SW_CLIP_FP, *((const minifloat256*)&e0));
    sp0 = v_convert_f32_to_f8_b(o0, 2, SW_CLIP_FP, sp0);
    minifloat256 sp1 = v_convert_f32_to_f8_b(e1, 0, SW_CLIP_FP, *((const minifloat256*)&e1));
    sp1 = v_convert_f32_to_f8_b(o1, 2, SW_CLIP_FP, sp1);
    minifloat256 pk0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, *((const minifloat256*)&o0));
    minifloat256 pk1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, *((const minifloat256*)&o1));
    pk0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, pk0);
    pk1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, pk1);
    minifloat256 q0 = v_f8_mov_dual_group_pack_b(pk0, SW_PACK21, pk0);
    const minifloat256 q1 = v_f8_mov_dual_group_pack_b(pk1, SW_PACK21, pk1);
    q0 = v_f8_mov_dual_group_b(q1, DM_ALL_MASK, 0, 2, MkWr(1, 1), q0);
    q0 = v_f8_mov_dual_group_b(q1, DM_ALL_MASK, 1, 3, MkWr(1, 1), q0);
    return q0;
}

// Pack one linear bfloat128 into low 128 bytes of minifloat256 (E4M3-143 bias 7, clipped, tied incomes).
static inline minifloat256 dm_bf16_to_f8_lo128(bfloat128 x) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(x, 0, SW_CLIP_FP, *((const minifloat256*)&x));
    minifloat256 pk = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, sp);
    pk = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_f8_mov_dual_group_pack_b(pk, SW_PACK21, pk);
}

// Pack two linear bfloat128 vectors (256 elements) into one 256B minifloat256.
static inline minifloat256 dm_bf16_pair_to_f8_256(bfloat128 b0, bfloat128 b1) {
    minifloat256 q0 = dm_bf16_to_f8_lo128(b0);
    const minifloat256 q1 = dm_bf16_to_f8_lo128(b1);
    q0 = v_f8_mov_dual_group_b(q1, DM_ALL_MASK, 0, 2, MkWr(1, 1), q0);
    q0 = v_f8_mov_dual_group_b(q1, DM_ALL_MASK, 1, 3, MkWr(1, 1), q0);
    return q0;
}

// 4-way interleaved linear BF16->FP8 packer: 4 linear bfloat128 (512 elems) -> 2 linear minifloat256.
#define DM_BF16_QUAD_TO_F8_256(b0, b1, b2, b3, out0, out1) do {                                                 \
    const bfloat128 bb0_ = (b0), bb1_ = (b1), bb2_ = (b2), bb3_ = (b3);                                         \
    const minifloat256 s0_ = v_convert_bf16_to_f8_b(bb0_, 0, SW_CLIP_FP, *((const minifloat256*)&bb0_));        \
    const minifloat256 s1_ = v_convert_bf16_to_f8_b(bb1_, 0, SW_CLIP_FP, *((const minifloat256*)&bb1_));        \
    const minifloat256 s2_ = v_convert_bf16_to_f8_b(bb2_, 0, SW_CLIP_FP, *((const minifloat256*)&bb2_));        \
    const minifloat256 s3_ = v_convert_bf16_to_f8_b(bb3_, 0, SW_CLIP_FP, *((const minifloat256*)&bb3_));        \
    minifloat256 p0_ = v_f8_pack_b(s0_, SW_GROUP_0 | SW_STRIDE_2, s0_);                                         \
    minifloat256 p1_ = v_f8_pack_b(s1_, SW_GROUP_0 | SW_STRIDE_2, s1_);                                         \
    minifloat256 p2_ = v_f8_pack_b(s2_, SW_GROUP_0 | SW_STRIDE_2, s2_);                                         \
    minifloat256 p3_ = v_f8_pack_b(s3_, SW_GROUP_0 | SW_STRIDE_2, s3_);                                         \
    p0_ = v_f8_pack_b(s0_, SW_GROUP_1 | SW_STRIDE_2, p0_);                                                      \
    p1_ = v_f8_pack_b(s1_, SW_GROUP_1 | SW_STRIDE_2, p1_);                                                      \
    p2_ = v_f8_pack_b(s2_, SW_GROUP_1 | SW_STRIDE_2, p2_);                                                      \
    p3_ = v_f8_pack_b(s3_, SW_GROUP_1 | SW_STRIDE_2, p3_);                                                      \
    minifloat256 q0_ = v_f8_mov_dual_group_pack_b(p0_, SW_PACK21, p0_);                                         \
    const minifloat256 q1_ = v_f8_mov_dual_group_pack_b(p1_, SW_PACK21, p1_);                                   \
    minifloat256 q2_ = v_f8_mov_dual_group_pack_b(p2_, SW_PACK21, p2_);                                         \
    const minifloat256 q3_ = v_f8_mov_dual_group_pack_b(p3_, SW_PACK21, p3_);                                   \
    q0_ = v_f8_mov_dual_group_b(q1_, DM_ALL_MASK, 0, 2, MkWr(1, 1), q0_);                                       \
    q2_ = v_f8_mov_dual_group_b(q3_, DM_ALL_MASK, 0, 2, MkWr(1, 1), q2_);                                       \
    q0_ = v_f8_mov_dual_group_b(q1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), q0_);                                       \
    q2_ = v_f8_mov_dual_group_b(q3_, DM_ALL_MASK, 1, 3, MkWr(1, 1), q2_);                                       \
    (out0) = q0_; (out1) = q2_;                                                                                 \
} while (0)

// 4-way interleaved deinterleaving BF16->FP8 packer: 4 interleaved bfloat128 -> 2 linear minifloat256.
#define DM_BF16_ILV4_TO_F8_256_PAIR(b0, b1, b2, b3, out0, out1) do {                                            \
    minifloat256 t0_, t1_;                                                                                      \
    DM_BF16_QUAD_TO_F8_256((b0), (b1), (b2), (b3), t0_, t1_);                                                   \
    const uint64 u0_od_ = v_u32_shr_b(*((const uint64*)&t0_), 8);                                               \
    const uint64 u1_od_ = v_u32_shr_b(*((const uint64*)&t1_), 8);                                               \
    const minifloat256 t0_od_ = *((const minifloat256*)&u0_od_);                                                \
    const minifloat256 t1_od_ = *((const minifloat256*)&u1_od_);                                                \
    minifloat256 pe0_ = v_f8_pack_b(t0_, SW_GROUP_0 | SW_STRIDE_2, t0_);                                        \
    minifloat256 po0_ = v_f8_pack_b(t0_od_, SW_GROUP_0 | SW_STRIDE_2, t0_od_);                                  \
    minifloat256 pe1_ = v_f8_pack_b(t1_, SW_GROUP_0 | SW_STRIDE_2, t1_);                                        \
    minifloat256 po1_ = v_f8_pack_b(t1_od_, SW_GROUP_0 | SW_STRIDE_2, t1_od_);                                  \
    pe0_ = v_f8_pack_b(t0_, SW_GROUP_1 | SW_STRIDE_2, pe0_);                                                    \
    po0_ = v_f8_pack_b(t0_od_, SW_GROUP_1 | SW_STRIDE_2, po0_);                                                 \
    pe1_ = v_f8_pack_b(t1_, SW_GROUP_1 | SW_STRIDE_2, pe1_);                                                    \
    po1_ = v_f8_pack_b(t1_od_, SW_GROUP_1 | SW_STRIDE_2, po1_);                                                 \
    minifloat256 ev0_ = v_f8_mov_dual_group_pack_b(pe0_, SW_PACK21, pe0_);                                      \
    const minifloat256 od0_ = v_f8_mov_dual_group_pack_b(po0_, SW_PACK21, po0_);                                \
    minifloat256 ev1_ = v_f8_mov_dual_group_pack_b(pe1_, SW_PACK21, pe1_);                                      \
    const minifloat256 od1_ = v_f8_mov_dual_group_pack_b(po1_, SW_PACK21, po1_);                                \
    ev0_ = v_f8_mov_dual_group_b(ev0_, DM_ALL_MASK, 1, 2, MkWr(1, 1), ev0_);                                    \
    ev1_ = v_f8_mov_dual_group_b(ev1_, DM_ALL_MASK, 1, 2, MkWr(1, 1), ev1_);                                    \
    ev0_ = v_f8_mov_dual_group_b(od0_, DM_ALL_MASK, 0, 1, MkWr(1, 1), ev0_);                                    \
    ev1_ = v_f8_mov_dual_group_b(od1_, DM_ALL_MASK, 0, 1, MkWr(1, 1), ev1_);                                    \
    ev0_ = v_f8_mov_dual_group_b(od0_, DM_ALL_MASK, 1, 3, MkWr(1, 1), ev0_);                                    \
    ev1_ = v_f8_mov_dual_group_b(od1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), ev1_);                                    \
    (out0) = ev0_; (out1) = ev1_;                                                                               \
} while (0)

// 8-way interleaved linear pack of 4 FP32 pairs -> 4 linear bfloat128.
#define DM_F32_QUAD_TO_BF16_LINEAR(a0, a1, b0, b1, c0, c1, d0, d1, oa, ob, oc, od) do {                         \
    const bfloat128 sa0_ = v_convert_f32_to_bf16_b((a0), 0, SW_RHNE, *((const bfloat128*)&(a0)));               \
    const bfloat128 sa1_ = v_convert_f32_to_bf16_b((a1), 0, SW_RHNE, *((const bfloat128*)&(a1)));               \
    const bfloat128 sb0_ = v_convert_f32_to_bf16_b((b0), 0, SW_RHNE, *((const bfloat128*)&(b0)));               \
    const bfloat128 sb1_ = v_convert_f32_to_bf16_b((b1), 0, SW_RHNE, *((const bfloat128*)&(b1)));               \
    const bfloat128 sc0_ = v_convert_f32_to_bf16_b((c0), 0, SW_RHNE, *((const bfloat128*)&(c0)));               \
    const bfloat128 sc1_ = v_convert_f32_to_bf16_b((c1), 0, SW_RHNE, *((const bfloat128*)&(c1)));               \
    const bfloat128 sd0_ = v_convert_f32_to_bf16_b((d0), 0, SW_RHNE, *((const bfloat128*)&(d0)));               \
    const bfloat128 sd1_ = v_convert_f32_to_bf16_b((d1), 0, SW_RHNE, *((const bfloat128*)&(d1)));               \
    bfloat128 pa0_ = v_bf16_pack_b(sa0_, SW_GROUP_0 | SW_STRIDE_2, sa0_);                                       \
    bfloat128 pa1_ = v_bf16_pack_b(sa1_, SW_GROUP_0 | SW_STRIDE_2, sa1_);                                       \
    bfloat128 pb0_ = v_bf16_pack_b(sb0_, SW_GROUP_0 | SW_STRIDE_2, sb0_);                                       \
    bfloat128 pb1_ = v_bf16_pack_b(sb1_, SW_GROUP_0 | SW_STRIDE_2, sb1_);                                       \
    bfloat128 pc0_ = v_bf16_pack_b(sc0_, SW_GROUP_0 | SW_STRIDE_2, sc0_);                                       \
    bfloat128 pc1_ = v_bf16_pack_b(sc1_, SW_GROUP_0 | SW_STRIDE_2, sc1_);                                       \
    bfloat128 pd0_ = v_bf16_pack_b(sd0_, SW_GROUP_0 | SW_STRIDE_2, sd0_);                                       \
    bfloat128 pd1_ = v_bf16_pack_b(sd1_, SW_GROUP_0 | SW_STRIDE_2, sd1_);                                       \
    pa0_ = v_bf16_pack_b(sa0_, SW_GROUP_1 | SW_STRIDE_2, pa0_);                                                 \
    pa1_ = v_bf16_pack_b(sa1_, SW_GROUP_1 | SW_STRIDE_2, pa1_);                                                 \
    pb0_ = v_bf16_pack_b(sb0_, SW_GROUP_1 | SW_STRIDE_2, pb0_);                                                 \
    pb1_ = v_bf16_pack_b(sb1_, SW_GROUP_1 | SW_STRIDE_2, pb1_);                                                 \
    pc0_ = v_bf16_pack_b(sc0_, SW_GROUP_1 | SW_STRIDE_2, pc0_);                                                 \
    pc1_ = v_bf16_pack_b(sc1_, SW_GROUP_1 | SW_STRIDE_2, pc1_);                                                 \
    pd0_ = v_bf16_pack_b(sd0_, SW_GROUP_1 | SW_STRIDE_2, pd0_);                                                 \
    pd1_ = v_bf16_pack_b(sd1_, SW_GROUP_1 | SW_STRIDE_2, pd1_);                                                 \
    bfloat128 qa0_ = v_bf16_mov_dual_group_pack_b(pa0_, SW_PACK21, pa0_);                                       \
    const bfloat128 qa1_ = v_bf16_mov_dual_group_pack_b(pa1_, SW_PACK21, pa1_);                                 \
    bfloat128 qb0_ = v_bf16_mov_dual_group_pack_b(pb0_, SW_PACK21, pb0_);                                       \
    const bfloat128 qb1_ = v_bf16_mov_dual_group_pack_b(pb1_, SW_PACK21, pb1_);                                 \
    bfloat128 qc0_ = v_bf16_mov_dual_group_pack_b(pc0_, SW_PACK21, pc0_);                                       \
    const bfloat128 qc1_ = v_bf16_mov_dual_group_pack_b(pc1_, SW_PACK21, pc1_);                                 \
    bfloat128 qd0_ = v_bf16_mov_dual_group_pack_b(pd0_, SW_PACK21, pd0_);                                       \
    const bfloat128 qd1_ = v_bf16_mov_dual_group_pack_b(pd1_, SW_PACK21, pd1_);                                 \
    qa0_ = v_bf16_mov_dual_group_b(qa1_, DM_ALL_MASK, 0, 2, MkWr(1, 1), qa0_);                                  \
    qb0_ = v_bf16_mov_dual_group_b(qb1_, DM_ALL_MASK, 0, 2, MkWr(1, 1), qb0_);                                  \
    qc0_ = v_bf16_mov_dual_group_b(qc1_, DM_ALL_MASK, 0, 2, MkWr(1, 1), qc0_);                                  \
    qd0_ = v_bf16_mov_dual_group_b(qd1_, DM_ALL_MASK, 0, 2, MkWr(1, 1), qd0_);                                  \
    qa0_ = v_bf16_mov_dual_group_b(qa1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), qa0_);                                  \
    qb0_ = v_bf16_mov_dual_group_b(qb1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), qb0_);                                  \
    qc0_ = v_bf16_mov_dual_group_b(qc1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), qc0_);                                  \
    qd0_ = v_bf16_mov_dual_group_b(qd1_, DM_ALL_MASK, 1, 3, MkWr(1, 1), qd0_);                                  \
    (oa) = qa0_; (ob) = qb0_; (oc) = qc0_; (od) = qd0_;                                                         \
} while (0)

// Fast 8-op linear pack of two linear 64-lane FP32 vectors [0..63], [64..127] into one bfloat128 (tied incomes, 0 mov 0).
static inline bfloat128 dm_f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, *((const bfloat128*)&x));
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, sp);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, pk);
}

static inline bfloat128 dm_f32_pair_to_bf16_linear(float64 lo, float64 hi) {
    bfloat128 p0 = dm_f32_to_bf16_lo64(lo);
    const bfloat128 p1 = dm_f32_to_bf16_lo64(hi);
    p0 = v_bf16_mov_dual_group_b(p1, DM_ALL_MASK, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, DM_ALL_MASK, 1, 3, MkWr(1, 1), p0);
    return p0;
}

// LUT-free FP32 exp(x) using Cody-Waite range reduction + degree-6 Taylor (~1.5e-7 rel error, exact 0 below 2^-126).
static inline float64 dm_exp_f32(float64 x) {
    const float64 xc = v_f32_min_b(x, 87.33654475f);
    const float64 t = v_f32_max_b(xc * 1.44269504088896341f, -127.0f);
    const float64 ti = v_f32_nearbyint_b(t);
    // Cody-Waite: LN2_HI = 0x3f317200 (exact 12-bit mantissa) + LN2_LO = 1.4286068203094172e-6
    const float64 g = v_f32_mac_b(ti, -1.4286068203094172e-6f, v_f32_mac_b(ti, -0.693145751953125f, xc));
    float64 p = 1.0f / 720.0f;
    p = v_f32_mac_b(p, g, (float64)(1.0f / 120.0f));
    p = v_f32_mac_b(p, g, (float64)(1.0f / 24.0f));
    p = v_f32_mac_b(p, g, (float64)(1.0f / 6.0f));
    p = v_f32_mac_b(p, g, (float64)0.5f);
    p = v_f32_mac_b(p, g, (float64)1.0f);
    p = v_f32_mac_b(p, g, (float64)1.0f);
    const int64 e = v_convert_f32_to_i32_b(ti, SW_RHNE) << 23;
    const float64 r = as_float64(as_int64(p) + e);
    return v_f32_sel_less_f32_b(t, -126.0f, 0.0f, r);
}

// LUT-free biased exp: 2^(x * kl + (nb - 127)), where kl = scale * log2(e), nb = bias - m_new * kl.
static inline float64 dm_exp_biased(float64 x, float kl, float64 nb) {
    const float64 t = v_f32_mac_b(x, kl, nb);
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.23842697f;
    p = v_f32_mac_b(p, f, 0.7034453f);
    p = v_f32_mac_b(p, f, 1.00044307f);
    const int64 bits = n << 23;
    return p * *((const float64*)&bits);
}

// LUT-free FP32 log(1 + u) for u in [0, 1] via atanh series t = u/(2+u), ~1.7e-7 max error.
static inline float64 dm_log1p_01(float64 u) {
    const float64 t = u * dm_rcp(2.0f + u);
    const float64 t2 = t * t;
    float64 p = 1.0f / 11.0f;
    p = v_f32_mac_b(p, t2, (float64)(1.0f / 9.0f));
    p = v_f32_mac_b(p, t2, (float64)(1.0f / 7.0f));
    p = v_f32_mac_b(p, t2, (float64)(1.0f / 5.0f));
    p = v_f32_mac_b(p, t2, (float64)(1.0f / 3.0f));
    p = v_f32_mac_b(p, t2, (float64)1.0f);
    return (2.0f * t) * p;
}

// LUT-free FP32 softplus(x) = log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|)).
static inline float64 dm_softplus_f32(float64 x) {
    const float64 ax = v_f32_abs_b(x);
    const float64 pos = v_f32_max_b(x, 0.0f);
    const float64 u = dm_exp_f32(-ax);
    const float64 lp = dm_log1p_01(u);
    return pos + v_f32_sel_grt_f32_b(ax, 20.0f, 0.0f, lp);
}

// LUT-free FP32 sigmoid(x) = 1 / (1 + exp(-x)).
static inline float64 dm_sigmoid_f32(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -87.0f), 87.0f);
    return dm_rcp(1.0f + dm_exp_f32(-xc));
}

// 4-way VPU-interleaved LUT-free SiLU(z) = z / (1 + exp(-z)) (zero 4-cycle RAW stalls).
#define DM_SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                           \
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
    const float64 d0_ = 1.0f + p0_ * (*((const float64*)&b0_));                                     \
    const float64 d1_ = 1.0f + p1_ * (*((const float64*)&b1_));                                     \
    const float64 d2_ = 1.0f + p2_ * (*((const float64*)&b2_));                                     \
    const float64 d3_ = 1.0f + p3_ * (*((const float64*)&b3_));                                     \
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
