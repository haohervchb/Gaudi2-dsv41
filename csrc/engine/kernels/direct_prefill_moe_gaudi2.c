// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel for Macro-Chunk RMW-SRAM MoE Prefill.
// 100% LUT-free (small_vlm = 0), 12 KiB VLM, unified 8-tensor / 2-SRF ABI (`t0..t7`, `int mode`, `float srf_f`):
//
//   Mode 0 (pf_win_ring_copy — Window Ring <-> Contiguous Linear Scratch Gather/Scatter):
//     t0=src_kv BF16[512, src_cap], t1=dst_kv BF16[512, dst_cap],
//     t2=src_idx I32[N] (<0 skips), t3=dst_idx I32[N] (<0 skips)
//
//   Mode 1 (pf_moe_gather_tile — 4x-Pipelined Gather `cap` FP8 Activations + Scales for Indirect Expert Tile):
//     t0=x_fp8_all F8[5120, Tp], t1=x_scale_all F32[1, Tp],
//     t2=tok_idx I32[cap] (<0 zeros row), t3=expert_sel I32[1] (<0 early-exits),
//     t4=x_tile F8[5120, cap] (SRAM), t5=xs_tile F32[1, cap] (SRAM)
//
//   Mode 2 (pf_moe_swiglu_split — Split Gate/Up MME Output DQ + SwiGLU(limit) + FP8 Quant in SRAM):
//     t0=g_raw BF16[I, cap], t1=u_raw BF16[I, cap], t2=xs_tile F32[1, cap],
//     t3=rs13 F32[2*I, E_local], t4=expert_sel I32[1] (<0 early-exits),
//     t5=tok_idx I32[cap] (<0 zeros row), t6=hq_tile F8[I, cap], t7=hs_tile F32[1, cap]
//     srf_f = limit (10.0f for DSv4.1-Flash)
//
//   Mode 3 (pf_moe_scatter_add_bf16 — Legacy BF16 W2 Output DQ + Routing Weight + In-Place Accumulate into comm_send):
//     t0=out_raw BF16[H, cap], t1=hs_tile F32[1, cap], t2=rs2 F32[H, E_local],
//     t3=expert_sel I32[1] (<0 early-exits), t4=tok_idx I32[cap] (<0 skips),
//     t5=tok_w F32[cap], t6=comm_send BF16[H, Tp] (in-place +=)
//
//   Mode 4 (pf_se_dq_to_f32 — Shared Expert W2 Folded DQ -> FP32 comm_acc_f32, bit-exact to direct_moe_combine_sram!):
//     t0=se_out_raw BF16[H, R], t1=se_hs F32[1, R], t2=se_w2_s_ilv F32[H], t3=comm_acc_f32 F32[H, R]
//
//   Mode 5 (pf_moe_scatter_add_f32 — W2 Output DQ + Routing Weight + FP32 In-Place Accumulate into comm_acc_f32):
//     t0=out_raw BF16[H, cap], t1=hs_tile F32[1, cap], t2=rs2 F32[H, E_local],
//     t3=expert_sel I32[1] (<0 early-exits), t4=tok_idx I32[cap] (<0 skips),
//     t5=tok_w F32[cap], t6=comm_acc_f32 F32[H, Tp] (in-place F32 +=, zero intermediate BF16 roundings!)
//
//   Mode 6 (pf_f32_to_bf16 — Finalize FP32 comm_acc_f32 [H, R_tot] -> BF16 comm_send [H, R_tot] in 1 single RNE round!):
//     t0=comm_acc_f32 F32[H, R_tot], t1=comm_send BF16[H, R_tot]
//
//   Mode 7 (pf_gather_kv_f8 — 4-Row Pipelined Gather Top-K BF16 KV + Static FP8 E4M3-143 Quant -> HBM Cache):
//     t0=comp_kv BF16[512, cap, B], t1=topk_idx I32[K, R], t2=batch_idx I32[R],
//     t3=out_kv_f8 F8[512, K, R], t4=out_mask BF16[K, R]
//     mode = 7 | (n_parts << 8), srf_f = scale (0.25f -> [-960, +960] maps cleanly to E4M3 [-240, +240]!)
//
//   Mode 8 (pf_bf16_scale_to_f8 — Static-Scaled BF16 [D, Rows] -> FP8 E4M3-143 [D, Rows], D % 256 == 0):
//     t0=in BF16[D, Rows], t1=out F8[D, Rows], srf_f = scale (0.25f for Q, 128.0f for P)
//
//   Mode 9 (pf_f32_scale_inplace — F32 [D, Rows] *= srf_f, D % 64 == 0, t1 may alias t0):
//     t0=in F32[D, Rows], t1=out F32[D, Rows], srf_f = scale (0.03125f = 1/32 for FP8 PV rescale)
#pragma clang fp contract(off)

#include "direct_math.h"

#define PFM_MAX_VECS 48  // 48 * 64 = 3072 floats = 12 KiB VLM (covers I = 2304 cleanly!)
#define PFM_RS_VECS  80  // 80 * 64 = 5120 floats = 20 KiB VLM (caches full rs13[4608] or rs2[5120] ONCE per TPC!)

__local__ float64 pfm_h[PFM_MAX_VECS];
__local__ float64 pfm_rs[PFM_RS_VECS];

// Fast 4-way SiLU for FP8 MoE SwiGLU: 2-iter Newton-Raphson rcp (max rel err 2e-6 << 6.25e-2 FP8 LSB!)
#define PFM_SILU4_F32(z0, z1, z2, z3, o0, o1, o2, o3) do {                                          \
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
    const float64 f2_0_ = f0_ * f0_, f2_1_ = f1_ * f1_, f2_2_ = f2_ * f2_, f2_3_ = f3_ * f3_;       \
    const float64 q0_0_ = v_f32_mac_b(f0_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_1_ = v_f32_mac_b(f1_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_2_ = v_f32_mac_b(f2_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q0_3_ = v_f32_mac_b(f3_, 0.6931471806f, (float64)1.0f);                           \
    const float64 q1_0_ = v_f32_mac_b(f0_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_1_ = v_f32_mac_b(f1_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_2_ = v_f32_mac_b(f2_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 q1_3_ = v_f32_mac_b(f3_, 0.0555041087f, (float64)0.2402265070f);                  \
    const float64 p0_ = v_f32_mac_b(v_f32_mac_b(f2_0_, 0.0096181291f, q1_0_), f2_0_, q0_0_);        \
    const float64 p1_ = v_f32_mac_b(v_f32_mac_b(f2_1_, 0.0096181291f, q1_1_), f2_1_, q0_1_);        \
    const float64 p2_ = v_f32_mac_b(v_f32_mac_b(f2_2_, 0.0096181291f, q1_2_), f2_2_, q0_2_);        \
    const float64 p3_ = v_f32_mac_b(v_f32_mac_b(f2_3_, 0.0096181291f, q1_3_), f2_3_, q0_3_);        \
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
    (o0) = (z0) * e0_; (o1) = (z1) * e1_; (o2) = (z2) * e2_; (o3) = (z3) * e3_;                     \
} while (0)

static inline __attribute__((always_inline)) float64_pair_t pfm_deinterleave_f32_128(
    float64 lo, float64 hi, uchar256 shuf_eo, int64 pick_hi) {
    // Convert linear ([0..63], [64..127]) -> interleaved ([0,2..126], [1,3..127]) matching v_convert_bf16_to_f32_all_b!
    // Gaudi2 shuffle.f32 reads g0[idx&7] into both g0 and g1 -> shuffle lo (g0) & swap(lo) (g1) then select!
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

static inline __attribute__((always_inline)) minifloat256 pfm_bf16_256_to_f8(
    bfloat128 v0, bfloat128 v1, float scale) {
    // Zero-shuffle interleaved BF16->F32->F8 (bit-exact to SW_LINEAR, eliminates 16+ shuffles/call!)
    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v0);
    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v1);
    return dm_f32_interleaved_to_f8_256(f0.v1 * scale, f0.v2 * scale, f1.v1 * scale, f1.v2 * scale);
}

static inline __attribute__((always_inline)) void pfm_gather_one_row_f8(
    tensor t0, tensor t3, int src, int batch, int k, int r,
    float scale, minifloat256 z_f8) {
    if (src >= 0) {
        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, src, batch, 0, 0}, t0);
        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, src, batch, 0, 0}, t0);
        const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){256, src, batch, 0, 0}, t0);
        const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){384, src, batch, 0, 0}, t0);
        v_f8_st_tnsr((int5){0, k, r, 0, 0}, t3, pfm_bf16_256_to_f8(v0, v1, scale));
        v_f8_st_tnsr((int5){256, k, r, 0, 0}, t3, pfm_bf16_256_to_f8(v2, v3, scale));
    } else {
        v_f8_st_tnsr((int5){0, k, r, 0, 0}, t3, z_f8);
        v_f8_st_tnsr((int5){256, k, r, 0, 0}, t3, z_f8);
    }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6, tensor t7,
          int mode, float srf_f) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int op = mode & 0xff;
    const int m_arg = mode >> 8;

    if (op == 0) {
        // ---- Mode 0: Window KV Ring <-> Linear Scratch Copy (4-vec pipelined!) ----
        const int src_cap = get_dim_size(t0, 1);
        const int dst_cap = get_dim_size(t1, 1);
        for (int r = start[1]; r < end[1]; ++r) {
            const int si = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t2));
            const int di = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t3));
            if ((unsigned int)si >= (unsigned int)src_cap || (unsigned int)di >= (unsigned int)dst_cap) continue;
            const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, si, 0, 0, 0}, t0);
            const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){128, si, 0, 0, 0}, t0);
            const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){256, si, 0, 0, 0}, t0);
            const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){384, si, 0, 0, 0}, t0);
            v_bf16_st_tnsr((int5){0, di, 0, 0, 0}, t1, v0);
            v_bf16_st_tnsr((int5){128, di, 0, 0, 0}, t1, v1);
            v_bf16_st_tnsr((int5){256, di, 0, 0, 0}, t1, v2);
            v_bf16_st_tnsr((int5){384, di, 0, 0, 0}, t1, v3);
        }
    } else if (op == 1) {
        // ---- Mode 1: 4x-Pipelined Gather FP8 Activations + Scales for Indirect Expert Tile ----
        const int e_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        if (e_raw < 0) return;
        const int D = get_dim_size(t4, 0);
        const int Tp = get_dim_size(t0, 1);
        const minifloat256 z_f8 = (minifloat256)0;
        const float64 z_f32 = 0.0f;

        for (int m = start[1]; m < end[1]; ++m) {
            const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, t2));
            if ((unsigned int)r < (unsigned int)Tp) {
                const float64 xs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t1);
                v_f32_st_tnsr_partial((int5){0, m, 0, 0, 0}, t5, xs, 0, 0);
                int c = 0;
                if (D >= 1024) {
                    minifloat256 p0 = v_f8_ld_tnsr_b((int5){0, r, 0, 0, 0}, t0);
                    minifloat256 p1 = v_f8_ld_tnsr_b((int5){256, r, 0, 0, 0}, t0);
                    minifloat256 p2 = v_f8_ld_tnsr_b((int5){512, r, 0, 0, 0}, t0);
                    minifloat256 p3 = v_f8_ld_tnsr_b((int5){768, r, 0, 0, 0}, t0);
#pragma nounroll
                    for (c = 1024; c + 1023 < D; c += 1024) {
                        const minifloat256 n0 = v_f8_ld_tnsr_b((int5){c + 0, r, 0, 0, 0}, t0);
                        const minifloat256 n1 = v_f8_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, t0);
                        const minifloat256 n2 = v_f8_ld_tnsr_b((int5){c + 512, r, 0, 0, 0}, t0);
                        const minifloat256 n3 = v_f8_ld_tnsr_b((int5){c + 768, r, 0, 0, 0}, t0);
                        v_f8_st_tnsr((int5){c - 1024, m, 0, 0, 0}, t4, p0);
                        v_f8_st_tnsr((int5){c - 768, m, 0, 0, 0}, t4, p1);
                        v_f8_st_tnsr((int5){c - 512, m, 0, 0, 0}, t4, p2);
                        v_f8_st_tnsr((int5){c - 256, m, 0, 0, 0}, t4, p3);
                        p0 = n0; p1 = n1; p2 = n2; p3 = n3;
                    }
                    v_f8_st_tnsr((int5){c - 1024, m, 0, 0, 0}, t4, p0);
                    v_f8_st_tnsr((int5){c - 768, m, 0, 0, 0}, t4, p1);
                    v_f8_st_tnsr((int5){c - 512, m, 0, 0, 0}, t4, p2);
                    v_f8_st_tnsr((int5){c - 256, m, 0, 0, 0}, t4, p3);
                }
                for (; c < D; c += 256) {
                    v_f8_st_tnsr((int5){c, m, 0, 0, 0}, t4, v_f8_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                }
            } else {
                v_f32_st_tnsr_partial((int5){0, m, 0, 0, 0}, t5, z_f32, 0, 0);
                int c = 0;
#pragma nounroll
                for (; c + 1023 < D; c += 1024) {
                    v_f8_st_tnsr((int5){c + 0, m, 0, 0, 0}, t4, z_f8);
                    v_f8_st_tnsr((int5){c + 256, m, 0, 0, 0}, t4, z_f8);
                    v_f8_st_tnsr((int5){c + 512, m, 0, 0, 0}, t4, z_f8);
                    v_f8_st_tnsr((int5){c + 768, m, 0, 0, 0}, t4, z_f8);
                }
                for (; c < D; c += 256) {
                    v_f8_st_tnsr((int5){c, m, 0, 0, 0}, t4, z_f8);
                }
            }
        }
    } else if (op == 2) {
        // ---- Mode 2: Zero-Shuffle Split Gate/Up DQ + SwiGLU(limit) + FP8 Quant ----
        // Pre-deinterleaves rs13[2*I] ONCE per expert into VLM pfm_rs -> 0 shuffles in token loop & FP8 quant!
        const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t4));
        if (e < 0) return;
        const int I = get_dim_size(t6, 0);
        const int IV = I >> 8;     // 9 for I=2304
        const int NT128 = IV << 1; // 18
        const int NV64 = I >> 6;   // 36
        const float limit = srf_f;
        const int has_limit = (limit > 0.0f);
        const float neg_lim = -limit;
        const minifloat256 z_f8 = (minifloat256)0;
        const float64 one_f32 = 1.0f;
        // Fast-path for padding TPCs (tok_idx is packed contiguously at [0..count-1], -1 at [count..cap-1]):
        // skip loading & deinterleaving rs13[2*I] when this TPC has zero valid tokens!
        if (start[1] < end[1] && s_i32_ld_g((__global__ int*)gen_addr((int5){start[1], 0, 0, 0, 0}, t5)) < 0) {
            for (int m = start[1]; m < end[1]; ++m) {
                v_f32_st_tnsr_partial((int5){0, m, 0, 0, 0}, t7, one_f32, 0, 0);
#pragma nounroll
                for (int k = 0; k < IV; ++k) {
                    v_f8_st_tnsr((int5){k << 8, m, 0, 0, 0}, t6, z_f8);
                }
            }
            return;
        }
        const int ilv_fast = has_limit && (2 * NV64 <= PFM_RS_VECS) && ((NV64 & 1) == 0);
        if (ilv_fast) {
            const uint64 lid = read_lane_id_4b_b();
            const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
            const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
            const int64 pick_hi = (int64)((lid >> 2) & 1u);
#pragma nounroll
            for (int v = 0; v < 2 * NV64; v += 2) {
                const float64 r_lo = v_f32_ld_tnsr_b((int5){(v + 0) << 6, e, 0, 0, 0}, t3);
                const float64 r_hi = v_f32_ld_tnsr_b((int5){(v + 1) << 6, e, 0, 0, 0}, t3);
                const float64_pair_t rp = pfm_deinterleave_f32_128(r_lo, r_hi, shuf_eo, pick_hi);
                pfm_rs[v + 0] = rp.v1;
                pfm_rs[v + 1] = rp.v2;
            }
        }

        for (int m = start[1]; m < end[1]; ++m) {
            const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, t5));
            if (r < 0) {
                v_f32_st_tnsr_partial((int5){0, m, 0, 0, 0}, t7, one_f32, 0, 0);
#pragma nounroll
                for (int k = 0; k < IV; ++k) {
                    v_f8_st_tnsr((int5){k << 8, m, 0, 0, 0}, t6, z_f8);
                }
                continue;
            }

            const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, m, 0, 0, 0}, t2), 0);
            float64 m0 = 0.0f, m1 = 0.0f;

            if (ilv_fast) {
#pragma nounroll
                for (int t = 0; t < NT128; t += 2) {
                    const int c0 = t << 7, c1 = c0 + 128;
                    const int v0 = t << 1;
                    const int vu0 = NV64 + v0;

                    float64_pair_t gp0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, m, 0, 0, 0}, t0));
                    float64_pair_t gp1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, m, 0, 0, 0}, t0));
                    gp0.v1 = (gp0.v1 * xs) * pfm_rs[v0 + 0];
                    gp0.v2 = (gp0.v2 * xs) * pfm_rs[v0 + 1];
                    gp1.v1 = (gp1.v1 * xs) * pfm_rs[v0 + 2];
                    gp1.v2 = (gp1.v2 * xs) * pfm_rs[v0 + 3];
                    gp0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp0));
                    gp1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp1));
                    const float64 g0a = v_f32_min_b(gp0.v1, limit);
                    const float64 g0b = v_f32_min_b(gp0.v2, limit);
                    const float64 g1a = v_f32_min_b(gp1.v1, limit);
                    const float64 g1b = v_f32_min_b(gp1.v2, limit);

                    float64 s0a, s0b, s1a, s1b;
                    PFM_SILU4_F32(g0a, g0b, g1a, g1b, s0a, s0b, s1a, s1b);

                    float64_pair_t up0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, m, 0, 0, 0}, t1));
                    float64_pair_t up1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, m, 0, 0, 0}, t1));
                    up0.v1 = (up0.v1 * xs) * pfm_rs[vu0 + 0];
                    up0.v2 = (up0.v2 * xs) * pfm_rs[vu0 + 1];
                    up1.v1 = (up1.v1 * xs) * pfm_rs[vu0 + 2];
                    up1.v2 = (up1.v2 * xs) * pfm_rs[vu0 + 3];
                    up0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up0));
                    up1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up1));
                    const float64 h0a = s0a * v_f32_max_b(v_f32_min_b(up0.v1, limit), neg_lim);
                    const float64 h0b = s0b * v_f32_max_b(v_f32_min_b(up0.v2, limit), neg_lim);
                    const float64 h1a = s1a * v_f32_max_b(v_f32_min_b(up1.v1, limit), neg_lim);
                    const float64 h1b = s1b * v_f32_max_b(v_f32_min_b(up1.v2, limit), neg_lim);

                    pfm_h[v0 + 0] = h0a;
                    pfm_h[v0 + 1] = h0b;
                    pfm_h[v0 + 2] = h1a;
                    pfm_h[v0 + 3] = h1b;
                    m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(h0a), v_f32_abs_b(h0b)));
                    m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(h1a), v_f32_abs_b(h1b)));
                }
            } else if (has_limit) {
#pragma nounroll
                for (int t = 0; t < NT128; t += 2) {
                    const int c0 = t << 7, c1 = c0 + 128;
                    const int u0 = I + c0, u1 = I + c1;

                    const bfloat128 gb0 = v_bf16_ld_tnsr_b((int5){c0, m, 0, 0, 0}, t0);
                    const bfloat128 gb1 = v_bf16_ld_tnsr_b((int5){c1, m, 0, 0, 0}, t0);
                    const bfloat128 ub0 = v_bf16_ld_tnsr_b((int5){c0, m, 0, 0, 0}, t1);
                    const bfloat128 ub1 = v_bf16_ld_tnsr_b((int5){c1, m, 0, 0, 0}, t1);

                    const float128 gf0 = convert_bfloat128_to_float128(gb0, SW_LINEAR);
                    const float128 gf1 = convert_bfloat128_to_float128(gb1, SW_LINEAR);
                    const float128 uf0 = convert_bfloat128_to_float128(ub0, SW_LINEAR);
                    const float128 uf1 = convert_bfloat128_to_float128(ub1, SW_LINEAR);

                    const float64 r_g0a = v_f32_ld_tnsr_b((int5){c0, e, 0, 0, 0}, t3);
                    const float64 r_g0b = v_f32_ld_tnsr_b((int5){c0 + 64, e, 0, 0, 0}, t3);
                    const float64 r_g1a = v_f32_ld_tnsr_b((int5){c1, e, 0, 0, 0}, t3);
                    const float64 r_g1b = v_f32_ld_tnsr_b((int5){c1 + 64, e, 0, 0, 0}, t3);
                    const float64 r_u0a = v_f32_ld_tnsr_b((int5){u0, e, 0, 0, 0}, t3);
                    const float64 r_u0b = v_f32_ld_tnsr_b((int5){u0 + 64, e, 0, 0, 0}, t3);
                    const float64 r_u1a = v_f32_ld_tnsr_b((int5){u1, e, 0, 0, 0}, t3);
                    const float64 r_u1b = v_f32_ld_tnsr_b((int5){u1 + 64, e, 0, 0, 0}, t3);

                    const float64 g0a = v_f32_min_b(dm_bf16_round64((gf0.v1 * xs) * r_g0a), limit);
                    const float64 g0b = v_f32_min_b(dm_bf16_round64((gf0.v2 * xs) * r_g0b), limit);
                    const float64 g1a = v_f32_min_b(dm_bf16_round64((gf1.v1 * xs) * r_g1a), limit);
                    const float64 g1b = v_f32_min_b(dm_bf16_round64((gf1.v2 * xs) * r_g1b), limit);

                    const float64 up0a = v_f32_max_b(v_f32_min_b(dm_bf16_round64((uf0.v1 * xs) * r_u0a), limit), neg_lim);
                    const float64 up0b = v_f32_max_b(v_f32_min_b(dm_bf16_round64((uf0.v2 * xs) * r_u0b), limit), neg_lim);
                    const float64 up1a = v_f32_max_b(v_f32_min_b(dm_bf16_round64((uf1.v1 * xs) * r_u1a), limit), neg_lim);
                    const float64 up1b = v_f32_max_b(v_f32_min_b(dm_bf16_round64((uf1.v2 * xs) * r_u1b), limit), neg_lim);

                    float64 s0a, s0b, s1a, s1b;
                    PFM_SILU4_F32(g0a, g0b, g1a, g1b, s0a, s0b, s1a, s1b);
                    const float64 h0a = s0a * up0a, h0b = s0b * up0b;
                    const float64 h1a = s1a * up1a, h1b = s1b * up1b;

                    const int v0 = t << 1;
                    pfm_h[v0 + 0] = h0a;
                    pfm_h[v0 + 1] = h0b;
                    pfm_h[v0 + 2] = h1a;
                    pfm_h[v0 + 3] = h1b;
                    m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(h0a), v_f32_abs_b(h0b)));
                    m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(h1a), v_f32_abs_b(h1b)));
                }
            } else {
#pragma nounroll
                for (int t = 0; t < NT128; t += 2) {
                    const int c0 = t << 7, c1 = c0 + 128;
                    const int u0 = I + c0, u1 = I + c1;

                    const float128 gf0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, m, 0, 0, 0}, t0), SW_LINEAR);
                    const float128 gf1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, m, 0, 0, 0}, t0), SW_LINEAR);
                    const float128 uf0 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c0, m, 0, 0, 0}, t1), SW_LINEAR);
                    const float128 uf1 = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c1, m, 0, 0, 0}, t1), SW_LINEAR);

                    const float64 g0a = dm_bf16_round64((gf0.v1 * xs) * v_f32_ld_tnsr_b((int5){c0, e, 0, 0, 0}, t3));
                    const float64 g0b = dm_bf16_round64((gf0.v2 * xs) * v_f32_ld_tnsr_b((int5){c0 + 64, e, 0, 0, 0}, t3));
                    const float64 g1a = dm_bf16_round64((gf1.v1 * xs) * v_f32_ld_tnsr_b((int5){c1, e, 0, 0, 0}, t3));
                    const float64 g1b = dm_bf16_round64((gf1.v2 * xs) * v_f32_ld_tnsr_b((int5){c1 + 64, e, 0, 0, 0}, t3));

                    const float64 up0a = dm_bf16_round64((uf0.v1 * xs) * v_f32_ld_tnsr_b((int5){u0, e, 0, 0, 0}, t3));
                    const float64 up0b = dm_bf16_round64((uf0.v2 * xs) * v_f32_ld_tnsr_b((int5){u0 + 64, e, 0, 0, 0}, t3));
                    const float64 up1a = dm_bf16_round64((uf1.v1 * xs) * v_f32_ld_tnsr_b((int5){u1, e, 0, 0, 0}, t3));
                    const float64 up1b = dm_bf16_round64((uf1.v2 * xs) * v_f32_ld_tnsr_b((int5){u1 + 64, e, 0, 0, 0}, t3));

                    float64 s0a, s0b, s1a, s1b;
                    PFM_SILU4_F32(g0a, g0b, g1a, g1b, s0a, s0b, s1a, s1b);
                    const float64 h0a = s0a * up0a, h0b = s0b * up0b;
                    const float64 h1a = s1a * up1a, h1b = s1b * up1b;

                    const int v0 = t << 1;
                    pfm_h[v0 + 0] = h0a;
                    pfm_h[v0 + 1] = h0b;
                    pfm_h[v0 + 2] = h1a;
                    pfm_h[v0 + 3] = h1b;
                    m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(h0a), v_f32_abs_b(h0b)));
                    m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(h1a), v_f32_abs_b(h1b)));
                }
            }

            const float64 amax = dm_row_max(v_f32_max_b(m0, m1));
            const float64_pair_t sc_p = dm_linear_scale(amax, 1.0e-30f);
            const float64 scale = sc_p.v1;
            const float64 inv_scale = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, m, 0, 0, 0}, t7, scale, 0, 0);

            if (ilv_fast) {
#pragma nounroll
                for (int k = 0; k < IV; ++k) {
                    const int v0 = k << 2;
                    const minifloat256 q = dm_f32_interleaved_to_f8_256(
                        pfm_h[v0 + 0] * inv_scale,
                        pfm_h[v0 + 1] * inv_scale,
                        pfm_h[v0 + 2] * inv_scale,
                        pfm_h[v0 + 3] * inv_scale);
                    v_f8_st_tnsr((int5){k << 8, m, 0, 0, 0}, t6, q);
                }
            } else {
#pragma nounroll
                for (int k = 0; k < IV; ++k) {
                    const int v0 = k << 2;
                    float256 sc;
                    sc.v1 = pfm_h[v0 + 0] * inv_scale;
                    sc.v2 = pfm_h[v0 + 1] * inv_scale;
                    sc.v3 = pfm_h[v0 + 2] * inv_scale;
                    sc.v4 = pfm_h[v0 + 3] * inv_scale;
                    const minifloat256 q = v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP);
                    v_f8_st_tnsr((int5){k << 8, m, 0, 0, 0}, t6, q);
                }
            }
        }
    } else if (op == 3) {
        // ---- Mode 3: Legacy BF16 W2 Output DQ + Routing Weight + In-Place Scatter-Add (2x unrolled!) ----
        const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        if (e < 0) return;
        const int H = get_dim_size(t6, 0);
        const int Tp = get_dim_size(t6, 1);

        for (int m = start[1]; m < end[1]; ++m) {
            const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, t4));
            if ((unsigned int)r >= (unsigned int)Tp) continue;

            const float h_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, m, 0, 0, 0}, t1));
            const float w_bf = dm_round_bf16_scalar(s_f32_ld_g((__global__ float*)gen_addr((int5){m, 0, 0, 0, 0}, t5)));

            int c = 0;
#pragma nounroll
            for (; c + 255 < H; c += 256) {
                const bfloat128 ob0 = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0);
                const bfloat128 ob1 = v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, t0);
                const float64 rs0 = v_f32_ld_tnsr_b((int5){c, e, 0, 0, 0}, t2);
                const float64 rs1 = v_f32_ld_tnsr_b((int5){c + 64, e, 0, 0, 0}, t2);
                const float64 rs2 = v_f32_ld_tnsr_b((int5){c + 128, e, 0, 0, 0}, t2);
                const float64 rs3 = v_f32_ld_tnsr_b((int5){c + 192, e, 0, 0, 0}, t2);
                const bfloat128 ab0 = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6);
                const bfloat128 ab1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t6);

                const float128 of0 = convert_bfloat128_to_float128(ob0, SW_LINEAR);
                const float128 of1 = convert_bfloat128_to_float128(ob1, SW_LINEAR);
                float128 yf0, yf1;
                yf0.v1 = (of0.v1 * h_sc) * rs0;
                yf0.v2 = (of0.v2 * h_sc) * rs1;
                yf1.v1 = (of1.v1 * h_sc) * rs2;
                yf1.v2 = (of1.v2 * h_sc) * rs3;
                const float128 y0 = convert_bfloat128_to_float128(
                    convert_float128_to_bfloat128(yf0, SW_RHNE | SW_LINEAR), SW_LINEAR);
                const float128 y1 = convert_bfloat128_to_float128(
                    convert_float128_to_bfloat128(yf1, SW_RHNE | SW_LINEAR), SW_LINEAR);

                float128 acc0 = convert_bfloat128_to_float128(ab0, SW_LINEAR);
                float128 acc1 = convert_bfloat128_to_float128(ab1, SW_LINEAR);
                acc0.v1 = v_f32_mac_b(y0.v1, w_bf, acc0.v1);
                acc0.v2 = v_f32_mac_b(y0.v2, w_bf, acc0.v2);
                acc1.v1 = v_f32_mac_b(y1.v1, w_bf, acc1.v1);
                acc1.v2 = v_f32_mac_b(y1.v2, w_bf, acc1.v2);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t6,
                               convert_float128_to_bfloat128(acc0, SW_RHNE | SW_LINEAR));
                v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, t6,
                               convert_float128_to_bfloat128(acc1, SW_RHNE | SW_LINEAR));
            }
            for (; c < H; c += 128) {
                const float128 of = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0), SW_LINEAR);
                const float64 rs0 = v_f32_ld_tnsr_b((int5){c, e, 0, 0, 0}, t2);
                const float64 rs1 = v_f32_ld_tnsr_b((int5){c + 64, e, 0, 0, 0}, t2);
                float128 yf;
                yf.v1 = (of.v1 * h_sc) * rs0;
                yf.v2 = (of.v2 * h_sc) * rs1;
                const float128 y_bf = convert_bfloat128_to_float128(
                    convert_float128_to_bfloat128(yf, SW_RHNE | SW_LINEAR), SW_LINEAR);
                float128 acc = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6), SW_LINEAR);
                acc.v1 = v_f32_mac_b(y_bf.v1, w_bf, acc.v1);
                acc.v2 = v_f32_mac_b(y_bf.v2, w_bf, acc.v2);
                v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t6,
                               convert_float128_to_bfloat128(acc, SW_RHNE | SW_LINEAR));
            }
        }
    } else if (op == 4) {
        // ---- Mode 4: Folded DQ -> FP32 acc (m_arg&1: accum; m_arg&2: zero-shuffle interleaved SRAM acc!) ----
        // Caches w2_s_interleaved [H] ONCE in VLM pfm_rs (22x fewer HBM loads across R=512!).
        const int H = get_dim_size(t0, 0);
        const int accum = m_arg & 1;
        const int ilv = (m_arg >> 1) & 1;
        const int NV64 = H >> 6;
        const int cache_sw = (NV64 <= PFM_RS_VECS);
        if (cache_sw) {
#pragma nounroll
            for (int v = 0; v < NV64; v += 4) {
                pfm_rs[v + 0] = v_f32_ld_tnsr_b((int5){(v + 0) << 6, 0, 0, 0, 0}, t2);
                pfm_rs[v + 1] = v_f32_ld_tnsr_b((int5){(v + 1) << 6, 0, 0, 0, 0}, t2);
                pfm_rs[v + 2] = v_f32_ld_tnsr_b((int5){(v + 2) << 6, 0, 0, 0, 0}, t2);
                pfm_rs[v + 3] = v_f32_ld_tnsr_b((int5){(v + 3) << 6, 0, 0, 0, 0}, t2);
            }
        }
        if (ilv && cache_sw) {
            // Fast zero-shuffle interleaved SRAM acc path (bit-exact when paired with Mode 6 m_arg=2!)
            for (int r = start[1]; r < end[1]; ++r) {
                const float64 a_se = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t1), 0);
                int c = 0;
#pragma nounroll
                for (; c + 255 < H; c += 256) {
                    const int v = c >> 6;
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                    float64_pair_t sf0 = v_convert_bf16_to_f32_all_b(b0);
                    float64_pair_t sf1 = v_convert_bf16_to_f32_all_b(b1);
                    sf0.v1 = sf0.v1 * (pfm_rs[v + 0] * a_se);
                    sf0.v2 = sf0.v2 * (pfm_rs[v + 1] * a_se);
                    sf1.v1 = sf1.v1 * (pfm_rs[v + 2] * a_se);
                    sf1.v2 = sf1.v2 * (pfm_rs[v + 3] * a_se);
                    sf0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(sf0));
                    sf1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(sf1));
                    if (accum) {
                        const float64 p0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t3);
                        const float64 p1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t3);
                        const float64 p2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t3);
                        const float64 p3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t3);
                        v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, p0 + sf0.v1);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, p1 + sf0.v2);
                        v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, t3, p2 + sf1.v1);
                        v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, t3, p3 + sf1.v2);
                    } else {
                        v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, sf0.v1);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, sf0.v2);
                        v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, t3, sf1.v1);
                        v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, t3, sf1.v2);
                    }
                }
                for (; c < H; c += 128) {
                    const int v = c >> 6;
                    float64_pair_t sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                    sf.v1 = sf.v1 * (pfm_rs[v + 0] * a_se);
                    sf.v2 = sf.v2 * (pfm_rs[v + 1] * a_se);
                    sf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(sf));
                    if (accum) {
                        const float64 p0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t3);
                        const float64 p1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t3);
                        v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, p0 + sf.v1);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, p1 + sf.v2);
                    } else {
                        v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, sf.v1);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, sf.v2);
                    }
                }
            }
        } else {
            for (int r = start[1]; r < end[1]; ++r) {
                const float64 a_se = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t1), 0);
                int c = 0;
#pragma nounroll
                for (; c + 255 < H; c += 256) {
                    const int v = c >> 6;
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                    const float64 sw0e = cache_sw ? pfm_rs[v + 0] : v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2);
                    const float64 sw0o = cache_sw ? pfm_rs[v + 1] : v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t2);
                    const float64 sw1e = cache_sw ? pfm_rs[v + 2] : v_f32_ld_tnsr_b((int5){c + 128, 0, 0, 0, 0}, t2);
                    const float64 sw1o = cache_sw ? pfm_rs[v + 3] : v_f32_ld_tnsr_b((int5){c + 192, 0, 0, 0, 0}, t2);
                    float64_pair_t sf0 = v_convert_bf16_to_f32_all_b(b0);
                    float64_pair_t sf1 = v_convert_bf16_to_f32_all_b(b1);
                    sf0.v1 = sf0.v1 * (sw0e * a_se);
                    sf0.v2 = sf0.v2 * (sw0o * a_se);
                    sf1.v1 = sf1.v1 * (sw1e * a_se);
                    sf1.v2 = sf1.v2 * (sw1o * a_se);
                    const float128 lin0 = convert_bfloat128_to_float128(v_convert_f32_to_bf16_all_b(sf0), SW_LINEAR);
                    const float128 lin1 = convert_bfloat128_to_float128(v_convert_f32_to_bf16_all_b(sf1), SW_LINEAR);
                    if (accum) {
                        const float64 p0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t3);
                        const float64 p1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t3);
                        const float64 p2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t3);
                        const float64 p3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t3);
                        v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, p0 + lin0.v1);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, p1 + lin0.v2);
                        v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, t3, p2 + lin1.v1);
                        v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, t3, p3 + lin1.v2);
                    } else {
                        v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, lin0.v1);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, lin0.v2);
                        v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, t3, lin1.v1);
                        v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, t3, lin1.v2);
                    }
                }
                for (; c < H; c += 128) {
                    const float64 sw_e = v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2);
                    const float64 sw_o = v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t2);
                    float64_pair_t sf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0));
                    sf.v1 = sf.v1 * (sw_e * a_se);
                    sf.v2 = sf.v2 * (sw_o * a_se);
                    const float128 lin = convert_bfloat128_to_float128(v_convert_f32_to_bf16_all_b(sf), SW_LINEAR);
                    if (accum) {
                        const float64 p0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t3);
                        const float64 p1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t3);
                        v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, p0 + lin.v1);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, p1 + lin.v2);
                    } else {
                        v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t3, lin.v1);
                        v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t3, lin.v2);
                    }
                }
            }
        }
    } else if (op == 5) {
        // ---- Mode 5: W2 Output DQ + Routing Weight + FP32 In-Place Scatter-Add ----
        // m_arg&2: zero-shuffle interleaved FP32 acc (paired with Mode 6 m_arg=2)!
        // Always uses zero-shuffle paired BF16 round (v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b)).
        const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        if (e < 0) return;
        const int H = get_dim_size(t6, 0);
        const int Tp = get_dim_size(t6, 1);
        const int NV64 = H >> 6;  // 80 for H=5120
        // Fast-path for padding TPCs: skip loading & deinterleaving rs2[H] when this TPC has zero valid tokens!
        if (start[1] >= end[1] ||
            (unsigned int)s_i32_ld_g((__global__ int*)gen_addr((int5){start[1], 0, 0, 0, 0}, t4)) >= (unsigned int)Tp) {
            return;
        }
        const int ilv = (m_arg >> 1) & 1;
        const int cache_rs = (NV64 <= PFM_RS_VECS) && ((NV64 & 1) == 0);
        if (cache_rs) {
            if (ilv) {
                const uint64 lid = read_lane_id_4b_b();
                const uint64 shuf_eo_u = ((((lid & 3u) << 1) | ((lid >> 3) & 1u)) | 0x80u) * 0x01010101u;
                const uchar256 shuf_eo = *((const uchar256*)&shuf_eo_u);
                const int64 pick_hi = (int64)((lid >> 2) & 1u);
#pragma nounroll
                for (int v = 0; v < NV64; v += 2) {
                    const float64 r_lo = v_f32_ld_tnsr_b((int5){(v + 0) << 6, e, 0, 0, 0}, t2);
                    const float64 r_hi = v_f32_ld_tnsr_b((int5){(v + 1) << 6, e, 0, 0, 0}, t2);
                    const float64_pair_t rp = pfm_deinterleave_f32_128(r_lo, r_hi, shuf_eo, pick_hi);
                    pfm_rs[v + 0] = rp.v1;
                    pfm_rs[v + 1] = rp.v2;
                }
            } else {
#pragma nounroll
                for (int v = 0; v < NV64; v += 4) {
                    pfm_rs[v + 0] = v_f32_ld_tnsr_b((int5){(v + 0) << 6, e, 0, 0, 0}, t2);
                    pfm_rs[v + 1] = v_f32_ld_tnsr_b((int5){(v + 1) << 6, e, 0, 0, 0}, t2);
                    pfm_rs[v + 2] = v_f32_ld_tnsr_b((int5){(v + 2) << 6, e, 0, 0, 0}, t2);
                    pfm_rs[v + 3] = v_f32_ld_tnsr_b((int5){(v + 3) << 6, e, 0, 0, 0}, t2);
                }
            }
        }

        for (int m = start[1]; m < end[1]; ++m) {
            const int r = s_i32_ld_g((__global__ int*)gen_addr((int5){m, 0, 0, 0, 0}, t4));
            if ((unsigned int)r >= (unsigned int)Tp) continue;

            const float h_sc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, m, 0, 0, 0}, t1));
            const float w_bf = dm_round_bf16_scalar(s_f32_ld_g((__global__ float*)gen_addr((int5){m, 0, 0, 0, 0}, t5)));

            int c = 0;
            if (ilv && cache_rs && H >= 256) {
                // Zero-shuffle software-pipelined interleaved Mode 5 (0 shuffles in inner loop!)
                bfloat128 ob0 = v_bf16_ld_tnsr_b((int5){0, m, 0, 0, 0}, t0);
                bfloat128 ob1 = v_bf16_ld_tnsr_b((int5){128, m, 0, 0, 0}, t0);
                float64 a0 = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t6);
                float64 a1 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, t6);
                float64 a2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, t6);
                float64 a3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, t6);
#pragma nounroll
                for (c = 256; c + 255 < H; c += 256) {
                    const int pc = c - 256;
                    const int v = pc >> 6;
                    const bfloat128 nob0 = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0);
                    const bfloat128 nob1 = v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, t0);
                    const float64 na0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6);
                    const float64 na1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t6);
                    const float64 na2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t6);
                    const float64 na3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t6);

                    float64_pair_t y0 = v_convert_bf16_to_f32_all_b(ob0);
                    float64_pair_t y1 = v_convert_bf16_to_f32_all_b(ob1);
                    y0.v1 = (y0.v1 * h_sc) * pfm_rs[v + 0];
                    y0.v2 = (y0.v2 * h_sc) * pfm_rs[v + 1];
                    y1.v1 = (y1.v1 * h_sc) * pfm_rs[v + 2];
                    y1.v2 = (y1.v2 * h_sc) * pfm_rs[v + 3];
                    y0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y0));
                    y1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y1));

                    v_f32_st_tnsr((int5){pc, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v1, w_bf, a0));
                    v_f32_st_tnsr((int5){pc + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v2, w_bf, a1));
                    v_f32_st_tnsr((int5){pc + 128, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v1, w_bf, a2));
                    v_f32_st_tnsr((int5){pc + 192, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v2, w_bf, a3));
                    ob0 = nob0; ob1 = nob1;
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                }
                {
                    const int pc = c - 256;
                    const int v = pc >> 6;
                    float64_pair_t y0 = v_convert_bf16_to_f32_all_b(ob0);
                    float64_pair_t y1 = v_convert_bf16_to_f32_all_b(ob1);
                    y0.v1 = (y0.v1 * h_sc) * pfm_rs[v + 0];
                    y0.v2 = (y0.v2 * h_sc) * pfm_rs[v + 1];
                    y1.v1 = (y1.v1 * h_sc) * pfm_rs[v + 2];
                    y1.v2 = (y1.v2 * h_sc) * pfm_rs[v + 3];
                    y0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y0));
                    y1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y1));
                    v_f32_st_tnsr((int5){pc, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v1, w_bf, a0));
                    v_f32_st_tnsr((int5){pc + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v2, w_bf, a1));
                    v_f32_st_tnsr((int5){pc + 128, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v1, w_bf, a2));
                    v_f32_st_tnsr((int5){pc + 192, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v2, w_bf, a3));
                }
                for (; c < H; c += 128) {
                    const int v = c >> 6;
                    float64_pair_t y = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0));
                    const float64 a0_t = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6);
                    const float64 a1_t = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t6);
                    y.v1 = (y.v1 * h_sc) * pfm_rs[v + 0];
                    y.v2 = (y.v2 * h_sc) * pfm_rs[v + 1];
                    y = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y));
                    v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t6, v_f32_mac_b(y.v1, w_bf, a0_t));
                    v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y.v2, w_bf, a1_t));
                }
            } else if (cache_rs && H >= 256) {
                // Linear software-pipelined Mode 5 with zero-shuffle paired BF16 round!
                bfloat128 ob0 = v_bf16_ld_tnsr_b((int5){0, m, 0, 0, 0}, t0);
                bfloat128 ob1 = v_bf16_ld_tnsr_b((int5){128, m, 0, 0, 0}, t0);
                float64 a0 = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, t6);
                float64 a1 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, t6);
                float64 a2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, t6);
                float64 a3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, t6);
#pragma nounroll
                for (c = 256; c + 255 < H; c += 256) {
                    const int pc = c - 256;
                    const int v = pc >> 6;
                    const bfloat128 nob0 = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0);
                    const bfloat128 nob1 = v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, t0);
                    const float64 na0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6);
                    const float64 na1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t6);
                    const float64 na2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t6);
                    const float64 na3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t6);

                    const float128 of0 = convert_bfloat128_to_float128(ob0, SW_LINEAR);
                    const float128 of1 = convert_bfloat128_to_float128(ob1, SW_LINEAR);
                    float64_pair_t yf0, yf1;
                    yf0.v1 = (of0.v1 * h_sc) * pfm_rs[v + 0];
                    yf0.v2 = (of0.v2 * h_sc) * pfm_rs[v + 1];
                    yf1.v1 = (of1.v1 * h_sc) * pfm_rs[v + 2];
                    yf1.v2 = (of1.v2 * h_sc) * pfm_rs[v + 3];
                    const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf0));
                    const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf1));

                    v_f32_st_tnsr((int5){pc, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v1, w_bf, a0));
                    v_f32_st_tnsr((int5){pc + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v2, w_bf, a1));
                    v_f32_st_tnsr((int5){pc + 128, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v1, w_bf, a2));
                    v_f32_st_tnsr((int5){pc + 192, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v2, w_bf, a3));
                    ob0 = nob0; ob1 = nob1;
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3;
                }
                {
                    const int pc = c - 256;
                    const int v = pc >> 6;
                    const float128 of0 = convert_bfloat128_to_float128(ob0, SW_LINEAR);
                    const float128 of1 = convert_bfloat128_to_float128(ob1, SW_LINEAR);
                    float64_pair_t yf0, yf1;
                    yf0.v1 = (of0.v1 * h_sc) * pfm_rs[v + 0];
                    yf0.v2 = (of0.v2 * h_sc) * pfm_rs[v + 1];
                    yf1.v1 = (of1.v1 * h_sc) * pfm_rs[v + 2];
                    yf1.v2 = (of1.v2 * h_sc) * pfm_rs[v + 3];
                    const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf0));
                    const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf1));
                    v_f32_st_tnsr((int5){pc, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v1, w_bf, a0));
                    v_f32_st_tnsr((int5){pc + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v2, w_bf, a1));
                    v_f32_st_tnsr((int5){pc + 128, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v1, w_bf, a2));
                    v_f32_st_tnsr((int5){pc + 192, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v2, w_bf, a3));
                }
                for (; c < H; c += 128) {
                    const float128 of = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0), SW_LINEAR);
                    const float64 rs0 = v_f32_ld_tnsr_b((int5){c, e, 0, 0, 0}, t2);
                    const float64 rs1 = v_f32_ld_tnsr_b((int5){c + 64, e, 0, 0, 0}, t2);
                    const float64 a0_t = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6);
                    const float64 a1_t = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t6);
                    float64_pair_t yf;
                    yf.v1 = (of.v1 * h_sc) * rs0;
                    yf.v2 = (of.v2 * h_sc) * rs1;
                    const float64_pair_t y_bf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf));
                    v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t6, v_f32_mac_b(y_bf.v1, w_bf, a0_t));
                    v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y_bf.v2, w_bf, a1_t));
                }
            } else {
#pragma nounroll
                for (; c + 255 < H; c += 256) {
                    const bfloat128 ob0 = v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0);
                    const bfloat128 ob1 = v_bf16_ld_tnsr_b((int5){c + 128, m, 0, 0, 0}, t0);
                    const float64 rs0 = v_f32_ld_tnsr_b((int5){c, e, 0, 0, 0}, t2);
                    const float64 rs1 = v_f32_ld_tnsr_b((int5){c + 64, e, 0, 0, 0}, t2);
                    const float64 rs2 = v_f32_ld_tnsr_b((int5){c + 128, e, 0, 0, 0}, t2);
                    const float64 rs3 = v_f32_ld_tnsr_b((int5){c + 192, e, 0, 0, 0}, t2);
                    const float64 a0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6);
                    const float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t6);
                    const float64 a2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t6);
                    const float64 a3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t6);

                    const float128 of0 = convert_bfloat128_to_float128(ob0, SW_LINEAR);
                    const float128 of1 = convert_bfloat128_to_float128(ob1, SW_LINEAR);
                    float64_pair_t yf0, yf1;
                    yf0.v1 = (of0.v1 * h_sc) * rs0;
                    yf0.v2 = (of0.v2 * h_sc) * rs1;
                    yf1.v1 = (of1.v1 * h_sc) * rs2;
                    yf1.v2 = (of1.v2 * h_sc) * rs3;
                    const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf0));
                    const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf1));

                    v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v1, w_bf, a0));
                    v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y0.v2, w_bf, a1));
                    v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v1, w_bf, a2));
                    v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, t6, v_f32_mac_b(y1.v2, w_bf, a3));
                }
                for (; c < H; c += 128) {
                    const float128 of = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, m, 0, 0, 0}, t0), SW_LINEAR);
                    const float64 rs0 = v_f32_ld_tnsr_b((int5){c, e, 0, 0, 0}, t2);
                    const float64 rs1 = v_f32_ld_tnsr_b((int5){c + 64, e, 0, 0, 0}, t2);
                    const float64 a0 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t6);
                    const float64 a1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t6);
                    float64_pair_t yf;
                    yf.v1 = (of.v1 * h_sc) * rs0;
                    yf.v2 = (of.v2 * h_sc) * rs1;
                    const float64_pair_t y_bf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(yf));
                    v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t6, v_f32_mac_b(y_bf.v1, w_bf, a0));
                    v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t6, v_f32_mac_b(y_bf.v2, w_bf, a1));
                }
            }
        }
    } else if (op == 6) {
        // ---- Mode 6: Finalize FP32 acc [H, R_tot] -> BF16 [H, R_tot] (m_arg&2: zero-shuffle interleaved!) ----
        const int H = get_dim_size(t0, 0);
        const int ilv = (m_arg >> 1) & 1;
        if (ilv) {
            for (int r = start[1]; r < end[1]; ++r) {
                int c = 0;
#pragma nounroll
                for (; c + 255 < H; c += 256) {
                    float64_pair_t f0, f1;
                    f0.v1 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                    f0.v2 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t0);
                    f1.v1 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                    f1.v2 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t0);
                    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t1, v_convert_f32_to_bf16_all_b(f0));
                    v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, t1, v_convert_f32_to_bf16_all_b(f1));
                }
                for (; c < H; c += 128) {
                    float64_pair_t f;
                    f.v1 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                    f.v2 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t0);
                    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t1, v_convert_f32_to_bf16_all_b(f));
                }
            }
        } else {
            for (int r = start[1]; r < end[1]; ++r) {
                int c = 0;
#pragma nounroll
                for (; c + 255 < H; c += 256) {
                    float128 f0, f1;
                    f0.v1 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                    f0.v2 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t0);
                    f1.v1 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                    f1.v2 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t0);
                    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t1,
                                   convert_float128_to_bfloat128(f0, SW_RHNE | SW_LINEAR));
                    v_bf16_st_tnsr((int5){c + 128, r, 0, 0, 0}, t1,
                                   convert_float128_to_bfloat128(f1, SW_RHNE | SW_LINEAR));
                }
                for (; c < H; c += 128) {
                    float128 f;
                    f.v1 = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0);
                    f.v2 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t0);
                    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, t1,
                                   convert_float128_to_bfloat128(f, SW_RHNE | SW_LINEAR));
                }
            }
        }
    } else if (op == 7) {
        // ---- Mode 7: 4-Row Pipelined Gather Top-K BF16 KV -> FP8 Cache + Vectorized Out-Mask (0 scalar HBM stores!) ----
        const int K = get_dim_size(t1, 0);
        const int parts = (m_arg > 1) ? m_arg : 1;
        const float scale = srf_f;
        const minifloat256 z_f8 = (minifloat256)0;
        const ushort128 v_zero_bf16 = (unsigned short)0x0000u;
        const ushort128 v_ninf_bf16 = (unsigned short)0xff80u;

        for (int item = start[1]; item < end[1]; ++item) {
            const int r = (parts == 1) ? item : (item / parts);
            const int p = (parts == 1) ? 0 : (item - r * parts);
            const int k_beg = (K * p) / parts;
            const int k_end = (K * (p + 1)) / parts;
            const int batch = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t2));

            // Vectorized mask generation: 128 BF16 mask entries per vector store (eliminates all scalar s_u16_st_g!)
            if (p == 0) {
                for (int km = 0; km < K; km += 128) {
                    const int64 i0 = v_i32_ld_tnsr_b((int5){km, r, 0, 0, 0}, t1);
                    const int64 i1 = v_i32_ld_tnsr_b((int5){km + 64, r, 0, 0, 0}, t1);
                    const uint64 m0 = v_u32_sel_less_i32_b(i0, 0, (uint64)0xff80u, (uint64)0u);
                    const uint64 m1 = v_u32_sel_less_i32_b(i1, 0, (uint64)0xff80u, (uint64)0u);
                    const ushort128 mv = convert_uint128_to_ushort128((uint128){m0, m1}, SW_LINEAR);
                    v_u16_st_tnsr((int5){km, r, 0, 0, 0}, t4, mv);
                }
            }
            (void)v_zero_bf16;
            (void)v_ninf_bf16;

            int k = k_beg;
#pragma nounroll
            for (; k + 3 < k_end; k += 4) {
                const int s0 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 0, r, 0, 0, 0}, t1));
                const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 1, r, 0, 0, 0}, t1));
                const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 2, r, 0, 0, 0}, t1));
                const int s3 = s_i32_ld_g((__global__ int*)gen_addr((int5){k + 3, r, 0, 0, 0}, t1));
                if ((s0 | s1 | s2 | s3) >= 0) {
                    const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, s0, batch, 0, 0}, t0);
                    const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, s0, batch, 0, 0}, t0);
                    const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){256, s0, batch, 0, 0}, t0);
                    const bfloat128 a3 = v_bf16_ld_tnsr_b((int5){384, s0, batch, 0, 0}, t0);
                    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0, s1, batch, 0, 0}, t0);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, s1, batch, 0, 0}, t0);
                    const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){256, s1, batch, 0, 0}, t0);
                    const bfloat128 b3 = v_bf16_ld_tnsr_b((int5){384, s1, batch, 0, 0}, t0);
                    v_f8_st_tnsr((int5){0, k + 0, r, 0, 0}, t3, pfm_bf16_256_to_f8(a0, a1, scale));
                    v_f8_st_tnsr((int5){256, k + 0, r, 0, 0}, t3, pfm_bf16_256_to_f8(a2, a3, scale));

                    const bfloat128 c0 = v_bf16_ld_tnsr_b((int5){0, s2, batch, 0, 0}, t0);
                    const bfloat128 c1 = v_bf16_ld_tnsr_b((int5){128, s2, batch, 0, 0}, t0);
                    const bfloat128 c2 = v_bf16_ld_tnsr_b((int5){256, s2, batch, 0, 0}, t0);
                    const bfloat128 c3 = v_bf16_ld_tnsr_b((int5){384, s2, batch, 0, 0}, t0);
                    v_f8_st_tnsr((int5){0, k + 1, r, 0, 0}, t3, pfm_bf16_256_to_f8(b0, b1, scale));
                    v_f8_st_tnsr((int5){256, k + 1, r, 0, 0}, t3, pfm_bf16_256_to_f8(b2, b3, scale));

                    const bfloat128 d0 = v_bf16_ld_tnsr_b((int5){0, s3, batch, 0, 0}, t0);
                    const bfloat128 d1 = v_bf16_ld_tnsr_b((int5){128, s3, batch, 0, 0}, t0);
                    const bfloat128 d2 = v_bf16_ld_tnsr_b((int5){256, s3, batch, 0, 0}, t0);
                    const bfloat128 d3 = v_bf16_ld_tnsr_b((int5){384, s3, batch, 0, 0}, t0);
                    v_f8_st_tnsr((int5){0, k + 2, r, 0, 0}, t3, pfm_bf16_256_to_f8(c0, c1, scale));
                    v_f8_st_tnsr((int5){256, k + 2, r, 0, 0}, t3, pfm_bf16_256_to_f8(c2, c3, scale));

                    v_f8_st_tnsr((int5){0, k + 3, r, 0, 0}, t3, pfm_bf16_256_to_f8(d0, d1, scale));
                    v_f8_st_tnsr((int5){256, k + 3, r, 0, 0}, t3, pfm_bf16_256_to_f8(d2, d3, scale));
                } else {
                    pfm_gather_one_row_f8(t0, t3, s0, batch, k + 0, r, scale, z_f8);
                    pfm_gather_one_row_f8(t0, t3, s1, batch, k + 1, r, scale, z_f8);
                    pfm_gather_one_row_f8(t0, t3, s2, batch, k + 2, r, scale, z_f8);
                    pfm_gather_one_row_f8(t0, t3, s3, batch, k + 3, r, scale, z_f8);
                }
            }
#pragma nounroll
            for (; k < k_end; ++k) {
                const int src = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, t1));
                pfm_gather_one_row_f8(t0, t3, src, batch, k, r, scale, z_f8);
            }
        }
    } else if (op == 8) {
        // ---- Mode 8: Static-Scaled BF16 [D, Rows] -> FP8 E4M3-143 [D, Rows] (D % 256 == 0, 2x unrolled!) ----
        const int D = get_dim_size(t0, 0);
        const float scale = srf_f;
        for (int r = start[1]; r < end[1]; ++r) {
            int c = 0;
#pragma nounroll
            for (; c + 511 < D; c += 512) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c + 0, r, 0, 0, 0}, t0);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c + 256, r, 0, 0, 0}, t0);
                const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c + 384, r, 0, 0, 0}, t0);
                v_f8_st_tnsr((int5){c + 0, r, 0, 0, 0}, t1, pfm_bf16_256_to_f8(v0, v1, scale));
                v_f8_st_tnsr((int5){c + 256, r, 0, 0, 0}, t1, pfm_bf16_256_to_f8(v2, v3, scale));
            }
            for (; c < D; c += 256) {
                const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c + 0, r, 0, 0, 0}, t0);
                const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                v_f8_st_tnsr((int5){c, r, 0, 0, 0}, t1, pfm_bf16_256_to_f8(v0, v1, scale));
            }
        }
    } else if (op == 9) {
        // ---- Mode 9: F32 [D, Rows] *= srf_f (4-vec pipelined; t1 may alias t0 for in-place SRAM PV rescale!) ----
        const int D = get_dim_size(t0, 0);
        const float scale = srf_f;
        for (int r = start[1]; r < end[1]; ++r) {
            int c = 0;
#pragma nounroll
            for (; c + 255 < D; c += 256) {
                const float64 v0 = v_f32_ld_tnsr_b((int5){c + 0, r, 0, 0, 0}, t0);
                const float64 v1 = v_f32_ld_tnsr_b((int5){c + 64, r, 0, 0, 0}, t0);
                const float64 v2 = v_f32_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, t0);
                const float64 v3 = v_f32_ld_tnsr_b((int5){c + 192, r, 0, 0, 0}, t0);
                v_f32_st_tnsr((int5){c + 0, r, 0, 0, 0}, t1, v0 * scale);
                v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t1, v1 * scale);
                v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, t1, v2 * scale);
                v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, t1, v3 * scale);
            }
            for (; c < D; c += 64) {
                v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t1, v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, t0) * scale);
            }
        }
    } else if (op == 10) {
        // ---- Mode 10: Fast 24-TPC FP32 Zero (t0 = dst F32 [D, Rows], 4-vec unrolled!) ----
        const int D = get_dim_size(t0, 0);
        const float64 z = 0.0f;
        for (int r = start[1]; r < end[1]; ++r) {
            int c = 0;
#pragma nounroll
            for (; c + 255 < D; c += 256) {
                v_f32_st_tnsr((int5){c + 0, r, 0, 0, 0}, t0, z);
                v_f32_st_tnsr((int5){c + 64, r, 0, 0, 0}, t0, z);
                v_f32_st_tnsr((int5){c + 128, r, 0, 0, 0}, t0, z);
                v_f32_st_tnsr((int5){c + 192, r, 0, 0, 0}, t0, z);
            }
            for (; c < D; c += 64) {
                v_f32_st_tnsr((int5){c, r, 0, 0, 0}, t0, z);
            }
        }
    }
}
