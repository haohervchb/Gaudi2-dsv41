// Direct-SCAL Standalone TPC-C Kernel: MLA / Latent-Attention Partial RoPE + KV RMSNorm + KV Cache Scatter.
//
// Exact DeepSeek-V4.1-Flash math (verified against engine_snap/model.py:apply_rotary_emb & Attention.forward_pos):
//   - Adjacent-pair complex RoPE on the LAST 64 dims (d_rope = 64, 32 pairs):
//       out[2p]   = re * cos[pos, p] - im * sin[pos, p]   (forward; negate sin when inverse_rope=1)
//       out[2p+1] = re * sin[pos, p] + im * cos[pos, p]
//     Uses v_convert_bf16_to_f32_all_b -> {even 64, odd 64} for 4-instruction ZERO-shuffle RoPE!
//   - Q path (flags & 1): rotates last 64 dims of q_in [D_q, H, R] -> q_out [D_q, H, R] (supports D_q=512 or D_q=64).
//     Optional copy of nope prefix [0..D_q-128) when out-of-place (flags & 4).
//   - KV path (flags & 2):
//       DSv4.1-Flash mode ((flags & 16) == 0, D_kv=512): RMSNorm over all D_kv=512 dims (eps=1e-20f),
//         then RoPE on last 64 dims [448..511], then scatter into kv_cache [D_kv, cap, B] at (slot, batch).
//       V3-MLA split mode ((flags & 16) != 0, D_kv=576): RMSNorm over kv_c [0..511],
//         RoPE on k_pe [512..575], scatter full 576 into kv_cache [576, cap, B] at (slot, batch).
//
// Tensors (dim 0 fastest):
//   0 q_in      BF16 [D_q, H, R]      query input in SRAM (D_q = 64 or multiple of 128, e.g. 512)
//   1 q_out     BF16 [D_q, H, R]      query output in SRAM (may alias q_in!)
//   2 kv_in     BF16 [D_kv, R]        raw KV input in SRAM (512 for DSv4.1-Flash; 576 for V3-MLA split)
//   3 kv_norm_w BF16 [512]            KV RMSNorm gamma weight
//   4 kv_cache  BF16 [D_kv, cap, B]   HBM KV cache (ring or paged/contiguous)
//   5 rope_pos  I32  [R]              per-token absolute RoPE position index
//   6 kv_slots  I32  [2, R]           [0, r] = cache slot (<0 skips scatter), [1, r] = batch idx
//   7 cos_tab   F32  [32, max_seq]    precomputed RoPE cos table
//   8 sin_tab   F32  [32, max_seq]    precomputed RoPE sin table
// Scalar SRFs:
//   S0 float eps        (1e-20f for DSv4.1-Flash)
//   S1 float inv_d_norm (1.0f / 512.0f)
//   S2 int   flags      (bit 0: do_q_rope; bit 1: do_kv_scatter; bit 2: copy_q_nope;
//                        bit 3: inverse_rope; bit 4: v3_mla_576_split)
// Index space: dim 1 = token row r [0..R) -> DirectPlan::add_tpc(isa, tensors, srfs, R, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define ROPE_WR_HI (SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline bfloat128 rope_last64_in_128(bfloat128 tile, float64 cos_hi, float64 sin_hi) {
    const float64_pair_t f = v_convert_bf16_to_f32_all_b(tile);
    float64_pair_t o;
    o.v1 = f.v1 * cos_hi - f.v2 * sin_hi;
    o.v2 = f.v1 * sin_hi + f.v2 * cos_hi;
    return v_convert_f32_to_bf16_all_b(o);
}

static inline bfloat128 rope_lo64_in_128(bfloat128 tile, float64 cos32, float64 sin32) {
    const float64_pair_t f = v_convert_bf16_to_f32_all_b(tile);
    float64_pair_t o;
    o.v1 = f.v1 * cos32 - f.v2 * sin32;
    o.v2 = f.v1 * sin32 + f.v2 * cos32;
    return v_convert_f32_to_bf16_all_b(o);
}

void main(tensor q_in, tensor q_out, tensor kv_in, tensor kv_norm_w, tensor kv_cache,
          tensor rope_pos, tensor kv_slots, tensor cos_tab, tensor sin_tab,
          float eps, float inv_d_norm, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int do_q = flags & 1;
    const int do_kv = (flags >> 1) & 1;
    const int copy_nope = (flags >> 2) & 1;
    const int inv_rope = (flags >> 3) & 1;
    const int v3_split = (flags >> 4) & 1;

    const int D_q = do_q ? get_dim_size(q_in, 0) : 0;
    const int H_q = do_q ? get_dim_size(q_in, 1) : 0;
    const int max_seq = get_dim_size(cos_tab, 1);
    const int kv_cap = do_kv ? get_dim_size(kv_cache, 1) : 0;
    const int kv_B = do_kv ? get_dim_size(kv_cache, 2) : 0;

    // Preload 512-dim kv_norm_w once per TPC core (4 bfloat128 registers = zero re-loads across tokens!)
    bfloat128 kw0 = 0, kw1 = 0, kw2 = 0, kw3 = 0;
    if (do_kv) {
        kw0 = v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kv_norm_w);
        kw1 = v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, kv_norm_w);
        kw2 = v_bf16_ld_tnsr_b((int5){256, 0, 0, 0, 0}, kv_norm_w);
        kw3 = v_bf16_ld_tnsr_b((int5){384, 0, 0, 0, 0}, kv_norm_w);
    }

    const float64 v_one = 1.0f;
    const float64 v_zero = 0.0f;

    for (int r = start[1]; r < end[1]; ++r) {
        int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, rope_pos));
        if ((unsigned int)pos >= (unsigned int)max_seq) pos = 0;
        // Load 32 cos/sin floats into lanes 0..31
        const float64 c32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, cos_tab, 31, 0, 0, v_one);
        float64 s32 = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, sin_tab, 31, 0, 0, v_zero);
        if (inv_rope) s32 = -s32;

        // Place cos/sin into lanes 32..63 (lanes 0..31 stay identity: cos=1, sin=0) in 1 instruction each!
        const float64 cos_hi = v_f32_mov_dual_group_all_b(c32, DM_ALL_MASK, 0, 1, 0, 1, ROPE_WR_HI, v_one);
        const float64 sin_hi = v_f32_mov_dual_group_all_b(s32, DM_ALL_MASK, 0, 1, 0, 1, ROPE_WR_HI, v_zero);

        // ---- Q RoPE ----
        if (do_q) {
            if (D_q == 64) {
#pragma nounroll
                for (int h = 0; h < H_q; ++h) {
                    const int5 qc = {0, h, r, 0, 0};
                    const bfloat128 b = v_bf16_ld_tnsr_partial_b(qc, q_in, 63, 0, 0, (bfloat128)0);
                    v_bf16_st_tnsr_partial(qc, q_out, rope_lo64_in_128(b, c32, s32), 63, 0);
                }
            } else {
                const int last_col = D_q - 128;
#pragma nounroll
                for (int h = 0; h < H_q; ++h) {
                    if (copy_nope) {
                        for (int c = 0; c < last_col; c += 128) {
                            const int5 nc = {c, h, r, 0, 0};
                            v_bf16_st_tnsr(nc, q_out, v_bf16_ld_tnsr_b(nc, q_in));
                        }
                    }
                    const int5 rc = {last_col, h, r, 0, 0};
                    const bfloat128 b = v_bf16_ld_tnsr_b(rc, q_in);
                    v_bf16_st_tnsr(rc, q_out, rope_last64_in_128(b, cos_hi, sin_hi));
                }
            }
        }

        // ---- KV RMSNorm (512) + RoPE (64) + HBM KV Cache Scatter ----
        if (do_kv) {
            const int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){0, r, 0, 0, 0}, kv_slots));
            if ((unsigned int)slot < (unsigned int)kv_cap) {
                const int batch = s_i32_ld_g((__global__ int*)gen_addr((int5){1, r, 0, 0, 0}, kv_slots));
                if ((unsigned int)batch < (unsigned int)kv_B) {

                const bfloat128 k0 = v_bf16_ld_tnsr_b((int5){0, r, 0, 0, 0}, kv_in);
                const bfloat128 k1 = v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, kv_in);
                const bfloat128 k2 = v_bf16_ld_tnsr_b((int5){256, r, 0, 0, 0}, kv_in);
                const bfloat128 k3 = v_bf16_ld_tnsr_b((int5){384, r, 0, 0, 0}, kv_in);

                float128 sq0 = {0}, sq1 = {0};
                sq0 = v_bf16_mac_acc32_b(k0, k0, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(k1, k1, sq1, (e_no_negation) << 1);
                sq0 = v_bf16_mac_acc32_b(k2, k2, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(k3, k3, sq1, (e_no_negation) << 1);
                const float64 rrms = dm_rsqrt(dm_row_sum((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2)) * inv_d_norm + eps);

                float64_pair_t f0 = v_convert_bf16_to_f32_all_b(k0);
                float64_pair_t f1 = v_convert_bf16_to_f32_all_b(k1);
                float64_pair_t f2 = v_convert_bf16_to_f32_all_b(k2);
                float64_pair_t f3 = v_convert_bf16_to_f32_all_b(k3);
                const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(kw0);
                const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(kw1);
                const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(kw2);
                const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(kw3);

                f0.v1 = (f0.v1 * rrms) * w0.v1; f0.v2 = (f0.v2 * rrms) * w0.v2;
                f1.v1 = (f1.v1 * rrms) * w1.v1; f1.v2 = (f1.v2 * rrms) * w1.v2;
                f2.v1 = (f2.v1 * rrms) * w2.v1; f2.v2 = (f2.v2 * rrms) * w2.v2;
                f3.v1 = (f3.v1 * rrms) * w3.v1; f3.v2 = (f3.v2 * rrms) * w3.v2;

                const bfloat128 n0 = v_convert_f32_to_bf16_all_b(f0);
                const bfloat128 n1 = v_convert_f32_to_bf16_all_b(f1);
                const bfloat128 n2 = v_convert_f32_to_bf16_all_b(f2);
                bfloat128 n3 = v_convert_f32_to_bf16_all_b(f3);

                v_bf16_st_tnsr((int5){0, slot, batch, 0, 0}, kv_cache, n0);
                v_bf16_st_tnsr((int5){128, slot, batch, 0, 0}, kv_cache, n1);
                v_bf16_st_tnsr((int5){256, slot, batch, 0, 0}, kv_cache, n2);

                if (!v3_split) {
                    // DeepSeek-V4.1-Flash: RoPE last 64 dims [448..511] of the normed 512-dim latent
                    n3 = rope_last64_in_128(n3, cos_hi, sin_hi);
                    v_bf16_st_tnsr((int5){384, slot, batch, 0, 0}, kv_cache, n3);
                } else {
                    // V3-MLA split: [0..511] = normed kv_c, [512..575] = rotated k_pe
                    v_bf16_st_tnsr((int5){384, slot, batch, 0, 0}, kv_cache, n3);
                    const bfloat128 kp = v_bf16_ld_tnsr_partial_b((int5){512, r, 0, 0, 0}, kv_in, 63, 0, 0, (bfloat128)0);
                    v_bf16_st_tnsr_partial((int5){512, slot, batch, 0, 0}, kv_cache,
                                           rope_lo64_in_128(kp, c32, s32), 63, 0);
                }
                }
            }
        }
    }
}
