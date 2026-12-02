// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Standalone Gaudi2 TPC-C Kernel: Zero-Hazard Ratio-2 KV Compressor (Source Layers L2, L8, L14).
//
// Drop-in replacement for `direct_kv_compress_r2` (identical 8-tensor / 3-SRF ABI, 100% LUT-free small_vlm = 0).
// Eliminates the Gaudi2 HBM STU->LDU RAW hazard in `direct_kv_compress_r2` Decode mode (where Pass 1 wrote
// kv_state/score_state in HBM and Pass 2 immediately read back the same HBM slot within the same kernel!).
//
// Execution modes via `flags`:
//   - flags == 0 (Decode, grid_decode(1u)): single-TPC race-free two-pass (READ-ONLY Pass 1 -> WRITE-ONLY Pass 2).
//   - flags == 1 (Legacy pair-parallel prefill): retained 100% untouched for backward compatibility.
//   - flags & 2  (Prefill Pass 1, 24-TPC token-parallel, grid = {1, S, 1, 1, 1}, b = 0):
//       100% READ-ONLY on kv_proj, score_proj, kv_state, score_state; writes ONLY latent_out, valid_out!
//       Every token t in [0..S) is completely independent (depends only on (t-1, t) or prior kv_state[(pos-1)%state_len]).
//       Even/padding positions (valid == 0) emit exact zero latent rows (skipped by rope_cond_scatter -> scratch_slot)
//       while keeping S.comp_lat_bf16 100% finite for idx_wk MME! -> ~48x speedup vs 1-TPC sequential!
//   - flags & 4  (Prefill Pass 2, 24-TPC tail-state scatter, grid = {1, state_len, 1, 1, 1}, b = 0):
//       Runs strictly AFTER Pass 1 via SM2 SOB (and in parallel with idx_wk MME!).
//       Binary-searches contiguous real positions [0..n_real) and scatters final min(n_real, state_len) rows
//       into kv_state/score_state in parallel across all 24 TPCs!
//   - flags & 8  (Multi-Slot Parallel Decode, up to 24-TPC slot-parallel, grid = {1, max_batch, 1, 1, 1}):
//       kv_proj/score_proj: F32 [512, R, 1]; kv_state/score_state: F32 [512, state_len, max_batch];
//       positions (t5): I32 [2, R] where [0, t] = pos (or -1 for padding), [1, t] = slot_id;
//       latent_out: BF16 [512, R, 1]; valid_out: I32 [R, 1].
//       Each TPC owns disjoint slot_ids `sid in [start[1], end[1])` -> Pass 1 (READ-ONLY on kv_state/score_state)
//       then Pass 2 (WRITE-ONLY to kv_state/score_state[:, :, sid]); sid==0 zeros padding rows -> zero races!
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 kv2s_bf_vlm[4];

static inline __attribute__((always_inline)) void pool2_norm_store_split_w(
    tensor k0_src, tensor sc0_src, int t0, int b0,
    tensor k1_src, tensor sc1_src, int t1, int b1,
    bfloat128 nw0, bfloat128 nw1, bfloat128 nw2, bfloat128 nw3,
    float eps, tensor latent_out, int out_t, int out_b) {
    float128 sq = {0};

#pragma nounroll
    for (int p = 0; p < 4; ++p) {
        const int col = p << 7;
        const int5 c0a = {col, t0, b0, 0, 0};
        const int5 c1a = {col, t1, b1, 0, 0};
        const float64 kv0a = v_f32_ld_tnsr_b(c0a, k0_src);
        const float64 kv1a = v_f32_ld_tnsr_b(c1a, k1_src);
        const float64 sc0a = v_f32_ld_tnsr_b(c0a, sc0_src);
        const float64 sc1a = v_f32_ld_tnsr_b(c1a, sc1_src);
        const float64 mx0 = v_f32_max_b(sc0a, sc1a);
        const float64 w0a = dm_exp_f32(sc0a - mx0);
        const float64 w1a = dm_exp_f32(sc1a - mx0);
        const float64 y0 = (kv0a * w0a + kv1a * w1a) * dm_rcp(w0a + w1a);

        const int5 c0b = {col + 64, t0, b0, 0, 0};
        const int5 c1b = {col + 64, t1, b1, 0, 0};
        const float64 kv0b = v_f32_ld_tnsr_b(c0b, k0_src);
        const float64 kv1b = v_f32_ld_tnsr_b(c1b, k1_src);
        const float64 sc0b = v_f32_ld_tnsr_b(c0b, sc0_src);
        const float64 sc1b = v_f32_ld_tnsr_b(c1b, sc1_src);
        const float64 mx1 = v_f32_max_b(sc0b, sc1b);
        const float64 w0b = dm_exp_f32(sc0b - mx1);
        const float64 w1b = dm_exp_f32(sc1b - mx1);
        const float64 y1 = (kv0b * w0b + kv1b * w1b) * dm_rcp(w0b + w1b);

        const bfloat128 bfv = dm_f32_pair_to_bf16_linear(y0, y1);
        kv2s_bf_vlm[p] = bfv;
        sq = v_bf16_mac_acc32_b(bfv, bfv, sq, (e_no_negation) << 1);
    }

    const float64 rrms = dm_rsqrt(dm_row_sum(sq.v1 + sq.v2) * (1.0f / 512.0f) + eps);

    {
        float64_pair_t f0 = v_convert_bf16_to_f32_all_b(kv2s_bf_vlm[0]);
        const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(nw0);
        f0.v1 = (f0.v1 * rrms) * w0.v1;
        f0.v2 = (f0.v2 * rrms) * w0.v2;
        v_bf16_st_tnsr((int5){0, out_t, out_b, 0, 0}, latent_out, v_convert_f32_to_bf16_all_b(f0));
    }
    {
        float64_pair_t f1 = v_convert_bf16_to_f32_all_b(kv2s_bf_vlm[1]);
        const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(nw1);
        f1.v1 = (f1.v1 * rrms) * w1.v1;
        f1.v2 = (f1.v2 * rrms) * w1.v2;
        v_bf16_st_tnsr((int5){128, out_t, out_b, 0, 0}, latent_out, v_convert_f32_to_bf16_all_b(f1));
    }
    {
        float64_pair_t f2 = v_convert_bf16_to_f32_all_b(kv2s_bf_vlm[2]);
        const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(nw2);
        f2.v1 = (f2.v1 * rrms) * w2.v1;
        f2.v2 = (f2.v2 * rrms) * w2.v2;
        v_bf16_st_tnsr((int5){256, out_t, out_b, 0, 0}, latent_out, v_convert_f32_to_bf16_all_b(f2));
    }
    {
        float64_pair_t f3 = v_convert_bf16_to_f32_all_b(kv2s_bf_vlm[3]);
        const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(nw3);
        f3.v1 = (f3.v1 * rrms) * w3.v1;
        f3.v2 = (f3.v2 * rrms) * w3.v2;
        v_bf16_st_tnsr((int5){384, out_t, out_b, 0, 0}, latent_out, v_convert_f32_to_bf16_all_b(f3));
    }
}

void main(tensor kv_proj, tensor score_proj, tensor kv_state, tensor score_state,
          tensor norm_w, tensor positions, tensor latent_out, tensor valid_out,
          float eps, int state_len, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(kv_proj, 1);

    if (flags & 4) {
        // ---- Mode 4 (Prefill Pass 2, 24-TPC Tail-State Scatter): WRITE-ONLY to kv_state/score_state ----
        // Binary search contiguous real prefix [0..n_real) (positions[t] >= 0 for t < n_real, -1 for t >= n_real)
        int lo = 0, hi = S;
#pragma nounroll
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const int p_mid = s_i32_ld_g((__global__ int*)gen_addr((int5){mid, 0, 0, 0, 0}, positions));
            if (p_mid >= 0) lo = mid + 1;
            else hi = mid;
        }
        const int last_real_t = lo - 1;
        if (last_real_t < 0) return;
        int t_beg = last_real_t + 1 - state_len;
        if (t_beg < 0) t_beg = 0;
        const int n_save = last_real_t + 1 - t_beg;

        for (int k = start[1]; k < end[1]; ++k) {
            if (k >= n_save) break;
            const int t = t_beg + k;
            const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, positions));
            if (pos < 0) continue;
            const int slot = pos % state_len;
#pragma nounroll
            for (int c = 0; c < 8; c += 2) {
                const int col0 = c << 6;
                const int col1 = (c + 1) << 6;
                const float64 k0 = v_f32_ld_tnsr_b((int5){col0, t, 0, 0, 0}, kv_proj);
                const float64 k1 = v_f32_ld_tnsr_b((int5){col1, t, 0, 0, 0}, kv_proj);
                const float64 s0 = v_f32_ld_tnsr_b((int5){col0, t, 0, 0, 0}, score_proj);
                const float64 s1 = v_f32_ld_tnsr_b((int5){col1, t, 0, 0, 0}, score_proj);
                v_f32_st_tnsr((int5){col0, slot, 0, 0, 0}, kv_state, k0);
                v_f32_st_tnsr((int5){col1, slot, 0, 0, 0}, kv_state, k1);
                v_f32_st_tnsr((int5){col0, slot, 0, 0, 0}, score_state, s0);
                v_f32_st_tnsr((int5){col1, slot, 0, 0, 0}, score_state, s1);
            }
        }
        return;
    }

    // Preload 512-dim norm_w once per TPC core (4 bfloat128 regs -> zero HBM reloads across tokens!)
    const bfloat128 nw0 = v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, norm_w);
    const bfloat128 nw1 = v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, norm_w);
    const bfloat128 nw2 = v_bf16_ld_tnsr_b((int5){256, 0, 0, 0, 0}, norm_w);
    const bfloat128 nw3 = v_bf16_ld_tnsr_b((int5){384, 0, 0, 0, 0}, norm_w);

    if (flags & 2) {
        // ---- Mode 2 (Prefill Pass 1, 24-TPC Token-Parallel): 100% READ-ONLY on kv_state/score_state ----
        const bfloat128 z_bf = (bfloat128)0;
        for (int t = start[1]; t < end[1]; ++t) {
            const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, positions));
            const int valid = (pos >= 0 && (((pos + 1) & 1) == 0)) ? 1 : 0;
            if (!valid) {
                // Even or padding row: skipped by rope_cond_scatter (-> scratch_slot); emit exact finite zeros!
                v_bf16_st_tnsr((int5){0, t, 0, 0, 0}, latent_out, z_bf);
                v_bf16_st_tnsr((int5){128, t, 0, 0, 0}, latent_out, z_bf);
                v_bf16_st_tnsr((int5){256, t, 0, 0, 0}, latent_out, z_bf);
                v_bf16_st_tnsr((int5){384, t, 0, 0, 0}, latent_out, z_bf);
                s_i32_st_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, valid_out), 0);
                continue;
            }
            if (t > 0 && s_i32_ld_g((__global__ int*)gen_addr((int5){t - 1, 0, 0, 0, 0}, positions)) == pos - 1) {
                pool2_norm_store_split_w(kv_proj, score_proj, t - 1, 0, kv_proj, score_proj, t, 0,
                                         nw0, nw1, nw2, nw3, eps, latent_out, t, 0);
            } else {
                const int s0 = (pos - 1) % state_len;
                pool2_norm_store_split_w(kv_state, score_state, s0, 0, kv_proj, score_proj, t, 0,
                                         nw0, nw1, nw2, nw3, eps, latent_out, t, 0);
            }
            s_i32_st_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, valid_out), 1);
        }
        return;
    }

    if (flags & 8) {
        // ---- Mode 8 (Multi-Slot Parallel Decode, up to 24-TPC slot-parallel, grid = {1, max_batch, 1, 1, 1}) ----
        // Each TPC handles disjoint slot_ids `sid in [start[1], end[1])` and writes only rows belonging to `sid`
        // (and sid == 0 zeros padding rows with pos < 0) -> zero cross-TPC races!
        const bfloat128 z_bf = (bfloat128)0;
        for (int sid = start[1]; sid < end[1]; ++sid) {
            // Pass 1 (100% READ-ONLY on kv_state/score_state[:, :, sid]):
            int prev_t = -1;
            int prev_pos = -1000000;
            int cnt_sid = 0;
#pragma nounroll
            for (int t = 0; t < S; ++t) {
                const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){0, t, 0, 0, 0}, positions));
                if (pos < 0) {
                    if (sid == 0) {
                        v_bf16_st_tnsr((int5){0, t, 0, 0, 0}, latent_out, z_bf);
                        v_bf16_st_tnsr((int5){128, t, 0, 0, 0}, latent_out, z_bf);
                        v_bf16_st_tnsr((int5){256, t, 0, 0, 0}, latent_out, z_bf);
                        v_bf16_st_tnsr((int5){384, t, 0, 0, 0}, latent_out, z_bf);
                        s_i32_st_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, valid_out), 0);
                    }
                    continue;
                }
                const int row_sid = s_i32_ld_g((__global__ int*)gen_addr((int5){1, t, 0, 0, 0}, positions));
                if (row_sid != sid) continue;
                ++cnt_sid;
                const int valid = (((pos + 1) & 1) == 0) ? 1 : 0;
                if (!valid) {
                    // Even position (0, 2, 4...): skipped by rope_cond_scatter -> emit exact finite zeros!
                    v_bf16_st_tnsr((int5){0, t, 0, 0, 0}, latent_out, z_bf);
                    v_bf16_st_tnsr((int5){128, t, 0, 0, 0}, latent_out, z_bf);
                    v_bf16_st_tnsr((int5){256, t, 0, 0, 0}, latent_out, z_bf);
                    v_bf16_st_tnsr((int5){384, t, 0, 0, 0}, latent_out, z_bf);
                    s_i32_st_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, valid_out), 0);
                } else {
                    if (prev_t >= 0 && pos == prev_pos + 1) {
                        pool2_norm_store_split_w(kv_proj, score_proj, prev_t, 0, kv_proj, score_proj, t, 0,
                                                 nw0, nw1, nw2, nw3, eps, latent_out, t, 0);
                    } else {
                        const int s0 = (pos - 1) % state_len;
                        pool2_norm_store_split_w(kv_state, score_state, s0, sid, kv_proj, score_proj, t, 0,
                                                 nw0, nw1, nw2, nw3, eps, latent_out, t, 0);
                    }
                    s_i32_st_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, valid_out), 1);
                }
                prev_t = t;
                prev_pos = pos;
            }

            // Pass 2 (WRITE-ONLY to kv_state/score_state[:, :, sid]):
            // Scatter final min(cnt_sid, state_len) real rows of THIS sid into kv_state/score_state!
            if (cnt_sid > 0) {
                const int skip = (cnt_sid > state_len) ? (cnt_sid - state_len) : 0;
                int seen = 0;
#pragma nounroll
                for (int t = 0; t < S; ++t) {
                    const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){0, t, 0, 0, 0}, positions));
                    if (pos < 0) continue;
                    const int row_sid = s_i32_ld_g((__global__ int*)gen_addr((int5){1, t, 0, 0, 0}, positions));
                    if (row_sid != sid) continue;
                    if (seen >= skip) {
                        const int slot = pos % state_len;
#pragma nounroll
                        for (int c = 0; c < 8; c += 2) {
                            const int col0 = c << 6;
                            const int col1 = (c + 1) << 6;
                            const float64 k0 = v_f32_ld_tnsr_b((int5){col0, t, 0, 0, 0}, kv_proj);
                            const float64 k1 = v_f32_ld_tnsr_b((int5){col1, t, 0, 0, 0}, kv_proj);
                            const float64 s0 = v_f32_ld_tnsr_b((int5){col0, t, 0, 0, 0}, score_proj);
                            const float64 s1 = v_f32_ld_tnsr_b((int5){col1, t, 0, 0, 0}, score_proj);
                            v_f32_st_tnsr((int5){col0, slot, sid, 0, 0}, kv_state, k0);
                            v_f32_st_tnsr((int5){col1, slot, sid, 0, 0}, kv_state, k1);
                            v_f32_st_tnsr((int5){col0, slot, sid, 0, 0}, score_state, s0);
                            v_f32_st_tnsr((int5){col1, slot, sid, 0, 0}, score_state, s1);
                        }
                    }
                    ++seen;
                }
            }
        }
        return;
    }

    const int is_prefill = flags & 1;

    if (!is_prefill) {
        for (int b = start[1]; b < end[1]; ++b) {
            // Pass 1 (READ-ONLY on kv_state/score_state): pool every token t = 0..S-1
            // Auto-detect S=6 Top-2 Root Tree (`[pos0, pos0+1, pos0+2, pos0+3, pos0+1, pos0+2]`):
            // row 4 pairs with anchor row 0; rows 4..5 write disjoint scratch slots!
            int prev_pos = -1000000;
            int last_real_t = -1;
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, b, 0, 0, 0}, positions));
            int is_tree = 0;
            if (S == 6 && pos0 >= 0) {
                const int pos3 = s_i32_ld_g((__global__ int*)gen_addr((int5){3, b, 0, 0, 0}, positions));
                const int pos4 = s_i32_ld_g((__global__ int*)gen_addr((int5){4, b, 0, 0, 0}, positions));
                if (pos4 == pos0 + 1 && pos3 > pos0) {
                    is_tree = 1;
                }
            }
#pragma nounroll
            for (int t = 0; t < S; ++t) {
                const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, b, 0, 0, 0}, positions));
                if (pos >= 0) last_real_t = t;
                if (pos <= 0) {
                    pool2_norm_store_split_w(kv_proj, score_proj, t, b, kv_proj, score_proj, t, b,
                                             nw0, nw1, nw2, nw3, eps, latent_out, t, b);
                } else if (is_tree && t == 4) {
                    pool2_norm_store_split_w(kv_proj, score_proj, 0, b, kv_proj, score_proj, t, b,
                                             nw0, nw1, nw2, nw3, eps, latent_out, t, b);
                } else if (t > 0 && pos == prev_pos + 1) {
                    pool2_norm_store_split_w(kv_proj, score_proj, t - 1, b, kv_proj, score_proj, t, b,
                                             nw0, nw1, nw2, nw3, eps, latent_out, t, b);
                } else {
                    const int s0 = (pos - 1) % state_len;
                    pool2_norm_store_split_w(kv_state, score_state, s0, b, kv_proj, score_proj, t, b,
                                             nw0, nw1, nw2, nw3, eps, latent_out, t, b);
                }
                const int valid = (pos >= 0 && (((pos + 1) & 1) == 0)) ? 1 : 0;
                s_i32_st_g((__global__ int*)gen_addr((int5){t, b, 0, 0, 0}, valid_out), valid);
                prev_pos = pos;
            }

            // Pass 2 (WRITE-ONLY to kv_state/score_state): scatter final min(real, state_len) tokens into tail ring
            int t_beg = last_real_t + 1 - state_len;
            if (t_beg < 0) t_beg = 0;
            const int half_st = state_len >> 1;
#pragma nounroll
            for (int t = t_beg; t <= last_real_t; ++t) {
                const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, b, 0, 0, 0}, positions));
                if (pos < 0) continue;
                const int slot = (is_tree && t >= 4) ? ((pos + half_st) % state_len) : (pos % state_len);
#pragma nounroll
                for (int c = 0; c < 8; ++c) {
                    const int col = c << 6;
                    v_f32_st_tnsr((int5){col, slot, b, 0, 0}, kv_state,
                                  v_f32_ld_tnsr_b((int5){col, t, b, 0, 0}, kv_proj));
                    v_f32_st_tnsr((int5){col, slot, b, 0, 0}, score_state,
                                  v_f32_ld_tnsr_b((int5){col, t, b, 0, 0}, score_proj));
                }
            }
        }
    } else {
        const int pairs_per_b = S >> 1;
        const int odd_tail = S & 1;
        for (int idx = start[1]; idx < end[1]; ++idx) {
            const int b = idx / pairs_per_b;
            const int p = idx - b * pairs_per_b;
            const int t0 = p << 1;
            const int t1 = t0 + 1;
            pool2_norm_store_split_w(kv_proj, score_proj, t0, b, kv_proj, score_proj, t1, b,
                                     nw0, nw1, nw2, nw3, eps, latent_out, p, b);

            if (odd_tail && p == 0) {
                const int tail_t = S - 1;
                const int slot = tail_t % state_len;
#pragma nounroll
                for (int c = 0; c < 8; ++c) {
                    const int col = c << 6;
                    v_f32_st_tnsr((int5){col, slot, b, 0, 0}, kv_state,
                                  v_f32_ld_tnsr_b((int5){col, tail_t, b, 0, 0}, kv_proj));
                    v_f32_st_tnsr((int5){col, slot, b, 0, 0}, score_state,
                                  v_f32_ld_tnsr_b((int5){col, tail_t, b, 0, 0}, score_proj));
                }
            }
        }
    }
}
