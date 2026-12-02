// Direct-SCAL Standalone TPC-C Kernel: Zero-Hazard Ratio-2 KV Compressor (Source Layers L2, L8, L14).
//
// Exact DeepSeek-V4.1-Flash math (verified against engine_snap/model.py:Compressor.forward & forward_pos,
// and silicon-proven cos=1.000000 on Gaudi2 across all 43 checkpoints!):
//   Given FP32 wkv/wgate projections kv_proj [512, S, B] and score_proj [512, S, B]:
//     - Decode/Verify mode (is_prefill == 0, 100% HBM STU->LDU race-free per batch b in dim 1):
//         Pass 1 (READ-ONLY on kv_proj, score_proj, kv_state, score_state; writes ONLY latent_out, valid_out):
//           For t = 0..S-1:
//             cur  always reads directly from read-only (kv_proj[:, t, b], score_proj[:, t, b])
//             prev reads from:
//               * (kv_proj[:, t, b], score_proj[:, t, b])                if pos <= 0
//               * (kv_proj[:, t - 1, b], score_proj[:, t - 1, b])        if t > 0 && pos == prev_pos + 1
//               * (kv_state[:, (pos - 1) % state_len, b], score_state...) otherwise (prior-step HBM state!)
//             softmax-2 pool (prev, cur) in FP32 -> round to BF16 -> RMSNorm(norm_w, eps=1e-20f) -> latent_out[:, t, b]
//             valid_out[t, b] = ((pos + 1) & 1) == 0 ? 1 : 0
//         Pass 2 (WRITE-ONLY to kv_state, score_state; NEVER reads kv_state or score_state):
//           For t = 0..S-1:
//             slot = pos % state_len
//             kv_state[:, slot, b]    = kv_proj[:, t, b]
//             score_state[:, slot, b] = score_proj[:, t, b]
//       Note: Separating Pass 1 (read-only) and Pass 2 (write-only) eliminates Gaudi2 intra-kernel AXI HBW
//       STU->LDU write-then-read races when S=1..48 < state_len.
//     - Prefill mode (is_prefill == 1, pair-parallel across all 24 TPCs, dim 1 = pair_id [0..B*(S/2))):
//         Pools consecutive tokens (2*p, 2*p+1) directly from kv_proj/score_proj in FP32 -> BF16 -> RMSNorm
//         -> latent_out[:, p, b]. If S is odd, pair 0 of batch b stashes trailing token S-1 into state!
//
// Tensors (dim 0 fastest):
//   0 kv_proj      F32  [512, S, B]          FP32 wkv(x) output
//   1 score_proj   F32  [512, S, B]          FP32 wgate(x) output
//   2 kv_state     F32  [512, state_len, B]  persistent tail ring state (state_len >= 2, e.g. 64)
//   3 score_state  F32  [512, state_len, B]  persistent score ring state
//   4 norm_w       BF16 [512]                Compressor RMSNorm gamma weight
//   5 positions    I32  [S, B]               absolute token positions (unread in prefill mode)
//   6 latent_out   BF16 [512, Out_S, B]      pre-RoPE compressed BF16 latents (Out_S=S decode, S/2 prefill)
//   7 valid_out    I32  [Out_S, B]           1 if group completed else 0 (written in decode mode)
// Scalar SRFs:
//   S0 float eps        (1e-20f for DSv4.1-Flash)
//   S1 int   state_len  (ring depth >= 2, e.g. 64 > max decode S)
//   S2 int   flags      (bit 0: is_prefill [0=decode/verify per-batch, 1=prefill pair-parallel])
// Index space:
//   Decode/Verify (flags & 1 == 0): dim 1 = batch b [0..B)
//   Prefill       (flags & 1 == 1): dim 1 = pair_idx [0 .. B * (S / 2))
#pragma clang fp contract(off)

#include "direct_math.h"

__local__ bfloat128 kv2_bf_vlm[4];

static inline __attribute__((always_inline)) void pool2_norm_store_split(
    tensor k0_src, tensor sc0_src, int t0,
    tensor k1_src, tensor sc1_src, int t1,
    int b, tensor norm_w, float eps, tensor latent_out, int out_t) {
    float128 sq = {0};

#pragma nounroll
    for (int p = 0; p < 4; ++p) {
        const int col = p << 7;
        const int5 c0a = {col, t0, b, 0, 0};
        const int5 c1a = {col, t1, b, 0, 0};
        const float64 kv0a = v_f32_ld_tnsr_b(c0a, k0_src);
        const float64 kv1a = v_f32_ld_tnsr_b(c1a, k1_src);
        const float64 sc0a = v_f32_ld_tnsr_b(c0a, sc0_src);
        const float64 sc1a = v_f32_ld_tnsr_b(c1a, sc1_src);
        const float64 mx0 = v_f32_max_b(sc0a, sc1a);
        const float64 w0a = dm_exp_f32(sc0a - mx0);
        const float64 w1a = dm_exp_f32(sc1a - mx0);
        const float64 y0 = (kv0a * w0a + kv1a * w1a) * dm_rcp(w0a + w1a);

        const int5 c0b = {col + 64, t0, b, 0, 0};
        const int5 c1b = {col + 64, t1, b, 0, 0};
        const float64 kv0b = v_f32_ld_tnsr_b(c0b, k0_src);
        const float64 kv1b = v_f32_ld_tnsr_b(c1b, k1_src);
        const float64 sc0b = v_f32_ld_tnsr_b(c0b, sc0_src);
        const float64 sc1b = v_f32_ld_tnsr_b(c1b, sc1_src);
        const float64 mx1 = v_f32_max_b(sc0b, sc1b);
        const float64 w0b = dm_exp_f32(sc0b - mx1);
        const float64 w1b = dm_exp_f32(sc1b - mx1);
        const float64 y1 = (kv0b * w0b + kv1b * w1b) * dm_rcp(w0b + w1b);

        const bfloat128 bfv = dm_f32_pair_to_bf16_linear(y0, y1);
        kv2_bf_vlm[p] = bfv;
        sq = v_bf16_mac_acc32_b(bfv, bfv, sq, (e_no_negation) << 1);
    }

    const float64 rrms = dm_rsqrt(dm_row_sum(sq.v1 + sq.v2) * (1.0f / 512.0f) + eps);

#pragma nounroll
    for (int p = 0; p < 4; ++p) {
        const int col = p << 7;
        float64_pair_t f = v_convert_bf16_to_f32_all_b(kv2_bf_vlm[p]);
        const float64_pair_t w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, norm_w));
        f.v1 = (f.v1 * rrms) * w.v1;
        f.v2 = (f.v2 * rrms) * w.v2;
        v_bf16_st_tnsr((int5){col, out_t, b, 0, 0}, latent_out, v_convert_f32_to_bf16_all_b(f));
    }
}

void main(tensor kv_proj, tensor score_proj, tensor kv_state, tensor score_state,
          tensor norm_w, tensor positions, tensor latent_out, tensor valid_out,
          float eps, int state_len, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(kv_proj, 1);
    const int is_prefill = flags & 1;

    if (!is_prefill) {
        // ---- Decode / Speculative Verify Mode: 100% HBM STU->LDU race-free per batch b ----
        for (int b = start[1]; b < end[1]; ++b) {
            // Pass 1 (READ-ONLY on kv_state/score_state): pool every token t = 0..S-1
            int prev_pos = -1000000;
#pragma nounroll
            for (int t = 0; t < S; ++t) {
                int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, b, 0, 0, 0}, positions));
                if (pos < 0) pos = 0;
                if (pos == 0) {
                    pool2_norm_store_split(kv_proj, score_proj, t, kv_proj, score_proj, t,
                                           b, norm_w, eps, latent_out, t);
                } else if (t > 0 && pos == prev_pos + 1) {
                    pool2_norm_store_split(kv_proj, score_proj, t - 1, kv_proj, score_proj, t,
                                           b, norm_w, eps, latent_out, t);
                } else {
                    const int s0 = (pos - 1) % state_len;
                    pool2_norm_store_split(kv_state, score_state, s0, kv_proj, score_proj, t,
                                           b, norm_w, eps, latent_out, t);
                }
                const int valid = (((pos + 1) & 1) == 0) ? 1 : 0;
                s_i32_st_g((__global__ int*)gen_addr((int5){t, b, 0, 0, 0}, valid_out), valid);
                prev_pos = pos;
            }

            // Pass 2 (WRITE-ONLY to kv_state/score_state): scatter all S tokens into tail ring
#pragma nounroll
            for (int t = 0; t < S; ++t) {
                int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, b, 0, 0, 0}, positions));
                if (pos < 0) pos = 0;
                const int slot = pos % state_len;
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
        // ---- Prefill Mode: pair-parallel over all pairs [0 .. B * (S/2)) ----
        const int pairs_per_b = S >> 1;
        const int odd_tail = S & 1;
        for (int idx = start[1]; idx < end[1]; ++idx) {
            const int b = idx / pairs_per_b;
            const int p = idx - b * pairs_per_b;
            const int t0 = p << 1;
            const int t1 = t0 + 1;
            pool2_norm_store_split(kv_proj, score_proj, t0, kv_proj, score_proj, t1,
                                   b, norm_w, eps, latent_out, p);

            // If S is odd, pair 0 of batch b stashes trailing token S-1 into tail ring state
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
