// Direct-SCAL Standalone TPC-C Kernel: Layers 1 & 14 Engram Gated Residual Fusion (100% LUT-free).
//
// Exact DeepSeek-V4.1-Flash math (verified against engine_snap/model.py:Engram.forward, lines 375-394):
//   Given 4-stream residual x_res [D, 4, R] (BF16) and engram_wkv output kv_in [5*D, R] (BF16,
//   where 0..4D-1 = 4 keys [D, 4] and 4D..5D-1 = shared value [D]):
//     - Optional folded FP8 MME dequant (flags & 1): kv = bf16(kv_raw * wkv_sa[r] * wkv_sw_ilv[col])
//       using zero-shuffle [even 64, odd 64] pre-interleaved .ep4w engram_wkv.s_interleaved!
//     - Per (token r, hc stream s) independently (4*R work-items -> 24/24 TPCs at C1 R=6!):
//         weight   = q_weight[:, s] * k_weight[:, s]              (or pre-multiplied q_weight if flags & 4)
//         rstd     = rsqrt(mean(h^2) + eps) * rsqrt(mean(k^2) + eps)
//         dot      = sum_d(h * weight * k) * rstd * (1 / sqrt(D))
//         gate     = sigmoid(copysign(sqrt(max(|dot|, clamp_val)), dot))
//         if (use_token_mask && token_mask[r] == 0) gate = 0.0f
//         x_out[:, s, r] = bf16(h + gate * value)                 (safe for in-place x_out == x_res!)
//
// Zero VLM arrays, zero HW LUTs (small_vlm = 0), zero V->S transfers, zero BF16<->F32 shuffles!
//
// Tensors (dim 0 fastest):
//   0 x_res       BF16 [D, 4, R]     4-stream HC residual input (D = 5120, D % 128 == 0)
//   1 kv_in       BF16 [5*D, R]      engram_wkv MME output [key_0..3 (4*D), value (D)]
//   2 q_weight    BF16 [D, 4]        layers.{1,14}.engram.q_weight (or pre-multiplied q*k if flags & 4)
//   3 k_weight    BF16 [D, 4]        layers.{1,14}.engram.k_weight (unread if flags & 4)
//   4 wkv_sa      F32  [1, R]        engram_wkv row FP8 activation scale (unread if !(flags & 1))
//   5 wkv_sw_ilv  F32  [5*D]         pre-interleaved [even 64, odd 64] engram_wkv.s_interleaved (unread if !(flags & 1))
//   6 token_mask  I32  [R]           non-zero = active, 0 = shut gate (unread if !(flags & 2))
//   7 x_out       BF16 [D, 4, R]     updated 4-stream HC residual (may alias x_res)
// Scalar SRFs:
//   S0 float eps         (1e-20f for DSv4.1-Flash)
//   S1 float clamp_val   (1e-6f for DSv4.1-Flash)
//   S2 float inv_sqrt_d  (1 / sqrt(5120) = 0.013975424859373686f)
//   S3 int   flags       (bit 0: fold_wkv_dq; bit 1: use_token_mask; bit 2: pre_multiplied_qk_weight)
// Index space: dim 1 = item [0 .. R * 4) where r = item >> 2, s = item & 3 -> DirectPlan::add_tpc(..., R * 4, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor x_res, tensor kv_in, tensor q_weight, tensor k_weight,
          tensor wkv_sa, tensor wkv_sw_ilv, tensor token_mask, tensor x_out,
          float eps, float clamp_val, float inv_sqrt_d, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(x_res, 0);
    const float inv_d = 1.0f / (float)D;
    const int fold_dq = flags & 1;
    const int use_mask = (flags >> 1) & 1;
    const int premul_qk = (flags >> 2) & 1;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = item >> 2;
        const int s = item & 3;
        const int key_off = s * D;
        const int val_off = D << 2;

        const int active = use_mask
            ? (s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, token_mask)) != 0)
            : 1;

        if (!active) {
            // Shut gate: copy x_res -> x_out untouched
#pragma nounroll
            for (int c = 0; c < D; c += 128) {
                const int5 xc = {c, s, r, 0, 0};
                v_bf16_st_tnsr(xc, x_out, v_bf16_ld_tnsr_b(xc, x_res));
            }
            continue;
        }

        const float64 sa = fold_dq
            ? v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, wkv_sa), 0)
            : (float64)1.0f;

        // ---- Pass 1: RMS norms of h & key + weighted dot product (zero-shuffle interleaved!) ----
        float64 sh_e = 0.0f, sh_o = 0.0f;
        float64 sk_e = 0.0f, sk_o = 0.0f;
        float64 sd_e = 0.0f, sd_o = 0.0f;

#pragma nounroll
        for (int c = 0; c < D; c += 128) {
            const float64_pair_t h = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, s, r, 0, 0}, x_res));
            float64_pair_t k = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){key_off + c, r, 0, 0, 0}, kv_in));
            if (fold_dq) {
                k.v1 = (k.v1 * sa) * v_f32_ld_tnsr_b((int5){key_off + c, 0, 0, 0, 0}, wkv_sw_ilv);
                k.v2 = (k.v2 * sa) * v_f32_ld_tnsr_b((int5){key_off + c + 64, 0, 0, 0, 0}, wkv_sw_ilv);
                k = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(k));
            }

            float64_pair_t w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, s, 0, 0, 0}, q_weight));
            if (!premul_qk) {
                const float64_pair_t kw = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, s, 0, 0, 0}, k_weight));
                w.v1 = w.v1 * kw.v1;
                w.v2 = w.v2 * kw.v2;
            }

            sh_e = v_f32_mac_b(h.v1, h.v1, sh_e);
            sh_o = v_f32_mac_b(h.v2, h.v2, sh_o);
            sk_e = v_f32_mac_b(k.v1, k.v1, sk_e);
            sk_o = v_f32_mac_b(k.v2, k.v2, sk_o);
            sd_e = v_f32_mac_b(h.v1 * w.v1, k.v1, sd_e);
            sd_o = v_f32_mac_b(h.v2 * w.v2, k.v2, sd_o);
        }

        const float64 rstd_h = dm_rsqrt(dm_row_sum(sh_e + sh_o) * inv_d + eps);
        const float64 rstd_k = dm_rsqrt(dm_row_sum(sk_e + sk_o) * inv_d + eps);
        const float64 dot = dm_row_sum(sd_e + sd_o) * (rstd_h * rstd_k) * inv_sqrt_d;

        // Exact signed sqrt + sigmoid: sigmoid(copysign(sqrt(max(|dot|, clamp_val)), dot))
        const float64 adot = v_f32_max_b(v_f32_abs_b(dot), clamp_val);
        const float64 mag = adot * dm_rsqrt(adot);
        const float64 signed_sq = as_float64(as_uint64(mag) | (as_uint64(dot) & (uint64)0x80000000u));
        const float64 gate = dm_sigmoid_f32(signed_sq);

        // ---- Pass 2: x_out = bf16(x_res + gate * value) (zero-shuffle interleaved!) ----
#pragma nounroll
        for (int c = 0; c < D; c += 128) {
            const int5 xc = {c, s, r, 0, 0};
            const float64_pair_t h = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_res));
            float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){val_off + c, r, 0, 0, 0}, kv_in));
            if (fold_dq) {
                v.v1 = (v.v1 * sa) * v_f32_ld_tnsr_b((int5){val_off + c, 0, 0, 0, 0}, wkv_sw_ilv);
                v.v2 = (v.v2 * sa) * v_f32_ld_tnsr_b((int5){val_off + c + 64, 0, 0, 0, 0}, wkv_sw_ilv);
                v = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(v));
            }
            float64_pair_t out_p;
            out_p.v1 = v_f32_mac_b(v.v1, gate, h.v1);
            out_p.v2 = v_f32_mac_b(v.v2, gate, h.v2);
            v_bf16_st_tnsr(xc, x_out, v_convert_f32_to_bf16_all_b(out_p));
        }
    }
}
