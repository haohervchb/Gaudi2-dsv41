// Direct-SCAL Standalone TPC-C Kernel: Active-Slot FP4 MoE Mid-Stage Dequant + SwiGLU(+limit) + FP8 Quant.
//
// Bit-exact Direct-SCAL companion to direct_fp4_rgemv.c (port of experts_fp4/fast/kernels/fp4f_swiglu.c):
//   Bridges w13 direct_fp4_rgemv output (F32 [2*I, S_slots]) -> w2 direct_fp4_rgemv input (F8 [I, S_slots], F32 [1, S_slots])
//   for BOTH EP4 full banks (I=2304 or 2048) AND Hot-Expert TP4 slices (I=512 or 768) via dynamic I % 256 == 0 (I <= 3072)!
//
// Tensors (dim 0 fastest):
//   0 g             F32 [2*I, S_slots]    output of w13 direct_fp4_rgemv in SRAM
//   1 x_scale       F32 [1, N_rows]       per-token input FP8 activation scale
//   2 rs13          F32 [2*I, E_bank]     per-expert w13 output-row scales
//   3 plan1         I32 [1 + 2*S_slots]   plan1[0]=used, plan1[1..S]=expert, plan1[1+S..2S]=x_row
//   4 expert_table  I32 [E_max]           optional remap expert -> bank idx (unread if use_expert_table==0)
//   5 hq            F8  [I, S_slots]      quantized FP8 E4M3-143 SwiGLU output in SRAM
//   6 hs            F32 [1, S_slots]      per-slot FP8 scale in SRAM
// Scalar SRFs:
//   S0 float limit             (10.0f for DSv4.1-Flash; <= 0.0f unclamped)
//   S1 int   flags             (bit 0: use_pow2 [0=amax/240 exact fp4f_swiglu, 1=pow2_scale];
//                               bit 1: use_expert_table)
// Index space: dim 1 = active slot s [0..S_slots) -> DirectPlan::add_tpc(isa, tensors, srfs, S_slots, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

#define FP4_SW_VLM_VECS 48  // 48 * 64 = 3072 floats = 12 KiB VLM (covers I <= 3072: 512, 768, 2048, 2304!)

__local__ float64 fp4_sw_h[FP4_SW_VLM_VECS];

void main(tensor g, tensor x_scale, tensor rs13, tensor plan1, tensor expert_table,
          tensor hq, tensor hs, float limit, int flags) {
    const int used = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, plan1));
    if (used <= 0) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int s0 = start[1];
    int s1 = end[1];
    if (s0 >= used) return;
    if (s1 > used) s1 = used;

    const int I = get_dim_size(hq, 0);
    const int S_slots = get_dim_size(hq, 1);
    const int IV = I >> 8;       // 2 for I=512, 3 for I=768, 8 for I=2048, 9 for I=2304
    const int NT128 = IV << 1;
    const int use_pow2 = flags & 1;
    const int use_etab = (flags >> 1) & 1;
    const int has_limit = (limit > 0.0f);
    const float neg_lim = -limit;

    for (int s = s0; s < s1; ++s) {
        const int e_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, plan1));
        const int e = use_etab
                          ? s_i32_ld_g((__global__ int*)gen_addr((int5){e_raw, 0, 0, 0, 0}, expert_table))
                          : e_raw;
        if (e < 0) continue;

        const int ra = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_slots + s, 0, 0, 0, 0}, plan1));
        const float64 xs = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, ra, 0, 0, 0}, x_scale), 0);

        float64 m0 = 0.0f, m1 = 0.0f;
#pragma nounroll
        for (int t = 0; t < NT128; t += 2) {
            const int c0 = t << 7, c1 = c0 + 128;
            const int u0 = I + c0, u1 = I + c1;

            float64_pair_t gp0, gp1, up0, up1;
            gp0.v1 = (v_f32_ld_tnsr_b((int5){c0, s, 0, 0, 0}, g) * xs) *
                     v_f32_ld_tnsr_b((int5){c0, e, 0, 0, 0}, rs13);
            gp0.v2 = (v_f32_ld_tnsr_b((int5){c0 + 64, s, 0, 0, 0}, g) * xs) *
                     v_f32_ld_tnsr_b((int5){c0 + 64, e, 0, 0, 0}, rs13);
            gp1.v1 = (v_f32_ld_tnsr_b((int5){c1, s, 0, 0, 0}, g) * xs) *
                     v_f32_ld_tnsr_b((int5){c1, e, 0, 0, 0}, rs13);
            gp1.v2 = (v_f32_ld_tnsr_b((int5){c1 + 64, s, 0, 0, 0}, g) * xs) *
                     v_f32_ld_tnsr_b((int5){c1 + 64, e, 0, 0, 0}, rs13);
            gp0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp0));
            gp1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(gp1));

            up0.v1 = (v_f32_ld_tnsr_b((int5){u0, s, 0, 0, 0}, g) * xs) *
                     v_f32_ld_tnsr_b((int5){u0, e, 0, 0, 0}, rs13);
            up0.v2 = (v_f32_ld_tnsr_b((int5){u0 + 64, s, 0, 0, 0}, g) * xs) *
                     v_f32_ld_tnsr_b((int5){u0 + 64, e, 0, 0, 0}, rs13);
            up1.v1 = (v_f32_ld_tnsr_b((int5){u1, s, 0, 0, 0}, g) * xs) *
                     v_f32_ld_tnsr_b((int5){u1, e, 0, 0, 0}, rs13);
            up1.v2 = (v_f32_ld_tnsr_b((int5){u1 + 64, s, 0, 0, 0}, g) * xs) *
                     v_f32_ld_tnsr_b((int5){u1 + 64, e, 0, 0, 0}, rs13);
            up0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up0));
            up1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(up1));

            float64 g0a = gp0.v1, g0b = gp0.v2, g1a = gp1.v1, g1b = gp1.v2;
            float64 up0a = up0.v1, up0b = up0.v2, up1a = up1.v1, up1b = up1.v2;

            if (has_limit) {
                g0a = v_f32_min_b(g0a, limit); g0b = v_f32_min_b(g0b, limit);
                g1a = v_f32_min_b(g1a, limit); g1b = v_f32_min_b(g1b, limit);
                up0a = v_f32_max_b(v_f32_min_b(up0a, limit), neg_lim);
                up0b = v_f32_max_b(v_f32_min_b(up0b, limit), neg_lim);
                up1a = v_f32_max_b(v_f32_min_b(up1a, limit), neg_lim);
                up1b = v_f32_max_b(v_f32_min_b(up1b, limit), neg_lim);
            }

            float64 s0a, s0b, s1a, s1b;
            DM_SILU4_F32(g0a, g0b, g1a, g1b, s0a, s0b, s1a, s1b);
            const float64 h0a = s0a * up0a, h0b = s0b * up0b;
            const float64 h1a = s1a * up1a, h1b = s1b * up1b;

            const int v0 = t << 1;
            fp4_sw_h[v0 + 0] = h0a;
            fp4_sw_h[v0 + 1] = h0b;
            fp4_sw_h[v0 + 2] = h1a;
            fp4_sw_h[v0 + 3] = h1b;
            m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(h0a), v_f32_abs_b(h0b)));
            m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(h1a), v_f32_abs_b(h1b)));
        }

        const float64 amax = dm_row_max(v_f32_max_b(m0, m1));
        const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-30f);
        const float64 scale = sc_p.v1;
        const float64 inv_scale = sc_p.v2;
        v_f32_st_tnsr_partial((int5){0, s, 0, 0, 0}, hs, scale, 0, 0);

#pragma nounroll
        for (int k = 0; k < IV; ++k) {
            const int v0 = k << 2;
            float256 sc;
            sc.v1 = fp4_sw_h[v0 + 0] * inv_scale;
            sc.v2 = fp4_sw_h[v0 + 1] * inv_scale;
            sc.v3 = fp4_sw_h[v0 + 2] * inv_scale;
            sc.v4 = fp4_sw_h[v0 + 3] * inv_scale;
            const minifloat256 q = v_convert_f32_to_f8_all_b(sc, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR | SW_CLIP_FP);
            v_f8_st_tnsr((int5){k << 8, s, 0, 0, 0}, hq, q);
        }
    }
}
