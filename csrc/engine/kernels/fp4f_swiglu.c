// Fused active-slot SwiGLU + dynamic per-row FP8 quantization for FP4-resident MoE (replaces mid-stage glue in routed_moe_fp4):
//   g        f32 [S, 2 * I]    (TPC dims: [2 * I, S]) output of w13 fp4f_rgemv; slots >= used are unread
//   x_scale  f32 [N, 1]        (TPC dims: [1, N]) per-token input activation scale
//   rs13     f32 [E, 2 * I]    (TPC dims: [2 * I, E]) per-expert w13 output-row scales
//   plan1    i32 [1 + 2 * S]   plan1[0] = used; plan1[1..S] = local expert; plan1[1+S..2S] = token row
//   hq       u8/f8 [S, I]      (TPC dims: [I, S]) quantized E4M3FN bytes for slots 0..used-1 (I % 256 == 0, I <= 3072)
//   hs       f32 [S, 1]        (TPC dims: [1, S]) per-slot FP8 scale max(amax, 1e-30) * (1/240) for slots 0..used-1
//   n_pts    scalar int        cyclic index-space stride (min(S, 24) TPCs; 0 work when used == 0)
//   limit    scalar float      optional V4 SwiGLU clamp (> 0.0f clamps gate <= limit, |up| <= limit; <= 0.0f unclamped)
#pragma clang fp contract(off)

#ifndef SW_IV
#define SW_IV 9  // 9 for DSv4.1 I=2304 (9 * 256), 0 for dynamic I % 256 == 0 (I <= 3072)
#endif
#define SW_VLM_VECS 48  // 48 * 64 = 3072 floats (12 KiB of 16 KiB VLM)

__local__ float64 sw_h[SW_VLM_VECS];

static inline float128 sw_proj_bf16(float64 g0, float64 g1, float64 r0, float64 r1, float xs) {
    float128 p;
    p.v1 = (g0 * xs) * r0;
    p.v2 = (g1 * xs) * r1;
    const bfloat128 bf = convert_float128_to_bfloat128(p, SW_RHNE | SW_LINEAR);
    return convert_bfloat128_to_float128(bf, SW_LINEAR);
}

// 6-op LUT-free max butterfly across all 64 lanes (preserves v_sigmoid_f32's special-function LUT).
static inline float64 sw_red_max(float64 v, const uchar256 m4, const uchar256 m2, const uchar256 m1) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), v));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), v));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, m1, 0, v));
    return v;
}

// LUT-free FP32 reciprocal (~0.5 ULP across [4e-33, 1e35]) so v_sigmoid_f32 is the sole SFU LUT in this kernel.
static inline float64 sw_rcp_no_lut(float64 v) {
    float64 e = as_float64((int64)0x7ef311c3 - as_int64(v));
    e = e * (2.0f - v * e);
    e = e * (2.0f - v * e);
    e = e + e * (1.0f - v * e);
    return e;
}

void main(tensor g, tensor x_scale, tensor rs13, tensor plan1, tensor hq, tensor hs, int n_pts, float limit) {
    const int used = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, plan1));
    if (used <= 0) return;

    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    if (begin[0] >= used) return;

    const int S_slots = get_dim_size(hq, 1);
    const int sentinel = -(used | 1);
#if SW_IV > 0
    const int IV = SW_IV;
    const int I = SW_IV * 256;
#else
    const int I = get_dim_size(hq, 0);
    const int IV = I >> 8;
#endif
    const int NT128 = IV << 1;

    for (int pt = begin[0]; pt < end[0]; ++pt) {
        for (int s = pt; s < used; s += n_pts) {
            const int e = s_i32_ld_g(gen_addr((int5){1 + s, 0, 0, 0, 0}, plan1));
            const int ra = s_i32_ld_g(gen_addr((int5){1 + S_slots + s, 0, 0, 0}, plan1));
            const float xs = s_f32_ld_g(gen_addr((int5){0, ra, 0, 0, 0}, x_scale));

            float64 m0 = 0.0f, m1_acc = 0.0f;
#pragma nounroll
            for (int t = 0; t < NT128; ++t) {
                const int c = t << 7;
                const int u = I + c;
                float128 gate = sw_proj_bf16(
                    v_f32_ld_tnsr_b((int5){c, s, 0, 0, 0}, g),
                    v_f32_ld_tnsr_b((int5){c + 64, s, 0, 0, 0}, g),
                    v_f32_ld_tnsr_b((int5){c, e, 0, 0, 0}, rs13),
                    v_f32_ld_tnsr_b((int5){c + 64, e, 0, 0, 0}, rs13),
                    xs);
                float128 up = sw_proj_bf16(
                    v_f32_ld_tnsr_b((int5){u, s, 0, 0, 0}, g),
                    v_f32_ld_tnsr_b((int5){u + 64, s, 0, 0, 0}, g),
                    v_f32_ld_tnsr_b((int5){u, e, 0, 0, 0}, rs13),
                    v_f32_ld_tnsr_b((int5){u + 64, e, 0, 0, 0}, rs13),
                    xs);
                if (limit > 0.0f) {
                    const float neg_limit = -limit;
                    gate.v1 = v_f32_min_b(gate.v1, limit);
                    gate.v2 = v_f32_min_b(gate.v2, limit);
                    up.v1 = v_f32_max_b(v_f32_min_b(up.v1, limit), neg_limit);
                    up.v2 = v_f32_max_b(v_f32_min_b(up.v2, limit), neg_limit);
                }
                const float64 h0 = (gate.v1 * v_sigmoid_f32(gate.v1)) * up.v1;
                const float64 h1 = (gate.v2 * v_sigmoid_f32(gate.v2)) * up.v2;
                sw_h[t << 1] = h0;
                sw_h[(t << 1) + 1] = h1;
                m0 = v_f32_max_b(m0, v_f32_abs_b(h0));
                m1_acc = v_f32_max_b(m1_acc, v_f32_abs_b(h1));
            }

            const unsigned char zs = (unsigned char)(s == sentinel ? 0xff : 0);
            const uchar256 lane8 = ((V_LANE_ID_8 | zs) >> 2) & 7;
            const uchar256 m4 = 0x80 | (lane8 ^ 4);
            const uchar256 m2 = 0x80 | (lane8 ^ 2);
            const uchar256 m1 = 0x80 | (lane8 ^ 1);
            const float64 amax = sw_red_max(v_f32_max_b(m0, m1_acc), m4, m2, m1);
            const float64 scale = v_f32_max_b(amax, 1.0e-30f) * as_float64((int64)0x3b888889);  // fp32(1.0 / 240.0)
            v_f32_st_tnsr_partial((int5){0, s, 0, 0, 0}, hs, scale, 0, 0);
            const float64 inv_scale = sw_rcp_no_lut(scale);

#pragma nounroll
            for (int k = 0; k < IV; ++k) {
                const int v0 = k << 2;
                float256 scaled;
                scaled.v1 = sw_h[v0] * inv_scale;
                scaled.v2 = sw_h[v0 + 1] * inv_scale;
                scaled.v3 = sw_h[v0 + 2] * inv_scale;
                scaled.v4 = sw_h[v0 + 3] * inv_scale;
                const minifloat256 q = v_convert_f32_to_f8_all_b(scaled, SW_RHNE | SW_FP8_BIAS7 | SW_LINEAR);
                v_u8_st_tnsr((int5){k << 8, s, 0, 0, 0}, hq, *((const uchar256*)&q));
            }
        }
    }
}
