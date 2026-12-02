// Fused active-slot expert scale + router-weighted BF16 combine for FP4-resident MoE (replaces combine glue in routed_moe_fp4):
//   o        f32 [S, H]        (TPC dims: [H, S]) output of w2 fp4f_rgemv; slots >= used are unread
//   hs       f32 [S, 1]        (TPC dims: [1, S]) per-slot SwiGLU FP8 scale
//   rs2      f32 [E, H]        (TPC dims: [H, E]) per-expert w2 output-row scales
//   plan1    i32 [1 + 2 * S]   plan1[0] = used; plan1[1..S] = local expert; plan1[1+S..2S] = token row
//   slot_w   f32 [S]           router weight per slot
//   out      bf16 [N_rows, H]  (TPC dims: [H, N_rows]) router-weighted partial sums (zeros when used == 0)
//   c_per_pt scalar int        128-channel tiles per dim-0 index-space point (coarsened across 24 TPCs)
#pragma clang fp contract(off)

#define CB_ROW_STRIPE 24

__local__ float128 cb_acc[CB_ROW_STRIPE];

static inline float round_bf16_scalar(float x) {
    union { float f; unsigned int u; } v;
    v.f = x;
    v.u = (v.u + 0x7fffu + ((v.u >> 16) & 1u)) & 0xffff0000u;
    return v.f;
}

void main(tensor o, tensor hs, tensor rs2, tensor plan1, tensor slot_w, tensor out, int c_per_pt) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int H = get_dim_size(out, 0);
    const int N_rows = get_dim_size(out, 1);
    const int S_slots = get_dim_size(slot_w, 0);
    const int NTILES = H >> 7;
    const int t_beg = begin[0] * c_per_pt;
    int t_end = end[0] * c_per_pt;
    if (t_end > NTILES) t_end = NTILES;
    if (t_beg >= t_end) return;

    const int used = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, plan1));
    if (used <= 0) {
        const bfloat128 z_bf = 0;
        for (int t = t_beg; t < t_end; ++t) {
            const int col = t << 7;
#pragma nounroll
            for (int r = 0; r < N_rows; ++r) {
                v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out, z_bf);
            }
        }
        return;
    }

    for (int r0 = 0; r0 < N_rows; r0 += CB_ROW_STRIPE) {
        int rn = N_rows - r0;
        if (rn > CB_ROW_STRIPE) rn = CB_ROW_STRIPE;
        for (int t = t_beg; t < t_end; ++t) {
            const int col = t << 7;
            const float128 z_f = {0};
#pragma nounroll
            for (int r = 0; r < rn; ++r) {
                cb_acc[r] = z_f;
            }
#pragma nounroll
            for (int s = 0; s < used; ++s) {
                const int r = s_i32_ld_g(gen_addr((int5){1 + S_slots + s, 0, 0, 0}, plan1)) - r0;
                if ((unsigned int)r >= (unsigned int)rn) continue;
                const int e = s_i32_ld_g(gen_addr((int5){1 + s, 0, 0, 0}, plan1));
                const float h_sc = s_f32_ld_g(gen_addr((int5){0, s, 0, 0, 0}, hs));
                const float w_bf = round_bf16_scalar(s_f32_ld_g(gen_addr((int5){s, 0, 0, 0}, slot_w)));
                const float64 o0 = v_f32_ld_tnsr_b((int5){col, s, 0, 0, 0}, o);
                const float64 o1 = v_f32_ld_tnsr_b((int5){col + 64, s, 0, 0, 0}, o);
                const float64 r_s0 = v_f32_ld_tnsr_b((int5){col, e, 0, 0, 0}, rs2);
                const float64 r_s1 = v_f32_ld_tnsr_b((int5){col + 64, e, 0, 0, 0}, rs2);
                float128 yf;
                yf.v1 = (o0 * h_sc) * r_s0;
                yf.v2 = (o1 * h_sc) * r_s1;
                const bfloat128 yb = convert_float128_to_bfloat128(yf, SW_RHNE | SW_LINEAR);
                const float128 y_f32 = convert_bfloat128_to_float128(yb, SW_LINEAR);
                float128 acc = cb_acc[r];
                acc.v1 = v_f32_mac_b(y_f32.v1, w_bf, acc.v1, 0);
                acc.v2 = v_f32_mac_b(y_f32.v2, w_bf, acc.v2, 0);
                cb_acc[r] = acc;
            }
#pragma nounroll
            for (int r = 0; r < rn; ++r) {
                v_bf16_st_tnsr((int5){col, r0 + r, 0, 0, 0}, out,
                               convert_float128_to_bfloat128(cb_acc[r], SW_RHNE | SW_LINEAR));
            }
        }
    }
}
