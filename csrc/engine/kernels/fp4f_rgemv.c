// In-register fused FP4->FP8 routed GEMV (experts_fp4/fast/layout.py + exact_moe/kernels/rgemv_f8.c):
// Unpacks checkpoint E2M1 nibbles + permuted ue8m0 scales + folded row scale rs directly inside TPC VRF registers and
// immediately accumulates FP8 x FP8 -> FP32 MACs (v_f8_mac_acc32_b), eliminating the 1,620 MiB HBM workspace roundtrip.
//
//   packed u8  [E, R, KB]                  checkpoint E2M1 bytes (KB = K / 2)
//   stream u8  [E, R/32, S_st, NV/S_st*256] permuted ue8m0 scales (NV = K / 256)
//   rs     f32 [E, R]                      fold_device row scales 2^s (used for rvec exponent bias; s13/s2 still applied to y)
//   lut    u32 [256]                       layout.lut(): packed byte -> (L lo, L hi, M01 lo, M01 hi)
//   x      f8  [R_x, K]                    activation rows (E4M3FN codes)
//   plan   i32 [1 + 2 * S_slots]           plan[0] = used; plan[1..S] = local expert; plan[1+S..2S] = x row (sorted by expert)
//   y      f32 [S_slots, R]                y[s, r] = sum_k w_fp8[e(s), r, k] * x[row(s), k]; slots >= used are not written
//   p_per_pt   scalar int                  32-row blocks P per dim-0 index-space point (coarsened across 24 Gaudi2 TPCs)
#pragma clang fp contract(off)

#ifndef RG_KV
#define RG_KV 20  // 20 for w13 (K=5120), 9 for w2 (K=2304), 0 for runtime KV <= 20
#endif
#define RG_VLM_KV 20

#define FX_ALL 0xffffffff
#define UNPK8 (SW_UNPACK | SW_UNPCK_8_TO_16)

__local__ minifloat256 rg_x0[RG_VLM_KV];
__local__ minifloat256 rg_x1[RG_VLM_KV];
__local__ uchar256 rg_st[RG_VLM_KV];

// Exact butterfly tree of v_f32_reduce_add((a.v1 + a.v2) + (a.v3 + a.v4)), without hoisting 3 LUT vectors across the inner loop.
static inline float64 rg_red(const float256 a, const uchar256 m4, const uchar256 m2, const uchar256 m1) {
    float64 v = (a.v1 + a.v2) + (a.v3 + a.v4);
    v += v_f32_mov_dual_group_all_b(v, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), v);
    v += v_f32_mov_dual_group_all_b(v, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), v);
    v += v_f32_mov_group_b(v, FX_ALL, 63, v);
    v += v_f32_shuffle_b(v, m4, 0, v);
    v += v_f32_shuffle_b(v, m2, 0, v);
    v += v_f32_shuffle_b(v, m1, 0, v);
    return v;
}

#define MAC1(W, XA, A) A = v_f8_mac_acc32_b(*((const minifloat256*)&(W)), XA, A, SW_FP8_BIAS7)
#define MAC2(W, XA, XB, A, B) {                                                                                       \
    const minifloat256 wf = *((const minifloat256*)&(W));                                                             \
    A = v_f8_mac_acc32_b(wf, XA, A, SW_FP8_BIAS7);                                                                    \
    B = v_f8_mac_acc32_b(wf, XB, B, SW_FP8_BIAS7); }
#define MAC4_STEP(W, KK, XCA, XDA, A0, A1, A2, A3) {                                                                  \
    const minifloat256 wf = *((const minifloat256*)&(W));                                                             \
    const minifloat256 xa = rg_x0[KK];                                                                                \
    const minifloat256 xb = rg_x1[KK];                                                                                \
    A0 = v_f8_mac_acc32_b(wf, xa, A0, SW_FP8_BIAS7);                                                                  \
    A1 = v_f8_mac_acc32_b(wf, xb, A1, SW_FP8_BIAS7);                                                                  \
    const minifloat256 xc = v_f8_ld_tnsr_b(XCA, x); XCA[0] += 256;                                                    \
    const minifloat256 xd = v_f8_ld_tnsr_b(XDA, x); XDA[0] += 256;                                                    \
    A2 = v_f8_mac_acc32_b(wf, xc, A2, SW_FP8_BIAS7);                                                                  \
    A3 = v_f8_mac_acc32_b(wf, xd, A3, SW_FP8_BIAS7); }

void main(tensor packed, tensor stream, tensor rs, tensor lut, tensor x, tensor plan, tensor y, int p_per_pt) {
    const int used = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, plan));
    if (used <= 0) return;

    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int NPTS = get_dim_size(packed, 1) >> 5;
    const int P_beg = begin[0] * p_per_pt;
    int P_end = end[0] * p_per_pt;
    if (P_end > NPTS) P_end = NPTS;
    if (P_beg >= P_end) return;

    set_lut_256(lut);
    const int S_slots = get_dim_size(y, 1);
    const int NVS = get_dim_size(stream, 0) >> 8;
#if RG_KV > 0
    const int KV = RG_KV;
#else
    const int KV = get_dim_size(packed, 0) >> 7;
#endif
    const int sentinel = -(used | 1);  // always < 0 since used > 0, opaque to LICM so setup vectors stay scoped

    int s = 0;
    int e = s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, plan));
#ifndef RG_MAX_CNT
#define RG_MAX_CNT 2
#endif
    while (s < used) {
        int cnt = 1;
#pragma nounroll
        while (cnt < RG_MAX_CNT && (s + cnt) < used && s_i32_ld_g(gen_addr((int5){1 + s + cnt, 0, 0, 0, 0}, plan)) == e) {
            ++cnt;
        }
        const int ra = s_i32_ld_g(gen_addr((int5){1 + S_slots + s, 0, 0, 0, 0}, plan));
        {
            int5 x_at = {0, ra, 0, 0, 0};
#pragma nounroll
            for (int k = 0; k < KV; ++k) {
                rg_x0[k] = v_f8_ld_tnsr_b(x_at, x);
                x_at[0] += 256;
            }
        }
        if (cnt >= 2) {
            const int rb = s_i32_ld_g(gen_addr((int5){2 + S_slots + s, 0, 0, 0, 0}, plan));
            int5 x_at = {0, rb, 0, 0, 0};
#pragma nounroll
            for (int k = 0; k < KV; ++k) {
                rg_x1[k] = v_f8_ld_tnsr_b(x_at, x);
                x_at[0] += 256;
            }
        }
        const int rc = (cnt >= 3) ? s_i32_ld_g(gen_addr((int5){3 + S_slots + s, 0, 0, 0, 0}, plan)) : 0;
        const int rd = (cnt == 4) ? s_i32_ld_g(gen_addr((int5){4 + S_slots + s, 0, 0, 0, 0}, plan)) : rc;

        for (int P = P_beg; P < P_end; ++P) {
            const int row0 = P << 5;
            {
                const unsigned char zp = (unsigned char)(P == sentinel ? 0xff : 0);
                const uchar256 p63 = (V_LANE_ID_8 & 63) | zp;
                const uchar256 e4 = (p63 & 14) << 1, p16 = p63 & 16;
                const uint64 rx = v_u32_ld_tnsr_b((int5){row0, e, 0, 0, 0}, rs);
                const uint64 tm = (uint64)48 - ((rx >> 20) & 0x7f8);
                const uchar256 tb = *((const uchar256*)&tm);
                const uchar256 ta = v_u8_mov_dual_group_all_b(tb, FX_ALL, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), tb);
                const uchar256 tc2 = v_u8_mov_dual_group_all_b(tb, FX_ALL, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), tb);
                const uchar256 x0 = v_u8_shuffle_b(ta, 0x80 | e4, 0, ta), y0 = v_u8_shuffle_b(ta, 0xa0 | e4, 0, ta);
                const uchar256 x1 = v_u8_shuffle_b(tc2, 0x80 | e4, 0, tc2), y1 = v_u8_shuffle_b(tc2, 0xa0 | e4, 0, tc2);
                const uchar256 r0 = v_u8_sel_eq_u8_b(p16, 0, x0, y0, 0, x0), r1 = v_u8_sel_eq_u8_b(p16, 0, x1, y1, 0, x1);
                const uchar256 rvec = v_u8_sel_less_u8_b(p63, 32, r0, r1, 0, r0);
                int5 st_at = {0, 0, P, e, 0};
                int vo = 0;
#pragma nounroll
                for (int k = 0; k < KV; ++k) {
                    rg_st[k] = (v_u8_ld_tnsr_b(st_at, stream) << 3) + rvec;
                    if (++vo == NVS) {
                        vo = 0;
                        st_at[0] = 0;
                        st_at[1] += 1;
                    } else {
                        st_at[0] += 256;
                    }
                }
            }

#pragma nounroll
            for (int hf = 0; hf < 2; ++hf) {
                if (hf == 1) {
                    const unsigned char zh = (unsigned char)(hf == sentinel ? 0xff : 0);
                    const uchar256 ext2 = 0xa0 | ((V_LANE_ID_8 & 31) | zh);
#pragma nounroll
                    for (int k = 0; k < KV; ++k) {
                        const uchar256 s0 = rg_st[k];
                        rg_st[k] = v_u8_shuffle_b(s0, ext2, 0, s0);
                    }
                }
                const int row_h = row0 + (hf << 4);
                if (cnt >= 3) {
#pragma nounroll
                    for (int q = 0; q < 16; ++q) {
                        const unsigned char zq = (unsigned char)(q == sentinel ? 0xff : 0);
                        const uchar256 h = ((V_LANE_ID_8 | zq) >> 5) & 1;
                        const int n = row_h + q;
                        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                        const uchar256 ca = (uchar256)(0x80 + (q << 1)) | h;
                        const char256 z0 = 0;
                        uchar256 tg0 = 0, tg1 = 0, tg2 = 0, tg3 = 0;
                        ushort128 ti0 = 0, ti1 = 0, ti2 = 0, ti3 = 0;
                        ushort128 tq0 = 0, tq1 = 0, tq2 = 0, tq3 = 0;
                        int5 ld = {0, n, e, 0, 0};
                        int5 xca = {0, rc, 0, 0, 0};
                        int5 xda = {0, rd, 0, 0, 0};
                        int k = 0;
#pragma nounroll
                        for (; k + 3 < KV; k += 4) {
                            const uchar256 st0 = rg_st[k], st1 = rg_st[k + 1], st2 = rg_st[k + 2], st3 = rg_st[k + 3];
                            const ushort128 idx0 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti0); ld[0] += 128;
                            const ushort128 idx1 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti1); ld[0] += 128;
                            const ushort128 idx2 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti2); ld[0] += 128;
                            const ushort128 idx3 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti3); ld[0] += 128;

                            const uchar256 g0 = v_u8_shuffle_b(st0, ca, 0, tg0);
                            const uchar256 g1 = v_u8_shuffle_b(st1, ca, 0, tg1);
                            const uchar256 g2 = v_u8_shuffle_b(st2, ca, 0, tg2);
                            const uchar256 g3 = v_u8_shuffle_b(st3, ca, 0, tg3);
                            const ushort256 lm0 = v_u16_lookup_2c(idx0, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx0, tq0});
                            const ushort256 lm1 = v_u16_lookup_2c(idx1, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx1, tq1});
                            const ushort256 lm2 = v_u16_lookup_2c(idx2, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx2, tq2});
                            const ushort256 lm3 = v_u16_lookup_2c(idx3, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx3, tq3});
                            const uchar256 o0 = v_u8_msac_b(*((const uchar256*)&lm0.v2), g0, z0, 0, SW_NO_SAT, *((const uchar256*)&lm0.v1));
                            const uchar256 o1 = v_u8_msac_b(*((const uchar256*)&lm1.v2), g1, z0, 0, SW_NO_SAT, *((const uchar256*)&lm1.v1));
                            const uchar256 o2 = v_u8_msac_b(*((const uchar256*)&lm2.v2), g2, z0, 0, SW_NO_SAT, *((const uchar256*)&lm2.v1));
                            const uchar256 o3 = v_u8_msac_b(*((const uchar256*)&lm3.v2), g3, z0, 0, SW_NO_SAT, *((const uchar256*)&lm3.v1));
                            tg0 = g0; tg1 = g1; tg2 = g2; tg3 = g3;
                            tq0 = lm0.v2; tq1 = lm1.v2; tq2 = lm2.v2; tq3 = lm3.v2;
                            ti0 = *((const ushort128*)&o0); ti1 = *((const ushort128*)&o1);
                            ti2 = *((const ushort128*)&o2); ti3 = *((const ushort128*)&o3);
                            MAC4_STEP(o0, k,     xca, xda, a0, a1, a2, a3)
                            MAC4_STEP(o1, k + 1, xca, xda, a0, a1, a2, a3)
                            MAC4_STEP(o2, k + 2, xca, xda, a0, a1, a2, a3)
                            MAC4_STEP(o3, k + 3, xca, xda, a0, a1, a2, a3)
                        }
#pragma nounroll
                        for (; k < KV; ++k) {
                            const uchar256 st0 = rg_st[k];
                            const ushort128 idx0 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti0); ld[0] += 128;
                            const uchar256 g0 = v_u8_shuffle_b(st0, ca, 0, tg0);
                            const ushort256 lm0 = v_u16_lookup_2c(idx0, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx0, tq0});
                            const uchar256 o0 = v_u8_msac_b(*((const uchar256*)&lm0.v2), g0, z0, 0, SW_NO_SAT, *((const uchar256*)&lm0.v1));
                            tg0 = g0; tq0 = lm0.v2; ti0 = *((const ushort128*)&o0);
                            MAC4_STEP(o0, k, xca, xda, a0, a1, a2, a3)
                        }
                        const unsigned char zr = (unsigned char)((q + 1) == sentinel ? 0xff : 0);
                        const uchar256 lid = ((V_LANE_ID_8 >> 2) & 7) | zr;
                        const uchar256 m4 = (lid ^ 4) | 0x80, m2 = (lid ^ 2) | 0x80, m1 = (lid ^ 1) | 0x80;
                        v_f32_st_tnsr_partial((int5){n, s, 0, 0, 0}, y, rg_red(a0, m4, m2, m1), 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 1, 0, 0, 0}, y, rg_red(a1, m4, m2, m1), 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 2, 0, 0, 0}, y, rg_red(a2, m4, m2, m1), 0, 0);
                        if (cnt == 4) {
                            v_f32_st_tnsr_partial((int5){n, s + 3, 0, 0, 0}, y, rg_red(a3, m4, m2, m1), 0, 0);
                        }
                    }
                } else if (cnt == 2) {
#pragma nounroll
                    for (int q = 0; q < 8; ++q) {
                        const unsigned char zq = (unsigned char)(q == sentinel ? 0xff : 0);
                        const uchar256 h = ((V_LANE_ID_8 | zq) >> 5) & 1;
                        const int n = row_h + (q << 1);
                        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                        const uchar256 ca = (uchar256)(0x80 + (q << 2)) | h;
                        const uchar256 cb = (uchar256)(0x82 + (q << 2)) | h;
                        const char256 z0 = 0;
                        uchar256 tg0 = 0, tg1 = 0, tg2 = 0, tg3 = 0;
                        ushort128 ti0 = 0, ti1 = 0, ti2 = 0, ti3 = 0;
                        ushort128 tq0 = 0, tq1 = 0, tq2 = 0, tq3 = 0;
                        int5 ld = {0, n, e, 0, 0};
                        int k = 0;
#pragma nounroll
                        for (; k + 1 < KV; k += 2) {
                            const uchar256 st0 = rg_st[k], st1 = rg_st[k + 1];
                            const ushort128 idx0 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti0); ld[1] += 1;
                            const ushort128 idx1 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti1); ld[0] += 128; ld[1] -= 1;
                            const ushort128 idx2 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti2); ld[1] += 1;
                            const ushort128 idx3 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti3); ld[0] += 128; ld[1] -= 1;

                            const uchar256 g0 = v_u8_shuffle_b(st0, ca, 0, tg0);
                            const uchar256 g1 = v_u8_shuffle_b(st0, cb, 0, tg1);
                            const uchar256 g2 = v_u8_shuffle_b(st1, ca, 0, tg2);
                            const uchar256 g3 = v_u8_shuffle_b(st1, cb, 0, tg3);
                            const ushort256 lm0 = v_u16_lookup_2c(idx0, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx0, tq0});
                            const ushort256 lm1 = v_u16_lookup_2c(idx1, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx1, tq1});
                            const ushort256 lm2 = v_u16_lookup_2c(idx2, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx2, tq2});
                            const ushort256 lm3 = v_u16_lookup_2c(idx3, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx3, tq3});
                            const minifloat256 xa0 = rg_x0[k], xb0 = rg_x1[k];
                            const minifloat256 xa1 = rg_x0[k + 1], xb1 = rg_x1[k + 1];
                            const uchar256 o0 = v_u8_msac_b(*((const uchar256*)&lm0.v2), g0, z0, 0, SW_NO_SAT, *((const uchar256*)&lm0.v1));
                            const uchar256 o1 = v_u8_msac_b(*((const uchar256*)&lm1.v2), g1, z0, 0, SW_NO_SAT, *((const uchar256*)&lm1.v1));
                            const uchar256 o2 = v_u8_msac_b(*((const uchar256*)&lm2.v2), g2, z0, 0, SW_NO_SAT, *((const uchar256*)&lm2.v1));
                            const uchar256 o3 = v_u8_msac_b(*((const uchar256*)&lm3.v2), g3, z0, 0, SW_NO_SAT, *((const uchar256*)&lm3.v1));
                            tg0 = g0; tg1 = g1; tg2 = g2; tg3 = g3;
                            tq0 = lm0.v2; tq1 = lm1.v2; tq2 = lm2.v2; tq3 = lm3.v2;
                            ti0 = *((const ushort128*)&o0); ti1 = *((const ushort128*)&o1);
                            ti2 = *((const ushort128*)&o2); ti3 = *((const ushort128*)&o3);
                            MAC2(o0, xa0, xb0, a0, a2)
                            MAC2(o1, xa0, xb0, a1, a3)
                            MAC2(o2, xa1, xb1, a0, a2)
                            MAC2(o3, xa1, xb1, a1, a3)
                        }
                        if (k < KV) {
                            const uchar256 st0 = rg_st[k];
                            const ushort128 idx0 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti0); ld[1] += 1;
                            const ushort128 idx1 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti1);
                            const uchar256 g0 = v_u8_shuffle_b(st0, ca, 0, tg0);
                            const uchar256 g1 = v_u8_shuffle_b(st0, cb, 0, tg1);
                            const ushort256 lm0 = v_u16_lookup_2c(idx0, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx0, tq0});
                            const ushort256 lm1 = v_u16_lookup_2c(idx1, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx1, tq1});
                            const minifloat256 xa0 = rg_x0[k], xb0 = rg_x1[k];
                            const uchar256 o0 = v_u8_msac_b(*((const uchar256*)&lm0.v2), g0, z0, 0, SW_NO_SAT, *((const uchar256*)&lm0.v1));
                            const uchar256 o1 = v_u8_msac_b(*((const uchar256*)&lm1.v2), g1, z0, 0, SW_NO_SAT, *((const uchar256*)&lm1.v1));
                            MAC2(o0, xa0, xb0, a0, a2)
                            MAC2(o1, xa0, xb0, a1, a3)
                        }
                        const unsigned char zr = (unsigned char)((q + 1) == sentinel ? 0xff : 0);
                        const uchar256 lid = ((V_LANE_ID_8 >> 2) & 7) | zr;
                        const uchar256 m4 = (lid ^ 4) | 0x80, m2 = (lid ^ 2) | 0x80, m1 = (lid ^ 1) | 0x80;
                        v_f32_st_tnsr_partial((int5){n, s, 0, 0, 0}, y, rg_red(a0, m4, m2, m1), 0, 0);
                        v_f32_st_tnsr_partial((int5){n + 1, s, 0, 0, 0}, y, rg_red(a1, m4, m2, m1), 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 1, 0, 0, 0}, y, rg_red(a2, m4, m2, m1), 0, 0);
                        v_f32_st_tnsr_partial((int5){n + 1, s + 1, 0, 0, 0}, y, rg_red(a3, m4, m2, m1), 0, 0);
                    }
                } else {
#pragma nounroll
                    for (int q = 0; q < 4; ++q) {
                        const unsigned char zq = (unsigned char)(q == sentinel ? 0xff : 0);
                        const uchar256 h = ((V_LANE_ID_8 | zq) >> 5) & 1;
                        const int n = row_h + (q << 2);
                        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                        const uchar256 c0 = (uchar256)(0x80 + (q << 3)) | h;
                        const uchar256 c1 = (uchar256)(0x82 + (q << 3)) | h;
                        const uchar256 c2 = (uchar256)(0x84 + (q << 3)) | h;
                        const uchar256 c3 = (uchar256)(0x86 + (q << 3)) | h;
                        const char256 z0 = 0;
                        uchar256 tg0 = 0, tg1 = 0, tg2 = 0, tg3 = 0;
                        ushort128 ti0 = 0, ti1 = 0, ti2 = 0, ti3 = 0;
                        ushort128 tq0 = 0, tq1 = 0, tq2 = 0, tq3 = 0;
                        int5 ld = {0, n, e, 0, 0};
#pragma nounroll
                        for (int k = 0; k < KV; ++k) {
                            const uchar256 st = rg_st[k];
                            const minifloat256 xa = rg_x0[k];
                            const ushort128 idx0 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti0); ld[1] += 1;
                            const ushort128 idx1 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti1); ld[1] += 1;
                            const ushort128 idx2 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti2); ld[1] += 1;
                            const ushort128 idx3 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti3); ld[0] += 128; ld[1] -= 3;

                            const uchar256 g0 = v_u8_shuffle_b(st, c0, 0, tg0);
                            const uchar256 g1 = v_u8_shuffle_b(st, c1, 0, tg1);
                            const uchar256 g2 = v_u8_shuffle_b(st, c2, 0, tg2);
                            const uchar256 g3 = v_u8_shuffle_b(st, c3, 0, tg3);
                            const ushort256 lm0 = v_u16_lookup_2c(idx0, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx0, tq0});
                            const ushort256 lm1 = v_u16_lookup_2c(idx1, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx1, tq1});
                            const ushort256 lm2 = v_u16_lookup_2c(idx2, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx2, tq2});
                            const ushort256 lm3 = v_u16_lookup_2c(idx3, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx3, tq3});
                            const uchar256 o0 = v_u8_msac_b(*((const uchar256*)&lm0.v2), g0, z0, 0, SW_NO_SAT, *((const uchar256*)&lm0.v1));
                            const uchar256 o1 = v_u8_msac_b(*((const uchar256*)&lm1.v2), g1, z0, 0, SW_NO_SAT, *((const uchar256*)&lm1.v1));
                            const uchar256 o2 = v_u8_msac_b(*((const uchar256*)&lm2.v2), g2, z0, 0, SW_NO_SAT, *((const uchar256*)&lm2.v1));
                            const uchar256 o3 = v_u8_msac_b(*((const uchar256*)&lm3.v2), g3, z0, 0, SW_NO_SAT, *((const uchar256*)&lm3.v1));
                            tg0 = g0; tg1 = g1; tg2 = g2; tg3 = g3;
                            tq0 = lm0.v2; tq1 = lm1.v2; tq2 = lm2.v2; tq3 = lm3.v2;
                            ti0 = *((const ushort128*)&o0); ti1 = *((const ushort128*)&o1);
                            ti2 = *((const ushort128*)&o2); ti3 = *((const ushort128*)&o3);
                            MAC1(o0, xa, a0);
                            MAC1(o1, xa, a1);
                            MAC1(o2, xa, a2);
                            MAC1(o3, xa, a3);
                        }
                        const unsigned char zr = (unsigned char)((q + 1) == sentinel ? 0xff : 0);
                        const uchar256 lid = ((V_LANE_ID_8 >> 2) & 7) | zr;
                        const uchar256 m4 = (lid ^ 4) | 0x80, m2 = (lid ^ 2) | 0x80, m1 = (lid ^ 1) | 0x80;
                        v_f32_st_tnsr_partial((int5){n, s, 0, 0, 0}, y, rg_red(a0, m4, m2, m1), 0, 0);
                        v_f32_st_tnsr_partial((int5){n + 1, s, 0, 0, 0}, y, rg_red(a1, m4, m2, m1), 0, 0);
                        v_f32_st_tnsr_partial((int5){n + 2, s, 0, 0, 0}, y, rg_red(a2, m4, m2, m1), 0, 0);
                        v_f32_st_tnsr_partial((int5){n + 3, s, 0, 0, 0}, y, rg_red(a3, m4, m2, m1), 0, 0);
                    }
                }
            }
        }
        s += cnt;
        if (s < used) e = s_i32_ld_g(gen_addr((int5){1 + s, 0, 0, 0, 0}, plan));
    }
}
