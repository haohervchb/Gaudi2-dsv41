// Zero-Scalar-Stall K-Tiled Small-VLM (<= 15 KiB, LUT-safe, 0-spill) VLM-4 FP4->FP8 GEMV (ep4/kernels/fp4f_rgemv_vlm4.c).
//   - w2  (KV == 9):  SINGLE PASS (1 K-tile!) for cnt=1..4! All 4 token rows fit in Small-VLM (4*9 + 9 = 45 vecs = 11.25 KiB)!
//   - w13 (KV == 20): 2 K-tiles (BK=10) for cnt=3..4! All 4 token rows (4*10 = 40 vecs) fit in Small-VLM; kt==1 uses
//                     pipelined VECTOR v_f32_ld_tnsr_partial_b (ZERO scalar s_f32_ld_g stalls!).
//   - cnt == 1, 2:    identical zero-spill single-pass paths from stock fp4f_rgemv.c.
#pragma clang fp contract(off)

#ifndef RG_KV
#define RG_KV 20
#endif
#ifndef RG_MAX_CNT
#define RG_MAX_CNT 4
#endif

#define FX_ALL 0xffffffff
#define UNPK8 (SW_UNPACK | SW_UNPCK_8_TO_16)

__local__ minifloat256 rg_x[40];
__local__ uchar256 rg_st[20];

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
#define MAC4_VLM(W, K0, A0, A1, A2, A3) {                                                                             \
    const minifloat256 wf = *((const minifloat256*)&(W));                                                             \
    A0 = v_f8_mac_acc32_b(wf, rg_x[K0],      A0, SW_FP8_BIAS7);                                                       \
    A1 = v_f8_mac_acc32_b(wf, rg_x[10 + K0], A1, SW_FP8_BIAS7);                                                       \
    A2 = v_f8_mac_acc32_b(wf, rg_x[20 + K0], A2, SW_FP8_BIAS7);                                                       \
    A3 = v_f8_mac_acc32_b(wf, rg_x[30 + K0], A3, SW_FP8_BIAS7); }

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
    const int sentinel = -(used | 1);

    int s = 0;
    int e = s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, plan));
    while (s < used) {
        int cnt = 1;
#pragma nounroll
        while (cnt < RG_MAX_CNT && (s + cnt) < used && s_i32_ld_g(gen_addr((int5){1 + s + cnt, 0, 0, 0, 0}, plan)) == e) {
            ++cnt;
        }
#if RG_KV == 9
        const int k_step = 9;
        const int x_stride = (cnt >= 3) ? 10 : 20;
#else
        const int k_step = (cnt >= 3) ? 10 : KV;
        const int x_stride = (cnt >= 3) ? 10 : 20;
#endif

        for (int k_beg = 0; k_beg < KV; k_beg += k_step) {
            int bk = KV - k_beg;
            if (bk > k_step) bk = k_step;
#if RG_KV != 9
            const int not_first = (k_beg > 0);
#endif
#pragma nounroll
            for (int t = 0; t < cnt; ++t) {
                const int rt = s_i32_ld_g(gen_addr((int5){1 + S_slots + s + t, 0, 0, 0, 0}, plan));
                int5 x_at = {k_beg << 8, rt, 0, 0, 0};
                const int base = t * x_stride;
#pragma nounroll
                for (int k = 0; k < bk; ++k) {
                    rg_x[base + k] = v_f8_ld_tnsr_b(x_at, x);
                    x_at[0] += 256;
                }
            }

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
                    int sp = 0;
                    int vo = k_beg;
                    while (vo >= NVS) { vo -= NVS; ++sp; }
                    int5 st_at = {vo << 8, sp, P, e, 0};
#pragma nounroll
                    for (int k = 0; k < bk; ++k) {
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
                        for (int k = 0; k < bk; ++k) {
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
                            uchar256 tg0 = 0, tg1 = 0;
                            ushort128 ti0 = 0, ti1 = 0;
                            ushort128 tq0 = 0, tq1 = 0;
                            int5 ld = {k_beg << 7, n, e, 0, 0};
                            int k = 0;
#pragma nounroll
                            for (; k + 1 < bk; k += 2) {
                                const uchar256 st0 = rg_st[k], st1 = rg_st[k + 1];
                                const ushort128 idx0 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti0); ld[0] += 128;
                                const ushort128 idx1 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti1); ld[0] += 128;
                                const uchar256 g0 = v_u8_shuffle_b(st0, ca, 0, tg0);
                                const uchar256 g1 = v_u8_shuffle_b(st1, ca, 0, tg1);
                                const ushort256 lm0 = v_u16_lookup_2c(idx0, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx0, tq0});
                                const ushort256 lm1 = v_u16_lookup_2c(idx1, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx1, tq1});
                                const uchar256 o0 = v_u8_msac_b(*((const uchar256*)&lm0.v2), g0, z0, 0, SW_NO_SAT, *((const uchar256*)&lm0.v1));
                                const uchar256 o1 = v_u8_msac_b(*((const uchar256*)&lm1.v2), g1, z0, 0, SW_NO_SAT, *((const uchar256*)&lm1.v1));
                                tg0 = g0; tg1 = g1;
                                tq0 = lm0.v2; tq1 = lm1.v2;
                                ti0 = *((const ushort128*)&o0); ti1 = *((const ushort128*)&o1);
                                MAC4_VLM(o0, k,     a0, a1, a2, a3)
                                MAC4_VLM(o1, k + 1, a0, a1, a2, a3)
                            }
                            if (k < bk) {
                                const uchar256 st0 = rg_st[k];
                                const ushort128 idx0 = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti0);
                                const uchar256 g0 = v_u8_shuffle_b(st0, ca, 0, tg0);
                                const ushort256 lm0 = v_u16_lookup_2c(idx0, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx0, tq0});
                                const uchar256 o0 = v_u8_msac_b(*((const uchar256*)&lm0.v2), g0, z0, 0, SW_NO_SAT, *((const uchar256*)&lm0.v1));
                                MAC4_VLM(o0, k, a0, a1, a2, a3)
                            }
                            const unsigned char zr = (unsigned char)((q + 1) == sentinel ? 0xff : 0);
                            const uchar256 lid = ((V_LANE_ID_8 >> 2) & 7) | zr;
                            const uchar256 m4 = (lid ^ 4) | 0x80, m2 = (lid ^ 2) | 0x80, m1 = (lid ^ 1) | 0x80;
#if RG_KV == 9
                            v_f32_st_tnsr_partial((int5){n, s,     0, 0, 0}, y, rg_red(a0, m4, m2, m1), 0, 0);
                            v_f32_st_tnsr_partial((int5){n, s + 1, 0, 0, 0}, y, rg_red(a1, m4, m2, m1), 0, 0);
                            v_f32_st_tnsr_partial((int5){n, s + 2, 0, 0, 0}, y, rg_red(a2, m4, m2, m1), 0, 0);
                            if (cnt == 4) v_f32_st_tnsr_partial((int5){n, s + 3, 0, 0, 0}, y, rg_red(a3, m4, m2, m1), 0, 0);
#else
                            const float64 zv = 0.0f;
                            const float64 p0 = not_first ? v_f32_ld_tnsr_partial_b((int5){n, s,     0, 0, 0}, y, 0, 0, 0, zv) : zv;
                            const float64 p1 = not_first ? v_f32_ld_tnsr_partial_b((int5){n, s + 1, 0, 0, 0}, y, 0, 0, 0, zv) : zv;
                            const float64 p2 = not_first ? v_f32_ld_tnsr_partial_b((int5){n, s + 2, 0, 0, 0}, y, 0, 0, 0, zv) : zv;
                            const float64 p3 = (not_first && cnt == 4) ? v_f32_ld_tnsr_partial_b((int5){n, s + 3, 0, 0, 0}, y, 0, 0, 0, zv) : zv;
                            v_f32_st_tnsr_partial((int5){n, s,     0, 0, 0}, y, rg_red(a0, m4, m2, m1) + p0, 0, 0);
                            v_f32_st_tnsr_partial((int5){n, s + 1, 0, 0, 0}, y, rg_red(a1, m4, m2, m1) + p1, 0, 0);
                            v_f32_st_tnsr_partial((int5){n, s + 2, 0, 0, 0}, y, rg_red(a2, m4, m2, m1) + p2, 0, 0);
                            if (cnt == 4) v_f32_st_tnsr_partial((int5){n, s + 3, 0, 0, 0}, y, rg_red(a3, m4, m2, m1) + p3, 0, 0);
#endif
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
                                const minifloat256 xa0 = rg_x[k], xb0 = rg_x[20 + k];
                                const minifloat256 xa1 = rg_x[k + 1], xb1 = rg_x[20 + k + 1];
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
                                const minifloat256 xa0 = rg_x[k], xb0 = rg_x[20 + k];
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
                                const minifloat256 xa = rg_x[k];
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
        }
        s += cnt;
        if (s < used) e = s_i32_ld_g(gen_addr((int5){1 + s, 0, 0, 0, 0}, plan));
    }
}
