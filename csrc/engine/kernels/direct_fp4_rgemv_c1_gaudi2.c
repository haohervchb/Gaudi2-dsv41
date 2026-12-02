// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Compact (~13 KiB .text, 0-spill) R=1 Non-Spec Decode FP4 (E2M1+ue8m0) -> FP8 Routed GEMV (cnt == 1 only).
//
// Drop-in 8-tensor / 3-SRF ABI & bit-exact math match for `direct_fp4_rgemv` when `R == 1` (single token,
// K=6 distinct experts -> every active local expert strictly has cnt == 1!).
// Eliminating cnt=2/3/4/5..6 pipelines slashes .text from 50.3 KiB -> ~13.3 KiB across 80 dispatches/step!
#pragma clang fp contract(off)

#define RG1_MAX_KV 20
#define FX_ALL 0xffffffffu
#define UNPK4 (SW_UNPACK | SW_UNPCK_4_TO_8)

__local__ minifloat256 rg1_x[RG1_MAX_KV];   // 20 * 256 B = 5 KiB
__local__ uchar256 rg1_st[RG1_MAX_KV];      // 20 * 256 B = 5 KiB

static inline float256 rg1_red4(const float256 a0, const float256 a1, const float256 a2, const float256 a3,
                                const uchar256 m4, const uchar256 m2, const uchar256 m1) {
    float64 v0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4);
    float64 v1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
    float64 v2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4);
    float64 v3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
    float64 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    t0 = v_f32_mov_dual_group_all_b(v0, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t0);
    t1 = v_f32_mov_dual_group_all_b(v1, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t1);
    t2 = v_f32_mov_dual_group_all_b(v2, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t2);
    t3 = v_f32_mov_dual_group_all_b(v3, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t3);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3;
    t0 = v_f32_mov_dual_group_all_b(v0, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t0);
    t1 = v_f32_mov_dual_group_all_b(v1, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t1);
    t2 = v_f32_mov_dual_group_all_b(v2, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t2);
    t3 = v_f32_mov_dual_group_all_b(v3, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t3);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3;
    t0 = v_f32_mov_group_b(v0, FX_ALL, 63, t0);
    t1 = v_f32_mov_group_b(v1, FX_ALL, 63, t1);
    t2 = v_f32_mov_group_b(v2, FX_ALL, 63, t2);
    t3 = v_f32_mov_group_b(v3, FX_ALL, 63, t3);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3;
    t0 = v_f32_shuffle_b(v0, m4, 0, t0);
    t1 = v_f32_shuffle_b(v1, m4, 0, t1);
    t2 = v_f32_shuffle_b(v2, m4, 0, t2);
    t3 = v_f32_shuffle_b(v3, m4, 0, t3);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3;
    t0 = v_f32_shuffle_b(v0, m2, 0, t0);
    t1 = v_f32_shuffle_b(v1, m2, 0, t1);
    t2 = v_f32_shuffle_b(v2, m2, 0, t2);
    t3 = v_f32_shuffle_b(v3, m2, 0, t3);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3;
    t0 = v_f32_shuffle_b(v0, m1, 0, t0);
    t1 = v_f32_shuffle_b(v1, m1, 0, t1);
    t2 = v_f32_shuffle_b(v2, m1, 0, t2);
    t3 = v_f32_shuffle_b(v3, m1, 0, t3);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3;
    float256 r;
    r.v1 = v0; r.v2 = v1; r.v3 = v2; r.v4 = v3;
    return r;
}

#define MAC1(W, XA, A) A = v_f8_mac_acc32_b(*((const minifloat256*)&(W)), XA, A, SW_FP8_BIAS7)

#define STEP_C1_PP(KK, DO_PREV, PO0, PO1, PO2, PO3, PXA, O0, O1, O2, O3) {                                            \
    const uchar256 st_ = rg1_st[KK];                                                                                  \
    const uchar256 n0_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O0); ld[1] += 1;                           \
    const uchar256 n1_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O1); ld[1] += 1;                           \
    const uchar256 n2_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O2); ld[1] += 1;                           \
    const uchar256 n3_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O3); ld[0] += 128; ld[1] -= 3;             \
    const uchar256 gm0_ = v_u8_shuffle_b(st_, cp01, 0, tg0);                                                          \
    const uchar256 gm1_ = v_u8_shuffle_b(st_, cp23, 0, tg1);                                                          \
    const uchar256 x0_ = n0_ | imask0;                                                                                \
    const uchar256 x1_ = n1_ | imask1;                                                                                \
    const uchar256 x2_ = n2_ | imask0;                                                                                \
    const uchar256 x3_ = n3_ | imask1;                                                                                \
    const uchar256 tr0_ = bvec + gm0_;                                                                                \
    const uchar256 tr1_ = bvec + gm1_;                                                                                \
    if (DO_PREV) { MAC1(PO0, PXA, a0); MAC1(PO1, PXA, a1); MAC1(PO2, PXA, a2); MAC1(PO3, PXA, a3); }                  \
    O0 = v_u8_shuffle_b(tr0_, x0_, 0, x0_);                                                                           \
    O1 = v_u8_shuffle_b(tr0_, x1_, 0, x1_);                                                                           \
    O2 = v_u8_shuffle_b(tr1_, x2_, 0, x2_);                                                                           \
    O3 = v_u8_shuffle_b(tr1_, x3_, 0, x3_);                                                                           \
    tg0 = gm0_; tg1 = gm1_;                                                                                           \
}

void main(tensor packed, tensor stream, tensor rs, tensor lut, tensor x, tensor plan, tensor expert_table, tensor y,
          int k_dim, int out_dim, int use_expert_table) {
    (void)lut;
    const int used = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, plan));
    if (used <= 0) return;

    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int NPTS = (out_dim > 0) ? (out_dim >> 5) : (get_dim_size(packed, 1) >> 5);
    const int P_beg = begin[1];
    int P_end = end[1];
    if (P_end > NPTS) P_end = NPTS;
    if (P_beg >= P_end) return;

    const int S_slots = get_dim_size(y, 1);
    const int NVS = get_dim_size(stream, 0) >> 8;
    const int KV = (k_dim > 0) ? (k_dim >> 8) : (get_dim_size(packed, 0) >> 7);
    if (KV <= 0) return;
    const int sentinel = -(used | 1);
    int cached_rt = -1;

    // Opt: Hoist ALL loop-invariant lane/reduction masks out of s/P/hf/q (eliminates ~700 VPU ops/expert!)
    const unsigned char z0_inv = (unsigned char)(used == sentinel ? 0xff : 0);
    const uchar256 l0_inv = V_LANE_ID_8 | z0_inv;
    const uchar256 h_inv = (l0_inv >> 5) & 1;
    const uchar256 zm_inv = v_u8_sel_eq_u8_b(l0_inv & 7, 0, (uchar256)0, (uchar256)0xff);
    const uchar256 sub_inv = l0_inv & 16;
    const uchar256 tc_inv = l0_inv & 7;
    const uchar256 bvec = ((l0_inv & 8) << 4) | v_u8_sel_grt_u8_b(tc_inv, 1, tc_inv << 2, (uchar256)0);
    const uchar256 imask0 = 0x80 | (l0_inv & 32);
    const uchar256 imask1 = 0x90 | (l0_inv & 32);
    const uchar256 lid_inv = ((V_LANE_ID_8 >> 2) & 7) | z0_inv;
    const uchar256 rm4 = (lid_inv ^ 4) | 0x80, rm2 = (lid_inv ^ 2) | 0x80, rm1 = (lid_inv ^ 1) | 0x80;
    const int64 ln = as_int64(V_LANE_ID_32);

    for (int s = 0; s < used; ++s) {
        const int e_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, plan));
        const int e = use_expert_table
                          ? s_i32_ld_g((__global__ int*)gen_addr((int5){e_raw, 0, 0, 0, 0}, expert_table))
                          : e_raw;
        if (e < 0) continue;

        const int rt = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_slots + s, 0, 0, 0, 0}, plan));
        if (rt != cached_rt) {
            int5 x_at = {0, rt, 0, 0, 0};
            int k = 0;
#pragma nounroll
            for (; k + 3 < KV; k += 4) {
                const minifloat256 x0 = v_f8_ld_tnsr_b(x_at, x); x_at[0] += 256;
                const minifloat256 x1 = v_f8_ld_tnsr_b(x_at, x); x_at[0] += 256;
                const minifloat256 x2 = v_f8_ld_tnsr_b(x_at, x); x_at[0] += 256;
                const minifloat256 x3 = v_f8_ld_tnsr_b(x_at, x); x_at[0] += 256;
                rg1_x[k + 0] = x0; rg1_x[k + 1] = x1; rg1_x[k + 2] = x2; rg1_x[k + 3] = x3;
            }
#pragma nounroll
            for (; k < KV; ++k) {
                rg1_x[k] = v_f8_ld_tnsr_b(x_at, x);
                x_at[0] += 256;
            }
            cached_rt = rt;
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

                int k = 0;
                int vs = 0;
#pragma nounroll
                while (k < KV) {
                    int5 st_at = {0, vs, P, e, 0};
                    int vo = 0;
                    const int lim = (k + NVS < KV) ? NVS : (KV - k);
#pragma nounroll
                    for (; vo + 3 < lim; vo += 4) {
                        const uchar256 s0 = v_u8_ld_tnsr_b(st_at, stream); st_at[0] += 256;
                        const uchar256 s1 = v_u8_ld_tnsr_b(st_at, stream); st_at[0] += 256;
                        const uchar256 s2 = v_u8_ld_tnsr_b(st_at, stream); st_at[0] += 256;
                        const uchar256 s3 = v_u8_ld_tnsr_b(st_at, stream); st_at[0] += 256;
                        rg1_st[k + 0] = (s0 << 3) + rvec;
                        rg1_st[k + 1] = (s1 << 3) + rvec;
                        rg1_st[k + 2] = (s2 << 3) + rvec;
                        rg1_st[k + 3] = (s3 << 3) + rvec;
                        k += 4;
                    }
#pragma nounroll
                    for (; vo < lim; ++vo) {
                        rg1_st[k] = (v_u8_ld_tnsr_b(st_at, stream) << 3) + rvec;
                        st_at[0] += 256;
                        ++k;
                    }
                    ++vs;
                }
            }

#pragma nounroll
            for (int hf = 0; hf < 2; ++hf) {
                if (hf == 1) {
                    const unsigned char zh = (unsigned char)(hf == sentinel ? 0xff : 0);
                    const uchar256 ext2 = 0xa0 | ((V_LANE_ID_8 & 31) | zh);
                    int k = 0;
#pragma nounroll
                    for (; k + 3 < KV; k += 4) {
                        const uchar256 s0 = rg1_st[k + 0], s1 = rg1_st[k + 1], s2 = rg1_st[k + 2], s3 = rg1_st[k + 3];
                        rg1_st[k + 0] = v_u8_shuffle_b(s0, ext2, 0, s0);
                        rg1_st[k + 1] = v_u8_shuffle_b(s1, ext2, 0, s1);
                        rg1_st[k + 2] = v_u8_shuffle_b(s2, ext2, 0, s2);
                        rg1_st[k + 3] = v_u8_shuffle_b(s3, ext2, 0, s3);
                    }
#pragma nounroll
                    for (; k < KV; ++k) {
                        const uchar256 s0 = rg1_st[k];
                        rg1_st[k] = v_u8_shuffle_b(s0, ext2, 0, s0);
                    }
                }
                const int row_h = row0 + (hf << 4);
#pragma nounroll
                for (int q = 0; q < 4; ++q) {
                    const uchar256 cp01 = zm_inv & v_u8_sel_eq_u8_b(sub_inv, 0, (uchar256)(0x80 + (q << 3)) | h_inv,
                                                                                (uchar256)(0x82 + (q << 3)) | h_inv);
                    const uchar256 cp23 = zm_inv & v_u8_sel_eq_u8_b(sub_inv, 0, (uchar256)(0x84 + (q << 3)) | h_inv,
                                                                                (uchar256)(0x86 + (q << 3)) | h_inv);
                    const int n = row_h + (q << 2);
                    float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                    uchar256 tg0 = 0, tg1 = 0;
                    uchar256 o0 = 0, o1 = 0, o2 = 0, o3 = 0;
                    uchar256 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                    int5 ld = {0, n, e, 0, 0};

                    minifloat256 xa = rg1_x[0];
                    STEP_C1_PP(0, 0, o0, o1, o2, o3, xa, o0, o1, o2, o3)
                    int k = 1;
#pragma nounroll
                    for (; k + 3 < KV; k += 4) {
                        const minifloat256 xb = rg1_x[k];
                        STEP_C1_PP(k,     1, o0, o1, o2, o3, xa, p0, p1, p2, p3)
                        const minifloat256 xc = rg1_x[k + 1];
                        STEP_C1_PP(k + 1, 1, p0, p1, p2, p3, xb, o0, o1, o2, o3)
                        const minifloat256 xd = rg1_x[k + 2];
                        STEP_C1_PP(k + 2, 1, o0, o1, o2, o3, xc, p0, p1, p2, p3)
                        xa = rg1_x[k + 3];
                        STEP_C1_PP(k + 3, 1, p0, p1, p2, p3, xd, o0, o1, o2, o3)
                    }
#pragma nounroll
                    for (; k < KV; ++k) {
                        const minifloat256 xb = rg1_x[k];
                        STEP_C1_PP(k, 1, o0, o1, o2, o3, xa, p0, p1, p2, p3)
                        o0 = p0; o1 = p1; o2 = p2; o3 = p3; xa = xb;
                    }
                    MAC1(o0, xa, a0); MAC1(o1, xa, a1); MAC1(o2, xa, a2); MAC1(o3, xa, a3);

                    const float256 r03 = rg1_red4(a0, a1, a2, a3, rm4, rm2, rm1);
                    float64 out4 = v_f32_sel_eq_i32_b(ln, 1, r03.v2, r03.v1);
                    out4 = v_f32_sel_eq_i32_b(ln, 2, r03.v3, out4);
                    out4 = v_f32_sel_eq_i32_b(ln, 3, r03.v4, out4);
                    v_f32_st_tnsr_partial((int5){n, s, 0, 0, 0}, y, out4, 3, 0);
                }
            }
        }
    }
}
