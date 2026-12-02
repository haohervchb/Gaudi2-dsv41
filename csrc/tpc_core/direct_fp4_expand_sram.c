// Direct-SCAL Standalone TPC-C Kernel: FP4 (E2M1 + ue8m0) -> FP8 E4M3-143 Weight Expander into 45 MiB SRAM.
//
// Bit-exact Direct-SCAL port of silicon-proven ep4/metal/kernels/metal_fp4_expand_ind.c (2.625 bundles / 256 outputs):
//   Expands ONE expert weight slice (w13_gate, w13_up, or w2) directly into the 45 MiB RMW-SRAM scratchpad
//   for 426 TF SRAM MoE Prefill and C8/C16/C32 decode!
//   Supports BOTH:
//     - Indirect mode (direct_e < 0): reads e_raw = expert_sel[0]; if e_raw < 0, early-exits with 0 HBM reads!
//     - Direct mode   (direct_e >= 0): expands expert e_raw = direct_e directly (patchable via DirectPlan::patch_srf!).
//
// CRITICAL: Uses Gaudi2 256-entry HW LUT (set_lut_256) -> TPC descriptor MUST set kernel_config.small_vlm = 1!
//
// Tensors (dim 0 fastest):
//   0 packed      U8  [KB, NP, E_parts]             checkpoint E2M1 bytes (for w13: E_parts=2*E; for w2: E_parts=E)
//   1 stream      U8  [NVS*256, S_st, NP/32, E_parts] permuted ue8m0 scales
//   2 rs          F32 [NP, E_parts]                 folded power-of-2 row scales 2^s
//   3 expert_sel  I32 [1]                           indirect local expert id (<0 skips); unread when direct_e >= 0
//   4 lut         U32 [256]                         256-entry HW LUT
//   5 out         F8  [2*KB, NP, 1]                 FP8 E4M3-143 expanded weight slot in 45 MiB SRAM!
// Scalar SRFs:
//   S0 int stride_mul  (2 for w13 [gate, up], 1 for w2)
//   S1 int part_off    (0 for w13_gate / w2, 1 for w13_up)
//   S2 int direct_e    (<0: indirect via expert_sel[0]; >=0: direct local expert id)
// Index space: dim 1 = 32-row block P [0 .. NP/32) -> DirectPlan::add_tpc(isa, tensors, srfs, NP/32, 24).
#pragma clang fp contract(off)

#define FX_ALL 0xffffffffu
#define UNPK8 (SW_UNPACK | SW_UNPCK_8_TO_16)
#define UNPK4 (SW_UNPACK | SW_UNPCK_4_TO_8)
#define FX_STORE(at, x) v_f8_st_tnsr(at, out, *((const minifloat256*)&(x)))

#define TJ_M(S, CJ, K) {                                                                                              \
    const ushort128 idx = v_u16_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK8, ti##K);                                  \
    ld[1] += 1;                                                                                                       \
    const uchar256 g = v_u8_shuffle_b(S, CJ, 0, tg##K);                                                               \
    const ushort256 lm = v_u16_lookup_2c(idx, 0, SW_LUT_PTR | SW_BV16, (ushort256){idx, tq##K});                      \
    const uchar256 o = v_u8_msac_b(*((const uchar256*)&lm.v2), g, z0, 0, SW_NO_SAT, *((const uchar256*)&lm.v1));      \
    tg##K = g; tq##K = lm.v2; ti##K = *((const ushort128*)&o);                                                        \
    FX_STORE(sd, o); sd[1] += 1; }

#define TJ_VP(S, CP, K) {                                                                                             \
    const uchar256 nib0 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, tva##K); ld[1] += 1;                      \
    const uchar256 nib1 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, tvb##K); ld[1] += 1;                      \
    const uchar256 gm = v_u8_shuffle_b(S, CP, 0, tvg##K);                                                             \
    const uchar256 trow = bvec + gm;                                                                                  \
    const uchar256 idx0 = nib0 | imask0;                                                                              \
    const uchar256 o0 = v_u8_shuffle_b(trow, idx0, 0, idx0);                                                          \
    FX_STORE(sd, o0); sd[1] += 1;                                                                                     \
    const uchar256 idx1 = nib1 | imask1;                                                                              \
    const uchar256 o1 = v_u8_shuffle_b(trow, idx1, 0, idx1);                                                          \
    tva##K = o0; tvb##K = o1; tvg##K = gm;                                                                            \
    FX_STORE(sd, o1); sd[1] += 1; }

#define EACH_42(S) TJ_M(S,c0,0) TJ_VP(S,cp12,0) TJ_M(S,c3,1) TJ_M(S,c4,2) TJ_VP(S,cp56,1) TJ_M(S,c7,3)
#define EACH_61(S) TJ_M(S,c0,0) TJ_M(S,c1,1) TJ_M(S,c2,2) TJ_M(S,c3,3) TJ_M(S,c4,0) TJ_VP(S,cp56,1) TJ_M(S,c7,1)

#define VSTEP_CORE(ET3, NEXT) {                                                                                       \
    EACH_42(s0)                                                                                                       \
    { const uchar256 s1 = v_u8_shuffle_b(s0, ext1, 0, sc); sc = s1; EACH_42(s1) }                                     \
    s0 = v_u8_shuffle_b(s0, ext2, 0, s0);                                                                             \
    EACH_42(s0)                                                                                                       \
    const uchar256 s3 = v_u8_shuffle_b(s0, ext1, 0, sc); sc = s3;                                                     \
    if (NEXT) { s0 = (v_u8_ld_tnsr_b(st_at, stream) << 3) + rvec; st_at[0] += 256; }                                  \
    ET3(s3)                                                                                                           \
    if (NEXT) { ld += step_ld; sd += step_sd; } }

#define VSTEP_PIPE_A VSTEP_CORE(EACH_42, 1)
#define VSTEP_PIPE_B VSTEP_CORE(EACH_61, 1)
#define VSTEP_END    VSTEP_CORE(EACH_61, 0)

void main(tensor packed, tensor stream, tensor rs, tensor expert_sel, tensor lut, tensor out,
          int stride_mul, int part_off, int direct_e) {
    const int e_raw = (direct_e >= 0)
                          ? direct_e
                          : s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, expert_sel));
    if (e_raw < 0) return;
    const int e = e_raw * stride_mul + part_off;

    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int NPTS = get_dim_size(packed, 1) >> 5;
    const int P_beg = begin[1];
    int P_end = end[1];
    if (P_end > NPTS) P_end = NPTS;
    if (P_beg >= P_end) return;

    set_lut_256(lut);
    const int NVS = get_dim_size(stream, 0) >> 8;
    const int S_st = get_dim_size(stream, 1);
    const int5 step_ld = {128, -32, 0, 0, 0}, step_sd = {256, -32, 0, 0, 0};

    const uchar256 l0 = V_LANE_ID_8;
    const uchar256 h = (l0 >> 5) & 1;
    const uchar256 zm = v_u8_sel_eq_u8_b(l0 & 7, 0, (uchar256)0, (uchar256)0xff);
    const uchar256 sub = l0 & 16;
    const uchar256 c0 = 0x80 | h, c1 = 0x82 | h, c2 = 0x84 | h, c3 = 0x86 | h, c4 = 0x88 | h, c7 = 0x8e | h;
    const uchar256 cp12 = zm & v_u8_sel_eq_u8_b(sub, 0, 0x82 | h, 0x84 | h);
    const uchar256 cp56 = zm & v_u8_sel_eq_u8_b(sub, 0, 0x8a | h, 0x8c | h);
    const uchar256 tc = l0 & 7;
    const uchar256 bvec = ((l0 & 8) << 4) | v_u8_sel_grt_u8_b(tc, 1, tc << 2, (uchar256)0);
    const uchar256 imask0 = 0x80 | (l0 & 32), imask1 = 0x90 | (l0 & 32);
    const uchar256 ext1 = 0x90 | (l0 & 15), ext2 = 0xa0 | (l0 & 31);
    const char256 z0 = 0;

    ushort128 ti0 = 0, ti1 = 0, ti2 = 0, ti3 = 0, tq0 = 0, tq1 = 0, tq2 = 0, tq3 = 0;
    uchar256 tg0 = 0, tg1 = 0, tg2 = 0, tg3 = 0;
    uchar256 tva0 = 0, tva1 = 0, tvb0 = 0, tvb1 = 0, tvg0 = 0, tvg1 = 0, sc = 0;
    const unsigned char z_p = (unsigned char)(e == -999999 ? 0xff : 0);

    for (int P = P_beg; P < P_end; ++P) {
        const int row0 = P << 5;
        uchar256 rvec;
        {
            const uchar256 p = (V_LANE_ID_8 & 63) | z_p;
            const uchar256 e4 = (p & 14) << 1, p16 = p & 16;
            const uint64 x = v_u32_ld_tnsr_b((int5){row0, e, 0, 0, 0}, rs);
            const uint64 tm = (uint64)48 - ((x >> 20) & 0x7f8);
            const uchar256 tb = *((const uchar256*)&tm);
            const uchar256 ta = v_u8_mov_dual_group_all_b(tb, FX_ALL, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), tb);
            const uchar256 tc2 = v_u8_mov_dual_group_all_b(tb, FX_ALL, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), tb);
            const uchar256 x0 = v_u8_shuffle_b(ta, 0x80 | e4, 0, ta), y0 = v_u8_shuffle_b(ta, 0xa0 | e4, 0, ta);
            const uchar256 x1 = v_u8_shuffle_b(tc2, 0x80 | e4, 0, tc2), y1 = v_u8_shuffle_b(tc2, 0xa0 | e4, 0, tc2);
            const uchar256 r0 = v_u8_sel_eq_u8_b(p16, 0, x0, y0, 0, x0), r1 = v_u8_sel_eq_u8_b(p16, 0, x1, y1, 0, x1);
            rvec = v_u8_sel_less_u8_b(p, 32, r0, r1, 0, r0);
        }
        for (int vs = 0; vs < S_st; ++vs) {
            const int vb = vs * NVS, ve = vb + NVS;
            int5 st_at = {0, vs, P, e, 0}, ld = {128 * vb, row0, e, 0, 0}, sd = {256 * vb, row0, 0, 0, 0};
            uchar256 s0 = (v_u8_ld_tnsr_b(st_at, stream) << 3) + rvec; st_at[0] += 256;
            int v = vb;
            for (; v + 6 < ve; v += 6) {
                VSTEP_PIPE_A VSTEP_PIPE_B VSTEP_PIPE_A VSTEP_PIPE_B VSTEP_PIPE_A VSTEP_PIPE_B
            }
            if (ve - v == 3) {
                VSTEP_PIPE_A VSTEP_PIPE_B VSTEP_END
            } else {
                for (; v + 1 < ve; ++v) { VSTEP_PIPE_A }
                VSTEP_END
            }
        }
    }
}
