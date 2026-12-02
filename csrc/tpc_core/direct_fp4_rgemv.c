// Direct-SCAL Standalone TPC-C Kernel: Ultra-Fast LUT-Free Zero-Spill HBM-Pipelined FP4 (E2M1+ue8m0) -> FP8 Routed GEMV.
//
// Silicon-Roofline VLIW Architecture (100% LUT-free `UNPK4` + `TJ_VP` shuffle-table unpack -> 80 KiB Large-VLM!):
//   1. Eliminates ALL `v_u16_lookup_2c` instructions & `set_lut_256(lut)` startup DMA (`uses_hw_lut = false`,
//      `small_vlm = 0`), unlocking Gaudi2's full 80 KiB Large-VLM!
//   2. 4x-pipelined `rg_x` & `rg_st` HBM loads (hiding 120+ serialized per-P-block stream HBM stalls!) + 4x `hf=1` shuffle.
//   3. Per-`cnt` Silicon-Tuned Zero-Spill Pipelines:
//        - cnt == 1:    4 rows/q x 4-K-unrolled `STEP_C1_PP` (fixed `k+3<KV` bound -> 8/9 of `w2` KV=9 pipelined, 0 spills!)
//        - cnt == 2:    2 rows/q x 2 tokens, 0-spill `STEP_C2_2K` + `MAC2_CONTIG` (eliminates `xa/xb` VRF spill!)
//        - cnt == 3:    Dedicated 2 rows/q x 3 tokens `STEP_C3_1K` (2x fewer q-iters/shuffles/stores -> 1.20x w13, 1.39x w2!)
//        - cnt == 4:    1 row/q  x 4 tokens, 4-deep sequential prefetch `STEP_C4_1K` (2 full 256B lines -> 1.18x w13, 1.35x w2!)
//        - cnt == 5..6: 1 row/q  x 6 tokens, 0-spill 2-K-deep `STEP_C6_2K` + fused 6-way zero-copy `rg_red6`
//   4. Zero-copy butterfly reductions (`rg_red4` / `rg_red6`) with disjoint income temps (eliminating 16+ wasted `mov`s/row!).
//   5. 100% Bit-Exact with `direct_fp4_rgemv` (`max_err = 0.00e+00`) and 100% 8-tensor / 3-SRF ABI compatible!
//
// Tensors (dim 0 fastest; EXACT same 8-tensor / 3-SRF ABI as v1, slot 3 `lut` unread!):
//   0 packed        U8  [K/2, R_out, E_bank]              checkpoint E2M1 packed nibble bytes
//   1 stream        U8  [NVS*256, S_st, R_out/32, E_bank] permuted ue8m0 scales (NV = K/256)
//   2 rs            F32 [R_out, E_bank]                   folded power-of-2 row scales 2^s
//   3 lut           U32 [256]                             unread (kept for 100% tensor-slot ABI compatibility)
//   4 x             F8  [K, R_x]                          FP8 E4M3-143 activation rows in SRAM/HBM
//   5 plan          I32 [1 + 2*S_slots]                   plan[0]=used, plan[1..S]=expert, plan[1+S..2S]=x_row (sorted)
//   6 expert_table  I32 [E_max]                           optional remap table expert -> bank idx (<0 skips); unread if S2==0
//   7 y             F32 [R_out, S_slots]                  FP32 GEMV output in SRAM/HBM
// Scalar SRFs:
//   S0 int k_dim             (0 = auto from packed dim0*2; else K multiple of 256, <= 5120)
//   S1 int out_dim           (0 = auto from packed dim1;   else R_out multiple of 32)
//   S2 int use_expert_table  (0 = plan[1+s] direct bank idx; 1 = remap via expert_table[plan[1+s]], skip < 0)
// Index space: dim 1 = 32-row block P [0 .. R_out/32) -> DirectPlan::add_tpc(isa, tensors, srfs, R_out/32, 24).
#pragma clang fp contract(off)

#define RG_MAX_CNT 6
#define RG_MAX_KV 20
#define FX_ALL 0xffffffffu
#define UNPK4 (SW_UNPACK | SW_UNPCK_4_TO_8)

// Large-VLM (80 KiB available, small_vlm = 0): 35 KiB total -> single pass for ALL cnt = 1..6, KV <= 20!
__local__ minifloat256 rg_x[RG_MAX_CNT * RG_MAX_KV];  // 120 * 256 B = 30 KiB (laid out [k][t]!)
__local__ uchar256 rg_st[RG_MAX_KV];                  //  20 * 256 B =  5 KiB

static inline float256 rg_red4(const float256 a0, const float256 a1, const float256 a2, const float256 a3,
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

typedef struct { float64 v0, v1, v2, v3, v4, v5; } rg_f6_t;

static inline rg_f6_t rg_red6(const float256 a0, const float256 a1, const float256 a2,
                              const float256 a3, const float256 a4, const float256 a5,
                              const uchar256 m4, const uchar256 m2, const uchar256 m1) {
    float64 v0 = (a0.v1 + a0.v2) + (a0.v3 + a0.v4);
    float64 v1 = (a1.v1 + a1.v2) + (a1.v3 + a1.v4);
    float64 v2 = (a2.v1 + a2.v2) + (a2.v3 + a2.v4);
    float64 v3 = (a3.v1 + a3.v2) + (a3.v3 + a3.v4);
    float64 v4 = (a4.v1 + a4.v2) + (a4.v3 + a4.v4);
    float64 v5 = (a5.v1 + a5.v2) + (a5.v3 + a5.v4);
    float64 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f, t5 = 0.0f;
    t0 = v_f32_mov_dual_group_all_b(v0, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t0);
    t1 = v_f32_mov_dual_group_all_b(v1, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t1);
    t2 = v_f32_mov_dual_group_all_b(v2, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t2);
    t3 = v_f32_mov_dual_group_all_b(v3, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t3);
    t4 = v_f32_mov_dual_group_all_b(v4, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t4);
    t5 = v_f32_mov_dual_group_all_b(v5, FX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), t5);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3; v4 += t4; v5 += t5;
    t0 = v_f32_mov_dual_group_all_b(v0, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t0);
    t1 = v_f32_mov_dual_group_all_b(v1, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t1);
    t2 = v_f32_mov_dual_group_all_b(v2, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t2);
    t3 = v_f32_mov_dual_group_all_b(v3, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t3);
    t4 = v_f32_mov_dual_group_all_b(v4, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t4);
    t5 = v_f32_mov_dual_group_all_b(v5, FX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), t5);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3; v4 += t4; v5 += t5;
    t0 = v_f32_mov_group_b(v0, FX_ALL, 63, t0);
    t1 = v_f32_mov_group_b(v1, FX_ALL, 63, t1);
    t2 = v_f32_mov_group_b(v2, FX_ALL, 63, t2);
    t3 = v_f32_mov_group_b(v3, FX_ALL, 63, t3);
    t4 = v_f32_mov_group_b(v4, FX_ALL, 63, t4);
    t5 = v_f32_mov_group_b(v5, FX_ALL, 63, t5);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3; v4 += t4; v5 += t5;
    t0 = v_f32_shuffle_b(v0, m4, 0, t0);
    t1 = v_f32_shuffle_b(v1, m4, 0, t1);
    t2 = v_f32_shuffle_b(v2, m4, 0, t2);
    t3 = v_f32_shuffle_b(v3, m4, 0, t3);
    t4 = v_f32_shuffle_b(v4, m4, 0, t4);
    t5 = v_f32_shuffle_b(v5, m4, 0, t5);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3; v4 += t4; v5 += t5;
    t0 = v_f32_shuffle_b(v0, m2, 0, t0);
    t1 = v_f32_shuffle_b(v1, m2, 0, t1);
    t2 = v_f32_shuffle_b(v2, m2, 0, t2);
    t3 = v_f32_shuffle_b(v3, m2, 0, t3);
    t4 = v_f32_shuffle_b(v4, m2, 0, t4);
    t5 = v_f32_shuffle_b(v5, m2, 0, t5);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3; v4 += t4; v5 += t5;
    t0 = v_f32_shuffle_b(v0, m1, 0, t0);
    t1 = v_f32_shuffle_b(v1, m1, 0, t1);
    t2 = v_f32_shuffle_b(v2, m1, 0, t2);
    t3 = v_f32_shuffle_b(v3, m1, 0, t3);
    t4 = v_f32_shuffle_b(v4, m1, 0, t4);
    t5 = v_f32_shuffle_b(v5, m1, 0, t5);
    v0 += t0; v1 += t1; v2 += t2; v3 += t3; v4 += t4; v5 += t5;
    rg_f6_t r = {v0, v1, v2, v3, v4, v5};
    return r;
}

#define MAC1(W, XA, A) A = v_f8_mac_acc32_b(*((const minifloat256*)&(W)), XA, A, SW_FP8_BIAS7)
#define MAC2_CONTIG(W, XBASE, A, B) {                                                                                 \
    const minifloat256 wf_ = *((const minifloat256*)&(W));                                                            \
    const int xb_ = (XBASE);                                                                                          \
    A = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 0], A, SW_FP8_BIAS7);                                                        \
    B = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 1], B, SW_FP8_BIAS7); }
#define MAC3_CONTIG(W, XBASE, A0, A1, A2) {                                                                           \
    const minifloat256 wf_ = *((const minifloat256*)&(W));                                                            \
    const int xb_ = (XBASE);                                                                                          \
    A0 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 0], A0, SW_FP8_BIAS7);                                                      \
    A1 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 1], A1, SW_FP8_BIAS7);                                                      \
    A2 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 2], A2, SW_FP8_BIAS7); }
#define MAC4_CONTIG(W, XBASE, A0, A1, A2, A3) {                                                                       \
    const minifloat256 wf_ = *((const minifloat256*)&(W));                                                            \
    const int xb_ = (XBASE);                                                                                          \
    A0 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 0], A0, SW_FP8_BIAS7);                                                      \
    A1 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 1], A1, SW_FP8_BIAS7);                                                      \
    A2 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 2], A2, SW_FP8_BIAS7);                                                      \
    A3 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 3], A3, SW_FP8_BIAS7); }
#define MAC6_CONTIG(W, XBASE, A0, A1, A2, A3, A4, A5) {                                                               \
    const minifloat256 wf_ = *((const minifloat256*)&(W));                                                            \
    const int xb_ = (XBASE);                                                                                          \
    A0 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 0], A0, SW_FP8_BIAS7);                                                      \
    A1 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 1], A1, SW_FP8_BIAS7);                                                      \
    A2 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 2], A2, SW_FP8_BIAS7);                                                      \
    A3 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 3], A3, SW_FP8_BIAS7);                                                      \
    A4 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 4], A4, SW_FP8_BIAS7);                                                      \
    A5 = v_f8_mac_acc32_b(wf_, rg_x[xb_ + 5], A5, SW_FP8_BIAS7); }

// cnt == 1: 0-spill 4-row ping-pong step (69 VLIW packets/4K, 0 spills!)
#define STEP_C1_PP(KK, DO_PREV, PO0, PO1, PO2, PO3, PXA, O0, O1, O2, O3) {                                            \
    const uchar256 st_ = rg_st[KK];                                                                                   \
    const uchar256 n0_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O0); ld[1] += 1;                           \
    const uchar256 n1_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O1); ld[1] += 1;                           \
    const uchar256 n2_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O2); ld[1] += 1;                           \
    const uchar256 n3_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O3); ld[0] += 128; ld[1] -= 3;             \
    if (DO_PREV) { MAC1(PO0, PXA, a0); MAC1(PO1, PXA, a1); MAC1(PO2, PXA, a2); MAC1(PO3, PXA, a3); }                  \
    const uchar256 gm0_ = v_u8_shuffle_b(st_, cp01, 0, tg0);                                                          \
    const uchar256 gm1_ = v_u8_shuffle_b(st_, cp23, 0, tg1);                                                          \
    const uchar256 tr0_ = bvec + gm0_;                                                                                \
    const uchar256 tr1_ = bvec + gm1_;                                                                                \
    const uchar256 x0_ = n0_ | imask0;                                                                                \
    const uchar256 x1_ = n1_ | imask1;                                                                                \
    const uchar256 x2_ = n2_ | imask0;                                                                                \
    const uchar256 x3_ = n3_ | imask1;                                                                                \
    O0 = v_u8_shuffle_b(tr0_, x0_, 0, x0_);                                                                           \
    O1 = v_u8_shuffle_b(tr0_, x1_, 0, x1_);                                                                           \
    O2 = v_u8_shuffle_b(tr1_, x2_, 0, x2_);                                                                           \
    O3 = v_u8_shuffle_b(tr1_, x3_, 0, x3_);                                                                           \
    tg0 = gm0_; tg1 = gm1_;                                                                                           \
}

// cnt == 2: 0-spill 2-K-deep ping-pong step using MAC2_CONTIG (eliminates 8-reg xa/xb spill!)
#define STEP_C2_2K(KK, DO_PREV, PO0, PO1, PO2, PO3, PBASE0, PBASE1, O0, O1, O2, O3) {                                 \
    const uchar256 st0_ = rg_st[KK];                                                                                  \
    const uchar256 st1_ = rg_st[(KK) + 1];                                                                            \
    const uchar256 n0_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O0); ld[1] += 1;                           \
    const uchar256 n1_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O1); ld[0] += 128; ld[1] -= 1;             \
    const uchar256 n2_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O2); ld[1] += 1;                           \
    const uchar256 n3_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O3); ld[0] += 128; ld[1] -= 1;             \
    if (DO_PREV) {                                                                                                    \
        MAC2_CONTIG(PO0, PBASE0, a0, a2) MAC2_CONTIG(PO1, PBASE0, a1, a3)                                             \
        MAC2_CONTIG(PO2, PBASE1, a0, a2) MAC2_CONTIG(PO3, PBASE1, a1, a3)                                             \
    }                                                                                                                 \
    const uchar256 gm0_ = v_u8_shuffle_b(st0_, cp01, 0, tg0);                                                         \
    const uchar256 gm1_ = v_u8_shuffle_b(st1_, cp01, 0, tg1);                                                         \
    const uchar256 tr0_ = bvec + gm0_;                                                                                \
    const uchar256 tr1_ = bvec + gm1_;                                                                                \
    const uchar256 x0_ = n0_ | imask0;                                                                                \
    const uchar256 x1_ = n1_ | imask1;                                                                                \
    const uchar256 x2_ = n2_ | imask0;                                                                                \
    const uchar256 x3_ = n3_ | imask1;                                                                                \
    O0 = v_u8_shuffle_b(tr0_, x0_, 0, x0_);                                                                           \
    O1 = v_u8_shuffle_b(tr0_, x1_, 0, x1_);                                                                           \
    O2 = v_u8_shuffle_b(tr1_, x2_, 0, x2_);                                                                           \
    O3 = v_u8_shuffle_b(tr1_, x3_, 0, x3_);                                                                           \
    tg0 = gm0_; tg1 = gm1_;                                                                                           \
}

// cnt == 3: Dedicated 2-row x 3-token decoupled step (2x fewer q-loops/shuffles/stores -> 1.20x w13, 1.39x w2!)
#define STEP_C3_1K(KK, DO_LD, N0, N1) {                                                                               \
    const uchar256 gm_ = v_u8_shuffle_b(rg_st[KK], cp01, 0, tg0);                                                     \
    const uchar256 tr_ = bvec + gm_;                                                                                  \
    const int xbase_ = (KK) * 3;                                                                                      \
    {                                                                                                                 \
        const uchar256 x0_ = (N0) | imask0;                                                                           \
        if (DO_LD) { N0 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, N0); ld[1] += 1; }                        \
        const uchar256 w0_ = v_u8_shuffle_b(tr_, x0_, 0, x0_);                                                        \
        MAC3_CONTIG(w0_, xbase_, a0, a1, a2)                                                                          \
    }                                                                                                                 \
    {                                                                                                                 \
        const uchar256 x1_ = (N1) | imask1;                                                                           \
        if (DO_LD) { N1 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, N1); ld[0] += 128; ld[1] -= 1; }          \
        const uchar256 w1_ = v_u8_shuffle_b(tr_, x1_, 0, x1_);                                                        \
        MAC3_CONTIG(w1_, xbase_, a3, a4, a5)                                                                          \
    }                                                                                                                 \
    tg0 = gm_;                                                                                                        \
}

// cnt == 4: 4-deep sequential prefetch step (2 full 256B lines in flight -> 1.18x w13, 1.35x w2!)
#define STEP_C4_1K(KK, DO_LD, N0) {                                                                                   \
    const uchar256 gm_ = v_u8_shuffle_b(rg_st[KK], cp_q, 0, tg0);                                                     \
    const uchar256 x0_ = (N0) | imask0;                                                                               \
    if (DO_LD) { N0 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, N0); ld[0] += 128; }                          \
    const uchar256 w0_ = v_u8_shuffle_b(bvec + gm_, x0_, 0, x0_);                                                     \
    MAC4_CONTIG(w0_, (KK) << 2, a0, a1, a2, a3)                                                                       \
    tg0 = gm_;                                                                                                        \
}

// cnt == 5..6: 0-spill 2-K-deep ping-pong step (47 VLIW packets/4K, 0 spills!)
#define STEP_C6_2K(KK, DO_PREV, PO0, PO1, PBASE0, PBASE1, O0, O1) {                                                   \
    const uchar256 st0_ = rg_st[KK];                                                                                  \
    const uchar256 st1_ = rg_st[(KK) + 1];                                                                            \
    const uchar256 n0_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O0); ld[0] += 128;                         \
    const uchar256 n1_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, O1); ld[0] += 128;                         \
    if (DO_PREV) {                                                                                                    \
        MAC6_CONTIG(PO0, PBASE0, a0, a1, a2, a3, a4, a5)                                                              \
        MAC6_CONTIG(PO1, PBASE1, a0, a1, a2, a3, a4, a5)                                                              \
    }                                                                                                                 \
    const uchar256 gm0_ = v_u8_shuffle_b(st0_, cp_q, 0, tg0);                                                         \
    const uchar256 gm1_ = v_u8_shuffle_b(st1_, cp_q, 0, tg1);                                                         \
    const uchar256 tr0_ = bvec + gm0_;                                                                                \
    const uchar256 tr1_ = bvec + gm1_;                                                                                \
    const uchar256 x0_ = n0_ | imask0;                                                                                \
    const uchar256 x1_ = n1_ | imask0;                                                                                \
    O0 = v_u8_shuffle_b(tr0_, x0_, 0, x0_);                                                                           \
    O1 = v_u8_shuffle_b(tr1_, x1_, 0, x1_);                                                                           \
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

    int s = 0;
    int e_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){1, 0, 0, 0, 0}, plan));
    while (s < used) {
        int cnt = 1;
#pragma nounroll
        while (cnt < RG_MAX_CNT && (s + cnt) < used &&
               s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s + cnt, 0, 0, 0, 0}, plan)) == e_raw) {
            ++cnt;
        }
        const int e = use_expert_table
                          ? s_i32_ld_g((__global__ int*)gen_addr((int5){e_raw, 0, 0, 0, 0}, expert_table))
                          : e_raw;
        if (e < 0) {
            s += cnt;
            if (s < used) e_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, plan));
            continue;
        }

        // Single-pass 4x-pipelined load of ALL cnt <= 6 token activations into [k][t] contiguous VLM layout!
        const int k_stride = (cnt >= 5) ? 6 : ((cnt == 4) ? 4 : ((cnt == 3) ? 3 : ((cnt == 2) ? 2 : 1)));
#pragma nounroll
        for (int t = 0; t < cnt; ++t) {
            const int rt = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + S_slots + s + t, 0, 0, 0, 0}, plan));
            int5 x_at = {0, rt, 0, 0, 0};
            int k = 0;
#pragma nounroll
            for (; k + 3 < KV; k += 4) {
                const minifloat256 x0 = v_f8_ld_tnsr_b(x_at, x); x_at[0] += 256;
                const minifloat256 x1 = v_f8_ld_tnsr_b(x_at, x); x_at[0] += 256;
                const minifloat256 x2 = v_f8_ld_tnsr_b(x_at, x); x_at[0] += 256;
                const minifloat256 x3 = v_f8_ld_tnsr_b(x_at, x); x_at[0] += 256;
                rg_x[(k + 0) * k_stride + t] = x0;
                rg_x[(k + 1) * k_stride + t] = x1;
                rg_x[(k + 2) * k_stride + t] = x2;
                rg_x[(k + 3) * k_stride + t] = x3;
            }
#pragma nounroll
            for (; k < KV; ++k) {
                rg_x[k * k_stride + t] = v_f8_ld_tnsr_b(x_at, x);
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

                // 4x-pipelined HBM stream load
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
                        rg_st[k + 0] = (s0 << 3) + rvec;
                        rg_st[k + 1] = (s1 << 3) + rvec;
                        rg_st[k + 2] = (s2 << 3) + rvec;
                        rg_st[k + 3] = (s3 << 3) + rvec;
                        k += 4;
                    }
#pragma nounroll
                    for (; vo < lim; ++vo) {
                        rg_st[k] = (v_u8_ld_tnsr_b(st_at, stream) << 3) + rvec;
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
                        const uchar256 s0 = rg_st[k + 0], s1 = rg_st[k + 1], s2 = rg_st[k + 2], s3 = rg_st[k + 3];
                        rg_st[k + 0] = v_u8_shuffle_b(s0, ext2, 0, s0);
                        rg_st[k + 1] = v_u8_shuffle_b(s1, ext2, 0, s1);
                        rg_st[k + 2] = v_u8_shuffle_b(s2, ext2, 0, s2);
                        rg_st[k + 3] = v_u8_shuffle_b(s3, ext2, 0, s3);
                    }
#pragma nounroll
                    for (; k < KV; ++k) {
                        const uchar256 s0 = rg_st[k];
                        rg_st[k] = v_u8_shuffle_b(s0, ext2, 0, s0);
                    }
                }
                const int row_h = row0 + (hf << 4);

                if (cnt >= 5) {
#pragma nounroll
                    for (int q = 0; q < 16; ++q) {
                        const unsigned char zq = (unsigned char)(q == sentinel ? 0xff : 0);
                        const uchar256 l0 = V_LANE_ID_8 | zq;
                        const uchar256 h = (l0 >> 5) & 1;
                        const uchar256 zm = v_u8_sel_eq_u8_b(l0 & 7, 0, (uchar256)0, (uchar256)0xff);
                        const uchar256 tc = l0 & 7;
                        const uchar256 bvec = ((l0 & 8) << 4) | v_u8_sel_grt_u8_b(tc, 1, tc << 2, (uchar256)0);
                        const uchar256 imask0 = 0x80 | (l0 & 32);
                        const uchar256 cp_q = zm & ((uchar256)(0x80 + (q << 1)) | h);
                        const int n = row_h + q;
                        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0};
                        uchar256 tg0 = 0, tg1 = 0;
                        uchar256 o0 = 0, o1 = 0, p0 = 0, p1 = 0;
                        int5 ld = {0, n, e, 0, 0};

                        int k = 0;
                        if (KV >= 2) {
                            STEP_C6_2K(0, 0, o0, o1, 0, 6, o0, o1)
                            k = 2;
#pragma nounroll
                            for (; k + 3 < KV; k += 4) {
                                STEP_C6_2K(k,     1, o0, o1, (k - 2) * 6, (k - 1) * 6, p0, p1)
                                STEP_C6_2K(k + 2, 1, p0, p1, k * 6,       (k + 1) * 6, o0, o1)
                            }
                            if (k + 1 < KV) {
                                STEP_C6_2K(k, 1, o0, o1, (k - 2) * 6, (k - 1) * 6, p0, p1)
                                MAC6_CONTIG(p0, k * 6,       a0, a1, a2, a3, a4, a5)
                                MAC6_CONTIG(p1, (k + 1) * 6, a0, a1, a2, a3, a4, a5)
                                k += 2;
                            } else {
                                MAC6_CONTIG(o0, (k - 2) * 6, a0, a1, a2, a3, a4, a5)
                                MAC6_CONTIG(o1, (k - 1) * 6, a0, a1, a2, a3, a4, a5)
                            }
                        }
                        if (k < KV) {
                            const uchar256 st_ = rg_st[k];
                            const uchar256 n0_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, o0);
                            const uchar256 gm_ = v_u8_shuffle_b(st_, cp_q, 0, tg0);
                            const uchar256 w_ = v_u8_shuffle_b(bvec + gm_, n0_ | imask0, 0, n0_);
                            MAC6_CONTIG(w_, k * 6, a0, a1, a2, a3, a4, a5)
                        }

                        const unsigned char zr = (unsigned char)((q + 1) == sentinel ? 0xff : 0);
                        const uchar256 lid = ((V_LANE_ID_8 >> 2) & 7) | zr;
                        const uchar256 rm4 = (lid ^ 4) | 0x80, rm2 = (lid ^ 2) | 0x80, rm1 = (lid ^ 1) | 0x80;
                        const rg_f6_t r05 = rg_red6(a0, a1, a2, a3, a4, a5, rm4, rm2, rm1);
                        v_f32_st_tnsr_partial((int5){n, s,     0, 0, 0}, y, r05.v0, 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 1, 0, 0, 0}, y, r05.v1, 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 2, 0, 0, 0}, y, r05.v2, 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 3, 0, 0, 0}, y, r05.v3, 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 4, 0, 0, 0}, y, r05.v4, 0, 0);
                        if (cnt >= 6) v_f32_st_tnsr_partial((int5){n, s + 5, 0, 0, 0}, y, r05.v5, 0, 0);
                    }
                } else if (cnt == 4) {
#pragma nounroll
                    for (int q = 0; q < 16; ++q) {
                        const unsigned char zq = (unsigned char)(q == sentinel ? 0xff : 0);
                        const uchar256 l0 = V_LANE_ID_8 | zq;
                        const uchar256 h = (l0 >> 5) & 1;
                        const uchar256 zm = v_u8_sel_eq_u8_b(l0 & 7, 0, (uchar256)0, (uchar256)0xff);
                        const uchar256 tc = l0 & 7;
                        const uchar256 bvec = ((l0 & 8) << 4) | v_u8_sel_grt_u8_b(tc, 1, tc << 2, (uchar256)0);
                        const uchar256 imask0 = 0x80 | (l0 & 32);
                        const uchar256 cp_q = zm & ((uchar256)(0x80 + (q << 1)) | h);
                        const int n = row_h + q;
                        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                        uchar256 tg0 = 0;
                        uchar256 n0 = 0, n1 = 0, m0 = 0, m1 = 0;
                        int5 ld = {0, n, e, 0, 0};

                        int k = 0;
                        if (KV >= 4) {
                            n0 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, n0); ld[0] += 128;
                            n1 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, n1); ld[0] += 128;
                            m0 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, m0); ld[0] += 128;
                            m1 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, m1); ld[0] += 128;
#pragma nounroll
                            for (; k + 7 < KV; k += 4) {
                                STEP_C4_1K(k + 0, 1, n0)
                                STEP_C4_1K(k + 1, 1, n1)
                                STEP_C4_1K(k + 2, 1, m0)
                                STEP_C4_1K(k + 3, 1, m1)
                            }
                            if (k + 4 < KV) {
                                STEP_C4_1K(k + 0, 1, n0)
                                STEP_C4_1K(k + 1, 0, n1)
                                STEP_C4_1K(k + 2, 0, m0)
                                STEP_C4_1K(k + 3, 0, m1)
                                STEP_C4_1K(k + 4, 0, n0)
                                k += 5;
                            } else {
                                STEP_C4_1K(k + 0, 0, n0)
                                STEP_C4_1K(k + 1, 0, n1)
                                STEP_C4_1K(k + 2, 0, m0)
                                STEP_C4_1K(k + 3, 0, m1)
                                k += 4;
                            }
                        }
#pragma nounroll
                        for (; k < KV; ++k) {
                            n0 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, n0); ld[0] += 128;
                            STEP_C4_1K(k, 0, n0)
                        }

                        const unsigned char zr = (unsigned char)((q + 1) == sentinel ? 0xff : 0);
                        const uchar256 lid = ((V_LANE_ID_8 >> 2) & 7) | zr;
                        const uchar256 rm4 = (lid ^ 4) | 0x80, rm2 = (lid ^ 2) | 0x80, rm1 = (lid ^ 1) | 0x80;
                        const float256 r03 = rg_red4(a0, a1, a2, a3, rm4, rm2, rm1);
                        v_f32_st_tnsr_partial((int5){n, s,     0, 0, 0}, y, r03.v1, 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 1, 0, 0, 0}, y, r03.v2, 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 2, 0, 0, 0}, y, r03.v3, 0, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 3, 0, 0, 0}, y, r03.v4, 0, 0);
                    }
                } else if (cnt == 3) {
#pragma nounroll
                    for (int q = 0; q < 8; ++q) {
                        const unsigned char zq = (unsigned char)(q == sentinel ? 0xff : 0);
                        const uchar256 l0 = V_LANE_ID_8 | zq;
                        const uchar256 h = (l0 >> 5) & 1;
                        const uchar256 zm = v_u8_sel_eq_u8_b(l0 & 7, 0, (uchar256)0, (uchar256)0xff);
                        const uchar256 sub = l0 & 16;
                        const uchar256 tc = l0 & 7;
                        const uchar256 bvec = ((l0 & 8) << 4) | v_u8_sel_grt_u8_b(tc, 1, tc << 2, (uchar256)0);
                        const uchar256 imask0 = 0x80 | (l0 & 32);
                        const uchar256 imask1 = 0x90 | (l0 & 32);
                        const uchar256 cp01 = zm & v_u8_sel_eq_u8_b(sub, 0, (uchar256)(0x80 + (q << 2)) | h,
                                                                            (uchar256)(0x82 + (q << 2)) | h);
                        const int n = row_h + (q << 1);
                        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0};
                        uchar256 tg0 = 0;
                        uchar256 n0 = 0, n1 = 0, m0 = 0, m1 = 0;
                        int5 ld = {0, n, e, 0, 0};

                        int k = 0;
                        if (KV >= 2) {
                            n0 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, n0); ld[0] += 128;
                            m0 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, m0); ld[1] += 1; ld[0] -= 128;
                            n1 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, n1); ld[0] += 128;
                            m1 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, m1); ld[0] += 128; ld[1] -= 1;
#pragma nounroll
                            for (; k + 3 < KV; k += 2) {
                                STEP_C3_1K(k + 0, 1, n0, n1)
                                STEP_C3_1K(k + 1, 1, m0, m1)
                            }
                            if (k + 2 < KV) {
                                STEP_C3_1K(k + 0, 1, n0, n1)
                                STEP_C3_1K(k + 1, 0, m0, m1)
                                STEP_C3_1K(k + 2, 0, n0, n1)
                                k += 3;
                            } else {
                                STEP_C3_1K(k + 0, 0, n0, n1)
                                STEP_C3_1K(k + 1, 0, m0, m1)
                                k += 2;
                            }
                        }
                        if (k < KV) {
                            n0 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, n0); ld[1] += 1;
                            n1 = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, n1);
                            STEP_C3_1K(k, 0, n0, n1)
                        }

                        const unsigned char zr = (unsigned char)((q + 1) == sentinel ? 0xff : 0);
                        const uchar256 lid = ((V_LANE_ID_8 >> 2) & 7) | zr;
                        const uchar256 rm4 = (lid ^ 4) | 0x80, rm2 = (lid ^ 2) | 0x80, rm1 = (lid ^ 1) | 0x80;
                        const rg_f6_t r05 = rg_red6(a0, a1, a2, a3, a4, a5, rm4, rm2, rm1);
                        const int64 ln = as_int64(V_LANE_ID_32);
                        const float64 out_s0 = v_f32_sel_eq_i32_b(ln, 1, r05.v3, r05.v0);
                        const float64 out_s1 = v_f32_sel_eq_i32_b(ln, 1, r05.v4, r05.v1);
                        const float64 out_s2 = v_f32_sel_eq_i32_b(ln, 1, r05.v5, r05.v2);
                        v_f32_st_tnsr_partial((int5){n, s,     0, 0, 0}, y, out_s0, 1, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 1, 0, 0, 0}, y, out_s1, 1, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 2, 0, 0, 0}, y, out_s2, 1, 0);
                    }
                } else if (cnt == 2) {
#pragma nounroll
                    for (int q = 0; q < 8; ++q) {
                        const unsigned char zq = (unsigned char)(q == sentinel ? 0xff : 0);
                        const uchar256 l0 = V_LANE_ID_8 | zq;
                        const uchar256 h = (l0 >> 5) & 1;
                        const uchar256 zm = v_u8_sel_eq_u8_b(l0 & 7, 0, (uchar256)0, (uchar256)0xff);
                        const uchar256 sub = l0 & 16;
                        const uchar256 tc = l0 & 7;
                        const uchar256 bvec = ((l0 & 8) << 4) | v_u8_sel_grt_u8_b(tc, 1, tc << 2, (uchar256)0);
                        const uchar256 imask0 = 0x80 | (l0 & 32);
                        const uchar256 imask1 = 0x90 | (l0 & 32);
                        const uchar256 cp01 = zm & v_u8_sel_eq_u8_b(sub, 0, (uchar256)(0x80 + (q << 2)) | h,
                                                                            (uchar256)(0x82 + (q << 2)) | h);
                        const int n = row_h + (q << 1);
                        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                        uchar256 tg0 = 0, tg1 = 0;
                        uchar256 o0 = 0, o1 = 0, o2 = 0, o3 = 0;
                        uchar256 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                        int5 ld = {0, n, e, 0, 0};

                        int k = 0;
                        if (KV >= 2) {
                            STEP_C2_2K(0, 0, o0, o1, o2, o3, 0, 2, o0, o1, o2, o3)
                            k = 2;
#pragma nounroll
                            for (; k + 3 < KV; k += 4) {
                                STEP_C2_2K(k,     1, o0, o1, o2, o3, (k - 2) << 1, (k - 1) << 1, p0, p1, p2, p3)
                                STEP_C2_2K(k + 2, 1, p0, p1, p2, p3, k << 1,       (k + 1) << 1, o0, o1, o2, o3)
                            }
                            if (k + 1 < KV) {
                                STEP_C2_2K(k, 1, o0, o1, o2, o3, (k - 2) << 1, (k - 1) << 1, p0, p1, p2, p3)
                                MAC2_CONTIG(p0, k << 1,       a0, a2) MAC2_CONTIG(p1, k << 1,       a1, a3)
                                MAC2_CONTIG(p2, (k + 1) << 1, a0, a2) MAC2_CONTIG(p3, (k + 1) << 1, a1, a3)
                                k += 2;
                            } else {
                                MAC2_CONTIG(o0, (k - 2) << 1, a0, a2) MAC2_CONTIG(o1, (k - 2) << 1, a1, a3)
                                MAC2_CONTIG(o2, (k - 1) << 1, a0, a2) MAC2_CONTIG(o3, (k - 1) << 1, a1, a3)
                            }
                        }
                        if (k < KV) {
                            const uchar256 st_ = rg_st[k];
                            const uchar256 n0_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, o0); ld[1] += 1;
                            const uchar256 n1_ = v_u8_ld_tnsr_partial_b(ld, packed, 127, 0, UNPK4, o1);
                            const uchar256 tr_ = bvec + v_u8_shuffle_b(st_, cp01, 0, tg0);
                            const uchar256 w0_ = v_u8_shuffle_b(tr_, n0_ | imask0, 0, n0_);
                            const uchar256 w1_ = v_u8_shuffle_b(tr_, n1_ | imask1, 0, n1_);
                            MAC2_CONTIG(w0_, k << 1, a0, a2) MAC2_CONTIG(w1_, k << 1, a1, a3)
                        }

                        const unsigned char zr = (unsigned char)((q + 1) == sentinel ? 0xff : 0);
                        const uchar256 lid = ((V_LANE_ID_8 >> 2) & 7) | zr;
                        const uchar256 rm4 = (lid ^ 4) | 0x80, rm2 = (lid ^ 2) | 0x80, rm1 = (lid ^ 1) | 0x80;
                        const float256 r03 = rg_red4(a0, a1, a2, a3, rm4, rm2, rm1);
                        const int64 ln = as_int64(V_LANE_ID_32);
                        const float64 out_s0 = v_f32_sel_eq_i32_b(ln, 1, r03.v2, r03.v1);
                        const float64 out_s1 = v_f32_sel_eq_i32_b(ln, 1, r03.v4, r03.v3);
                        v_f32_st_tnsr_partial((int5){n, s,     0, 0, 0}, y, out_s0, 1, 0);
                        v_f32_st_tnsr_partial((int5){n, s + 1, 0, 0, 0}, y, out_s1, 1, 0);
                    }
                } else {
#pragma nounroll
                    for (int q = 0; q < 4; ++q) {
                        const unsigned char zq = (unsigned char)(q == sentinel ? 0xff : 0);
                        const uchar256 l0 = V_LANE_ID_8 | zq;
                        const uchar256 h = (l0 >> 5) & 1;
                        const uchar256 zm = v_u8_sel_eq_u8_b(l0 & 7, 0, (uchar256)0, (uchar256)0xff);
                        const uchar256 sub = l0 & 16;
                        const uchar256 tc = l0 & 7;
                        const uchar256 bvec = ((l0 & 8) << 4) | v_u8_sel_grt_u8_b(tc, 1, tc << 2, (uchar256)0);
                        const uchar256 imask0 = 0x80 | (l0 & 32);
                        const uchar256 imask1 = 0x90 | (l0 & 32);
                        const uchar256 cp01 = zm & v_u8_sel_eq_u8_b(sub, 0, (uchar256)(0x80 + (q << 3)) | h,
                                                                            (uchar256)(0x82 + (q << 3)) | h);
                        const uchar256 cp23 = zm & v_u8_sel_eq_u8_b(sub, 0, (uchar256)(0x84 + (q << 3)) | h,
                                                                            (uchar256)(0x86 + (q << 3)) | h);
                        const int n = row_h + (q << 2);
                        float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
                        uchar256 tg0 = 0, tg1 = 0;
                        uchar256 o0 = 0, o1 = 0, o2 = 0, o3 = 0;
                        uchar256 p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                        int5 ld = {0, n, e, 0, 0};

                        minifloat256 xa = rg_x[0];
                        STEP_C1_PP(0, 0, o0, o1, o2, o3, xa, o0, o1, o2, o3)
                        int k = 1;
#pragma nounroll
                        for (; k + 3 < KV; k += 4) {
                            const minifloat256 xb = rg_x[k];
                            STEP_C1_PP(k,     1, o0, o1, o2, o3, xa, p0, p1, p2, p3)
                            const minifloat256 xc = rg_x[k + 1];
                            STEP_C1_PP(k + 1, 1, p0, p1, p2, p3, xb, o0, o1, o2, o3)
                            const minifloat256 xd = rg_x[k + 2];
                            STEP_C1_PP(k + 2, 1, o0, o1, o2, o3, xc, p0, p1, p2, p3)
                            xa = rg_x[k + 3];
                            STEP_C1_PP(k + 3, 1, p0, p1, p2, p3, xd, o0, o1, o2, o3)
                        }
#pragma nounroll
                        for (; k < KV; ++k) {
                            const minifloat256 xb = rg_x[k];
                            STEP_C1_PP(k, 1, o0, o1, o2, o3, xa, p0, p1, p2, p3)
                            o0 = p0; o1 = p1; o2 = p2; o3 = p3; xa = xb;
                        }
                        MAC1(o0, xa, a0); MAC1(o1, xa, a1); MAC1(o2, xa, a2); MAC1(o3, xa, a3);

                        const unsigned char zr = (unsigned char)((q + 1) == sentinel ? 0xff : 0);
                        const uchar256 lid = ((V_LANE_ID_8 >> 2) & 7) | zr;
                        const uchar256 rm4 = (lid ^ 4) | 0x80, rm2 = (lid ^ 2) | 0x80, rm1 = (lid ^ 1) | 0x80;
                        const float256 r03 = rg_red4(a0, a1, a2, a3, rm4, rm2, rm1);
                        const int64 ln = as_int64(V_LANE_ID_32);
                        float64 out4 = v_f32_sel_eq_i32_b(ln, 1, r03.v2, r03.v1);
                        out4 = v_f32_sel_eq_i32_b(ln, 2, r03.v3, out4);
                        out4 = v_f32_sel_eq_i32_b(ln, 3, r03.v4, out4);
                        v_f32_st_tnsr_partial((int5){n, s, 0, 0, 0}, y, out4, 3, 0);
                    }
                }
            }
        }
        s += cnt;
        if (s < used) e_raw = s_i32_ld_g((__global__ int*)gen_addr((int5){1 + s, 0, 0, 0, 0}, plan));
    }
}
