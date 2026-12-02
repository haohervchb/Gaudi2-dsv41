// Direct-SCAL Standalone TPC-C Kernel: Online FlashMLA Log-Sum-Exp Merge for 4-GPU CP4 Ring-Attention Prefill.
//
// Merges an accumulated attention state (O_acc, m_acc, l_acc) with an incoming remote ring-chunk state
// (O_new, m_new, l_new) in SRAM or HBM (safe for in-place aliasing o_out == o_acc, m_out == m_acc, l_out == l_acc):
//
//   Normalized mode (flags & 1 == 0, default):
//     m_out = max(m_acc, m_new)
//     t_acc = l_acc * exp(m_acc - m_out),  t_new = l_new * exp(m_new - m_out)
//     l_out = t_acc + t_new
//     O_out = (O_acc * t_acc + O_new * t_new) / l_out
//
//   Unnormalized mode (flags & 1 == 1):
//     m_out = max(m_acc, m_new)
//     e_acc = exp(m_acc - m_out),  e_new = exp(m_new - m_out)
//     l_out = l_acc * e_acc + l_new * e_new
//     O_out = O_acc * e_acc + O_new * e_new
//
// Fully guards empty/causally-masked chunks (l_acc <= 0 or l_new <= 0, avoiding -inf - (-inf) = NaN and
// skipping reads of empty buffers so uninitialized O buffers cannot poison O_out).
// Supports independent BF16/F32 precision on o_acc, o_new, and o_out (e.g. F32 local o_acc + BF16 ring o_new!).
// Supports any D % 64 == 0 (DSv4.1-Flash D = 512, V3 MLA D = 128).
//
// Tensors (dim 0 fastest):
//   0 o_acc  F32 or BF16 [D, Rows]   running attention output accumulator
//   1 m_acc  F32         [1, Rows]   running row max
//   2 l_acc  F32         [1, Rows]   running sum-exp denominator (0 for empty)
//   3 o_new  F32 or BF16 [D, Rows]   incoming ring-chunk attention output
//   4 m_new  F32         [1, Rows]   incoming ring-chunk row max
//   5 l_new  F32         [1, Rows]   incoming ring-chunk sum-exp denominator (0 for empty)
//   6 o_out  F32 or BF16 [D, Rows]   merged output (may alias o_acc)
//   7 m_out  F32         [1, Rows]   merged row max (may alias m_acc)
//   8 l_out  F32         [1, Rows]   merged sum-exp denominator (may alias l_acc)
// Scalar SRFs:
//   S0 int flags (bit 0: unnormalized_o; bit 1: acc_is_bf16; bit 2: new_is_bf16; bit 3: out_is_bf16)
// Index space: dim 1 = row [0..Rows) -> DirectPlan::add_tpc(isa, tensors, srfs, Rows, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor o_acc, tensor m_acc, tensor l_acc,
          tensor o_new, tensor m_new, tensor l_new,
          tensor o_out, tensor m_out, tensor l_out,
          int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(o_out, 0);
    const int unnorm = flags & 1;
    const int acc_bf16 = (flags >> 1) & 1;
    const int new_bf16 = (flags >> 2) & 1;
    const int out_bf16 = (flags >> 3) & 1;
    const int all_bf16 = acc_bf16 && new_bf16 && out_bf16 && ((D & 127) == 0);

    const float64 v_ninf = as_float64((int64)0xff800000);

    for (int row = start[1]; row < end[1]; ++row) {
        const int5 rc = {0, row, 0, 0, 0};
        const float ma = s_f32_ld_g((__global__ float*)gen_addr(rc, m_acc));
        const float la = s_f32_ld_g((__global__ float*)gen_addr(rc, l_acc));
        const float mn = s_f32_ld_g((__global__ float*)gen_addr(rc, m_new));
        const float ln = s_f32_ld_g((__global__ float*)gen_addr(rc, l_new));

        const int has_a = (la > 0.0f);
        const int has_n = (ln > 0.0f);

        float64 m_out_v = v_ninf;
        float64 l_out_v = 0.0f;
        float64 w_acc = 0.0f;
        float64 w_new = 0.0f;

        if (has_a && has_n) {
            const float mo = (ma >= mn) ? ma : mn;
            m_out_v = (float64)mo;
            const float64 ea = dm_exp_f32((float64)(ma - mo));
            const float64 en = dm_exp_f32((float64)(mn - mo));
            const float64 ta = (float64)la * ea;
            const float64 tn = (float64)ln * en;
            l_out_v = ta + tn;
            if (unnorm) {
                w_acc = ea;
                w_new = en;
            } else {
                const float64 inv_l = dm_rcp(v_f32_max_b(l_out_v, 1.0e-30f));
                w_acc = ta * inv_l;
                w_new = tn * inv_l;
            }
        } else if (has_a) {
            m_out_v = (float64)ma;
            l_out_v = (float64)la;
            w_acc = 1.0f;
            w_new = 0.0f;
        } else if (has_n) {
            m_out_v = (float64)mn;
            l_out_v = (float64)ln;
            w_acc = 0.0f;
            w_new = 1.0f;
        }

        v_f32_st_tnsr_partial(rc, m_out, m_out_v, 0, 0);
        v_f32_st_tnsr_partial(rc, l_out, l_out_v, 0, 0);

        if (all_bf16) {
            // Fast zero-shuffle interleaved BF16 path
#pragma nounroll
            for (int c0 = 0; c0 < D; c0 += 128) {
                const int5 d0 = {c0, row, 0, 0, 0};
                float64 ev = 0.0f;
                float64 od = 0.0f;
                if (has_a) {
                    const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(d0, o_acc));
                    ev = a.v1 * w_acc;
                    od = a.v2 * w_acc;
                }
                if (has_n) {
                    const float64_pair_t n = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(d0, o_new));
                    ev = v_f32_mac_b(n.v1, w_new, ev);
                    od = v_f32_mac_b(n.v2, w_new, od);
                }
                float64_pair_t out_p;
                out_p.v1 = ev;
                out_p.v2 = od;
                v_bf16_st_tnsr(d0, o_out, v_convert_f32_to_bf16_all_b(out_p));
            }
        } else {
            // General mixed/F32 linear path (supports any D % 64 == 0)
#pragma nounroll
            for (int c0 = 0; c0 < D; c0 += 128) {
                const int has_hi = (c0 + 64 < D);
                const int5 d0 = {c0, row, 0, 0, 0};
                const int5 d1 = {c0 + 64, row, 0, 0, 0};
                float64 r0 = 0.0f;
                float64 r1 = 0.0f;

                if (has_a) {
                    if (acc_bf16) {
                        const bfloat128 ba = has_hi
                            ? v_bf16_ld_tnsr_b(d0, o_acc)
                            : v_bf16_ld_tnsr_partial_b(d0, o_acc, 63, 0, 0, (bfloat128)0);
                        const float128 fa = convert_bfloat128_to_float128(ba, SW_LINEAR);
                        r0 = fa.v1 * w_acc;
                        r1 = fa.v2 * w_acc;
                    } else {
                        r0 = v_f32_ld_tnsr_b(d0, o_acc) * w_acc;
                        if (has_hi) r1 = v_f32_ld_tnsr_b(d1, o_acc) * w_acc;
                    }
                }

                if (has_n) {
                    if (new_bf16) {
                        const bfloat128 bn = has_hi
                            ? v_bf16_ld_tnsr_b(d0, o_new)
                            : v_bf16_ld_tnsr_partial_b(d0, o_new, 63, 0, 0, (bfloat128)0);
                        const float128 fn = convert_bfloat128_to_float128(bn, SW_LINEAR);
                        r0 = v_f32_mac_b(fn.v1, w_new, r0);
                        r1 = v_f32_mac_b(fn.v2, w_new, r1);
                    } else {
                        r0 = v_f32_mac_b(v_f32_ld_tnsr_b(d0, o_new), w_new, r0);
                        if (has_hi) r1 = v_f32_mac_b(v_f32_ld_tnsr_b(d1, o_new), w_new, r1);
                    }
                }

                if (out_bf16) {
                    if (has_hi) {
                        v_bf16_st_tnsr(d0, o_out, dm_f32_pair_to_bf16_linear(r0, r1));
                    } else {
                        v_bf16_st_tnsr_partial(d0, o_out, dm_f32_to_bf16_lo64(r0), 63, 0);
                    }
                } else {
                    v_f32_st_tnsr(d0, o_out, r0);
                    if (has_hi) v_f32_st_tnsr(d1, o_out, r1);
                }
            }
        }
    }
}
