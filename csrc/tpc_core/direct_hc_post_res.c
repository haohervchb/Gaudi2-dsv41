// Direct-SCAL Standalone TPC-C Kernel: 4-Stream Hyper-Connection Post + Doubly-Stochastic Residual Mix.
//
// Exact DeepSeek-V4.1-Flash math (verified against pf_hc_post.c and engine_snap/model.py:Block.hc_post):
//   If fold_dq == 1: y_f32[r, d] = bf16_round(fp32(y_in[r, d]) * (swb[d] * sa[r]))
//   Else:            y_f32[r, d] = fp32(y_in[r, d])
//   x_next[r, j, d] = bf16(y_f32[r, d] * post[r, j] +
//                          (((res[r,0,d]*comb[r,0,j] + res[r,1,d]*comb[r,1,j])
//                            + res[r,2,d]*comb[r,2,j]) + res[r,3,d]*comb[r,3,j]))
//
// Zero-shuffle interleaved v_convert_bf16_to_f32_all_b + optional n_parts row-splitting for 100% 24-TPC
// saturation even at C1 decode (R=6, n_parts=4 -> 24 work items)!
//
// Tensors (dim 0 fastest):
//   0 y_in      BF16 [D, R]       sublayer output (or raw MME output when fold_dq=1)
//   1 sa        F32  [1, R]       row activation scale (unread when fold_dq=0)
//   2 swb       F32  [D]          pre-interleaved [even 64, odd 64] per 128 cols weight scales (unread when fold_dq=0)
//   3 residual  BF16 [D, 4, R]    incoming 4-stream residual
//   4 post      F32  [4, R]       HC post weights [j=dst, r]
//   5 comb      F32  [4, 4, R]    HC Sinkhorn mix [j=dst, i=src, r] (PyTorch [R, 4(i), 4(j)])
//   6 x_next    BF16 [D, 4, R]    updated 4-stream residual
// Scalar SRFs:
//   S0 int flags    (bit 0: fold_dq [0=BF16 direct, 1=fold sa*swb dequant on y_in])
//   S1 int n_parts  (column partitions per row >= 1; e.g. 4 for C1 R=6 -> grid R*4=24, 1 for R>=24)
// Index space: dim 1 = item [0 .. R * n_parts) -> DirectPlan::add_tpc(isa, tensors, srfs, R * n_parts, 24).
#pragma clang fp contract(off)

#include "direct_math.h"

void main(tensor y_in, tensor sa, tensor swb, tensor residual, tensor post, tensor comb, tensor x_next,
          int flags, int n_parts) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(y_in, 0);
    const int n_tiles256 = D >> 8;  // D=5120 -> 20 tiles of 256 BF16 elements
    const int fold_dq = flags & 1;
    const int parts = (n_parts > 1) ? n_parts : 1;

    int prev_r = -1;
    float q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c[16] = {0.0f};
    float64 a_sc = 1.0f;

    for (int item = start[1]; item < end[1]; ++item) {
        const int r = (parts == 1) ? item : (item / parts);
        const int part = (parts == 1) ? 0 : (item - r * parts);
        const int t_beg = (n_tiles256 * part) / parts;
        const int t_end = (n_tiles256 * (part + 1)) / parts;

        if (r != prev_r) {
#pragma loop_unroll(4)
            for (int j = 0; j < 4; ++j) {
                q[j] = s_f32_ld_g((__global__ float*)gen_addr((int5){j, r, 0, 0, 0}, post));
#pragma loop_unroll(4)
                for (int i = 0; i < 4; ++i) {
                    c[4 * i + j] = s_f32_ld_g((__global__ float*)gen_addr((int5){j, i, r, 0, 0}, comb));
                }
            }
            if (fold_dq) {
                a_sc = v_broadcast_element_f32(v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, sa), 0);
            }
            prev_r = r;
        }

#pragma nounroll
        for (int t = t_beg; t < t_end; ++t) {
            const int c0 = t << 8;
            const int c1 = c0 + 128;

            float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in));
            float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in));
            if (fold_dq) {
                const float64 w0e = v_f32_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, swb) * a_sc;
                const float64 w0o = v_f32_ld_tnsr_b((int5){c0 + 64, 0, 0, 0, 0}, swb) * a_sc;
                const float64 w1e = v_f32_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, swb) * a_sc;
                const float64 w1o = v_f32_ld_tnsr_b((int5){c1 + 64, 0, 0, 0, 0}, swb) * a_sc;
                h0.v1 = h0.v1 * w0e;
                h0.v2 = h0.v2 * w0o;
                h1.v1 = h1.v1 * w1e;
                h1.v2 = h1.v2 * w1o;
                h0 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h0));
                h1 = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(h1));
            }

            float64_pair_t s0[4], s1[4];
#pragma loop_unroll(4)
            for (int i = 0; i < 4; ++i) {
                s0[i] = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c0, i, r, 0, 0}, residual));
                s1[i] = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c1, i, r, 0, 0}, residual));
            }

#define HC_POST_STORE_J(j)                                                                                          \
            {                                                                                                       \
                float64_pair_t o0, o1;                                                                              \
                o0.v1 = v_f32_mac_b(h0.v1, q[j], v_f32_mac_b(s0[3].v1, c[12 + j], v_f32_mac_b(s0[2].v1, c[8 + j], v_f32_mac_b(s0[1].v1, c[4 + j], s0[0].v1 * c[j])))); \
                o0.v2 = v_f32_mac_b(h0.v2, q[j], v_f32_mac_b(s0[3].v2, c[12 + j], v_f32_mac_b(s0[2].v2, c[8 + j], v_f32_mac_b(s0[1].v2, c[4 + j], s0[0].v2 * c[j])))); \
                o1.v1 = v_f32_mac_b(h1.v1, q[j], v_f32_mac_b(s1[3].v1, c[12 + j], v_f32_mac_b(s1[2].v1, c[8 + j], v_f32_mac_b(s1[1].v1, c[4 + j], s1[0].v1 * c[j])))); \
                o1.v2 = v_f32_mac_b(h1.v2, q[j], v_f32_mac_b(s1[3].v2, c[12 + j], v_f32_mac_b(s1[2].v2, c[8 + j], v_f32_mac_b(s1[1].v2, c[4 + j], s1[0].v2 * c[j])))); \
                v_bf16_st_tnsr((int5){c0, j, r, 0, 0}, x_next, v_convert_f32_to_bf16_all_b(o0));                    \
                v_bf16_st_tnsr((int5){c1, j, r, 0, 0}, x_next, v_convert_f32_to_bf16_all_b(o1));                    \
            }
            HC_POST_STORE_J(0)
            HC_POST_STORE_J(1)
            HC_POST_STORE_J(2)
            HC_POST_STORE_J(3)
#undef HC_POST_STORE_J
        }
    }
}
