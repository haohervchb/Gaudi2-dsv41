// Direct-SCAL Standalone TPC-C Kernel: DSpark MTP-0 Input Fusion & MTP-2 Markov Head / Confidence Glue.
//
// Exact DeepSeek-V4.1-Flash DSpark math (verified against engine_snap/model.py:DSparkBlock & Transformer._core
// and .ep4w mtp.{0..2} / draft_head_32k / draft_markov_32k tensors):
//
//   Mode 0 (MTP-0 Target Hidden Fusion + FP8 Quant, for mtp.0.f8.main_proj [5120, 15360]):
//     - Computes 4-stream mean h_k = bf16(0.25 * sum_{s=0..3} x_k[:, s, r]) for target layers L37, L38, L39
//       (or reads pre-averaged [D, R] if flags & 16), concatenates [h37 | h38 | h39] ([3*D = 15360, R]),
//       and emits per-row dynamic FP8 E4M3-143 + F32 scale (pow2_scale if flags & 1, else linear)!
//
//   Mode 1 (MTP-2 Markov Embedding Gather + Optional 32K Shortlist Vocab Remap):
//     - Reads prev_tok_ids[r]; if flags & 8, remaps shortlist idx -> global_id = vocab_ids[idx] and stores
//       global_id to out_aux1[r]; gathers BF16 markov_embed[256, r] = markov_embed_table[:, global_id]
//       ready for draft_markov_32k [32768, 256] or mtp.2.markov_head.head [V_shard, 256] MME GEMM!
//
//   Mode 2 (MTP-2 Fused Markov Bigram Logits Add + Pure-VRF Argmax):
//     - Fuses combined[v, r] = draft_logits[v, r] + logits_bias[v, r] (BF16 or F32 independently!)
//       with exact lowest-index pure-VRF argmax -> (max_val[n_parts, r], argmax[n_parts, r]),
//       with optional write-back of combined[v, r] (flags & 4). Supports V = 32768 (32K shortlist),
//       V = 32320 (TP4 full-vocab shard), or any V >= 1, plus n_parts splitting for 24-TPC C1 saturation!
//
//   Mode 3 (MTP-2 Confidence Head Dot Product, DSparkConfidenceHead.forward):
//     - Computes F32 scalar conf[r] = dot(x_hidden[5120, r], conf_proj[0..5119])
//                                   + dot(markov_embed[256, r], conf_proj[5120..5375])!
//
// Tensors (dim 0 fastest; mode-specific bindings, unused slots may pass dummy descriptors):
//   0 t_a       Mode0: h37 BF16 [D,4,R]/[D,R] | Mode1: markov_emb_tab BF16 [256,V] | Mode2: draft_logits BF16/F32 [V,R] | Mode3: x_hidden BF16 [D,R]
//   1 t_b       Mode0: h38 BF16 [D,4,R]/[D,R] | Mode1: tok_ids_in I32 [R]          | Mode2: logits_bias BF16/F32 [V,R]  | Mode3: markov_emb BF16 [256,R]
//   2 t_c       Mode0: h39 BF16 [D,4,R]/[D,R] | Mode1: vocab_ids I32 [32768]       | Mode2: unused                      | Mode3: conf_proj F32 [D+256]
//   3 out_main  Mode0: main_fp8 F8 [3*D,R]    | Mode1: markov_emb_out BF16 [256,R] | Mode2: combined_out BF16/F32 [V,R] | Mode3: conf_out F32 [1,R]
//   4 out_aux1  Mode0: main_scale F32 [1,R]   | Mode1: global_tok_out I32 [R]      | Mode2: max_val_out F32 [n_parts,R] | Mode3: unused
//   5 out_aux2  Mode0/1/3: unused             | Mode2: argmax_out I32 [n_parts,R]
// Scalar SRFs:
//   S0 int mode     (0=mtp0_fuse_quant, 1=mtp2_markov_gather, 2=mtp2_logits_add_argmax, 3=mtp2_confidence)
//   S1 int flags
//        Mode 0: bit 0 = use_pow2_scale (1=dense_fp8 pow2_scale); bit 4 = inputs_already_averaged (2D [D,R])
//        Mode 1: bit 3 = remap_shortlist_ids (via vocab_ids -> global_tok_out); bit 4 = remap_only_skip_gather
//        Mode 2: bit 0 = draft_is_f32; bit 1 = bias_is_f32; bit 2 = write_combined_out
//        Mode 3: reserved (0)
//   S2 int n_parts  (>= 1; used in Mode 2 to split V across 24 TPCs at C1 R=1..6; ignored in Modes 0/1/3)
// Index space:
//   Modes 0, 1, 3: dim 1 = r [0..R)
//   Mode 2:        dim 1 = item [0..R * n_parts)
#pragma clang fp contract(off)

#include "direct_math.h"

#define MTP0_MAX_TILES128 120  // 120 * 128 = 15360 = 3 * 5120 BF16 = 30 KiB VLM (Large-VLM = 80 KiB!)

__local__ bfloat128 mtp0_cat_vlm[MTP0_MAX_TILES128];

static inline float64 mtp_avg4_stream(tensor src, int c, int r, int pre_avg, int base_tile, int t) {
    float64_pair_t p;
    if (pre_avg) {
        const bfloat128 v = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, src);
        mtp0_cat_vlm[base_tile + t] = v;
        p = v_convert_bf16_to_f32_all_b(v);
    } else {
        const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 0, r, 0, 0}, src));
        const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 1, r, 0, 0}, src));
        const float64_pair_t s2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 2, r, 0, 0}, src));
        const float64_pair_t s3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){c, 3, r, 0, 0}, src));
        p.v1 = ((s0.v1 + s1.v1) + (s2.v1 + s3.v1)) * 0.25f;
        p.v2 = ((s0.v2 + s1.v2) + (s2.v2 + s3.v2)) * 0.25f;
        const bfloat128 bv = v_convert_f32_to_bf16_all_b(p);
        mtp0_cat_vlm[base_tile + t] = bv;
        p = v_convert_bf16_to_f32_all_b(bv);
    }
    return v_f32_max_b(v_f32_abs_b(p.v1), v_f32_abs_b(p.v2));
}

void main(tensor t_a, tensor t_b, tensor t_c,
          tensor out_main, tensor out_aux1, tensor out_aux2,
          int mode, int flags, int n_parts) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    if (mode == 0) {
        // ---- Mode 0: MTP-0 3-Layer Target Hidden Mean + Concat [15360, R] + FP8 Quant ----
        const int D = get_dim_size(t_a, 0);
        const int tiles_per_layer = D >> 7;        // 40 for D=5120
        const int total_tiles = tiles_per_layer * 3;  // 120 for 3*D=15360
        const int use_pow2 = flags & 1;
        const int pre_avg = (flags >> 4) & 1;

        for (int r = start[1]; r < end[1]; ++r) {
            float64 mx = 0.0f;
#pragma nounroll
            for (int t = 0; t < tiles_per_layer; ++t) {
                const int c = t << 7;
                mx = v_f32_max_b(mx, mtp_avg4_stream(t_a, c, r, pre_avg, 0, t));
                mx = v_f32_max_b(mx, mtp_avg4_stream(t_b, c, r, pre_avg, tiles_per_layer, t));
                mx = v_f32_max_b(mx, mtp_avg4_stream(t_c, c, r, pre_avg, tiles_per_layer << 1, t));
            }
            const float64 amax = dm_row_max(mx);
            const float64_pair_t sc_p = use_pow2 ? dm_pow2_scale(amax) : dm_linear_scale(amax, 1.0e-30f);
            const float64 inv_s = sc_p.v2;
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_aux1, sc_p.v1, 0, 0);

            int t = 0;
#pragma nounroll
            for (; t + 1 < total_tiles; t += 2) {
                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(mtp0_cat_vlm[t]);
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(mtp0_cat_vlm[t + 1]);
                const float64 e0 = v_f32_max_b(v_f32_min_b(p0.v1 * inv_s, 240.0f), -240.0f);
                const float64 o0 = v_f32_max_b(v_f32_min_b(p0.v2 * inv_s, 240.0f), -240.0f);
                const float64 e1 = v_f32_max_b(v_f32_min_b(p1.v1 * inv_s, 240.0f), -240.0f);
                const float64 o1 = v_f32_max_b(v_f32_min_b(p1.v2 * inv_s, 240.0f), -240.0f);
                v_f8_st_tnsr((int5){t << 7, r, 0, 0, 0}, out_main, dm_f32_interleaved_to_f8_256(e0, o0, e1, o1));
            }
            if (t < total_tiles) {
                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(mtp0_cat_vlm[t]);
                const float64 e0 = v_f32_max_b(v_f32_min_b(p0.v1 * inv_s, 240.0f), -240.0f);
                const float64 o0 = v_f32_max_b(v_f32_min_b(p0.v2 * inv_s, 240.0f), -240.0f);
                v_f8_st_tnsr_partial((int5){t << 7, r, 0, 0, 0}, out_main,
                                     dm_f32_interleaved_to_f8_lo128(e0, o0), 127, 0);
            }
        }
    } else if (mode == 1) {
        // ---- Mode 1: MTP-2 Markov Embedding Gather (+ Optional 32K Shortlist Vocab Remap) ----
        const int remap = (flags >> 3) & 1;
        const int skip_gather = (flags >> 4) & 1;
        const int M_dim = skip_gather ? 0 : get_dim_size(t_a, 0);  // 256

        for (int r = start[1]; r < end[1]; ++r) {
            int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, t_b));
            if (remap) {
                tok = s_i32_ld_g((__global__ int*)gen_addr((int5){tok, 0, 0, 0, 0}, t_c));
                s_i32_st_g((__global__ int*)gen_addr((int5){r, 0, 0, 0, 0}, out_aux1), tok);
            }
            if (!skip_gather) {
#pragma nounroll
                for (int c = 0; c < M_dim; c += 128) {
                    v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, out_main,
                                   v_bf16_ld_tnsr_b((int5){c, tok, 0, 0, 0}, t_a));
                }
            }
        }
    } else if (mode == 2) {
        // ---- Mode 2: MTP-2 Fused Markov Bigram Logits Add + Pure-VRF Argmax ----
        const int V = get_dim_size(t_a, 0);
        const int draft_f32 = flags & 1;
        const int bias_f32 = (flags >> 1) & 1;
        const int write_comb = (flags >> 2) & 1;
        const int parts = (n_parts > 1) ? n_parts : 1;

        const float64 v_ninf = as_float64((int64)0xff800000);
        const int64 v_imax = (int64)0x7fffffff;
        const int64 lane64 = as_int64(read_lane_id_4b_b());
        const int64 lane2x = lane64 << 1;

        const int n_blks = (V + 127) >> 7;
        for (int item = start[1]; item < end[1]; ++item) {
            const int r = (parts == 1) ? item : (item / parts);
            const int part = (parts == 1) ? 0 : (item - r * parts);
            const int c_beg = ((n_blks * part) / parts) << 7;
            const int c_end_raw = ((n_blks * (part + 1)) / parts) << 7;
            const int c_end = (c_end_raw < V) ? c_end_raw : V;

            float64 bv0 = v_ninf, bv1 = v_ninf;
            int64 bi0 = v_imax, bi1 = v_imax;

            if (c_beg < c_end) {
                if (!draft_f32 && !bias_f32) {
                    // Fast zero-shuffle interleaved BF16 + BF16 path
#pragma nounroll
                    for (int c = c_beg; c < c_end; c += 128) {
                        const int rem = c_end - c;
                        const int full = (rem >= 128);
                        const int5 coord = {c, r, 0, 0, 0};
                        const bfloat128 la = full ? v_bf16_ld_tnsr_b(coord, t_a)
                                                  : v_bf16_ld_tnsr_partial_b(coord, t_a, rem - 1, 0, 0, (bfloat128)0);
                        const bfloat128 lb = full ? v_bf16_ld_tnsr_b(coord, t_b)
                                                  : v_bf16_ld_tnsr_partial_b(coord, t_b, rem - 1, 0, 0, (bfloat128)0);
                        const float64_pair_t fa = v_convert_bf16_to_f32_all_b(la);
                        const float64_pair_t fb = v_convert_bf16_to_f32_all_b(lb);
                        float64 ev = fa.v1 + fb.v1;
                        float64 od = fa.v2 + fb.v2;
                        if (write_comb) {
                            float64_pair_t op;
                            op.v1 = ev; op.v2 = od;
                            const bfloat128 bo = v_convert_f32_to_bf16_all_b(op);
                            if (full) v_bf16_st_tnsr(coord, out_main, bo);
                            else v_bf16_st_tnsr_partial(coord, out_main, bo, rem - 1, 0);
                        }
                        const int64 ce = (int64)c + lane2x;
                        const int64 co = ce + 1;
                        if (!full) {
                            ev = v_f32_mov_vb(ev, 0, v_ninf, v_i32_cmp_less_b(ce, c_end), 0);
                            od = v_f32_mov_vb(od, 0, v_ninf, v_i32_cmp_less_b(co, c_end), 0);
                        }
                        if (c == c_beg) {
                            bv0 = ev; bi0 = full ? ce : v_i32_mov_vb(ce, 0, v_imax, v_i32_cmp_less_b(ce, c_end), 0);
                            bv1 = od; bi1 = full ? co : v_i32_mov_vb(co, 0, v_imax, v_i32_cmp_less_b(co, c_end), 0);
                        } else {
                            bi0 = v_i32_sel_grt_f32_b(ev, bv0, ce, bi0);
                            bv0 = v_f32_max_b(bv0, ev);
                            bi1 = v_i32_sel_grt_f32_b(od, bv1, co, bi1);
                            bv1 = v_f32_max_b(bv1, od);
                        }
                    }
                } else {
                    // General F32/BF16 mixed linear path (handles any V)
#pragma nounroll
                    for (int c = c_beg; c < c_end; c += 128) {
                        const int rem = c_end - c;
                        const int full = (rem >= 128);
                        const int rem_lo = (rem >= 64) ? 64 : rem;
                        const int rem_hi = (rem > 64) ? ((rem >= 128) ? 64 : (rem - 64)) : 0;
                        const int5 c0 = {c, r, 0, 0, 0};
                        const int5 c1 = {c + 64, r, 0, 0, 0};

                        float64 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
                        if (draft_f32) {
                            a0 = (rem_lo == 64) ? v_f32_ld_tnsr_b(c0, t_a)
                                                : v_f32_ld_tnsr_partial_b(c0, t_a, rem_lo - 1, 0, 0, 0.0f);
                            if (rem_hi > 0) {
                                a1 = (rem_hi == 64) ? v_f32_ld_tnsr_b(c1, t_a)
                                                    : v_f32_ld_tnsr_partial_b(c1, t_a, rem_hi - 1, 0, 0, 0.0f);
                            }
                        } else {
                            const bfloat128 la = full ? v_bf16_ld_tnsr_b(c0, t_a)
                                                      : v_bf16_ld_tnsr_partial_b(c0, t_a, rem - 1, 0, 0, (bfloat128)0);
                            const float128 fa = convert_bfloat128_to_float128(la, SW_LINEAR);
                            a0 = fa.v1; a1 = fa.v2;
                        }
                        if (bias_f32) {
                            b0 = (rem_lo == 64) ? v_f32_ld_tnsr_b(c0, t_b)
                                                : v_f32_ld_tnsr_partial_b(c0, t_b, rem_lo - 1, 0, 0, 0.0f);
                            if (rem_hi > 0) {
                                b1 = (rem_hi == 64) ? v_f32_ld_tnsr_b(c1, t_b)
                                                    : v_f32_ld_tnsr_partial_b(c1, t_b, rem_hi - 1, 0, 0, 0.0f);
                            }
                        } else {
                            const bfloat128 lb = full ? v_bf16_ld_tnsr_b(c0, t_b)
                                                      : v_bf16_ld_tnsr_partial_b(c0, t_b, rem - 1, 0, 0, (bfloat128)0);
                            const float128 fb = convert_bfloat128_to_float128(lb, SW_LINEAR);
                            b0 = fb.v1; b1 = fb.v2;
                        }

                        float64 s0 = a0 + b0;
                        float64 s1 = a1 + b1;
                        if (write_comb) {
                            if (draft_f32) {
                                if (rem_lo == 64) v_f32_st_tnsr(c0, out_main, s0);
                                else v_f32_st_tnsr_partial(c0, out_main, s0, rem_lo - 1, 0);
                                if (rem_hi > 0) {
                                    if (rem_hi == 64) v_f32_st_tnsr(c1, out_main, s1);
                                    else v_f32_st_tnsr_partial(c1, out_main, s1, rem_hi - 1, 0);
                                }
                            } else {
                                const bfloat128 bo = dm_f32_pair_to_bf16_linear(s0, s1);
                                if (full) v_bf16_st_tnsr(c0, out_main, bo);
                                else v_bf16_st_tnsr_partial(c0, out_main, bo, rem - 1, 0);
                            }
                        }

                        const int64 col0 = (int64)c + lane64;
                        const int64 col1 = col0 + 64;
                        if (!full) {
                            s0 = v_f32_mov_vb(s0, 0, v_ninf, v_i32_cmp_less_b(col0, c_end), 0);
                            s1 = v_f32_mov_vb(s1, 0, v_ninf, v_i32_cmp_less_b(col1, c_end), 0);
                        }
                        if (c == c_beg) {
                            bv0 = s0; bi0 = full ? col0 : v_i32_mov_vb(col0, 0, v_imax, v_i32_cmp_less_b(col0, c_end), 0);
                            bv1 = s1; bi1 = full ? col1 : v_i32_mov_vb(col1, 0, v_imax, v_i32_cmp_less_b(col1, c_end), 0);
                        } else {
                            bi0 = v_i32_sel_grt_f32_b(s0, bv0, col0, bi0);
                            bv0 = v_f32_max_b(bv0, s0);
                            bi1 = v_i32_sel_grt_f32_b(s1, bv1, col1, bi1);
                            bv1 = v_f32_max_b(bv1, s1);
                        }
                    }
                }
            }

            // Merge 2 pipelines + pure-VRF horizontal max & lowest-index argmax
            const float64 bv = v_f32_max_b(bv0, bv1);
            const int64 bi = v_i32_min_b(v_i32_sel_eq_f32_b(bv0, bv, bi0, v_imax),
                                         v_i32_sel_eq_f32_b(bv1, bv, bi1, v_imax));
            const float64 gmax = dm_row_max(bv);
            const int64 gmin_i = dm_row_min_i32(v_i32_sel_eq_f32_b(bv, gmax, bi, v_imax));
            v_f32_st_tnsr_partial((int5){part, r, 0, 0, 0}, out_aux1, gmax, 0, 0);
            v_i32_st_tnsr_partial((int5){part, r, 0, 0, 0}, out_aux2, gmin_i, 0, 0);
        }
    } else {
        // ---- Mode 3: MTP-2 DSparkConfidenceHead Dot Product (x_hidden[5120] || markov_embed[256]) @ proj[5376] ----
        const int D = get_dim_size(t_a, 0);      // 5120
        const int M_dim = get_dim_size(t_b, 0);  // 256

        for (int r = start[1]; r < end[1]; ++r) {
            float64 acc0 = 0.0f, acc1 = 0.0f;
#pragma nounroll
            for (int c = 0; c < D; c += 128) {
                const float128 xf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, t_a), SW_LINEAR);
                acc0 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t_c), acc0);
                acc1 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b((int5){c + 64, 0, 0, 0, 0}, t_c), acc1);
            }
#pragma nounroll
            for (int m = 0; m < M_dim; m += 128) {
                const float128 mf = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){m, r, 0, 0, 0}, t_b), SW_LINEAR);
                acc0 = v_f32_mac_b(mf.v1, v_f32_ld_tnsr_b((int5){D + m, 0, 0, 0, 0}, t_c), acc0);
                acc1 = v_f32_mac_b(mf.v2, v_f32_ld_tnsr_b((int5){D + m + 64, 0, 0, 0, 0}, t_c), acc1);
            }
            const float64 score = dm_row_sum(acc0 + acc1);
            v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_main, score, 0, 0);
        }
    }
}
