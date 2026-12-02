// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL TPC-C Kernel: DeepSeek-V4.1-Flash MoE Router (sqrtsoftplus + bias + TopK=6 + EP4/Hot-TP4 Plan Builder).
//
// Exact DeepSeek-V4.1-Flash Gate math (dspark/model.py:Gate.forward):
//   scores[r, e] = sqrt(softplus(logits[r, e] * inv_gate_temp))   [E_total = 384 (or 128 MTP)]
//   indices[r, 0..K-1] = topk(scores[r, :] + bias[:], K=6)
//   weights[r, k] = scores[r, indices[r, k]]
//   weights[r, :] = (weights[r, :] / (sum(weights[r, :]) + 1e-20f)) * route_scale   (route_scale = 1.5f)
//
// Stage 1 (per-row TopK, 24-TPC parallel when run with mode=0):
//   Writes topk_idx [K, R] I32 and topk_w [K, R] F32 in SRAM.
// Stage 2 (counting-sort EP4 + optional Hot-TP4 route planner, 1-TPC when run with mode=1):
//   Builds expert-sorted plan1, plan2, slot_w for local EP4 experts [e_start, e_start + E_local)
//   AND (when use_hot_tp4=1) splits hot experts (hot_map[e] >= 0) into hot_plan1, hot_plan2, hot_slot_w!
//   Because Stage 1 runs across R rows in parallel and Stage 2 runs on 1 core (< 3 us at R <= 192),
//   splitting into two modes keeps zero cross-core races while remaining 100% SRAM-resident!
//
// Tensors (dim 0 fastest):
//   0 logits      F32 [E_tot, R]     router MME output logits in SRAM (E_tot <= 384, E_tot % 64 == 0)
//   1 bias        F32 [E_tot]        routing bias (steers selection only)
//   2 topk_idx    I32 [K, R]         selected global expert IDs in SRAM
//   3 topk_w      F32 [K, R]         normalized + scaled routing weights in SRAM
//   4 hot_map     I32 [E_tot]        -1 if cold, 0..R_hot-1 if hot (unread when use_hot == 0)
//   5 plan1       I32 [1 + 2*S]      EP4 w13 plan: [used, exp[0..S-1], row[0..S-1]]
//   6 plan2       I32 [1 + 2*S]      EP4 w2  plan: [used, exp[0..S-1], 0..S-1]
//   7 slot_w      F32 [S]            EP4 router weight per slot
//   8 hot_plan1   I32 [1 + 2*S]      Hot-TP4 w13 plan (unread when use_hot == 0)
//   9 hot_plan2   I32 [1 + 2*S]      Hot-TP4 w2  plan (unread when use_hot == 0)
//  10 hot_slot_w  F32 [S]            Hot-TP4 router weight per slot (unread when use_hot == 0)
// Scalar SRFs:
//   S0 float inv_gate_temp  (1.0f)
//   S1 float route_scale    (1.5f)
//   S2 int   e_start        (rank * 96 for EP4)
//   S3 int   e_local        (96 for EP4)
//   S4 int   e_hot          (32 for Top-32 Hot-TP4, or 0)
//   S5 int   flags          (bit 0: stage [0=topk_24tpc, 1=build_plans_1tpc]; bit 1: use_hot_tp4)
#pragma clang fp contract(off)

#define MRT_MAX_E 384
#define MRT_MAX_LOCAL 128
#define MRT_MAX_HOT 64

// Numerically stable scalar softplus: x > 20 -> x; else log(1 + exp(x)) using fast IEEE polynomial (~1e-6 rel err).
static inline float mrt_expf(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return 1.65163625e38f;
    const float kLog2e = 1.44269504089f;
    const float kLn2Hi = 0.693359375f;
    const float kLn2Lo = -2.12194440e-4f;
    const float t = x * kLog2e;
    const int n = (int)(t >= 0.0f ? (t + 0.5f) : (t - 0.5f));
    const float nf = (float)n;
    const float r = (x - nf * kLn2Hi) - nf * kLn2Lo;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    union { unsigned int u; float f; } pow2n;
    pow2n.u = (unsigned int)(n + 127) << 23;
    return p * pow2n.f;
}

static inline float mrt_log1pf(float x) {
    // x >= 0; compute ln(1 + x) via IEEE exponent/mantissa split of y = 1 + x
    const float y = 1.0f + x;
    union { float f; unsigned int u; } v;
    v.f = y;
    const int e = (int)((v.u >> 23) & 0xffu) - 127;
    v.u = (v.u & 0x007fffffu) | 0x3f800000u;  // m in [1, 2)
    float m = v.f;
    int adj = e;
    if (m > 1.41421356f) {
        m *= 0.5f;
        adj += 1;
    }
    const float f = (m - 1.0f) / (m + 1.0f);
    const float f2 = f * f;
    const float lnm = 2.0f * f * (1.0f + f2 * (0.33333333f + f2 * (0.2f + f2 * 0.14285714f)));
    return lnm + (float)adj * 0.69314718056f;
}

static inline float mrt_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    union { float f; unsigned int u; } v;
    v.f = x;
    v.u = 0x5f375a86u - (v.u >> 1);
    float inv = v.f;
    const float hx = 0.5f * x;
    inv = inv * (1.5f - hx * inv * inv);
    inv = inv * (1.5f - hx * inv * inv);
    inv = inv * (1.5f - hx * inv * inv);
    return x * inv;
}

static inline float mrt_sqrt_softplus(float x) {
    float sp;
    if (x > 20.0f) {
        sp = x;
    } else if (x < -20.0f) {
        sp = mrt_expf(x);
    } else {
        sp = mrt_log1pf(mrt_expf(x));
    }
    return mrt_sqrtf(sp);
}

void main(tensor logits, tensor bias, tensor topk_idx, tensor topk_w,
          tensor hot_map, tensor plan1, tensor plan2, tensor slot_w,
          tensor hot_plan1, tensor hot_plan2, tensor hot_slot_w,
          float inv_gate_temp, float route_scale, int e_start, int e_local, int e_hot, int flags) {
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int stage = flags & 1;
    const int use_hot = (flags >> 1) & 1;
    const int E_tot = get_dim_size(logits, 0);
    const int K = get_dim_size(topk_idx, 0);
    const int R = get_dim_size(topk_idx, 1);

    if (stage == 0) {
        // Stage 0: 24-TPC parallel per-row sqrtsoftplus + bias + TopK (K <= 8)
        for (int r = start[1]; r < end[1]; ++r) {
            float best_key[8];
            float best_sc[8];
            int best_id[8];
#pragma nounroll
            for (int k = 0; k < K; ++k) {
                best_key[k] = -1.0e30f;
                best_sc[k] = 0.0f;
                best_id[k] = 0;
            }
            int min_slot = 0;
            float min_key = -1.0e30f;

#pragma nounroll
            for (int e = 0; e < E_tot; ++e) {
                const float lg = s_f32_ld_g((__global__ float*)gen_addr((int5){e, r, 0, 0, 0}, logits));
                const float sc = mrt_sqrt_softplus(lg * inv_gate_temp);
                const float b = s_f32_ld_g((__global__ float*)gen_addr((int5){e, 0, 0, 0, 0}, bias));
                const float key = sc + b;
                if (key > min_key) {
                    best_key[min_slot] = key;
                    best_sc[min_slot] = sc;
                    best_id[min_slot] = e;
                    min_slot = 0;
                    min_key = best_key[0];
#pragma nounroll
                    for (int k = 1; k < K; ++k) {
                        if (best_key[k] < min_key) {
                            min_key = best_key[k];
                            min_slot = k;
                        }
                    }
                }
            }

            // Sort selected Top-K descending by key (tie-break lower expert ID first) to match torch.topk(sorted=True)
#pragma nounroll
            for (int i = 1; i < K; ++i) {
                const float k_val = best_key[i];
                const float s_val = best_sc[i];
                const int id_val = best_id[i];
                int j = i - 1;
                while (j >= 0 && (best_key[j] < k_val || (best_key[j] == k_val && best_id[j] > id_val))) {
                    best_key[j + 1] = best_key[j];
                    best_sc[j + 1] = best_sc[j];
                    best_id[j + 1] = best_id[j];
                    --j;
                }
                best_key[j + 1] = k_val;
                best_sc[j + 1] = s_val;
                best_id[j + 1] = id_val;
            }

            float sum_w = 0.0f;
#pragma nounroll
            for (int k = 0; k < K; ++k) sum_w += best_sc[k];
            const float inv_sum = route_scale / (sum_w + 1.0e-20f);
#pragma nounroll
            for (int k = 0; k < K; ++k) {
                s_i32_st_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, topk_idx), best_id[k]);
                s_f32_st_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, topk_w), best_sc[k] * inv_sum);
            }
        }
        return;
    }

    // Stage 1: 1-TPC deterministic counting-sort route planner (matches fp4f_plan.c exact layout!)
    if (start[0] != 0 || start[1] != 0) return;

    const int S = get_dim_size(slot_w, 0);
    int off_loc[MRT_MAX_LOCAL + 2];
    int off_hot[MRT_MAX_HOT + 2];
#pragma nounroll
    for (int e = 0; e <= e_local; ++e) off_loc[e] = 0;
    if (use_hot) {
#pragma nounroll
        for (int e = 0; e <= e_hot; ++e) off_hot[e] = 0;
    }

#pragma nounroll
    for (int r = 0; r < R; ++r) {
#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int gid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, topk_idx));
            int hid = -1;
            if (use_hot) {
                hid = s_i32_ld_g((__global__ int*)gen_addr((int5){gid, 0, 0, 0, 0}, hot_map));
            }
            if (use_hot && (unsigned int)hid < (unsigned int)e_hot) {
                off_hot[hid] += 1;
            } else {
                const int loc = gid - e_start;
                if ((unsigned int)loc < (unsigned int)e_local) {
                    off_loc[loc] += 1;
                }
            }
        }
    }

    int cur_loc = 0;
#pragma nounroll
    for (int e = 0; e <= e_local; ++e) {
        const int c = off_loc[e];
        off_loc[e] = cur_loc;
        cur_loc += c;
    }
    const int used_loc = (cur_loc < S) ? cur_loc : S;
    s_i32_st_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, plan1), used_loc);
    s_i32_st_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, plan2), used_loc);

    int cur_hot = 0;
    int used_hot = 0;
    if (use_hot) {
#pragma nounroll
        for (int e = 0; e <= e_hot; ++e) {
            const int c = off_hot[e];
            off_hot[e] = cur_hot;
            cur_hot += c;
        }
        used_hot = (cur_hot < S) ? cur_hot : S;
        s_i32_st_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, hot_plan1), used_hot);
        s_i32_st_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, hot_plan2), used_hot);
    }

#pragma nounroll
    for (int r = 0; r < R; ++r) {
#pragma nounroll
        for (int k = 0; k < K; ++k) {
            const int gid = s_i32_ld_g((__global__ int*)gen_addr((int5){k, r, 0, 0, 0}, topk_idx));
            const float w = s_f32_ld_g((__global__ float*)gen_addr((int5){k, r, 0, 0, 0}, topk_w));
            int hid = -1;
            if (use_hot) {
                hid = s_i32_ld_g((__global__ int*)gen_addr((int5){gid, 0, 0, 0, 0}, hot_map));
            }
            if (use_hot && (unsigned int)hid < (unsigned int)e_hot) {
                const int pos = off_hot[hid];
                off_hot[hid] = pos + 1;
                if (pos < used_hot) {
                    s_i32_st_g((__global__ int*)gen_addr((int5){1 + pos, 0, 0, 0, 0}, hot_plan1), hid);
                    s_i32_st_g((__global__ int*)gen_addr((int5){1 + S + pos, 0, 0, 0, 0}, hot_plan1), r);
                    s_i32_st_g((__global__ int*)gen_addr((int5){1 + pos, 0, 0, 0, 0}, hot_plan2), hid);
                    s_i32_st_g((__global__ int*)gen_addr((int5){1 + S + pos, 0, 0, 0, 0}, hot_plan2), pos);
                    s_f32_st_g((__global__ float*)gen_addr((int5){pos, 0, 0, 0, 0}, hot_slot_w), w);
                }
            } else {
                const int loc = gid - e_start;
                if ((unsigned int)loc < (unsigned int)e_local) {
                    const int pos = off_loc[loc];
                    off_loc[loc] = pos + 1;
                    if (pos < used_loc) {
                        s_i32_st_g((__global__ int*)gen_addr((int5){1 + pos, 0, 0, 0, 0}, plan1), loc);
                        s_i32_st_g((__global__ int*)gen_addr((int5){1 + S + pos, 0, 0, 0, 0}, plan1), r);
                        s_i32_st_g((__global__ int*)gen_addr((int5){1 + pos, 0, 0, 0, 0}, plan2), loc);
                        s_i32_st_g((__global__ int*)gen_addr((int5){1 + S + pos, 0, 0, 0, 0}, plan2), pos);
                        s_f32_st_g((__global__ float*)gen_addr((int5){pos, 0, 0, 0, 0}, slot_w), w);
                    }
                }
            }
        }
    }

    const int clamp_loc = (e_local > 0) ? (e_local - 1) : 0;
#pragma nounroll
    for (int pos = used_loc; pos < S; ++pos) {
        s_i32_st_g((__global__ int*)gen_addr((int5){1 + pos, 0, 0, 0, 0}, plan1), clamp_loc);
        s_i32_st_g((__global__ int*)gen_addr((int5){1 + S + pos, 0, 0, 0, 0}, plan1), 0);
        s_i32_st_g((__global__ int*)gen_addr((int5){1 + pos, 0, 0, 0, 0}, plan2), clamp_loc);
        s_i32_st_g((__global__ int*)gen_addr((int5){1 + S + pos, 0, 0, 0, 0}, plan2), pos);
        s_f32_st_g((__global__ float*)gen_addr((int5){pos, 0, 0, 0, 0}, slot_w), 0.0f);
    }
    if (use_hot) {
        const int clamp_hot = (e_hot > 0) ? (e_hot - 1) : 0;
#pragma nounroll
        for (int pos = used_hot; pos < S; ++pos) {
            s_i32_st_g((__global__ int*)gen_addr((int5){1 + pos, 0, 0, 0, 0}, hot_plan1), clamp_hot);
            s_i32_st_g((__global__ int*)gen_addr((int5){1 + S + pos, 0, 0, 0, 0}, hot_plan1), 0);
            s_i32_st_g((__global__ int*)gen_addr((int5){1 + pos, 0, 0, 0, 0}, hot_plan2), clamp_hot);
            s_i32_st_g((__global__ int*)gen_addr((int5){1 + S + pos, 0, 0, 0, 0}, hot_plan2), pos);
            s_f32_st_g((__global__ float*)gen_addr((int5){pos, 0, 0, 0, 0}, hot_slot_w), 0.0f);
        }
    }
}
