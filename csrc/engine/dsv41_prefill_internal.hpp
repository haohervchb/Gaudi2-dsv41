// SPDX-License-Identifier: Apache-2.0
// Internal shared definitions for macro-chunk Macro-Chunk Prefill (`dsv41_prefill.cpp`)
// and Direct-SCAL CP4 Prefill (`dsv41_cp4_prefill.cpp`).
#pragma once

#include "dsv41_engine.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ep4_direct {

namespace pf_detail {

inline uint64_t align_up_pf(uint64_t v, uint64_t a) { return (v + a - 1ull) & ~(a - 1ull); }

inline uint32_t active_tpc_pf(uint32_t work, uint32_t max_tpcs = 24u) {
    return std::max(1u, std::min(work, max_tpcs));
}

inline DirectTpcTensor pf_t1(uint64_t addr, DType dt, uint32_t d0) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 1;
    t.sizes[0] = d0;
    return t;
}

inline DirectTpcTensor pf_t2(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t s1 = 0) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 2;
    t.sizes[0] = d0;
    t.sizes[1] = d1;
    if (s1) {
        t.strides[0] = 1;
        t.strides[1] = s1;
    }
    return t;
}

inline DirectTpcTensor pf_t3(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 3;
    t.sizes[0] = d0;
    t.sizes[1] = d1;
    t.sizes[2] = d2;
    return t;
}

inline DirectTpcTensor pf_t4(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 4;
    t.sizes[0] = d0;
    t.sizes[1] = d1;
    t.sizes[2] = d2;
    t.sizes[3] = d3;
    return t;
}

inline uint32_t pf_add_spec_tpc(DirectPlan& plan,
                                uint64_t isa,
                                const ep4::direct_kernels::KernelSpec& spec,
                                std::span<const DirectTpcTensor> tensors,
                                std::span<const uint32_t> srfs,
                                const ep4::direct_kernels::GridSpec& g,
                                int wait_sob = -1,
                                uint32_t wait_target = 0,
                                int sig_sob = -1,
                                std::span<const int> tensor_patch_tags = {},
                                std::span<const int> srf_patch_tags = {}) {
    if (tensors.size() != spec.num_tensors || srfs.size() != spec.num_srfs) {
        throw std::logic_error("dsv41_prefill: ABI mismatch dispatching " + std::string(spec.name));
    }
    plan.add_tpc_grid(isa,
                      tensors,
                      srfs,
                      g.grid_sizes,
                      g.split_dim,
                      g.tpcs,
                      wait_sob,
                      wait_target,
                      sig_sob,
                      0xf,
                      tensor_patch_tags,
                      0,
                      srf_patch_tags,
                      spec.uses_hw_lut ? 1 : 0);
    return active_tpc_pf(g.grid_sizes[g.split_dim], g.tpcs);
}

struct PfSobBook {
    int next_sob = 0;
    std::array<uint32_t, 128> expected{};

    int alloc() {
        if (next_sob >= 120) throw std::runtime_error("dsv41_prefill: exceeded SM2 SOB budget (120)");
        expected[next_sob] = 0;
        return next_sob++;
    }

    uint32_t add(int sob, uint32_t credits) {
        if (sob >= 0) expected[sob] += credits;
        return sob >= 0 ? expected[sob] : 0;
    }

    uint32_t get(int sob) const { return sob >= 0 ? expected[sob] : 0; }
};

constexpr uint16_t kPfBf16Zero = 0x0000u;
constexpr uint16_t kPfBf16NegInf = 0xff80u;

// Dynamic ECB patch tags exclusively for Macro-Prefill & CP4 DirectPlans (disjoint from FullPatchTag 10..40)
enum PrefillPatchTag : int {
    // Slice-level buffers & metadata
    PTAG_TOK_IDS = 100,
    PTAG_X_RES = 101,
    PTAG_PRE_MIX = 102,
    PTAG_ATTN_HC_PRE = 103,
    PTAG_ATTN_HC_POST = 104,
    PTAG_ATTN_HC_COMB = 105,
    PTAG_FFN_HC_POST = 106,
    PTAG_FFN_HC_COMB = 107,
    PTAG_COMM_SEND = 108,
    PTAG_COMM_RECV = 109,
    PTAG_TARGET_H0 = 110,
    PTAG_TARGET_H1 = 111,
    PTAG_TARGET_H2 = 112,
    PTAG_ROPE_POS = 113,
    PTAG_COMP_POS = 114,
    PTAG_WIN_LIN_SLOTS = 115,
    PTAG_COMP_GPOS_R2 = 116,
    PTAG_COMP_SLOTS = 117,
    PTAG_COMP_LAT_SLOTS = 179,
    PTAG_MTP_KV_SLOTS = 118,
    PTAG_FFN_X_FP8 = 119,
    PTAG_FFN_X_SCALE = 120,
    PTAG_TOPK_IDX = 121,
    PTAG_TOPK_W = 122,
    PTAG_WIN_COPY_SRC_KV = 123,
    PTAG_WIN_COPY_DST_KV = 124,
    PTAG_WIN_COPY_SRC_IDX = 125,
    PTAG_WIN_COPY_DST_IDX = 126,
    PTAG_IDX_Q = 127,
    PTAG_IDX_W = 128,
    PTAG_IDX_VLEN = 129,
    PTAG_IDX_TOPK_OUT = 130,
    PTAG_IDX_TOPK_IN = 131,
    PTAG_SEL_KV_F8 = 132,
    PTAG_SEL_MASK_HBM = 133,

    // Layer-level weights
    PTAG_HC_ATTN_FN = 200,
    PTAG_HC_ATTN_SCALE = 201,
    PTAG_HC_ATTN_BASE = 202,
    PTAG_ATTN_NORM = 203,
    PTAG_QA_KV_W = 204,
    PTAG_QA_KV_S = 205,
    PTAG_Q_NORM = 206,
    PTAG_QB_W = 207,
    PTAG_QB_S = 208,
    PTAG_KV_NORM = 209,
    PTAG_ROPE_COS = 210,
    PTAG_ROPE_SIN = 211,
    PTAG_IDX_WPROJ = 212,
    PTAG_COMP_WKV = 213,
    PTAG_COMP_WGATE = 214,
    PTAG_COMP_NORM = 215,
    PTAG_IDX_WK = 216,
    PTAG_IDX_K_NORM = 217,
    PTAG_GLOBAL_COMP_KV = 218,
    PTAG_GLOBAL_IDX_K = 219,
    PTAG_WOA_W0 = 220,
    PTAG_WOA_W1 = 221,
    PTAG_WOA_S = 222,
    PTAG_WOB_W = 223,
    PTAG_WOB_S = 224,
    PTAG_HC_FFN_FN = 225,
    PTAG_HC_FFN_SCALE = 226,
    PTAG_HC_FFN_BASE = 227,
    PTAG_FFN_NORM = 228,
    PTAG_GATE_W = 229,
    PTAG_GATE_BIAS = 230,
    PTAG_SE_W13_W = 231,
    PTAG_SE_W13_S = 232,
    PTAG_SE_W2_W = 233,
    PTAG_SE_W2_S = 234,
    PTAG_FP4_PK13 = 235,
    PTAG_FP4_ST13 = 236,
    PTAG_FP4_RS13 = 237,
    PTAG_FP4_PK2 = 238,
    PTAG_FP4_ST2 = 239,
    PTAG_FP4_RS2 = 240,
    PTAG_HC_ATTN_FN_BF16 = 241,
    PTAG_HC_FFN_FN_BF16 = 242,
    PTAG_FP4_RS13_INT = 243,

    // CP4 multi-shard weight patch tags (shards 0..3 -> 300..363)
    PTAG_CP4_QB_W0 = 300,
    PTAG_CP4_QB_W1 = 301,
    PTAG_CP4_QB_W2 = 302,
    PTAG_CP4_QB_W3 = 303,
    PTAG_CP4_QB_S0 = 304,
    PTAG_CP4_QB_S1 = 305,
    PTAG_CP4_QB_S2 = 306,
    PTAG_CP4_QB_S3 = 307,
    PTAG_CP4_WOA_W00 = 308,
    PTAG_CP4_WOA_W01 = 309,
    PTAG_CP4_WOA_W10 = 310,
    PTAG_CP4_WOA_W11 = 311,
    PTAG_CP4_WOA_W20 = 312,
    PTAG_CP4_WOA_W21 = 313,
    PTAG_CP4_WOA_W30 = 314,
    PTAG_CP4_WOA_W31 = 315,
    PTAG_CP4_WOA_S0 = 316,
    PTAG_CP4_WOA_S1 = 317,
    PTAG_CP4_WOA_S2 = 318,
    PTAG_CP4_WOA_S3 = 319,
    PTAG_CP4_WOB_W0 = 320,
    PTAG_CP4_WOB_W1 = 321,
    PTAG_CP4_WOB_W2 = 322,
    PTAG_CP4_WOB_W3 = 323,
    PTAG_CP4_WOB_S0 = 324,
    PTAG_CP4_WOB_S1 = 325,
    PTAG_CP4_WOB_S2 = 326,
    PTAG_CP4_WOB_S3 = 327,
    PTAG_CP4_SE13_W0 = 328,
    PTAG_CP4_SE13_W1 = 329,
    PTAG_CP4_SE13_W2 = 330,
    PTAG_CP4_SE13_W3 = 331,
    PTAG_CP4_SE13_S0 = 332,
    PTAG_CP4_SE13_S1 = 333,
    PTAG_CP4_SE13_S2 = 334,
    PTAG_CP4_SE13_S3 = 335,
    PTAG_CP4_SE2_W0 = 336,
    PTAG_CP4_SE2_W1 = 337,
    PTAG_CP4_SE2_W2 = 338,
    PTAG_CP4_SE2_W3 = 339,
    PTAG_CP4_SE2_S0 = 340,
    PTAG_CP4_SE2_S1 = 341,
    PTAG_CP4_SE2_S2 = 342,
    PTAG_CP4_SE2_S3 = 343,

    // 8-QT pipelined CP4 sparse MLA per-qt patch tags (370..401)
    PTAG_CP4_SEL_KV_0 = 370,
    PTAG_CP4_SEL_MASK_0 = 378,
    PTAG_CP4_WIN_MASK_0 = 386,
    PTAG_CP4_RPOS_0 = 394,

    // Up to 16-chunk SRAM-pipelined K6 score hex/quad tags (410..457, 16 slots each)
    PTAG_IDX_K_CHUNK_0 = 410,
    PTAG_IDX_SCORES_OUT_0 = 426,
    PTAG_IDX_VLEN_0 = 442,

    // CP4 dense 8-QT mask, pure-FP8 KV gather, and K6 wave tags (460..477)
    PTAG_CP4_COMP_MASK_0 = 460,
    PTAG_CP4_COMP_KV_BF16 = 468,
    PTAG_CP4_COMP_NROWS_SRF = 469,
    PTAG_CP4_K6_TOPK_0 = 470,
};

inline uint16_t pf_f32_to_bf16_rne(float v) {
    if (std::isnan(v)) return 0x7fc0u;
    uint32_t u = std::bit_cast<uint32_t>(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline bool pf_env_flag(const char* name) {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0);
}

inline bool pf_env_flag_default_true(const char* name) {
    const char* v = std::getenv(name);
    return (v == nullptr || *v == '\0' || std::strcmp(v, "0") != 0);
}

constexpr uint32_t kMoe32Wave = 2u;
constexpr uint32_t kMoe64Wave = 1u;
constexpr uint32_t kMoe128Wave = 2u;
constexpr uint32_t kMoe256Wave = 1u;
constexpr uint32_t kK6ScorePool = 8u;
constexpr uint32_t kK6QuadPool = 8u;   // 8 x 4 = 32 chunks (tail/mid-context 16K..60K)
constexpr uint32_t kK6HexPool = 8u;    // 8 x 16 = 128 chunks (unbroken 16-chunk MME||TPC pipeline for 64K..256K!)
constexpr uint32_t kMaxSlices = PrefillMacroSramLayout::kMaxMacro / PrefillMacroSramLayout::kSliceR;  // 8

}  // namespace pf_detail

struct Dsv41FullEngine::PrefillMacroRuntime {
    PrefillMacroSramLayout sram;
    uint32_t max_idx_L = Dsv41Topology::kIdxChunkL;
    uint32_t max_idx_chunks = 1u;

    // 23 Pre-Dumped MME Templates (verified in build/mme_descs/)
    MmeTemplate wqa_kv;
    MmeTemplate wqb;
    MmeTemplate wqb_idx;
    MmeTemplate woa_1g;
    MmeTemplate wob;
    MmeTemplate router;
    MmeTemplate shared_w13;
    MmeTemplate shared_w2;
    MmeTemplate engram_wkv;
    MmeTemplate comp_wkv_f32;
    MmeTemplate comp_wkv_bf16;
    MmeTemplate idx_wk;
    MmeTemplate idx_wproj;
    MmeTemplate mtp_main_proj;
    MmeTemplate mla_qk_w256;
    MmeTemplate mla_pv_w256;
    MmeTemplate mla_qk_w512;
    MmeTemplate mla_pv_w512;
    MmeTemplate idx_qk_l4096;
    MmeTemplate moe_w13_128;
    MmeTemplate moe_w2_128;
    MmeTemplate moe_w13_256;
    MmeTemplate moe_w2_256;

    // Optional tiled MME Templates & Runtime Flags
    bool has_hc_proj_mme = false;
    bool has_sel_pf64 = false;
    bool has_sel_pf64_f8 = false;
    bool has_moe_cap8 = false;
    bool has_moe_half_cap8 = false;
    bool has_moe_cap32 = false;
    bool has_moe_cap64 = false;
    bool moe_bf16_acc = false;   // EP4_DIRECT_PREFILL_MOE_BF16_ACC=1 for legacy BF16 scatter-add A/B
    bool prof_enabled = false;   // EP4_DIRECT_PREFILL_PROF=1 for fine-grained sub-stage & MoE histogram breakdown
    MmeTemplate hc_proj_bf16;
    MmeTemplate mla_sel_qk_r64;
    MmeTemplate mla_sel_pv_r64;
    MmeTemplate mla_sel_qk_f8_r64;
    MmeTemplate mla_sel_pv_f8_r64;
    MmeTemplate moe_w13_full_8;
    MmeTemplate moe_w13_half_8;
    MmeTemplate moe_w2_8;
    MmeTemplate moe_w13_full_32;
    MmeTemplate moe_w13_32;
    MmeTemplate moe_w2_32;
    MmeTemplate moe_w13_64;
    MmeTemplate moe_w2_64;

    // Pre-deinterleaved FP4 w13 row scales [4608, E, n_layers] F32 (eliminates 100% of SwiGLU rs13 VPU shuffles!)
    DeviceMem fp4_rs13_int_hbm;
    uint64_t fp4_rs13_int_layer_bytes = 0;
    uint64_t fp4_rs13_int_addr(uint32_t li) const {
        return fp4_rs13_int_hbm.addr() + uint64_t(li) * fp4_rs13_int_layer_bytes;
    }
    // MTP-Chain: Pre-deinterleaved MTP FP4 w13 row scales [4608, 32, 3] F32 (1.77 MiB)
    DeviceMem mtp_fp4_rs13_int_hbm;
    uint64_t mtp_fp4_rs13_int_layer_bytes = 0;
    uint64_t mtp_fp4_rs13_int_addr(uint32_t st) const {
        return mtp_fp4_rs13_int_hbm.addr() + uint64_t(st) * mtp_fp4_rs13_int_layer_bytes;
    }

    // Pre-converted BF16 mHC projection weights for hc_proj_bf16_R512 (reuses engine's buffers when already loaded!)
    static constexpr uint64_t kHcFnLayerBytes = 24ull * 4ull * Dsv41Dims::H * 2ull;  // 960 KiB/layer
    DeviceMem hc_attn_fn_bf16_hbm;  // BF16 [20480, 24, n_layers] (allocated only if engine didn't load it)
    DeviceMem hc_ffn_fn_bf16_hbm;   // BF16 [20480, 24, n_layers]
    uint64_t hc_attn_fn_bf16_base = 0;
    uint64_t hc_ffn_fn_bf16_base = 0;

    uint64_t hc_attn_fn_bf16_addr(uint32_t li) const {
        return hc_attn_fn_bf16_base + uint64_t(li) * kHcFnLayerBytes;
    }
    uint64_t hc_ffn_fn_bf16_addr(uint32_t li) const {
        return hc_ffn_fn_bf16_base + uint64_t(li) * kHcFnLayerBytes;
    }

    // Macro-chunk persistent HBM activations (Tp <= 4096)
    DeviceMem x_res_hbm;           // BF16 [5120, 4, 4096]      160 MiB
    DeviceMem pre_mix_hbm;         // F32  [4, 4096]
    DeviceMem attn_hc_pre_hbm;     // F32  [4, 4096]
    DeviceMem attn_hc_post_hbm;    // F32  [4, 4096]
    DeviceMem attn_hc_comb_hbm;    // F32  [4, 4, 4096]
    DeviceMem ffn_hc_post_hbm;     // F32  [4, 4096]
    DeviceMem ffn_hc_comb_hbm;     // F32  [4, 4, 4096]
    DeviceMem comm_acc_f32_hbm;    // F32  [5120, 4096]          80 MiB (FP32 Shared+Routed MoE accumulator!)
    DeviceMem comm_send_hbm;       // BF16 [5120, 4096]          40 MiB
    DeviceMem comm_recv_hbm;       // BF16 [5120, 4096] (only allocated when world_size > 1)
    std::array<DeviceMem, 3> target_h_hbm;  // BF16 [5120, 2*512] x 3 (tail slices overlapping last 176 tokens!)
    DeviceMem ffn_x_fp8_hbm;       // F8   [5120, 4096]          20 MiB
    DeviceMem ffn_x_scale_hbm;     // F32  [1, 4096]
    DeviceMem topk_idx_hbm;        // I32  [6, 4096]
    DeviceMem topk_w_hbm;          // F32  [6, 4096]
    DeviceMem idx_topk_all_hbm;    // I32  [512, 4096]            8 MiB

    // Pre-uploaded multi-slice metadata (8 x 512)
    DeviceMem tok_ids_hbm;         // I32  [4096]
    DeviceMem rope_pos_hbm;        // I32  [4096]
    DeviceMem comp_pos_hbm;        // I32  [4096] (-1 on padding rows for kv_compress_r2_safe!)
    DeviceMem win_lin_slots_hbm;   // I32  [2, 4096]
    DeviceMem comp_gpos_r2_hbm;    // I32  [4096]
    DeviceMem comp_slots_r2_hbm;   // I32  [2, 4096]
    DeviceMem comp_slots_r1_hbm;   // I32  [2, 4096]
    DeviceMem comp_lat_slots_r2_hbm;  // I32 [2, 4096] (Decode: 1-unit HBM ring when EP4_DIRECT_KV_OFFLOAD=1)
    DeviceMem comp_lat_slots_r1_hbm;  // I32 [2, 4096]
    DeviceMem mtp_kv_slots_hbm;    // I32  [2, 4096]
    DeviceMem win_mask_hbm;        // BF16 [256, 4096]
    DeviceMem sel_win_mask_hbm;    // BF16 [256, 4096]
    DeviceMem comp_mask_r2_hbm;    // BF16 [512, 4096]
    DeviceMem comp_mask_r1_hbm;    // BF16 [512, 4096]
    DeviceMem win_g_src_idx_hbm;   // I32  [256, 8]
    DeviceMem win_g_dst_idx_hbm;   // I32  [256, 8]
    DeviceMem win_s_src_idx_hbm;   // I32  [256, 8]
    DeviceMem win_s_dst_idx_hbm;   // I32  [256, 8]

    // Slice-reused HBM staging (R = 512 / q_tile = 64)
    DeviceMem win_lin_kv_hbm;      // BF16 [512, 768]
    DeviceMem q_all_hbm;           // BF16 [512, 16, 512]
    DeviceMem o_bf16_hbm;          // BF16 [512, 16, 512]
    DeviceMem idx_q_hbm;           // BF16 [128, 32, 512]
    DeviceMem idx_w_hbm;           // BF16 [32, 512]
    DeviceMem idx_dots_hbm;        // BF16 [4096, 32, 64]
    DeviceMem idx_scores_hbm;      // BF16 [max_idx_L, 64]
    DeviceMem idx_meta_hbm;        // I32  [meta_cols, 64]
    DeviceMem idx_chunk_vlen_hbm;  // I32  [64, max_idx_chunks, 8]
    DeviceMem idx_total_vlen_hbm;  // I32  [64, 8]
    DeviceMem zero_batch_idx_hbm;  // I32  [512] (all zeros for direct_aux_ops Mode 5)
    DeviceMem engram_packed_hbm;   // U8   [264, 24 * 512]
    DeviceMem engram_tok_mask_hbm; // I32  [512]

    // Cached FP8 Selected-KV HBM buffers (1.00 GiB + 4 MiB; populated on 8 index-source layers, reused on 30 shared layers!)
    DeviceMem sel_kv_f8_hbm;       // F8   [512, 512, 4096]  1.00 GiB
    DeviceMem sel_mask_all_hbm;    // BF16 [512, 4096]       4.00 MiB
    // Lazy-allocated reusable host staging for KV Offload Macro Prefill (zero per-slice page faults!)
    std::vector<uint8_t> offload_sel_kv_f8_host;
    std::vector<uint16_t> offload_sel_mask_host;
    std::vector<int32_t> offload_sel_topk_host;

    // Indirect MoE tile wave control buffers (256B-aligned per tile slot!)
    DeviceMem moe32_e_sel_hbm;
    DeviceMem moe32_tok_idx_hbm;
    DeviceMem moe32_tok_w_hbm;
    DeviceMem moe64_e_sel_hbm;
    DeviceMem moe64_tok_idx_hbm;
    DeviceMem moe64_tok_w_hbm;
    DeviceMem moe128_e_sel_hbm;
    DeviceMem moe128_tok_idx_hbm;
    DeviceMem moe128_tok_w_hbm;
    DeviceMem moe256_e_sel_hbm;
    DeviceMem moe256_tok_idx_hbm;
    DeviceMem moe256_tok_w_hbm;

    // Tiered K6 threshold+emit plans (4096, 16384, 65536, 262144, max_idx_L) with 2-stage STU->LDU SOB split!
    struct PfIdxEmitTier {
        uint32_t max_L = 0;
        std::array<std::unique_ptr<DirectPlan>, 8> plans;
    };

    // Reusable Layer/Slice-Patchable DirectPlans
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kMaxSlices> plan_embed;
    std::array<std::unique_ptr<DirectPlan>, 2> plan_engram;
    std::unique_ptr<DirectPlan> plan_target_capture;
    std::unique_ptr<DirectPlan> plan_win_gather;
    std::unique_ptr<DirectPlan> plan_win_scatter;
    std::unique_ptr<DirectPlan> plan_attn_pre_plain;
    std::unique_ptr<DirectPlan> plan_attn_pre_idx;
    std::unique_ptr<DirectPlan> plan_attn_pre_kv_r2;
    std::unique_ptr<DirectPlan> plan_attn_pre_kv_r1;
    std::array<std::unique_ptr<DirectPlan>, 8> plan_mla_pf64_win;
    std::array<std::unique_ptr<DirectPlan>, 8> plan_mla_pf64_comp;
    std::array<std::unique_ptr<DirectPlan>, 8> plan_mla_pf64_sel;
    std::array<std::unique_ptr<DirectPlan>, 8> plan_mla_pf64_sel_f8_gather;
    std::array<std::unique_ptr<DirectPlan>, 8> plan_mla_pf64_sel_f8_cached;
    std::array<std::unique_ptr<DirectPlan>, 8> plan_idx_score_pf64;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kK6ScorePool> plan_idx_score_pool;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kK6QuadPool> plan_idx_score_quad;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kK6HexPool> plan_idx_score_hex;
    std::vector<PfIdxEmitTier> idx_emit_tiers;
    std::unique_ptr<DirectPlan> plan_idx_gather_r48;
    std::unique_ptr<DirectPlan> plan_idx_gather_r16;
    std::unique_ptr<DirectPlan> plan_attn_post;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kMaxSlices> plan_ffn_prep;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kMoe32Wave> plan_moe_32;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kMoe64Wave> plan_moe_64;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kMoe128Wave> plan_moe_128;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kMoe256Wave> plan_moe_256;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kMaxSlices> plan_moe_finalize;
    std::array<std::unique_ptr<DirectPlan>, pf_detail::kMaxSlices> plan_post_ffn;
    std::unique_ptr<DirectPlan> plan_mtp_seed;

    // Pipelined 4-Expert Quad Decode RMW-SRAM MoE Pool + Persistent Background CPU ECB Patcher!
    struct DecodeRmwTierPool {
        uint32_t cap = 0;
        uint32_t n_quad = 0;
        uint32_t n_single = 0;
        uint32_t total_slots = 0;
        DeviceMem e_sel_hbm;
        DeviceMem tok_idx_hbm;
        DeviceMem tok_w_hbm;
        std::vector<std::unique_ptr<DirectPlan>> quad_plans;
        std::vector<std::unique_ptr<DirectPlan>> single_plans;
    };
    struct DecodeRmwPatchWorker {
        std::mutex mu;
        std::condition_variable cv;
        std::thread thr;
        bool stop = false;
        bool pending = false;
        bool done = true;
        bool dma_submitted = false;
        uint32_t req_layer = 0;
        std::vector<DirectPlan*> all_plans;
    };
    bool has_dec_rmw_quads = false;
    bool dec_host_ecb = false;
    bool dec_rmw_3op = false;
    bool dec_ondev_r6 = false;
    bool dec_ondev_mtp5 = false;
    static constexpr uint32_t kDecExactM8Max = 16u;
    static constexpr uint64_t kDecPcieOffTopkIdx = 0ull;     // I32 [6, 96] <= 2304 B -> 4096 B
    static constexpr uint64_t kDecPcieOffTopkW   = 4096ull;  // F32 [6, 96] <= 2304 B -> 4096 B
    static constexpr uint64_t kDecPcieOffSlab    = 8192ull;  // 12800 B control slab -> 16384 B
    static constexpr uint64_t kDecPcieOffCount   = 24576ull; // I32 [1] on-device active expert count
    static constexpr size_t   kDecPcieBytes      = 32768u;
    void* dec_pcie_raw = nullptr;
    uint64_t dec_pcie_raw_va = 0;
    void* dec_pcie_host = nullptr;
    uint64_t dec_pcie_va = 0;
    DirectRuntime* dec_pcie_rt = nullptr;
    std::array<std::unique_ptr<DirectPlan>, kDecExactM8Max> dec_exact_m8_plans;
    std::array<std::unique_ptr<DirectPlan>, kDecExactM8Max> dec_exact_m8_r6_plans;
    std::array<std::unique_ptr<DirectPlan>, kDecExactM8Max> dec_exact_m8_mtp5_plans;
    DecodeRmwTierPool dec_moe_8;
    DecodeRmwTierPool dec_moe_32;
    DecodeRmwTierPool dec_moe_64;
    DecodeRmwTierPool dec_moe_128;
    HostMem dec_rmw_topk_idx_host;   // Pinned I32 [96 * 6] for zero-bounce topk_idx D2H
    HostMem dec_rmw_topk_w_host;     // Pinned F32 [96 * 6] for zero-bounce topk_w D2H
    HostMem dec_rmw_slab_host;       // Pinned 12800B control slab for zero-bounce H2D across R=6..96!
    std::unique_ptr<DecodeRmwPatchWorker> dec_patch_worker;

    ~PrefillMacroRuntime() {
        dec_exact_m8_plans = {};
        dec_exact_m8_r6_plans = {};
        dec_exact_m8_mtp5_plans = {};
        dec_rmw_topk_idx_host = HostMem{};
        dec_rmw_topk_w_host = HostMem{};
        dec_rmw_slab_host = HostMem{};
        if (dec_patch_worker) {
            {
                std::lock_guard<std::mutex> lk(dec_patch_worker->mu);
                dec_patch_worker->stop = true;
            }
            dec_patch_worker->cv.notify_one();
            if (dec_patch_worker->thr.joinable()) dec_patch_worker->thr.join();
            dec_patch_worker.reset();
        }
        if (dec_pcie_raw_va != 0ull && dec_pcie_rt != nullptr) {
            dec_pcie_rt->unmap_host_pcie(dec_pcie_raw_va);
            dec_pcie_raw_va = 0ull;
            dec_pcie_va = 0ull;
        }
        if (dec_pcie_raw != nullptr) {
            std::free(dec_pcie_raw);
            dec_pcie_raw = nullptr;
            dec_pcie_host = nullptr;
        }
    }

    struct SubProf {
        double meta_ms = 0.0;
        double embed_ms = 0.0;
        double engram_ms = 0.0;
        double attn_pre_ms = 0.0;
        double k6_idx_ms = 0.0;
        double mla_dense_ms = 0.0;
        double mla_sel_ms = 0.0;
        double attn_post_ms = 0.0;
        double ffn_prep_ms = 0.0;
        double moe_host_ms = 0.0;
        double moe_hw_ms = 0.0;
        double post_ffn_ms = 0.0;
        double hccl_ms = 0.0;
        double mtp_seed_ms = 0.0;
        double lm_head_ms = 0.0;
        std::array<uint64_t, 5> moe_exp_hist{};
        uint64_t moe_active_exps = 0;
        uint64_t moe_total_assigns = 0;
        uint64_t moe_waves = 0;
        uint64_t moe_t32 = 0;
        uint64_t moe_t64 = 0;
        uint64_t moe_t128 = 0;
        uint64_t moe_t256 = 0;
    };

    uint64_t comm_recv_addr(uint32_t world_size) const {
        return (world_size > 1u) ? comm_recv_hbm.addr() : comm_send_hbm.addr();
    }
};

}  // namespace ep4_direct
