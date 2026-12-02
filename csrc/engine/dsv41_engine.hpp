// SPDX-License-Identifier: Apache-2.0
// Complete PyTorch-Free End-to-End 40-Layer + Engram + Dynamic mHC + Global/Window/K6 + TP4 LM Head
// + 3-Layer DSpark MTP + Prefill + KV Export/Import Direct-SCAL C++20 Engine (`csrc/engine/dsv41_engine.hpp`).
//
// Hardware Safety Guarantees:
//   - ALL persistent cross-HCCL state (x_res, pre_mix, attn/ffn hc mixes, target_h[0..2], window KV rings,
//     global compressed KV caches, indexer K caches, compressor tail rings, MTP rings, LUTs, RoPE tables,
//     comm buffers, logits) lives in HBM (100% immune to libhcl.so / SCAL SRAM scratchpad reuse!).
//   - ALL transient SRAM arenas start at `sram_base + 0x10000` (64 KiB clear of SCAL/HCL) and are validated
//     at startup with `assert_no_overlap(..., usable_base, cap - 0x10000)` <= 48.00 MiB.
//   - Only HW-LUT kernels (`direct_fp4_expand_sram`, `direct_engram_decode`) set `small_vlm=1`
//     (`direct_fp4_rgemv` is now LUT-free `small_vlm=0`, auto-verified against `kernel_abi.hpp` & `.tpc_metadata`!).
#pragma once

#include "direct_hccl.hpp"
#include "direct_runtime.hpp"
#include "dsv41_engram.hpp"
#include "dsv41_kv_blob.hpp"
#include "dsv41_kv_offload.hpp"
#include "dsv41_layer.hpp"
#include "dsv41_sampling.hpp"
#include "dsv41_sram_layout.hpp"
#include "ep4_direct_c_api.h"
#include "ep4w_loader.hpp"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ep4_direct {

// Dynamic ECB patch tags shared across decode & macro-prefill DirectPlans
enum FullPatchTag : int {
    TAG_WIN_KV = 10,
    TAG_COMP_KV = 11,
    TAG_COMP_KV_STATE = 12,
    TAG_COMP_SC_STATE = 13,
    TAG_SLOT_Q = 20,
    TAG_SLOT_O = 21,
    TAG_SLOT_WIN_MASK = 22,
    TAG_SLOT_COMP_MASK = 23,
    TAG_SLOT_ROPE_POS = 24,
    TAG_SLOT_ATTN_SINK = 25,
    TAG_SLOT_ROPE_COS = 26,
    TAG_SLOT_ROPE_SIN = 27,
    TAG_SLOT_SEL_KV = 28,
    TAG_SLOT_SEL_MASK = 29,
    TAG_IDX_K_CHUNK = 30,
    TAG_IDX_SCORES_OUT = 31,
    TAG_IDX_COMP_KV = 32,
    TAG_COMP1_KV_PROJ = 33,
    TAG_COMP1_SC_PROJ = 34,
    TAG_COMP1_POS = 35,
    TAG_COMP1_LAT_OUT = 36,
    TAG_COMP1_VAL_OUT = 37,
    TAG_COMP1_NORM_W = 38,
    TAG_MTP_DRAFT_ROW = 40,
    TAG_IDX_Q = 41,
    TAG_IDX_W = 42,
    TAG_IDX_VLEN = 43,
    TAG_IDX_TOPK_OUT = 44,
    TAG_IDX_CAND_BITS = 45,
    TAG_IDX_CAND_HDR = 46,
};

// DeepSeek-V4.1-Flash-1017 Exact Full-Model Topology Helpers
struct Dsv41Topology {
    static constexpr uint32_t kNumBackboneLayers = 40;
    static constexpr uint32_t kNumMtpLayers = 3;
    static constexpr uint32_t kSlidingWindow = 128;
    static constexpr uint32_t kWindowBufCap = 256;     // Physical ring buffer stride >= kWindowRingDepth + 5
    static constexpr uint32_t kWindowRingDepth = 176;  // 128 + 48 (supports S<=16 decode & chunk<=48 prefill!)
    static constexpr uint32_t kCompStateLen = 64;      // > 48 + 1 (zero wrap overwrite for chunk<=48 & verify<=16!)
    static constexpr uint32_t kCompTileW = 512;        // index_topk = 512
    static constexpr uint32_t kIdxHeads = 32;
    static constexpr uint32_t kIdxHeadDim = 128;
    static constexpr uint32_t kIdxChunkL = 4096;
    static constexpr uint32_t kCandSourceLayer = 20;
    static constexpr uint32_t kCandTopkBlocks = 2048;
    static constexpr uint32_t kCandBlockSize = 8;
    static constexpr uint32_t kDsparkBlockSize = 5;
    static constexpr int32_t kDsparkNoiseToken = 128799;
    static constexpr uint32_t kVocabSize = 129280;
    static constexpr uint32_t kVocabShardTp4 = 32320;
    static constexpr uint32_t kDraftVocab = 32768;
    static constexpr uint32_t kMtpRoutedExperts = 128;
    static constexpr uint32_t kMtpLocalExperts = 32;
    static constexpr uint32_t kMtpTopK = 3;

    static constexpr uint32_t compress_ratio(uint32_t layer_id) {
        if (layer_id < 2) return 0;
        if (layer_id < 20) return 2;
        if (layer_id < 40) return 1;
        return 0;  // MTP 0..2
    }

    static constexpr bool is_engram_layer(uint32_t layer_id) { return layer_id == 1 || layer_id == 14; }
    static constexpr uint32_t engram_hash_idx(uint32_t layer_id) { return layer_id == 14 ? 1u : 0u; }

    static constexpr bool is_kv_source(uint32_t layer_id) {
        return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20;
    }

    // Returns KV pool index in {0: L2, 1: L8, 2: L14, 3: L20}, or -1 for L0/L1/MTP.
    static constexpr int kv_pool_index(uint32_t layer_id) {
        if (layer_id < 2 || layer_id >= 40) return -1;
        if (layer_id < 8) return 0;
        if (layer_id < 14) return 1;
        if (layer_id < 20) return 2;
        return 3;
    }

    static constexpr bool is_index_source(uint32_t layer_id) {
        return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20 ||
               layer_id == 24 || layer_id == 28 || layer_id == 32 || layer_id == 36;
    }

    static constexpr bool is_target_layer(uint32_t layer_id) {
        return layer_id == 37 || layer_id == 38 || layer_id == 39;
    }
};

// =============================================================================
// Full-Model 48 MiB SRAM Layout for Bucket Size R (1, 5, 6, 16, 48, 96)
// Every allocation >= sram_base + 0x10000 and strictly <= sram_base + 48 MiB!
// =============================================================================
struct FullEngineSramLayout {
    uint64_t sram_base = 0;
    uint64_t sram_size = 0;
    uint64_t usable_base = 0;
    uint32_t R = 0;
    uint32_t S_slots = 0;  // R * 6

    // Common intra-plan scratch (starts at usable_base)
    uint64_t x_norm = 0;        // BF16 [5120, R]
    uint64_t x_fp8 = 0;         // F8   [5120, R]
    uint64_t x_scale = 0;       // F32  [1, R]
    uint64_t hc_raw_mixes = 0;  // F32  [24, R] (MME hc_proj_bf16 -> direct_hc_sinkhorn Mode 1)
    uint64_t scratch_base = 0;

    // Stage E: Engram L1 / L14 (starts at usable_base)
    uint64_t eng_dec = 0;      // BF16 [6144, R] == [256, 24*R]
    uint64_t eng_fp8 = 0;      // F8   [6144, R]
    uint64_t eng_s = 0;        // F32  [1, R]
    uint64_t eng_wkv_raw = 0;  // BF16 [25600, R]

    // Stage A: Attention base (starts at scratch_base)
    uint64_t qa_kv_raw = 0;   // BF16 [1792, R]
    uint64_t qa_kv_dq = 0;    // BF16 [1792, R]
    uint64_t qr_fp8 = 0;      // F8   [1280, R]
    uint64_t qr_s = 0;        // F32  [1, R]
    uint64_t q_raw = 0;       // BF16 [12288, R] (covers both 8192 and 12288 index-source!)
    uint64_t q_dq_full = 0;   // BF16 [12288, R]
    uint64_t q_all = 0;       // BF16 [512, 16, R]
    uint64_t idx_q = 0;       // BF16 [128, 32, R]
    uint64_t o_bf16 = 0;      // BF16 [512, 16, R]
    uint64_t attn_sub_base = 0;

    // Sub-stage A_comp: Compressor & Indexer K prep (starts at attn_sub_base)
    uint64_t comp_x_f32 = 0;    // F32  [5120, R]
    uint64_t comp_kv_f32 = 0;   // F32  [512, R]
    uint64_t comp_sc_f32 = 0;   // F32  [512, R]
    uint64_t comp_lat_bf16 = 0; // BF16 [512, R]
    uint64_t comp_valid = 0;    // I32  [R]
    uint64_t idx_k_raw = 0;     // BF16 [128, R]
    uint64_t idx_k_norm = 0;    // BF16 [128, R]
    uint64_t idx_w_bf16 = 0;    // BF16 [32, R]

    // Sub-stage A1: Window (W=256) + Compressed (W=512) MLA (starts at attn_sub_base)
    uint64_t mla_S = 0;      // BF16 [512, R * 16]
    uint64_t mla_P = 0;      // BF16 [512, R * 16]
    uint64_t mla_PV = 0;     // F32  [512, R * 16]
    uint64_t mla_O_acc = 0;  // F32  [512, R * 16]
    uint64_t mla_m = 0;      // F32  [1, R * 16]
    uint64_t mla_l = 0;      // F32  [1, R * 16]
    uint64_t mla_alpha = 0;  // F32  [1, R * 16]
    // Batched Per-Slot MLA double-buffered scores/probs + SRAM-resident gathered KV (above peak_wo!)
    uint32_t bslot_B = 0;         // 2 (R=16), 8 (R=48), 16 (R=96)
    uint64_t mla_S1 = 0;          // BF16 [512, R * 16]
    uint64_t mla_P1 = 0;          // BF16 [512, R * 16]
    uint64_t bslot_win_kv = 0;    // BF16 [512, 256, bslot_B] (disjoint from A2 peak_wo for MTP 4-hg reuse!)
    uint64_t bslot_comp_kv = 0;   // BF16 [512, 512, bslot_B]

    // Sub-stage A2: wo_a + wo_b (starts at attn_sub_base)
    uint64_t o_g_fp8[2] = {0, 0};
    uint64_t o_g_s[2] = {0, 0};
    uint64_t woa_raw[2] = {0, 0};
    uint64_t woa_dq[2] = {0, 0};   // used in MTP 8-group path
    uint64_t wob_fp8 = 0;          // F8   [2048, R] (backbone) or [8192, R] (MTP)
    uint64_t wob_s = 0;            // F32  [1, R]
    uint64_t mtp_wob_bf16 = 0;     // BF16 [8192, R] (MTP 8-group concat)
    uint64_t attn_raw = 0;         // BF16 [5120, R]

    // Stage B: FFN + Overlapped MoE (starts at scratch_base)
    uint64_t router_logits = 0;
    uint64_t topk_idx = 0;
    uint64_t topk_w = 0;
    uint64_t plan1 = 0;
    uint64_t plan2 = 0;
    uint64_t slot_w = 0;
    uint64_t hot_plan1 = 0;
    uint64_t hot_plan2 = 0;
    uint64_t hot_slot_w = 0;
    uint64_t se_gu_raw = 0;
    uint64_t se_hq = 0;
    uint64_t se_hs = 0;
    uint64_t se_out_raw = 0;
    uint64_t rg_y13 = 0;
    uint64_t rg_y2 = 0;
    uint64_t rg_hq = 0;
    uint64_t rg_hs = 0;
    uint64_t moe_out_bf16 = 0;
    bool has_hot_scratch = false;
    uint64_t hot_y13 = 0;
    uint64_t hot_y2 = 0;
    uint64_t hot_hq = 0;
    uint64_t hot_hs = 0;
    uint64_t hot_out_bf16 = 0;

    // Decode: LM Head / Draft Head / MTP Main Proj (starts at usable_base)
    uint64_t head_norm = 0;      // BF16 [5120, R]
    uint64_t head_fp8 = 0;       // F8   [5120, R]
    uint64_t head_s = 0;         // F32  [1, R]
    uint64_t head_logits = 0;    // BF16 [32768, R] (covers both 32320 LM head & 32768 draft head!)
    uint64_t mtp_main_fp8 = 0;   // F8   [15360, R]
    uint64_t mtp_main_s = 0;     // F32  [1, R]
    uint64_t mtp_main_raw = 0;   // BF16 [5120, R]
    uint64_t mtp_main_dq = 0;    // BF16 [5120, R]

    // Accounting
    uint64_t peak_engram = 0;
    uint64_t peak_comp = 0;
    uint64_t peak_mla = 0;
    uint64_t peak_wo = 0;
    uint64_t peak_ffn = 0;
    uint64_t peak_head = 0;
    uint64_t total_peak = 0;

    static FullEngineSramLayout build(uint64_t sram_base, uint64_t sram_size, uint32_t R);
    std::string report() const;
};

// =============================================================================
// macro-chunk High-Throughput Macro-Chunk Prefill SRAM Layout (pt=512, q_tile=64, 45 MiB RMW-SRAM MoE)
// =============================================================================
struct PrefillMacroSramLayout {
    static constexpr uint32_t kSliceR = 512;
    static constexpr uint32_t kMaxMacro = 4096;  // Up to 8 slices of 512 amortized over ONE 96-expert MoE pass!
    static constexpr uint32_t kQTile = 64;
    static constexpr uint32_t kMoeCapMax = 256;
    static constexpr uint32_t kWinLinCap = 768;  // 128 prev + 512 cur + 128 pad
    static constexpr uint64_t kRmwSlotBytes = uint64_t(Dsv41Dims::H) * Dsv41Dims::MOE_I;  // 11.25 MiB per slot

    uint64_t sram_base = 0;
    uint64_t sram_size = 0;
    uint64_t usable_base = 0;

    // Stage E: Engram (R = 512)
    uint64_t eng_dec = 0;
    uint64_t eng_fp8 = 0;
    uint64_t eng_s = 0;
    uint64_t eng_wkv_raw = 0;

    // Phase A_pre: Common norm + Q-proj (Sub A_q) & Compressor (Sub A_comp, disjoint from A_q!)
    uint64_t x_norm = 0;
    uint64_t x_fp8 = 0;
    uint64_t x_scale = 0;
    uint64_t hc_raw_mixes = 0;  // F32  [24, R] (48 KiB, precomputed MME hc_proj_bf16_R512 -> direct_hc_sinkhorn Mode 1)
    uint64_t qa_kv_raw = 0;
    uint64_t qa_kv_dq = 0;
    uint64_t qr_fp8 = 0;
    uint64_t qr_s = 0;
    uint64_t q_raw = 0;
    uint64_t q_dq_full = 0;
    uint64_t comp_x_f32 = 0;
    uint64_t comp_kv_f32 = 0;
    uint64_t comp_sc_f32 = 0;
    uint64_t comp_lat_bf16 = 0;
    uint64_t comp_valid = 0;
    uint64_t idx_k_raw = 0;
    uint64_t idx_k_norm = 0;

    // Phase A_mla: Tiled FlashMLA (q_tile = 64, q_rows = 1024, W <= 512) + SRAM-Resident K6 Sel-512 (38.20 MiB!)
    uint64_t mla_S = 0;
    uint64_t mla_P = 0;
    uint64_t mla_PV = 0;
    uint64_t mla_O_acc = 0;
    uint64_t mla_m = 0;
    uint64_t mla_l = 0;
    uint64_t mla_alpha = 0;
    uint64_t sel_kv = 0;     // BF16 [512, 512, 64] = 32.00 MiB (SRAM-resident K6 selected KV!)
    uint64_t sel_mask = 0;   // BF16 [512, 64]      = 64 KiB    (SRAM-resident K6 selected mask!)

    // Phase A_post: Output LoRA (R = 512)
    uint64_t o_g_fp8[2] = {0, 0};
    uint64_t o_g_s[2] = {0, 0};
    uint64_t woa_raw[2] = {0, 0};
    uint64_t wob_fp8 = 0;
    uint64_t wob_s = 0;
    uint64_t attn_raw = 0;

    // Phase B_prep: FFN Norm + Router + Shared Expert (R = 512)
    uint64_t router_logits = 0;
    uint64_t se_gu_raw = 0;
    uint64_t se_hq = 0;
    uint64_t se_hs = 0;
    uint64_t se_out_raw = 0;

    // Phase B_moe: 45 MiB RMW-SRAM Routed FP4 MoE Tile (3x 11.25 MiB weight slots + cap<=256 activations!)
    uint64_t rmw_slot[3] = {0, 0, 0};
    uint64_t moe_x_tile = 0;
    uint64_t moe_xs_tile = 0;
    uint64_t moe_g_raw = 0;
    uint64_t moe_u_raw = 0;
    uint64_t moe_hq_tile = 0;
    uint64_t moe_hs_tile = 0;
    uint64_t moe_out_raw = 0;

    // Phase H_mtp: MTP Window Seed (R = 512)
    uint64_t mtp_main_fp8 = 0;
    uint64_t mtp_main_s = 0;
    uint64_t mtp_main_raw = 0;
    uint64_t mtp_main_dq = 0;

    // Accounting
    uint64_t peak_engram = 0;
    uint64_t peak_attn_q = 0;
    uint64_t peak_attn_comp = 0;
    uint64_t peak_attn_mla = 0;
    uint64_t peak_attn_mla_sel = 0;
    uint64_t peak_attn_post = 0;
    uint64_t peak_ffn_prep = 0;
    uint64_t peak_ffn_moe = 0;
    uint64_t peak_mtp_seed = 0;
    uint64_t total_peak = 0;

    static PrefillMacroSramLayout build(uint64_t sram_base, uint64_t sram_size);
    std::string report() const;
};

// =============================================================================
// Direct-SCAL CP4 Prefill SRAM Layout (64-Head MLA + 4-Shard Post/SE + cap=512 RMW-MoE)
// =============================================================================
struct Cp4SramLayout {
    static constexpr uint32_t kSliceR = 512;
    static constexpr uint32_t kQTile = 64;
    static constexpr uint32_t kNumHeads = 64;           // Unsharded 64 heads per rank!
    static constexpr uint32_t kMaxTpPerRank = 4096;     // 4 * 4096 = 16,384 global tokens per CP4 round!
    static constexpr uint32_t kMaxGlobalTokens = 16384;
    static constexpr uint32_t kMoeCapMax = 512;
    static constexpr uint64_t kRmwSlotBytes = uint64_t(Dsv41Dims::H) * Dsv41Dims::MOE_I;  // 11.25 MiB

    uint64_t sram_base = 0;
    uint64_t sram_size = 0;
    uint64_t usable_base = 0;

    // Stage CP4_MLA (64 heads x 64 tokens = 4096 q_rows -> 36.13 MiB <= 48 MiB, 2x ping-pong 8-qt pipeline!)
    uint64_t mla_S0[2] = {0, 0};      // BF16 [256, 4096] x2  4.00 MiB (window scores)
    uint64_t mla_P0[2] = {0, 0};      // BF16 [256, 4096] x2  4.00 MiB (window probs)
    uint64_t mla_S1[2] = {0, 0};      // BF16 [512, 4096] x2  8.00 MiB (comp/sel scores)
    uint64_t mla_P1[2] = {0, 0};      // BF16 [512, 4096] x2  8.00 MiB (comp probs; aliases sram_p_f8 in sel-f8!)
    uint64_t mla_PV = 0;              // F32  [512, 4096]     8.00 MiB (comp/sel PV)
    uint64_t mla_O_acc = 0;           // F32  [512, 4096]     8.00 MiB (window PV written directly here — zero acc0 memcpy!)
    uint64_t mla_m = 0;               // F32  [1, 4096]      16 KiB
    uint64_t mla_l[2] = {0, 0};       // F32  [1, 4096] x2   32 KiB
    uint64_t mla_alpha = 0;           // F32  [1, 4096]      16 KiB
    uint64_t sram_p_f8[2] = {0, 0};   // F8   [512, 4096] x2  4.00 MiB (aliases mla_P1[0/1]!)

    // Stage CP4_AttnPost (2x ping-pong 4 shards accumulated in SRAM F32 -> 34.08 MiB <= 48 MiB!)
    uint64_t o_g_fp8[2][2] = {{0, 0}, {0, 0}};
    uint64_t o_g_s[2][2] = {{0, 0}, {0, 0}};
    uint64_t woa_raw[2][2] = {{0, 0}, {0, 0}};
    uint64_t wob_fp8[2] = {0, 0};
    uint64_t wob_s[2] = {0, 0};
    uint64_t attn_raw[2] = {0, 0};
    uint64_t attn_acc_f32 = 0;  // F32 [5120, 512] 10.00 MiB in SRAM!

    // Stage CP4_FFNPrep (2x ping-pong 4 shared-expert shards accumulated in SRAM F32 -> 31.18 MiB <= 48 MiB!)
    uint64_t x_norm = 0;
    uint64_t x_fp8 = 0;
    uint64_t x_scale = 0;
    uint64_t hc_raw_mixes = 0;
    uint64_t router_logits = 0;
    uint64_t se_gu_raw[2] = {0, 0};
    uint64_t se_hq[2] = {0, 0};
    uint64_t se_hs[2] = {0, 0};
    uint64_t se_out_raw[2] = {0, 0};
    uint64_t se_acc_f32 = 0;  // F32 [5120, 512] 10.00 MiB in SRAM!

    // Stage CP4_FFNMoE (3 x 11.25 MiB RMW + ping-pong x[2]/hq[2] + aliased g/u/out -> 46.07 MiB <= 48 MiB!)
    uint64_t rmw_slot[3] = {0, 0, 0};
    uint64_t moe_x_tile[2] = {0, 0};
    uint64_t moe_xs_tile[2] = {0, 0};
    uint64_t moe_g_raw = 0;   // aliases moe_out_raw + 0
    uint64_t moe_u_raw = 0;   // aliases moe_out_raw + 2.25 MiB
    uint64_t moe_hq_tile[2] = {0, 0};
    uint64_t moe_hs_tile[2] = {0, 0};
    uint64_t moe_out_raw = 0;  // 5.00 MiB shared g/u/out buffer (lifetimes 100% disjoint!)

    uint64_t peak_mla = 0;
    uint64_t peak_attn_post = 0;
    uint64_t peak_ffn_prep = 0;
    uint64_t peak_ffn_moe = 0;
    uint64_t total_peak = 0;

    static Cp4SramLayout build(uint64_t sram_base, uint64_t sram_size);
    std::string report() const;
};

// =============================================================================
// Complete PyTorch-Free DeepSeek-V4.1-Flash Direct-SCAL Engine
// =============================================================================
class Dsv41FullEngine {
public:
    explicit Dsv41FullEngine(const Ep4DirectConfig& cfg);
    ~Dsv41FullEngine();
    Dsv41FullEngine(const Dsv41FullEngine&) = delete;
    Dsv41FullEngine& operator=(const Dsv41FullEngine&) = delete;

    // Exact 1:1 methods backing ep4_direct_c_api.h:
    void prefill(int32_t slot_id,
                 const int32_t* token_ids,
                 uint32_t n_tokens,
                 uint32_t start_pos,
                 const Ep4DirectSamplingParams* sampling,
                 int32_t* out_first_token,
                 int32_t* out_next_draft,
                 uint32_t* io_n_draft);

    void decode_step(const Ep4DirectDecodeSlot* slots, uint32_t n_slots, Ep4DirectDecodeOut* out_results);

    uint64_t kv_export(int32_t slot_id, uint32_t end_pos, void* dst_buf, uint64_t dst_cap, Ep4DirectKvBlobMeta* out_meta);

    void kv_import(int32_t slot_id, const void* src_buf, const Ep4DirectKvBlobMeta* meta);

    void free_slot(int32_t slot_id);

    Ep4DirectStats get_stats() const;

    const std::string& last_error() const { return last_error_; }
    void set_last_error(const std::string& err) { last_error_ = err; }
    void clear_last_error() { last_error_.clear(); }

    uint32_t rank() const { return rank_; }
    uint32_t world_size() const { return world_size_; }
    uint32_t max_batch() const { return max_batch_; }
    uint32_t slot_kv_cap() const { return slot_kv_cap_; }
    uint32_t slot_kv_cap(int32_t slot_id) const {
        return (slot_id >= 0 && static_cast<size_t>(slot_id) < slot_kv_caps_.size())
                   ? slot_kv_caps_[static_cast<size_t>(slot_id)]
                   : slot_kv_cap_;
    }

    // Monitor-budget accounting (CPU-only static audit asserting every plan <= 96 MME & <= 960 TPC monitors)
    struct PlanMonitorBudget {
        const char* name;
        uint32_t mme_mons;
        uint32_t tpc_mons;
    };
    static std::vector<PlanMonitorBudget> worst_case_monitor_budgets();

    // Per-stage decode & macro-prefill latency breakdown
    struct StepProfile {
        uint64_t decode_steps = 0;
        double backbone_attn_ms = 0.0;
        double backbone_ffn_ms = 0.0;
        double engram_ms = 0.0;
        double lm_head_ms = 0.0;
        double mtp_3l_ms = 0.0;
        double markov_32k_ms = 0.0;
        double hccl_ms = 0.0;
        double hccl_attn_ms = 0.0;
        double hccl_ffn_ms = 0.0;
        double total_ms = 0.0;
        // macro-chunk Macro-Prefill telemetry
        uint64_t prefill_calls = 0;
        uint64_t prefill_tokens = 0;
        uint64_t prefill_moe_tiles_128 = 0;
        uint64_t prefill_moe_tiles_256 = 0;
        double prefill_attn_ms = 0.0;
        double prefill_engram_ms = 0.0;
        double prefill_shared_ffn_ms = 0.0;
        double prefill_routed_moe_ms = 0.0;
        double prefill_mtp_seed_ms = 0.0;
        double prefill_lm_head_ms = 0.0;
        double prefill_hccl_ms = 0.0;
        double prefill_total_ms = 0.0;
    };
    StepProfile get_profile() const { return profile_; }
    void reset_profile() { profile_ = {}; }
    void print_profile(FILE* out = stdout) const;

    // 1-card full-model stage-by-stage silicon parity verification against direct_golden_full
    // (embed, L1_engram, L2_kvsrc, L14_engram, L39_head_mtp). Returns 0 if all checked stages pass.
    int run_parity_full(const std::string& golden_dir, const std::string& dump_dir = "");

    // Layer-0 sub-stage Decode-48 vs Macro-RMW diagnostic (attn_out, topk, shared_out, routed_out, ffn_total, x_post_ffn).
    // Returns true iff all L0 mathematical parity gates pass (topk exact, attn>=0.9999, shared/routed>=0.999, x_post>=0.9995).
    bool run_prefill_l0_diag(const int32_t* token_ids, uint32_t n_tokens);

private:
    struct FullMmeBundle {
        uint32_t R = 0;
        MmeTemplate wqa_kv;
        MmeTemplate wqb;
        MmeTemplate wqb_idx;
        MmeTemplate woa_1g;
        MmeTemplate wob;
        MmeTemplate mla_qk_w256;
        MmeTemplate mla_pv_w256;
        MmeTemplate mla_qk_w512;
        MmeTemplate mla_pv_w512;
        MmeTemplate router;
        MmeTemplate shared_w13;
        MmeTemplate shared_w2;
        MmeTemplate engram_wkv;
        MmeTemplate comp_wkv_f32;
        MmeTemplate comp_wkv_bf16;
        MmeTemplate idx_wk;
        MmeTemplate idx_wproj;
        MmeTemplate lm_head_bf16;
        MmeTemplate mtp_main_proj;
        bool has_sel_mla = false;
        MmeTemplate mla_sel_qk_w512;
        MmeTemplate mla_sel_pv_w512;
        MmeTemplate idx_qk_l4096;
        bool has_mtp_draft = false;
        MmeTemplate mtp_wob;
        MmeTemplate mtp_router;
        MmeTemplate draft_head_32k_bf16;
        bool has_hc_proj_bf16 = false;
        MmeTemplate hc_proj_bf16;
        // Wave F4+ Batched Per-Slot Decode MLA (consolidated 5-plan variants across non-spec M=16 & spec M=96, plus MTP M=80!)
        struct BslotMmeSet {
            uint32_t B = 0;
            uint32_t rows_per_slot = 0;  // 1 (M=16) or 6 (M=96)
            MmeTemplate qk_w256;
            MmeTemplate pv_w256;
            MmeTemplate qk_w512;
            MmeTemplate pv_w512;
        };
        std::vector<BslotMmeSet> bslot_mme_sets;
        uint32_t bslot_B = 0;
        bool has_mtp_bslot_mla = false;
        MmeTemplate mtp_bslot_qk_w256;
        MmeTemplate mtp_bslot_pv_w256;
    };

    struct BslotPlanVariant {
        uint32_t B = 0;
        uint32_t rows_per_slot = 0;  // 1 (non-spec M=16) or 6 (spec M=96)
        // 5 consolidated zero-patch plans covering all 40 layers: 0=L0..1 win-only, 1..4=KV pools 0..3
        std::array<std::unique_ptr<DirectPlan>, 5> plans;
        // Batched-Slot: zero-patch batched-slot Window + K6 Selected-512 MLA (reused across all L2..L39 when clen > 512!)
        std::unique_ptr<DirectPlan> plan_sel512;
    };

    struct BackboneLayerPlans {
        std::unique_ptr<DirectPlan> attn_fast;      // Fused single-slot (compress_len <= 512) Attention
        std::unique_ptr<DirectPlan> attn_pre;       // General path: projections + RoPE + KV scatter -> HBM Q (& comp proj)
        std::unique_ptr<DirectPlan> comp_r2_single; // Single-slot K6 path (L2/L8/L14): full-R r2 pool + idx_wk + scatter
        std::unique_ptr<DirectPlan> comp_r2_multi;  // Multi-slot path (L2/L8/L14): 0-patch parallel r2 pool + idx_wk + scatter
        std::unique_ptr<DirectPlan> comp_r2_finish; // General path (L2/L8/L14): idx_wk + RoPE + scatter after per-slot pool
        std::unique_ptr<DirectPlan> mla_sel512;     // Per-layer single-slot K6 Window+Sel512 MLA (0-flush cached!)
        std::unique_ptr<DirectPlan> attn_post;      // SRAM o_g_fp8[0/1] -> wo_a + wo_b -> comm_send (chain w/ plan_o_group_quant if O in HBM!)
        std::unique_ptr<DirectPlan> ffn;            // hc_post(attn) + ffn_sinkhorn + overlapped shared || FP4 MoE
        std::unique_ptr<DirectPlan> ffn_prep_rmw;   // hc_post + norm + router/topk + shared->f32 (RMW-SRAM MME MoE!)
        bool hc_attn_inlined = false;               // true iff attn_fast & attn_pre/post inline hc_proj_m0 + hc_sinkhorn_m1
        bool hc_ffn_inlined_rmw = false;            // true iff ffn_prep_rmw inlines hc_proj_m0 + hc_sinkhorn_m1
    };

    struct IdxEmitTier {
        uint32_t max_L = 0;
        uint64_t last_topk_addr = 0;
        std::unique_ptr<DirectPlan> plan;
    };

    struct BucketRuntime {
        static constexpr uint32_t kIdxScorePoolSize = 8;
        static constexpr uint32_t kMaxChainSlots = 16;

        uint32_t R = 0;
        int32_t last_fast_slot = -1;
        FullEngineSramLayout sram;
        FullMmeBundle mme;
        std::unique_ptr<DirectPlan> plan_embed;
        std::unique_ptr<DirectPlan> plan_o_group_quant;          // Shared layer-independent HBM o_bf16 -> SRAM o_g_fp8[0/1] (saves 200 plans!)
        std::unique_ptr<DirectPlan> plan_post_ffn;               // Shared layer-independent hc_post(ffn) (saves 39 copies/bucket!)
        std::unique_ptr<DirectPlan> plan_hc_attn_mix;            // Zero-patch 24-TPC hc_proj+Sinkhorn (overlapped w/ HCCL #1!)
        std::unique_ptr<DirectPlan> plan_hc_ffn_mix;             // Zero-patch 24-TPC hc_proj+Sinkhorn (overlapped w/ HCCL #2!)
        std::unique_ptr<DirectPlan> plan_ag4_reduce;             // Decode: 24-TPC AllGather4 -> local BF16 sum (`ag_local` mode, R<=6)
        std::unique_ptr<DirectPlan> plan_moe_finalize_rmw;       // Wave D (R>=48): pf.comm_acc_f32[0..R) -> comm_send_hbm_[0..R) BF16
        std::array<std::unique_ptr<DirectPlan>, 2> plan_engram;  // 0 -> L1, 1 -> L14
        std::vector<BackboneLayerPlans> layers;                  // 40 layers
        std::vector<BslotPlanVariant> bslot_variants;            // Consolidated 5-plan zero-patch batched-slot MLA!
        std::unique_ptr<DirectPlan> plan_lm_head;
        std::unique_ptr<DirectPlan> plan_mtp_seed;
        // Per-slot single-slot MLA plans for General Path (Window + Direct Comp OR Gathered Sel-512 Comp)
        std::unique_ptr<DirectPlan> plan_mla_win_only;
        std::unique_ptr<DirectPlan> plan_mla_win_plus_comp;
        std::unique_ptr<DirectPlan> plan_mla_win_plus_sel512;
        // Lazy-allocated per-slot MLA plan pool for chained multi-slot decode (1 run_chain per layer!)
        std::array<std::unique_ptr<DirectPlan>, kMaxChainSlots> plan_mla_win_pool;
        std::array<std::unique_ptr<DirectPlan>, kMaxChainSlots> plan_mla_comp_pool;
        std::array<std::unique_ptr<DirectPlan>, kMaxChainSlots> plan_mla_sel512_pool;
        // K6 Indexer chunk plans (when compress_len > 512; supports full multi-chunk 131K+!)
        std::unique_ptr<DirectPlan> plan_idx_score_chunk;                            // General multi-chunk / multi-slot scorer
        std::array<std::unique_ptr<DirectPlan>, kIdxScorePoolSize> plan_idx_score_pool;  // Chained chunk pool (up to 8x/chain!)
        std::array<std::unique_ptr<DirectPlan>, 4> plan_idx_score_ch0;               // Per-pool chunk-0 single-slot (0-flush cached!)
        std::vector<IdxEmitTier> idx_emit_tiers;                                     // Tight tiered direct_k6_block8 emit plans
        std::unique_ptr<DirectPlan> plan_idx_l20_build;                              // On-device L20 block-8 candidate bitmap builder
        std::unique_ptr<DirectPlan> plan_idx_l20_apply;                              // On-device L24/28/32/36 score masker
        std::array<std::unique_ptr<DirectPlan>, 4> plan_idx_gather_kv;               // Per-pool gather with exact pool comp_cap (0-patch!)
    };

    struct MtpBucketRuntime {
        uint32_t R = 0;  // 5 (single-slot fast path) or 16/48/96 (batched multi-slot path)
        int32_t last_draft_slot = -1;
        FullEngineSramLayout sram;
        FullMmeBundle mme;
        std::unique_ptr<DirectPlan> plan_embed;
        // Split unsharded 64-head DSparkAttention:
        //   - R == 5 (single-slot): 3 chained plans (attn_prep -> attn_hg01 -> attn_hg23)
        //   - R >  5 (multi-slot):  attn_prep -> 4x [attn_hg_q -> B x R=5 mtp_mla_slot_pool -> attn_hg_o]
        std::array<std::unique_ptr<DirectPlan>, 3> attn_prep;
        std::array<std::unique_ptr<DirectPlan>, 3> attn_hg01;
        std::array<std::unique_ptr<DirectPlan>, 3> attn_hg23;
        std::array<std::array<std::unique_ptr<DirectPlan>, 4>, 3> attn_hg_q;
        std::array<std::array<std::unique_ptr<DirectPlan>, 4>, 3> attn_hg_o;
        std::array<std::unique_ptr<DirectPlan>, 3> bslot_gather;
        std::array<std::array<std::unique_ptr<DirectPlan>, 4>, 3> bslot_mla;
        std::array<std::unique_ptr<DirectPlan>, 3> ffn;        // sharded TP4 shared + EP4 32-expert FP4 MoE
        std::array<std::unique_ptr<DirectPlan>, 3> ffn_prep_rmw;  // MTP-Chain (R>=20): prep for 2-OP RMW-SRAM MoE
        std::unique_ptr<DirectPlan> plan_moe_finalize_rmw;        // MTP-Chain (R>=20): pf.comm_acc_f32 -> comm_send_hbm_
        std::unique_ptr<DirectPlan> plan_post_ffn;             // shared layer-independent hc_post(ffn)
        std::unique_ptr<DirectPlan> plan_draft_head;           // hc_pre + mtp.2.norm + draft_head_32k_bf16
    };

    struct SlotState {
        bool active = false;
        uint32_t seq_len = 0;  // next writable position (number of cached tokens)
        std::vector<int32_t> engram_history;
        std::vector<int32_t> pending_dspark_draft;
        std::vector<DraftDist> pending_dspark_dists;
        DsparkTreePlan pending_tree_plan;
    };

    struct BatchRowSpec {
        int32_t slot_id = 0;
        int32_t pos = 0;
        int32_t token_id = 0;
        bool is_real = false;
    };

    // Core config
    uint32_t rank_ = 0;
    uint32_t world_size_ = 4;
    uint32_t device_module_id_ = 0;
    uint32_t max_batch_ = 32;
    uint32_t max_seq_len_cfg_ = 1048576;
    uint32_t max_draft_tokens_ = 15;
    uint32_t slot_kv_cap_ = 4096;  // Actual per-slot global KV capacity allocated in HBM
    uint32_t max_rope_seq_ = 65536;
    uint32_t max_idx_chunks_ = 1;
    uint32_t max_idx_L_ = Dsv41Topology::kIdxChunkL;
    bool enable_hot_tp4_ = true;
    bool enable_cp4_prefill_ = false;
    bool enable_stoch_dspark_ = true;    // Decode: true p/q stochastic DSpark drafting when T > 0 (EP4_DIRECT_STOCH_DSPARK)
    bool enable_flash_mla_r1_ = false;   // 8-TPC H-split: 16-TPC 1-pass FlashMLA-Decode at R=1 (EP4_DIRECT_FLASH_MLA_R1=1)
    bool enable_rgemv_dual_ = false;     // 8-TPC H-split: Dual-issue HW-LUT+VPU FP4 RGEMV at R<=6 (EP4_DIRECT_RGEMV_DUAL=1)
    bool enable_hc_split8_ = false;      // 8-TPC H-split: 8-TPC H-split hc_post_pre_rmsnorm at R=1 (EP4_DIRECT_HC_SPLIT8=1)
    bool enable_ag4_local_ = false;      // 8-TPC H-split: Direct-mesh AllGather4 + local BF16 sum (EP4_DIRECT_HCCL_MODE=ag_local)
    bool enable_kv_offload_ = false;     // Host-RAM K6-selective comp_kv-in-RAM offload (EP4_DIRECT_KV_OFFLOAD=1)
    bool enable_dspark_tree_ = true;     // S=6 Top-2 root branch speculative tree (EP4_DIRECT_DSPARK_TREE=0 disables)
    double dspark_tree_thresh_ = 0.95;
    double dspark_tree_min_b2_ = 0.02;
    uint32_t cp4_min_len_ = 2048u;
    uint32_t max_bucket_r_ = 96;
    static constexpr uint32_t kMaxMtpBatchSlots = 16u;
    std::string pack_path_;
    std::string desc_dir_;
    std::string engram_l1_json_;
    std::string hccl_rendezvous_;
    std::vector<std::string> tpc_dirs_;

    // Runtime & model ownership
    std::unique_ptr<DeviceSession> session_;
    std::unique_ptr<DirectRuntime> rt_;
    std::unique_ptr<DirectHcclBridge> hccl_;
    std::unique_ptr<Ep4wLoader> loader_;
    Ep4wHbmResident resident_;
    std::unique_ptr<KernelRegistry> kernels_;
    EngramHasher engram_hasher_;
    EngramHostStore engram_store_;

    // Persistent HBM tables & cross-HCCL buffers (ZERO persistent SRAM!)
    uint64_t total_hbm_allocated_ = 0;
    DeviceMem fp4_lut_hbm_;
    DeviceMem engram_lut_hbm_;
    DeviceMem dummy_hot_map_hbm_;
    DeviceMem rope_base_cos_hbm_, rope_base_sin_hbm_;
    DeviceMem rope_yarn_cos_hbm_, rope_yarn_sin_hbm_;

    // Persistent per-slot KV caches in HBM
    DeviceMem backbone_win_kv_hbm_;  // [40, max_batch, 256, 512] BF16
    DeviceMem mtp_win_kv_hbm_;       // [3, max_batch, 256, 512] BF16
    uint64_t win_slot_bytes_ = 0;
    uint64_t win_layer_bytes_ = 0;

    std::array<DeviceMem, 4> global_comp_kv_hbm_;  // [total_kv_units_, unit_rows, 512] BF16 (contiguous per slot!)
    std::array<DeviceMem, 4> global_idx_k_hbm_;    // [total_kv_units_, unit_rows, 128] BF16 (+1 chunk guard tail)
    std::array<uint32_t, 4> comp_cap_per_pool_{};  // max single-slot usable rows (slot 0) per pool
    std::array<uint32_t, 4> unit_rows_per_pool_{}; // virtual unit rows (8192 for ratio-2, 16384 for ratio-1)
    uint32_t total_kv_units_ = 0;                  // total allocated virtual units across all slots (idx_k & default comp_kv)
    uint32_t total_comp_kv_units_ = 0;             // allocated HBM units for global_comp_kv_hbm_ (== max_batch_ when kv_offload ON)
    std::vector<uint32_t> slot_kv_caps_;           // per-slot token capacity (asymmetric: slot0=1M, slot1=128K, 2..=16K)
    std::vector<uint32_t> slot_unit_base_;         // per-slot starting unit index inside global_idx_k (and default comp_kv)
    std::vector<uint32_t> slot_comp_unit_base_;    // per-slot starting unit index inside global_comp_kv_hbm_

    std::array<DeviceMem, 3> comp_kv_state_hbm_;     // [max_batch + 1, 64, 512] F32 (last batch = trash slot!)
    std::array<DeviceMem, 3> comp_score_state_hbm_;  // [max_batch + 1, 64, 512] F32
    uint64_t comp_state_slot_bytes_ = 0;

    // Persistent cross-HCCL activation / control / comm HBM buffers
    DeviceMem x_res_hbm_;            // BF16 [5120, 4, max_R]
    DeviceMem pre_mix_hbm_;          // F32  [4, max_R]
    DeviceMem attn_hc_pre_hbm_;      // F32  [4, max_R]
    DeviceMem attn_hc_post_hbm_;     // F32  [4, max_R]
    DeviceMem attn_hc_comb_hbm_;     // F32  [4, 4, max_R]
    DeviceMem ffn_hc_post_hbm_;      // F32  [4, max_R]
    DeviceMem ffn_hc_comb_hbm_;      // F32  [4, 4, max_R]
    std::array<DeviceMem, 3> target_h_hbm_;  // BF16 [5120, max_R] x 3 (L37, L38, L39)
    DeviceMem comm_send_hbm_;        // BF16 [5120, max_R]
    DeviceMem comm_recv_hbm_;        // BF16 [5120, max_R]
    DeviceMem comm_ag4_hbm_;         // BF16 [5120, 6, world_size] (Decode: EP4_DIRECT_HCCL_MODE=ag_local)
    DeviceMem logits_hbm_;           // BF16 [32320, max_R]
    DeviceMem logits_ag_hbm_;        // BF16 [world_size, max_R, 32320] (single batched AllGather for T > 0!)
    HostMem logits_ag_host_;         // Pinned host mirror of logits_ag_hbm_ (0 mmap / 0 memcpy / 0 page faults!)
    DeviceMem argmax_val_hbm_;       // F32  [max_R]
    DeviceMem argmax_id_hbm_;        // I32  [max_R]
    DeviceMem ag_val_hbm_;           // F32  [world_size * max_R]
    DeviceMem ag_id_hbm_;            // I32  [world_size * max_R]

    // Pre-converted BF16 mHC projection weights for decode/MTP MME hc_proj_bf16 (75 MiB backbone + 5.6 MiB MTP)
    static constexpr uint64_t kHcFnBf16LayerBytes = uint64_t(24u) * 4u * Dsv41Dims::H * 2ull;
    bool has_hc_fn_bf16_ = false;
    bool has_mtp_hc_fn_bf16_ = false;
    DeviceMem hc_attn_fn_bf16_hbm_;      // BF16 [20480, 24, n_layers]
    DeviceMem hc_ffn_fn_bf16_hbm_;       // BF16 [20480, 24, n_layers]
    DeviceMem hc_attn_scale_all_hbm_;    // F32  [3, n_layers]
    DeviceMem hc_attn_base_all_hbm_;     // F32  [24, n_layers]
    DeviceMem hc_ffn_scale_all_hbm_;     // F32  [3, n_layers]
    DeviceMem hc_ffn_base_all_hbm_;      // F32  [24, n_layers]
    DeviceMem hc_attn_lid_hbm_;          // I32  [2] ([0]=cur_li, [1]=n_layers)
    DeviceMem hc_ffn_lid_hbm_;           // I32  [2] ([0]=cur_li, [1]=n_layers)
    DeviceMem hc_raw_mixes_hbm_;         // F32  [24, max_R]
    DeviceMem hc_rrms_hbm_;              // F32  [1, max_R]
    DeviceMem mtp_hc_attn_fn_bf16_hbm_;  // BF16 [20480, 24, 3]
    DeviceMem mtp_hc_ffn_fn_bf16_hbm_;   // BF16 [20480, 24, 3]

    // General-path / K6 / Engram HBM staging
    DeviceMem q_all_hbm_;            // BF16 [512, 16, max_R]
    DeviceMem o_bf16_hbm_;           // BF16 [512, 16, max_R]
    DeviceMem comp_kv_f32_hbm_;      // F32  [512, max_R] (General path ratio-2 per-slot pooling)
    DeviceMem comp_sc_f32_hbm_;      // F32  [512, max_R]
    DeviceMem comp_lat_hbm_;         // BF16 [512, max_R]
    DeviceMem comp_valid_hbm_;       // I32  [max_R]
    DeviceMem idx_q_hbm_;            // BF16 [128, 32, 2*max_R]
    DeviceMem idx_w_hbm_;            // BF16 [32, 2*max_R]
    DeviceMem idx_dots_hbm_;         // BF16 [4096, 32, max_R]
    DeviceMem idx_scores_hbm_;       // BF16 [max_idx_L_, max_R]
    DeviceMem idx_meta_hbm_;         // I32  [meta_cols(max_idx_L_), max_R]
    DeviceMem idx_topk_hbm_;         // I32  [512, 2*max_R]
    DeviceMem idx_valid_len_hbm_;    // I32  [max_R] (total compressed valid_len for k6_threshold_emit)
    DeviceMem idx_chunk_vlen_hbm_;   // I32  [max_idx_chunks_ * max_R] (per-4096-chunk valid_len for k6_indexer_score)
    DeviceMem idx_l20_cand_bits_hbm_;  // U32  [1024, 2*max_R] (on-device L20 block-8 candidate bitmaps)
    DeviceMem idx_l20_cand_hdr_hbm_;   // I32  [64, 2*max_R]   (256B-aligned per-row active flags)
    DeviceMem sel_kv_hbm_;           // BF16 [512, 512, max_R]
    DeviceMem sel_mask_hbm_;         // BF16 [512, max_R]
    DeviceMem engram_packed_hbm_;    // U8   [264, 24 * max_R]
    DeviceMem engram_tok_mask_hbm_;  // I32  [max_R]

    // Step metadata in HBM
    DeviceMem token_ids_hbm_;        // I32  [max_R]
    DeviceMem rope_pos_hbm_;         // I32  [2 * max_R]
    DeviceMem kv_slots_hbm_;         // I32  [2, max_R]
    DeviceMem comp_gpos_r2_hbm_;     // I32  [max_R]
    DeviceMem comp_slots_r2_hbm_;    // I32  [2, max_R]
    DeviceMem comp_slots_r1_hbm_;    // I32  [2, max_R]
    DeviceMem comp_lat_slots_r2_hbm_; // I32 [2, max_R] (kv_offload: 1-unit HBM ring coords for comp_kv)
    DeviceMem comp_lat_slots_r1_hbm_; // I32 [2, max_R]
    DeviceMem comp_pos_slot_hbm_;    // I32  [2, max_R] ([0, r] = pos or -1, [1, r] = slot_id) for flags=8 multi-slot r2
    DeviceMem row_batch_idx_hbm_;    // I32  [max_R]
    DeviceMem win_mask_hbm_;         // BF16 [256, 2 * max_R]
    DeviceMem comp_mask_r2_hbm_;     // BF16 [512, 2 * max_R]
    DeviceMem comp_mask_r1_hbm_;     // BF16 [512, 2 * max_R]
    DeviceMem bslot_win_ids_hbm_;    // I32  [32] (batched-slot backbone win_kv slot_ids)
    DeviceMem bslot_unit_ids_hbm_;   // I32  [32] (batched-slot backbone comp_kv unit_base ids)
    DeviceMem bslot_layer_id_hbm_;   // I32  [2]  ([0]=cur_layer_id, [1]=max_batch_ for consolidated 5-plan bslot)
    DeviceMem attn_sink_all_hbm_;    // F32  [16, 40] (all 40 backbone layers' local attn_sink packed contiguously)
    DeviceMem bslot_cur_sink_hbm_;   // F32  [16] (current layer's attn_sink copied on-device by Mode 7 gwin)
    DeviceMem mtp_bslot_ids_hbm_;    // I32  [32] (batched-slot MTP win_kv slot_ids)

    // MTP HBM staging
    DeviceMem mtp_x_res_hbm_;        // BF16 [5120, 4, max_mtp_R]
    DeviceMem mtp_pre_mix_hbm_;      // F32  [4, max_mtp_R]
    DeviceMem mtp_qr_fp8_hbm_;       // F8   [1280, max_mtp_R] (handed off attn_prep -> attn_hg01 -> attn_hg23)
    DeviceMem mtp_qr_s_hbm_;         // F32  [1, max_mtp_R]
    DeviceMem mtp_wob_bf16_hbm_;     // BF16 [8192, max_mtp_R] (collects all 8 wo_a groups across hg01 & hg23)
    DeviceMem mtp_draft_logits_hbm_; // BF16 [32768, max_mtp_R]
    DeviceMem mtp_markov_tok_hbm_;   // I32  [max_batch]
    DeviceMem mtp_markov_toks_hbm_;  // I32  [6 * 64] (6 x 256B-aligned slots for 0-patch chained 5-step Markov)
    DeviceMem mtp_markov_ids_hbm_;   // I32  [5 * 64] (5 x 256B-aligned shortlist argmax outputs)
    DeviceMem mtp_markov_emb_hbm_;   // BF16 [256, max_batch]
    DeviceMem mtp_markov_bias_hbm_;  // BF16 [32768, max_batch]
    DeviceMem mtp_markov_max_hbm_;   // F32  [max_batch]
    DeviceMem mtp_markov_id_hbm_;    // I32  [max_batch]
    DeviceMem mtp_mask_hbm_;         // BF16 [256, max_mtp_R]
    DeviceMem mtp_pos_hbm_;          // I32  [max_mtp_R]
    DeviceMem mtp_kv_slots_hbm_;     // I32  [2, max_mtp_R]
    std::unordered_map<uint32_t, MmeTemplate> markov_mme_by_b_;
    std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> markov_step_plans_;
    std::array<std::unique_ptr<DirectPlan>, Dsv41Topology::kDsparkBlockSize> markov_plans_b1_;
    std::unordered_map<uint32_t, std::array<std::unique_ptr<DirectPlan>, Dsv41Topology::kDsparkBlockSize>>
        markov_chains_by_b_;
    std::unordered_map<uint32_t, std::array<std::unique_ptr<DirectPlan>, Dsv41Topology::kDsparkBlockSize>>
        markov_stoch_chains_by_b_;
    std::vector<int32_t> draft_vocab_ids_host_;  // [32768] global vocab IDs for CPU AVX2 shortlist stochastic sampling
    HostMem mtp_markov_comb_host_;               // Pinned BF16 [32768, max_batch] for zero-copy stochastic Markov D2H

    // Host-RAM K6-selective comp_kv-in-RAM offload state
    std::unique_ptr<PagedKvOffloadManager> kv_offload_mgr_;
    HostMem kv_offload_sel_kv_host_;
    HostMem kv_offload_sel_mask_host_;
    HostMem kv_offload_topk_host_;
    HostMem kv_offload_comp_mirror_host_;
    std::array<std::unique_ptr<DirectPlan>, kMaxMtpBatchSlots> mtp_mla_slot_pool_;
    std::unique_ptr<DirectPlan> plan_comp_r2_1row_;  // Slot-isolated S=1 ratio-2 pool for General Path (B > 1)

    // Precompiled bucket runtimes
    struct PrefillMacroRuntime;
    struct PrefillRuntimeDeleter {
        void operator()(PrefillMacroRuntime* p) const noexcept;
    };
    struct Cp4PrefillRuntime;
    struct Cp4RuntimeDeleter {
        void operator()(Cp4PrefillRuntime* p) const noexcept;
    };
    std::vector<uint32_t> available_buckets_;
    std::unordered_map<uint32_t, std::unique_ptr<BucketRuntime>> buckets_;
    std::vector<uint32_t> available_mtp_buckets_;
    std::unordered_map<uint32_t, std::unique_ptr<MtpBucketRuntime>> mtp_buckets_;
    std::unique_ptr<PrefillMacroRuntime, PrefillRuntimeDeleter> prefill_rt_;
    std::unique_ptr<Cp4PrefillRuntime, Cp4RuntimeDeleter> cp4_rt_;

    // Persistent background CPU Engram prefetch worker for decode (overlaps L1 w/ L0 & L14 w/ L1..L13!)
    struct DecodeEngramWorker {
        std::mutex mu;
        std::condition_variable cv;
        std::thread thr;
        bool stop = false;
        bool pending = false;
        bool active = false;
        uint32_t req_R = 0;
        std::vector<BatchRowSpec> req_rows;
        bool req_tree_branch = false;
        int32_t req_tree_pos0 = 0;
        std::array<int32_t, 2> req_tree_b_comp = {EngramDims::kDeadToken, EngramDims::kDeadToken};
        std::array<bool, 2> ready = {true, true};
        std::array<HostMem, 2> packed_host;
        HostMem tok_mask_host;
        std::vector<int64_t> row_ids;
    };
    std::unique_ptr<DecodeEngramWorker> eng_dec_worker_;

    // Host slot state & telemetry
    std::vector<SlotState> slots_;
    double last_step_ms_ = 0.0;
    StepProfile profile_{};
    bool in_decode_profile_ = false;
    std::string last_error_;

    // Low-latency 4-card PCIe-SHM collective arena (for small R <= 6 decode BF16 AllReduce & LM-Head argmax AG)
    bool enable_fast_ar_ = true;
    uint32_t fast_ar_max_r_ = 6u;
    void* fast_ar_shm_raw_ = nullptr;
    size_t fast_ar_shm_bytes_ = 0;
    uint64_t fast_ar_shm_dev_va_ = 0;
    uint64_t fast_ar_send_va_ = 0;
    uint64_t fast_ar_recv_va_ = 0;
    uint64_t fast_ar_argmax_val_va_ = 0;
    uint64_t fast_ar_argmax_id_va_ = 0;
    uint64_t fast_ar_seq_ = 1u;

    // Address helpers
    bool use_fast_ar_for(uint32_t R) const {
        return (fast_ar_shm_dev_va_ != 0ull && world_size_ == 4u && R <= fast_ar_max_r_);
    }
    uint64_t comm_send_addr(uint32_t R) const {
        return use_fast_ar_for(R) ? fast_ar_send_va_ : comm_send_hbm_.addr();
    }
    uint64_t comm_recv_addr() const {
        return (world_size_ > 1) ? comm_recv_hbm_.addr() : comm_send_hbm_.addr();
    }
    uint64_t comm_recv_addr(uint32_t R) const {
        if (use_fast_ar_for(R)) return fast_ar_recv_va_;
        return (world_size_ > 1) ? comm_recv_hbm_.addr() : comm_send_hbm_.addr();
    }
    uint64_t argmax_val_addr(uint32_t R) const {
        return use_fast_ar_for(R) ? fast_ar_argmax_val_va_ : argmax_val_hbm_.addr();
    }
    uint64_t argmax_id_addr(uint32_t R) const {
        return use_fast_ar_for(R) ? fast_ar_argmax_id_va_ : argmax_id_hbm_.addr();
    }
    void init_fast_ar_shm();
    void destroy_fast_ar_shm() noexcept;
    void fast_ar_all_reduce_bf16(size_t elems);
    void fast_ar_all_gather_argmax(uint32_t R, float* all_vals, int32_t* all_ids);
    uint64_t backbone_win_slot_addr(uint32_t layer_id, int32_t slot_id) const {
        return backbone_win_kv_hbm_.addr() + uint64_t(layer_id) * win_layer_bytes_ + uint64_t(slot_id) * win_slot_bytes_;
    }
    uint64_t mtp_win_slot_addr(uint32_t stage_id, int32_t slot_id) const {
        return mtp_win_kv_hbm_.addr() + uint64_t(stage_id) * win_layer_bytes_ + uint64_t(slot_id) * win_slot_bytes_;
    }
    uint64_t comp_kv_slot_addr(uint32_t pool_idx, int32_t slot_id) const {
        return global_comp_kv_hbm_[pool_idx].addr() +
               uint64_t(slot_comp_unit_base_[static_cast<size_t>(slot_id)]) * unit_rows_per_pool_[pool_idx] *
                   Dsv41Dims::KV_DIM * 2ull;
    }
    uint64_t lat_cslots_addr(uint32_t ratio) const {
        if (enable_kv_offload_) {
            return (ratio == 2u) ? comp_lat_slots_r2_hbm_.addr() : comp_lat_slots_r1_hbm_.addr();
        }
        return (ratio == 2u) ? comp_slots_r2_hbm_.addr() : comp_slots_r1_hbm_.addr();
    }
    uint64_t idx_k_slot_addr(uint32_t pool_idx, int32_t slot_id) const {
        return global_idx_k_hbm_[pool_idx].addr() +
               uint64_t(slot_unit_base_[static_cast<size_t>(slot_id)]) * unit_rows_per_pool_[pool_idx] *
                   Dsv41Topology::kIdxHeadDim * 2ull;
    }
    uint64_t comp_kv_state_slot_addr(uint32_t pool_idx, int32_t slot_id) const {
        return comp_kv_state_hbm_[pool_idx].addr() + uint64_t(slot_id) * comp_state_slot_bytes_;
    }
    uint64_t comp_score_state_slot_addr(uint32_t pool_idx, int32_t slot_id) const {
        return comp_score_state_hbm_[pool_idx].addr() + uint64_t(slot_id) * comp_state_slot_bytes_;
    }
    uint64_t hc_attn_fn_bf16_addr(uint32_t layer_id) const {
        return hc_attn_fn_bf16_hbm_.addr() + uint64_t(layer_id) * kHcFnBf16LayerBytes;
    }
    uint64_t hc_ffn_fn_bf16_addr(uint32_t layer_id) const {
        return hc_ffn_fn_bf16_hbm_.addr() + uint64_t(layer_id) * kHcFnBf16LayerBytes;
    }
    uint64_t mtp_hc_attn_fn_bf16_addr(uint32_t stage_id) const {
        return mtp_hc_attn_fn_bf16_hbm_.addr() + uint64_t(stage_id) * kHcFnBf16LayerBytes;
    }
    uint64_t mtp_hc_ffn_fn_bf16_addr(uint32_t stage_id) const {
        return mtp_hc_ffn_fn_bf16_hbm_.addr() + uint64_t(stage_id) * kHcFnBf16LayerBytes;
    }

    // Initialization & compilation helpers
    void init_hbm_buffers();
    FullMmeBundle load_mme_bundle(uint32_t R, bool require_mtp_draft) const;
    std::unique_ptr<BucketRuntime> compile_bucket(uint32_t R);
    std::unique_ptr<MtpBucketRuntime> compile_mtp_bucket(uint32_t R);
    std::unique_ptr<DirectPlan> build_plan_embed(uint32_t R, uint64_t tok_hbm, uint64_t x_res_hbm, uint64_t pre_mix_hbm);
    std::unique_ptr<DirectPlan> build_plan_engram(const BucketRuntime& br, uint32_t layer_id);
    std::unique_ptr<DirectPlan> build_plan_attn_fast(const BucketRuntime& br, uint32_t layer_id);
    std::unique_ptr<DirectPlan> build_plan_attn_pre(const BucketRuntime& br, uint32_t layer_id);
    std::unique_ptr<DirectPlan> build_plan_comp_r2_single(const BucketRuntime& br, uint32_t layer_id);
    std::unique_ptr<DirectPlan> build_plan_comp_r2_multi(const BucketRuntime& br, uint32_t layer_id);
    std::unique_ptr<DirectPlan> build_plan_comp_r2_finish(const BucketRuntime& br, uint32_t layer_id);
    std::unique_ptr<DirectPlan> build_plan_comp_r2_1row();
    std::unique_ptr<DirectPlan> build_plan_o_group_quant(const BucketRuntime& br);
    std::unique_ptr<DirectPlan> build_plan_attn_post(const BucketRuntime& br, uint32_t layer_id, bool skip_ogq = true);
    std::unique_ptr<DirectPlan> build_plan_ffn(const BucketRuntime& br, uint32_t layer_id);
    std::unique_ptr<DirectPlan> build_plan_hc_mix(const BucketRuntime& br, bool is_ffn);
    std::unique_ptr<DirectPlan> build_plan_ag4_reduce(uint32_t R);
    std::unique_ptr<DirectPlan> build_plan_post_ffn(uint32_t R, uint64_t x_res_hbm);
    std::unique_ptr<DirectPlan> build_plan_lm_head(const BucketRuntime& br);
    std::unique_ptr<DirectPlan> build_plan_mtp_seed(const BucketRuntime& br);
    std::unique_ptr<DirectPlan> build_plan_mla_slot(const BucketRuntime& br,
                                                    bool has_comp,
                                                    bool use_sel512,
                                                    int32_t fixed_layer_id = -1);
    std::unique_ptr<DirectPlan> build_plan_mla_bslot(const BucketRuntime& br,
                                                     const FullMmeBundle::BslotMmeSet& ms,
                                                     uint32_t group_idx);
    std::unique_ptr<DirectPlan> build_plan_mla_bslot_sel512(const BucketRuntime& br,
                                                            const FullMmeBundle::BslotMmeSet& ms);
    DirectPlan& get_slot_mla_plan(BucketRuntime& sbr, uint32_t mode, uint32_t pool_idx);
    std::unique_ptr<DirectPlan> build_plan_idx_score(const BucketRuntime& br, int32_t fixed_pool);
    std::unique_ptr<DirectPlan> build_plan_idx_emit(const BucketRuntime& br, uint32_t tier_L);
    std::unique_ptr<DirectPlan> build_plan_idx_l20_cand(const BucketRuntime& br, uint32_t mode);
    std::unique_ptr<DirectPlan> build_plan_idx_gather(const BucketRuntime& br, uint32_t pool_idx);
    DirectPlan* select_idx_emit_plan(BucketRuntime& br, uint32_t needed_L, uint64_t topk_out_addr);
    std::unique_ptr<DirectPlan> build_plan_mtp_attn_prep(const MtpBucketRuntime& mbr, uint32_t stage_id);
    std::unique_ptr<DirectPlan> build_plan_mtp_attn_hg_pair(const MtpBucketRuntime& mbr,
                                                            uint32_t stage_id,
                                                            uint32_t hg_beg,
                                                            bool include_wob_post);
    std::unique_ptr<DirectPlan> build_plan_mtp_hg_q(const MtpBucketRuntime& mbr, uint32_t stage_id, uint32_t hg);
    std::unique_ptr<DirectPlan> build_plan_mtp_hg_o(const MtpBucketRuntime& mbr,
                                                    uint32_t stage_id,
                                                    uint32_t hg,
                                                    bool include_wob_post);
    std::unique_ptr<DirectPlan> build_plan_mtp_mla_slot_r5(const MtpBucketRuntime& mbr5);
    std::unique_ptr<DirectPlan> build_plan_mtp_bslot_gather(const MtpBucketRuntime& mbr, uint32_t stage_id);
    std::unique_ptr<DirectPlan> build_plan_mtp_bslot_mla(const MtpBucketRuntime& mbr, uint32_t stage_id, uint32_t hg);
    std::unique_ptr<DirectPlan> build_plan_mtp_ffn(const MtpBucketRuntime& mbr, uint32_t stage_id);
    std::unique_ptr<DirectPlan> build_plan_mtp_draft_head(const MtpBucketRuntime& mbr);
    std::unique_ptr<DirectPlan> build_plan_markov_b1_step(uint32_t step_k);
    std::unique_ptr<DirectPlan> build_plan_markov_batched_step(uint32_t B, uint32_t step_k);
    std::unique_ptr<DirectPlan> build_plan_markov_stochastic_step(uint32_t B, uint32_t step_k);
    const std::array<std::unique_ptr<DirectPlan>, Dsv41Topology::kDsparkBlockSize>& get_or_build_markov_chain(uint32_t B);
    const std::array<std::unique_ptr<DirectPlan>, Dsv41Topology::kDsparkBlockSize>& get_or_build_markov_stoch_chain(uint32_t B);
    void sync_offload_comp_kv_rows(uint32_t pool_u, const std::vector<BatchRowSpec>& rows, uint32_t n_real, uint32_t ratio);
    bool run_offload_k6_gather_if_needed(uint32_t pool_u, const std::vector<BatchRowSpec>& rows, uint32_t n_real);
    DirectPlan& get_or_build_markov_plan(uint32_t B);
    void init_prefill_macro_runtime();
    void compile_decode_rmw_moe_plans();
    void kick_decode_rmw_patch_async(uint32_t li);
    void submit_decode_rmw_patch_async();
    void run_decode_rmw_moe_layer(BucketRuntime& br, uint32_t li, uint32_t n_real);
    void run_mtp_rmw_moe_layer(MtpBucketRuntime& mbr, uint32_t st, uint32_t n_real);
    void init_cp4_prefill_runtime();
    void run_prefill_macro_chunk(int32_t slot_id,
                                 const int32_t* token_ids,
                                 uint32_t n_tokens,
                                 uint32_t start_pos,
                                 bool compute_logits,
                                 bool seed_mtp,
                                 const SamplingOptions& opt,
                                 int32_t& out_last_token);
    void run_prefill_cp4_round(int32_t slot_id,
                               const int32_t* token_ids,
                               uint32_t tp_per_rank,
                               uint32_t start_pos,
                               bool compute_logits,
                               bool seed_mtp,
                               const SamplingOptions& opt,
                               int32_t& out_last_token,
                               uint32_t n_real_tokens = 0);

    // Execution helpers
    uint32_t select_bucket(uint32_t n_rows) const;
    uint32_t select_mtp_bucket(uint32_t n_rows) const;
    void run_engram_layer(BucketRuntime& br,
                          uint32_t layer_id,
                          const std::vector<BatchRowSpec>& rows,
                          const DsparkTreePlan* tree_plan = nullptr,
                          bool defer_run = false);
    void run_backbone_forward(const std::vector<BatchRowSpec>& rows,
                              bool compute_logits,
                              bool seed_mtp,
                              const std::vector<SamplingOptions>& row_sampling,
                              std::vector<int32_t>& out_tokens,
                              const uint16_t** out_ag_logits_ptr = nullptr,
                              std::vector<float>* out_row_max = nullptr,
                              const DsparkTreePlan* tree_plan = nullptr);
    void run_dspark_draft(const std::vector<int32_t>& draft_slot_ids,
                          const std::vector<int32_t>& last_accepted_pos,
                          const std::vector<int32_t>& bonus_tokens,
                          std::vector<std::array<int32_t, Dsv41Topology::kDsparkBlockSize>>& out_drafts,
                          const std::vector<SamplingOptions>* slot_sampling = nullptr,
                          std::vector<std::array<DraftDist, Dsv41Topology::kDsparkBlockSize>>* out_dists = nullptr,
                          DsparkTreePlan* out_tree_plan = nullptr);
    void validate_slot_id(int32_t slot_id) const;
};

}  // namespace ep4_direct
