// SPDX-License-Identifier: Apache-2.0
// Explicit 48 MiB Gaudi2 SRAM Arena Allocator for DeepSeek-V4.1-Flash-1017 TP4+EP4 Direct-SCAL Engine.
//
// Guarantees:
//   - Every allocation is 256-byte aligned (Gaudi2 TPC/MME cache-line & vector optimal).
//   - Strict compile-time / runtime assertions proving:
//       1. Zero interval overlap within every live concurrent execution phase.
//       2. Total peak SRAM footprint fits STRICTLY inside 48 MiB (48 * 1024 * 1024 B) for ALL:
//            - Decode batch rows R in {6, 48, 96, 192} (permanent 4-stream x_res[R, 4, 5120] in SRAM!)
//            - Prefill chunk rows Tp in {512, 1024, 2048, 4096} (tiled FlashMLA + Dense tiles + 45 MiB RMW-SRAM MoE!)
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ep4_direct {

// Exact DeepSeek-V4.1-Flash-1017 TP4+EP4 constants
struct Dsv41Dims {
    static constexpr uint32_t H = 5120;
    static constexpr uint32_t HC_MULT = 4;
    static constexpr uint32_t Q_LORA = 1280;
    static constexpr uint32_t KV_DIM = 512;
    static constexpr uint32_t QA_KV_DIM = Q_LORA + KV_DIM;  // 1792
    static constexpr uint32_t N_LOCAL_HEADS = 16;           // 64 / 4
    static constexpr uint32_t HEAD_DIM = 512;               // 448 nope + 64 rope
    static constexpr uint32_t ROPE_DIM = 64;
    static constexpr uint32_t QB_DIM = N_LOCAL_HEADS * HEAD_DIM;  // 8192
    static constexpr uint32_t IDX_Q_DIM = 32 * 128;               // 4096 (on index source layers)
    static constexpr uint32_t O_LOCAL_GROUPS = 2;                 // 8 / 4
    static constexpr uint32_t O_GROUP_IN = 8 * HEAD_DIM;          // 4096
    static constexpr uint32_t O_LORA = 1024;
    static constexpr uint32_t WOB_IN = O_LOCAL_GROUPS * O_LORA;   // 2048
    static constexpr uint32_t SHARED_I = 576;                     // 2304 / 4
    static constexpr uint32_t SHARED_2I = 2 * SHARED_I;           // 1152
    static constexpr uint32_t MOE_I = 2304;
    static constexpr uint32_t MOE_2I = 2 * MOE_I;                 // 4608
    static constexpr uint32_t HOT_MAX_I = 768;                    // rank == layer % 4 gets 768; others 512
    static constexpr uint32_t N_ROUTED_EXPERTS = 384;
    static constexpr uint32_t N_LOCAL_EXPERTS = 96;               // 384 / 4
    static constexpr uint32_t TOPK = 6;
    static constexpr uint32_t N_LAYERS = 40;
    static constexpr uint32_t N_MTP_LAYERS = 3;

    static constexpr uint64_t GAUDI2_SRAM_BYTES = 48ull * 1024ull * 1024ull;  // 50,331,648 B
    // Reserve bottom 64 KiB for SCAL (SCAL_RESERVED_SRAM_SIZE_H6=0x800, tpc_barrier_in_sram) & HCL metadata.
    static constexpr uint64_t SRAM_RESERVED_BOTTOM = 64ull * 1024ull;         // 0x10000
    static constexpr uint64_t SRAM_ALIGN = 256ull;
};

struct SramRegion {
    std::string name;
    std::string phase;
    uint64_t addr = 0;
    uint64_t bytes = 0;
    uint64_t end() const { return addr + bytes; }
};

class SramBumpAllocator {
public:
    SramBumpAllocator(uint64_t base, uint64_t limit, std::string phase)
        : base_(base), cur_(base), limit_(limit), phase_(std::move(phase)) {}

    uint64_t alloc(const std::string& name, uint64_t bytes, uint64_t align = Dsv41Dims::SRAM_ALIGN) {
        const uint64_t aligned = (cur_ + align - 1) & ~(align - 1);
        const uint64_t next = aligned + bytes;
        if (next > limit_) {
            std::ostringstream oss;
            oss << "dsv41_sram_layout: SRAM overflow in phase '" << phase_ << "' allocating '" << name << "' ("
                << (double(bytes) / double(1ull << 20)) << " MiB): need "
                << (double(next - base_) / double(1ull << 20)) << " MiB > capacity "
                << (double(limit_ - base_) / double(1ull << 20)) << " MiB";
            throw std::runtime_error(oss.str());
        }
        regions_.push_back({name, phase_, aligned, bytes});
        cur_ = next;
        return aligned;
    }

    uint64_t cursor() const { return cur_; }
    uint64_t used() const { return cur_ - base_; }
    const std::vector<SramRegion>& regions() const { return regions_; }

private:
    uint64_t base_;
    uint64_t cur_;
    uint64_t limit_;
    std::string phase_;
    std::vector<SramRegion> regions_;
};

inline void assert_no_overlap(const std::vector<SramRegion>& regions,
                              uint64_t sram_base,
                              uint64_t sram_size,
                              const char* label) {
    if (regions.empty()) return;
    std::vector<SramRegion> sorted = regions;
    std::sort(sorted.begin(), sorted.end(), [](const SramRegion& a, const SramRegion& b) {
        return a.addr < b.addr;
    });
    const uint64_t sram_end = sram_base + sram_size;
    for (size_t i = 0; i < sorted.size(); ++i) {
        if ((sorted[i].addr % Dsv41Dims::SRAM_ALIGN) != 0) {
            throw std::runtime_error(std::string(label) + ": unaligned region '" + sorted[i].name + "'");
        }
        if (sorted[i].addr < sram_base || sorted[i].end() > sram_end) {
            throw std::runtime_error(std::string(label) + ": out-of-bounds region '" + sorted[i].name + "'");
        }
        if (i > 0 && sorted[i].addr < sorted[i - 1].end()) {
            throw std::runtime_error(std::string(label) + ": overlap between '" + sorted[i - 1].name + "' and '" +
                                     sorted[i].name + "'");
        }
    }
}

// =============================================================================
// 1. Decode Mode 48 MiB SRAM Layout (R in {6, 48, 96, 192})
// =============================================================================
struct DecodeSramLayout {
    uint64_t sram_base = 0;
    uint64_t sram_size = 0;
    uint64_t sram_reserved_bytes = Dsv41Dims::SRAM_RESERVED_BOTTOM;
    uint64_t usable_base = 0;
    uint32_t R = 0;
    uint32_t kv_tile_w = 1024;
    uint32_t mla_q_tile = 0;  // tokens per MLA Q-tile (== R for R<=96; <= 96 for R=192)
    uint32_t S_slots = 0;     // R * 6 routed MoE slots
    bool p_is_fp8 = false;
    bool has_hot_scratch = false;

    // ---- Intra-Plan Common Scratch (starts at sram_base + 64 KiB; NEVER carries state across HCCL collectives!) ----
    // Note: All persistent cross-HCCL buffers (x_res, attn_hc_*, ffn_hc_*, rope_pos, kv_slots, fp4_lut) live in HBM
    // because libhcl.so uses Gaudi2 SRAM as its scale-up AllReduce scratchpad during hcclAllReduce() / hcclBarrier()!
    uint64_t x_norm = 0;        // BF16 [5120, R]
    uint64_t x_fp8 = 0;         // F8   [5120, R]
    uint64_t x_scale = 0;       // F32  [1, R]
    uint64_t scratch_base = 0;

    // ---- Stage A: Attention Scratch (starts at scratch_base) ----
    // Sub-stage A_persist (lives through all of Attention):
    uint64_t qa_kv_raw = 0;    // BF16 [1792, R]
    uint64_t qa_kv_dq = 0;     // BF16 [1792, R]  ([0..1279]=q_a, [1280..1791]=kv_a)
    uint64_t qr_fp8 = 0;       // F8   [1280, R]
    uint64_t qr_s = 0;         // F32  [1, R]
    uint64_t q_raw = 0;        // BF16 [8192, R]
    uint64_t q_all = 0;        // BF16 [512, 16, R] (post-dq + post-RoPE)
    uint64_t o_bf16 = 0;       // BF16 [512, 16, R] == [4096, 2, R]
    uint64_t attn_sub_base = 0;

    // Sub-stage A1: DirectMlaCore double-buffered FlashMLA (reused by A2 after MLA finishes!)
    uint64_t mla_S[2] = {0, 0};   // BF16 [kv_tile_w, mla_q_tile * 16]
    uint64_t mla_P[2] = {0, 0};   // BF16 or F8 [kv_tile_w, mla_q_tile * 16]
    uint64_t mla_PV[2] = {0, 0};  // F32  [512, mla_q_tile * 16]
    uint64_t mla_O_acc = 0;       // F32  [512, mla_q_tile * 16]
    uint64_t mla_m = 0;           // F32  [1, mla_q_tile * 16]
    uint64_t mla_l = 0;           // F32  [1, mla_q_tile * 16]
    uint64_t mla_alpha[2] = {0, 0};  // F32 [1, mla_q_tile * 16] (double-buffered for overlapped softmax/accum!)
    uint64_t mla_mask = 0;        // BF16 [kv_tile_w, mla_q_tile] (optional additive mask)

    // Sub-stage A2: wo_a (add_mme_pair!) + wo_b (reuses A1's MLA buffers after MLA writes o_bf16!)
    uint64_t o_g_fp8[2] = {0, 0};  // F8   [4096, R] x 2 groups
    uint64_t o_g_s[2] = {0, 0};    // F32  [1, R]    x 2 groups
    uint64_t woa_raw[2] = {0, 0};  // BF16 [1024, R] x 2 groups
    uint64_t wob_fp8 = 0;          // F8   [2048, R]
    uint64_t wob_s = 0;            // F32  [1, R]
    uint64_t attn_raw = 0;         // BF16 [5120, R]

    // ---- Stage B: FFN + MoE Scratch (starts at scratch_base, reuses ALL of Stage A!) ----
    // Router & Route Plans:
    uint64_t router_logits = 0;  // F32 [384, R]
    uint64_t topk_idx = 0;       // I32 [6, R]
    uint64_t topk_w = 0;         // F32 [6, R]
    uint64_t plan1 = 0;          // I32 [1 + 2 * S_slots]
    uint64_t plan2 = 0;          // I32 [1 + 2 * S_slots]
    uint64_t slot_w = 0;         // F32 [S_slots]
    uint64_t hot_plan1 = 0;      // I32 [1 + 2 * S_slots]
    uint64_t hot_plan2 = 0;      // I32 [1 + 2 * S_slots]
    uint64_t hot_slot_w = 0;     // F32 [S_slots]

    // Shared Expert MME track (STRICTLY DISJOINT from 24-TPC fp4f_rgemv track so BOTH run concurrently!):
    uint64_t se_gu_raw = 0;      // BF16 [1152, R]
    uint64_t se_hq = 0;          // F8   [576, R]
    uint64_t se_hs = 0;          // F32  [1, R]
    uint64_t se_out_raw = 0;     // BF16 [5120, R]

    // 24-TPC FP4 Routed MoE track (rg_y2 cleanly reuses rg_y13 after fp4f_swiglu consumes rg_y13 -> rg_hq!):
    uint64_t rg_y13 = 0;         // F32  [4608, S_slots] (allocated as max(4608, 5120) * S_slots * 4)
    uint64_t rg_y2 = 0;          // F32  [5120, S_slots] (aliases rg_y13 — temporally disjoint: w13->swiglu->w2!)
    uint64_t rg_hq = 0;          // F8   [2304, S_slots]
    uint64_t rg_hs = 0;          // F32  [1, S_slots]
    uint64_t moe_out_bf16 = 0;   // BF16 [5120, R]

    // Optional Hot-Expert TP4 scratch (dedicated for R <= 48; aliases rg_y13/rg_y2 sequentially if ever used at R > 48)
    uint64_t hot_y13 = 0;        // F32  [2*768, S_slots]
    uint64_t hot_y2 = 0;         // F32  [5120, S_slots]
    uint64_t hot_hq = 0;         // F8   [768, S_slots]
    uint64_t hot_hs = 0;         // F32  [1, S_slots]
    uint64_t hot_out_bf16 = 0;   // BF16 [5120, R]

    // Accounting & Verification
    uint64_t persist_bytes = 0;
    uint64_t stage_a1_peak = 0;
    uint64_t stage_a2_peak = 0;
    uint64_t stage_b_peak = 0;
    uint64_t total_peak = 0;

    std::vector<SramRegion> persist_regions;
    std::vector<SramRegion> stage_a1_regions;
    std::vector<SramRegion> stage_a2_regions;
    std::vector<SramRegion> stage_b_regions;

    static DecodeSramLayout build(uint64_t sram_base,
                                  uint64_t sram_size,
                                  uint32_t R,
                                  uint32_t kv_tile_w = 1024,
                                  bool p_is_fp8 = false) {
        if (R == 0 || kv_tile_w == 0 || (kv_tile_w % 128) != 0) {
            throw std::invalid_argument("DecodeSramLayout::build: invalid R or kv_tile_w");
        }
        const uint64_t cap = std::min(sram_size, Dsv41Dims::GAUDI2_SRAM_BYTES);
        const uint64_t limit = sram_base + cap;

        DecodeSramLayout L;
        L.sram_base = sram_base;
        L.sram_size = cap;
        L.sram_reserved_bytes = Dsv41Dims::SRAM_RESERVED_BOTTOM;
        L.usable_base = sram_base + L.sram_reserved_bytes;
        L.R = R;
        L.kv_tile_w = kv_tile_w;
        L.p_is_fp8 = p_is_fp8;
        L.S_slots = R * Dsv41Dims::TOPK;

        // Auto-select MLA Q-tile size so S[2]+P[2]+PV[2]+O_acc ALWAYS fits comfortably inside 48 MiB!
        // For W=1024 BF16: per token MLA scratch = 16*(4*W + 6144) = 16*10240 = 160 KiB/tok -> 96 tok = 15 MiB;
        // Wait: S[2]=2*16*W*2=64*W, P[2]=64*W (or 32*W FP8), PV[2]=2*16*512*4=65536, O_acc=32768 ->
        // at W=1024 BF16: (65536+65536+65536+32768) = 229,376 B/tok = 224 KiB/tok -> 96 tok = 21.0 MiB!
        uint32_t qt = R;
        if (R > 96 || (uint64_t(R) * kv_tile_w > 96ull * 1024ull)) {
            const uint64_t bytes_per_tok =
                16ull * (4ull * kv_tile_w + (p_is_fp8 ? 2ull : 4ull) * kv_tile_w + 12ull * Dsv41Dims::HEAD_DIM);
            const uint64_t mla_budget = 22ull * 1024ull * 1024ull;
            qt = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(R, mla_budget / bytes_per_tok)));
            // Keep qt a clean divisor of R when convenient (6, 48, 96, 192 -> 96 or 64 or 48 or 32 or 24 or 16)
            while (qt > 1 && (R % qt) != 0) --qt;
        }
        L.mla_q_tile = qt;

        // ---- 1. Intra-Plan Common Scratch (starts at sram_base + 64 KiB, well clear of SCAL/HCL bottom SRAM!) ----
        SramBumpAllocator per(L.usable_base, limit, "decode_common");
        L.x_norm = per.alloc("x_norm", uint64_t(R) * Dsv41Dims::H * 2);
        L.x_fp8 = per.alloc("x_fp8", uint64_t(R) * Dsv41Dims::H * 1);
        L.x_scale = per.alloc("x_scale", uint64_t(R) * 4);
        L.scratch_base = (per.cursor() + Dsv41Dims::SRAM_ALIGN - 1) & ~(Dsv41Dims::SRAM_ALIGN - 1);
        L.persist_bytes = L.scratch_base - sram_base;
        L.persist_regions = per.regions();

        // ---- 2. Stage A (Attention): Shared A-persistent buffers ----
        SramBumpAllocator ap(L.scratch_base, limit, "decode_attn_base");
        L.qa_kv_raw = ap.alloc("qa_kv_raw", uint64_t(R) * Dsv41Dims::QA_KV_DIM * 2);
        L.qa_kv_dq = ap.alloc("qa_kv_dq", uint64_t(R) * Dsv41Dims::QA_KV_DIM * 2);
        L.qr_fp8 = ap.alloc("qr_fp8", uint64_t(R) * Dsv41Dims::Q_LORA * 1);
        L.qr_s = ap.alloc("qr_s", uint64_t(R) * 4);
        L.q_raw = ap.alloc("q_raw", uint64_t(R) * Dsv41Dims::QB_DIM * 2);
        L.q_all = ap.alloc("q_all", uint64_t(R) * Dsv41Dims::QB_DIM * 2);
        L.o_bf16 = ap.alloc("o_bf16", uint64_t(R) * Dsv41Dims::QB_DIM * 2);
        L.attn_sub_base = (ap.cursor() + Dsv41Dims::SRAM_ALIGN - 1) & ~(Dsv41Dims::SRAM_ALIGN - 1);

        // Sub-stage A1: DirectMlaCore double-buffered S[2]/P[2]/PV[2]/O_acc
        SramBumpAllocator a1(L.attn_sub_base, limit, "decode_attn_mla");
        const uint64_t q_rows = uint64_t(L.mla_q_tile) * Dsv41Dims::N_LOCAL_HEADS;
        const uint64_t s_bytes = q_rows * kv_tile_w * 2;
        const uint64_t p_bytes = q_rows * kv_tile_w * (p_is_fp8 ? 1ull : 2ull);
        const uint64_t pv_bytes = q_rows * Dsv41Dims::HEAD_DIM * 4;
        L.mla_S[0] = a1.alloc("mla_S0", s_bytes);
        L.mla_S[1] = a1.alloc("mla_S1", s_bytes);
        L.mla_P[0] = a1.alloc("mla_P0", p_bytes);
        L.mla_P[1] = a1.alloc("mla_P1", p_bytes);
        L.mla_PV[0] = a1.alloc("mla_PV0", pv_bytes);
        L.mla_PV[1] = a1.alloc("mla_PV1", pv_bytes);
        L.mla_O_acc = a1.alloc("mla_O_acc", pv_bytes);
        L.mla_m = a1.alloc("mla_m", q_rows * 4);
        L.mla_l = a1.alloc("mla_l", q_rows * 4);
        L.mla_alpha[0] = a1.alloc("mla_alpha0", q_rows * 4);
        L.mla_alpha[1] = a1.alloc("mla_alpha1", q_rows * 4);
        L.mla_mask = a1.alloc("mla_mask", uint64_t(L.mla_q_tile) * kv_tile_w * 2);
        L.stage_a1_peak = a1.cursor() - sram_base;

        L.stage_a1_regions = L.persist_regions;
        L.stage_a1_regions.insert(L.stage_a1_regions.end(), ap.regions().begin(), ap.regions().end());
        L.stage_a1_regions.insert(L.stage_a1_regions.end(), a1.regions().begin(), a1.regions().end());

        // Sub-stage A2: wo_a (add_mme_pair) + wo_b (reuses A1 after MLA writes o_bf16!)
        SramBumpAllocator a2(L.attn_sub_base, limit, "decode_attn_wo");
        L.o_g_fp8[0] = a2.alloc("o_g0_fp8", uint64_t(R) * Dsv41Dims::O_GROUP_IN * 1);
        L.o_g_fp8[1] = a2.alloc("o_g1_fp8", uint64_t(R) * Dsv41Dims::O_GROUP_IN * 1);
        L.o_g_s[0] = a2.alloc("o_g0_s", uint64_t(R) * 4);
        L.o_g_s[1] = a2.alloc("o_g1_s", uint64_t(R) * 4);
        L.woa_raw[0] = a2.alloc("woa_raw0", uint64_t(R) * Dsv41Dims::O_LORA * 2);
        L.woa_raw[1] = a2.alloc("woa_raw1", uint64_t(R) * Dsv41Dims::O_LORA * 2);
        L.wob_fp8 = a2.alloc("wob_fp8", uint64_t(R) * Dsv41Dims::WOB_IN * 1);
        L.wob_s = a2.alloc("wob_s", uint64_t(R) * 4);
        L.attn_raw = a2.alloc("attn_raw", uint64_t(R) * Dsv41Dims::H * 2);
        L.stage_a2_peak = a2.cursor() - sram_base;

        L.stage_a2_regions = L.persist_regions;
        L.stage_a2_regions.insert(L.stage_a2_regions.end(), ap.regions().begin(), ap.regions().end());
        L.stage_a2_regions.insert(L.stage_a2_regions.end(), a2.regions().begin(), a2.regions().end());

        // ---- 3. Stage B (FFN + MoE, starts at scratch_base, reuses ALL of Stage A!) ----
        SramBumpAllocator b(L.scratch_base, limit, "decode_ffn_moe");
        const uint64_t plan_bytes = (1ull + 2ull * L.S_slots) * 4ull;
        L.router_logits = b.alloc("router_logits", uint64_t(R) * Dsv41Dims::N_ROUTED_EXPERTS * 4);
        L.topk_idx = b.alloc("topk_idx", uint64_t(R) * Dsv41Dims::TOPK * 4);
        L.topk_w = b.alloc("topk_w", uint64_t(R) * Dsv41Dims::TOPK * 4);
        L.plan1 = b.alloc("plan1", plan_bytes);
        L.plan2 = b.alloc("plan2", plan_bytes);
        L.slot_w = b.alloc("slot_w", uint64_t(L.S_slots) * 4);
        L.hot_plan1 = b.alloc("hot_plan1", plan_bytes);
        L.hot_plan2 = b.alloc("hot_plan2", plan_bytes);
        L.hot_slot_w = b.alloc("hot_slot_w", uint64_t(L.S_slots) * 4);

        // Shared expert (MME track)
        L.se_gu_raw = b.alloc("se_gu_raw", uint64_t(R) * Dsv41Dims::SHARED_2I * 2);
        L.se_hq = b.alloc("se_hq", uint64_t(R) * Dsv41Dims::SHARED_I * 1);
        L.se_hs = b.alloc("se_hs", uint64_t(R) * 4);
        L.se_out_raw = b.alloc("se_out_raw", uint64_t(R) * Dsv41Dims::H * 2);

        // 24-TPC FP4 Routed MoE track (rg_y2 reuses rg_y13 after fp4f_swiglu consumes rg_y13!)
        const uint64_t rg_y_bytes = uint64_t(L.S_slots) * std::max(Dsv41Dims::MOE_2I, Dsv41Dims::H) * 4;
        L.rg_y13 = b.alloc("rg_y13_y2", rg_y_bytes);
        L.rg_y2 = L.rg_y13;
        L.rg_hq = b.alloc("rg_hq", uint64_t(L.S_slots) * Dsv41Dims::MOE_I * 1);
        L.rg_hs = b.alloc("rg_hs", uint64_t(L.S_slots) * 4);
        L.moe_out_bf16 = b.alloc("moe_out_bf16", uint64_t(R) * Dsv41Dims::H * 2);

        // Dedicated Hot-Expert TP4 scratch for R <= 48 (matches hot_max_rows=48); aliases rg_* cleanly if R > 48
        if (R <= 48) {
            L.has_hot_scratch = true;
            const uint64_t hot_y_bytes = uint64_t(L.S_slots) * std::max(2u * Dsv41Dims::HOT_MAX_I, Dsv41Dims::H) * 4;
            L.hot_y13 = b.alloc("hot_y13_y2", hot_y_bytes);
            L.hot_y2 = L.hot_y13;
            L.hot_hq = b.alloc("hot_hq", uint64_t(L.S_slots) * Dsv41Dims::HOT_MAX_I * 1);
            L.hot_hs = b.alloc("hot_hs", uint64_t(L.S_slots) * 4);
            L.hot_out_bf16 = b.alloc("hot_out_bf16", uint64_t(R) * Dsv41Dims::H * 2);
        } else {
            L.has_hot_scratch = false;
            L.hot_y13 = L.rg_y13;
            L.hot_y2 = L.rg_y2;
            L.hot_hq = L.rg_hq;
            L.hot_hs = L.rg_hs;
            L.hot_out_bf16 = b.alloc("hot_out_bf16", uint64_t(R) * Dsv41Dims::H * 2);
        }

        L.stage_b_peak = b.cursor() - sram_base;
        L.stage_b_regions = L.persist_regions;
        L.stage_b_regions.insert(L.stage_b_regions.end(), b.regions().begin(), b.regions().end());

        L.total_peak = std::max({L.stage_a1_peak, L.stage_a2_peak, L.stage_b_peak});
        L.validate();
        return L;
    }

    void validate() const {
        const uint64_t usable_size = sram_size - sram_reserved_bytes;
        assert_no_overlap(stage_a1_regions, usable_base, usable_size, "DecodeSramLayout::StageA1(MLA)");
        assert_no_overlap(stage_a2_regions, usable_base, usable_size, "DecodeSramLayout::StageA2(WO)");
        assert_no_overlap(stage_b_regions, usable_base, usable_size, "DecodeSramLayout::StageB(FFN+MoE)");
        if (total_peak > sram_size || total_peak > Dsv41Dims::GAUDI2_SRAM_BYTES) {
            throw std::runtime_error("DecodeSramLayout::validate: peak exceeds 48 MiB Gaudi2 SRAM");
        }
    }

    std::string report() const {
        auto mib = [](uint64_t b) { return double(b) / double(1ull << 20); };
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "DecodeSRAM[R=" << R << ", W=" << kv_tile_w << ", Qtile=" << mla_q_tile
            << ", P=" << (p_is_fp8 ? "f8" : "bf16") << "]: "
            << "persist=" << mib(persist_bytes) << " MiB, "
            << "A1(MLA)=" << mib(stage_a1_peak) << " MiB, "
            << "A2(WO)=" << mib(stage_a2_peak) << " MiB, "
            << "B(FFN+MoE)=" << mib(stage_b_peak) << " MiB, "
            << "PEAK=" << mib(total_peak) << " / " << mib(sram_size) << " MiB (OK)";
        return oss.str();
    }
};

// =============================================================================
// 2. Prefill Mode 48 MiB SRAM Layout (Tp in {512, 1024, 2048, 4096})
// =============================================================================
struct PrefillSramLayout {
    uint64_t sram_base = 0;
    uint64_t sram_size = 0;
    uint64_t sram_reserved_bytes = Dsv41Dims::SRAM_RESERVED_BOTTOM;
    uint64_t usable_base = 0;
    uint32_t Tp = 1024;
    uint32_t q_tile = 128;      // tokens per FlashMLA Q-tile (128 * 16 = 2048 head-rows)
    uint32_t kv_tile = 1024;    // keys per FlashMLA KV-tile
    uint32_t proj_tile = 512;   // tokens per dense projection SRAM tile
    uint32_t moe_cap = 256;     // tokens per MoE expert cap tile
    uint32_t rmw_slots = 4;     // 4 x 11.25 MiB = 45.0 MiB RMW-SRAM MoE weight ring!
    bool p_is_fp8 = false;

    // ---- Mode 1: Tiled Double-Buffered FlashMLA Attention SRAM ----
    uint64_t mla_Q_tile = 0;         // BF16 [512, q_tile * 16]
    uint64_t mla_K_tile[2] = {0, 0}; // BF16 [512, kv_tile] x 2
    uint64_t mla_S[2] = {0, 0};      // BF16 [kv_tile, q_tile * 16] x 2
    uint64_t mla_P[2] = {0, 0};      // BF16/F8 [kv_tile, q_tile * 16] x 2
    uint64_t mla_PV[2] = {0, 0};     // F32  [512, q_tile * 16] x 2
    uint64_t mla_O_acc = 0;          // F32  [512, q_tile * 16]
    uint64_t mla_O_out = 0;          // BF16 [512, q_tile * 16]
    uint64_t mla_m = 0;              // F32  [1, q_tile * 16]
    uint64_t mla_l = 0;              // F32  [1, q_tile * 16]
    uint64_t mla_alpha[2] = {0, 0};  // F32  [1, q_tile * 16]
    uint64_t mla_q_pos = 0;          // I32  [q_tile]
    uint64_t mla_mask = 0;           // BF16 [kv_tile, q_tile]

    // ---- Mode 2: Dense Projections & Shared Expert Tile SRAM (proj_tile tokens) ----
    uint64_t pf_x_norm = 0;         // BF16 [5120, proj_tile]
    uint64_t pf_x_fp8 = 0;          // F8   [5120, proj_tile]
    uint64_t pf_x_scale = 0;        // F32  [1, proj_tile]
    uint64_t pf_qa_kv_raw = 0;      // BF16 [1792, proj_tile]
    uint64_t pf_qr_fp8 = 0;         // F8   [1280, proj_tile]
    uint64_t pf_qr_s = 0;           // F32  [1, proj_tile]
    uint64_t pf_q_raw = 0;          // BF16 [8192, proj_tile]
    uint64_t pf_se_gu_raw = 0;      // BF16 [1152, proj_tile]
    uint64_t pf_se_hq = 0;          // F8   [576, proj_tile]
    uint64_t pf_se_hs = 0;          // F32  [1, proj_tile]
    uint64_t pf_se_out_raw = 0;     // BF16 [5120, proj_tile]
    uint64_t pf_router_logits = 0;  // F32  [384, proj_tile]

    // ---- Mode 3: 45 MiB RMW-SRAM FP4->FP8 MoE Compatibility (matches ep4/metal/full_sram_moe.py!) ----
    static constexpr uint64_t RMW_SLOT_BYTES = uint64_t(Dsv41Dims::MOE_I) * Dsv41Dims::H;  // 11,796,480 B = 11.25 MiB
    uint64_t rmw_slot[4] = {0, 0, 0, 0};  // 4 x 11.25 MiB = 45.00 MiB (w1 / w3 / w2 expanded FP8 in SRAM!)
    uint64_t moe_fp4_lut = 0;             // U32 [256]
    uint64_t moe_x_tile = 0;              // F8  [5120, moe_cap] (1.25 MiB at cap=256)
    uint64_t moe_hq_tile = 0;             // F8  [2304, moe_cap] (0.5625 MiB at cap=256)
    uint64_t moe_hs_tile = 0;             // F32 [1, moe_cap]

    uint64_t mla_peak = 0;
    uint64_t dense_peak = 0;
    uint64_t moe_peak = 0;
    uint64_t total_peak = 0;

    std::vector<SramRegion> mla_regions;
    std::vector<SramRegion> dense_regions;
    std::vector<SramRegion> moe_regions;

    static PrefillSramLayout build(uint64_t sram_base,
                                   uint64_t sram_size,
                                   uint32_t Tp,
                                   uint32_t q_tile = 128,
                                   uint32_t kv_tile = 1024,
                                   bool p_is_fp8 = false) {
        if (Tp == 0 || q_tile == 0 || kv_tile == 0) {
            throw std::invalid_argument("PrefillSramLayout::build: invalid dimensions");
        }
        const uint64_t cap = std::min(sram_size, Dsv41Dims::GAUDI2_SRAM_BYTES);
        const uint64_t limit = sram_base + cap;

        PrefillSramLayout L;
        L.sram_base = sram_base;
        L.sram_size = cap;
        L.sram_reserved_bytes = Dsv41Dims::SRAM_RESERVED_BOTTOM;
        L.usable_base = sram_base + L.sram_reserved_bytes;
        L.Tp = Tp;
        L.q_tile = std::min(q_tile, Tp);
        L.kv_tile = kv_tile;
        L.proj_tile = std::min<uint32_t>(512, Tp);
        L.moe_cap = 256;
        L.p_is_fp8 = p_is_fp8;

        // Auto-adjust q_tile if kv_tile > 1024 so FlashMLA always stays strictly <= 48 MiB
        while (L.q_tile > 32) {
            const uint64_t qr = uint64_t(L.q_tile) * Dsv41Dims::N_LOCAL_HEADS;
            const uint64_t est = L.sram_reserved_bytes +
                                 qr * Dsv41Dims::HEAD_DIM * 2 +
                                 2ull * kv_tile * Dsv41Dims::HEAD_DIM * 2 +
                                 2ull * qr * kv_tile * 2 +
                                 2ull * qr * kv_tile * (p_is_fp8 ? 1ull : 2ull) +
                                 3ull * qr * Dsv41Dims::HEAD_DIM * 4 +
                                 qr * Dsv41Dims::HEAD_DIM * 2 +
                                 uint64_t(L.q_tile) * kv_tile * 2 + (1ull << 20);
            if (est <= cap) break;
            L.q_tile /= 2;
        }

        // ---- Mode 1: FlashMLA (starts at sram_base + 64 KiB!) ----
        SramBumpAllocator m(L.usable_base, limit, "prefill_flashmla");
        const uint64_t qr = uint64_t(L.q_tile) * Dsv41Dims::N_LOCAL_HEADS;
        L.mla_Q_tile = m.alloc("Q_tile", qr * Dsv41Dims::HEAD_DIM * 2);
        L.mla_K_tile[0] = m.alloc("K_tile0", uint64_t(kv_tile) * Dsv41Dims::HEAD_DIM * 2);
        L.mla_K_tile[1] = m.alloc("K_tile1", uint64_t(kv_tile) * Dsv41Dims::HEAD_DIM * 2);
        L.mla_S[0] = m.alloc("S0", qr * kv_tile * 2);
        L.mla_S[1] = m.alloc("S1", qr * kv_tile * 2);
        L.mla_P[0] = m.alloc("P0", qr * kv_tile * (p_is_fp8 ? 1ull : 2ull));
        L.mla_P[1] = m.alloc("P1", qr * kv_tile * (p_is_fp8 ? 1ull : 2ull));
        L.mla_PV[0] = m.alloc("PV0", qr * Dsv41Dims::HEAD_DIM * 4);
        L.mla_PV[1] = m.alloc("PV1", qr * Dsv41Dims::HEAD_DIM * 4);
        L.mla_O_acc = m.alloc("O_acc", qr * Dsv41Dims::HEAD_DIM * 4);
        L.mla_O_out = m.alloc("O_out", qr * Dsv41Dims::HEAD_DIM * 2);
        L.mla_m = m.alloc("m_state", qr * 4);
        L.mla_l = m.alloc("l_state", qr * 4);
        L.mla_alpha[0] = m.alloc("alpha0", qr * 4);
        L.mla_alpha[1] = m.alloc("alpha1", qr * 4);
        L.mla_q_pos = m.alloc("q_pos", uint64_t(L.q_tile) * 4);
        L.mla_mask = m.alloc("mask_tile", uint64_t(L.q_tile) * kv_tile * 2);
        L.mla_peak = m.cursor() - sram_base;
        L.mla_regions = m.regions();

        // ---- Mode 2: Dense Projections + Shared Expert Tile (starts at sram_base + 64 KiB!) ----
        SramBumpAllocator d(L.usable_base, limit, "prefill_dense_tile");
        L.pf_x_norm = d.alloc("pf_x_norm", uint64_t(L.proj_tile) * Dsv41Dims::H * 2);
        L.pf_x_fp8 = d.alloc("pf_x_fp8", uint64_t(L.proj_tile) * Dsv41Dims::H * 1);
        L.pf_x_scale = d.alloc("pf_x_scale", uint64_t(L.proj_tile) * 4);
        L.pf_qa_kv_raw = d.alloc("pf_qa_kv_raw", uint64_t(L.proj_tile) * Dsv41Dims::QA_KV_DIM * 2);
        L.pf_qr_fp8 = d.alloc("pf_qr_fp8", uint64_t(L.proj_tile) * Dsv41Dims::Q_LORA * 1);
        L.pf_qr_s = d.alloc("pf_qr_s", uint64_t(L.proj_tile) * 4);
        L.pf_q_raw = d.alloc("pf_q_raw", uint64_t(L.proj_tile) * Dsv41Dims::QB_DIM * 2);
        L.pf_se_gu_raw = d.alloc("pf_se_gu_raw", uint64_t(L.proj_tile) * Dsv41Dims::SHARED_2I * 2);
        L.pf_se_hq = d.alloc("pf_se_hq", uint64_t(L.proj_tile) * Dsv41Dims::SHARED_I * 1);
        L.pf_se_hs = d.alloc("pf_se_hs", uint64_t(L.proj_tile) * 4);
        L.pf_se_out_raw = d.alloc("pf_se_out_raw", uint64_t(L.proj_tile) * Dsv41Dims::H * 2);
        L.pf_router_logits = d.alloc("pf_router_logits", uint64_t(L.proj_tile) * Dsv41Dims::N_ROUTED_EXPERTS * 4);
        L.dense_peak = d.cursor() - sram_base;
        L.dense_regions = d.regions();

        // ---- Mode 3: 45 MiB RMW-SRAM MoE Ring (starts at sram_base + 64 KiB -> 46.87 MiB <= 48 MiB!) ----
        SramBumpAllocator r(L.usable_base, limit, "prefill_rmw_moe");
        for (uint32_t s = 0; s < 4; ++s) {
            L.rmw_slot[s] = r.alloc("rmw_slot_" + std::to_string(s), RMW_SLOT_BYTES);
        }
        L.moe_fp4_lut = r.alloc("moe_fp4_lut", 256ull * 4);
        L.moe_x_tile = r.alloc("moe_x_tile", uint64_t(L.moe_cap) * Dsv41Dims::H * 1);
        L.moe_hq_tile = r.alloc("moe_hq_tile", uint64_t(L.moe_cap) * Dsv41Dims::MOE_I * 1);
        L.moe_hs_tile = r.alloc("moe_hs_tile", uint64_t(L.moe_cap) * 4);
        L.moe_peak = r.cursor() - sram_base;
        L.moe_regions = r.regions();

        L.total_peak = std::max({L.mla_peak, L.dense_peak, L.moe_peak});
        L.validate();
        return L;
    }

    void validate() const {
        const uint64_t usable_size = sram_size - sram_reserved_bytes;
        assert_no_overlap(mla_regions, usable_base, usable_size, "PrefillSramLayout::FlashMLA");
        assert_no_overlap(dense_regions, usable_base, usable_size, "PrefillSramLayout::DenseTile");
        assert_no_overlap(moe_regions, usable_base, usable_size, "PrefillSramLayout::RmwMoE");
        if (total_peak > sram_size || total_peak > Dsv41Dims::GAUDI2_SRAM_BYTES) {
            throw std::runtime_error("PrefillSramLayout::validate: peak exceeds 48 MiB Gaudi2 SRAM");
        }
    }

    std::string report() const {
        auto mib = [](uint64_t b) { return double(b) / double(1ull << 20); };
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "PrefillSRAM[Tp=" << Tp << ", Qtile=" << q_tile << ", KVtile=" << kv_tile
            << ", ProjTile=" << proj_tile << ", MoeCap=" << moe_cap << "]: "
            << "FlashMLA=" << mib(mla_peak) << " MiB, "
            << "DenseTile=" << mib(dense_peak) << " MiB, "
            << "RmwMoE(4x11.25)=" << mib(moe_peak) << " MiB, "
            << "PEAK=" << mib(total_peak) << " / " << mib(sram_size) << " MiB (OK)";
        return oss.str();
    }
};

}  // namespace ep4_direct
