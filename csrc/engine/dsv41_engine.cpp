// SPDX-License-Identifier: Apache-2.0
// Complete PyTorch-Free DeepSeek-V4.1-Flash-1017 Direct-SCAL C++20 Engine (`csrc/engine/dsv41_engine.cpp`).
#include "dsv41_engine.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace fs = std::filesystem;
namespace dk = ep4::direct_kernels;

namespace ep4_direct {

namespace {

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1ull) & ~(a - 1ull); }

inline uint32_t active_tpc_count(uint32_t work, uint32_t max_tpcs = 24) {
    return std::max(1u, std::min(work, max_tpcs));
}

inline DirectTpcTensor make_t1(uint64_t addr, DType dt, uint32_t d0) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 1;
    t.sizes[0] = d0;
    return t;
}

inline DirectTpcTensor make_t2(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t s1 = 0) {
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

inline DirectTpcTensor make_t3(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 3;
    t.sizes[0] = d0;
    t.sizes[1] = d1;
    t.sizes[2] = d2;
    return t;
}

inline DirectTpcTensor make_t4(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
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

uint32_t add_spec_tpc(DirectPlan& plan,
                      uint64_t isa,
                      const dk::KernelSpec& spec,
                      std::span<const DirectTpcTensor> tensors,
                      std::span<const uint32_t> srfs,
                      const dk::GridSpec& g,
                      int wait_sob = -1,
                      uint32_t wait_target = 0,
                      int sig_sob = -1,
                      std::span<const int> tensor_patch_tags = {},
                      std::span<const int> srf_patch_tags = {}) {
    if (tensors.size() != spec.num_tensors || srfs.size() != spec.num_srfs) {
        throw std::logic_error("dsv41_engine: ABI mismatch dispatching " + std::string(spec.name));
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
    return active_tpc_count(g.grid_sizes[g.split_dim], g.tpcs);
}

struct SobBook {
    int next_sob = 0;
    std::array<uint32_t, 128> expected{};

    int alloc() {
        if (next_sob >= 120) throw std::runtime_error("dsv41_engine: exceeded SM2 SOB budget (120)");
        expected[next_sob] = 0;
        return next_sob++;
    }

    uint32_t add(int sob, uint32_t credits) {
        if (sob >= 0) expected[sob] += credits;
        return sob >= 0 ? expected[sob] : 0;
    }

    uint32_t get(int sob) const { return sob >= 0 ? expected[sob] : 0; }
};

std::vector<std::string> split_colon_paths(const char* s) {
    std::vector<std::string> out;
    if (!s || !*s) return out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ':')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

std::string resolve_default_scal_cfg() {
    if (const char* env = std::getenv("SCAL_CONFIG_FILE_PATH"); env && *env && fs::is_regular_file(env)) {
        return env;
    }
#ifdef EP4_DIRECT_DEFAULT_SCAL_CFG
    if (fs::is_regular_file(EP4_DIRECT_DEFAULT_SCAL_CFG)) return EP4_DIRECT_DEFAULT_SCAL_CFG;
#endif
    if (fs::is_regular_file("csrc/engine/scal-ep4-direct.json")) return "csrc/engine/scal-ep4-direct.json";
    return "";
}

std::string resolve_rendezvous_path(const std::string& hint, uint32_t world_size) {
    if (world_size <= 1) return "";
    if (!hint.empty()) {
        // If caller passed `host:port` (contains ':' and doesn't start with '/'), configure HCCL_COMM_ID
        // and derive a deterministic shared-filesystem rendezvous path in /tmp.
        if (hint.find(':') != std::string::npos && hint[0] != '/') {
            setenv("HCCL_COMM_ID", hint.c_str(), 1);
            uint64_t h = 14695981039346656037ull;
            for (char c : hint) {
                h ^= static_cast<uint8_t>(c);
                h *= 1099511628211ull;
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), "/tmp/ep4_direct_hccl_%016llx.uid", (unsigned long long)h);
            return buf;
        }
        return hint;
    }
    if (const char* env = std::getenv("EP4_DIRECT_HCCL_RENDEZVOUS"); env && *env) {
        return env;
    }
    return "/tmp/ep4_direct_hccl_default.uid";
}

constexpr uint16_t kBf16Zero = 0x0000u;
constexpr uint16_t kBf16NegInf = 0xff80u;

inline uint16_t f32_to_bf16_rne(float v) {
    if (std::isnan(v)) return 0x7fc0u;
    uint32_t u = std::bit_cast<uint32_t>(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void fill_window_mask_row(int32_t pos, bool is_real, uint16_t* dst_256) {
    std::fill_n(dst_256, Dsv41Topology::kWindowBufCap, kBf16NegInf);
    if (!is_real || pos < 0) {
        dst_256[0] = kBf16Zero;  // keep at least 1 unmasked key on padding rows so softmax never degenerates
        return;
    }
    const int32_t lo = std::max<int32_t>(0, pos - static_cast<int32_t>(Dsv41Topology::kSlidingWindow) + 1);
    for (int32_t k = lo; k <= pos; ++k) {
        const uint32_t slot = static_cast<uint32_t>(k) % Dsv41Topology::kWindowRingDepth;
        dst_256[slot] = kBf16Zero;
    }
}

void fill_comp_mask_row(int32_t pos, bool is_real, uint32_t ratio, uint16_t* dst_512) {
    std::fill_n(dst_512, Dsv41Topology::kCompTileW, kBf16NegInf);
    if (!is_real || pos < 0) return;
    const uint32_t clen = static_cast<uint32_t>(pos + 1) / ratio;
    const uint32_t vis = std::min<uint32_t>(clen, Dsv41Topology::kCompTileW);
    for (uint32_t c = 0; c < vis; ++c) dst_512[c] = kBf16Zero;
}

void fill_mtp_mask_row(int32_t last_accepted_pos, uint16_t* dst_256) {
    std::fill_n(dst_256, Dsv41Topology::kWindowBufCap, kBf16NegInf);
    if (last_accepted_pos >= 0) {
        const int32_t lo =
            std::max<int32_t>(0, last_accepted_pos - static_cast<int32_t>(Dsv41Topology::kSlidingWindow) + 1);
        for (int32_t k = lo; k <= last_accepted_pos; ++k) {
            const uint32_t slot = static_cast<uint32_t>(k) % Dsv41Topology::kWindowRingDepth;
            dst_256[slot] = kBf16Zero;
        }
    }
    // Bidirectional visibility across all 5 draft tokens stored at [ring_depth .. ring_depth + 4]
    for (uint32_t d = 0; d < Dsv41Topology::kDsparkBlockSize; ++d) {
        dst_256[Dsv41Topology::kWindowRingDepth + d] = kBf16Zero;
    }
}

// Compute exact L20 candidate block boolean mask (matches model.py:select_candidate_blocks)
std::vector<uint8_t> select_l20_candidate_mask_cpu(std::span<const uint16_t> scores_bf16,
                                                   uint32_t width,
                                                   uint32_t compress_len) {
    std::vector<uint8_t> keep_pos(width, 0u);
    const uint32_t blk = Dsv41Topology::kCandBlockSize;  // 8
    const uint32_t num_blocks = (width + blk - 1u) / blk;
    const uint32_t topk_blocks = std::min(Dsv41Topology::kCandTopkBlocks, num_blocks);
    if (compress_len == 0 || num_blocks == 0) return keep_pos;

    auto bf16_to_f32 = [](uint16_t u) { return std::bit_cast<float>(static_cast<uint32_t>(u) << 16); };

    struct BlkScore {
        float score;
        uint32_t idx;
    };
    std::vector<BlkScore> bscores(num_blocks);
    const uint32_t last_blk = (compress_len - 1u) / blk;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        float mx = -std::numeric_limits<float>::infinity();
        const uint32_t c0 = b * blk;
        const uint32_t c1 = std::min(width, c0 + blk);
        for (uint32_t c = c0; c < c1; ++c) {
            if (c < compress_len) mx = std::max(mx, bf16_to_f32(scores_bf16[c]));
        }
        if (b == last_blk) mx = std::numeric_limits<float>::infinity();
        bscores[b] = {mx, b};
    }

    auto cmp = [](const BlkScore& a, const BlkScore& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.idx < b.idx;
    };
    if (topk_blocks < num_blocks) {
        std::nth_element(bscores.begin(), bscores.begin() + topk_blocks, bscores.end(), cmp);
    }
    for (uint32_t i = 0; i < topk_blocks; ++i) {
        if (bscores[i].score > -std::numeric_limits<float>::infinity()) {
            const uint32_t c0 = bscores[i].idx * blk;
            const uint32_t c1 = std::min(width, c0 + blk);
            for (uint32_t c = c0; c < c1; ++c) keep_pos[c] = 1u;
        }
    }
    return keep_pos;
}

}  // namespace

// =============================================================================
// FullEngineSramLayout (100% CPU-Testable & Verified <= 48 MiB, >= +64 KiB!)
// =============================================================================

FullEngineSramLayout FullEngineSramLayout::build(uint64_t sram_base, uint64_t sram_size, uint32_t R) {
    if (R == 0 || R > 96) {
        throw std::invalid_argument("FullEngineSramLayout::build: R must be in [1, 96]");
    }
    const uint64_t cap = std::min(sram_size, Dsv41Dims::GAUDI2_SRAM_BYTES);
    const uint64_t limit = sram_base + cap;

    FullEngineSramLayout L;
    L.sram_base = sram_base;
    L.sram_size = cap;
    L.usable_base = sram_base + Dsv41Dims::SRAM_RESERVED_BOTTOM;  // +64 KiB clear of SCAL/HCL!
    L.R = R;
    L.S_slots = R * Dsv41Dims::TOPK;

    const uint64_t usable_size = cap - Dsv41Dims::SRAM_RESERVED_BOTTOM;

    // 1. Common intra-plan scratch (for R<=6, reserve [64, 9, R] F32 in x_scale for 256B-isolated split8 partials!)
    SramBumpAllocator cm(L.usable_base, limit, "full_common");
    L.x_norm = cm.alloc("x_norm", uint64_t(R) * Dsv41Dims::H * 2);
    L.x_fp8 = cm.alloc("x_fp8", uint64_t(R) * Dsv41Dims::H * 1);
    L.x_scale = cm.alloc("x_scale", (R <= 6u) ? (uint64_t(R) * 64ull * 9ull * 4ull) : (uint64_t(R) * 4ull));
    L.hc_raw_mixes = cm.alloc("hc_raw_mixes", uint64_t(R) * 24ull * 4ull);
    L.scratch_base = align_up(cm.cursor(), Dsv41Dims::SRAM_ALIGN);

    // 2. Stage E: Engram L1 / L14 (disjoint from A/B/H; starts at usable_base)
    SramBumpAllocator eng(L.usable_base, limit, "full_engram");
    L.eng_dec = eng.alloc("eng_dec", uint64_t(R) * EngramDims::kConcatDim * 2);
    L.eng_fp8 = eng.alloc("eng_fp8", uint64_t(R) * EngramDims::kConcatDim * 1);
    L.eng_s = eng.alloc("eng_s", uint64_t(R) * 4);
    L.eng_wkv_raw = eng.alloc("eng_wkv_raw", uint64_t(R) * EngramDims::kWkvOutDim * 2);
    L.peak_engram = eng.cursor() - sram_base;
    assert_no_overlap(eng.regions(), L.usable_base, usable_size, "FullEngineSramLayout::Engram");

    // 3. Stage A: Attention base (starts at scratch_base)
    SramBumpAllocator ap(L.scratch_base, limit, "full_attn_base");
    L.qa_kv_raw = ap.alloc("qa_kv_raw", uint64_t(R) * Dsv41Dims::QA_KV_DIM * 2);
    L.qa_kv_dq = ap.alloc("qa_kv_dq", uint64_t(R) * Dsv41Dims::QA_KV_DIM * 2);
    L.qr_fp8 = ap.alloc("qr_fp8", uint64_t(R) * Dsv41Dims::Q_LORA * 1);
    L.qr_s = ap.alloc("qr_s", uint64_t(R) * 4);
    L.q_raw = ap.alloc("q_raw", uint64_t(R) * (Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM) * 2);
    L.q_dq_full = ap.alloc("q_dq_full", uint64_t(R) * (Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM) * 2);
    L.q_all = ap.alloc("q_all", uint64_t(R) * Dsv41Dims::QB_DIM * 2);
    L.idx_q = ap.alloc("idx_q", uint64_t(R) * Dsv41Dims::IDX_Q_DIM * 2);
    L.o_bf16 = ap.alloc("o_bf16", uint64_t(R) * Dsv41Dims::QB_DIM * 2);
    L.attn_sub_base = align_up(ap.cursor(), Dsv41Dims::SRAM_ALIGN);

    auto check_with_common_and_ap = [&](const std::vector<SramRegion>& sub, const char* tag) {
        std::vector<SramRegion> all = cm.regions();
        all.insert(all.end(), ap.regions().begin(), ap.regions().end());
        all.insert(all.end(), sub.begin(), sub.end());
        assert_no_overlap(all, L.usable_base, usable_size, tag);
    };

    // Sub-stage A_comp: Compressor & Indexer K prep
    SramBumpAllocator ac(L.attn_sub_base, limit, "full_attn_comp");
    L.comp_x_f32 = ac.alloc("comp_x_f32", uint64_t(R) * Dsv41Dims::H * 4);
    L.comp_kv_f32 = ac.alloc("comp_kv_f32", uint64_t(R) * Dsv41Dims::KV_DIM * 4);
    L.comp_sc_f32 = ac.alloc("comp_sc_f32", uint64_t(R) * Dsv41Dims::KV_DIM * 4);
    L.comp_lat_bf16 = ac.alloc("comp_lat_bf16", uint64_t(R) * Dsv41Dims::KV_DIM * 2);
    L.comp_valid = ac.alloc("comp_valid", uint64_t(R) * 4);
    L.idx_k_raw = ac.alloc("idx_k_raw", uint64_t(R) * Dsv41Topology::kIdxHeadDim * 2);
    L.idx_k_norm = ac.alloc("idx_k_norm", uint64_t(R) * Dsv41Topology::kIdxHeadDim * 2);
    L.idx_w_bf16 = ac.alloc("idx_w_bf16", uint64_t(R) * Dsv41Topology::kIdxHeads * 2);
    L.peak_comp = ac.cursor() - sram_base;
    check_with_common_and_ap(ac.regions(), "FullEngineSramLayout::AttnComp");

    // Sub-stage A1: Window (W=256) + Compressed (W=512) MLA
    SramBumpAllocator a1(L.attn_sub_base, limit, "full_attn_mla");
    const uint64_t q_rows = uint64_t(R) * Dsv41Dims::N_LOCAL_HEADS;
    L.mla_S = a1.alloc("mla_S", q_rows * Dsv41Topology::kCompTileW * 2);
    L.mla_P = a1.alloc("mla_P", q_rows * Dsv41Topology::kCompTileW * 2);
    L.mla_PV = a1.alloc("mla_PV", q_rows * Dsv41Dims::HEAD_DIM * 4);
    L.mla_O_acc = a1.alloc("mla_O_acc", q_rows * Dsv41Dims::HEAD_DIM * 4);
    L.mla_m = a1.alloc("mla_m", q_rows * 4);
    L.mla_l = a1.alloc("mla_l", q_rows * 4);
    L.mla_alpha = a1.alloc("mla_alpha", q_rows * 4);
    L.bslot_B = (R == 96u) ? 16u : ((R == 48u) ? 8u : ((R == 24u || R == 20u) ? 4u : ((R == 16u) ? 16u : ((R == 6u) ? 6u : 0u))));
    L.mla_S1 = a1.alloc("mla_S1", q_rows * Dsv41Topology::kCompTileW * 2);
    L.mla_P1 = a1.alloc("mla_P1", q_rows * Dsv41Topology::kCompTileW * 2);
    L.peak_mla = a1.cursor() - sram_base;
    check_with_common_and_ap(a1.regions(), "FullEngineSramLayout::AttnMLA");

    // Sub-stage A2: wo_a + wo_b (also holds MTP 8-group wo_b [8192, R])
    SramBumpAllocator a2(L.attn_sub_base, limit, "full_attn_wo");
    L.o_g_fp8[0] = a2.alloc("o_g0_fp8", uint64_t(R) * Dsv41Dims::O_GROUP_IN * 1);
    L.o_g_fp8[1] = a2.alloc("o_g1_fp8", uint64_t(R) * Dsv41Dims::O_GROUP_IN * 1);
    L.o_g_s[0] = a2.alloc("o_g0_s", uint64_t(R) * 4);
    L.o_g_s[1] = a2.alloc("o_g1_s", uint64_t(R) * 4);
    L.woa_raw[0] = a2.alloc("woa_raw0", uint64_t(R) * Dsv41Dims::O_LORA * 2);
    L.woa_raw[1] = a2.alloc("woa_raw1", uint64_t(R) * Dsv41Dims::O_LORA * 2);
    L.woa_dq[0] = a2.alloc("woa_dq0", uint64_t(R) * Dsv41Dims::O_LORA * 2);
    L.woa_dq[1] = a2.alloc("woa_dq1", uint64_t(R) * Dsv41Dims::O_LORA * 2);
    L.wob_fp8 = a2.alloc("wob_fp8", uint64_t(R) * 8192ull * 1);  // covers 2048 backbone & 8192 MTP!
    L.wob_s = a2.alloc("wob_s", uint64_t(R) * 4);
    L.mtp_wob_bf16 = a2.alloc("mtp_wob_bf16", uint64_t(R) * 8192ull * 2);
    L.attn_raw = a2.alloc("attn_raw", uint64_t(R) * Dsv41Dims::H * 2);
    L.peak_wo = a2.cursor() - sram_base;
    check_with_common_and_ap(a2.regions(), "FullEngineSramLayout::AttnWO");

    // SRAM-resident batched-slot KV (placed strictly above BOTH A1 & A2 so MTP reuses across hg=0..3!)
    if (L.bslot_B > 0u) {
        const uint64_t bkv_base = align_up(std::max(a1.cursor(), a2.cursor()), Dsv41Dims::SRAM_ALIGN);
        SramBumpAllocator bkv(bkv_base, limit, "full_bslot_kv");
        L.bslot_win_kv = bkv.alloc("bslot_win_kv", uint64_t(L.bslot_B) * Dsv41Topology::kWindowBufCap * Dsv41Dims::KV_DIM * 2ull);
        L.bslot_comp_kv = bkv.alloc("bslot_comp_kv", uint64_t(L.bslot_B) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 2ull);
        L.peak_mla = bkv.cursor() - sram_base;
        std::vector<SramRegion> mla_bkv = a1.regions();
        mla_bkv.insert(mla_bkv.end(), bkv.regions().begin(), bkv.regions().end());
        check_with_common_and_ap(mla_bkv, "FullEngineSramLayout::AttnMLA+BSlotKV");
        std::vector<SramRegion> wo_bkv = a2.regions();
        wo_bkv.insert(wo_bkv.end(), bkv.regions().begin(), bkv.regions().end());
        check_with_common_and_ap(wo_bkv, "FullEngineSramLayout::AttnWO+BSlotKV");
    }

    // 4. Stage B: FFN + Overlapped MoE (starts at scratch_base)
    SramBumpAllocator b(L.scratch_base, limit, "full_ffn_moe");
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
    L.se_gu_raw = b.alloc("se_gu_raw", uint64_t(R) * Dsv41Dims::SHARED_2I * 2);
    L.se_hq = b.alloc("se_hq", uint64_t(R) * Dsv41Dims::SHARED_I * 1);
    L.se_hs = b.alloc("se_hs", uint64_t(R) * 4);
    L.se_out_raw = b.alloc("se_out_raw", uint64_t(R) * Dsv41Dims::H * 2);
    const uint64_t rg_y_bytes = uint64_t(L.S_slots) * std::max(Dsv41Dims::MOE_2I, Dsv41Dims::H) * 4;
    L.rg_y13 = b.alloc("rg_y13_y2", rg_y_bytes);
    L.rg_y2 = L.rg_y13;
    L.rg_hq = b.alloc("rg_hq", uint64_t(L.S_slots) * Dsv41Dims::MOE_I * 1);
    L.rg_hs = b.alloc("rg_hs", uint64_t(L.S_slots) * 4);
    L.moe_out_bf16 = b.alloc("moe_out_bf16", uint64_t(R) * Dsv41Dims::H * 2);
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
    L.peak_ffn = b.cursor() - sram_base;
    {
        std::vector<SramRegion> all = cm.regions();
        all.insert(all.end(), b.regions().begin(), b.regions().end());
        assert_no_overlap(all, L.usable_base, usable_size, "FullEngineSramLayout::FFN");
    }

    // 5. Decode: Final Head / Draft Head / MTP Seed (starts at usable_base)
    SramBumpAllocator hd(L.usable_base, limit, "full_head");
    L.head_norm = hd.alloc("head_norm", uint64_t(R) * Dsv41Dims::H * 2);
    L.head_fp8 = hd.alloc("head_fp8", uint64_t(R) * Dsv41Dims::H * 1);
    L.head_s = hd.alloc("head_s", uint64_t(R) * 4);
    L.head_logits = hd.alloc("head_logits", uint64_t(R) * Dsv41Topology::kDraftVocab * 2);
    L.mtp_main_fp8 = hd.alloc("mtp_main_fp8", uint64_t(R) * 3ull * Dsv41Dims::H * 1);
    L.mtp_main_s = hd.alloc("mtp_main_s", uint64_t(R) * 4);
    L.mtp_main_raw = hd.alloc("mtp_main_raw", uint64_t(R) * Dsv41Dims::H * 2);
    L.mtp_main_dq = hd.alloc("mtp_main_dq", uint64_t(R) * Dsv41Dims::H * 2);
    L.peak_head = hd.cursor() - sram_base;
    assert_no_overlap(hd.regions(), L.usable_base, usable_size, "FullEngineSramLayout::Head");

    L.total_peak = std::max({L.peak_engram, L.peak_comp, L.peak_mla, L.peak_wo, L.peak_ffn, L.peak_head});
    if (L.total_peak > cap || L.total_peak > Dsv41Dims::GAUDI2_SRAM_BYTES) {
        throw std::runtime_error("FullEngineSramLayout::build: peak exceeds 48 MiB Gaudi2 SRAM");
    }
    return L;
}

std::string FullEngineSramLayout::report() const {
    auto mib = [](uint64_t x) { return double(x) / double(1ull << 20); };
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "FullSRAM[R=" << R << "]: Engram=" << mib(peak_engram)
        << " Comp=" << mib(peak_comp) << " MLA=" << mib(peak_mla)
        << " WO=" << mib(peak_wo) << " FFN=" << mib(peak_ffn)
        << " Head=" << mib(peak_head) << " | PEAK=" << mib(total_peak)
        << " / " << mib(sram_size) << " MiB (reserved_bottom=64 KiB, OK)";
    return oss.str();
}

// =============================================================================
// Dsv41FullEngine Construction & Initialization
// =============================================================================

Dsv41FullEngine::Dsv41FullEngine(const Ep4DirectConfig& cfg) {
    if (cfg.world_size == 0 || cfg.rank >= cfg.world_size) {
        throw std::invalid_argument("Dsv41FullEngine: invalid rank/world_size");
    }
    if (cfg.max_batch == 0 || cfg.max_batch > 128) {
        throw std::invalid_argument("Dsv41FullEngine: max_batch must be in [1, 128]");
    }
    if (!cfg.pack_path || !*cfg.pack_path) {
        throw std::invalid_argument("Dsv41FullEngine: pack_path is required");
    }
    if (cfg.max_draft_tokens > EP4_DIRECT_MAX_SPEC_OUT - 1u) {
        throw std::invalid_argument("Dsv41FullEngine: max_draft_tokens exceeds EP4_DIRECT_MAX_SPEC_OUT - 1");
    }

    rank_ = cfg.rank;
    world_size_ = cfg.world_size;
    device_module_id_ = cfg.device_module_id;
    max_batch_ = cfg.max_batch;
    max_seq_len_cfg_ = std::max<uint32_t>(cfg.max_seq_len, 256u);
    max_draft_tokens_ = cfg.max_draft_tokens;
    enable_hot_tp4_ = (cfg.enable_hot_tp4 != 0);
    enable_cp4_prefill_ = (cfg.enable_cp4_prefill != 0);
    if (const char* env = std::getenv("EP4_DIRECT_CP4"); env && *env) {
        enable_cp4_prefill_ = (std::strcmp(env, "0") != 0);
    }
    if (const char* env = std::getenv("EP4_DIRECT_STOCH_DSPARK"); env && *env) {
        enable_stoch_dspark_ = (std::strcmp(env, "0") != 0);
    }
    if (const char* env = std::getenv("EP4_DIRECT_FLASH_MLA_R1"); env && *env) {
        enable_flash_mla_r1_ = (std::strcmp(env, "0") != 0);
    }
    if (const char* env = std::getenv("EP4_DIRECT_RGEMV_DUAL"); env && *env) {
        enable_rgemv_dual_ = (std::strcmp(env, "0") != 0);
    }
    if (const char* env = std::getenv("EP4_DIRECT_HC_SPLIT8"); env && *env) {
        enable_hc_split8_ = (std::strcmp(env, "0") != 0);
    }
    if (const char* env = std::getenv("EP4_DIRECT_HCCL_MODE"); env && *env) {
        enable_ag4_local_ = (std::strcmp(env, "ag_local") == 0);
    }
    if (const char* env = std::getenv("EP4_DIRECT_FAST_AR"); env && *env) {
        enable_fast_ar_ = (std::strcmp(env, "0") != 0);
    }
    if (const char* env = std::getenv("EP4_DIRECT_KV_OFFLOAD"); env && *env) {
        enable_kv_offload_ = (std::strcmp(env, "0") != 0);
    }
    if (const char* env = std::getenv("EP4_DIRECT_DSPARK_TREE"); env && *env) {
        enable_dspark_tree_ = (std::strcmp(env, "0") != 0);
    }
    if (const char* env = std::getenv("EP4_DIRECT_DSPARK_TREE_THRESH"); env && *env) {
        const double v = std::atof(env);
        if (v > 0.0 && v <= 1.0) dspark_tree_thresh_ = v;
    }
    if (const char* env = std::getenv("EP4_DIRECT_DSPARK_TREE_MIN_B2"); env && *env) {
        const double v = std::atof(env);
        if (v >= 0.0 && v <= 1.0) dspark_tree_min_b2_ = v;
    }
    if (const char* env = std::getenv("EP4_DIRECT_CP4_MIN_LEN"); env && *env) {
        const long long v = std::atoll(env);
        if (v >= 2048) cp4_min_len_ = static_cast<uint32_t>(v);
    }
    if (max_batch_ == 1u) {
        max_bucket_r_ = 48u;
    }
    if (const char* env = std::getenv("EP4_DIRECT_MAX_BUCKET_R"); env && *env) {
        const long long v = std::atoll(env);
        if (v >= 6 && v <= 96) max_bucket_r_ = static_cast<uint32_t>(v);
    }
    pack_path_ = cfg.pack_path;
#ifdef EP4_DIRECT_DEFAULT_DESC_DIR
    const std::string default_desc_dir = EP4_DIRECT_DEFAULT_DESC_DIR;
#else
    const std::string default_desc_dir = "build/mme_descs";
#endif
    desc_dir_ = (cfg.desc_dir && *cfg.desc_dir) ? std::string(cfg.desc_dir) : default_desc_dir;
    engram_l1_json_ = (cfg.engram_l1_json && *cfg.engram_l1_json) ? std::string(cfg.engram_l1_json) : std::string("");
    hccl_rendezvous_ = resolve_rendezvous_path(cfg.hccl_rendezvous ? std::string(cfg.hccl_rendezvous) : "", world_size_);
    tpc_dirs_ = split_colon_paths(cfg.tpc_dirs);

    // 1. Open `.ep4w` pack on CPU first (fast sanity check before touching device!)
    loader_ = std::make_unique<Ep4wLoader>(pack_path_, /*sequential_hint=*/true);
    if (loader_->manifest().rank != rank_ || loader_->manifest().world_size != world_size_) {
        std::fprintf(stderr,
                     "[dsv41_engine] note: pack rank=%u/world=%u vs cfg rank=%u/world=%u\n",
                     loader_->manifest().rank,
                     loader_->manifest().world_size,
                     rank_,
                     world_size_);
    }

    // 2. Initialize Engram CPU Hasher & Host Table Store (zero Python/tokenizer!)
    if (loader_->has("engram.token_map") && loader_->has("engram.primes") &&
        loader_->has("engram.offsets") && loader_->has("engram.multipliers")) {
        engram_hasher_.init_from_ep4w(*loader_);
        engram_store_.open_from_manifest(loader_->manifest(), engram_l1_json_);
    }

    // 3. Acquire Gaudi2 device + DirectRuntime + HCCL
    const std::string scal_cfg = resolve_default_scal_cfg();
    session_ = std::make_unique<DeviceSession>(scal_cfg, static_cast<int>(device_module_id_), world_size_ > 1);
    rt_ = std::make_unique<DirectRuntime>(session_->id());
    if (world_size_ > 1) {
        hccl_ = std::make_unique<DirectHcclBridge>(
            session_->id(), static_cast<int>(rank_), static_cast<int>(world_size_), hccl_rendezvous_);
    }
    init_fast_ar_shm();

    // 4. Stream `.ep4w` weights into ONE contiguous HBM arena (skipping 5.63 GiB unused `.hot_fp4.` when hot_tp4=off!).
    resident_ = loader_->load_to_hbm(
        session_->id(), /*staging_chunk_mib=*/64, /*verbose=*/(rank_ == 0), /*load_hot_fp4=*/enable_hot_tp4_);
    total_hbm_allocated_ += resident_.hbm_arena.size();
    // Prewarm Engram OS page cache AFTER `.ep4w` streaming so 296 GiB weight loads NEVER evict Engram tables!
    if (rank_ == 0 && engram_hasher_.initialized()) {
        engram_store_.ensure_page_cache_warm(/*blocking=*/false);
    }

    // 5. Load & ABI-verify TPC ELFs (auto-checking .tpc_metadata small_vlm on every ELF!)
    kernels_ = std::make_unique<KernelRegistry>(*rt_, tpc_dirs_);
    for (const auto& spec : dk::kAllKernels) {
        (void)kernels_->get(spec);
    }
    (void)kernels_->get("direct_aux_ops");
    (void)kernels_->get("direct_kv_compress_r2_safe");
    (void)kernels_->get("direct_prefill_moe");
    (void)kernels_->get("direct_mla_sel_fused");
    (void)kernels_->get("direct_fsel_m4");
    (void)kernels_->get("direct_fsel_m5");
    (void)kernels_->get("direct_mla_softmax_bin_bf16");
    (void)kernels_->get("direct_swiglu_se576");
    (void)kernels_->get("direct_moe_route_r1");
    (void)kernels_->get("direct_fp4_rgemv_c1");
    (void)kernels_->get("direct_hc_proj_sinkhorn");
    (void)kernels_->get("direct_hc_proj_m0");
    (void)kernels_->get("direct_hc_proj_m0_small");
    (void)kernels_->get("direct_hc_sinkhorn_m1");
    (void)kernels_->get("direct_hc_post_pre_rmsnorm_fp8");
    (void)kernels_->get("direct_attn_glue_fused");
    (void)kernels_->get("direct_ffn_swiglu_dual");
    (void)kernels_->get("direct_mla_pv_accum_oq");
    (void)kernels_->get("direct_dec_rmw_aux");
    (void)kernels_->get("direct_dec_rmw_se_fin");
    (void)kernels_->get("direct_moe_route_topk_dsv41");
    (void)kernels_->get("direct_dec_rgemv_aux");
    (void)kernels_->get("direct_bslot_kv_gather");
    (void)kernels_->get("direct_k6_l20_cand");
    (void)kernels_->get("direct_fp4_rmw_2op");
    (void)kernels_->get("direct_fp4_rmw_2op_g1p");
    (void)kernels_->get("direct_flash_mla_dec_r1");
    (void)kernels_->get("direct_fp4_rgemv_dual");
    (void)kernels_->get("fp4f_rgemv_vlm4_w13");
    (void)kernels_->get("fp4f_rgemv_vlm4_w2");
    (void)kernels_->get("direct_moe_route_rmw");
    (void)kernels_->get("direct_ag4_reduce_bf16");
    (void)kernels_->get("direct_o_group_quant_fp8");
    (void)kernels_->get("direct_woa_dq_quant_fp8");
    (void)kernels_->get("direct_moe_route_hot_plan");
    (void)kernels_->get("direct_bf16_add");

    // 6. Allocate persistent HBM KV caches, tables, and cross-HCCL staging buffers
    init_hbm_buffers();

    const bool log_ecb = (rank_ == 0 && std::getenv("EP4_DIRECT_ECB_PROF") != nullptr);
    auto ecb_mark = [&](const char* tag, uint64_t& prev_b, size_t& prev_p) {
        const uint64_t cur_b = rt_->hbm_pool_used_bytes();
        const size_t cur_p = rt_->hbm_pool_plans();
        if (log_ecb) {
            std::printf("  [ecb_prof] %-18s: %+6.2f MiB (%+4lld plans) | total=%6.2f MiB (%zu plans)\n",
                        tag,
                        double(int64_t(cur_b) - int64_t(prev_b)) / double(1ull << 20),
                        (long long)(int64_t(cur_p) - int64_t(prev_p)),
                        double(cur_b) / double(1ull << 20),
                        cur_p);
            std::fflush(stdout);
        }
        prev_b = cur_b;
        prev_p = cur_p;
    };
    uint64_t ecb_b = rt_->hbm_pool_used_bytes();
    size_t ecb_p = rt_->hbm_pool_plans();

    // 7. Compile reusable decode/prefill bucket DirectPlans (Decode1d: includes exact C=4/pod R=24 bucket!)
    plan_comp_r2_1row_ = build_plan_comp_r2_1row();
    const std::vector<uint32_t> candidate_buckets = {1u, 6u, 16u, 24u, 48u, 96u};
    for (uint32_t R : candidate_buckets) {
        if (R > max_bucket_r_) continue;
        // Require the decode MME shapes for this bucket to exist
        if (fs::is_directory(fs::path(desc_dir_) / ("mla_qk_bf16_R" + std::to_string(R) + "_W256")) &&
            fs::is_directory(fs::path(desc_dir_) / ("engram_wkv_R" + std::to_string(R)))) {
            buckets_[R] = compile_bucket(R);
            available_buckets_.push_back(R);
            const std::string tag = "bucket_R" + std::to_string(R);
            ecb_mark(tag.c_str(), ecb_b, ecb_p);
        }
    }
    if (available_buckets_.empty()) {
        throw std::runtime_error(
            "Dsv41FullEngine: no MME descriptor buckets found in '" + desc_dir_ +
            "'. Run `dump_mme_descs --mode all --out-dir " + desc_dir_ + "` first!");
    }
    std::sort(available_buckets_.begin(), available_buckets_.end());

    // 8. Compile 3-Layer DSpark MTP buckets:
    //    - R_mtp = 5 (zero-overhead single-slot fast path)
    //    - Batched multi-slot buckets R_mtp in {16, 20, 48, 96} + batched Markov B in {2, 4, 8, 16}!
    if (resident_.weights.mtp.size() >= Dsv41Topology::kNumMtpLayers &&
        resident_.weights.draft_head.weight.valid() &&
        fs::is_directory(fs::path(desc_dir_) / "mtp_wob_R5") &&
        fs::is_directory(fs::path(desc_dir_) / "draft_markov_32k_R1")) {
        mtp_buckets_[5u] = compile_mtp_bucket(5u);
        available_mtp_buckets_.push_back(5u);
        markov_mme_by_b_[1u] = MmeTemplate::load_dir((fs::path(desc_dir_) / "draft_markov_32k_R1").string());
        for (uint32_t k = 0; k < Dsv41Topology::kDsparkBlockSize; ++k) {
            markov_plans_b1_[k] = build_plan_markov_b1_step(k);
        }
        if (max_batch_ > 1u) {
            for (uint32_t Rmtp : {16u, 20u, 48u, 96u}) {
                if (Rmtp > max_bucket_r_) continue;
                const std::string rs = "_R" + std::to_string(Rmtp);
                if (fs::is_directory(fs::path(desc_dir_) / ("mtp_wob" + rs)) &&
                    fs::is_directory(fs::path(desc_dir_) / ("mtp_router" + rs)) &&
                    fs::is_directory(fs::path(desc_dir_) / ("draft_head_32k_bf16" + rs)) &&
                    fs::is_directory(fs::path(desc_dir_) / ("wqb" + rs))) {
                    mtp_buckets_[Rmtp] = compile_mtp_bucket(Rmtp);
                    available_mtp_buckets_.push_back(Rmtp);
                }
            }
            std::sort(available_mtp_buckets_.begin(), available_mtp_buckets_.end());
            if (available_mtp_buckets_.size() > 1u) {
                const MtpBucketRuntime& mbr5 = *mtp_buckets_.at(5u);
                for (auto& pm : mtp_mla_slot_pool_) {
                    pm = build_plan_mtp_mla_slot_r5(mbr5);
                }
                for (uint32_t Bmk : {2u, 4u, 8u, 16u}) {
                    const fs::path p = fs::path(desc_dir_) / ("draft_markov_32k_R" + std::to_string(Bmk));
                    if (fs::is_directory(p)) {
                        markov_mme_by_b_[Bmk] = MmeTemplate::load_dir(p.string());
                    }
                }
            }
        }
    }

    ecb_mark("mtp_buckets", ecb_b, ecb_p);

    // 9. Compile macro-chunk Macro-Chunk RMW-SRAM MoE Prefill Runtime (pt=512, macro<=4096)
    init_prefill_macro_runtime();
    ecb_mark("prefill_macro", ecb_b, ecb_p);

    // 9a. Upgrade high-batch decode buckets (R >= 24) from TPC RGEMV to RMW-SRAM MME MoE!
    compile_decode_rmw_moe_plans();
    ecb_mark("decode_rmw", ecb_b, ecb_p);

    // 9b. Compile Direct-SCAL CP4 Prefill Runtime (4x parallel chunk prefill, 64-head MLA, cap=512 RMW-MoE!)
    init_cp4_prefill_runtime();
    ecb_mark("cp4_prefill", ecb_b, ecb_p);

    slots_.resize(max_batch_);

    // Start persistent background CPU Engram prefetch worker for decode (pinned DMA staging, overlaps L1 w/ L0 & L14 w/ L1..L13!)
    if (engram_hasher_.initialized()) {
        auto ew = std::make_unique<DecodeEngramWorker>();
        const size_t eng_buf_bytes = size_t(max_bucket_r_) * EngramDims::kHashCols * EngramDims::kPackedRowBytes;
        ew->packed_host[0] = HostMem(session_->id(), eng_buf_bytes);
        ew->packed_host[1] = HostMem(session_->id(), eng_buf_bytes);
        ew->tok_mask_host = HostMem(session_->id(), size_t(max_bucket_r_) * sizeof(int32_t));
        std::memset(ew->packed_host[0].data(), 0, eng_buf_bytes);
        std::memset(ew->packed_host[1].data(), 0, eng_buf_bytes);
        std::memset(ew->tok_mask_host.data(), 0, size_t(max_bucket_r_) * sizeof(int32_t));
        ew->row_ids.resize(size_t(max_bucket_r_) * EngramDims::kHashCols, -1);
        DecodeEngramWorker* wptr = ew.get();
        ew->thr = std::thread([this, wptr]() {
            std::array<int64_t, EngramDims::kHashCols> h24{};
            while (true) {
                uint32_t R_loc = 0;
                {
                    std::unique_lock<std::mutex> lk(wptr->mu);
                    wptr->cv.wait(lk, [&]() { return wptr->stop || wptr->pending; });
                    if (wptr->stop) return;
                    wptr->pending = false;
                    R_loc = wptr->req_R;
                }
                int32_t* mask_dst = wptr->tok_mask_host.as<int32_t>();
                std::fill_n(mask_dst, R_loc, 0);
                for (uint32_t r = 0; r < R_loc; ++r) {
                    if (wptr->req_rows[r].is_real) mask_dst[r] = 1;
                }
                for (uint32_t hidx = 0u; hidx < 2u; ++hidx) {
                    std::fill_n(wptr->row_ids.data(), size_t(R_loc) * EngramDims::kHashCols, -1);
                    for (uint32_t r = 0; r < R_loc; ++r) {
                        if (!wptr->req_rows[r].is_real) continue;
                        const auto& hist = slots_[static_cast<size_t>(wptr->req_rows[r].slot_id)].engram_history;
                        if (wptr->req_tree_branch && r >= 4u) {
                            const int32_t p = wptr->req_rows[r].pos;
                            const int32_t p0 = wptr->req_tree_pos0;
                            std::array<int32_t, EngramDims::kMaxNgram> win4{};
                            for (uint32_t sh = 0u; sh < EngramDims::kMaxNgram; ++sh) {
                                const int32_t idx = p - static_cast<int32_t>(sh);
                                int32_t tok_c = EngramDims::kDeadToken;
                                if (idx == p0 + 1) {
                                    tok_c = wptr->req_tree_b_comp[0];
                                } else if (idx == p0 + 2) {
                                    tok_c = wptr->req_tree_b_comp[1];
                                } else if (idx >= 0 && static_cast<size_t>(idx) < hist.size()) {
                                    tok_c = hist[static_cast<size_t>(idx)];
                                }
                                win4[EngramDims::kMaxNgram - 1u - sh] = tok_c;
                            }
                            engram_hasher_.hash_position(hidx, win4, static_cast<int32_t>(EngramDims::kMaxNgram - 1u), h24);
                        } else {
                            engram_hasher_.hash_position(hidx, hist, wptr->req_rows[r].pos, h24);
                        }
                        std::memcpy(wptr->row_ids.data() + size_t(r) * EngramDims::kHashCols, h24.data(),
                                    h24.size() * sizeof(int64_t));
                    }
                    engram_store_.gather_packed(
                        hidx,
                        std::span<const int64_t>(wptr->row_ids.data(), size_t(R_loc) * EngramDims::kHashCols),
                        wptr->packed_host[hidx].as<uint8_t>());
                    {
                        std::lock_guard<std::mutex> lk(wptr->mu);
                        wptr->ready[hidx] = true;
                    }
                    wptr->cv.notify_all();
                }
            }
        });
        eng_dec_worker_ = std::move(ew);
    }

    if (hccl_) hccl_->barrier();
    if (rank_ == 0) {
        const char* pf_mode = cp4_rt_ ? "CP4+R512/RMW-MoE" : (prefill_rt_ ? "R512/RMW-MoE" : "decode-buckets");
        uint32_t min_cap = slot_kv_cap_;
        uint32_t cnt_128k = 0;
        for (uint32_t c : slot_kv_caps_) {
            if (c < min_cap) min_cap = c;
            if (c >= 131072u) ++cnt_128k;
        }
        std::printf("[dsv41_engine] READY rank=0/%u | weights=%.2f GiB | total_hbm=%.2f GiB | ecb=%.1f/256 MiB (%zu plans) | "
                    "slot_kv_cap=%u (min=%u, 128K+=%u/%zu, max_idx_L=%u) | buckets=%zu | prefill=%s | mtp=%s | hc_mme=%s | hot_tp4=%s | "
                    "engram_L1=%s L14=%s\n",
                    world_size_,
                    double(resident_.hbm_arena.size()) / double(1ull << 30),
                    double(total_hbm_allocated_) / double(1ull << 30),
                    double(rt_->hbm_pool_used_bytes()) / double(1ull << 20),
                    rt_->hbm_pool_plans(),
                    slot_kv_cap_,
                    min_cap,
                    cnt_128k,
                    slot_kv_caps_.size(),
                    max_idx_L_,
                    available_buckets_.size(),
                    pf_mode,
                    available_mtp_buckets_.empty() ? "off" : "3-layer DSpark",
                    has_hc_fn_bf16_ ? "ON" : "mode0-fallback",
                    enable_hot_tp4_ ? "ON" : "off",
                    engram_store_.layer_available(0) ? "ON" : "zero-fallback",
                    engram_store_.layer_available(1) ? "ON" : "zero-fallback");
        std::fflush(stdout);
    }
}

Dsv41FullEngine::~Dsv41FullEngine() {
    if (rank_ == 0 && std::getenv("EP4_DIRECT_PROFILE_ON_EXIT") != nullptr &&
        (profile_.decode_steps > 0 || profile_.prefill_calls > 0)) {
        print_profile(stdout);
        std::fflush(stdout);
    }
    if (eng_dec_worker_) {
        {
            std::lock_guard<std::mutex> lk(eng_dec_worker_->mu);
            eng_dec_worker_->stop = true;
        }
        eng_dec_worker_->cv.notify_all();
        if (eng_dec_worker_->thr.joinable()) eng_dec_worker_->thr.join();
        eng_dec_worker_.reset();
    }
    if (hccl_) {
        try {
            hccl_->sync();
        } catch (...) {
        }
    }
    destroy_fast_ar_shm();
    cp4_rt_.reset();
    prefill_rt_.reset();
    buckets_.clear();
    mtp_buckets_.clear();
    for (auto& p : mtp_mla_slot_pool_) p.reset();
    for (auto& p : markov_plans_b1_) p.reset();
    markov_chains_by_b_.clear();
    markov_stoch_chains_by_b_.clear();
    markov_step_plans_.clear();
    plan_comp_r2_1row_.reset();
    hccl_.reset();
    kernels_.reset();
    rt_.reset();
    logits_ag_host_ = HostMem{};
    mtp_markov_comb_host_ = HostMem{};
    kv_offload_sel_kv_host_ = HostMem{};
    kv_offload_sel_mask_host_ = HostMem{};
    kv_offload_topk_host_ = HostMem{};
    kv_offload_comp_mirror_host_ = HostMem{};
    session_.reset();
}

void Dsv41FullEngine::print_profile(FILE* out) const {
    if (!out) return;
    const uint64_t n = profile_.decode_steps;
    if (n > 0 || profile_.prefill_calls == 0) {
        const double inv = (n > 0) ? (1.0 / double(n)) : 0.0;
        const double accounted = (profile_.backbone_attn_ms + profile_.backbone_ffn_ms + profile_.engram_ms +
                                  profile_.lm_head_ms + profile_.mtp_3l_ms + profile_.markov_32k_ms + profile_.hccl_ms) *
                                 inv;
        const double total = profile_.total_ms * inv;
        const double host_other = std::max(0.0, total - accounted);
        std::fprintf(out,
                     "  Decode Profile (%llu steps, ms/step): "
                     "Backbone_Attn=%.2f | Backbone_FFN=%.2f | Engram=%.2f | LM_Head=%.2f | "
                     "MTP_3L=%.2f | Markov_32K=%.2f | HCCL=%.2f (a=%.2f,f=%.2f) | Host/Meta=%.2f | TOTAL=%.2f ms/step\n",
                     (unsigned long long)n,
                     profile_.backbone_attn_ms * inv,
                     profile_.backbone_ffn_ms * inv,
                     profile_.engram_ms * inv,
                     profile_.lm_head_ms * inv,
                     profile_.mtp_3l_ms * inv,
                     profile_.markov_32k_ms * inv,
                     profile_.hccl_ms * inv,
                     profile_.hccl_attn_ms * inv,
                     profile_.hccl_ffn_ms * inv,
                     host_other,
                     total);
    }
    if (profile_.prefill_calls > 0) {
        const double ptot = profile_.prefill_total_ms;
        const double pacc = profile_.prefill_attn_ms + profile_.prefill_engram_ms + profile_.prefill_shared_ffn_ms +
                            profile_.prefill_routed_moe_ms + profile_.prefill_mtp_seed_ms + profile_.prefill_lm_head_ms +
                            profile_.prefill_hccl_ms;
        const double phost = std::max(0.0, ptot - pacc);
        const double ptps = (ptot > 0.0) ? (double(profile_.prefill_tokens) * 1000.0 / ptot) : 0.0;
        std::fprintf(out,
                     "  Prefill Profile (%llu chunks, %llu toks): "
                     "Attn=%.2f | Engram=%.2f | Shared_FFN=%.2f | Routed_MoE=%.2f (t128=%llu,t256=%llu) | "
                     "MTP_Seed=%.2f | LM_Head=%.2f | HCCL=%.2f | Host/Meta=%.2f | TOTAL=%.2f ms (%.1f tok/s)\n",
                     (unsigned long long)profile_.prefill_calls,
                     (unsigned long long)profile_.prefill_tokens,
                     profile_.prefill_attn_ms,
                     profile_.prefill_engram_ms,
                     profile_.prefill_shared_ffn_ms,
                     profile_.prefill_routed_moe_ms,
                     (unsigned long long)profile_.prefill_moe_tiles_128,
                     (unsigned long long)profile_.prefill_moe_tiles_256,
                     profile_.prefill_mtp_seed_ms,
                     profile_.prefill_lm_head_ms,
                     profile_.prefill_hccl_ms,
                     phost,
                     ptot,
                     ptps);
    }
    std::fflush(out);
}

namespace {

struct alignas(64) FastArShmArena {
    static constexpr uint64_t kMagic = 0x4453563446415231ull;  // "DSV4FAR1"
    static constexpr uint32_t kCapR = 8u;
    static constexpr uint32_t kMaxRanks = 4u;
    struct alignas(64) SeqSlot {
        std::atomic<uint64_t> v;
    };
    struct alignas(64) OkSlot {
        std::atomic<uint32_t> v;
    };
    alignas(64) std::atomic<uint64_t> magic;
    alignas(64) std::atomic<uint32_t> world_size;
    alignas(64) std::atomic<uint32_t> joined_cnt;
    alignas(64) std::atomic<uint32_t> all_ok;
    SeqSlot ready_seq[kMaxRanks];
    SeqSlot done_seq[kMaxRanks];
    OkSlot map_ok[kMaxRanks];
    alignas(4096) uint16_t send_buf[kMaxRanks][kCapR * Dsv41Dims::H];
    alignas(4096) uint16_t recv_buf[kCapR * Dsv41Dims::H];
    alignas(4096) float argmax_val[kMaxRanks][kCapR];
    alignas(4096) int32_t argmax_id[kMaxRanks][kCapR];
};

inline void fast_ar_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
}

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vl")))
static void fast_ar_sum4_bf16_avx512(const uint16_t* __restrict r0,
                                     const uint16_t* __restrict r1,
                                     const uint16_t* __restrict r2,
                                     const uint16_t* __restrict r3,
                                     uint16_t* __restrict dst,
                                     size_t n) noexcept {
    const __m512i v_bias = _mm512_set1_epi32(0x7fff);
    const __m512i v_one = _mm512_set1_epi32(1);
#define FAR_LOAD16(PTR)                                                                                 \
    _mm512_castsi512_ps(_mm512_slli_epi32(                                                              \
        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(PTR))), 16))
    size_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        __m512 s = _mm512_add_ps(_mm512_add_ps(FAR_LOAD16(r0 + i), FAR_LOAD16(r1 + i)),
                                 _mm512_add_ps(FAR_LOAD16(r2 + i), FAR_LOAD16(r3 + i)));
        __m512i u = _mm512_castps_si512(s);
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), v_one);
        u = _mm512_add_epi32(u, _mm512_add_epi32(v_bias, lsb));
        u = _mm512_srli_epi32(u, 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm512_cvtepi32_epi16(u));
    }
#undef FAR_LOAD16
    for (; i < n; ++i) {
        auto to_f = [](uint16_t h) -> float {
            const uint32_t u = uint32_t(h) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        float s = to_f(r0[i]) + to_f(r1[i]) + to_f(r2[i]) + to_f(r3[i]);
        uint32_t u;
        std::memcpy(&u, &s, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[i] = static_cast<uint16_t>(u >> 16);
    }
}

__attribute__((target("avx2")))
static void fast_ar_sum4_bf16_avx2(const uint16_t* __restrict r0,
                                   const uint16_t* __restrict r1,
                                   const uint16_t* __restrict r2,
                                   const uint16_t* __restrict r3,
                                   uint16_t* __restrict dst,
                                   size_t n) noexcept {
    const __m256i v_bias = _mm256_set1_epi32(0x7fff);
    const __m256i v_one = _mm256_set1_epi32(1);
#define FAR_LOAD8(PTR)                                                                                  \
    _mm256_castsi256_ps(_mm256_slli_epi32(                                                              \
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(PTR))), 16))
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m256 s = _mm256_add_ps(_mm256_add_ps(FAR_LOAD8(r0 + i), FAR_LOAD8(r1 + i)),
                                 _mm256_add_ps(FAR_LOAD8(r2 + i), FAR_LOAD8(r3 + i)));
        __m256i u = _mm256_castps_si256(s);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), v_one);
        u = _mm256_add_epi32(u, _mm256_add_epi32(v_bias, lsb));
        u = _mm256_srli_epi32(u, 16);
        __m128i lo = _mm256_castsi256_si128(u);
        __m128i hi = _mm256_extracti128_si256(u, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi32(lo, hi));
    }
#undef FAR_LOAD8
    for (; i < n; ++i) {
        auto to_f = [](uint16_t h) -> float {
            const uint32_t u = uint32_t(h) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        float s = to_f(r0[i]) + to_f(r1[i]) + to_f(r2[i]) + to_f(r3[i]);
        uint32_t u;
        std::memcpy(&u, &s, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[i] = static_cast<uint16_t>(u >> 16);
    }
}
#endif

inline void fast_ar_sum4_bf16(const uint16_t* const* __restrict srcs,
                              uint16_t* __restrict dst,
                              size_t n) noexcept {
#if defined(__x86_64__)
    static const bool has_avx512 = __builtin_cpu_supports("avx512f") &&
                                   __builtin_cpu_supports("avx512bw") &&
                                   __builtin_cpu_supports("avx512vl");
    if (has_avx512) {
        fast_ar_sum4_bf16_avx512(srcs[0], srcs[1], srcs[2], srcs[3], dst, n);
        return;
    }
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) {
        fast_ar_sum4_bf16_avx2(srcs[0], srcs[1], srcs[2], srcs[3], dst, n);
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        auto to_f = [](uint16_t h) -> float {
            const uint32_t u = uint32_t(h) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        float s = to_f(srcs[0][i]) + to_f(srcs[1][i]) + to_f(srcs[2][i]) + to_f(srcs[3][i]);
        uint32_t u;
        std::memcpy(&u, &s, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[i] = static_cast<uint16_t>(u >> 16);
    }
}

uint64_t fnv1a_64_str(const std::string& s) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) {
        h ^= uint64_t(c);
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

void Dsv41FullEngine::init_fast_ar_shm() {
    if (!enable_fast_ar_ || world_size_ != 4u || !hccl_ || !rt_) return;
    const size_t bytes = align_up(sizeof(FastArShmArena), 4096ull);
    char shm_name[64];
    std::snprintf(shm_name, sizeof(shm_name), "/dsv41_far_%016llx",
                  static_cast<unsigned long long>(fnv1a_64_str(hccl_rendezvous_)));
    if (rank_ == 0u) {
        ::shm_unlink(shm_name);
        int sfd = ::shm_open(shm_name, O_CREAT | O_RDWR, 0666);
        if (sfd >= 0) {
            if (::ftruncate(sfd, static_cast<off_t>(bytes)) != 0) {
                ::close(sfd);
            } else {
                void* raw = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
                ::close(sfd);
                if (raw != MAP_FAILED) {
                    std::memset(raw, 0, bytes);
                    auto* arena = reinterpret_cast<FastArShmArena*>(raw);
                    arena->world_size.store(world_size_, std::memory_order_relaxed);
                    arena->joined_cnt.store(1u, std::memory_order_relaxed);
                    arena->all_ok.store(0u, std::memory_order_relaxed);
                    arena->magic.store(FastArShmArena::kMagic, std::memory_order_release);
                    fast_ar_shm_raw_ = raw;
                    fast_ar_shm_bytes_ = bytes;
                }
            }
        }
    }
    hccl_->barrier();
    if (rank_ != 0u) {
        int sfd = ::shm_open(shm_name, O_RDWR, 0666);
        if (sfd >= 0) {
            void* raw = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
            ::close(sfd);
            if (raw != MAP_FAILED) {
                auto* arena = reinterpret_cast<FastArShmArena*>(raw);
                if (arena->magic.load(std::memory_order_acquire) == FastArShmArena::kMagic &&
                    arena->world_size.load(std::memory_order_acquire) == world_size_) {
                    arena->joined_cnt.fetch_add(1u, std::memory_order_acq_rel);
                    fast_ar_shm_raw_ = raw;
                    fast_ar_shm_bytes_ = bytes;
                } else {
                    ::munmap(raw, bytes);
                }
            }
        }
    }
    auto* arena = reinterpret_cast<FastArShmArena*>(fast_ar_shm_raw_);
    if (arena != nullptr) {
        fast_ar_shm_dev_va_ = rt_->map_host_pcie(fast_ar_shm_raw_, fast_ar_shm_bytes_);
        arena->map_ok[rank_].v.store(fast_ar_shm_dev_va_ != 0ull ? 1u : 0u, std::memory_order_release);
    }
    hccl_->barrier();
    if (rank_ == 0u) {
        if (arena != nullptr) {
            bool ok0 = (arena->joined_cnt.load(std::memory_order_acquire) == world_size_);
            for (uint32_t r = 0u; r < world_size_ && ok0; ++r) {
                if (arena->map_ok[r].v.load(std::memory_order_acquire) == 0u) ok0 = false;
            }
            arena->all_ok.store(ok0 ? 1u : 0u, std::memory_order_release);
        }
        ::shm_unlink(shm_name);
    }
    hccl_->barrier();
    const bool all_ok = (arena != nullptr && arena->all_ok.load(std::memory_order_acquire) == 1u);
    if (!all_ok) {
        destroy_fast_ar_shm();
        return;
    }
    const auto base_u = reinterpret_cast<uintptr_t>(fast_ar_shm_raw_);
    fast_ar_send_va_ = fast_ar_shm_dev_va_ + (reinterpret_cast<uintptr_t>(arena->send_buf[rank_]) - base_u);
    fast_ar_recv_va_ = fast_ar_shm_dev_va_ + (reinterpret_cast<uintptr_t>(arena->recv_buf) - base_u);
    fast_ar_argmax_val_va_ = fast_ar_shm_dev_va_ + (reinterpret_cast<uintptr_t>(arena->argmax_val[rank_]) - base_u);
    fast_ar_argmax_id_va_ = fast_ar_shm_dev_va_ + (reinterpret_cast<uintptr_t>(arena->argmax_id[rank_]) - base_u);
    if (rank_ == 0u) {
        std::printf("[dsv41_engine] 4-Card PCIe-SHM Fast-AR ENABLED (W=%u, R<=%u, va=0x%llx)\n",
                    world_size_, fast_ar_max_r_, static_cast<unsigned long long>(fast_ar_shm_dev_va_));
        std::fflush(stdout);
    }
}

void Dsv41FullEngine::destroy_fast_ar_shm() noexcept {
    if (fast_ar_shm_dev_va_ != 0ull && rt_) {
        rt_->unmap_host_pcie(fast_ar_shm_dev_va_);
        fast_ar_shm_dev_va_ = 0ull;
    }
    fast_ar_send_va_ = 0ull;
    fast_ar_recv_va_ = 0ull;
    fast_ar_argmax_val_va_ = 0ull;
    fast_ar_argmax_id_va_ = 0ull;
    if (fast_ar_shm_raw_ != nullptr) {
        ::munmap(fast_ar_shm_raw_, fast_ar_shm_bytes_);
        fast_ar_shm_raw_ = nullptr;
        fast_ar_shm_bytes_ = 0;
    }
}

void Dsv41FullEngine::fast_ar_all_reduce_bf16(size_t elems) {
    auto* arena = reinterpret_cast<FastArShmArena*>(fast_ar_shm_raw_);
    const uint64_t s = fast_ar_seq_++;
    arena->ready_seq[rank_].v.store(s, std::memory_order_release);
    for (uint32_t r = 0u; r < world_size_; ++r) {
        while (arena->ready_seq[r].v.load(std::memory_order_acquire) < s) fast_ar_cpu_relax();
    }
    const size_t chunk = (elems / world_size_) & ~size_t(15u);
    const size_t beg = size_t(rank_) * chunk;
    const size_t cnt = (rank_ + 1u == world_size_) ? (elems - beg) : chunk;
    const uint16_t* srcs[4] = {
        arena->send_buf[0] + beg,
        arena->send_buf[1] + beg,
        arena->send_buf[2] + beg,
        arena->send_buf[3] + beg,
    };
    fast_ar_sum4_bf16(srcs, arena->recv_buf + beg, cnt);
    arena->done_seq[rank_].v.store(s, std::memory_order_release);
    for (uint32_t r = 0u; r < world_size_; ++r) {
        while (arena->done_seq[r].v.load(std::memory_order_acquire) < s) fast_ar_cpu_relax();
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Dsv41FullEngine::fast_ar_all_gather_argmax(uint32_t R, float* all_vals, int32_t* all_ids) {
    auto* arena = reinterpret_cast<FastArShmArena*>(fast_ar_shm_raw_);
    const uint64_t s = fast_ar_seq_++;
    arena->ready_seq[rank_].v.store(s, std::memory_order_release);
    for (uint32_t r = 0u; r < world_size_; ++r) {
        while (arena->ready_seq[r].v.load(std::memory_order_acquire) < s) fast_ar_cpu_relax();
    }
    for (uint32_t rk = 0u; rk < world_size_; ++rk) {
        std::memcpy(all_vals + size_t(rk) * R, arena->argmax_val[rk], size_t(R) * sizeof(float));
        std::memcpy(all_ids + size_t(rk) * R, arena->argmax_id[rk], size_t(R) * sizeof(int32_t));
    }
    arena->done_seq[rank_].v.store(s, std::memory_order_release);
    for (uint32_t r = 0u; r < world_size_; ++r) {
        while (arena->done_seq[r].v.load(std::memory_order_acquire) < s) fast_ar_cpu_relax();
    }
}

void Dsv41FullEngine::init_hbm_buffers() {
    const synDeviceId dev = rt_->device_id();
    auto alloc = [&](uint64_t bytes) -> DeviceMem {
        const uint64_t aligned = align_up(std::max<uint64_t>(bytes, 4096ull), 4096ull);
        total_hbm_allocated_ += aligned;
        return DeviceMem(dev, aligned);
    };

    // Size global KV pool cleanly inside HBM headroom using power-of-2 virtual units (16,384 tok/unit):
    //   Cost per token across all 4 pools (BF16 KV + BF16 idx_k):
    //     3 * (0.5 * (1024 + 256)) + 1 * (1024 + 256) = 3,200 B/token (~50.0 MiB per 16K unit).
    //   Asymmetric default (EP4_DIRECT_ASYMMETRIC_KV != "0" and max_seq_len >= 16384):
    //     slot 0 = up to 1,048,576 (1M, 64 units = 3.125 GiB)
    //     slot 1 = up to   131,072 (128K, 8 units = 0.391 GiB)
    //     remaining budget distributed across slots 2..B-1 in two tiers:
    //       Tier 1: lift ALL slots 2..B-1 up to 65,536 (64K, 4 units)
    //       Tier 2: lift slots 2..B-1 in order up to 131,072 (128K, 8 units)
    //     -> Default 7680 MiB (153 units) with B=16:
    //        slot0=1M, slots 1..7=128K (8 concurrent 128K+ slots/pod!), slots 8..15=64K
    //        = 152 units (7.42 GiB KV, total_hbm ~90.65/94.62 GiB, +3.97 GiB headroom!).
    uint64_t kv_budget_mib = 7680ull;  // 7.5 GiB safe default on 96 GiB Gaudi2 (~4 GiB HBM headroom)
    if (const char* env = std::getenv("EP4_DIRECT_KV_BUDGET_MIB"); env && *env) {
        const long long v = std::atoll(env);
        if (v >= 256) kv_budget_mib = static_cast<uint64_t>(v);
    }
    uint32_t slot0_max_units = 64u;  // Default 1M (64 x 16K units); set EP4_DIRECT_SLOT0_MAX_TOK=131072 for 16 x 128K/pod!
    if (const char* env = std::getenv("EP4_DIRECT_SLOT0_MAX_TOK"); env && *env) {
        const long long v = std::atoll(env);
        if (v >= 16384) slot0_max_units = std::max<uint32_t>(1u, static_cast<uint32_t>(v / 16384ll));
    }
    const uint64_t kv_budget_bytes = kv_budget_mib * 1024ull * 1024ull;
    const uint32_t B = std::max<uint32_t>(1u, max_batch_);
    const char* asym_env = std::getenv("EP4_DIRECT_ASYMMETRIC_KV");
    const bool use_asym = (asym_env == nullptr || *asym_env == '\0' || std::strcmp(asym_env, "0") != 0);
    constexpr uint32_t kUnitTok = 16384u;
    const uint64_t unit_bytes = uint64_t(kUnitTok) * 3200ull;  // 52,428,800 B (~50 MiB)
    const uint32_t budget_units = static_cast<uint32_t>(kv_budget_bytes / unit_bytes);
    const uint32_t max_seq_units = max_seq_len_cfg_ / kUnitTok;

    slot_kv_caps_.assign(B, 0u);
    slot_unit_base_.assign(B, 0u);
    slot_comp_unit_base_.assign(B, 0u);
    uint32_t unit_tok = kUnitTok;

    if (enable_kv_offload_ && max_seq_units >= 1u) {
        // Host-RAM K6-Selective `comp_kv`-in-RAM Offload:
        //   - Each slot keeps a 1-unit (16K-tok) HBM ring in `global_comp_kv_hbm_` (40 MiB/slot) for fast short-ctx
        //     & writeback staging, while ALL cold `comp_kv` pages live in `PagedKvOffloadManager` Host RAM!
        //   - `global_idx_k_hbm_` stays 100% HBM-resident at only 640 B/tok (10 MiB / 16K unit -> 5x concurrency!).
        const uint64_t comp_ring_bytes = uint64_t(B) * uint64_t(kUnitTok) * 2560ull;
        const uint64_t idx_budget_bytes = (kv_budget_bytes > comp_ring_bytes) ? (kv_budget_bytes - comp_ring_bytes) : (64ull << 20);
        const uint64_t idx_unit_bytes = uint64_t(kUnitTok) * 640ull;  // 10.0 MiB / 16K unit
        const uint32_t idx_units_tot = std::max<uint32_t>(B, static_cast<uint32_t>(idx_budget_bytes / idx_unit_bytes));
        const uint32_t units_per_slot = std::min<uint32_t>(max_seq_units, std::max<uint32_t>(1u, idx_units_tot / B));
        uint32_t u_cur = 0;
        for (uint32_t s = 0; s < B; ++s) {
            slot_unit_base_[s] = u_cur;
            slot_comp_unit_base_[s] = s;
            slot_kv_caps_[s] = units_per_slot * kUnitTok;
            u_cur += units_per_slot;
        }
        total_kv_units_ = u_cur;
        total_comp_kv_units_ = B;
        slot_kv_cap_ = slot_kv_caps_[0];

        PagedKvOffloadConfig ocfg{};
        ocfg.max_batch = B;
        ocfg.max_seq_len = slot_kv_cap_;
        ocfg.page_tokens = kUnitTok;
        ocfg.hbm_hot_pages = B;
        uint64_t ram_gib = 64ull;
        if (const char* env = std::getenv("EP4_DIRECT_KV_OFFLOAD_RAM_GIB"); env && *env) {
            const long long v = std::atoll(env);
            if (v >= 2) ram_gib = static_cast<uint64_t>(v);
        }
        ocfg.ram_budget_bytes = ram_gib << 30;
        if (const char* env = std::getenv("EP4_DIRECT_KV_OFFLOAD_THREADS"); env && *env) {
            const int v = std::atoi(env);
            if (v >= 1 && v <= 64) ocfg.gather_threads = static_cast<uint32_t>(v);
        }
        kv_offload_mgr_ = std::make_unique<PagedKvOffloadManager>(ocfg);
        if (rank_ == 0) {
            std::fprintf(stderr,
                         "[dsv41_engine] Host-RAM KV Offload ENABLED: %u slots x %uK ctx (idx_k HBM=%u units, "
                         "comp_kv HBM ring=%u units, RAM budget=%llu GiB, threads=%u)\n",
                         B, slot_kv_cap_ / 1024u, total_kv_units_, total_comp_kv_units_,
                         static_cast<unsigned long long>(ram_gib), ocfg.gather_threads);
        }
    } else if (use_asym && max_seq_units >= 1u && budget_units >= B) {
        std::vector<uint32_t> slot_units(B, 1u);
        uint32_t rem = budget_units - B;
        if (B == 1u) {
            const uint32_t want0 = std::min<uint32_t>(max_seq_units, slot0_max_units);
            const uint32_t add0 = std::min<uint32_t>(want0 - 1u, rem);
            slot_units[0] += add0;
            rem -= add0;
        } else {
            // Reserve up to 128K (8 units) for slot 1 if budget allows, and up to slot0_max_units (default 1M) for slot 0!
            const uint32_t want1 = std::min<uint32_t>(max_seq_units, 8u);
            const uint32_t add1 = (want1 > 1u) ? std::min<uint32_t>(want1 - 1u, rem) : 0u;
            slot_units[1] += add1;
            rem -= add1;

            const uint32_t want0 = std::min<uint32_t>(max_seq_units, slot0_max_units);
            const uint32_t add0 = (want0 > 1u) ? std::min<uint32_t>(want0 - 1u, rem) : 0u;
            slot_units[0] += add0;
            rem -= add0;

            // Tier 1: distribute remaining budget round-robin to lift all slots 2..B-1 up to 64K (4 units).
            const uint32_t tier1 = std::min<uint32_t>(max_seq_units, 4u);
            while (rem > 0u) {
                bool progressed = false;
                for (uint32_t s = 2u; s < B && rem > 0u; ++s) {
                    if (slot_units[s] < tier1) {
                        slot_units[s] += 1u;
                        rem -= 1u;
                        progressed = true;
                    }
                }
                if (!progressed) break;
            }
            // Tier 2: promote slots 2..B-1 in order to full 128K (8 units) while budget permits.
            const uint32_t tier2 = std::min<uint32_t>(max_seq_units, 8u);
            for (uint32_t s = 2u; s < B && rem > 0u; ++s) {
                if (slot_units[s] < tier2) {
                    const uint32_t need = tier2 - slot_units[s];
                    if (rem >= need) {
                        slot_units[s] += need;
                        rem -= need;
                    } else {
                        break;
                    }
                }
            }
        }
        uint32_t u_cur = 0;
        for (uint32_t s = 0; s < B; ++s) {
            slot_unit_base_[s] = u_cur;
            slot_comp_unit_base_[s] = u_cur;
            slot_kv_caps_[s] = slot_units[s] * kUnitTok;
            u_cur += slot_units[s];
        }
        total_kv_units_ = u_cur;
        total_comp_kv_units_ = u_cur;
        slot_kv_cap_ = slot_kv_caps_[0];
    } else {
        const uint64_t max_tokens_by_budget = (kv_budget_bytes / B) / 3200ull;
        uint32_t cap = static_cast<uint32_t>(std::min<uint64_t>(max_seq_len_cfg_, max_tokens_by_budget));
        cap = std::max<uint32_t>(2048u, (cap / 256u) * 256u);
        unit_tok = cap;
        for (uint32_t s = 0; s < B; ++s) {
            slot_unit_base_[s] = s;
            slot_comp_unit_base_[s] = s;
            slot_kv_caps_[s] = cap;
        }
        total_kv_units_ = B;
        total_comp_kv_units_ = B;
        slot_kv_cap_ = cap;
    }
    max_rope_seq_ = std::max<uint32_t>(slot_kv_cap_ + 512u, 65536u);

    // 1. LUTs & dummy hot map in HBM
    const auto fp4_lut = build_fp4_lut();
    fp4_lut_hbm_ = alloc(fp4_lut.size() * sizeof(uint32_t));
    rt_->upload_sync(fp4_lut.data(), fp4_lut_hbm_.addr(), fp4_lut.size() * sizeof(uint32_t));

    const auto eng_lut = build_engram_lut();
    engram_lut_hbm_ = alloc(eng_lut.size() * sizeof(int32_t));
    rt_->upload_sync(eng_lut.data(), engram_lut_hbm_.addr(), eng_lut.size() * sizeof(int32_t));

    std::vector<int32_t> neg1(Dsv41Dims::N_ROUTED_EXPERTS, -1);
    dummy_hot_map_hbm_ = alloc(neg1.size() * sizeof(int32_t));
    rt_->upload_sync(neg1.data(), dummy_hot_map_hbm_.addr(), neg1.size() * sizeof(int32_t));

    // 2. Both RoPE tables: Base theta=10000 (L0/L1/MTP) & YaRN theta=160000 (L2..L39)
    std::vector<float> bcos, bsin, ycos, ysin;
    build_yarn_rope_tables(max_rope_seq_, 64, 0, 10000.0f, 1.0f, 32.0f, 1.0f, bcos, bsin);
    build_yarn_rope_tables(max_rope_seq_, 64, 65536, 160000.0f, 16.0f, 32.0f, 1.0f, ycos, ysin);
    rope_base_cos_hbm_ = alloc(bcos.size() * sizeof(float));
    rope_base_sin_hbm_ = alloc(bsin.size() * sizeof(float));
    rope_yarn_cos_hbm_ = alloc(ycos.size() * sizeof(float));
    rope_yarn_sin_hbm_ = alloc(ysin.size() * sizeof(float));
    rt_->upload_sync(bcos.data(), rope_base_cos_hbm_.addr(), bcos.size() * sizeof(float));
    rt_->upload_sync(bsin.data(), rope_base_sin_hbm_.addr(), bsin.size() * sizeof(float));
    rt_->upload_sync(ycos.data(), rope_yarn_cos_hbm_.addr(), ycos.size() * sizeof(float));
    rt_->upload_sync(ysin.data(), rope_yarn_sin_hbm_.addr(), ysin.size() * sizeof(float));

    // 3. Sliding-Window KV rings: [40 backbone + 3 MTP, max_batch, 256, 512] BF16
    win_slot_bytes_ = uint64_t(Dsv41Topology::kWindowBufCap) * Dsv41Dims::KV_DIM * 2ull;
    win_layer_bytes_ = uint64_t(max_batch_) * win_slot_bytes_;
    backbone_win_kv_hbm_ = alloc(uint64_t(Dsv41Topology::kNumBackboneLayers) * win_layer_bytes_);
    mtp_win_kv_hbm_ = alloc(uint64_t(Dsv41Topology::kNumMtpLayers) * win_layer_bytes_);

    // 4. 4 Global Compressed KV caches + 4 Indexer K caches (power-of-2 virtual units, 100% contiguous per slot!)
    for (uint32_t p = 0; p < 4; ++p) {
        const uint32_t ratio = (p < 3) ? 2u : 1u;
        const uint32_t u_rows = std::max<uint32_t>(Dsv41Topology::kCompTileW, unit_tok / ratio);
        unit_rows_per_pool_[p] = u_rows;
        comp_cap_per_pool_[p] = std::max<uint32_t>(Dsv41Topology::kCompTileW, slot_kv_cap_ / ratio);
        const uint64_t total_comp_rows_p = uint64_t(total_comp_kv_units_) * u_rows;
        const uint64_t total_idx_rows_p = uint64_t(total_kv_units_) * u_rows;
        global_comp_kv_hbm_[p] = alloc(total_comp_rows_p * Dsv41Dims::KV_DIM * 2ull);
        // +1 chunk guard tail (1.00 MiB) so idx_qk_*_L4096 never reads out of bounds on partial last chunks
        global_idx_k_hbm_[p] = alloc(total_idx_rows_p * Dsv41Topology::kIdxHeadDim * 2ull +
                                     uint64_t(Dsv41Topology::kIdxChunkL) * Dsv41Topology::kIdxHeadDim * 2ull);
    }

    // 5. 3 Ratio-2 Compressor tail rings (L2, L8, L14; max_batch + 1 so last slot is padding trash-can!)
    comp_state_slot_bytes_ = uint64_t(Dsv41Topology::kCompStateLen) * Dsv41Dims::KV_DIM * sizeof(float);
    for (uint32_t p = 0; p < 3; ++p) {
        comp_kv_state_hbm_[p] = alloc(uint64_t(max_batch_ + 1u) * comp_state_slot_bytes_);
        comp_score_state_hbm_[p] = alloc(uint64_t(max_batch_ + 1u) * comp_state_slot_bytes_);
    }

    // 6. Cross-HCCL persistent activation / HC / target / comm / logits buffers
    const uint64_t Rmax = max_bucket_r_;
    x_res_hbm_ = alloc(Rmax * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull);
    pre_mix_hbm_ = alloc(Rmax * Dsv41Dims::HC_MULT * 4ull);
    attn_hc_pre_hbm_ = alloc(Rmax * Dsv41Dims::HC_MULT * 4ull);
    attn_hc_post_hbm_ = alloc(Rmax * Dsv41Dims::HC_MULT * 4ull);
    attn_hc_comb_hbm_ = alloc(Rmax * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull);
    ffn_hc_post_hbm_ = alloc(Rmax * Dsv41Dims::HC_MULT * 4ull);
    ffn_hc_comb_hbm_ = alloc(Rmax * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull);
    for (uint32_t t = 0; t < 3; ++t) {
        target_h_hbm_[t] = alloc(Rmax * Dsv41Dims::H * 2ull);
    }
    comm_send_hbm_ = alloc(Rmax * Dsv41Dims::H * 2ull);
    comm_recv_hbm_ = alloc(Rmax * Dsv41Dims::H * 2ull);
    if (enable_ag4_local_ && world_size_ > 1u) {
        comm_ag4_hbm_ = alloc(uint64_t(world_size_) * 6ull * Dsv41Dims::H * 2ull);
    }
    logits_hbm_ = alloc(Rmax * Dsv41Topology::kVocabShardTp4 * 2ull);
    logits_ag_hbm_ = alloc(uint64_t(world_size_) * Rmax * Dsv41Topology::kVocabShardTp4 * 2ull);
    logits_ag_host_ = HostMem(session_->id(), uint64_t(world_size_) * Rmax * Dsv41Topology::kVocabShardTp4 * 2ull);
    argmax_val_hbm_ = alloc(Rmax * 4ull);
    argmax_id_hbm_ = alloc(Rmax * 4ull);
    ag_val_hbm_ = alloc(uint64_t(world_size_) * Rmax * 4ull);
    ag_id_hbm_ = alloc(uint64_t(world_size_) * Rmax * 4ull);

    // 7. General-path / K6 / Engram HBM staging
    // 2*Rmax rows for multi-slot per-span bucket padding safety (zero/safe-pad initialized once at init!).
    q_all_hbm_ = alloc(2ull * Rmax * Dsv41Dims::QB_DIM * 2ull);
    o_bf16_hbm_ = alloc(2ull * Rmax * Dsv41Dims::QB_DIM * 2ull);
    {
        std::vector<uint16_t> zeros_qo(size_t(2u * Rmax) * Dsv41Dims::QB_DIM, 0u);
        const std::array<DirectRuntime::UploadSpan, 4> qo_ups = {{
            {zeros_qo.data(), q_all_hbm_.addr(), zeros_qo.size() * sizeof(uint16_t)},
            {zeros_qo.data(), o_bf16_hbm_.addr(), zeros_qo.size() * sizeof(uint16_t)},
            {zeros_qo.data(), comm_send_hbm_.addr(), size_t(Rmax) * Dsv41Dims::H * sizeof(uint16_t)},
            {zeros_qo.data(), comm_recv_hbm_.addr(), size_t(Rmax) * Dsv41Dims::H * sizeof(uint16_t)},
        }};
        rt_->upload_batch_sync(qo_ups);
    }
    comp_kv_f32_hbm_ = alloc(Rmax * Dsv41Dims::KV_DIM * 4ull);
    comp_sc_f32_hbm_ = alloc(Rmax * Dsv41Dims::KV_DIM * 4ull);
    comp_lat_hbm_ = alloc(Rmax * Dsv41Dims::KV_DIM * 2ull);
    comp_valid_hbm_ = alloc(Rmax * 4ull);
    // 2*Rmax rows for idx_q/idx_w/idx_topk so multi-slot per-span bucket padding never reads/writes out of bounds!
    idx_q_hbm_ = alloc(2ull * Rmax * Dsv41Dims::IDX_Q_DIM * 2ull);
    idx_w_hbm_ = alloc(2ull * Rmax * Dsv41Topology::kIdxHeads * 2ull);
    idx_dots_hbm_ = alloc(Rmax * Dsv41Topology::kIdxHeads * Dsv41Topology::kIdxChunkL * 2ull);
    // Size max_idx_L_ dynamically from comp_cap_per_pool_[3] (== slot_kv_cap_, covering full 131K+ ratio-1 & ratio-2!)
    max_idx_chunks_ = std::max<uint32_t>(
        1u, (comp_cap_per_pool_[3] + Dsv41Topology::kIdxChunkL - 1u) / Dsv41Topology::kIdxChunkL);
    max_idx_L_ = max_idx_chunks_ * Dsv41Topology::kIdxChunkL;
    idx_scores_hbm_ = alloc(Rmax * uint64_t(max_idx_L_) * 2ull);
    idx_meta_hbm_ = alloc(Rmax * uint64_t(dk::k6_threshold_emit::metadata_cols(max_idx_L_)) * 4ull);
    idx_topk_hbm_ = alloc(2ull * Rmax * Dsv41Topology::kCompTileW * 4ull);
    idx_valid_len_hbm_ = alloc(Rmax * 4ull);
    idx_chunk_vlen_hbm_ = alloc(uint64_t(max_idx_chunks_) * Rmax * 4ull);
    idx_l20_cand_bits_hbm_ = alloc(2ull * Rmax * 4096ull * 4ull);  // Full 1M (131,072 blocks = 4096 u32/row!)
    idx_l20_cand_hdr_hbm_ = alloc(2ull * Rmax * 64ull * 4ull);
    if (enable_kv_offload_) {
        kv_offload_sel_kv_host_ = HostMem(session_->id(), Rmax * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 2ull);
        kv_offload_sel_mask_host_ = HostMem(session_->id(), Rmax * Dsv41Topology::kCompTileW * 2ull);
        kv_offload_topk_host_ = HostMem(session_->id(), Rmax * Dsv41Topology::kCompTileW * 4ull);
        kv_offload_comp_mirror_host_ = HostMem(session_->id(), Rmax * Dsv41Dims::KV_DIM * 2ull);
    }
    sel_kv_hbm_ = alloc(2ull * Rmax * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 2ull);
    sel_mask_hbm_ = alloc(2ull * Rmax * Dsv41Topology::kCompTileW * 2ull);
    {
        std::vector<int32_t> neg1_tk(size_t(2u * Rmax) * Dsv41Topology::kCompTileW, -1);
        std::vector<uint16_t> zeros_sel_kv(size_t(2u * Rmax) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM, 0u);
        std::vector<uint16_t> neginf_sel_mask(size_t(2u * Rmax) * Dsv41Topology::kCompTileW, kBf16NegInf);
        const std::array<DirectRuntime::UploadSpan, 3> sel_ups = {{
            {neg1_tk.data(), idx_topk_hbm_.addr(), neg1_tk.size() * sizeof(int32_t)},
            {zeros_sel_kv.data(), sel_kv_hbm_.addr(), zeros_sel_kv.size() * sizeof(uint16_t)},
            {neginf_sel_mask.data(), sel_mask_hbm_.addr(), neginf_sel_mask.size() * sizeof(uint16_t)},
        }};
        rt_->upload_batch_sync(sel_ups);
    }
    engram_packed_hbm_ = alloc(Rmax * EngramDims::kHashCols * EngramDims::kPackedRowBytes);
    engram_tok_mask_hbm_ = alloc(Rmax * 4ull);

    // 7b. Pre-converted BF16 mHC projection weights + contiguous scale/base tables for zero-patch HCCL-overlapped
    //     direct_hc_proj_sinkhorn (and optional MME hc_proj_bf16 for prefill/MTP).
    if (loader_) {
        auto hc_dir_ok = [&](uint32_t R) {
            return fs::is_directory(fs::path(desc_dir_) / ("hc_proj_bf16_R" + std::to_string(R)));
        };
        constexpr size_t kElemsPerLayer = size_t(24u) * 4u * Dsv41Dims::H;  // 491,520
        const uint32_t nl = static_cast<uint32_t>(resident_.weights.layers.size());
        if (nl > 0u) {
            bool all_ok = true;
            for (uint32_t li = 0; li < nl && all_ok; ++li) {
                const auto* ea = loader_->find_entry("layers." + std::to_string(li) + ".hc_attn_fn");
                const auto* ef = loader_->find_entry("layers." + std::to_string(li) + ".hc_ffn_fn");
                if (!ea || !ef || ea->nbytes != kElemsPerLayer * sizeof(float) ||
                    ef->nbytes != kElemsPerLayer * sizeof(float)) {
                    all_ok = false;
                }
            }
            if (all_ok) {
                const uint64_t tot_bytes = uint64_t(nl) * kHcFnBf16LayerBytes;
                hc_attn_fn_bf16_hbm_ = alloc(tot_bytes);
                hc_ffn_fn_bf16_hbm_ = alloc(tot_bytes);
                hc_attn_scale_all_hbm_ = alloc(uint64_t(nl) * 3ull * 4ull);
                hc_attn_base_all_hbm_ = alloc(uint64_t(nl) * 24ull * 4ull);
                hc_ffn_scale_all_hbm_ = alloc(uint64_t(nl) * 3ull * 4ull);
                hc_ffn_base_all_hbm_ = alloc(uint64_t(nl) * 24ull * 4ull);
                hc_attn_lid_hbm_ = alloc(8ull);
                hc_ffn_lid_hbm_ = alloc(8ull);
                hc_raw_mixes_hbm_ = alloc(Rmax * 24ull * 4ull);
                hc_rrms_hbm_ = alloc(Rmax * 4ull);

                std::vector<uint16_t> attn_bf16(size_t(nl) * kElemsPerLayer);
                std::vector<uint16_t> ffn_bf16(size_t(nl) * kElemsPerLayer);
                std::vector<float> a_sc_all(size_t(nl) * 3u), a_bs_all(size_t(nl) * 24u);
                std::vector<float> f_sc_all(size_t(nl) * 3u), f_bs_all(size_t(nl) * 24u);
                for (uint32_t li = 0; li < nl; ++li) {
                    const auto* sa = static_cast<const float*>(
                        loader_->host_ptr("layers." + std::to_string(li) + ".hc_attn_fn"));
                    const auto* sf = static_cast<const float*>(
                        loader_->host_ptr("layers." + std::to_string(li) + ".hc_ffn_fn"));
                    uint16_t* da = attn_bf16.data() + size_t(li) * kElemsPerLayer;
                    uint16_t* df = ffn_bf16.data() + size_t(li) * kElemsPerLayer;
                    for (size_t k = 0; k < kElemsPerLayer; ++k) {
                        da[k] = f32_to_bf16_rne(sa[k]);
                        df[k] = f32_to_bf16_rne(sf[k]);
                    }
                    std::memcpy(a_sc_all.data() + size_t(li) * 3u,
                                loader_->host_ptr("layers." + std::to_string(li) + ".hc_attn_scale"), 3u * sizeof(float));
                    std::memcpy(a_bs_all.data() + size_t(li) * 24u,
                                loader_->host_ptr("layers." + std::to_string(li) + ".hc_attn_base"), 24u * sizeof(float));
                    std::memcpy(f_sc_all.data() + size_t(li) * 3u,
                                loader_->host_ptr("layers." + std::to_string(li) + ".hc_ffn_scale"), 3u * sizeof(float));
                    std::memcpy(f_bs_all.data() + size_t(li) * 24u,
                                loader_->host_ptr("layers." + std::to_string(li) + ".hc_ffn_base"), 24u * sizeof(float));
                }
                const std::array<int32_t, 2> lid0 = {0, static_cast<int32_t>(nl)};
                const std::array<DirectRuntime::UploadSpan, 8> hc_ups = {{
                    {attn_bf16.data(), hc_attn_fn_bf16_hbm_.addr(), tot_bytes},
                    {ffn_bf16.data(), hc_ffn_fn_bf16_hbm_.addr(), tot_bytes},
                    {a_sc_all.data(), hc_attn_scale_all_hbm_.addr(), a_sc_all.size() * sizeof(float)},
                    {a_bs_all.data(), hc_attn_base_all_hbm_.addr(), a_bs_all.size() * sizeof(float)},
                    {f_sc_all.data(), hc_ffn_scale_all_hbm_.addr(), f_sc_all.size() * sizeof(float)},
                    {f_bs_all.data(), hc_ffn_base_all_hbm_.addr(), f_bs_all.size() * sizeof(float)},
                    {lid0.data(), hc_attn_lid_hbm_.addr(), sizeof(lid0)},
                    {lid0.data(), hc_ffn_lid_hbm_.addr(), sizeof(lid0)},
                }};
                rt_->upload_batch_sync(hc_ups);
                has_hc_fn_bf16_ = true;
            }
        }
        const uint32_t n_mtp = static_cast<uint32_t>(resident_.weights.mtp.size());
        if (n_mtp >= Dsv41Topology::kNumMtpLayers && hc_dir_ok(Dsv41Topology::kDsparkBlockSize)) {
            bool all_mtp_ok = true;
            for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers && all_mtp_ok; ++st) {
                const auto* ea = loader_->find_entry("mtp." + std::to_string(st) + ".hc_attn_fn");
                const auto* ef = loader_->find_entry("mtp." + std::to_string(st) + ".hc_ffn_fn");
                if (!ea || !ef || ea->nbytes != kElemsPerLayer * sizeof(float) ||
                    ef->nbytes != kElemsPerLayer * sizeof(float)) {
                    all_mtp_ok = false;
                }
            }
            if (all_mtp_ok) {
                const uint64_t tot_bytes = uint64_t(Dsv41Topology::kNumMtpLayers) * kHcFnBf16LayerBytes;
                mtp_hc_attn_fn_bf16_hbm_ = alloc(tot_bytes);
                mtp_hc_ffn_fn_bf16_hbm_ = alloc(tot_bytes);
                std::vector<uint16_t> attn_bf16(size_t(Dsv41Topology::kNumMtpLayers) * kElemsPerLayer);
                std::vector<uint16_t> ffn_bf16(size_t(Dsv41Topology::kNumMtpLayers) * kElemsPerLayer);
                for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers; ++st) {
                    const auto* sa = static_cast<const float*>(
                        loader_->host_ptr("mtp." + std::to_string(st) + ".hc_attn_fn"));
                    const auto* sf = static_cast<const float*>(
                        loader_->host_ptr("mtp." + std::to_string(st) + ".hc_ffn_fn"));
                    uint16_t* da = attn_bf16.data() + size_t(st) * kElemsPerLayer;
                    uint16_t* df = ffn_bf16.data() + size_t(st) * kElemsPerLayer;
                    for (size_t k = 0; k < kElemsPerLayer; ++k) {
                        da[k] = f32_to_bf16_rne(sa[k]);
                        df[k] = f32_to_bf16_rne(sf[k]);
                    }
                }
                const std::array<DirectRuntime::UploadSpan, 2> mtp_hc_ups = {{
                    {attn_bf16.data(), mtp_hc_attn_fn_bf16_hbm_.addr(), tot_bytes},
                    {ffn_bf16.data(), mtp_hc_ffn_fn_bf16_hbm_.addr(), tot_bytes},
                }};
                rt_->upload_batch_sync(mtp_hc_ups);
                has_mtp_hc_fn_bf16_ = true;
            }
        }
    }

    // 8. Step metadata buffers (2*Rmax for rope_pos/masks so multi-slot per-span padding never reads OOB or NaN!)
    token_ids_hbm_ = alloc(Rmax * 4ull);
    rope_pos_hbm_ = alloc(2ull * Rmax * 4ull);
    kv_slots_hbm_ = alloc(Rmax * 2ull * 4ull);
    comp_gpos_r2_hbm_ = alloc(Rmax * 4ull);
    comp_slots_r2_hbm_ = alloc(Rmax * 2ull * 4ull);
    comp_slots_r1_hbm_ = alloc(Rmax * 2ull * 4ull);
    comp_lat_slots_r2_hbm_ = alloc(Rmax * 2ull * 4ull);
    comp_lat_slots_r1_hbm_ = alloc(Rmax * 2ull * 4ull);
    comp_pos_slot_hbm_ = alloc(Rmax * 2ull * 4ull);
    row_batch_idx_hbm_ = alloc(Rmax * 4ull);
    win_mask_hbm_ = alloc(2ull * Rmax * Dsv41Topology::kWindowBufCap * 2ull);
    comp_mask_r2_hbm_ = alloc(2ull * Rmax * Dsv41Topology::kCompTileW * 2ull);
    comp_mask_r1_hbm_ = alloc(2ull * Rmax * Dsv41Topology::kCompTileW * 2ull);
    bslot_win_ids_hbm_ = alloc(32ull * 4ull);
    bslot_unit_ids_hbm_ = alloc(32ull * 4ull);
    bslot_layer_id_hbm_ = alloc(8ull);
    const uint32_t n_bb_layers = static_cast<uint32_t>(resident_.weights.layers.size());
    attn_sink_all_hbm_ = alloc(uint64_t(std::max<uint32_t>(n_bb_layers, 1u)) * Dsv41Dims::N_LOCAL_HEADS * 4ull);
    bslot_cur_sink_hbm_ = alloc(uint64_t(Dsv41Dims::N_LOCAL_HEADS) * 4ull);
    for (uint32_t li = 0; li < n_bb_layers; ++li) {
        const uint64_t sink_bytes = uint64_t(Dsv41Dims::N_LOCAL_HEADS) * 4ull;
        rt_->copy_sync(resident_.weights.layers[li].attn_sink.addr,
                       attn_sink_all_hbm_.addr() + uint64_t(li) * sink_bytes,
                       sink_bytes);
    }
    mtp_bslot_ids_hbm_ = alloc(32ull * 4ull);
    {
        std::vector<int32_t> zero_rpos(size_t(2u * Rmax), 0);
        std::vector<uint16_t> pad_win_mask(size_t(2u * Rmax) * Dsv41Topology::kWindowBufCap, kBf16NegInf);
        for (uint64_t r = 0; r < 2ull * Rmax; ++r) {
            fill_window_mask_row(-1, false, pad_win_mask.data() + size_t(r) * Dsv41Topology::kWindowBufCap);
        }
        std::vector<uint16_t> neginf_comp_mask(size_t(2u * Rmax) * Dsv41Topology::kCompTileW, kBf16NegInf);
        const std::array<DirectRuntime::UploadSpan, 4> init_meta_ups = {{
            {zero_rpos.data(), rope_pos_hbm_.addr(), zero_rpos.size() * sizeof(int32_t)},
            {pad_win_mask.data(), win_mask_hbm_.addr(), pad_win_mask.size() * sizeof(uint16_t)},
            {neginf_comp_mask.data(), comp_mask_r2_hbm_.addr(), neginf_comp_mask.size() * sizeof(uint16_t)},
            {neginf_comp_mask.data(), comp_mask_r1_hbm_.addr(), neginf_comp_mask.size() * sizeof(uint16_t)},
        }};
        rt_->upload_batch_sync(init_meta_ups);
    }

    // 9. MTP HBM buffers (Batched-MTP: sized for batched multi-slot R_mtp up to max_bucket_r_=96!)
    const uint64_t Rmtp = std::max<uint64_t>(max_bucket_r_, Dsv41Topology::kDsparkBlockSize);
    const uint64_t Rmtp_logits = std::max<uint64_t>(Rmtp, uint64_t(Dsv41Topology::kDsparkBlockSize) * kMaxMtpBatchSlots);
    const uint64_t mk_b = std::max<uint64_t>(max_batch_, kMaxMtpBatchSlots);
    if (loader_) {
        const auto* ve = loader_->find_entry("draft_head_32k.vocab_ids");
        if (ve && ve->nbytes == size_t(Dsv41Topology::kDraftVocab) * sizeof(int32_t)) {
            const auto* vp = static_cast<const int32_t*>(loader_->host_ptr("draft_head_32k.vocab_ids"));
            draft_vocab_ids_host_.assign(vp, vp + Dsv41Topology::kDraftVocab);
        }
    }
    mtp_markov_comb_host_ = HostMem(session_->id(), mk_b * Dsv41Topology::kDraftVocab * sizeof(uint16_t));
    mtp_x_res_hbm_ = alloc(Rmtp * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull);
    mtp_pre_mix_hbm_ = alloc(Rmtp * Dsv41Dims::HC_MULT * 4ull);
    mtp_qr_fp8_hbm_ = alloc(Rmtp * Dsv41Dims::Q_LORA * 1ull);
    mtp_qr_s_hbm_ = alloc(Rmtp * 4ull);
    mtp_wob_bf16_hbm_ = alloc(Rmtp * 8192ull * 2ull);
    mtp_draft_logits_hbm_ = alloc(Rmtp_logits * Dsv41Topology::kDraftVocab * 2ull);
    {
        std::vector<uint16_t> zero_dl(size_t(Rmtp_logits) * Dsv41Topology::kDraftVocab, 0u);
        rt_->upload_sync(zero_dl.data(), mtp_draft_logits_hbm_.addr(), zero_dl.size() * sizeof(uint16_t));
    }
    mtp_markov_tok_hbm_ = alloc(mk_b * 4ull);
    mtp_markov_toks_hbm_ = alloc(uint64_t(Dsv41Topology::kDsparkBlockSize + 1u) * 256ull);
    mtp_markov_ids_hbm_ = alloc(uint64_t(Dsv41Topology::kDsparkBlockSize) * 256ull);
    mtp_markov_emb_hbm_ = alloc(mk_b * 256ull * 2ull);
    mtp_markov_bias_hbm_ = alloc(mk_b * Dsv41Topology::kDraftVocab * 2ull);
    mtp_markov_max_hbm_ = alloc(mk_b * 4ull);
    mtp_markov_id_hbm_ = alloc(mk_b * 4ull);
    mtp_mask_hbm_ = alloc(Rmtp * Dsv41Topology::kWindowBufCap * 2ull);
    mtp_pos_hbm_ = alloc(Rmtp * 4ull);
    mtp_kv_slots_hbm_ = alloc(Rmtp * 2ull * 4ull);
}

Dsv41FullEngine::FullMmeBundle Dsv41FullEngine::load_mme_bundle(uint32_t R, bool require_mtp_draft) const {
    FullMmeBundle b;
    b.R = R;
    auto load = [&](const std::string& name) {
        return MmeTemplate::load_dir((fs::path(desc_dir_) / name).string());
    };
    auto exists = [&](const std::string& name) {
        return fs::is_directory(fs::path(desc_dir_) / name);
    };
    const std::string rs = "_R" + std::to_string(R);

    b.wqa_kv = load("wqa_kv" + rs);
    b.wqb = load("wqb" + rs);
    b.wqb_idx = load("wqb_idx" + rs);
    b.woa_1g = load("woa_1g" + rs);
    b.wob = load("wob" + rs);
    b.mla_qk_w256 = load("mla_qk_bf16" + rs + "_W256");
    b.mla_pv_w256 = load("mla_pv_bf16" + rs + "_W256");
    b.mla_qk_w512 = load("mla_qk_bf16" + rs + "_W512");
    b.mla_pv_w512 = load("mla_pv_bf16" + rs + "_W512");
    b.router = load("router" + rs);
    b.shared_w13 = load("shared_w13" + rs);
    b.shared_w2 = load("shared_w2" + rs);
    b.engram_wkv = load("engram_wkv" + rs);
    b.comp_wkv_f32 = load("comp_wkv_f32" + rs);
    b.comp_wkv_bf16 = load("comp_wkv_bf16" + rs);
    b.idx_wk = load("idx_wk" + rs);
    b.idx_wproj = load("idx_wproj" + rs);
    b.lm_head_bf16 = load("lm_head_tp4_bf16" + rs);
    b.mtp_main_proj = load("mtp_main_proj" + rs);

    if (exists("mla_sel_qk_bf16" + rs + "_W512") && exists("mla_sel_pv_bf16" + rs + "_W512") &&
        exists("idx_qk" + rs + "_L4096")) {
        b.has_sel_mla = true;
        b.mla_sel_qk_w512 = load("mla_sel_qk_bf16" + rs + "_W512");
        b.mla_sel_pv_w512 = load("mla_sel_pv_bf16" + rs + "_W512");
        b.idx_qk_l4096 = load("idx_qk" + rs + "_L4096");
    }
    if (require_mtp_draft) {
        b.has_mtp_draft = true;
        b.mtp_wob = load("mtp_wob" + rs);
        b.mtp_router = load("mtp_router" + rs);
        b.draft_head_32k_bf16 = load("draft_head_32k_bf16" + rs);
    }
    if (std::getenv("EP4_DIRECT_HC_MODE0") == nullptr && exists("hc_proj_bf16" + rs)) {
        b.has_hc_proj_bf16 = true;
        b.hc_proj_bf16 = load("hc_proj_bf16" + rs);
    }
    if (!require_mtp_draft) {
        auto try_add_bslot = [&](uint32_t B_cand, uint32_t rps) {
            const uint32_t M_dim = rps * Dsv41Dims::N_LOCAL_HEADS;
            const std::string tag = "_B" + std::to_string(B_cand) + "_M" + std::to_string(M_dim);
            if (exists("mla_bslot_qk_bf16" + tag + "_W256") &&
                exists("mla_bslot_pv_bf16" + tag + "_W256") &&
                exists("mla_bslot_qk_bf16" + tag + "_W512") &&
                exists("mla_bslot_pv_bf16" + tag + "_W512")) {
                FullMmeBundle::BslotMmeSet ms;
                ms.B = B_cand;
                ms.rows_per_slot = rps;
                ms.qk_w256 = load("mla_bslot_qk_bf16" + tag + "_W256");
                ms.pv_w256 = load("mla_bslot_pv_bf16" + tag + "_W256");
                ms.qk_w512 = load("mla_bslot_qk_bf16" + tag + "_W512");
                ms.pv_w512 = load("mla_bslot_pv_bf16" + tag + "_W512");
                b.bslot_mme_sets.push_back(std::move(ms));
                b.bslot_B = std::max(b.bslot_B, B_cand);
            }
        };
        if (R == 6u) {
            try_add_bslot(2u, 1u);
            try_add_bslot(4u, 1u);
            try_add_bslot(6u, 1u);
        } else if (R == 16u) {
            try_add_bslot(2u, 6u);
            try_add_bslot(8u, 1u);
            try_add_bslot(16u, 1u);
        } else if (R == 24u) {
            try_add_bslot(4u, 6u);
        } else if (R == 48u) {
            try_add_bslot(8u, 6u);
        } else if (R == 96u) {
            try_add_bslot(16u, 6u);
        }
    } else {
        const uint32_t mtp_bslot_B =
            (R == 96u) ? 16u : ((R == 48u) ? 8u : ((R == 20u) ? 4u : ((R == 16u) ? 2u : 0u)));
        if (mtp_bslot_B > 0u) {
            const std::string bs = "_B" + std::to_string(mtp_bslot_B);
            if (exists("mla_bslot_qk_bf16" + bs + "_M80_W256") &&
                exists("mla_bslot_pv_bf16" + bs + "_M80_W256")) {
                b.has_mtp_bslot_mla = true;
                b.bslot_B = mtp_bslot_B;
                b.mtp_bslot_qk_w256 = load("mla_bslot_qk_bf16" + bs + "_M80_W256");
                b.mtp_bslot_pv_w256 = load("mla_bslot_pv_bf16" + bs + "_M80_W256");
            }
        }
    }
    return b;
}

// =============================================================================
// DirectPlan Builders (All Verified Against kernel_abi.hpp & HW-LUT Rule)
// =============================================================================

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_embed(uint32_t R,
                                                              uint64_t tok_hbm,
                                                              uint64_t x_res_hbm,
                                                              uint64_t pre_mix_hbm) {
    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    const uint32_t n_parts = (R <= 6) ? 4u : 1u;
    const dk::embed_hc_init::Srfs srfs{
        dk::embed_hc_init::kFlagWriteIdentityPreMix | dk::embed_hc_init::kFlagClampOobZero,
        n_parts,
    };
    const auto sw = srfs.words();
    const std::array<DirectTpcTensor, 4> t = {
        make_t2(resident_.weights.embed.embed.addr, DType::BF16, Dsv41Dims::H, Dsv41Topology::kVocabSize),
        make_t1(tok_hbm, DType::I32, R),
        make_t3(x_res_hbm, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
        make_t2(pre_mix_hbm, DType::F32, Dsv41Dims::HC_MULT, R),
    };
    add_spec_tpc(*plan,
                 kernels_->get(dk::embed_hc_init::kSpec),
                 dk::embed_hc_init::kSpec,
                 t,
                 sw,
                 dk::embed_hc_init::grid(R, n_parts),
                 -1,
                 0,
                 -1);
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_engram(const BucketRuntime& br, uint32_t layer_id) {
    const auto& lw = resident_.weights.layers.at(layer_id);
    const auto& S = br.sram;
    const uint32_t R = br.R;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. direct_engram_decode (HW-LUT small_vlm = 1!): [264, 24*R] U8 -> [256, 24*R] BF16 (== [6144, R]!)
    const int s_dec = sb.alloc();
    {
        const uint32_t n_rows = R * EngramDims::kHashCols;
        const std::array<DirectTpcTensor, 3> t = {
            make_t2(engram_packed_hbm_.addr(), DType::U8, EngramDims::kPackedRowBytes, n_rows),
            make_t1(engram_lut_hbm_.addr(), DType::I32, 256),
            make_t2(S.eng_dec, DType::BF16, EngramDims::kHeadDim, n_rows),
        };
        const dk::engram_decode::Srfs srfs{};
        const auto sw = srfs.words();
        sb.add(s_dec,
               add_spec_tpc(*plan,
                            kernels_->get(dk::engram_decode::kSpec),
                            dk::engram_decode::kSpec,
                            t,
                            sw,
                            dk::engram_decode::grid(n_rows),
                            -1,
                            0,
                            s_dec));
    }

    // 2. Dynamic FP8 quant without RMSNorm: direct_aux_ops Mode 1 (pow2_scale!)
    const int s_q = sb.alloc();
    {
        const uint64_t isa = kernels_->get("direct_aux_ops");
        const std::array<DirectTpcTensor, 7> t = {
            make_t2(S.eng_dec, DType::BF16, EngramDims::kConcatDim, R),
            make_t2(S.eng_fp8, DType::F8, EngramDims::kConcatDim, R),
            make_t2(S.eng_s, DType::F32, 1, R),
            make_t1(engram_tok_mask_hbm_.addr(), DType::I32, R),
            make_t1(engram_tok_mask_hbm_.addr(), DType::I32, R),
            make_t1(engram_tok_mask_hbm_.addr(), DType::I32, R),
            make_t1(engram_tok_mask_hbm_.addr(), DType::I32, R),
        };
        const std::array<uint32_t, 2> srfs = {1u /*mode=quant*/, 1u /*pow2*/};
        plan->add_tpc(isa, t, srfs, R, active_tpc_count(R), s_dec, sb.get(s_dec), s_q, 0xf, {}, {}, 0);
        sb.add(s_q, active_tpc_count(R));
    }

    // 3. engram_wkv MME: [R, 6144] F8 x [25600, 6144]^T F8 -> [R, 25600] BF16
    const int s_wkv = sb.alloc();
    plan->add_mme(br.mme.engram_wkv, S.eng_fp8, lw.engram_wkv.w.addr, S.eng_wkv_raw, 0, s_q, sb.get(s_q), s_wkv);
    sb.add(s_wkv, br.mme.engram_wkv.signal_count);

    // 4. direct_engram_gate (in-place update of x_res_hbm_, folds wkv FP8 dequant + token_mask!)
    {
        const std::array<DirectTpcTensor, 8> t = {
            make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(S.eng_wkv_raw, DType::BF16, EngramDims::kWkvOutDim, R),
            make_t2(lw.engram_q.addr, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT),
            make_t2(lw.engram_k.addr, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT),
            make_t2(S.eng_s, DType::F32, 1, R),
            make_t1(lw.engram_wkv.s_interleaved.addr, DType::F32, EngramDims::kWkvOutDim),
            make_t1(engram_tok_mask_hbm_.addr(), DType::I32, R),
            make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
        };
        const dk::engram_gate::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            dk::dsv41::kEngramClamp,
            dk::dsv41::kEngramInvSqrtD,
            dk::engram_gate::kFlagFoldWkvDq | dk::engram_gate::kFlagUseTokenMask,
        };
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::engram_gate::kSpec),
                     dk::engram_gate::kSpec,
                     t,
                     sw,
                     dk::engram_gate::grid(R),
                     s_wkv,
                     sb.get(s_wkv),
                     -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_attn_fast(const BucketRuntime& br, uint32_t layer_id) {
    const auto& lw = resident_.weights.layers.at(layer_id);
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const uint32_t ratio = Dsv41Topology::compress_ratio(layer_id);
    const bool has_comp = (ratio > 0);
    const bool is_kv_src = Dsv41Topology::is_kv_source(layer_id);
    const bool is_idx_src = Dsv41Topology::is_index_source(layer_id);
    const int pool = Dsv41Topology::kv_pool_index(layer_id);
    const bool fuse_post_ffn = (layer_id >= 2u && !Dsv41Topology::is_engram_layer(layer_id));
    const uint64_t cos_addr = has_comp ? rope_yarn_cos_hbm_.addr() : rope_base_cos_hbm_.addr();
    const uint64_t sin_addr = has_comp ? rope_yarn_sin_hbm_.addr() : rope_base_sin_hbm_.addr();
    const uint64_t aux_isa = kernels_->get("direct_aux_ops");
    const uint64_t ag_isa = kernels_->get("direct_attn_glue_fused");

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // Step 0: Fused hc_post(ffn) + hc_pre + attn_norm + FP8 quant (L2..L39 non-Engram) OR hc_pre_rmsnorm_fp8 (L0/L1/L14).
    static const bool enable_inline_hc_fast_ar = []() {
        const char* e = std::getenv("EP4_DIRECT_INLINE_HC_FAST_AR");
        return !(e && *e && std::strcmp(e, "0") == 0);
    }();
    const bool inline_hc_attn =
        enable_inline_hc_fast_ar && use_fast_ar_for(R) && has_hc_fn_bf16_ && (R == 1u || R == 6u);
    const uint64_t hpp_rrms_isa = kernels_->try_get("direct_hc_post_pre_rmsnorm_fp8_rrms");
    bool wrote_hc_rrms = false;
    const int s_norm = sb.alloc();
    if (fuse_post_ffn) {
        if (enable_hc_split8_ && R == 1u) {
            // 8-TPC H-split: 8-TPC H-split hc_post_pre_rmsnorm (Pass A -> Pass B, 256B-isolated x_scale[64, 9, 1]!)
            const std::array<DirectTpcTensor, 9> t = {
                make_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
                make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                make_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                make_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t1(lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
                make_t3(S.x_scale, DType::F32, 64, 9, R),
            };
            const uint64_t hpp_isa = kernels_->get("direct_hc_post_pre_rmsnorm_fp8");
            const int s_na = sb.alloc();
            const std::array<uint32_t, 3> srfs_a = {
                dk::f32_bits(dk::dsv41::kRmsNormEps),
                dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                3u | 4u /*use_pow2 | write_normed | split8_a*/,
            };
            plan->add_tpc(hpp_isa, t, srfs_a, 8u * R, 8u, -1, 0, s_na, 0xf, {}, {}, 0);
            sb.add(s_na, 8u);
            const std::array<uint32_t, 3> srfs_b = {
                dk::f32_bits(dk::dsv41::kRmsNormEps),
                dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                3u | 8u /*use_pow2 | write_normed | split8_b*/,
            };
            plan->add_tpc(hpp_isa, t, srfs_b, 8u * R, 8u, s_na, sb.get(s_na), s_norm, 0xf, {}, {}, 0);
            sb.add(s_norm, 8u);
        } else if (inline_hc_attn && hpp_rrms_isa != 0ull) {
            const std::array<DirectTpcTensor, 10> t = {
                make_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
                make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                make_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                make_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t1(lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
                make_t2(S.x_scale, DType::F32, 1, R),
                make_t2(hc_rrms_hbm_.addr(), DType::F32, 1, R),
            };
            const std::array<uint32_t, 3> srfs = {
                dk::f32_bits(dk::dsv41::kRmsNormEps),
                dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                3u /*use_pow2 | write_normed*/,
            };
            plan->add_tpc(hpp_rrms_isa, t, srfs, R, active_tpc_count(R), -1, 0, s_norm, 0xf, {}, {}, 0);
            sb.add(s_norm, active_tpc_count(R));
            wrote_hc_rrms = true;
        } else {
            const std::array<DirectTpcTensor, 9> t = {
                make_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
                make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                make_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                make_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t1(lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
                make_t2(S.x_scale, DType::F32, 1, R),
            };
            const std::array<uint32_t, 3> srfs = {
                dk::f32_bits(dk::dsv41::kRmsNormEps),
                dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                3u /*use_pow2 | write_normed*/,
            };
            plan->add_tpc(kernels_->get("direct_hc_post_pre_rmsnorm_fp8"), t, srfs, R, active_tpc_count(R),
                          -1, 0, s_norm, 0xf, {}, {}, 0);
            sb.add(s_norm, active_tpc_count(R));
        }
    } else {
        const std::array<DirectTpcTensor, 6> t = {
            make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t1(lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
            make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
            make_t2(S.x_scale, DType::F32, 1, R),
        };
        const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::H),
            dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
        };
        const auto sw = srfs.words();
        sb.add(s_norm,
               add_spec_tpc(*plan,
                            kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec),
                            dk::hc_pre_rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::hc_pre_rmsnorm_fp8::grid(R),
                            -1,
                            0,
                            s_norm));
    }

    // Step 1: MME wqa_kv (wait=s_norm -> sig=s_qakv_mme) || optional L37..39 target_h capture || inline hc_proj_m0!
    const std::array<DirectTpcTensor, 10> hc_t = {
        make_t2(x_res_hbm_.addr(), DType::BF16, 4u * Dsv41Dims::H, R),
        make_t3(inline_hc_attn ? hc_attn_fn_bf16_addr(layer_id) : x_res_hbm_.addr(), DType::BF16, 4u * Dsv41Dims::H, 24u, 1u),
        make_t2(hc_raw_mixes_hbm_.addr(), DType::F32, 24u, R),
        make_t2(hc_rrms_hbm_.addr(), DType::F32, 1u, R),
        make_t2(hc_attn_scale_all_hbm_.addr() + uint64_t(layer_id) * 3ull * 4ull, DType::F32, 3u, 1u),
        make_t2(hc_attn_base_all_hbm_.addr() + uint64_t(layer_id) * 24ull * 4ull, DType::F32, 24u, 1u),
        make_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
        make_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
        make_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
        make_t1(hc_attn_lid_hbm_.addr(), DType::I32, 2u),
    };
    const int s_qakv_mme = sb.alloc();
    plan->add_mme(br.mme.wqa_kv, S.x_fp8, lw.qa_kv.w.addr, S.qa_kv_raw, 0, s_norm, sb.get(s_norm), s_qakv_mme);
    sb.add(s_qakv_mme, br.mme.wqa_kv.signal_count);

    if (Dsv41Topology::is_target_layer(layer_id)) {
        const std::array<DirectTpcTensor, 7> t = {
            make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(target_h_hbm_[layer_id - 37u].addr(), DType::BF16, Dsv41Dims::H, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
        };
        const std::array<uint32_t, 2> srfs = {4u /*mode=hc_mean*/, 0u};
        plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), s_norm, sb.get(s_norm), -1, 0xf, {}, {}, 0);
    }
    if (inline_hc_attn) {
        if (wrote_hc_rrms && br.mme.has_hc_proj_bf16) {
            plan->add_mme(br.mme.hc_proj_bf16, x_res_hbm_.addr(), hc_attn_fn_bf16_addr(layer_id),
                          hc_raw_mixes_hbm_.addr(), 0, s_norm, sb.get(s_norm), -1);
        } else {
            const std::array<uint32_t, 5> srfs0 = {
                0u, dk::f32_bits(dk::dsv41::kRmsNormEps), dk::f32_bits(1.0e-6f), 20u,
                4u /*force_li0*/ | (wrote_hc_rrms ? 8u /*skip_rrms*/ : 0u)};
            plan->add_tpc(kernels_->get("direct_hc_proj_m0_small"), hc_t, srfs0, 24u, 24u,
                          s_norm, sb.get(s_norm), -1, 0xf, {}, {}, 0);
        }
    }

    // Step 2: Fused qakv_dq + q_norm_fp8 + kv_norm_rope_win_scatter (Mode 0, split_qkv grid=2*R -> 5x faster!) -> wqb MME
    const uint64_t win_layer_base = backbone_win_kv_hbm_.addr() + uint64_t(layer_id) * win_layer_bytes_;
    const int s_qnorm = sb.alloc();
    {
        const uint32_t ag_items = 2u * R;
        const std::array<DirectTpcTensor, 12> t = {
            make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
            make_t2(S.x_scale, DType::F32, 1, R),
            make_t1(lw.qa_kv.s_interleaved.addr, DType::F32, Dsv41Dims::QA_KV_DIM),
            make_t1(lw.q_norm.addr, DType::BF16, Dsv41Dims::Q_LORA),
            make_t1(lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
            make_t2(S.qr_fp8, DType::F8, Dsv41Dims::Q_LORA, R),
            make_t2(S.qr_s, DType::F32, 1, R),
            make_t3(win_layer_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R),
            make_t2(cos_addr, DType::F32, 32, max_rope_seq_),
            make_t2(sin_addr, DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 4> srfs = {
            0u /*mode=0: qakv_dq_qnorm_kv_scatter*/,
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0f / float(Dsv41Dims::Q_LORA)),
            1u | 4u /*use_pow2 | split_qkv*/,
        };
        plan->add_tpc(ag_isa, t, srfs, ag_items, active_tpc_count(ag_items),
                      s_qakv_mme, sb.get(s_qakv_mme), s_qnorm, 0xf, {}, {}, 0);
        sb.add(s_qnorm, active_tpc_count(ag_items));
    }

    // At R <= 6 on short-ctx attn_fast, S.idx_q is never read and lw.qb.w[0..8191] is contiguous -> use smaller wqb MME & skip idx_q split!
    const bool skip_idx_split = (is_idx_src && R <= 6u);
    const uint32_t qb_cols = (is_idx_src && !skip_idx_split) ? (Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM) : Dsv41Dims::QB_DIM;
    const MmeTemplate& qb_tmpl = (is_idx_src && !skip_idx_split) ? br.mme.wqb_idx : br.mme.wqb;
    const int s_qb_mme = sb.alloc();
    plan->add_mme(qb_tmpl, S.qr_fp8, lw.qb.w.addr, S.q_raw, 0, s_qnorm, sb.get(s_qnorm), s_qb_mme);
    sb.add(s_qb_mme, qb_tmpl.signal_count);

    // On ratio-2 KV source layers (L2, L8, L14), cast S.x_norm -> S.comp_x_f32 in wqb MME shadow (s_qnorm < s_qb_mme!).
    // When skip_idx_split (R<=6), signal s_cast so comp_wkv_f32 waits strictly on TPC bf16_to_f32 completion (race-free!).
    int s_cast = -1;
    if (is_kv_src && pool >= 0 && ratio == 2) {
        if (skip_idx_split) s_cast = sb.alloc();
        const std::array<DirectTpcTensor, 7> t = {
            make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.comp_x_f32, DType::F32, Dsv41Dims::H, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
        };
        const std::array<uint32_t, 2> srfs = {0u /*mode=bf16_to_f32*/, 0u};
        plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), s_qnorm, sb.get(s_qnorm), s_cast, 0xf, {}, {}, 0);
        if (s_cast >= 0) sb.add(s_cast, active_tpc_count(R));
    }

    // Step 3: Fused 16-head qb_dq + Q_RoPE (Mode 1, 3.1 us!) OR split_qb + Q_RoPE on R>1 idx_src layers -> joins s_mla_start!
    const int s_mla_start = sb.alloc();
    int s_q_ready = s_qb_mme;
    if (!is_idx_src || skip_idx_split) {
        const uint32_t qh_items = Dsv41Dims::N_LOCAL_HEADS * R;
        const std::array<DirectTpcTensor, 12> t = {
            make_t2(S.q_raw, DType::BF16, qb_cols, R),
            make_t2(S.qr_s, DType::F32, 1, R),
            make_t1(lw.qb.s_interleaved.addr, DType::F32, qb_cols),
            make_t1(lw.q_norm.addr, DType::BF16, Dsv41Dims::Q_LORA),
            make_t1(lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
            make_t3(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
            make_t2(S.qr_s, DType::F32, 1, R),
            make_t3(win_layer_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R),
            make_t2(cos_addr, DType::F32, 32, max_rope_seq_),
            make_t2(sin_addr, DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 4> srfs = {
            1u /*mode=1: qb_dq_qrope*/,
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0f / float(Dsv41Dims::Q_LORA)),
            0u,
        };
        plan->add_tpc(ag_isa, t, srfs, qh_items, active_tpc_count(qh_items),
                      s_qb_mme, sb.get(s_qb_mme), s_mla_start, 0xf, {}, {}, 0);
        sb.add(s_mla_start, active_tpc_count(qh_items));
    } else {
        const uint32_t dq_cols = qb_cols;
        const int s_qb_dq = sb.alloc();
        {
            const uint32_t np = (R <= 6) ? 4u : 1u;
            const std::array<DirectTpcTensor, 5> t = {
                make_t2(S.q_raw, DType::BF16, dq_cols, R),
                make_t2(S.qr_s, DType::F32, 1, R),
                make_t1(lw.qb.s_interleaved.addr, DType::F32, dq_cols),
                make_t2(S.q_raw, DType::BF16, dq_cols, R),
                make_t2(S.q_dq_full, DType::BF16, dq_cols, R),
            };
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, np};
            const auto sw = srfs.words();
            sb.add(s_qb_dq,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                                dk::fp8_dq_add_bf16::kSpec,
                                t,
                                sw,
                                dk::fp8_dq_add_bf16::grid(R, np),
                                s_qb_mme,
                                sb.get(s_qb_mme),
                                s_qb_dq));
        }
        s_q_ready = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> t = {
                make_t2(S.q_dq_full, DType::BF16, qb_cols, R),
                make_t2(S.q_all, DType::BF16, Dsv41Dims::QB_DIM, R),
                make_t2(S.idx_q, DType::BF16, Dsv41Dims::IDX_Q_DIM, R),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            };
            const std::array<uint32_t, 2> srfs = {2u /*mode=split_qb*/, 0u};
            plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), s_qb_dq, sb.get(s_qb_dq), s_q_ready, 0xf, {}, {}, 0);
            sb.add(s_q_ready, active_tpc_count(R));
        }
        // Q-RoPE only (KV scatter already performed in fused Mode 0!)
        {
            const std::array<DirectTpcTensor, 9> t = {
                make_t3(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                make_t3(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t1(lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                make_t3(win_layer_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R),
                make_t2(cos_addr, DType::F32, 32, max_rope_seq_),
                make_t2(sin_addr, DType::F32, 32, max_rope_seq_),
            };
            const dk::mla_rope_kv_scatter::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::mla_rope_kv_scatter::kFlagDoQRope,
            };
            const auto sw = srfs.words();
            sb.add(s_mla_start,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                                dk::mla_rope_kv_scatter::kSpec,
                                t,
                                sw,
                                dk::mla_rope_kv_scatter::grid(R),
                                s_q_ready,
                                sb.get(s_q_ready),
                                s_mla_start));
        }
    }

    // Step 4 (KV-source layers only): MME comp_wkv/wgate (wait=s_q_ready -> overlaps mla_rope_kv_scatter; strictly
    // s_q_ready < s_cproj!) -> TPC compress/norm -> MME idx_wk -> TPC idx_k_norm -> TPC scatter -> joins s_mla_start!
    if (is_kv_src && pool >= 0) {
        const uint32_t comp_cap = unit_rows_per_pool_[pool];
        const int s_cproj = sb.alloc();
        const int s_cwait = (ratio == 2 && s_cast >= 0) ? s_cast : s_q_ready;
        if (ratio == 2) {
            plan->add_mme(br.mme.comp_wkv_f32, S.comp_x_f32, lw.comp_wkv.addr, S.comp_kv_f32, 0, s_cwait, sb.get(s_cwait), s_cproj);
            sb.add(s_cproj, br.mme.comp_wkv_f32.signal_count);
            plan->add_mme(br.mme.comp_wkv_f32, S.comp_x_f32, lw.comp_wgate.addr, S.comp_sc_f32, 0, s_cwait, sb.get(s_cwait), s_cproj);
            sb.add(s_cproj, br.mme.comp_wkv_f32.signal_count);
        } else {
            plan->add_mme(br.mme.comp_wkv_bf16, S.x_norm, lw.comp_wkv.addr, S.comp_kv_f32, 0, s_cwait, sb.get(s_cwait), s_cproj);
            sb.add(s_cproj, br.mme.comp_wkv_bf16.signal_count);
        }

        const int s_lat_ready = sb.alloc();
        if (ratio == 2) {
            const std::array<DirectTpcTensor, 8> t = {
                make_t3(S.comp_kv_f32, DType::F32, Dsv41Dims::KV_DIM, R, 1),
                make_t3(S.comp_sc_f32, DType::F32, Dsv41Dims::KV_DIM, R, 1),
                make_t3(comp_kv_state_hbm_[pool].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1),
                make_t3(comp_score_state_hbm_[pool].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1),
                make_t1(lw.comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                make_t2(rope_pos_hbm_.addr(), DType::I32, R, 1),
                make_t3(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R, 1),
                make_t2(S.comp_valid, DType::I32, R, 1),
            };
            const std::array<int, 8> tags = {-1, -1, TAG_COMP_KV_STATE, TAG_COMP_SC_STATE, -1, -1, -1, -1};
            const dk::kv_compress_r2::Srfs srfs{dk::dsv41::kRmsNormEps, Dsv41Topology::kCompStateLen, 0u};
            const auto sw = srfs.words();
            sb.add(s_lat_ready,
                   add_spec_tpc(*plan,
                                kernels_->get("direct_kv_compress_r2_safe"),
                                dk::kv_compress_r2::kSpec,
                                t,
                                sw,
                                dk::kv_compress_r2::grid_decode(1),
                                s_cproj,
                                sb.get(s_cproj),
                                s_lat_ready,
                                tags));
        } else {
            const std::array<DirectTpcTensor, 5> t = {
                make_t2(S.comp_kv_f32, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t1(lw.comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                make_t2(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t2(S.comp_x_f32, DType::F8, Dsv41Dims::KV_DIM, R),
                make_t2(S.comp_valid, DType::F32, 1, R),
            };
            const dk::rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
            };
            const auto sw = srfs.words();
            sb.add(s_lat_ready,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::rmsnorm_fp8::kSpec),
                                dk::rmsnorm_fp8::kSpec,
                                t,
                                sw,
                                dk::rmsnorm_fp8::grid(R),
                                s_cproj,
                                sb.get(s_cproj),
                                s_lat_ready));
        }

        const int s_idxwk = sb.alloc();
        plan->add_mme(br.mme.idx_wk, S.comp_lat_bf16, lw.idx_wk.addr, S.idx_k_raw, 0, s_lat_ready, sb.get(s_lat_ready), s_idxwk);
        sb.add(s_idxwk, br.mme.idx_wk.signal_count);

        const int s_idxkn = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                make_t2(S.idx_k_raw, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                make_t1(lw.idx_k_norm.addr, DType::BF16, Dsv41Topology::kIdxHeadDim),
                make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                make_t2(S.comp_kv_f32, DType::F8, Dsv41Topology::kIdxHeadDim, R),
                make_t2(S.comp_sc_f32, DType::F32, 1, R),
            };
            const dk::rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Topology::kIdxHeadDim),
                dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
            };
            const auto sw = srfs.words();
            sb.add(s_idxkn,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::rmsnorm_fp8::kSpec),
                                dk::rmsnorm_fp8::kSpec,
                                t,
                                sw,
                                dk::rmsnorm_fp8::grid(R),
                                s_idxwk,
                                sb.get(s_idxwk),
                                s_idxkn));
        }

        const uint64_t gpos_addr = (ratio == 2) ? comp_gpos_r2_hbm_.addr() : rope_pos_hbm_.addr();
        const uint64_t cslots_addr = (ratio == 2) ? comp_slots_r2_hbm_.addr() : comp_slots_r1_hbm_.addr();
        const uint32_t always_valid = (ratio == 1) ? 1u : 0u;
        {
            const std::array<DirectTpcTensor, 7> t_lat = {
                make_t2(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t3(global_comp_kv_hbm_[pool].addr(), DType::BF16, Dsv41Dims::KV_DIM, comp_cap, total_comp_kv_units_),
                make_t1(gpos_addr, DType::I32, R),
                make_t2(lat_cslots_addr(ratio), DType::I32, 2, R),
                make_t1(S.comp_valid, DType::I32, R),
                make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
                make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            };
            const std::array<uint32_t, 2> srfs = {3u /*mode=rope_cond_scatter*/, always_valid};
            plan->add_tpc(aux_isa, t_lat, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), s_mla_start, 0xf, {}, {}, 0);
            sb.add(s_mla_start, active_tpc_count(R));
        }
        {
            const std::array<DirectTpcTensor, 7> t_ik = {
                make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                make_t3(global_idx_k_hbm_[pool].addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, comp_cap, total_kv_units_),
                make_t1(gpos_addr, DType::I32, R),
                make_t2(cslots_addr, DType::I32, 2, R),
                make_t1(S.comp_valid, DType::I32, R),
                make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
                make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            };
            const std::array<uint32_t, 2> srfs = {3u /*mode=rope_cond_scatter*/, always_valid};
            plan->add_tpc(aux_isa, t_ik, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), s_mla_start, 0xf, {}, {}, 0);
            sb.add(s_mla_start, active_tpc_count(R));
        }
    }

    // Stage 5 & 6: FlashMLA + InvRoPE + O-Group FP8 Quant
    const uint32_t q_rows = R * Dsv41Dims::N_LOCAL_HEADS;
    const uint64_t default_win_addr = backbone_win_slot_addr(layer_id, 0);
    const int s_ogq = sb.alloc();
    if (enable_flash_mla_r1_ && R == 1u) {
        // 8-TPC H-split: 16-TPC Single-Pass Online R=1 FlashMLA-Decode (replaces 4 MMEs + 2 softmax + pvoq + 7 SOBs!)
        const bool use_c = (has_comp && pool >= 0);
        const uint64_t c_addr = use_c ? comp_kv_slot_addr(static_cast<uint32_t>(pool), 0) : default_win_addr;
        const uint64_t cm_addr = (ratio == 2) ? comp_mask_r2_hbm_.addr() : comp_mask_r1_hbm_.addr();
        const int s_fmd = sb.alloc();
        {
            const std::array<DirectTpcTensor, 10> t = {
                make_t2(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS),
                make_t2(default_win_addr, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap),
                make_t1(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap),
                make_t2(c_addr, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kCompTileW),
                make_t1(cm_addr, DType::BF16, Dsv41Topology::kCompTileW),
                make_t1(lw.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                make_t1(rope_pos_hbm_.addr(), DType::I32, 1u),
                make_t2(cos_addr, DType::F32, 32, max_rope_seq_),
                make_t2(sin_addr, DType::F32, 32, max_rope_seq_),
                make_t2(S.o_bf16, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS),
            };
            const std::array<int, 10> tags = {-1, TAG_WIN_KV, -1, use_c ? TAG_COMP_KV : -1, -1, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 2> srfs = {
                dk::f32_bits(dk::dsv41::kSoftmaxScale),
                (use_c ? 1u : 0u) | 2u /*use_sink*/ | 4u /*do_inv_rope*/,
            };
            plan->add_tpc(kernels_->get("direct_flash_mla_dec_r1"), t, srfs,
                          Dsv41Dims::N_LOCAL_HEADS, Dsv41Dims::N_LOCAL_HEADS,
                          s_mla_start, sb.get(s_mla_start), s_fmd, 0xf, tags, {}, 0);
            sb.add(s_fmd, Dsv41Dims::N_LOCAL_HEADS);
        }
        {
            const std::array<DirectTpcTensor, 5> t = {
                make_t3(S.o_bf16, DType::BF16, Dsv41Dims::O_GROUP_IN, Dsv41Dims::O_LOCAL_GROUPS, R),
                make_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[0], DType::F32, 1, R),
                make_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[1], DType::F32, 1, R),
            };
            const std::array<uint32_t, 1> srfs = {1u};
            plan->add_tpc(kernels_->get("direct_o_group_quant_fp8"), t, srfs, 2u * R, active_tpc_count(2u * R),
                          s_fmd, sb.get(s_fmd), s_ogq, 0xf, {}, {}, 0);
            sb.add(s_ogq, active_tpc_count(2u * R));
        }
    } else {
        int s_pv_final = -1;
        uint32_t pvoq_flags = 2u /*use_pow2*/ | 4u /*do_inv_rope*/;
        static const bool enable_attn_fsel = []() {
            const char* e = std::getenv("EP4_DIRECT_ATTN_FSEL");
            return !(e && *e && std::strcmp(e, "0") == 0);
        }();
        const uint64_t fsel_m4_isa = kernels_->try_get("direct_fsel_m4");
        const uint64_t fsel_m5_isa = kernels_->try_get("direct_fsel_m5");
        const bool use_attn_fsel = enable_attn_fsel && (fsel_m4_isa != 0ull) && (fsel_m5_isa != 0ull);
        if (use_attn_fsel) {
            // Single-pass 4-head interleaved fused softmax (direct_fsel_m4 / m5) + direct_mla_pv_accum_oq(inv_l)
            pvoq_flags |= 16u /*is_inv_l*/;
            constexpr uint32_t fs_ng = Dsv41Dims::N_LOCAL_HEADS >> 2;
            const uint32_t fs_grid = R * fs_ng;
            const uint32_t fs_tpcs = active_tpc_count(fs_grid);
            const DirectTpcTensor dum_fs = make_t1(rope_pos_hbm_.addr(), DType::I32, 1u);
            if (!has_comp || pool < 0) {
                pvoq_flags |= 1u /*is_first*/;
                const int s_qk0 = sb.alloc();
                plan->add_mme(br.mme.mla_qk_w256,
                              S.q_all,
                              default_win_addr,
                              S.mla_S,
                              0,
                              s_mla_start,
                              sb.get(s_mla_start),
                              s_qk0,
                              {-1, TAG_WIN_KV, -1, -1});
                sb.add(s_qk0, br.mme.mla_qk_w256.signal_count);

                const int s_sm0 = sb.alloc();
                {
                    const std::array<DirectTpcTensor, 10> t = {
                        make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                        make_t2(S.mla_S1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                        make_t2(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R),
                        make_t2(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R),
                        make_t1(lw.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                        make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                        make_t2(S.mla_P1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                        make_t2(S.mla_l, DType::F32, 1u, q_rows),
                        dum_fs, dum_fs,
                    };
                    const std::array<uint32_t, 3> srfs = {
                        dk::f32_bits(dk::dsv41::kSoftmaxScale), 0u,
                        5u | (Dsv41Dims::N_LOCAL_HEADS << 8) | (fs_ng << 16)};
                    plan->add_tpc(fsel_m5_isa, t, srfs, fs_grid, fs_tpcs,
                                  s_qk0, sb.get(s_qk0), s_sm0, 0xf, {}, {}, 0);
                    sb.add(s_sm0, fs_tpcs);
                }

                const int s_pv0 = sb.alloc();
                plan->add_mme(br.mme.mla_pv_w256,
                              S.mla_P,
                              default_win_addr,
                              S.mla_PV,
                              0,
                              s_sm0,
                              sb.get(s_sm0),
                              s_pv0,
                              {-1, TAG_WIN_KV, -1, -1});
                sb.add(s_pv0, br.mme.mla_pv_w256.signal_count);
                s_pv_final = s_pv0;
            } else {
                const uint64_t default_comp_addr = comp_kv_slot_addr(pool, 0);
                const uint64_t cmask_addr = (ratio == 2) ? comp_mask_r2_hbm_.addr() : comp_mask_r1_hbm_.addr();

                const int s_qk_both = sb.alloc();
                plan->add_mme(br.mme.mla_qk_w256,
                              S.q_all,
                              default_win_addr,
                              S.mla_S,
                              0,
                              s_mla_start,
                              sb.get(s_mla_start),
                              s_qk_both,
                              {-1, TAG_WIN_KV, -1, -1});
                sb.add(s_qk_both, br.mme.mla_qk_w256.signal_count);
                plan->add_mme(br.mme.mla_qk_w512,
                              S.q_all,
                              default_comp_addr,
                              S.mla_S1,
                              0,
                              s_mla_start,
                              sb.get(s_mla_start),
                              s_qk_both,
                              {-1, TAG_COMP_KV, -1, -1});
                sb.add(s_qk_both, br.mme.mla_qk_w512.signal_count);

                const int s_sm_both = sb.alloc();
                {
                    const std::array<DirectTpcTensor, 10> t = {
                        make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                        make_t2(S.mla_S1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                        make_t2(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R),
                        make_t2(cmask_addr, DType::BF16, Dsv41Topology::kCompTileW, R),
                        make_t1(lw.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                        make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                        make_t2(S.mla_P1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                        make_t2(S.mla_l, DType::F32, 1u, q_rows),
                        dum_fs, dum_fs,
                    };
                    const std::array<uint32_t, 3> srfs = {
                        dk::f32_bits(dk::dsv41::kSoftmaxScale), 0u,
                        4u | (Dsv41Dims::N_LOCAL_HEADS << 8) | (fs_ng << 16)};
                    plan->add_tpc(fsel_m4_isa, t, srfs, fs_grid, fs_tpcs,
                                  s_qk_both, sb.get(s_qk_both), s_sm_both, 0xf, {}, {}, 0);
                    sb.add(s_sm_both, fs_tpcs);
                }

                const int s_pv1 = sb.alloc();
                plan->add_mme(br.mme.mla_pv_w256,
                              S.mla_P,
                              default_win_addr,
                              S.mla_O_acc,
                              0,
                              s_sm_both,
                              sb.get(s_sm_both),
                              s_pv1,
                              {-1, TAG_WIN_KV, -1, -1});
                sb.add(s_pv1, br.mme.mla_pv_w256.signal_count);
                plan->add_mme(br.mme.mla_pv_w512,
                              S.mla_P1,
                              default_comp_addr,
                              S.mla_PV,
                              0,
                              s_sm_both,
                              sb.get(s_sm_both),
                              s_pv1,
                              {-1, TAG_COMP_KV, -1, -1});
                sb.add(s_pv1, br.mme.mla_pv_w512.signal_count);
                s_pv_final = s_pv1;
            }
        } else if (!has_comp || pool < 0) {
            pvoq_flags |= 1u /*is_first*/;
            const int s_qk0 = sb.alloc();
            plan->add_mme(br.mme.mla_qk_w256,
                          S.q_all,
                          default_win_addr,
                          S.mla_S,
                          0,
                          s_mla_start,
                          sb.get(s_mla_start),
                          s_qk0,
                          {-1, TAG_WIN_KV, -1, -1});
            sb.add(s_qk0, br.mme.mla_qk_w256.signal_count);

            const int s_sm0 = sb.alloc();
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagIsLast |
                                          dk::mla_softmax_sram::kFlagUseSink | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                          dk::mla_softmax_sram::kFlagBinaryMask;
                const std::array<DirectTpcTensor, 8> t = {
                    make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    make_t2(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R),
                    make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                    make_t1(lw.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                    make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    make_t2(S.mla_m, DType::F32, 1, q_rows),
                    make_t2(S.mla_l, DType::F32, 1, q_rows),
                    make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                };
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm0,
                       add_spec_tpc(*plan,
                                    kernels_->get("direct_mla_softmax_bin_bf16"),
                                    dk::mla_softmax_sram::kSpec,
                                    t,
                                    sw,
                                    dk::mla_softmax_sram::grid(q_rows),
                                    s_qk0,
                                    sb.get(s_qk0),
                                    s_sm0));
            }

            const int s_pv0 = sb.alloc();
            plan->add_mme(br.mme.mla_pv_w256,
                          S.mla_P,
                          default_win_addr,
                          S.mla_PV,
                          0,
                          s_sm0,
                          sb.get(s_sm0),
                          s_pv0,
                          {-1, TAG_WIN_KV, -1, -1});
            sb.add(s_pv0, br.mme.mla_pv_w256.signal_count);
            s_pv_final = s_pv0;
        } else {
            const uint64_t default_comp_addr = comp_kv_slot_addr(pool, 0);
            const uint64_t cmask_addr = (ratio == 2) ? comp_mask_r2_hbm_.addr() : comp_mask_r1_hbm_.addr();

            const int s_qk0 = sb.alloc();
            plan->add_mme(br.mme.mla_qk_w256,
                          S.q_all,
                          default_win_addr,
                          S.mla_S,
                          0,
                          s_mla_start,
                          sb.get(s_mla_start),
                          s_qk0,
                          {-1, TAG_WIN_KV, -1, -1});
            sb.add(s_qk0, br.mme.mla_qk_w256.signal_count);

            const int s_sm0 = sb.alloc();
            plan->add_mme(br.mme.mla_qk_w512,
                          S.q_all,
                          default_comp_addr,
                          S.mla_S1,
                          0,
                          s_mla_start,
                          sb.get(s_mla_start),
                          s_sm0,
                          {-1, TAG_COMP_KV, -1, -1});
            sb.add(s_sm0, br.mme.mla_qk_w512.signal_count);

            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                          dk::mla_softmax_sram::kFlagBinaryMask;
                const std::array<DirectTpcTensor, 8> t = {
                    make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    make_t2(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R),
                    make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                    make_t1(lw.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                    make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    make_t2(S.mla_m, DType::F32, 1, q_rows),
                    make_t2(S.mla_l, DType::F32, 1, q_rows),
                    make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                };
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm0,
                       add_spec_tpc(*plan,
                                    kernels_->get("direct_mla_softmax_bin_bf16"),
                                    dk::mla_softmax_sram::kSpec,
                                    t,
                                    sw,
                                    dk::mla_softmax_sram::grid(q_rows),
                                    s_qk0,
                                    sb.get(s_qk0),
                                    s_sm0));
            }

            const int s_pv1 = sb.alloc();
            plan->add_mme(br.mme.mla_pv_w256,
                          S.mla_P,
                          default_win_addr,
                          S.mla_O_acc,
                          0,
                          s_sm0,
                          sb.get(s_sm0),
                          s_pv1,
                          {-1, TAG_WIN_KV, -1, -1});
            sb.add(s_pv1, br.mme.mla_pv_w256.signal_count);

            const int s_sm1 = sb.alloc();
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink |
                                          dk::mla_softmax_sram::kFlagUseMaskTensor | dk::mla_softmax_sram::kFlagBinaryMask;
                const std::array<DirectTpcTensor, 8> t = {
                    make_t2(S.mla_S1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    make_t2(cmask_addr, DType::BF16, Dsv41Topology::kCompTileW, R),
                    make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                    make_t1(lw.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                    make_t2(S.mla_P1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    make_t2(S.mla_m, DType::F32, 1, q_rows),
                    make_t2(S.mla_l, DType::F32, 1, q_rows),
                    make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                };
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm1,
                       add_spec_tpc(*plan,
                                    kernels_->get("direct_mla_softmax_bin_bf16"),
                                    dk::mla_softmax_sram::kSpec,
                                    t,
                                    sw,
                                    dk::mla_softmax_sram::grid(q_rows),
                                    s_sm0,
                                    sb.get(s_sm0),
                                    s_sm1));
            }

            plan->add_mme(br.mme.mla_pv_w512,
                          S.mla_P1,
                          default_comp_addr,
                          S.mla_PV,
                          0,
                          s_sm1,
                          sb.get(s_sm1),
                          s_pv1,
                          {-1, TAG_COMP_KV, -1, -1});
            sb.add(s_pv1, br.mme.mla_pv_w512.signal_count);
            s_pv_final = s_pv1;
        }

        // Stage 6: Fused PV Finalize + InvRoPE + O-Group FP8 Quant
        {
            const uint32_t items = 2u * R;
            const std::array<DirectTpcTensor, 11> t = {
                make_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t2(cos_addr, DType::F32, 32, max_rope_seq_),
                make_t2(sin_addr, DType::F32, 32, max_rope_seq_),
                make_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[0], DType::F32, 1, R),
                make_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[1], DType::F32, 1, R),
            };
            const std::array<uint32_t, 1> srfs = {pvoq_flags};
            plan->add_tpc(kernels_->get("direct_mla_pv_accum_oq"),
                          t,
                          srfs,
                          items,
                          active_tpc_count(items),
                          s_pv_final,
                          sb.get(s_pv_final),
                          s_ogq,
                          0xf,
                          {},
                          {},
                          0);
            sb.add(s_ogq, active_tpc_count(items));
        }
    }

    const int s_woa = sb.alloc();
    plan->add_mme_pair(br.mme.woa_1g,
                       S.o_g_fp8[0],
                       lw.wo_a.group_w_addr(0),
                       S.woa_raw[0],
                       S.o_g_fp8[1],
                       lw.wo_a.group_w_addr(1),
                       S.woa_raw[1],
                       s_ogq,
                       sb.get(s_ogq),
                       s_woa);
    sb.add(s_woa, br.mme.woa_1g.signal_count * 2u);

    const int s_woa_q = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> t = {
            make_t2(S.woa_raw[0], DType::BF16, Dsv41Dims::O_LORA, R),
            make_t2(S.woa_raw[1], DType::BF16, Dsv41Dims::O_LORA, R),
            make_t2(S.o_g_s[0], DType::F32, 1, R),
            make_t2(S.o_g_s[1], DType::F32, 1, R),
            make_t1(lw.wo_a.s_interleaved.addr, DType::F32, Dsv41Dims::WOB_IN),
            make_t2(S.wob_fp8, DType::F8, Dsv41Dims::WOB_IN, R),
            make_t2(S.wob_s, DType::F32, 1, R),
        };
        const std::array<uint32_t, 1> srfs = {1u /*pow2*/};
        plan->add_tpc(kernels_->get("direct_woa_dq_quant_fp8"),
                      t,
                      srfs,
                      R,
                      active_tpc_count(R),
                      s_woa,
                      sb.get(s_woa),
                      s_woa_q,
                      0xf,
                      {},
                      {},
                      0);
        sb.add(s_woa_q, active_tpc_count(R));
    }

    const int s_wob = sb.alloc();
    plan->add_mme(br.mme.wob, S.wob_fp8, lw.wo_b.w.addr, S.attn_raw, 0, s_woa_q, sb.get(s_woa_q), s_wob);
    sb.add(s_wob, br.mme.wob.signal_count);

    if (inline_hc_attn) {
        const std::array<uint32_t, 5> srfs1 = {
            1u, dk::f32_bits(dk::dsv41::kRmsNormEps), dk::f32_bits(1.0e-6f), 20u, 4u /*force_li0*/};
        plan->add_tpc(kernels_->get("direct_hc_sinkhorn_m1"), hc_t, srfs1, R, active_tpc_count(R),
                      s_woa_q, sb.get(s_woa_q), -1, 0xf, {}, {}, 0);
    }

    // Final dq directly into comm_send_addr(R) (ready for Fast-AR or HCCL AllReduce!)
    {
        const uint32_t np = (R == 1u) ? 20u : ((R <= 6u) ? 4u : 1u);
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.attn_raw, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.wob_s, DType::F32, 1, R),
            make_t1(lw.wo_b.s_interleaved.addr, DType::F32, Dsv41Dims::H),
            make_t2(S.attn_raw, DType::BF16, Dsv41Dims::H, R),
            make_t2(comm_send_addr(R), DType::BF16, Dsv41Dims::H, R),
        };
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, np};
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                     dk::fp8_dq_add_bf16::kSpec,
                     t,
                     sw,
                     dk::fp8_dq_add_bf16::grid(R, np),
                     s_wob,
                     sb.get(s_wob),
                     -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_attn_pre(const BucketRuntime& br, uint32_t layer_id) {
    // General-path / K6 pre-MLA plan: decoupled + MME-accelerated hc_sinkhorn + overlapped KV compressor +
    // wqa_kv + idx_wproj + wqb/wqb_idx + Q RoPE + window scatter + idx_q RoPE -> writes q_all_hbm_ (& idx_q/idx_w).
    const auto& lw = resident_.weights.layers.at(layer_id);
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const uint32_t ratio = Dsv41Topology::compress_ratio(layer_id);
    const bool has_comp = (ratio > 0);
    const bool is_kv_src = Dsv41Topology::is_kv_source(layer_id);
    const bool is_idx_src = Dsv41Topology::is_index_source(layer_id);
    const int pool = Dsv41Topology::kv_pool_index(layer_id);
    const bool fuse_post_ffn = (layer_id >= 2u && !Dsv41Topology::is_engram_layer(layer_id));
    const uint64_t cos_addr = has_comp ? rope_yarn_cos_hbm_.addr() : rope_base_cos_hbm_.addr();
    const uint64_t sin_addr = has_comp ? rope_yarn_sin_hbm_.addr() : rope_base_sin_hbm_.addr();
    const uint64_t aux_isa = kernels_->get("direct_aux_ops");
    const uint64_t ag_isa = kernels_->get("direct_attn_glue_fused");

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // Step 0: Fused hc_post(ffn) + hc_pre + attn_norm + FP8 quant (L2..L39 non-Engram) OR hc_pre_rmsnorm_fp8 (L0/L1/L14).
    static const bool enable_inline_hc_fast_ar = []() {
        const char* e = std::getenv("EP4_DIRECT_INLINE_HC_FAST_AR");
        return !(e && *e && std::strcmp(e, "0") == 0);
    }();
    const bool inline_hc_attn =
        enable_inline_hc_fast_ar && use_fast_ar_for(R) && has_hc_fn_bf16_ && (R == 1u || R == 6u);
    const uint64_t hpp_rrms_isa = kernels_->try_get("direct_hc_post_pre_rmsnorm_fp8_rrms");
    bool wrote_hc_rrms = false;
    const int s_norm = sb.alloc();
    if (fuse_post_ffn) {
        if (enable_hc_split8_ && R == 1u) {
            // 8-TPC H-split: 8-TPC H-split hc_post_pre_rmsnorm (Pass A -> Pass B, 256B-isolated x_scale[64, 9, 1]!)
            const std::array<DirectTpcTensor, 9> t = {
                make_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
                make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                make_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                make_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t1(lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
                make_t3(S.x_scale, DType::F32, 64, 9, R),
            };
            const uint64_t hpp_isa = kernels_->get("direct_hc_post_pre_rmsnorm_fp8");
            const int s_na = sb.alloc();
            const std::array<uint32_t, 3> srfs_a = {
                dk::f32_bits(dk::dsv41::kRmsNormEps),
                dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                3u | 4u /*use_pow2 | write_normed | split8_a*/,
            };
            plan->add_tpc(hpp_isa, t, srfs_a, 8u * R, 8u, -1, 0, s_na, 0xf, {}, {}, 0);
            sb.add(s_na, 8u);
            const std::array<uint32_t, 3> srfs_b = {
                dk::f32_bits(dk::dsv41::kRmsNormEps),
                dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                3u | 8u /*use_pow2 | write_normed | split8_b*/,
            };
            plan->add_tpc(hpp_isa, t, srfs_b, 8u * R, 8u, s_na, sb.get(s_na), s_norm, 0xf, {}, {}, 0);
            sb.add(s_norm, 8u);
        } else if (inline_hc_attn && hpp_rrms_isa != 0ull) {
            const std::array<DirectTpcTensor, 10> t = {
                make_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
                make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                make_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                make_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t1(lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
                make_t2(S.x_scale, DType::F32, 1, R),
                make_t2(hc_rrms_hbm_.addr(), DType::F32, 1, R),
            };
            const std::array<uint32_t, 3> srfs = {
                dk::f32_bits(dk::dsv41::kRmsNormEps),
                dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                3u /*use_pow2 | write_normed*/,
            };
            plan->add_tpc(hpp_rrms_isa, t, srfs, R, active_tpc_count(R), -1, 0, s_norm, 0xf, {}, {}, 0);
            sb.add(s_norm, active_tpc_count(R));
            wrote_hc_rrms = true;
        } else {
            const std::array<DirectTpcTensor, 9> t = {
                make_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
                make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                make_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                make_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t1(lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
                make_t2(S.x_scale, DType::F32, 1, R),
            };
            const std::array<uint32_t, 3> srfs = {
                dk::f32_bits(dk::dsv41::kRmsNormEps),
                dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                3u /*use_pow2 | write_normed*/,
            };
            plan->add_tpc(kernels_->get("direct_hc_post_pre_rmsnorm_fp8"), t, srfs, R, active_tpc_count(R),
                          -1, 0, s_norm, 0xf, {}, {}, 0);
            sb.add(s_norm, active_tpc_count(R));
        }
    } else {
        const std::array<DirectTpcTensor, 6> t = {
            make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t1(lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
            make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
            make_t2(S.x_scale, DType::F32, 1, R),
        };
        const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::H),
            dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
        };
        const auto sw = srfs.words();
        sb.add(s_norm,
               add_spec_tpc(*plan,
                            kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec),
                            dk::hc_pre_rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::hc_pre_rmsnorm_fp8::grid(R),
                            -1,
                            0,
                            s_norm));
    }

    // Step 1: MME wqa_kv (+ idx_wproj sig=-1 on index sources) || optional L37..39 target_h capture || inline hc_proj_m0!
    const int s_qakv_mme = sb.alloc();
    plan->add_mme(br.mme.wqa_kv, S.x_fp8, lw.qa_kv.w.addr, S.qa_kv_raw, 0, s_norm, sb.get(s_norm), s_qakv_mme);
    sb.add(s_qakv_mme, br.mme.wqa_kv.signal_count);
    if (is_idx_src) {
        plan->add_mme(br.mme.idx_wproj, S.x_norm, lw.idx_weights_proj.addr, idx_w_hbm_.addr(), 0, s_norm, sb.get(s_norm), -1);
    }
    if (Dsv41Topology::is_target_layer(layer_id)) {
        const std::array<DirectTpcTensor, 7> t = {
            make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(target_h_hbm_[layer_id - 37u].addr(), DType::BF16, Dsv41Dims::H, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
        };
        const std::array<uint32_t, 2> srfs = {4u, 0u};
        plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), s_norm, sb.get(s_norm), -1, 0xf, {}, {}, 0);
    }
    if (inline_hc_attn) {
        if (wrote_hc_rrms && br.mme.has_hc_proj_bf16) {
            plan->add_mme(br.mme.hc_proj_bf16, x_res_hbm_.addr(), hc_attn_fn_bf16_addr(layer_id),
                          hc_raw_mixes_hbm_.addr(), 0, s_norm, sb.get(s_norm), -1);
        } else {
            const std::array<DirectTpcTensor, 10> hc_t = {
                make_t2(x_res_hbm_.addr(), DType::BF16, 4u * Dsv41Dims::H, R),
                make_t3(hc_attn_fn_bf16_addr(layer_id), DType::BF16, 4u * Dsv41Dims::H, 24u, 1u),
                make_t2(hc_raw_mixes_hbm_.addr(), DType::F32, 24u, R),
                make_t2(hc_rrms_hbm_.addr(), DType::F32, 1u, R),
                make_t2(hc_attn_scale_all_hbm_.addr() + uint64_t(layer_id) * 3ull * 4ull, DType::F32, 3u, 1u),
                make_t2(hc_attn_base_all_hbm_.addr() + uint64_t(layer_id) * 24ull * 4ull, DType::F32, 24u, 1u),
                make_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                make_t1(hc_attn_lid_hbm_.addr(), DType::I32, 2u),
            };
            const std::array<uint32_t, 5> srfs0 = {
                0u, dk::f32_bits(dk::dsv41::kRmsNormEps), dk::f32_bits(1.0e-6f), 20u,
                4u /*force_li0*/ | (wrote_hc_rrms ? 8u /*skip_rrms*/ : 0u)};
            plan->add_tpc(kernels_->get("direct_hc_proj_m0"), hc_t, srfs0, 24u, 24u,
                          s_norm, sb.get(s_norm), -1, 0xf, {}, {}, 0);
        }
    }

    // Step 2: Fused qakv_dq + q_norm_fp8 + kv_norm_rope_win_scatter (Mode 0, split_qkv grid=2*R) -> wqb/wqb_idx MME
    const uint64_t win_layer_base = backbone_win_kv_hbm_.addr() + uint64_t(layer_id) * win_layer_bytes_;
    const int s_qnorm = sb.alloc();
    {
        const uint32_t ag_items = 2u * R;
        const std::array<DirectTpcTensor, 12> t = {
            make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
            make_t2(S.x_scale, DType::F32, 1, R),
            make_t1(lw.qa_kv.s_interleaved.addr, DType::F32, Dsv41Dims::QA_KV_DIM),
            make_t1(lw.q_norm.addr, DType::BF16, Dsv41Dims::Q_LORA),
            make_t1(lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
            make_t2(S.qr_fp8, DType::F8, Dsv41Dims::Q_LORA, R),
            make_t2(S.qr_s, DType::F32, 1, R),
            make_t3(win_layer_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R),
            make_t2(cos_addr, DType::F32, 32, max_rope_seq_),
            make_t2(sin_addr, DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 4> srfs = {
            0u /*mode=0*/,
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0f / float(Dsv41Dims::Q_LORA)),
            1u | 4u /*use_pow2 | split_qkv*/,
        };
        plan->add_tpc(ag_isa, t, srfs, ag_items, active_tpc_count(ag_items),
                      s_qakv_mme, sb.get(s_qakv_mme), s_qnorm, 0xf, {}, {}, 0);
        sb.add(s_qnorm, active_tpc_count(ag_items));
    }

    const uint32_t qb_cols = is_idx_src ? (Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM) : Dsv41Dims::QB_DIM;
    const MmeTemplate& qb_tmpl = is_idx_src ? br.mme.wqb_idx : br.mme.wqb;
    const int s_qb_mme = sb.alloc();
    plan->add_mme(qb_tmpl, S.qr_fp8, lw.qb.w.addr, S.q_raw, 0, s_qnorm, sb.get(s_qnorm), s_qb_mme);
    sb.add(s_qb_mme, qb_tmpl.signal_count);

    // Ratio-2 KV source: cast S.x_norm -> S.comp_x_f32 in wqb MME shadow, then MME comp_wkv/wgate (sig=-1, zero TPC race!)
    if (is_kv_src && pool >= 0 && ratio == 2) {
        const int s_cast = sb.alloc();
        const std::array<DirectTpcTensor, 7> t = {
            make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.comp_x_f32, DType::F32, Dsv41Dims::H, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
        };
        const std::array<uint32_t, 2> srfs = {0u, 0u};
        plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), s_qnorm, sb.get(s_qnorm), s_cast, 0xf, {}, {}, 0);
        sb.add(s_cast, active_tpc_count(R));
        plan->add_mme(br.mme.comp_wkv_f32, S.comp_x_f32, lw.comp_wkv.addr, comp_kv_f32_hbm_.addr(), 0, s_cast, sb.get(s_cast), -1);
        plan->add_mme(br.mme.comp_wkv_f32, S.comp_x_f32, lw.comp_wgate.addr, comp_sc_f32_hbm_.addr(), 0, s_cast, sb.get(s_cast), -1);
    }

    // Step 3: Fused 16-head qb_dq + Q_RoPE (non-idx_src, 32/40 layers!) OR dq + split_qb + Q/idx_q RoPE (8 idx_src layers)
    int s_q_ready = s_qb_mme;
    if (!is_idx_src) {
        const uint32_t qh_items = Dsv41Dims::N_LOCAL_HEADS * R;
        const std::array<DirectTpcTensor, 12> t = {
            make_t2(S.q_raw, DType::BF16, qb_cols, R),
            make_t2(S.qr_s, DType::F32, 1, R),
            make_t1(lw.qb.s_interleaved.addr, DType::F32, qb_cols),
            make_t1(lw.q_norm.addr, DType::BF16, Dsv41Dims::Q_LORA),
            make_t1(lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
            make_t3(q_all_hbm_.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
            make_t2(S.qr_s, DType::F32, 1, R),
            make_t3(win_layer_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R),
            make_t2(cos_addr, DType::F32, 32, max_rope_seq_),
            make_t2(sin_addr, DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 4> srfs = {
            1u /*mode=1*/,
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0f / float(Dsv41Dims::Q_LORA)),
            0u,
        };
        plan->add_tpc(ag_isa, t, srfs, qh_items, active_tpc_count(qh_items),
                      s_qb_mme, sb.get(s_qb_mme), -1, 0xf, {}, {}, 0);
    } else {
        const int s_qb_dq = sb.alloc();
        {
            const uint32_t np = (R <= 6) ? 4u : 1u;
            const std::array<DirectTpcTensor, 5> t = {
                make_t2(S.q_raw, DType::BF16, qb_cols, R),
                make_t2(S.qr_s, DType::F32, 1, R),
                make_t1(lw.qb.s_interleaved.addr, DType::F32, qb_cols),
                make_t2(S.q_raw, DType::BF16, qb_cols, R),
                make_t2(S.q_dq_full, DType::BF16, qb_cols, R),
            };
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, np};
            const auto sw = srfs.words();
            sb.add(s_qb_dq,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                                dk::fp8_dq_add_bf16::kSpec,
                                t,
                                sw,
                                dk::fp8_dq_add_bf16::grid(R, np),
                                s_qb_mme,
                                sb.get(s_qb_mme),
                                s_qb_dq));
        }

        s_q_ready = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> t = {
                make_t2(S.q_dq_full, DType::BF16, qb_cols, R),
                make_t2(q_all_hbm_.addr(), DType::BF16, Dsv41Dims::QB_DIM, R),
                make_t2(idx_q_hbm_.addr(), DType::BF16, Dsv41Dims::IDX_Q_DIM, R),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            };
            const std::array<uint32_t, 2> srfs = {2u /*split_qb*/, 0u};
            plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), s_qb_dq, sb.get(s_qb_dq), s_q_ready, 0xf, {}, {}, 0);
            sb.add(s_q_ready, active_tpc_count(R));
        }

        // Q-RoPE only (KV scatter already performed in fused Mode 0!)
        {
            const std::array<DirectTpcTensor, 9> t = {
                make_t3(q_all_hbm_.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                make_t3(q_all_hbm_.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t1(lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                make_t3(win_layer_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R),
                make_t2(cos_addr, DType::F32, 32, max_rope_seq_),
                make_t2(sin_addr, DType::F32, 32, max_rope_seq_),
            };
            const dk::mla_rope_kv_scatter::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::mla_rope_kv_scatter::kFlagDoQRope,
            };
            const auto sw = srfs.words();
            add_spec_tpc(*plan,
                         kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                         dk::mla_rope_kv_scatter::kSpec,
                         t,
                         sw,
                         dk::mla_rope_kv_scatter::grid(R),
                         s_q_ready,
                         sb.get(s_q_ready),
                         -1);
        }

        // Rotate idx_q [128, 32, R] in-place on index source layers (disjoint from q_all_hbm_ -> wait=s_q_ready, sig=-1!)
        {
            const std::array<DirectTpcTensor, 9> t = {
                make_t3(idx_q_hbm_.addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, Dsv41Topology::kIdxHeads, R),
                make_t3(idx_q_hbm_.addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, Dsv41Topology::kIdxHeads, R),
                make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t1(lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                make_t3(backbone_win_kv_hbm_.addr(), DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R),
                make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
                make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            };
            const dk::mla_rope_kv_scatter::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::mla_rope_kv_scatter::kFlagDoQRope,
            };
            const auto sw = srfs.words();
            add_spec_tpc(*plan,
                         kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                         dk::mla_rope_kv_scatter::kSpec,
                         t,
                         sw,
                         dk::mla_rope_kv_scatter::grid(R),
                         s_q_ready,
                         sb.get(s_q_ready),
                         -1);
        }
    }

    // Step 4 (L20 ratio-1 KV source only): MME comp_wkv_bf16 (wait=s_q_ready -> strictly after s_q_ready!) ->
    // comp_norm -> idx_wk -> idx_k_norm -> RoPE + scatter directly in-plan!
    if (is_kv_src && pool >= 0 && ratio == 1) {
        const uint32_t comp_cap = unit_rows_per_pool_[pool];
        const int s_cproj = sb.alloc();
        plan->add_mme(br.mme.comp_wkv_bf16, S.x_norm, lw.comp_wkv.addr, S.comp_kv_f32, 0, s_q_ready, sb.get(s_q_ready), s_cproj);
        sb.add(s_cproj, br.mme.comp_wkv_bf16.signal_count);

        const int s_lat_ready = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                make_t2(S.comp_kv_f32, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t1(lw.comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                make_t2(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t2(S.comp_x_f32, DType::F8, Dsv41Dims::KV_DIM, R),
                make_t2(S.comp_valid, DType::F32, 1, R),
            };
            const dk::rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
            };
            const auto sw = srfs.words();
            sb.add(s_lat_ready,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::rmsnorm_fp8::kSpec),
                                dk::rmsnorm_fp8::kSpec,
                                t,
                                sw,
                                dk::rmsnorm_fp8::grid(R),
                                s_cproj,
                                sb.get(s_cproj),
                                s_lat_ready));
        }

        const int s_idxwk = sb.alloc();
        plan->add_mme(br.mme.idx_wk, S.comp_lat_bf16, lw.idx_wk.addr, S.idx_k_raw, 0, s_lat_ready, sb.get(s_lat_ready), s_idxwk);
        sb.add(s_idxwk, br.mme.idx_wk.signal_count);

        const int s_idxkn = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                make_t2(S.idx_k_raw, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                make_t1(lw.idx_k_norm.addr, DType::BF16, Dsv41Topology::kIdxHeadDim),
                make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                make_t2(S.comp_kv_f32, DType::F8, Dsv41Topology::kIdxHeadDim, R),
                make_t2(S.comp_sc_f32, DType::F32, 1, R),
            };
            const dk::rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Topology::kIdxHeadDim),
                dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
            };
            const auto sw = srfs.words();
            sb.add(s_idxkn,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::rmsnorm_fp8::kSpec),
                                dk::rmsnorm_fp8::kSpec,
                                t,
                                sw,
                                dk::rmsnorm_fp8::grid(R),
                                s_idxwk,
                                sb.get(s_idxwk),
                                s_idxkn));
        }
        {
            const std::array<DirectTpcTensor, 7> t_lat = {
                make_t2(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t3(global_comp_kv_hbm_[pool].addr(), DType::BF16, Dsv41Dims::KV_DIM, comp_cap, total_comp_kv_units_),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t2(lat_cslots_addr(1u), DType::I32, 2, R),
                make_t1(S.comp_valid, DType::I32, R),
                make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
                make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            };
            const std::array<uint32_t, 2> srfs = {3u, 1u /*always_valid*/};
            plan->add_tpc(aux_isa, t_lat, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, {}, {}, 0);
        }
        {
            const std::array<DirectTpcTensor, 7> t_ik = {
                make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                make_t3(global_idx_k_hbm_[pool].addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, comp_cap, total_kv_units_),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t2(comp_slots_r1_hbm_.addr(), DType::I32, 2, R),
                make_t1(S.comp_valid, DType::I32, R),
                make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
                make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            };
            const std::array<uint32_t, 2> srfs = {3u, 1u /*always_valid*/};
            plan->add_tpc(aux_isa, t_ik, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, {}, {}, 0);
        }
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_comp_r2_1row() {
    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    const std::array<DirectTpcTensor, 8> t = {
        make_t3(comp_kv_f32_hbm_.addr(), DType::F32, Dsv41Dims::KV_DIM, 1, 1),
        make_t3(comp_sc_f32_hbm_.addr(), DType::F32, Dsv41Dims::KV_DIM, 1, 1),
        make_t3(comp_kv_state_hbm_[0].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1),
        make_t3(comp_score_state_hbm_[0].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1),
        make_t1(resident_.weights.layers[2].comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
        make_t2(rope_pos_hbm_.addr(), DType::I32, 1, 1),
        make_t3(comp_lat_hbm_.addr(), DType::BF16, Dsv41Dims::KV_DIM, 1, 1),
        make_t2(comp_valid_hbm_.addr(), DType::I32, 1, 1),
    };
    const std::array<int, 8> tags = {TAG_COMP1_KV_PROJ, TAG_COMP1_SC_PROJ, TAG_COMP_KV_STATE, TAG_COMP_SC_STATE,
                                     TAG_COMP1_NORM_W,  TAG_COMP1_POS,     TAG_COMP1_LAT_OUT, TAG_COMP1_VAL_OUT};
    const dk::kv_compress_r2::Srfs srfs{dk::dsv41::kRmsNormEps, Dsv41Topology::kCompStateLen, 0u};
    const auto sw = srfs.words();
    add_spec_tpc(*plan,
                 kernels_->get("direct_kv_compress_r2_safe"),
                 dk::kv_compress_r2::kSpec,
                 t,
                 sw,
                 dk::kv_compress_r2::grid_decode(1),
                 -1,
                 0,
                 -1,
                 tags);
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_comp_r2_single(const BucketRuntime& br, uint32_t layer_id) {
    // Single-slot K6 Ratio-2 KV Compressor finish (L2, L8, L14): pools all R rows into slot's kv_state/score_state
    // in ONE chained plan (cached via br.last_fast_slot -> 0 flushes, eliminates 6x per-row host syncs!).
    const auto& lw = resident_.weights.layers.at(layer_id);
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const int pool = Dsv41Topology::kv_pool_index(layer_id);
    const uint32_t comp_cap = unit_rows_per_pool_[pool];
    const uint64_t aux_isa = kernels_->get("direct_aux_ops");

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    const int s_lat_ready = sb.alloc();
    {
        const std::array<DirectTpcTensor, 8> t = {
            make_t3(comp_kv_f32_hbm_.addr(), DType::F32, Dsv41Dims::KV_DIM, R, 1),
            make_t3(comp_sc_f32_hbm_.addr(), DType::F32, Dsv41Dims::KV_DIM, R, 1),
            make_t3(comp_kv_state_hbm_[pool].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1),
            make_t3(comp_score_state_hbm_[pool].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1),
            make_t1(lw.comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
            make_t2(rope_pos_hbm_.addr(), DType::I32, R, 1),
            make_t3(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R, 1),
            make_t2(S.comp_valid, DType::I32, R, 1),
        };
        const std::array<int, 8> tags = {-1, -1, TAG_COMP_KV_STATE, TAG_COMP_SC_STATE, -1, -1, -1, -1};
        const dk::kv_compress_r2::Srfs srfs{dk::dsv41::kRmsNormEps, Dsv41Topology::kCompStateLen, 0u};
        const auto sw = srfs.words();
        sb.add(s_lat_ready,
               add_spec_tpc(*plan,
                            kernels_->get("direct_kv_compress_r2_safe"),
                            dk::kv_compress_r2::kSpec,
                            t,
                            sw,
                            dk::kv_compress_r2::grid_decode(1),
                            -1,
                            0,
                            s_lat_ready,
                            tags));
    }

    const int s_idxwk = sb.alloc();
    plan->add_mme(br.mme.idx_wk, S.comp_lat_bf16, lw.idx_wk.addr, S.idx_k_raw, 0, s_lat_ready, sb.get(s_lat_ready), s_idxwk);
    sb.add(s_idxwk, br.mme.idx_wk.signal_count);

    const int s_idxkn = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.idx_k_raw, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
            make_t1(lw.idx_k_norm.addr, DType::BF16, Dsv41Topology::kIdxHeadDim),
            make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
            make_t2(S.comp_kv_f32, DType::F8, Dsv41Topology::kIdxHeadDim, R),
            make_t2(S.comp_sc_f32, DType::F32, 1, R),
        };
        const dk::rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Topology::kIdxHeadDim),
            dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
        };
        const auto sw = srfs.words();
        sb.add(s_idxkn,
               add_spec_tpc(*plan,
                            kernels_->get(dk::rmsnorm_fp8::kSpec),
                            dk::rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::rmsnorm_fp8::grid(R),
                            s_idxwk,
                            sb.get(s_idxwk),
                            s_idxkn));
    }

    {
        const std::array<DirectTpcTensor, 7> t_lat = {
            make_t2(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
            make_t3(global_comp_kv_hbm_[pool].addr(), DType::BF16, Dsv41Dims::KV_DIM, comp_cap, total_comp_kv_units_),
            make_t1(comp_gpos_r2_hbm_.addr(), DType::I32, R),
            make_t2(lat_cslots_addr(2u), DType::I32, 2, R),
            make_t1(S.comp_valid, DType::I32, R),
            make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 2> srfs = {3u, 0u};
        plan->add_tpc(aux_isa, t_lat, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, {}, {}, 0);
    }
    {
        const std::array<DirectTpcTensor, 7> t_ik = {
            make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
            make_t3(global_idx_k_hbm_[pool].addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, comp_cap, total_kv_units_),
            make_t1(comp_gpos_r2_hbm_.addr(), DType::I32, R),
            make_t2(comp_slots_r2_hbm_.addr(), DType::I32, 2, R),
            make_t1(S.comp_valid, DType::I32, R),
            make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 2> srfs = {3u, 0u};
        plan->add_tpc(aux_isa, t_ik, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, {}, {}, 0);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_comp_r2_multi(const BucketRuntime& br, uint32_t layer_id) {
    // Multi-slot Parallel Ratio-2 KV Compressor (L2, L8, L14): ZERO runtime patching!
    // Uses direct_kv_compress_r2_safe(flags=8) across min(24, max_batch_) TPCs (disjoint slot_ids),
    // fused directly with idx_wk -> idx_k_norm -> rope_cond_scatter (comp_kv + idx_k) -> eliminates 72x per-row syncs!
    const auto& lw = resident_.weights.layers.at(layer_id);
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const int pool = Dsv41Topology::kv_pool_index(layer_id);
    const uint32_t comp_cap = unit_rows_per_pool_[pool];
    const uint64_t aux_isa = kernels_->get("direct_aux_ops");

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // Stage 1 (TPC, wait=-1 -> sig=s_lat_ready): parallel per-slot ratio-2 pool + tail-state update (flags=8)
    const int s_lat_ready = sb.alloc();
    {
        const std::array<DirectTpcTensor, 8> t = {
            make_t3(comp_kv_f32_hbm_.addr(), DType::F32, Dsv41Dims::KV_DIM, R, 1),
            make_t3(comp_sc_f32_hbm_.addr(), DType::F32, Dsv41Dims::KV_DIM, R, 1),
            make_t3(comp_kv_state_hbm_[pool].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, max_batch_),
            make_t3(comp_score_state_hbm_[pool].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, max_batch_),
            make_t1(lw.comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
            make_t2(comp_pos_slot_hbm_.addr(), DType::I32, 2, R),
            make_t3(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R, 1),
            make_t2(S.comp_valid, DType::I32, R, 1),
        };
        const dk::kv_compress_r2::Srfs srfs{dk::dsv41::kRmsNormEps, Dsv41Topology::kCompStateLen, 8u};
        const auto sw = srfs.words();
        sb.add(s_lat_ready,
               add_spec_tpc(*plan,
                            kernels_->get("direct_kv_compress_r2_safe"),
                            dk::kv_compress_r2::kSpec,
                            t,
                            sw,
                            dk::kv_compress_r2::grid_decode(max_batch_),
                            -1,
                            0,
                            s_lat_ready));
    }

    // Stage 2 (MME, wait=s_lat_ready -> sig=s_idxwk): idx_wk projection
    const int s_idxwk = sb.alloc();
    plan->add_mme(br.mme.idx_wk, S.comp_lat_bf16, lw.idx_wk.addr, S.idx_k_raw, 0, s_lat_ready, sb.get(s_lat_ready), s_idxwk);
    sb.add(s_idxwk, br.mme.idx_wk.signal_count);

    // Stage 3 (TPC, wait=s_idxwk -> sig=s_idxkn): idx_k_norm
    const int s_idxkn = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.idx_k_raw, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
            make_t1(lw.idx_k_norm.addr, DType::BF16, Dsv41Topology::kIdxHeadDim),
            make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
            make_t2(S.comp_kv_f32, DType::F8, Dsv41Topology::kIdxHeadDim, R),
            make_t2(S.comp_sc_f32, DType::F32, 1, R),
        };
        const dk::rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Topology::kIdxHeadDim),
            dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
        };
        const auto sw = srfs.words();
        sb.add(s_idxkn,
               add_spec_tpc(*plan,
                            kernels_->get(dk::rmsnorm_fp8::kSpec),
                            dk::rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::rmsnorm_fp8::grid(R),
                            s_idxwk,
                            sb.get(s_idxwk),
                            s_idxkn));
    }

    // Stage 4 & 5 (TPC, wait=s_idxkn -> sig=-1): conditional YaRN RoPE + scatter for global_comp_kv & global_idx_k
    {
        const std::array<DirectTpcTensor, 7> t_lat = {
            make_t2(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
            make_t3(global_comp_kv_hbm_[pool].addr(), DType::BF16, Dsv41Dims::KV_DIM, comp_cap, total_comp_kv_units_),
            make_t1(comp_gpos_r2_hbm_.addr(), DType::I32, R),
            make_t2(lat_cslots_addr(2u), DType::I32, 2, R),
            make_t1(S.comp_valid, DType::I32, R),
            make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 2> srfs = {3u, 0u};
        plan->add_tpc(aux_isa, t_lat, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, {}, {}, 0);
    }
    {
        const std::array<DirectTpcTensor, 7> t_ik = {
            make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
            make_t3(global_idx_k_hbm_[pool].addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, comp_cap, total_kv_units_),
            make_t1(comp_gpos_r2_hbm_.addr(), DType::I32, R),
            make_t2(comp_slots_r2_hbm_.addr(), DType::I32, 2, R),
            make_t1(S.comp_valid, DType::I32, R),
            make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 2> srfs = {3u, 0u};
        plan->add_tpc(aux_isa, t_ik, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, {}, {}, 0);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_comp_r2_finish(const BucketRuntime& br, uint32_t layer_id) {
    const auto& lw = resident_.weights.layers.at(layer_id);
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const int pool = Dsv41Topology::kv_pool_index(layer_id);
    const uint32_t comp_cap = unit_rows_per_pool_[pool];
    const uint64_t aux_isa = kernels_->get("direct_aux_ops");

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    const int s_idxwk = sb.alloc();
    plan->add_mme(br.mme.idx_wk, comp_lat_hbm_.addr(), lw.idx_wk.addr, S.idx_k_raw, 0, -1, 0, s_idxwk);
    sb.add(s_idxwk, br.mme.idx_wk.signal_count);

    const int s_idxkn = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.idx_k_raw, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
            make_t1(lw.idx_k_norm.addr, DType::BF16, Dsv41Topology::kIdxHeadDim),
            make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
            make_t2(S.comp_kv_f32, DType::F8, Dsv41Topology::kIdxHeadDim, R),
            make_t2(S.comp_sc_f32, DType::F32, 1, R),
        };
        const dk::rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Topology::kIdxHeadDim),
            dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
        };
        const auto sw = srfs.words();
        sb.add(s_idxkn,
               add_spec_tpc(*plan,
                            kernels_->get(dk::rmsnorm_fp8::kSpec),
                            dk::rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::rmsnorm_fp8::grid(R),
                            s_idxwk,
                            sb.get(s_idxwk),
                            s_idxkn));
    }

    {
        const std::array<DirectTpcTensor, 7> t_lat = {
            make_t2(comp_lat_hbm_.addr(), DType::BF16, Dsv41Dims::KV_DIM, R),
            make_t3(global_comp_kv_hbm_[pool].addr(), DType::BF16, Dsv41Dims::KV_DIM, comp_cap, total_comp_kv_units_),
            make_t1(comp_gpos_r2_hbm_.addr(), DType::I32, R),
            make_t2(lat_cslots_addr(2u), DType::I32, 2, R),
            make_t1(comp_valid_hbm_.addr(), DType::I32, R),
            make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 2> srfs = {3u, 0u};
        plan->add_tpc(aux_isa, t_lat, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, {}, {}, 0);
    }
    {
        const std::array<DirectTpcTensor, 7> t_ik = {
            make_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
            make_t3(global_idx_k_hbm_[pool].addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, comp_cap, total_kv_units_),
            make_t1(comp_gpos_r2_hbm_.addr(), DType::I32, R),
            make_t2(comp_slots_r2_hbm_.addr(), DType::I32, 2, R),
            make_t1(comp_valid_hbm_.addr(), DType::I32, R),
            make_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const std::array<uint32_t, 2> srfs = {3u, 0u};
        plan->add_tpc(aux_isa, t_ik, srfs, R, active_tpc_count(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, {}, {}, 0);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_o_group_quant(const BucketRuntime& br) {
    const auto& S = br.sram;
    const uint32_t R = br.R;
    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    const uint32_t items = 2u * R;
    const std::array<DirectTpcTensor, 5> t = {
        make_t3(o_bf16_hbm_.addr(), DType::BF16, Dsv41Dims::O_GROUP_IN, Dsv41Dims::O_LOCAL_GROUPS, R),
        make_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
        make_t2(S.o_g_s[0], DType::F32, 1, R),
        make_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
        make_t2(S.o_g_s[1], DType::F32, 1, R),
    };
    const std::array<uint32_t, 1> srfs = {1u};
    plan->add_tpc(kernels_->get("direct_o_group_quant_fp8"), t, srfs, items, active_tpc_count(items), -1, 0, -1, 0xf, {}, {}, 0);
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_attn_post(const BucketRuntime& br, uint32_t layer_id, bool skip_ogq) {
    const auto& lw = resident_.weights.layers.at(layer_id);
    const auto& S = br.sram;
    const uint32_t R = br.R;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    int s_woa_wait = -1;
    uint32_t s_woa_wait_tgt = 0u;
    if (!skip_ogq) {
        const int s_ogq = sb.alloc();
        const uint32_t items = 2u * R;
        const std::array<DirectTpcTensor, 5> t = {
            make_t3(o_bf16_hbm_.addr(), DType::BF16, Dsv41Dims::O_GROUP_IN, Dsv41Dims::O_LOCAL_GROUPS, R),
            make_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
            make_t2(S.o_g_s[0], DType::F32, 1, R),
            make_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
            make_t2(S.o_g_s[1], DType::F32, 1, R),
        };
        const std::array<uint32_t, 1> srfs = {1u};
        plan->add_tpc(kernels_->get("direct_o_group_quant_fp8"), t, srfs, items, active_tpc_count(items), -1, 0, s_ogq, 0xf, {}, {}, 0);
        sb.add(s_ogq, active_tpc_count(items));
        s_woa_wait = s_ogq;
        s_woa_wait_tgt = sb.get(s_ogq);
    }

    const int s_woa = sb.alloc();
    plan->add_mme_pair(br.mme.woa_1g,
                       S.o_g_fp8[0],
                       lw.wo_a.group_w_addr(0),
                       S.woa_raw[0],
                       S.o_g_fp8[1],
                       lw.wo_a.group_w_addr(1),
                       S.woa_raw[1],
                       s_woa_wait,
                       s_woa_wait_tgt,
                       s_woa);
    sb.add(s_woa, br.mme.woa_1g.signal_count * 2u);

    const int s_woa_q = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> t = {
            make_t2(S.woa_raw[0], DType::BF16, Dsv41Dims::O_LORA, R),
            make_t2(S.woa_raw[1], DType::BF16, Dsv41Dims::O_LORA, R),
            make_t2(S.o_g_s[0], DType::F32, 1, R),
            make_t2(S.o_g_s[1], DType::F32, 1, R),
            make_t1(lw.wo_a.s_interleaved.addr, DType::F32, Dsv41Dims::WOB_IN),
            make_t2(S.wob_fp8, DType::F8, Dsv41Dims::WOB_IN, R),
            make_t2(S.wob_s, DType::F32, 1, R),
        };
        const std::array<uint32_t, 1> srfs = {1u};
        plan->add_tpc(kernels_->get("direct_woa_dq_quant_fp8"), t, srfs, R, active_tpc_count(R), s_woa, sb.get(s_woa), s_woa_q, 0xf, {}, {}, 0);
        sb.add(s_woa_q, active_tpc_count(R));
    }

    const int s_wob = sb.alloc();
    plan->add_mme(br.mme.wob, S.wob_fp8, lw.wo_b.w.addr, S.attn_raw, 0, s_woa_q, sb.get(s_woa_q), s_wob);
    sb.add(s_wob, br.mme.wob.signal_count);

    static const bool enable_inline_hc_fast_ar = []() {
        const char* e = std::getenv("EP4_DIRECT_INLINE_HC_FAST_AR");
        return !(e && *e && std::strcmp(e, "0") == 0);
    }();
    if (enable_inline_hc_fast_ar && use_fast_ar_for(R) && has_hc_fn_bf16_ && (R == 1u || R == 6u)) {
        const std::array<DirectTpcTensor, 10> hc_t = {
            make_t2(x_res_hbm_.addr(), DType::BF16, 4u * Dsv41Dims::H, R),
            make_t3(hc_attn_fn_bf16_addr(layer_id), DType::BF16, 4u * Dsv41Dims::H, 24u, 1u),
            make_t2(hc_raw_mixes_hbm_.addr(), DType::F32, 24u, R),
            make_t2(hc_rrms_hbm_.addr(), DType::F32, 1u, R),
            make_t2(hc_attn_scale_all_hbm_.addr() + uint64_t(layer_id) * 3ull * 4ull, DType::F32, 3u, 1u),
            make_t2(hc_attn_base_all_hbm_.addr() + uint64_t(layer_id) * 24ull * 4ull, DType::F32, 24u, 1u),
            make_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            make_t1(hc_attn_lid_hbm_.addr(), DType::I32, 2u),
        };
        const std::array<uint32_t, 5> srfs1 = {
            1u, dk::f32_bits(dk::dsv41::kRmsNormEps), dk::f32_bits(1.0e-6f), 20u, 4u /*force_li0*/};
        plan->add_tpc(kernels_->get("direct_hc_sinkhorn_m1"), hc_t, srfs1, R, active_tpc_count(R),
                      s_woa_q, sb.get(s_woa_q), -1, 0xf, {}, {}, 0);
    }

    {
        const uint32_t np = (R == 1u) ? 20u : ((R <= 6u) ? 4u : 1u);
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.attn_raw, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.wob_s, DType::F32, 1, R),
            make_t1(lw.wo_b.s_interleaved.addr, DType::F32, Dsv41Dims::H),
            make_t2(S.attn_raw, DType::BF16, Dsv41Dims::H, R),
            make_t2(comm_send_addr(R), DType::BF16, Dsv41Dims::H, R),
        };
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, np};
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                     dk::fp8_dq_add_bf16::kSpec,
                     t,
                     sw,
                     dk::fp8_dq_add_bf16::grid(R, np),
                     s_wob,
                     sb.get(s_wob),
                     -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mla_slot(const BucketRuntime& br,
                                                                 bool has_comp,
                                                                 bool use_sel512,
                                                                 int32_t fixed_layer_id) {
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const uint32_t q_rows = R * Dsv41Dims::N_LOCAL_HEADS;
    const bool is_fixed = (fixed_layer_id >= 0);
    const uint32_t fli = is_fixed ? static_cast<uint32_t>(fixed_layer_id) : 0u;
    const uint64_t def_sink = resident_.weights.layers[fli].attn_sink.addr;
    const uint64_t def_win = is_fixed ? backbone_win_slot_addr(fli, 0) : backbone_win_kv_hbm_.addr();
    const uint64_t def_cos = has_comp ? rope_yarn_cos_hbm_.addr() : rope_base_cos_hbm_.addr();
    const uint64_t def_sin = has_comp ? rope_yarn_sin_hbm_.addr() : rope_base_sin_hbm_.addr();
    const int tag_q = is_fixed ? -1 : TAG_SLOT_Q;
    const int tag_o = is_fixed ? -1 : TAG_SLOT_O;
    const int tag_wmask = is_fixed ? -1 : TAG_SLOT_WIN_MASK;
    const int tag_rpos = is_fixed ? -1 : TAG_SLOT_ROPE_POS;
    const int tag_sink = is_fixed ? -1 : TAG_SLOT_ATTN_SINK;
    const int tag_cos = is_fixed ? -1 : TAG_SLOT_ROPE_COS;
    const int tag_sin = is_fixed ? -1 : TAG_SLOT_ROPE_SIN;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // Tile 0: Window W=256
    const int s_qk0 = sb.alloc();
    plan->add_mme(br.mme.mla_qk_w256,
                  q_all_hbm_.addr(),
                  def_win,
                  S.mla_S,
                  0,
                  -1,
                  0,
                  s_qk0,
                  {tag_q, TAG_WIN_KV, -1, -1});
    sb.add(s_qk0, br.mme.mla_qk_w256.signal_count);

    const int s_sm0 = sb.alloc();
    {
        uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagUseMaskTensor |
                            dk::mla_softmax_sram::kFlagBinaryMask;
        if (!has_comp) sm_flags |= dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink;
        const std::array<DirectTpcTensor, 8> t = {
            make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
            make_t2(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t1(def_sink, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
            make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
            make_t2(S.mla_m, DType::F32, 1, q_rows),
            make_t2(S.mla_l, DType::F32, 1, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
        };
        const std::array<int, 8> tags = {-1, tag_wmask, tag_rpos, tag_sink, -1, -1, -1, -1};
        const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R, sm_flags};
        const auto sw = srfs.words();
        sb.add(s_sm0,
               add_spec_tpc(*plan,
                            kernels_->get("direct_mla_softmax_bin_bf16"),
                            dk::mla_softmax_sram::kSpec,
                            t,
                            sw,
                            dk::mla_softmax_sram::grid(q_rows),
                            s_qk0,
                            sb.get(s_qk0),
                            s_sm0,
                            tags));
    }

    const int s_pv0 = sb.alloc();
    plan->add_mme(br.mme.mla_pv_w256,
                  S.mla_P,
                  def_win,
                  S.mla_PV,
                  0,
                  s_sm0,
                  sb.get(s_sm0),
                  s_pv0,
                  {-1, TAG_WIN_KV, -1, -1});
    sb.add(s_pv0, br.mme.mla_pv_w256.signal_count);

    int s_tile0 = has_comp ? sb.alloc() : -1;
    {
        uint32_t acc_flags = dk::mla_pv_accum_sram::kFlagIsFirst;
        if (!has_comp) acc_flags |= dk::mla_pv_accum_sram::kFlagIsLast | dk::mla_pv_accum_sram::kFlagDoInvRope;
        const std::array<DirectTpcTensor, 10> t = {
            make_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            make_t2(S.mla_l, DType::F32, 1, q_rows),
            make_t2(o_bf16_hbm_.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(o_bf16_hbm_.addr(), DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t2(def_cos, DType::F32, 32, max_rope_seq_),
            make_t2(def_sin, DType::F32, 32, max_rope_seq_),
        };
        const std::array<int, 10> tags = {
            -1, -1, -1, -1, tag_o, -1, -1, tag_rpos, tag_cos, tag_sin};
        const dk::mla_pv_accum_sram::Srfs srfs{Dsv41Dims::N_LOCAL_HEADS, R, acc_flags};
        const auto sw = srfs.words();
        const uint32_t c = add_spec_tpc(*plan,
                                        kernels_->get(dk::mla_pv_accum_sram::kSpec),
                                        dk::mla_pv_accum_sram::kSpec,
                                        t,
                                        sw,
                                        dk::mla_pv_accum_sram::grid(q_rows),
                                        s_pv0,
                                        sb.get(s_pv0),
                                        s_tile0,
                                        tags);
        if (s_tile0 >= 0) sb.add(s_tile0, c);
    }

    if (has_comp) {
        const MmeTemplate& qk1 = (use_sel512 && br.mme.has_sel_mla) ? br.mme.mla_sel_qk_w512 : br.mme.mla_qk_w512;
        const MmeTemplate& pv1 = (use_sel512 && br.mme.has_sel_mla) ? br.mme.mla_sel_pv_w512 : br.mme.mla_pv_w512;
        const int kv_tag = (is_fixed && use_sel512) ? -1 : (use_sel512 ? TAG_SLOT_SEL_KV : TAG_COMP_KV);
        const int mk_tag = (is_fixed && use_sel512) ? -1 : (use_sel512 ? TAG_SLOT_SEL_MASK : TAG_SLOT_COMP_MASK);
        const uint64_t def_kv = use_sel512 ? sel_kv_hbm_.addr() : global_comp_kv_hbm_[0].addr();
        const uint64_t def_mk = use_sel512 ? sel_mask_hbm_.addr() : comp_mask_r2_hbm_.addr();

        const int s_qk1 = sb.alloc();
        plan->add_mme(qk1, q_all_hbm_.addr(), def_kv, S.mla_S, 0, s_tile0, sb.get(s_tile0), s_qk1, {tag_q, kv_tag, -1, -1});
        sb.add(s_qk1, qk1.signal_count);

        const int s_sm1 = sb.alloc();
        {
            const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink |
                                      dk::mla_softmax_sram::kFlagUseMaskTensor | dk::mla_softmax_sram::kFlagBinaryMask;
            const std::array<DirectTpcTensor, 8> t = {
                make_t2(S.mla_S, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                make_t2(def_mk, DType::BF16, Dsv41Topology::kCompTileW, R),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t1(def_sink, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                make_t2(S.mla_P, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                make_t2(S.mla_m, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            };
            const std::array<int, 8> tags = {-1, mk_tag, tag_rpos, tag_sink, -1, -1, -1, -1};
            const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R, sm_flags};
            const auto sw = srfs.words();
            sb.add(s_sm1,
                   add_spec_tpc(*plan,
                                kernels_->get("direct_mla_softmax_bin_bf16"),
                                dk::mla_softmax_sram::kSpec,
                                t,
                                sw,
                                dk::mla_softmax_sram::grid(q_rows),
                                s_qk1,
                                sb.get(s_qk1),
                                s_sm1,
                                tags));
        }

        const int s_pv1 = sb.alloc();
        plan->add_mme(pv1, S.mla_P, def_kv, S.mla_PV, 0, s_sm1, sb.get(s_sm1), s_pv1, {-1, kv_tag, -1, -1});
        sb.add(s_pv1, pv1.signal_count);

        {
            const std::array<DirectTpcTensor, 10> t = {
                make_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t2(o_bf16_hbm_.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(o_bf16_hbm_.addr(), DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R),
                make_t2(def_cos, DType::F32, 32, max_rope_seq_),
                make_t2(def_sin, DType::F32, 32, max_rope_seq_),
            };
            const std::array<int, 10> tags = {
                -1, -1, -1, -1, tag_o, -1, -1, tag_rpos, tag_cos, tag_sin};
            const dk::mla_pv_accum_sram::Srfs srfs{
                Dsv41Dims::N_LOCAL_HEADS,
                R,
                dk::mla_pv_accum_sram::kFlagIsLast | dk::mla_pv_accum_sram::kFlagDoInvRope,
            };
            const auto sw = srfs.words();
            add_spec_tpc(*plan,
                         kernels_->get(dk::mla_pv_accum_sram::kSpec),
                         dk::mla_pv_accum_sram::kSpec,
                         t,
                         sw,
                         dk::mla_pv_accum_sram::grid(q_rows),
                         s_pv1,
                         sb.get(s_pv1),
                         -1,
                         tags);
        }
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mla_bslot(const BucketRuntime& br,
                                                                  const FullMmeBundle::BslotMmeSet& ms,
                                                                  uint32_t group_idx) {
    // Consolidated 5-Plan Zero-Patch Batched Per-Slot Decode MLA (covers ALL 40 layers via 5 shared plans!):
    //   group_idx == 0: L0..L1 win_only (base RoPE)
    //   group_idx in 1..4: KV pools 0..3 (L2..7, L8..13, L14..19 ratio-2; L20..39 ratio-1; yarn RoPE)
    //   Mode 7 (flags bit 16) reads cur_li = bslot_layer_id_hbm_[0], gathers backbone_win_kv[cur_li*max_batch + sid]
    //   into S.bslot_win_kv AND copies attn_sink_all[cur_li] -> bslot_cur_sink_hbm_; Mode 8 increments cur_li
    //   in the MME qk0 shadow (strict Single-Fence-Counter total order: s_gwin < s_qk0 < s_qk1 < s_pv1)!
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const uint32_t B = ms.B;
    const uint32_t R_eff = B * ms.rows_per_slot;
    const uint32_t q_rows = R_eff * Dsv41Dims::N_LOCAL_HEADS;
    const uint32_t pvoq_items = 2u * R;
    const bool has_comp = (group_idx > 0u);
    const uint32_t pool_u = has_comp ? (group_idx - 1u) : 0u;
    const uint32_t ratio = has_comp ? ((pool_u < 3u) ? 2u : 1u) : 0u;
    const uint64_t aux_isa = kernels_->get("direct_bslot_kv_gather");
    const uint64_t pvoq_isa = kernels_->get("direct_mla_pv_accum_oq");
    const uint32_t n_bb_layers = static_cast<uint32_t>(resident_.weights.layers.size());
    const uint64_t cos_a = has_comp ? rope_yarn_cos_hbm_.addr() : rope_base_cos_hbm_.addr();
    const uint64_t sin_a = has_comp ? rope_yarn_sin_hbm_.addr() : rope_base_sin_hbm_.addr();

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. Gather B slots' window KV [512, 256, 40*max_batch] -> S.bslot_win_kv [512, 256, B] + copy attn_sink[li]!
    const int s_gwin = sb.alloc();
    {
        const uint32_t np = std::max<uint32_t>(3u, (24u + B - 1u) / B);
        const std::array<DirectTpcTensor, 7> t = {
            make_t3(backbone_win_kv_hbm_.addr(), DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap,
                    n_bb_layers * max_batch_),
            make_t1(bslot_win_ids_hbm_.addr(), DType::I32, B),
            make_t3(S.bslot_win_kv, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, B),
            make_t2(attn_sink_all_hbm_.addr(), DType::F32, Dsv41Dims::N_LOCAL_HEADS, n_bb_layers),
            make_t1(bslot_cur_sink_hbm_.addr(), DType::F32, Dsv41Dims::N_LOCAL_HEADS),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_win_ids_hbm_.addr(), DType::I32, B),
        };
        const std::array<uint32_t, 2> srfs = {7u /*mode=gather_bslot_kv*/, (1u << 16) | np};
        plan->add_tpc(aux_isa, t, srfs, B * np, active_tpc_count(B * np), -1, 0, s_gwin, 0xf, {}, {}, 0);
        sb.add(s_gwin, active_tpc_count(B * np));
    }

    auto emit_inc_layer_id = [&]() {
        const std::array<DirectTpcTensor, 7> t = {
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
        };
        const std::array<uint32_t, 2> srfs = {8u /*mode=inc_bslot_layer_id*/, 0u};
        plan->add_tpc(aux_isa, t, srfs, 1u, 1u, s_gwin, sb.get(s_gwin), -1, 0xf, {}, {}, 0);
    };

    if (!has_comp) {
        // Window-only (L0, L1)
        const int s_qk0 = sb.alloc();
        plan->add_mme(ms.qk_w256, q_all_hbm_.addr(), S.bslot_win_kv, S.mla_S, 0,
                      s_gwin, sb.get(s_gwin), s_qk0);
        sb.add(s_qk0, ms.qk_w256.signal_count);

        emit_inc_layer_id();

        const int s_sm0 = sb.alloc();
        {
            const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagIsLast |
                                      dk::mla_softmax_sram::kFlagUseSink | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                      dk::mla_softmax_sram::kFlagBinaryMask;
            const std::array<DirectTpcTensor, 8> t = {
                make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                make_t2(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R_eff),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R_eff),
                make_t1(bslot_cur_sink_hbm_.addr(), DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                make_t2(S.mla_m, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            };
            const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R_eff, sm_flags};
            const auto sw = srfs.words();
            sb.add(s_sm0, add_spec_tpc(*plan, kernels_->get("direct_mla_softmax_bin_bf16"), dk::mla_softmax_sram::kSpec,
                                       t, sw, dk::mla_softmax_sram::grid(q_rows), s_qk0, sb.get(s_qk0), s_sm0));
        }

        const int s_pv0 = sb.alloc();
        plan->add_mme(ms.pv_w256, S.mla_P, S.bslot_win_kv, S.mla_PV, 0, s_sm0, sb.get(s_sm0), s_pv0);
        sb.add(s_pv0, ms.pv_w256.signal_count);

        {
            const std::array<DirectTpcTensor, 11> t = {
                make_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R_eff),
                make_t2(cos_a, DType::F32, 32, max_rope_seq_),
                make_t2(sin_a, DType::F32, 32, max_rope_seq_),
                make_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[0], DType::F32, 1, R),
                make_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[1], DType::F32, 1, R),
            };
            const std::array<uint32_t, 1> srfs = {1u | 2u | 4u /*is_first | use_pow2 | do_inv_rope*/};
            plan->add_tpc(pvoq_isa, t, srfs, pvoq_items, active_tpc_count(pvoq_items),
                          s_pv0, sb.get(s_pv0), -1, 0xf, {}, {}, 0);
        }
    } else {
        // Window + Compressed (L2..L39, clen <= 512): Strict total-order fence-monotonic overlapped pipeline!
        //   TPC FIFO: gwin (-1) -> gcomp (-1) -> inc_li (s_gwin) -> sm0 (s_qk0) -> sm1 (s_qk1) -> acc1 (s_pv1)
        //   MME FIFO: qk0 (s_gwin) -> qk1 (s_gcomp) -> pv0->O_acc (s_sm0) -> pv1->PV (s_sm1)
        const uint64_t comp_mask_a = (ratio == 2u) ? comp_mask_r2_hbm_.addr() : comp_mask_r1_hbm_.addr();

        const int s_gcomp = sb.alloc();
        {
            const uint32_t np = std::max<uint32_t>(3u, (24u + B - 1u) / B);
            const std::array<DirectTpcTensor, 7> t = {
                make_t3(global_comp_kv_hbm_[pool_u].addr(), DType::BF16, Dsv41Dims::KV_DIM,
                        unit_rows_per_pool_[pool_u], total_comp_kv_units_),
                make_t1(bslot_unit_ids_hbm_.addr(), DType::I32, B),
                make_t3(S.bslot_comp_kv, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kCompTileW, B),
                make_t1(bslot_unit_ids_hbm_.addr(), DType::I32, B),
                make_t1(bslot_unit_ids_hbm_.addr(), DType::I32, B),
                make_t1(bslot_unit_ids_hbm_.addr(), DType::I32, B),
                make_t1(bslot_unit_ids_hbm_.addr(), DType::I32, B),
            };
            const std::array<uint32_t, 2> srfs = {7u /*mode=gather_bslot_kv*/, np};
            plan->add_tpc(aux_isa, t, srfs, B * np, active_tpc_count(B * np), -1, 0, s_gcomp, 0xf, {}, {}, 0);
            sb.add(s_gcomp, active_tpc_count(B * np));
        }

        const int s_qk0 = sb.alloc();
        plan->add_mme(ms.qk_w256, q_all_hbm_.addr(), S.bslot_win_kv, S.mla_S, 0,
                      s_gwin, sb.get(s_gwin), s_qk0);
        sb.add(s_qk0, ms.qk_w256.signal_count);

        const int s_qk1 = sb.alloc();
        plan->add_mme(ms.qk_w512, q_all_hbm_.addr(), S.bslot_comp_kv, S.mla_S1, 0,
                      s_gcomp, sb.get(s_gcomp), s_qk1);
        sb.add(s_qk1, ms.qk_w512.signal_count);

        emit_inc_layer_id();

        const int s_sm0 = sb.alloc();
        {
            const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                      dk::mla_softmax_sram::kFlagBinaryMask;
            const std::array<DirectTpcTensor, 8> t = {
                make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                make_t2(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R_eff),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R_eff),
                make_t1(bslot_cur_sink_hbm_.addr(), DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                make_t2(S.mla_m, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            };
            const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R_eff, sm_flags};
            const auto sw = srfs.words();
            sb.add(s_sm0, add_spec_tpc(*plan, kernels_->get("direct_mla_softmax_bin_bf16"), dk::mla_softmax_sram::kSpec,
                                       t, sw, dk::mla_softmax_sram::grid(q_rows), s_qk0, sb.get(s_qk0), s_sm0));
        }

        // Direct pv0 -> S.mla_O_acc, sharing `s_pv1` with pv1 so acc1 waits for BOTH pv0 and pv1!
        const int s_pv1 = sb.alloc();
        plan->add_mme(ms.pv_w256, S.mla_P, S.bslot_win_kv, S.mla_O_acc, 0,
                      s_sm0, sb.get(s_sm0), s_pv1);
        sb.add(s_pv1, ms.pv_w256.signal_count);

        const int s_sm1 = sb.alloc();
        {
            const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink |
                                      dk::mla_softmax_sram::kFlagUseMaskTensor | dk::mla_softmax_sram::kFlagBinaryMask;
            const std::array<DirectTpcTensor, 8> t = {
                make_t2(S.mla_S1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                make_t2(comp_mask_a, DType::BF16, Dsv41Topology::kCompTileW, R_eff),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R_eff),
                make_t1(bslot_cur_sink_hbm_.addr(), DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                make_t2(S.mla_P1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                make_t2(S.mla_m, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            };
            const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R_eff, sm_flags};
            const auto sw = srfs.words();
            sb.add(s_sm1, add_spec_tpc(*plan, kernels_->get("direct_mla_softmax_bin_bf16"), dk::mla_softmax_sram::kSpec,
                                       t, sw, dk::mla_softmax_sram::grid(q_rows), s_qk1, sb.get(s_qk1), s_sm1));
        }

        plan->add_mme(ms.pv_w512, S.mla_P1, S.bslot_comp_kv, S.mla_PV, 0,
                      s_sm1, sb.get(s_sm1), s_pv1);
        sb.add(s_pv1, ms.pv_w512.signal_count);

        {
            const std::array<DirectTpcTensor, 11> t = {
                make_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t1(rope_pos_hbm_.addr(), DType::I32, R_eff),
                make_t2(cos_a, DType::F32, 32, max_rope_seq_),
                make_t2(sin_a, DType::F32, 32, max_rope_seq_),
                make_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[0], DType::F32, 1, R),
                make_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[1], DType::F32, 1, R),
            };
            const std::array<uint32_t, 1> srfs = {2u | 4u /*use_pow2 | do_inv_rope*/};
            plan->add_tpc(pvoq_isa, t, srfs, pvoq_items, active_tpc_count(pvoq_items),
                          s_pv1, sb.get(s_pv1), -1, 0xf, {}, {}, 0);
        }
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mla_bslot_sel512(const BucketRuntime& br,
                                                                         const FullMmeBundle::BslotMmeSet& ms) {
    // Batched-Slot: Zero-Patch Batched-Slot Window (W=256) + K6 Selected-512 (W=512) MLA + Fused InvRoPE/OGQ!
    // Strict total-order fence-monotonic overlapped pipeline (reused across ALL 38 K6 layers L2..L39):
    //   MME FIFO: qk1 (-1 -> s_qk1) -> qk0 (s_gwin -> s_qk0) -> pv1->O_acc (s_sm1 -> s_pv_all) -> pv0->PV (s_sm0 -> s_pv_all)
    //   TPC FIFO: gwin (-1 -> s_gwin) -> inc_li (-1) -> sm1[first] (s_qk1 -> s_sm1) -> sm0[last+sink] (s_qk0 -> s_sm0) -> pvoq (s_pv_all)
    //   - MME qk1 (sel_kv_hbm_) starts IMMEDIATELY at wait=-1, hiding TPC gwin (window KV gather) 100% in MME shadow!
    //   - TPC wait order: s_qk1 < s_qk0 < s_pv_all (strictly monotonic!); MME wait order: s_gwin < s_sm1 < s_sm0 (strictly monotonic!)
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const uint32_t B = ms.B;
    const uint32_t R_eff = B * ms.rows_per_slot;
    const uint32_t q_rows = R_eff * Dsv41Dims::N_LOCAL_HEADS;
    const uint32_t pvoq_items = 2u * R;
    const uint64_t aux_isa = kernels_->get("direct_bslot_kv_gather");
    const uint64_t pvoq_isa = kernels_->get("direct_mla_pv_accum_oq");
    const uint32_t n_bb_layers = static_cast<uint32_t>(resident_.weights.layers.size());
    const uint64_t cos_a = rope_yarn_cos_hbm_.addr();
    const uint64_t sin_a = rope_yarn_sin_hbm_.addr();

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // MME op 0: qk1 (sel_kv_hbm_ -> S.mla_S1) starts at wait=-1 in parallel with TPC gwin!
    const int s_qk1 = sb.alloc();
    plan->add_mme(br.mme.mla_sel_qk_w512, q_all_hbm_.addr(), sel_kv_hbm_.addr(), S.mla_S1, 0, -1, 0, s_qk1);
    sb.add(s_qk1, br.mme.mla_sel_qk_w512.signal_count);

    // TPC op 0: gwin (gather B slots' window KV -> S.bslot_win_kv + copy attn_sink[cur_li] -> bslot_cur_sink_hbm_)
    const int s_gwin = sb.alloc();
    {
        const uint32_t np = std::max<uint32_t>(3u, (24u + B - 1u) / B);
        const std::array<DirectTpcTensor, 7> t = {
            make_t3(backbone_win_kv_hbm_.addr(), DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap,
                    n_bb_layers * max_batch_),
            make_t1(bslot_win_ids_hbm_.addr(), DType::I32, B),
            make_t3(S.bslot_win_kv, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, B),
            make_t2(attn_sink_all_hbm_.addr(), DType::F32, Dsv41Dims::N_LOCAL_HEADS, n_bb_layers),
            make_t1(bslot_cur_sink_hbm_.addr(), DType::F32, Dsv41Dims::N_LOCAL_HEADS),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_win_ids_hbm_.addr(), DType::I32, B),
        };
        const std::array<uint32_t, 2> srfs = {7u /*mode=gather_bslot_kv*/, (1u << 16) | np};
        plan->add_tpc(aux_isa, t, srfs, B * np, active_tpc_count(B * np), -1, 0, s_gwin, 0xf, {}, {}, 0);
        sb.add(s_gwin, active_tpc_count(B * np));
    }

    // MME op 1: qk0 (window QK -> S.mla_S, wait=s_gwin, strictly after MME qk1)
    const int s_qk0 = sb.alloc();
    plan->add_mme(ms.qk_w256, q_all_hbm_.addr(), S.bslot_win_kv, S.mla_S, 0, s_gwin, sb.get(s_gwin), s_qk0);
    sb.add(s_qk0, ms.qk_w256.signal_count);

    // TPC op 1: sm1 (sel512 FIRST tile softmax, wait=s_qk1 -> monotonic #1!)
    const int s_sm1 = sb.alloc();
    {
        const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                  dk::mla_softmax_sram::kFlagBinaryMask;
        const std::array<DirectTpcTensor, 8> t = {
            make_t2(S.mla_S1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
            make_t2(sel_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kCompTileW, R_eff),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R_eff),
            make_t1(bslot_cur_sink_hbm_.addr(), DType::F32, Dsv41Dims::N_LOCAL_HEADS),
            make_t2(S.mla_P1, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
            make_t2(S.mla_m, DType::F32, 1, q_rows),
            make_t2(S.mla_l, DType::F32, 1, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
        };
        const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R_eff, sm_flags};
        const auto sw = srfs.words();
        sb.add(s_sm1, add_spec_tpc(*plan, kernels_->get("direct_mla_softmax_bin_bf16"), dk::mla_softmax_sram::kSpec,
                                   t, sw, dk::mla_softmax_sram::grid(q_rows), s_qk1, sb.get(s_qk1), s_sm1));
    }

    // MME op 2: pv1 (sel512 FIRST tile -> S.mla_O_acc, wait=s_sm1, joins s_pv_all)
    const int s_pv_all = sb.alloc();
    plan->add_mme(br.mme.mla_sel_pv_w512, S.mla_P1, sel_kv_hbm_.addr(), S.mla_O_acc, 0, s_sm1, sb.get(s_sm1), s_pv_all);
    sb.add(s_pv_all, br.mme.mla_sel_pv_w512.signal_count);

    // TPC op 3: sm0 (window SECOND/LAST tile softmax + attn_sink, wait=s_qk0 -> monotonic #2!)
    const int s_sm0 = sb.alloc();
    {
        const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink |
                                  dk::mla_softmax_sram::kFlagUseMaskTensor | dk::mla_softmax_sram::kFlagBinaryMask;
        const std::array<DirectTpcTensor, 8> t = {
            make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
            make_t2(win_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R_eff),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R_eff),
            make_t1(bslot_cur_sink_hbm_.addr(), DType::F32, Dsv41Dims::N_LOCAL_HEADS),
            make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
            make_t2(S.mla_m, DType::F32, 1, q_rows),
            make_t2(S.mla_l, DType::F32, 1, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
        };
        const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R_eff, sm_flags};
        const auto sw = srfs.words();
        sb.add(s_sm0, add_spec_tpc(*plan, kernels_->get("direct_mla_softmax_bin_bf16"), dk::mla_softmax_sram::kSpec,
                                   t, sw, dk::mla_softmax_sram::grid(q_rows), s_qk0, sb.get(s_qk0), s_sm0));
    }

    // TPC op 3: inc_li AFTER sm0 (wait=s_qk0 guarantees gwin has finished reading bslot_layer_id_hbm_ across all 24 TPCs!)
    {
        const std::array<DirectTpcTensor, 7> t = {
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
            make_t1(bslot_layer_id_hbm_.addr(), DType::I32, 2u),
        };
        const std::array<uint32_t, 2> srfs = {8u /*mode=inc_bslot_layer_id*/, 0u};
        plan->add_tpc(aux_isa, t, srfs, 1u, 1u, s_qk0, sb.get(s_qk0), -1, 0xf, {}, {}, 0);
    }

    // MME op 3: pv0 (window SECOND/LAST tile -> S.mla_PV, wait=s_sm0, joins s_pv_all)
    plan->add_mme(ms.pv_w256, S.mla_P, S.bslot_win_kv, S.mla_PV, 0, s_sm0, sb.get(s_sm0), s_pv_all);
    sb.add(s_pv_all, ms.pv_w256.signal_count);

    // TPC op 4: pvoq (combine O_acc*alpha + PV -> InvRoPE -> FP8 quant directly into S.o_g_fp8[0/1], wait=s_pv_all -> monotonic #3!)
    {
        const std::array<DirectTpcTensor, 11> t = {
            make_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            make_t2(S.mla_l, DType::F32, 1, q_rows),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R_eff),
            make_t2(cos_a, DType::F32, 32, max_rope_seq_),
            make_t2(sin_a, DType::F32, 32, max_rope_seq_),
            make_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
            make_t2(S.o_g_s[0], DType::F32, 1, R),
            make_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
            make_t2(S.o_g_s[1], DType::F32, 1, R),
        };
        const std::array<uint32_t, 1> srfs = {2u | 4u /*use_pow2 | do_inv_rope*/};
        plan->add_tpc(pvoq_isa, t, srfs, pvoq_items, active_tpc_count(pvoq_items),
                      s_pv_all, sb.get(s_pv_all), -1, 0xf, {}, {}, 0);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_ffn(const BucketRuntime& br, uint32_t layer_id) {
    const auto& lw = resident_.weights.layers.at(layer_id);
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const uint32_t S_slots = S.S_slots;
    const bool use_hot = enable_hot_tp4_ && lw.has_hot_fp4() && S.has_hot_scratch;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. Fused hc_post_res(attn) + hc_pre + ffn_norm + FP8 quant (ONE TPC stage -> 2.1x faster, 0 x_res re-read!)
    //    Note: FFN hc_proj + hc_sinkhorn moved to shared zero-patch plan_hc_ffn_mix overlapped 100% with HCCL #2!
    const int s_norm = sb.alloc();
    if (enable_hc_split8_ && R == 1u) {
        const std::array<DirectTpcTensor, 9> t = {
            make_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
            make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            make_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t1(lw.ffn_norm.addr, DType::BF16, Dsv41Dims::H),
            make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
            make_t3(S.x_scale, DType::F32, 64, 9, R),
        };
        const uint64_t hpp_isa = kernels_->get("direct_hc_post_pre_rmsnorm_fp8");
        const int s_na = sb.alloc();
        const std::array<uint32_t, 3> srfs_a = {
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0f / float(Dsv41Dims::H)),
            3u | 4u /*use_pow2 | write_normed | split8_a*/,
        };
        plan->add_tpc(hpp_isa, t, srfs_a, 8u * R, 8u, -1, 0, s_na, 0xf, {}, {}, 0);
        sb.add(s_na, 8u);
        const std::array<uint32_t, 3> srfs_b = {
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0f / float(Dsv41Dims::H)),
            3u | 8u /*use_pow2 | write_normed | split8_b*/,
        };
        plan->add_tpc(hpp_isa, t, srfs_b, 8u * R, 8u, s_na, sb.get(s_na), s_norm, 0xf, {}, {}, 0);
        sb.add(s_norm, 8u);
    } else {
        const std::array<DirectTpcTensor, 9> t = {
            make_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
            make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            make_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t1(lw.ffn_norm.addr, DType::BF16, Dsv41Dims::H),
            make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
            make_t2(S.x_scale, DType::F32, 1, R),
        };
        const std::array<uint32_t, 3> srfs = {
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0f / float(Dsv41Dims::H)),
            3u /*use_pow2 | write_normed*/,
        };
        plan->add_tpc(kernels_->get("direct_hc_post_pre_rmsnorm_fp8"), t, srfs, R, active_tpc_count(R),
                      -1, 0, s_norm, 0xf, {}, {}, 0);
        sb.add(s_norm, active_tpc_count(R));
    }

    // 2. Router MME + Shared Expert w13 MME back-to-back on MME immediately after s_norm!
    //    `shared_w13` joins `fp4_rgemv(w13)` on `s_rg1_se1` -> ZERO TPC stall waiting for `shared_w13` MME!
    const int s_router = sb.alloc();
    plan->add_mme(br.mme.router, S.x_norm, lw.gate_weight.addr, S.router_logits, 0, s_norm, sb.get(s_norm), s_router);
    sb.add(s_router, br.mme.router.signal_count);

    const int s_rg1_se1 = sb.alloc();
    plan->add_mme(br.mme.shared_w13, S.x_fp8, lw.w13.w.addr, S.se_gu_raw, 0, s_norm, sb.get(s_norm), s_rg1_se1);
    sb.add(s_rg1_se1, br.mme.shared_w13.signal_count);

    const int s_route = sb.alloc();
    if (!use_hot) {
        const std::array<DirectTpcTensor, 7> t = {
            make_t2(S.router_logits, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS, R),
            make_t1(lw.gate_bias.addr, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS),
            make_t2(S.topk_idx, DType::I32, Dsv41Dims::TOPK, R),
            make_t2(S.topk_w, DType::F32, Dsv41Dims::TOPK, R),
            make_t1(S.plan1, DType::I32, 1 + 2 * S_slots),
            make_t1(S.plan2, DType::I32, 1 + 2 * S_slots),
            make_t1(S.slot_w, DType::F32, S_slots),
        };
        if (R == 1u) {
            // R=1 Single-Dispatch Pure-VLM/VRF Fused Route + Plan (ZERO s_tk SOB barrier, ZERO STU->SLD readback!)
            const dk::moe_route_topk::Srfs sf{1.0f / dk::dsv41::kGateTemp, dk::dsv41::kRouteScale,
                                              static_cast<uint32_t>(lw.fp4.start_idx), lw.fp4.n_experts, 1u, 1u,
                                              dk::moe_route_topk::kFlagNormTopkProb |
                                                  dk::moe_route_topk::kFlagFusedBuildPlan};
            const auto swf = sf.words();
            sb.add(s_route,
                   add_spec_tpc(*plan,
                                kernels_->get("direct_moe_route_r1"),
                                dk::moe_route_topk::kSpec,
                                t,
                                swf,
                                dk::moe_route_topk::grid_single_tpc_plan(),
                                s_router,
                                sb.get(s_router),
                                s_route));
        } else {
            // R>1: Mode 0 (parallel top-k) -> SM2 SOB -> Mode 2 (kFlagPlanOnly + D1 row_mask skip!)
            const int s_tk = sb.alloc();
            const dk::moe_route_topk::Srfs s0{1.0f / dk::dsv41::kGateTemp, dk::dsv41::kRouteScale,
                                              static_cast<uint32_t>(lw.fp4.start_idx), lw.fp4.n_experts, 1u, 1u,
                                              dk::moe_route_topk::kFlagNormTopkProb};
            const auto sw0 = s0.words();
            sb.add(s_tk,
                   add_spec_tpc(*plan,
                                kernels_->get("direct_moe_route_topk_dsv41"),
                                dk::moe_route_topk::kSpec,
                                t,
                                sw0,
                                dk::moe_route_topk::grid_parallel_topk(R),
                                s_router,
                                sb.get(s_router),
                                s_tk));
            // D1: Zero-patch dead padding-row skip via kv_slots_hbm_ [0, r] < 0 in Mode 2 (plan_only)!
            auto t_plan = t;
            uint32_t plan_flags = dk::moe_route_topk::kFlagNormTopkProb | dk::moe_route_topk::kFlagPlanOnly | (1u << 5);
            t_plan[0] = make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R);
            const dk::moe_route_topk::Srfs s1{1.0f / dk::dsv41::kGateTemp, dk::dsv41::kRouteScale,
                                              static_cast<uint32_t>(lw.fp4.start_idx), lw.fp4.n_experts, 1u, 1u,
                                              plan_flags};
            const auto sw1 = s1.words();
            sb.add(s_route,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::moe_route_topk::kSpec),
                                dk::moe_route_topk::kSpec,
                                t_plan,
                                sw1,
                                dk::moe_route_topk::grid_single_tpc_plan(),
                                s_tk,
                                sb.get(s_tk),
                                s_route));
        }
    } else {
        // Hot-Expert TP4 split planner (exact 11-tensor / 6-SRF 2-stage ABI matching silicon-verified dsv41_layer.cpp!)
        const uint64_t isa_hot_route = kernels_->get("direct_moe_route_hot_plan");
        const std::array<DirectTpcTensor, 11> rt_ts = {
            make_t2(S.router_logits, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS, R),
            make_t1(lw.gate_bias.addr, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS),
            make_t2(S.topk_idx, DType::I32, Dsv41Dims::TOPK, R),
            make_t2(S.topk_w, DType::F32, Dsv41Dims::TOPK, R),
            make_t1(lw.hot_fp4.map.addr, DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
            make_t1(S.plan1, DType::I32, 1 + 2 * S_slots),
            make_t1(S.plan2, DType::I32, 1 + 2 * S_slots),
            make_t1(S.slot_w, DType::F32, S_slots),
            make_t1(S.hot_plan1, DType::I32, 1 + 2 * S_slots),
            make_t1(S.hot_plan2, DType::I32, 1 + 2 * S_slots),
            make_t1(S.hot_slot_w, DType::F32, S_slots),
        };
        const int s_tk = sb.alloc();
        const std::array<uint32_t, 6> srfs0 = {
            dk::f32_bits(1.0f / dk::dsv41::kGateTemp),
            dk::f32_bits(dk::dsv41::kRouteScale),
            static_cast<uint32_t>(lw.fp4.start_idx),
            lw.fp4.n_experts,
            lw.hot_fp4.n_experts,
            2u /*stage=0, use_hot=1*/,
        };
        plan->add_tpc(isa_hot_route, rt_ts, srfs0, R, active_tpc_count(R), s_router, sb.get(s_router), s_tk, 0xf, {}, {}, 0);
        sb.add(s_tk, active_tpc_count(R));

        const std::array<uint32_t, 6> srfs1 = {
            dk::f32_bits(1.0f / dk::dsv41::kGateTemp),
            dk::f32_bits(dk::dsv41::kRouteScale),
            static_cast<uint32_t>(lw.fp4.start_idx),
            lw.fp4.n_experts,
            lw.hot_fp4.n_experts,
            3u /*stage=1, use_hot=1*/,
        };
        plan->add_tpc_grid(isa_hot_route, rt_ts, srfs1, {1, 1, 1, 1, 1}, 0, 1, s_tk, sb.get(s_tk), s_route, 0xf, {}, 0, {}, 0);
        sb.add(s_route, 1);
    }

    // 5. TRUE ZERO-BUBBLE HARDWARE OVERLAP:
    //    - `fp4_rgemv(w13)` starts immediately on `s_route` (hides 100% of `shared_w13` MME!) and joins on `s_rg1_se1`!
    //    - `swiglu_dq_fp8` (waits `s_rg1_se1`, sig `s_se_sw`) launches `shared_w2` MME (waits `s_se_sw`, sig `s_join`)!
    //    - `aux Mode 10` (`strided_fp4_swiglu_quant`, waits `s_se_sw`, sig `s_rg_sw`) + `fp4_rgemv(w2)` (waits `s_rg_sw`,
    //      sig `s_join`) hide 100% of `shared_w2` MME! Strict monotonic fence(3): s_route < s_rg1_se1 < s_se_sw < s_rg_sw < s_join!
    const int s_join = sb.alloc();

    // Track B.1 (24-TPC): FP4 Routed MoE w13 -> joins `shared_w13` MME on `s_rg1_se1`
    {
        const std::array<DirectTpcTensor, 8> t = {
            make_t3(lw.fp4.pk13.addr, DType::U8, Dsv41Dims::H / 2, Dsv41Dims::MOE_2I, lw.fp4.n_experts),
            make_t4(lw.fp4.st13.addr, DType::U8, lw.fp4.s13_width, lw.fp4.s13_splits, Dsv41Dims::MOE_2I / 32, lw.fp4.n_experts),
            make_t2(lw.fp4.rs13.addr, DType::F32, Dsv41Dims::MOE_2I, lw.fp4.n_experts),
            make_t1(fp4_lut_hbm_.addr(), DType::I32, 256),
            make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
            make_t1(S.plan1, DType::I32, 1 + 2 * S_slots),
            make_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
            make_t2(S.rg_y13, DType::F32, Dsv41Dims::MOE_2I, S_slots),
        };
        const dk::fp4_rgemv::Srfs srfs{Dsv41Dims::H, Dsv41Dims::MOE_2I, 0u};
        const auto sw = srfs.words();
        if (enable_rgemv_dual_ && R == 1u) {
            const uint64_t rg_isa = kernels_->get("direct_fp4_rgemv_dual");
            const auto g = dk::fp4_rgemv::grid(Dsv41Dims::MOE_2I);
            plan->add_tpc_grid(rg_isa, t, sw, g.grid_sizes, g.split_dim, g.tpcs,
                               s_route, sb.get(s_route), s_rg1_se1, 0xf, {}, 0, {}, /*small_vlm=*/-1);
            sb.add(s_rg1_se1, active_tpc_count(g.grid_sizes[g.split_dim], g.tpcs));
        } else if (R > 1u) {
            const uint64_t rg_isa = kernels_->get("fp4f_rgemv_vlm4_w13");
            const std::array<DirectTpcTensor, 7> t7 = {t[0], t[1], t[2], t[3], t[4], t[5], t[7]};
            const std::array<uint32_t, 1> s1 = {1u};
            const uint32_t npts = Dsv41Dims::MOE_2I / 32u;
            plan->add_tpc_grid(rg_isa, t7, s1, {npts, 1u, 1u, 1u, 1u}, 0u, 24u,
                               s_route, sb.get(s_route), s_rg1_se1, 0xf, {}, 0, {}, /*small_vlm=*/-1);
            sb.add(s_rg1_se1, active_tpc_count(npts, 24u));
        } else {
            const uint64_t rg_isa = kernels_->get("direct_fp4_rgemv_c1");
            sb.add(s_rg1_se1,
                   add_spec_tpc(*plan,
                                rg_isa,
                                dk::fp4_rgemv::kSpec,
                                t,
                                sw,
                                dk::fp4_rgemv::grid(Dsv41Dims::MOE_2I),
                                s_route,
                                sb.get(s_route),
                                s_rg1_se1));
        }
    }

    // Track A + Track B.2 FUSED in ONE compact <12 KiB `direct_ffn_swiglu_dual` launch!
    // Eliminates `s_se_sw` SOB barrier, Shared->Routed SwiGLU serialization, and 42 KiB `direct_aux_ops` I-cache thrash!
    // Both `shared_w2` MME and `fp4_rgemv(w2)` launch immediately in parallel on `s_sw_done`!
    const int s_sw_done = sb.alloc();
    {
        const uint32_t w_rg = (R <= 6u) ? std::min<uint32_t>(S_slots, 24u - R) : 24u;
        const uint32_t dual_items = R + w_rg;
        const std::array<DirectTpcTensor, 10> t = {
            make_t2(S.se_gu_raw, DType::BF16, Dsv41Dims::SHARED_2I, R),
            make_t2(S.x_scale, DType::F32, 1, R),
            make_t1(lw.w13.s.addr, DType::F32, Dsv41Dims::SHARED_2I),
            make_t2(S.se_hq, DType::F8, Dsv41Dims::SHARED_I, R),
            make_t2(S.se_hs, DType::F32, 1, R),
            make_t2(S.rg_y13, DType::F32, Dsv41Dims::MOE_2I, S_slots),
            make_t2(lw.fp4.rs13.addr, DType::F32, Dsv41Dims::MOE_2I, lw.fp4.n_experts),
            make_t1(S.plan1, DType::I32, 1 + 2 * S_slots),
            make_t2(S.rg_hq, DType::F8, Dsv41Dims::MOE_I, S_slots),
            make_t2(S.rg_hs, DType::F32, 1, S_slots),
        };
        const std::array<uint32_t, 2> srfs = {dk::f32_bits(dk::dsv41::kSwigluLimit), w_rg};
        plan->add_tpc(kernels_->get("direct_ffn_swiglu_dual"), t, srfs, dual_items, active_tpc_count(dual_items),
                      s_rg1_se1, sb.get(s_rg1_se1), s_sw_done, 0xf, {}, {}, 0);
        sb.add(s_sw_done, active_tpc_count(dual_items));
    }
    plan->add_mme(br.mme.shared_w2, S.se_hq, lw.w2.w.addr, S.se_out_raw, 0, s_sw_done, sb.get(s_sw_done), s_join);
    sb.add(s_join, br.mme.shared_w2.signal_count);

    const int sig_rg2 = use_hot ? sb.alloc() : s_join;
    {
        const std::array<DirectTpcTensor, 8> t = {
            make_t3(lw.fp4.pk2.addr, DType::U8, Dsv41Dims::MOE_I / 2, Dsv41Dims::H, lw.fp4.n_experts),
            make_t4(lw.fp4.st2.addr, DType::U8, lw.fp4.s2_width, lw.fp4.s2_splits, Dsv41Dims::H / 32, lw.fp4.n_experts),
            make_t2(lw.fp4.rs2.addr, DType::F32, Dsv41Dims::H, lw.fp4.n_experts),
            make_t1(fp4_lut_hbm_.addr(), DType::I32, 256),
            make_t2(S.rg_hq, DType::F8, Dsv41Dims::MOE_I, S_slots),
            make_t1(S.plan2, DType::I32, 1 + 2 * S_slots),
            make_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
            make_t2(S.rg_y2, DType::F32, Dsv41Dims::H, S_slots),
        };
        const dk::fp4_rgemv::Srfs srfs{Dsv41Dims::MOE_I, Dsv41Dims::H, 0u};
        const auto sw = srfs.words();
        if (enable_rgemv_dual_ && R == 1u) {
            const uint64_t rg_isa = kernels_->get("direct_fp4_rgemv_dual");
            const auto g = dk::fp4_rgemv::grid(Dsv41Dims::H);
            plan->add_tpc_grid(rg_isa, t, sw, g.grid_sizes, g.split_dim, g.tpcs,
                               s_sw_done, sb.get(s_sw_done), sig_rg2, 0xf, {}, 0, {}, /*small_vlm=*/-1);
            sb.add(sig_rg2, active_tpc_count(g.grid_sizes[g.split_dim], g.tpcs));
        } else if (R > 1u) {
            const uint64_t rg_isa = kernels_->get("fp4f_rgemv_vlm4_w2");
            const std::array<DirectTpcTensor, 7> t7 = {t[0], t[1], t[2], t[3], t[4], t[5], t[7]};
            const std::array<uint32_t, 1> s1 = {1u};
            const uint32_t npts = Dsv41Dims::H / 32u;
            plan->add_tpc_grid(rg_isa, t7, s1, {npts, 1u, 1u, 1u, 1u}, 0u, 24u,
                               s_sw_done, sb.get(s_sw_done), sig_rg2, 0xf, {}, 0, {}, /*small_vlm=*/-1);
            sb.add(sig_rg2, active_tpc_count(npts, 24u));
        } else {
            const uint64_t rg_isa = kernels_->get("direct_fp4_rgemv_c1");
            sb.add(sig_rg2,
                   add_spec_tpc(*plan,
                                rg_isa,
                                dk::fp4_rgemv::kSpec,
                                t,
                                sw,
                                dk::fp4_rgemv::grid(Dsv41Dims::H),
                                s_sw_done,
                                sb.get(s_sw_done),
                                sig_rg2));
        }
    }

    // Optional Hot-Expert TP4 branch (serialized strictly after cold w2 via sig_rg2 -> zero TPC contention!)
    if (use_hot) {
        const uint32_t hi = lw.hot_fp4.inter_dim;
        const uint32_t h2i = 2u * hi;
        const int s_h1 = sb.alloc();
        {
            const std::array<DirectTpcTensor, 8> t = {
                make_t3(lw.hot_fp4.pk13.addr, DType::U8, Dsv41Dims::H / 2, h2i, lw.hot_fp4.n_experts),
                make_t4(lw.hot_fp4.st13.addr, DType::U8, lw.hot_fp4.s13_width, lw.hot_fp4.s13_splits, h2i / 32, lw.hot_fp4.n_experts),
                make_t2(lw.hot_fp4.rs13.addr, DType::F32, h2i, lw.hot_fp4.n_experts),
                make_t1(fp4_lut_hbm_.addr(), DType::I32, 256),
                make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
                make_t1(S.hot_plan1, DType::I32, 1 + 2 * S_slots),
                make_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
                make_t2(S.hot_y13, DType::F32, h2i, S_slots),
            };
            const dk::fp4_rgemv::Srfs srfs{Dsv41Dims::H, h2i, 0u};
            const auto sw = srfs.words();
            sb.add(s_h1,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::fp4_rgemv::kSpec),
                                dk::fp4_rgemv::kSpec,
                                t,
                                sw,
                                dk::fp4_rgemv::grid(h2i),
                                sig_rg2,
                                sb.get(sig_rg2),
                                s_h1));
        }
        const int s_hsw = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> t = {
                make_t2(S.hot_y13, DType::F32, h2i, S_slots),
                make_t2(S.x_scale, DType::F32, 1, R),
                make_t2(lw.hot_fp4.rs13.addr, DType::F32, h2i, lw.hot_fp4.n_experts),
                make_t1(S.hot_plan1, DType::I32, 1 + 2 * S_slots),
                make_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
                make_t2(S.hot_hq, DType::F8, hi, S_slots),
                make_t2(S.hot_hs, DType::F32, 1, S_slots),
            };
            const dk::fp4_swiglu_quant::Srfs srfs{dk::dsv41::kSwigluLimit, 0u};
            const auto sw = srfs.words();
            sb.add(s_hsw,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::fp4_swiglu_quant::kSpec),
                                dk::fp4_swiglu_quant::kSpec,
                                t,
                                sw,
                                dk::fp4_swiglu_quant::grid(S_slots),
                                s_h1,
                                sb.get(s_h1),
                                s_hsw));
        }
        {
            const std::array<DirectTpcTensor, 8> t = {
                make_t3(lw.hot_fp4.pk2.addr, DType::U8, hi / 2, Dsv41Dims::H, lw.hot_fp4.n_experts),
                make_t4(lw.hot_fp4.st2.addr, DType::U8, lw.hot_fp4.s2_width, lw.hot_fp4.s2_splits, Dsv41Dims::H / 32, lw.hot_fp4.n_experts),
                make_t2(lw.hot_fp4.rs2.addr, DType::F32, Dsv41Dims::H, lw.hot_fp4.n_experts),
                make_t1(fp4_lut_hbm_.addr(), DType::I32, 256),
                make_t2(S.hot_hq, DType::F8, hi, S_slots),
                make_t1(S.hot_plan2, DType::I32, 1 + 2 * S_slots),
                make_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
                make_t2(S.hot_y2, DType::F32, Dsv41Dims::H, S_slots),
            };
            const dk::fp4_rgemv::Srfs srfs{hi, Dsv41Dims::H, 0u};
            const auto sw = srfs.words();
            sb.add(s_join,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::fp4_rgemv::kSpec),
                                dk::fp4_rgemv::kSpec,
                                t,
                                sw,
                                dk::fp4_rgemv::grid(Dsv41Dims::H),
                                s_hsw,
                                sb.get(s_hsw),
                                s_join));
        }
    }

    // 6. Post-join combine (fuses cold routed combine + shared w2 dq + optional hot combine -> comm_send_hbm_!)
    const int s_comb1 = use_hot ? sb.alloc() : -1;
    {
        const std::array<DirectTpcTensor, 10> t = {
            make_t2(S.rg_y2, DType::F32, Dsv41Dims::H, S_slots),
            make_t2(S.rg_hs, DType::F32, 1, S_slots),
            make_t2(lw.fp4.rs2.addr, DType::F32, Dsv41Dims::H, lw.fp4.n_experts),
            make_t1(S.plan1, DType::I32, 1 + 2 * S_slots),
            make_t1(S.slot_w, DType::F32, S_slots),
            make_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
            make_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.se_hs, DType::F32, 1, R),
            make_t1(lw.w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
            make_t2(comm_send_addr(R), DType::BF16, Dsv41Dims::H, R),
        };
        const dk::moe_combine_sram::Srfs srfs{dk::moe_combine_sram::kFlagAddSharedExpert | dk::moe_combine_sram::kFlagFoldSeDq};
        const auto sw = srfs.words();
        const uint32_t c = add_spec_tpc(*plan,
                                        kernels_->get(dk::moe_combine_sram::kSpec),
                                        dk::moe_combine_sram::kSpec,
                                        t,
                                        sw,
                                        dk::moe_combine_sram::grid(Dsv41Dims::H),
                                        s_join,
                                        sb.get(s_join),
                                        s_comb1);
        if (s_comb1 >= 0) sb.add(s_comb1, c);
    }

    if (use_hot) {
        const std::array<DirectTpcTensor, 10> t = {
            make_t2(S.hot_y2, DType::F32, Dsv41Dims::H, S_slots),
            make_t2(S.hot_hs, DType::F32, 1, S_slots),
            make_t2(lw.hot_fp4.rs2.addr, DType::F32, Dsv41Dims::H, lw.hot_fp4.n_experts),
            make_t1(S.hot_plan1, DType::I32, 1 + 2 * S_slots),
            make_t1(S.hot_slot_w, DType::F32, S_slots),
            make_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
            make_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.se_hs, DType::F32, 1, R),
            make_t1(lw.w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
            make_t2(comm_send_addr(R), DType::BF16, Dsv41Dims::H, R),
        };
        const dk::moe_combine_sram::Srfs srfs{dk::moe_combine_sram::kFlagAccumulateOut};
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::moe_combine_sram::kSpec),
                     dk::moe_combine_sram::kSpec,
                     t,
                     sw,
                     dk::moe_combine_sram::grid(Dsv41Dims::H),
                     s_comb1,
                     sb.get(s_comb1),
                     -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_ag4_reduce(uint32_t R) {
    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    const uint32_t items = R * (Dsv41Dims::H >> 7);  // 40 * R tiles -> 24 TPCs saturated even at R=1!
    const std::array<DirectTpcTensor, 2> t = {
        make_t3(comm_ag4_hbm_.addr(), DType::BF16, Dsv41Dims::H, R, world_size_),
        make_t2(comm_recv_hbm_.addr(), DType::BF16, Dsv41Dims::H, R),
    };
    const std::array<uint32_t, 1> srfs = {world_size_};
    plan->add_tpc(kernels_->get("direct_ag4_reduce_bf16"), t, srfs, items, active_tpc_count(items),
                  -1, 0, -1, 0xf, {}, {}, 0);
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_hc_mix(const BucketRuntime& br, bool is_ffn) {
    // Shared zero-patch 40-layer mHC projection + Sinkhorn plan overlapped 100% with HCCL #1 (attn) / HCCL #2 (ffn)!
    // Mode 0 (24-TPC hc_proj+rrms) -> Mode 1 (single-reg Sinkhorn) [-> Mode 2 1-TPC cur_li++ when R > 1].
    // Uses ONLY HBM tensors (0 SRAM conflict, 0 host patches, 0 MME descriptors -> saves ~15 MiB ECB!).
    const uint32_t R = br.R;
    const uint32_t nl = static_cast<uint32_t>(resident_.weights.layers.size());
    const uint64_t hcps_m0_isa = kernels_->get("direct_hc_proj_m0");
    const uint64_t hcps_m1_isa = kernels_->get("direct_hc_sinkhorn_m1");

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    const std::array<DirectTpcTensor, 10> t = {
        make_t2(x_res_hbm_.addr(), DType::BF16, 4u * Dsv41Dims::H, R),
        make_t3(is_ffn ? hc_ffn_fn_bf16_hbm_.addr() : hc_attn_fn_bf16_hbm_.addr(),
                DType::BF16, 4u * Dsv41Dims::H, 24u, nl),
        make_t2(hc_raw_mixes_hbm_.addr(), DType::F32, 24u, R),
        make_t2(hc_rrms_hbm_.addr(), DType::F32, 1u, R),
        make_t2(is_ffn ? hc_ffn_scale_all_hbm_.addr() : hc_attn_scale_all_hbm_.addr(), DType::F32, 3u, nl),
        make_t2(is_ffn ? hc_ffn_base_all_hbm_.addr() : hc_attn_base_all_hbm_.addr(), DType::F32, 24u, nl),
        make_t2(is_ffn ? pre_mix_hbm_.addr() : attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
        make_t2(is_ffn ? ffn_hc_post_hbm_.addr() : attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
        make_t3(is_ffn ? ffn_hc_comb_hbm_.addr() : attn_hc_comb_hbm_.addr(),
                DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
        make_t1(is_ffn ? hc_ffn_lid_hbm_.addr() : hc_attn_lid_hbm_.addr(), DType::I32, 2u),
    };

    const int s_m0 = sb.alloc();
    {
        const std::array<uint32_t, 5> srfs0 = {
            0u /*mode=0: 24-TPC hc_proj+rrms*/,
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0e-6f),
            20u,
            0u,
        };
        plan->add_tpc(hcps_m0_isa, t, srfs0, 24u, 24u, -1, 0, s_m0, 0xf, {}, {}, 0);
        sb.add(s_m0, 24u);
    }

    const int s_m1 = (R == 1u) ? -1 : sb.alloc();
    {
        const std::array<uint32_t, 5> srfs1 = {
            1u /*mode=1: vectorized Sinkhorn*/,
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0e-6f),
            20u,
            (R == 1u) ? 1u /*auto-inc layer_id*/ : 0u,
        };
        const uint32_t tpcs = active_tpc_count(R);
        plan->add_tpc(hcps_m1_isa, t, srfs1, R, tpcs, s_m0, sb.get(s_m0), s_m1, 0xf, {}, {}, 0);
        if (s_m1 >= 0) sb.add(s_m1, tpcs);
    }

    if (R > 1u) {
        const std::array<uint32_t, 5> srfs2 = {
            2u /*mode=2: 1-TPC cur_li = (cur_li + 1) % nl*/,
            dk::f32_bits(dk::dsv41::kRmsNormEps),
            dk::f32_bits(1.0e-6f),
            20u,
            0u,
        };
        plan->add_tpc(hcps_m1_isa, t, srfs2, 1u, 1u, s_m1, sb.get(s_m1), -1, 0xf, {}, {}, 0);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_post_ffn(uint32_t R, uint64_t x_res_hbm) {
    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    const uint32_t np = (R == 1u) ? 20u : ((R <= 6u) ? 4u : 1u);
    const std::array<DirectTpcTensor, 7> t = {
        make_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
        make_t2(pre_mix_hbm_.addr(), DType::F32, 1, R),
        make_t1(resident_.weights.layers[0].w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
        make_t3(x_res_hbm, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
        make_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
        make_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
        make_t3(x_res_hbm, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
    };
    const dk::hc_post_res::Srfs srfs{0u, np};
    const auto sw = srfs.words();
    add_spec_tpc(*plan,
                 kernels_->get(dk::hc_post_res::kSpec),
                 dk::hc_post_res::kSpec,
                 t,
                 sw,
                 dk::hc_post_res::grid(R, np),
                 -1,
                 0,
                 -1);
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_lm_head(const BucketRuntime& br) {
    const auto& S = br.sram;
    const uint32_t R = br.R;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. Final collapse hc_pre(x_res, pre_mix_hbm_) + final_norm -> head_norm (BF16 [5120, R])
    const int s_norm = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t1(resident_.weights.embed.final_norm.addr, DType::BF16, Dsv41Dims::H),
            make_t2(S.head_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.head_fp8, DType::F8, Dsv41Dims::H, R),
            make_t2(S.head_s, DType::F32, 1, R),
        };
        const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::H),
            dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
        };
        const auto sw = srfs.words();
        sb.add(s_norm,
               add_spec_tpc(*plan,
                            kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec),
                            dk::hc_pre_rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::hc_pre_rmsnorm_fp8::grid(R),
                            -1,
                            0,
                            s_norm));
    }

    // 2. TP4 LM Head MME -> logits_hbm_ [32320, R] BF16 (persisted in HBM for stochastic sampling if needed!)
    const int s_lm = sb.alloc();
    plan->add_mme(br.mme.lm_head_bf16,
                  S.head_norm,
                  resident_.weights.lm_head.weight.addr,
                  logits_hbm_.addr(),
                  0,
                  s_norm,
                  sb.get(s_norm),
                  s_lm);
    sb.add(s_lm, br.mme.lm_head_bf16.signal_count);

    // 3. direct_tp4_local_argmax -> argmax_val_addr(R) [R] F32 + argmax_id_addr(R) [R] I32 (global vocab offset!)
    {
        const uint32_t vocab_off = rank_ * resident_.weights.lm_head.part_vocab_size;
        const std::array<DirectTpcTensor, 4> t = {
            make_t2(logits_hbm_.addr(), DType::BF16, resident_.weights.lm_head.part_vocab_size, R),
            make_t2(argmax_id_addr(R), DType::I32, 1, R),
            make_t2(argmax_val_addr(R), DType::F32, 1, R),
            make_t2(argmax_id_addr(R), DType::I32, 1, R),
        };
        const dk::tp4_local_argmax::Srfs srfs{vocab_off, 0u, 1u};
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::tp4_local_argmax::kSpec),
                     dk::tp4_local_argmax::kSpec,
                     t,
                     sw,
                     dk::tp4_local_argmax::grid(R, 1u),
                     s_lm,
                     sb.get(s_lm),
                     -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_seed(const BucketRuntime& br) {
    // Seeds mtp_win_kv_hbm_[0..2] from target_h_hbm_[0..2] (L37, L38, L39 pre-averaged hiddens):
    //   mtp_dspark_prep(M0) -> mtp.0.f8.main_proj -> dq -> main_norm -> for stage=0..2: wqa_kv -> dq -> kv_scatter!
    const auto& S = br.sram;
    const uint32_t R = br.R;
    const auto& mtp0 = resident_.weights.mtp.at(0);

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. Concat [h37|h38|h39] -> FP8 [15360, R]
    const int s_cat = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(target_h_hbm_[0].addr(), DType::BF16, Dsv41Dims::H, R),
            make_t2(target_h_hbm_[1].addr(), DType::BF16, Dsv41Dims::H, R),
            make_t2(target_h_hbm_[2].addr(), DType::BF16, Dsv41Dims::H, R),
            make_t2(S.mtp_main_fp8, DType::F8, 3u * Dsv41Dims::H, R),
            make_t2(S.mtp_main_s, DType::F32, 1, R),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
        };
        const dk::mtp_dspark_prep::Srfs srfs{
            dk::mtp_dspark_prep::kModeMtp0FuseQuant,
            dk::mtp_dspark_prep::kFlagM0UsePow2 | dk::mtp_dspark_prep::kFlagM0PreAveraged,
            1u,
        };
        const auto sw = srfs.words();
        sb.add(s_cat,
               add_spec_tpc(*plan,
                            kernels_->get(dk::mtp_dspark_prep::kSpec),
                            dk::mtp_dspark_prep::kSpec,
                            t,
                            sw,
                            dk::mtp_dspark_prep::grid(R),
                            -1,
                            0,
                            s_cat));
    }

    // 2. mtp.0.f8.main_proj MME -> dq -> main_norm + FP8 quant
    const int s_mp = sb.alloc();
    plan->add_mme(br.mme.mtp_main_proj, S.mtp_main_fp8, mtp0.f8_main_proj.w.addr, S.mtp_main_raw, 0, s_cat, sb.get(s_cat), s_mp);
    sb.add(s_mp, br.mme.mtp_main_proj.signal_count);

    const int s_mdq = sb.alloc();
    {
        const uint32_t np = (R <= 6) ? 4u : 1u;
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.mtp_main_raw, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.mtp_main_s, DType::F32, 1, R),
            make_t1(mtp0.f8_main_proj.s_interleaved.addr, DType::F32, Dsv41Dims::H),
            make_t2(S.mtp_main_raw, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.mtp_main_dq, DType::BF16, Dsv41Dims::H, R),
        };
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, np};
        const auto sw = srfs.words();
        sb.add(s_mdq,
               add_spec_tpc(*plan,
                            kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                            dk::fp8_dq_add_bf16::kSpec,
                            t,
                            sw,
                            dk::fp8_dq_add_bf16::grid(R, np),
                            s_mp,
                            sb.get(s_mp),
                            s_mdq));
    }

    const int s_mnorm = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.mtp_main_dq, DType::BF16, Dsv41Dims::H, R),
            make_t1(mtp0.main_norm.addr, DType::BF16, Dsv41Dims::H),
            make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
            make_t2(S.x_scale, DType::F32, 1, R),
        };
        const dk::rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::H),
            dk::rmsnorm_fp8::kFlagUsePow2 | dk::rmsnorm_fp8::kFlagWriteNormed,
        };
        const auto sw = srfs.words();
        sb.add(s_mnorm,
               add_spec_tpc(*plan,
                            kernels_->get(dk::rmsnorm_fp8::kSpec),
                            dk::rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::rmsnorm_fp8::grid(R),
                            s_mdq,
                            sb.get(s_mdq),
                            s_mnorm));
    }

    // 3. Seed main_kv into each MTP stage's sliding-window ring (base theta=10000 RoPE!)
    int prev_sob = s_mnorm;
    for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers; ++st) {
        const auto& mlw = resident_.weights.mtp.at(st).block;
        const int s_mme = sb.alloc();
        plan->add_mme(br.mme.wqa_kv, S.x_fp8, mlw.qa_kv.w.addr, S.qa_kv_raw, 0, prev_sob, sb.get(prev_sob), s_mme);
        sb.add(s_mme, br.mme.wqa_kv.signal_count);

        const int s_dq = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                make_t2(S.x_scale, DType::F32, 1, R),
                make_t1(mlw.qa_kv.s_interleaved.addr, DType::F32, Dsv41Dims::QA_KV_DIM),
                make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                make_t2(S.qa_kv_dq, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
            };
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
            const auto sw = srfs.words();
            sb.add(s_dq,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                                dk::fp8_dq_add_bf16::kSpec,
                                t,
                                sw,
                                dk::fp8_dq_add_bf16::grid(R, 1u),
                                s_mme,
                                sb.get(s_mme),
                                s_dq));
        }

        const bool is_last = (st + 1u == Dsv41Topology::kNumMtpLayers);
        const int s_sc = is_last ? -1 : sb.alloc();
        const uint64_t mtp_ring_base = mtp_win_kv_hbm_.addr() + uint64_t(st) * win_layer_bytes_;
        const std::array<DirectTpcTensor, 9> t = {
            make_t3(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
            make_t3(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
            make_t2(S.qa_kv_dq + uint64_t(Dsv41Dims::Q_LORA) * 2ull,
                    DType::BF16,
                    Dsv41Dims::KV_DIM,
                    R,
                    Dsv41Dims::QA_KV_DIM),
            make_t1(mlw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
            make_t3(mtp_ring_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
            make_t1(rope_pos_hbm_.addr(), DType::I32, R),
            make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R),
            make_t2(rope_base_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_base_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const dk::mla_rope_kv_scatter::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::KV_DIM),
            dk::mla_rope_kv_scatter::kFlagDoKvScatter,
        };
        const auto sw = srfs.words();
        const uint32_t c = add_spec_tpc(*plan,
                                        kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                                        dk::mla_rope_kv_scatter::kSpec,
                                        t,
                                        sw,
                                        dk::mla_rope_kv_scatter::grid(R),
                                        s_dq,
                                        sb.get(s_dq),
                                        s_sc);
        if (s_sc >= 0) sb.add(s_sc, c);
        prev_sob = s_sc;
    }

    plan->prepare();
    return plan;
}

// =============================================================================
// 3-Layer DSpark MTP DirectPlans (Unsharded 64-head Attn + Sharded EP4 MoE + 32K Markov)
// =============================================================================

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_attn_prep(const MtpBucketRuntime& mbr, uint32_t stage_id) {
    const auto& mlw = resident_.weights.mtp.at(stage_id).block;
    const auto& S = mbr.sram;
    const uint32_t R = mbr.R;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. Decoupled MME hc_proj_bf16 || TPC hc_pre_rmsnorm_fp8 (zero dependency between attn hc_sinkhorn & s_norm!)
    const bool use_hc_mme = mbr.mme.has_hc_proj_bf16 && has_mtp_hc_fn_bf16_;
    int s_hcp = -1;
    if (use_hc_mme) {
        s_hcp = sb.alloc();
        plan->add_mme(mbr.mme.hc_proj_bf16, mtp_x_res_hbm_.addr(), mtp_hc_attn_fn_bf16_addr(stage_id), S.hc_raw_mixes, 0, -1, 0, s_hcp);
        sb.add(s_hcp, mbr.mme.hc_proj_bf16.signal_count);
    }

    const int s_norm = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(mtp_pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t1(mlw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
            make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
            make_t2(S.x_scale, DType::F32, 1, R),
        };
        const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::H),
            dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
        };
        const auto sw = srfs.words();
        sb.add(s_norm,
               add_spec_tpc(*plan,
                            kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec),
                            dk::hc_pre_rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::hc_pre_rmsnorm_fp8::grid(R),
                            -1,
                            0,
                            s_norm));
    }

    // 2. wqa_kv MME || Dynamic mHC Attn Sinkhorn on TPC -> dq -> q_norm || draft KV scatter
    const int s_qakv = sb.alloc();
    plan->add_mme(mbr.mme.wqa_kv, S.x_fp8, mlw.qa_kv.w.addr, S.qa_kv_raw, 0, s_norm, sb.get(s_norm), s_qakv);
    sb.add(s_qakv, mbr.mme.wqa_kv.signal_count);

    {
        const std::array<DirectTpcTensor, 8> t = {
            make_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(mlw.hc_attn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
            make_t2(use_hc_mme ? S.hc_raw_mixes : attn_hc_pre_hbm_.addr(), DType::F32, 24u, R),
            make_t1(mlw.hc_attn_scale.addr, DType::F32, 3u),
            make_t1(mlw.hc_attn_base.addr, DType::F32, 24u),
            make_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
        };
        dk::hc_sinkhorn::Srfs srfs{};
        if (use_hc_mme) srfs.flags = dk::hc_sinkhorn::kFlagUsePrecompMixes;
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::hc_sinkhorn::kSpec),
                     dk::hc_sinkhorn::kSpec,
                     t,
                     sw,
                     dk::hc_sinkhorn::grid(R),
                     use_hc_mme ? s_hcp : -1,
                     use_hc_mme ? sb.get(s_hcp) : 0u,
                     -1);
    }

    const int s_qakv_dq = sb.alloc();
    {
        const uint32_t np = (R <= 6u) ? 4u : 1u;
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
            make_t2(S.x_scale, DType::F32, 1, R),
            make_t1(mlw.qa_kv.s_interleaved.addr, DType::F32, Dsv41Dims::QA_KV_DIM),
            make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
            make_t2(S.qa_kv_dq, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
        };
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, np};
        const auto sw = srfs.words();
        sb.add(s_qakv_dq,
               add_spec_tpc(*plan,
                            kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                            dk::fp8_dq_add_bf16::kSpec,
                            t,
                            sw,
                            dk::fp8_dq_add_bf16::grid(R, np),
                            s_qakv,
                            sb.get(s_qakv),
                            s_qakv_dq));
    }

    {
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.qa_kv_dq, DType::BF16, Dsv41Dims::Q_LORA, R, Dsv41Dims::QA_KV_DIM),
            make_t1(mlw.q_norm.addr, DType::BF16, Dsv41Dims::Q_LORA),
            make_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::Q_LORA, R),
            make_t2(mtp_qr_fp8_hbm_.addr(), DType::F8, Dsv41Dims::Q_LORA, R),
            make_t2(mtp_qr_s_hbm_.addr(), DType::F32, 1, R),
        };
        const dk::rmsnorm_fp8::Srfs srfs{dk::dsv41::kRmsNormEps, 1.0f / float(Dsv41Dims::Q_LORA), dk::rmsnorm_fp8::kFlagUsePow2};
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::rmsnorm_fp8::kSpec),
                     dk::rmsnorm_fp8::kSpec,
                     t,
                     sw,
                     dk::rmsnorm_fp8::grid(R),
                     s_qakv_dq,
                     sb.get(s_qakv_dq),
                     -1);
    }
    {
        const uint64_t mtp_ring_base = mtp_win_kv_hbm_.addr() + uint64_t(stage_id) * win_layer_bytes_;
        const std::array<DirectTpcTensor, 9> t = {
            make_t3(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
            make_t3(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
            make_t2(S.qa_kv_dq + uint64_t(Dsv41Dims::Q_LORA) * 2ull,
                    DType::BF16,
                    Dsv41Dims::KV_DIM,
                    R,
                    Dsv41Dims::QA_KV_DIM),
            make_t1(mlw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
            make_t3(mtp_ring_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            make_t2(mtp_kv_slots_hbm_.addr(), DType::I32, 2, R),
            make_t2(rope_base_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_base_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const dk::mla_rope_kv_scatter::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::KV_DIM),
            dk::mla_rope_kv_scatter::kFlagDoKvScatter,
        };
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                     dk::mla_rope_kv_scatter::kSpec,
                     t,
                     sw,
                     dk::mla_rope_kv_scatter::grid(R),
                     s_qakv_dq,
                     sb.get(s_qakv_dq),
                     -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_attn_hg_pair(const MtpBucketRuntime& mbr,
                                                                         uint32_t stage_id,
                                                                         uint32_t hg_beg,
                                                                         bool include_wob_post) {
    const auto& mlw = resident_.weights.mtp.at(stage_id).block;
    const auto& S = mbr.sram;
    const uint32_t R = mbr.R;
    const uint32_t q_rows = R * Dsv41Dims::N_LOCAL_HEADS;  // 16 heads per slice (2 slices/plan -> <= 576 TPC mons!)
    const uint64_t aux_isa = kernels_->get("direct_aux_ops");

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    int prev_sob = -1;
    const uint64_t def_mtp_kv = mtp_win_slot_addr(stage_id, 0);
    for (uint32_t step = 0; step < 2u; ++step) {
        const uint32_t hg = hg_beg + step;
        const uint64_t qb_w_off = uint64_t(hg) * Dsv41Dims::QB_DIM * Dsv41Dims::Q_LORA;
        const uint64_t qb_s_off = uint64_t(hg) * Dsv41Dims::QB_DIM * 4ull;
        const uint64_t sink_off = uint64_t(hg) * Dsv41Dims::N_LOCAL_HEADS * 4ull;

        const int s_qb = sb.alloc();
        plan->add_mme(mbr.mme.wqb,
                      mtp_qr_fp8_hbm_.addr(),
                      mlw.qb.w.addr + qb_w_off,
                      S.q_raw,
                      0,
                      prev_sob,
                      sb.get(prev_sob),
                      s_qb);
        sb.add(s_qb, mbr.mme.wqb.signal_count);

        const int s_qdq = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                make_t2(S.q_raw, DType::BF16, Dsv41Dims::QB_DIM, R),
                make_t2(mtp_qr_s_hbm_.addr(), DType::F32, 1, R),
                make_t1(mlw.qb.s_interleaved.addr + qb_s_off, DType::F32, Dsv41Dims::QB_DIM),
                make_t2(S.q_raw, DType::BF16, Dsv41Dims::QB_DIM, R),
                make_t2(S.q_all, DType::BF16, Dsv41Dims::QB_DIM, R),
            };
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 4u};
            const auto sw = srfs.words();
            sb.add(s_qdq,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                                dk::fp8_dq_add_bf16::kSpec,
                                t,
                                sw,
                                dk::fp8_dq_add_bf16::grid(R, 4u),
                                s_qb,
                                sb.get(s_qb),
                                s_qdq));
        }

        const int s_qr = sb.alloc();
        {
            const std::array<DirectTpcTensor, 9> t = {
                make_t3(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                make_t3(S.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                make_t2(S.qa_kv_dq, DType::BF16, Dsv41Dims::KV_DIM, R),
                make_t1(mlw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                make_t3(mtp_win_kv_hbm_.addr(), DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t2(mtp_kv_slots_hbm_.addr(), DType::I32, 2, R),
                make_t2(rope_base_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
                make_t2(rope_base_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            };
            const dk::mla_rope_kv_scatter::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::mla_rope_kv_scatter::kFlagDoQRope,
            };
            const auto sw = srfs.words();
            sb.add(s_qr,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                                dk::mla_rope_kv_scatter::kSpec,
                                t,
                                sw,
                                dk::mla_rope_kv_scatter::grid(R),
                                s_qdq,
                                sb.get(s_qdq),
                                s_qr));
        }

        const int s_qk = sb.alloc();
        plan->add_mme(mbr.mme.mla_qk_w256, S.q_all, def_mtp_kv, S.mla_S, 0, s_qr, sb.get(s_qr), s_qk, {-1, TAG_WIN_KV, -1, -1});
        sb.add(s_qk, mbr.mme.mla_qk_w256.signal_count);

        const int s_sm = sb.alloc();
        {
            const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagIsLast |
                                      dk::mla_softmax_sram::kFlagUseSink | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                      dk::mla_softmax_sram::kFlagBinaryMask;
            const std::array<DirectTpcTensor, 8> t = {
                make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                make_t2(mtp_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mlw.attn_sink.addr + sink_off, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                make_t2(S.mla_m, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            };
            const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R, sm_flags};
            const auto sw = srfs.words();
            sb.add(s_sm,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::mla_softmax_sram::kSpec),
                                dk::mla_softmax_sram::kSpec,
                                t,
                                sw,
                                dk::mla_softmax_sram::grid(q_rows),
                                s_qk,
                                sb.get(s_qk),
                                s_sm));
        }

        const int s_pv = sb.alloc();
        plan->add_mme(mbr.mme.mla_pv_w256, S.mla_P, def_mtp_kv, S.mla_PV, 0, s_sm, sb.get(s_sm), s_pv, {-1, TAG_WIN_KV, -1, -1});
        sb.add(s_pv, mbr.mme.mla_pv_w256.signal_count);

        const int s_acc = sb.alloc();
        {
            const std::array<DirectTpcTensor, 10> t = {
                make_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                make_t2(S.mla_l, DType::F32, 1, q_rows),
                make_t2(S.o_bf16, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.o_bf16, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                make_t2(S.mla_alpha, DType::F32, 1, q_rows),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t2(rope_base_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
                make_t2(rope_base_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            };
            const dk::mla_pv_accum_sram::Srfs srfs{
                Dsv41Dims::N_LOCAL_HEADS,
                R,
                dk::mla_pv_accum_sram::kFlagIsFirst | dk::mla_pv_accum_sram::kFlagIsLast |
                    dk::mla_pv_accum_sram::kFlagDoInvRope,
            };
            const auto sw = srfs.words();
            sb.add(s_acc,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::mla_pv_accum_sram::kSpec),
                                dk::mla_pv_accum_sram::kSpec,
                                t,
                                sw,
                                dk::mla_pv_accum_sram::grid(q_rows),
                                s_pv,
                                sb.get(s_pv),
                                s_acc));
        }

        const int s_ogq = sb.alloc();
        {
            const uint32_t items = 2u * R;
            const std::array<DirectTpcTensor, 5> t = {
                make_t3(S.o_bf16, DType::BF16, Dsv41Dims::O_GROUP_IN, 2, R),
                make_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[0], DType::F32, 1, R),
                make_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                make_t2(S.o_g_s[1], DType::F32, 1, R),
            };
            const std::array<uint32_t, 1> srfs = {1u};
            plan->add_tpc(kernels_->get("direct_o_group_quant_fp8"), t, srfs, items, active_tpc_count(items), s_acc, sb.get(s_acc), s_ogq, 0xf, {}, {}, 0);
            sb.add(s_ogq, active_tpc_count(items));
        }

        const uint32_t g0 = 2u * hg;
        const uint32_t g1 = g0 + 1u;
        const int s_woa = sb.alloc();
        plan->add_mme_pair(mbr.mme.woa_1g,
                           S.o_g_fp8[0],
                           mlw.wo_a.group_w_addr(g0),
                           S.woa_raw[0],
                           S.o_g_fp8[1],
                           mlw.wo_a.group_w_addr(g1),
                           S.woa_raw[1],
                           s_ogq,
                           sb.get(s_ogq),
                           s_woa);
        sb.add(s_woa, mbr.mme.woa_1g.signal_count * 2u);

        const int s_wdq = sb.alloc();
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t gidx = g0 + k;
            const std::array<DirectTpcTensor, 5> t = {
                make_t2(S.woa_raw[k], DType::BF16, Dsv41Dims::O_LORA, R),
                make_t2(S.o_g_s[k], DType::F32, 1, R),
                make_t1(mlw.wo_a.s_interleaved.addr + uint64_t(gidx) * Dsv41Dims::O_LORA * 4ull, DType::F32, Dsv41Dims::O_LORA),
                make_t2(S.woa_raw[k], DType::BF16, Dsv41Dims::O_LORA, R),
                make_t2(S.woa_dq[k], DType::BF16, Dsv41Dims::O_LORA, R),
            };
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
            const auto sw = srfs.words();
            sb.add(s_wdq,
                   add_spec_tpc(*plan,
                                kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                                dk::fp8_dq_add_bf16::kSpec,
                                t,
                                sw,
                                dk::fp8_dq_add_bf16::grid(R, 1u),
                                s_woa,
                                sb.get(s_woa),
                                s_wdq));
        }

        const bool is_final_pack = (step == 1u) && !include_wob_post;
        const int s_pack = is_final_pack ? -1 : sb.alloc();
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t col_off = (g0 + k) * Dsv41Dims::O_LORA;
            const std::array<DirectTpcTensor, 7> t = {
                make_t2(S.woa_dq[k], DType::BF16, Dsv41Dims::O_LORA, R),
                make_t2(mtp_wob_bf16_hbm_.addr(), DType::BF16, 8192, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            };
            const std::array<uint32_t, 2> srfs = {6u /*mode=copy_offset*/, col_off};
            plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), s_wdq, sb.get(s_wdq), s_pack, 0xf, {}, {}, 0);
            if (s_pack >= 0) sb.add(s_pack, active_tpc_count(R));
        }
        prev_sob = s_pack;
    }

    if (include_wob_post) {
        // Quantize mtp_wob_bf16_hbm_ [8192, R] -> FP8 -> mtp_wob MME -> folded hc_post_res onto mtp_x_res_hbm_!
        const int s_wq = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> t = {
                make_t2(mtp_wob_bf16_hbm_.addr(), DType::BF16, 8192, R),
                make_t2(S.wob_fp8, DType::F8, 8192, R),
                make_t2(S.wob_s, DType::F32, 1, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            };
            const std::array<uint32_t, 2> srfs = {1u /*mode=quant*/, 1u /*pow2*/};
            plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), prev_sob, sb.get(prev_sob), s_wq, 0xf, {}, {}, 0);
            sb.add(s_wq, active_tpc_count(R));
        }

        const int s_wob = sb.alloc();
        plan->add_mme(mbr.mme.mtp_wob, S.wob_fp8, mlw.wo_b.w.addr, S.attn_raw, 0, s_wq, sb.get(s_wq), s_wob);
        sb.add(s_wob, mbr.mme.mtp_wob.signal_count);

        {
            const std::array<DirectTpcTensor, 7> t = {
                make_t2(S.attn_raw, DType::BF16, Dsv41Dims::H, R),
                make_t2(S.wob_s, DType::F32, 1, R),
                make_t1(mlw.wo_b.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                make_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                make_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                make_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            };
            const dk::hc_post_res::Srfs srfs{dk::hc_post_res::kFlagFoldDq, 4u};
            const auto sw = srfs.words();
            add_spec_tpc(*plan,
                         kernels_->get(dk::hc_post_res::kSpec),
                         dk::hc_post_res::kSpec,
                         t,
                         sw,
                         dk::hc_post_res::grid(R, 4u),
                         s_wob,
                         sb.get(s_wob),
                         -1);
        }
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_hg_q(const MtpBucketRuntime& mbr,
                                                                 uint32_t stage_id,
                                                                 uint32_t hg) {
    const auto& mlw = resident_.weights.mtp.at(stage_id).block;
    const auto& S = mbr.sram;
    const uint32_t R = mbr.R;
    const uint32_t np = (R <= 6u) ? 4u : 1u;
    const uint64_t qb_w_off = uint64_t(hg) * Dsv41Dims::QB_DIM * Dsv41Dims::Q_LORA;
    const uint64_t qb_s_off = uint64_t(hg) * Dsv41Dims::QB_DIM * 4ull;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    const int s_qb = sb.alloc();
    plan->add_mme(mbr.mme.wqb, mtp_qr_fp8_hbm_.addr(), mlw.qb.w.addr + qb_w_off, S.q_raw, 0, -1, 0, s_qb);
    sb.add(s_qb, mbr.mme.wqb.signal_count);

    const int s_qdq = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.q_raw, DType::BF16, Dsv41Dims::QB_DIM, R),
            make_t2(mtp_qr_s_hbm_.addr(), DType::F32, 1, R),
            make_t1(mlw.qb.s_interleaved.addr + qb_s_off, DType::F32, Dsv41Dims::QB_DIM),
            make_t2(S.q_raw, DType::BF16, Dsv41Dims::QB_DIM, R),
            make_t2(q_all_hbm_.addr(), DType::BF16, Dsv41Dims::QB_DIM, R),
        };
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, np};
        const auto sw = srfs.words();
        sb.add(s_qdq,
               add_spec_tpc(*plan,
                            kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                            dk::fp8_dq_add_bf16::kSpec,
                            t,
                            sw,
                            dk::fp8_dq_add_bf16::grid(R, np),
                            s_qb,
                            sb.get(s_qb),
                            s_qdq));
    }

    {
        const std::array<DirectTpcTensor, 9> t = {
            make_t3(q_all_hbm_.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
            make_t3(q_all_hbm_.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
            make_t2(S.qa_kv_dq, DType::BF16, Dsv41Dims::KV_DIM, R),
            make_t1(mlw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
            make_t3(mtp_win_kv_hbm_.addr(), DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            make_t2(mtp_kv_slots_hbm_.addr(), DType::I32, 2, R),
            make_t2(rope_base_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_base_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const dk::mla_rope_kv_scatter::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::KV_DIM),
            dk::mla_rope_kv_scatter::kFlagDoQRope,
        };
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                     dk::mla_rope_kv_scatter::kSpec,
                     t,
                     sw,
                     dk::mla_rope_kv_scatter::grid(R),
                     s_qdq,
                     sb.get(s_qdq),
                     -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_mla_slot_r5(const MtpBucketRuntime& mbr5) {
    const auto& mlw0 = resident_.weights.mtp.at(0).block;
    const auto& S = mbr5.sram;
    constexpr uint32_t R = Dsv41Topology::kDsparkBlockSize;         // 5
    constexpr uint32_t q_rows = R * Dsv41Dims::N_LOCAL_HEADS;       // 80
    const uint64_t def_mtp_kv = mtp_win_slot_addr(0u, 0);

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    const int s_qk = sb.alloc();
    plan->add_mme(mbr5.mme.mla_qk_w256,
                  q_all_hbm_.addr(),
                  def_mtp_kv,
                  S.mla_S,
                  0,
                  -1,
                  0,
                  s_qk,
                  {TAG_SLOT_Q, TAG_WIN_KV, -1, -1});
    sb.add(s_qk, mbr5.mme.mla_qk_w256.signal_count);

    const int s_sm = sb.alloc();
    {
        const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagIsLast |
                                  dk::mla_softmax_sram::kFlagUseSink | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                  dk::mla_softmax_sram::kFlagBinaryMask;
        const std::array<DirectTpcTensor, 8> t = {
            make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
            make_t2(mtp_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            make_t1(mlw0.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
            make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
            make_t2(S.mla_m, DType::F32, 1, q_rows),
            make_t2(S.mla_l, DType::F32, 1, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
        };
        const std::array<int, 8> tags = {-1, TAG_SLOT_WIN_MASK, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
        const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R, sm_flags};
        const auto sw = srfs.words();
        sb.add(s_sm,
               add_spec_tpc(*plan,
                            kernels_->get(dk::mla_softmax_sram::kSpec),
                            dk::mla_softmax_sram::kSpec,
                            t,
                            sw,
                            dk::mla_softmax_sram::grid(q_rows),
                            s_qk,
                            sb.get(s_qk),
                            s_sm,
                            tags));
    }

    const int s_pv = sb.alloc();
    plan->add_mme(mbr5.mme.mla_pv_w256,
                  S.mla_P,
                  def_mtp_kv,
                  S.mla_PV,
                  0,
                  s_sm,
                  sb.get(s_sm),
                  s_pv,
                  {-1, TAG_WIN_KV, -1, -1});
    sb.add(s_pv, mbr5.mme.mla_pv_w256.signal_count);

    {
        const std::array<DirectTpcTensor, 10> t = {
            make_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            make_t2(S.mla_l, DType::F32, 1, q_rows),
            make_t2(o_bf16_hbm_.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(o_bf16_hbm_.addr(), DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            make_t2(rope_base_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_base_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const std::array<int, 10> tags = {-1, -1, -1, -1, TAG_SLOT_O, -1, -1, TAG_SLOT_ROPE_POS, -1, -1};
        const dk::mla_pv_accum_sram::Srfs srfs{
            Dsv41Dims::N_LOCAL_HEADS,
            R,
            dk::mla_pv_accum_sram::kFlagIsFirst | dk::mla_pv_accum_sram::kFlagIsLast |
                dk::mla_pv_accum_sram::kFlagDoInvRope,
        };
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::mla_pv_accum_sram::kSpec),
                     dk::mla_pv_accum_sram::kSpec,
                     t,
                     sw,
                     dk::mla_pv_accum_sram::grid(q_rows),
                     s_pv,
                     sb.get(s_pv),
                     -1,
                     tags);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_bslot_gather(const MtpBucketRuntime& mbr,
                                                                         uint32_t stage_id) {
    // Gather B active slots' MTP window KV [512, 256, max_batch] -> S.bslot_win_kv [512, 256, B] ONCE per stage
    // (stays hot in SRAM above peak_wo across all 4 head-groups hg=0..3!)
    const auto& S = mbr.sram;
    const uint32_t B = mbr.mme.bslot_B;
    const uint32_t np = (B <= 4u) ? 16u : 4u;
    const uint64_t aux_isa = kernels_->get("direct_aux_ops");
    const uint64_t win_base = mtp_win_kv_hbm_.addr() + uint64_t(stage_id) * win_layer_bytes_;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    const std::array<DirectTpcTensor, 7> t = {
        make_t3(win_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
        make_t1(mtp_bslot_ids_hbm_.addr(), DType::I32, B),
        make_t3(S.bslot_win_kv, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, B),
        make_t1(mtp_bslot_ids_hbm_.addr(), DType::I32, B),
        make_t1(mtp_bslot_ids_hbm_.addr(), DType::I32, B),
        make_t1(mtp_bslot_ids_hbm_.addr(), DType::I32, B),
        make_t1(mtp_bslot_ids_hbm_.addr(), DType::I32, B),
    };
    const std::array<uint32_t, 2> srfs = {7u /*mode=gather_bslot_kv*/, np};
    plan->add_tpc(aux_isa, t, srfs, B * np, active_tpc_count(B * np), -1, 0, -1, 0xf, {}, {}, 0);
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_bslot_mla(const MtpBucketRuntime& mbr,
                                                                      uint32_t stage_id,
                                                                      uint32_t hg) {
    const auto& mlw = resident_.weights.mtp.at(stage_id).block;
    const auto& S = mbr.sram;
    const uint32_t B = mbr.mme.bslot_B;
    const uint32_t R_eff = B * Dsv41Topology::kDsparkBlockSize;         // 5*B
    const uint32_t q_rows = R_eff * Dsv41Dims::N_LOCAL_HEADS;          // 80*B
    const uint64_t sink_a = mlw.attn_sink.addr + uint64_t(hg) * Dsv41Dims::N_LOCAL_HEADS * 4ull;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    const int s_qk = sb.alloc();
    plan->add_mme(mbr.mme.mtp_bslot_qk_w256, q_all_hbm_.addr(), S.bslot_win_kv, S.mla_S, 0, -1, 0, s_qk);
    sb.add(s_qk, mbr.mme.mtp_bslot_qk_w256.signal_count);

    const int s_sm = sb.alloc();
    {
        const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagIsLast |
                                  dk::mla_softmax_sram::kFlagUseSink | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                  dk::mla_softmax_sram::kFlagBinaryMask;
        const std::array<DirectTpcTensor, 8> t = {
            make_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
            make_t2(mtp_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, R_eff),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R_eff),
            make_t1(sink_a, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
            make_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
            make_t2(S.mla_m, DType::F32, 1, q_rows),
            make_t2(S.mla_l, DType::F32, 1, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
        };
        const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, R_eff, sm_flags};
        const auto sw = srfs.words();
        sb.add(s_sm, add_spec_tpc(*plan, kernels_->get(dk::mla_softmax_sram::kSpec), dk::mla_softmax_sram::kSpec,
                                  t, sw, dk::mla_softmax_sram::grid(q_rows), s_qk, sb.get(s_qk), s_sm));
    }

    const int s_pv = sb.alloc();
    plan->add_mme(mbr.mme.mtp_bslot_pv_w256, S.mla_P, S.bslot_win_kv, S.mla_PV, 0, s_sm, sb.get(s_sm), s_pv);
    sb.add(s_pv, mbr.mme.mtp_bslot_pv_w256.signal_count);

    {
        const std::array<DirectTpcTensor, 10> t = {
            make_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            make_t2(S.mla_l, DType::F32, 1, q_rows),
            make_t2(o_bf16_hbm_.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(o_bf16_hbm_.addr(), DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
            make_t2(S.mla_alpha, DType::F32, 1, q_rows),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R_eff),
            make_t2(rope_base_cos_hbm_.addr(), DType::F32, 32, max_rope_seq_),
            make_t2(rope_base_sin_hbm_.addr(), DType::F32, 32, max_rope_seq_),
        };
        const dk::mla_pv_accum_sram::Srfs srfs{
            Dsv41Dims::N_LOCAL_HEADS, R_eff,
            dk::mla_pv_accum_sram::kFlagIsFirst | dk::mla_pv_accum_sram::kFlagIsLast |
                dk::mla_pv_accum_sram::kFlagDoInvRope,
        };
        const auto sw = srfs.words();
        add_spec_tpc(*plan, kernels_->get(dk::mla_pv_accum_sram::kSpec), dk::mla_pv_accum_sram::kSpec,
                     t, sw, dk::mla_pv_accum_sram::grid(q_rows), s_pv, sb.get(s_pv), -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_hg_o(const MtpBucketRuntime& mbr,
                                                                 uint32_t stage_id,
                                                                 uint32_t hg,
                                                                 bool include_wob_post) {
    const auto& mlw = resident_.weights.mtp.at(stage_id).block;
    const auto& S = mbr.sram;
    const uint32_t R = mbr.R;
    const uint32_t np = (R <= 6u) ? 4u : 1u;
    const uint64_t aux_isa = kernels_->get("direct_aux_ops");

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    const int s_ogq = sb.alloc();
    {
        const uint32_t items = 2u * R;
        const std::array<DirectTpcTensor, 5> t = {
            make_t3(o_bf16_hbm_.addr(), DType::BF16, Dsv41Dims::O_GROUP_IN, 2, R),
            make_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
            make_t2(S.o_g_s[0], DType::F32, 1, R),
            make_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
            make_t2(S.o_g_s[1], DType::F32, 1, R),
        };
        const std::array<uint32_t, 1> srfs = {1u};
        plan->add_tpc(kernels_->get("direct_o_group_quant_fp8"), t, srfs, items, active_tpc_count(items), -1, 0, s_ogq, 0xf, {}, {}, 0);
        sb.add(s_ogq, active_tpc_count(items));
    }

    const uint32_t g0 = 2u * hg;
    const uint32_t g1 = g0 + 1u;
    const int s_woa = sb.alloc();
    plan->add_mme_pair(mbr.mme.woa_1g,
                       S.o_g_fp8[0],
                       mlw.wo_a.group_w_addr(g0),
                       S.woa_raw[0],
                       S.o_g_fp8[1],
                       mlw.wo_a.group_w_addr(g1),
                       S.woa_raw[1],
                       s_ogq,
                       sb.get(s_ogq),
                       s_woa);
    sb.add(s_woa, mbr.mme.woa_1g.signal_count * 2u);

    const int s_wdq = sb.alloc();
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t gidx = g0 + k;
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.woa_raw[k], DType::BF16, Dsv41Dims::O_LORA, R),
            make_t2(S.o_g_s[k], DType::F32, 1, R),
            make_t1(mlw.wo_a.s_interleaved.addr + uint64_t(gidx) * Dsv41Dims::O_LORA * 4ull, DType::F32, Dsv41Dims::O_LORA),
            make_t2(S.woa_raw[k], DType::BF16, Dsv41Dims::O_LORA, R),
            make_t2(S.woa_dq[k], DType::BF16, Dsv41Dims::O_LORA, R),
        };
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
        const auto sw = srfs.words();
        sb.add(s_wdq,
               add_spec_tpc(*plan,
                            kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                            dk::fp8_dq_add_bf16::kSpec,
                            t,
                            sw,
                            dk::fp8_dq_add_bf16::grid(R, 1u),
                            s_woa,
                            sb.get(s_woa),
                            s_wdq));
    }

    const int s_pack = include_wob_post ? sb.alloc() : -1;
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t col_off = (g0 + k) * Dsv41Dims::O_LORA;
        const std::array<DirectTpcTensor, 7> t = {
            make_t2(S.woa_dq[k], DType::BF16, Dsv41Dims::O_LORA, R),
            make_t2(mtp_wob_bf16_hbm_.addr(), DType::BF16, 8192, R),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
        };
        const std::array<uint32_t, 2> srfs = {6u /*mode=copy_offset*/, col_off};
        plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), s_wdq, sb.get(s_wdq), s_pack, 0xf, {}, {}, 0);
        if (s_pack >= 0) sb.add(s_pack, active_tpc_count(R));
    }

    if (include_wob_post) {
        const int s_wq = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> t = {
                make_t2(mtp_wob_bf16_hbm_.addr(), DType::BF16, 8192, R),
                make_t2(S.wob_fp8, DType::F8, 8192, R),
                make_t2(S.wob_s, DType::F32, 1, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
                make_t1(mtp_pos_hbm_.addr(), DType::I32, R),
            };
            const std::array<uint32_t, 2> srfs = {1u /*mode=quant*/, 1u /*pow2*/};
            plan->add_tpc(aux_isa, t, srfs, R, active_tpc_count(R), s_pack, sb.get(s_pack), s_wq, 0xf, {}, {}, 0);
            sb.add(s_wq, active_tpc_count(R));
        }

        const int s_wob = sb.alloc();
        plan->add_mme(mbr.mme.mtp_wob, S.wob_fp8, mlw.wo_b.w.addr, S.attn_raw, 0, s_wq, sb.get(s_wq), s_wob);
        sb.add(s_wob, mbr.mme.mtp_wob.signal_count);

        {
            const std::array<DirectTpcTensor, 7> t = {
                make_t2(S.attn_raw, DType::BF16, Dsv41Dims::H, R),
                make_t2(S.wob_s, DType::F32, 1, R),
                make_t1(mlw.wo_b.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                make_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                make_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                make_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                make_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            };
            const dk::hc_post_res::Srfs srfs{dk::hc_post_res::kFlagFoldDq, np};
            const auto sw = srfs.words();
            add_spec_tpc(*plan,
                         kernels_->get(dk::hc_post_res::kSpec),
                         dk::hc_post_res::kSpec,
                         t,
                         sw,
                         dk::hc_post_res::grid(R, np),
                         s_wob,
                         sb.get(s_wob),
                         -1);
        }
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_ffn(const MtpBucketRuntime& mbr, uint32_t stage_id) {
    const auto& mlw = resident_.weights.mtp.at(stage_id).block;
    const auto& S = mbr.sram;
    const uint32_t R = mbr.R;
    const uint32_t S_slots = R * Dsv41Topology::kMtpTopK;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. Decoupled MME hc_proj_bf16 || TPC hc_pre_rmsnorm_fp8 (zero dependency on ffn hc_sinkhorn!)
    const bool use_hc_mme = mbr.mme.has_hc_proj_bf16 && has_mtp_hc_fn_bf16_;
    int s_hcp = -1;
    if (use_hc_mme) {
        s_hcp = sb.alloc();
        plan->add_mme(mbr.mme.hc_proj_bf16, mtp_x_res_hbm_.addr(), mtp_hc_ffn_fn_bf16_addr(stage_id), S.hc_raw_mixes, 0, -1, 0, s_hcp);
        sb.add(s_hcp, mbr.mme.hc_proj_bf16.signal_count);
    }

    const int s_norm = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t1(mlw.ffn_norm.addr, DType::BF16, Dsv41Dims::H),
            make_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
            make_t2(S.x_scale, DType::F32, 1, R),
        };
        const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::H),
            dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
        };
        const auto sw = srfs.words();
        sb.add(s_norm,
               add_spec_tpc(*plan,
                            kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec),
                            dk::hc_pre_rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::hc_pre_rmsnorm_fp8::grid(R),
                            -1,
                            0,
                            s_norm));
    }

    // 2. MTP Router + Shared Expert w13 MME || Dynamic mHC FFN Sinkhorn on TPC!
    const int s_router = sb.alloc();
    plan->add_mme(mbr.mme.mtp_router, S.x_norm, mlw.gate_weight.addr, S.router_logits, 0, s_norm, sb.get(s_norm), s_router);
    sb.add(s_router, mbr.mme.mtp_router.signal_count);

    const int s_se1 = sb.alloc();
    plan->add_mme(mbr.mme.shared_w13, S.x_fp8, mlw.w13.w.addr, S.se_gu_raw, 0, s_norm, sb.get(s_norm), s_se1);
    sb.add(s_se1, mbr.mme.shared_w13.signal_count);

    {
        const std::array<DirectTpcTensor, 8> t = {
            make_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(mlw.hc_ffn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
            make_t2(use_hc_mme ? S.hc_raw_mixes : mtp_pre_mix_hbm_.addr(), DType::F32, 24u, R),
            make_t1(mlw.hc_ffn_scale.addr, DType::F32, 3u),
            make_t1(mlw.hc_ffn_base.addr, DType::F32, 24u),
            make_t2(mtp_pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
        };
        dk::hc_sinkhorn::Srfs srfs{};
        if (use_hc_mme) srfs.flags = dk::hc_sinkhorn::kFlagUsePrecompMixes;
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::hc_sinkhorn::kSpec),
                     dk::hc_sinkhorn::kSpec,
                     t,
                     sw,
                     dk::hc_sinkhorn::grid(R),
                     use_hc_mme ? s_hcp : -1,
                     use_hc_mme ? sb.get(s_hcp) : 0u,
                     -1);
    }

    const int s_tk = sb.alloc();
    const int s_route = sb.alloc();
    {
        // Always split Mode 0 (parallel top-k) -> SM2 SOB -> Mode 2 (kFlagPlanOnly) so STU writes to
        // topk_idx/topk_w drain and TPC L1 D-Cache invalidates (tpc_cmd=0xf) before scalar loads in build_local_plan!
        const std::array<DirectTpcTensor, 7> t = {
            make_t2(S.router_logits, DType::F32, Dsv41Topology::kMtpRoutedExperts, R),
            make_t1(mlw.gate_bias.addr, DType::F32, Dsv41Topology::kMtpRoutedExperts),
            make_t2(S.topk_idx, DType::I32, Dsv41Topology::kMtpTopK, R),
            make_t2(S.topk_w, DType::F32, Dsv41Topology::kMtpTopK, R),
            make_t1(S.plan1, DType::I32, 1 + 2 * S_slots),
            make_t1(S.plan2, DType::I32, 1 + 2 * S_slots),
            make_t1(S.slot_w, DType::F32, S_slots),
        };
        const dk::moe_route_topk::Srfs s0{
            1.0f / dk::dsv41::kGateTemp,
            dk::dsv41::kRouteScale,
            static_cast<uint32_t>(mlw.fp4.start_idx),
            mlw.fp4.n_experts,
            1u,
            1u,
            dk::moe_route_topk::kFlagNormTopkProb,
        };
        const auto sw0 = s0.words();
        sb.add(s_tk,
               add_spec_tpc(*plan,
                            kernels_->get(dk::moe_route_topk::kSpec),
                            dk::moe_route_topk::kSpec,
                            t,
                            sw0,
                            dk::moe_route_topk::grid_parallel_topk(R),
                            s_router,
                            sb.get(s_router),
                            s_tk));
        // D1: Zero-patch dead padding-row skip in batched MTP FFN via mtp_kv_slots_hbm_ [0, r] < 0!
        auto t_plan = t;
        uint32_t plan_flags = dk::moe_route_topk::kFlagNormTopkProb | dk::moe_route_topk::kFlagPlanOnly;
        if (R > Dsv41Topology::kDsparkBlockSize) {
            t_plan[0] = make_t2(mtp_kv_slots_hbm_.addr(), DType::I32, 2, R);
            plan_flags |= (1u << 5);
        }
        const dk::moe_route_topk::Srfs s1{
            1.0f / dk::dsv41::kGateTemp,
            dk::dsv41::kRouteScale,
            static_cast<uint32_t>(mlw.fp4.start_idx),
            mlw.fp4.n_experts,
            1u,
            1u,
            plan_flags,
        };
        const auto sw1 = s1.words();
        sb.add(s_route,
               add_spec_tpc(*plan,
                            kernels_->get(dk::moe_route_topk::kSpec),
                            dk::moe_route_topk::kSpec,
                            t_plan,
                            sw1,
                            dk::moe_route_topk::grid_single_tpc_plan(),
                            s_tk,
                            sb.get(s_tk),
                            s_route));
    }

    // 3. Overlapped Shared Expert MME (w13 already queued!) || 24-TPC 32-Expert FP4 MoE!
    const int s_join = sb.alloc();

    const int s_se_sw = sb.alloc();
    {
        const std::array<DirectTpcTensor, 5> t = {
            make_t2(S.se_gu_raw, DType::BF16, Dsv41Dims::SHARED_2I, R),
            make_t2(S.x_scale, DType::F32, 1, R),
            make_t1(mlw.w13.s.addr, DType::F32, Dsv41Dims::SHARED_2I),
            make_t2(S.se_hq, DType::F8, Dsv41Dims::SHARED_I, R),
            make_t2(S.se_hs, DType::F32, 1, R),
        };
        const dk::swiglu_dq_fp8::Srfs srfs{dk::dsv41::kSwigluLimit, dk::swiglu_dq_fp8::kFlagUsePow2};
        const auto sw = srfs.words();
        sb.add(s_se_sw,
               add_spec_tpc(*plan,
                            kernels_->get(dk::swiglu_dq_fp8::kSpec),
                            dk::swiglu_dq_fp8::kSpec,
                            t,
                            sw,
                            dk::swiglu_dq_fp8::grid(R),
                            s_se1,
                            sb.get(s_se1),
                            s_se_sw));
    }
    plan->add_mme(mbr.mme.shared_w2, S.se_hq, mlw.w2.w.addr, S.se_out_raw, 0, s_se_sw, sb.get(s_se_sw), s_join);
    sb.add(s_join, mbr.mme.shared_w2.signal_count);

    const int s_rg1 = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> t7 = {
            make_t3(mlw.fp4.pk13.addr, DType::U8, Dsv41Dims::H / 2, Dsv41Dims::MOE_2I, mlw.fp4.n_experts),
            make_t4(mlw.fp4.st13.addr, DType::U8, mlw.fp4.s13_width, mlw.fp4.s13_splits, Dsv41Dims::MOE_2I / 32, mlw.fp4.n_experts),
            make_t2(mlw.fp4.rs13.addr, DType::F32, Dsv41Dims::MOE_2I, mlw.fp4.n_experts),
            make_t1(fp4_lut_hbm_.addr(), DType::I32, 256),
            make_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
            make_t1(S.plan1, DType::I32, 1 + 2 * S_slots),
            make_t2(S.rg_y13, DType::F32, Dsv41Dims::MOE_2I, S_slots),
        };
        const std::array<uint32_t, 1> s1 = {1u};
        const uint32_t npts = Dsv41Dims::MOE_2I / 32u;
        plan->add_tpc_grid(kernels_->get("fp4f_rgemv_vlm4_w13"), t7, s1, {npts, 1u, 1u, 1u, 1u}, 0u, 24u,
                           s_route, sb.get(s_route), s_rg1, 0xf, {}, 0, {}, /*small_vlm=*/-1);
        sb.add(s_rg1, active_tpc_count(npts, 24u));
    }

    const int s_rg_sw = sb.alloc();
    {
        const std::array<DirectTpcTensor, 7> t = {
            make_t2(S.rg_y13, DType::F32, Dsv41Dims::MOE_2I, S_slots),
            make_t2(S.x_scale, DType::F32, 1, R),
            make_t2(mlw.fp4.rs13.addr, DType::F32, Dsv41Dims::MOE_2I, mlw.fp4.n_experts),
            make_t1(S.plan1, DType::I32, 1 + 2 * S_slots),
            make_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
            make_t2(S.rg_hq, DType::F8, Dsv41Dims::MOE_I, S_slots),
            make_t2(S.rg_hs, DType::F32, 1, S_slots),
        };
        const dk::fp4_swiglu_quant::Srfs srfs{dk::dsv41::kSwigluLimit, 0u};
        const auto sw = srfs.words();
        sb.add(s_rg_sw,
               add_spec_tpc(*plan,
                            kernels_->get(dk::fp4_swiglu_quant::kSpec),
                            dk::fp4_swiglu_quant::kSpec,
                            t,
                            sw,
                            dk::fp4_swiglu_quant::grid(S_slots),
                            s_rg1,
                            sb.get(s_rg1),
                            s_rg_sw));
    }

    {
        const std::array<DirectTpcTensor, 7> t7 = {
            make_t3(mlw.fp4.pk2.addr, DType::U8, Dsv41Dims::MOE_I / 2, Dsv41Dims::H, mlw.fp4.n_experts),
            make_t4(mlw.fp4.st2.addr, DType::U8, mlw.fp4.s2_width, mlw.fp4.s2_splits, Dsv41Dims::H / 32, mlw.fp4.n_experts),
            make_t2(mlw.fp4.rs2.addr, DType::F32, Dsv41Dims::H, mlw.fp4.n_experts),
            make_t1(fp4_lut_hbm_.addr(), DType::I32, 256),
            make_t2(S.rg_hq, DType::F8, Dsv41Dims::MOE_I, S_slots),
            make_t1(S.plan2, DType::I32, 1 + 2 * S_slots),
            make_t2(S.rg_y2, DType::F32, Dsv41Dims::H, S_slots),
        };
        const std::array<uint32_t, 1> s1 = {1u};
        const uint32_t npts = Dsv41Dims::H / 32u;
        plan->add_tpc_grid(kernels_->get("fp4f_rgemv_vlm4_w2"), t7, s1, {npts, 1u, 1u, 1u, 1u}, 0u, 24u,
                           s_rg_sw, sb.get(s_rg_sw), s_join, 0xf, {}, 0, {}, /*small_vlm=*/-1);
        sb.add(s_join, active_tpc_count(npts, 24u));
    }

    {
        const std::array<DirectTpcTensor, 10> t = {
            make_t2(S.rg_y2, DType::F32, Dsv41Dims::H, S_slots),
            make_t2(S.rg_hs, DType::F32, 1, S_slots),
            make_t2(mlw.fp4.rs2.addr, DType::F32, Dsv41Dims::H, mlw.fp4.n_experts),
            make_t1(S.plan1, DType::I32, 1 + 2 * S_slots),
            make_t1(S.slot_w, DType::F32, S_slots),
            make_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
            make_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.se_hs, DType::F32, 1, R),
            make_t1(mlw.w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
            make_t2(comm_send_addr(R), DType::BF16, Dsv41Dims::H, R),
        };
        const dk::moe_combine_sram::Srfs srfs{dk::moe_combine_sram::kFlagAddSharedExpert | dk::moe_combine_sram::kFlagFoldSeDq};
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::moe_combine_sram::kSpec),
                     dk::moe_combine_sram::kSpec,
                     t,
                     sw,
                     dk::moe_combine_sram::grid(Dsv41Dims::H),
                     s_join,
                     sb.get(s_join),
                     -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_mtp_draft_head(const MtpBucketRuntime& mbr) {
    const auto& S = mbr.sram;
    const uint32_t R = mbr.R;
    const auto& mtp2 = resident_.weights.mtp.at(2);

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    const int s_norm = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            make_t2(mtp_pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
            make_t1(mtp2.norm.addr, DType::BF16, Dsv41Dims::H),
            make_t2(S.head_norm, DType::BF16, Dsv41Dims::H, R),
            make_t2(S.head_fp8, DType::F8, Dsv41Dims::H, R),
            make_t2(S.head_s, DType::F32, 1, R),
        };
        const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps,
            1.0f / float(Dsv41Dims::H),
            dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
        };
        const auto sw = srfs.words();
        sb.add(s_norm,
               add_spec_tpc(*plan,
                            kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec),
                            dk::hc_pre_rmsnorm_fp8::kSpec,
                            t,
                            sw,
                            dk::hc_pre_rmsnorm_fp8::grid(R),
                            -1,
                            0,
                            s_norm));
    }

    plan->add_mme(mbr.mme.draft_head_32k_bf16,
                  S.head_norm,
                  resident_.weights.draft_head.weight.addr,
                  mtp_draft_logits_hbm_.addr(),
                  0,
                  s_norm,
                  sb.get(s_norm),
                  -1);
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_markov_b1_step(uint32_t step_k) {
    const auto& mm = markov_mme_by_b_.at(1u);
    const auto& mtp2 = resident_.weights.mtp.at(2);
    const auto& dh = resident_.weights.draft_head;

    const uint64_t prev_tok_addr = mtp_markov_toks_hbm_.addr() + uint64_t(step_k) * 256ull;
    const uint64_t next_tok_addr = mtp_markov_toks_hbm_.addr() + uint64_t(step_k + 1u) * 256ull;
    const uint64_t shortlist_id_addr = mtp_markov_ids_hbm_.addr() + uint64_t(step_k) * 256ull;
    const uint64_t draft_row_addr = mtp_draft_logits_hbm_.addr() + uint64_t(step_k) * Dsv41Topology::kDraftVocab * 2ull;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. Gather markov_embed[:, prev_tok] -> mtp_markov_emb_hbm_ [256, 1]
    const int s_emb = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(mtp2.markov_embed.addr, DType::BF16, 256, Dsv41Topology::kVocabSize),
            make_t1(prev_tok_addr, DType::I32, 1u),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_emb_hbm_.addr(), DType::BF16, 256, 1u),
            make_t1(shortlist_id_addr, DType::I32, 1u),
            make_t1(shortlist_id_addr, DType::I32, 1u),
        };
        const dk::mtp_dspark_prep::Srfs srfs{dk::mtp_dspark_prep::kModeMtp2MarkovGather, 0u, 1u};
        const auto sw = srfs.words();
        sb.add(s_emb,
               add_spec_tpc(*plan,
                            kernels_->get(dk::mtp_dspark_prep::kSpec),
                            dk::mtp_dspark_prep::kSpec,
                            t,
                            sw,
                            dk::mtp_dspark_prep::grid(1u),
                            -1,
                            0,
                            s_emb));
    }

    // 2. draft_markov_32k_R1 MME -> mtp_markov_bias_hbm_ [32768, 1] BF16
    const int s_bias = sb.alloc();
    plan->add_mme(mm, mtp_markov_emb_hbm_.addr(), dh.markov_weight.addr, mtp_markov_bias_hbm_.addr(), 0, s_emb, sb.get(s_emb), s_bias);
    sb.add(s_bias, mm.signal_count);

    // 3. Fused draft_logits[step_k] + markov_bias + argmax -> shortlist idx in mtp_markov_ids_hbm_[step_k]
    const int s_arg = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(draft_row_addr, DType::BF16, Dsv41Topology::kDraftVocab, 1u),
            make_t2(mtp_markov_bias_hbm_.addr(), DType::BF16, Dsv41Topology::kDraftVocab, 1u),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_bias_hbm_.addr(), DType::BF16, Dsv41Topology::kDraftVocab, 1u),
            make_t2(mtp_markov_max_hbm_.addr(), DType::F32, 1, 1u),
            make_t2(shortlist_id_addr, DType::I32, 1, 1u),
        };
        const dk::mtp_dspark_prep::Srfs srfs{dk::mtp_dspark_prep::kModeMtp2LogitsAddArgmax, 0u, 1u};
        const auto sw = srfs.words();
        sb.add(s_arg,
               add_spec_tpc(*plan,
                            kernels_->get(dk::mtp_dspark_prep::kSpec),
                            dk::mtp_dspark_prep::kSpec,
                            t,
                            sw,
                            dk::mtp_dspark_prep::grid(1u, 1u),
                            s_bias,
                            sb.get(s_bias),
                            s_arg));
    }

    // 4. Remap shortlist idx -> global vocab_id into mtp_markov_toks_hbm_[step_k + 1] (zero-patch chained!)
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(mtp2.markov_embed.addr, DType::BF16, 256, Dsv41Topology::kVocabSize),
            make_t1(shortlist_id_addr, DType::I32, 1u),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_emb_hbm_.addr(), DType::BF16, 256, 1u),
            make_t1(next_tok_addr, DType::I32, 1u),
            make_t1(shortlist_id_addr, DType::I32, 1u),
        };
        const dk::mtp_dspark_prep::Srfs srfs{
            dk::mtp_dspark_prep::kModeMtp2MarkovGather,
            dk::mtp_dspark_prep::kFlagM1RemapShortlist | dk::mtp_dspark_prep::kFlagM1RemapOnly,
            1u,
        };
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::mtp_dspark_prep::kSpec),
                     dk::mtp_dspark_prep::kSpec,
                     t,
                     sw,
                     dk::mtp_dspark_prep::grid(1u),
                     s_arg,
                     sb.get(s_arg),
                     -1);
    }

    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_markov_batched_step(uint32_t B, uint32_t step_k) {
    const auto& mm = markov_mme_by_b_.at(B);
    const auto& mtp2 = resident_.weights.mtp.at(2);
    const auto& dh = resident_.weights.draft_head;

    const uint64_t prev_tok_addr = mtp_markov_toks_hbm_.addr() + uint64_t(step_k) * 256ull;
    const uint64_t next_tok_addr = mtp_markov_toks_hbm_.addr() + uint64_t(step_k + 1u) * 256ull;
    const uint64_t shortlist_id_addr = mtp_markov_ids_hbm_.addr() + uint64_t(step_k) * 256ull;
    const uint64_t draft_step_addr = mtp_draft_logits_hbm_.addr() + uint64_t(step_k) * Dsv41Topology::kDraftVocab * 2ull;
    constexpr uint32_t kStride5Draft = Dsv41Topology::kDsparkBlockSize * Dsv41Topology::kDraftVocab;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. Gather markov_embed[:, prev_tok[0..B-1]] -> mtp_markov_emb_hbm_ [256, B]
    const int s_emb = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(mtp2.markov_embed.addr, DType::BF16, 256, Dsv41Topology::kVocabSize),
            make_t1(prev_tok_addr, DType::I32, B),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_emb_hbm_.addr(), DType::BF16, 256, B),
            make_t1(shortlist_id_addr, DType::I32, B),
            make_t1(shortlist_id_addr, DType::I32, B),
        };
        const dk::mtp_dspark_prep::Srfs srfs{dk::mtp_dspark_prep::kModeMtp2MarkovGather, 0u, 1u};
        const auto sw = srfs.words();
        sb.add(s_emb,
               add_spec_tpc(*plan,
                            kernels_->get(dk::mtp_dspark_prep::kSpec),
                            dk::mtp_dspark_prep::kSpec,
                            t,
                            sw,
                            dk::mtp_dspark_prep::grid(B),
                            -1,
                            0,
                            s_emb));
    }

    // 2. draft_markov_32k_R{B} MME -> mtp_markov_bias_hbm_ [32768, B] BF16
    const int s_bias = sb.alloc();
    plan->add_mme(mm, mtp_markov_emb_hbm_.addr(), dh.markov_weight.addr, mtp_markov_bias_hbm_.addr(), 0, s_emb, sb.get(s_emb), s_bias);
    sb.add(s_bias, mm.signal_count);

    // 3. Hardware stride-5 load of draft_logits[5*bi + step_k] + markov_bias[bi] + argmax -> shortlist_id_addr[0..B-1]
    const int s_arg = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(draft_step_addr, DType::BF16, Dsv41Topology::kDraftVocab, B, kStride5Draft),
            make_t2(mtp_markov_bias_hbm_.addr(), DType::BF16, Dsv41Topology::kDraftVocab, B),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_bias_hbm_.addr(), DType::BF16, Dsv41Topology::kDraftVocab, B),
            make_t2(mtp_markov_max_hbm_.addr(), DType::F32, 1, B),
            make_t2(shortlist_id_addr, DType::I32, 1, B),
        };
        const dk::mtp_dspark_prep::Srfs srfs{dk::mtp_dspark_prep::kModeMtp2LogitsAddArgmax, 0u, 1u};
        const auto sw = srfs.words();
        sb.add(s_arg,
               add_spec_tpc(*plan,
                            kernels_->get(dk::mtp_dspark_prep::kSpec),
                            dk::mtp_dspark_prep::kSpec,
                            t,
                            sw,
                            dk::mtp_dspark_prep::grid(B, 1u),
                            s_bias,
                            sb.get(s_bias),
                            s_arg));
    }

    // 4. Remap shortlist idx[0..B-1] -> global vocab_id into next_tok_addr[0..B-1] (0-patch chained!)
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(mtp2.markov_embed.addr, DType::BF16, 256, Dsv41Topology::kVocabSize),
            make_t1(shortlist_id_addr, DType::I32, B),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_emb_hbm_.addr(), DType::BF16, 256, B),
            make_t1(next_tok_addr, DType::I32, B),
            make_t1(shortlist_id_addr, DType::I32, B),
        };
        const dk::mtp_dspark_prep::Srfs srfs{
            dk::mtp_dspark_prep::kModeMtp2MarkovGather,
            dk::mtp_dspark_prep::kFlagM1RemapShortlist | dk::mtp_dspark_prep::kFlagM1RemapOnly,
            1u,
        };
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::mtp_dspark_prep::kSpec),
                     dk::mtp_dspark_prep::kSpec,
                     t,
                     sw,
                     dk::mtp_dspark_prep::grid(B),
                     s_arg,
                     sb.get(s_arg),
                     -1);
    }

    plan->prepare();
    return plan;
}

const std::array<std::unique_ptr<DirectPlan>, Dsv41Topology::kDsparkBlockSize>&
Dsv41FullEngine::get_or_build_markov_chain(uint32_t B) {
    if (auto it = markov_chains_by_b_.find(B); it != markov_chains_by_b_.end()) return it->second;
    std::array<std::unique_ptr<DirectPlan>, Dsv41Topology::kDsparkBlockSize> ch;
    for (uint32_t k = 0; k < Dsv41Topology::kDsparkBlockSize; ++k) {
        ch[k] = build_plan_markov_batched_step(B, k);
    }
    auto [it, _] = markov_chains_by_b_.emplace(B, std::move(ch));
    return it->second;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_markov_stochastic_step(uint32_t B, uint32_t step_k) {
    // Decode: True p/q Stochastic DSpark Markov Step:
    //   1. Gather markov_embed[:, mtp_markov_tok_hbm_[0..B-1]] -> mtp_markov_emb_hbm_ [256, B]
    //   2. draft_markov_32k_R{B} MME -> mtp_markov_bias_hbm_ [32768, B] BF16
    //   3. Mode 2 with `kFlagM2WriteCombined` (`4u`) writes `draft_logits[5*bi + step_k] + markov_bias[bi]`
    //      IN-PLACE into `mtp_markov_bias_hbm_` so CPU AVX2 `sample_draft_shortlist_bf16` draws `d_k ~ q_k`!
    const auto& mm = markov_mme_by_b_.at(B);
    const auto& mtp2 = resident_.weights.mtp.at(2);
    const auto& dh = resident_.weights.draft_head;
    const uint64_t draft_step_addr = mtp_draft_logits_hbm_.addr() + uint64_t(step_k) * Dsv41Topology::kDraftVocab * 2ull;
    constexpr uint32_t kStride5Draft = Dsv41Topology::kDsparkBlockSize * Dsv41Topology::kDraftVocab;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    const int s_emb = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(mtp2.markov_embed.addr, DType::BF16, 256, Dsv41Topology::kVocabSize),
            make_t1(mtp_markov_tok_hbm_.addr(), DType::I32, B),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_emb_hbm_.addr(), DType::BF16, 256, B),
            make_t1(mtp_markov_id_hbm_.addr(), DType::I32, B),
            make_t1(mtp_markov_id_hbm_.addr(), DType::I32, B),
        };
        const dk::mtp_dspark_prep::Srfs srfs{dk::mtp_dspark_prep::kModeMtp2MarkovGather, 0u, 1u};
        const auto sw = srfs.words();
        sb.add(s_emb,
               add_spec_tpc(*plan,
                            kernels_->get(dk::mtp_dspark_prep::kSpec),
                            dk::mtp_dspark_prep::kSpec,
                            t,
                            sw,
                            dk::mtp_dspark_prep::grid(B),
                            -1,
                            0,
                            s_emb));
    }

    const int s_bias = sb.alloc();
    plan->add_mme(mm, mtp_markov_emb_hbm_.addr(), dh.markov_weight.addr, mtp_markov_bias_hbm_.addr(), 0,
                  s_emb, sb.get(s_emb), s_bias);
    sb.add(s_bias, mm.signal_count);

    {
        const uint32_t np = (B <= 4u) ? 4u : 1u;
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(draft_step_addr, DType::BF16, Dsv41Topology::kDraftVocab, B, (B > 1u) ? kStride5Draft : 0u),
            make_t2(mtp_markov_bias_hbm_.addr(), DType::BF16, Dsv41Topology::kDraftVocab, B),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_bias_hbm_.addr(), DType::BF16, Dsv41Topology::kDraftVocab, B),
            make_t2(mtp_markov_max_hbm_.addr(), DType::F32, np, B),
            make_t2(mtp_markov_id_hbm_.addr(), DType::I32, np, B),
        };
        const dk::mtp_dspark_prep::Srfs srfs{
            dk::mtp_dspark_prep::kModeMtp2LogitsAddArgmax,
            dk::mtp_dspark_prep::kFlagM2WriteCombined,
            np,
        };
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::mtp_dspark_prep::kSpec),
                     dk::mtp_dspark_prep::kSpec,
                     t,
                     sw,
                     dk::mtp_dspark_prep::grid(B, np),
                     s_bias,
                     sb.get(s_bias),
                     -1);
    }

    plan->prepare();
    return plan;
}

const std::array<std::unique_ptr<DirectPlan>, Dsv41Topology::kDsparkBlockSize>&
Dsv41FullEngine::get_or_build_markov_stoch_chain(uint32_t B) {
    if (auto it = markov_stoch_chains_by_b_.find(B); it != markov_stoch_chains_by_b_.end()) return it->second;
    std::array<std::unique_ptr<DirectPlan>, Dsv41Topology::kDsparkBlockSize> ch;
    for (uint32_t k = 0; k < Dsv41Topology::kDsparkBlockSize; ++k) {
        ch[k] = build_plan_markov_stochastic_step(B, k);
    }
    auto [it, _] = markov_stoch_chains_by_b_.emplace(B, std::move(ch));
    return it->second;
}

DirectPlan& Dsv41FullEngine::get_or_build_markov_plan(uint32_t B) {
    if (auto it = markov_step_plans_.find(B); it != markov_step_plans_.end()) return *it->second;
    const auto& mm = markov_mme_by_b_.at(B);
    const auto& mtp2 = resident_.weights.mtp.at(2);
    const auto& dh = resident_.weights.draft_head;

    auto plan = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    // 1. Gather markov_embed[:, prev_tok] -> mtp_markov_emb_hbm_ [256, B]
    const int s_emb = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(mtp2.markov_embed.addr, DType::BF16, 256, Dsv41Topology::kVocabSize),
            make_t1(mtp_markov_tok_hbm_.addr(), DType::I32, B),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_emb_hbm_.addr(), DType::BF16, 256, B),
            make_t1(mtp_markov_id_hbm_.addr(), DType::I32, B),
            make_t1(mtp_markov_id_hbm_.addr(), DType::I32, B),
        };
        const dk::mtp_dspark_prep::Srfs srfs{dk::mtp_dspark_prep::kModeMtp2MarkovGather, 0u, 1u};
        const auto sw = srfs.words();
        sb.add(s_emb,
               add_spec_tpc(*plan,
                            kernels_->get(dk::mtp_dspark_prep::kSpec),
                            dk::mtp_dspark_prep::kSpec,
                            t,
                            sw,
                            dk::mtp_dspark_prep::grid(B),
                            -1,
                            0,
                            s_emb));
    }

    // 2. draft_markov_32k MME -> mtp_markov_bias_hbm_ [32768, B] BF16
    const int s_bias = sb.alloc();
    plan->add_mme(mm, mtp_markov_emb_hbm_.addr(), dh.markov_weight.addr, mtp_markov_bias_hbm_.addr(), 0, s_emb, sb.get(s_emb), s_bias);
    sb.add(s_bias, mm.signal_count);

    // 3. Fused draft_logits[step_k] + markov_bias + argmax (1 part -> shortlist idx in mtp_markov_id_hbm_!)
    const int s_arg = sb.alloc();
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(mtp_draft_logits_hbm_.addr(), DType::BF16, Dsv41Topology::kDraftVocab, B),
            make_t2(mtp_markov_bias_hbm_.addr(), DType::BF16, Dsv41Topology::kDraftVocab, B),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_bias_hbm_.addr(), DType::BF16, Dsv41Topology::kDraftVocab, B),
            make_t2(mtp_markov_max_hbm_.addr(), DType::F32, 1, B),
            make_t2(mtp_markov_id_hbm_.addr(), DType::I32, 1, B),
        };
        const std::array<int, 6> tags = {TAG_MTP_DRAFT_ROW, -1, -1, -1, -1, -1};
        const dk::mtp_dspark_prep::Srfs srfs{dk::mtp_dspark_prep::kModeMtp2LogitsAddArgmax, 0u, 1u};
        const auto sw = srfs.words();
        sb.add(s_arg,
               add_spec_tpc(*plan,
                            kernels_->get(dk::mtp_dspark_prep::kSpec),
                            dk::mtp_dspark_prep::kSpec,
                            t,
                            sw,
                            dk::mtp_dspark_prep::grid(B, 1u),
                            s_bias,
                            sb.get(s_bias),
                            s_arg,
                            tags));
    }

    // 4. Remap shortlist idx -> global vocab_id directly into mtp_markov_tok_hbm_ (ready for next step!)
    {
        const std::array<DirectTpcTensor, 6> t = {
            make_t2(mtp2.markov_embed.addr, DType::BF16, 256, Dsv41Topology::kVocabSize),
            make_t1(mtp_markov_id_hbm_.addr(), DType::I32, B),
            make_t1(dh.vocab_ids.addr, DType::I32, Dsv41Topology::kDraftVocab),
            make_t2(mtp_markov_emb_hbm_.addr(), DType::BF16, 256, B),
            make_t1(mtp_markov_tok_hbm_.addr(), DType::I32, B),
            make_t1(mtp_markov_id_hbm_.addr(), DType::I32, B),
        };
        const dk::mtp_dspark_prep::Srfs srfs{
            dk::mtp_dspark_prep::kModeMtp2MarkovGather,
            dk::mtp_dspark_prep::kFlagM1RemapShortlist | dk::mtp_dspark_prep::kFlagM1RemapOnly,
            1u,
        };
        const auto sw = srfs.words();
        add_spec_tpc(*plan,
                     kernels_->get(dk::mtp_dspark_prep::kSpec),
                     dk::mtp_dspark_prep::kSpec,
                     t,
                     sw,
                     dk::mtp_dspark_prep::grid(B),
                     s_arg,
                     sb.get(s_arg),
                     -1);
    }

    plan->prepare();
    auto* ptr = plan.get();
    markov_step_plans_.emplace(B, std::move(plan));
    return *ptr;
}

DirectPlan& Dsv41FullEngine::get_slot_mla_plan(BucketRuntime& sbr, uint32_t mode, uint32_t pool_idx) {
    if (pool_idx >= BucketRuntime::kMaxChainSlots) {
        throw std::out_of_range("Dsv41FullEngine::get_slot_mla_plan: pool_idx out of range");
    }
    if (mode == 0u) {
        auto& ptr = sbr.plan_mla_win_pool[pool_idx];
        if (!ptr) ptr = build_plan_mla_slot(sbr, /*has_comp=*/false, /*use_sel512=*/false);
        return *ptr;
    }
    if (mode == 1u) {
        auto& ptr = sbr.plan_mla_comp_pool[pool_idx];
        if (!ptr) ptr = build_plan_mla_slot(sbr, /*has_comp=*/true, /*use_sel512=*/false);
        return *ptr;
    }
    auto& ptr = sbr.plan_mla_sel512_pool[pool_idx];
    if (!ptr) ptr = build_plan_mla_slot(sbr, /*has_comp=*/true, /*use_sel512=*/true);
    return *ptr;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_idx_score(const BucketRuntime& br, int32_t fixed_pool) {
    const uint32_t R = br.R;
    const bool is_fixed = (fixed_pool >= 0);
    const uint32_t pool_u = is_fixed ? static_cast<uint32_t>(fixed_pool) : 0u;
    auto p = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;
    const int s_qk = sb.alloc();
    p->add_mme(br.mme.idx_qk_l4096,
               idx_q_hbm_.addr(),
               idx_k_slot_addr(pool_u, 0),
               idx_dots_hbm_.addr(),
               0,
               -1,
               0,
               s_qk,
               {is_fixed ? -1 : TAG_IDX_Q, TAG_IDX_K_CHUNK, -1, -1});
    sb.add(s_qk, br.mme.idx_qk_l4096.signal_count);

    const uint32_t np = (R <= 6) ? 4u : 1u;
    const std::array<DirectTpcTensor, 4> t = {
        make_t3(idx_dots_hbm_.addr(), DType::BF16, Dsv41Topology::kIdxChunkL, Dsv41Topology::kIdxHeads, R),
        make_t2(idx_w_hbm_.addr(), DType::BF16, Dsv41Topology::kIdxHeads, R),
        make_t1(idx_chunk_vlen_hbm_.addr(), DType::I32, R),
        // Hardware dim-1 stride = max_idx_L_ supports arbitrary multi-chunk (4096, 8192, ..., 131072+) scoring!
        make_t2(idx_scores_hbm_.addr(), DType::BF16, Dsv41Topology::kIdxChunkL, R, max_idx_L_),
    };
    const std::array<int, 4> tags = {
        -1,
        is_fixed ? -1 : TAG_IDX_W,
        is_fixed ? -1 : TAG_IDX_VLEN,
        is_fixed ? -1 : TAG_IDX_SCORES_OUT,
    };
    const dk::k6_indexer_score::Srfs srfs{
        dk::dsv41::kIndexWeightScale,
        dk::k6_indexer_score::kFlagApplyReachMask | dk::k6_indexer_score::kFlagScaleWts,
        np,
    };
    const auto sw = srfs.words();
    add_spec_tpc(*p,
                 kernels_->get(dk::k6_indexer_score::kSpec),
                 dk::k6_indexer_score::kSpec,
                 t,
                 sw,
                 dk::k6_indexer_score::grid(R, np),
                 s_qk,
                 sb.get(s_qk),
                 -1,
                 tags);
    p->prepare();
    return p;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_idx_emit(const BucketRuntime& br, uint32_t tier_L) {
    // K6-Block8: Exact Block-8 VLM + On-Chip SRAM K6 Top-K (1.03x HBM reads vs 5.0x legacy radix-16!)
    //   - tier_L <= 32768:  2-stage Direct-VLM (Stage 1 writes bitmaps directly -> Stage 3 emits!)
    //   - tier_L <= 262144: 3-stage Block-8 VLM + SRAM metadata at br.sram.usable_base
    //   - tier_L >  262144: legacy 2-stage k6_threshold_emit fallback for >262K ultra-long context
    const uint32_t R = br.R;
    auto p = std::make_unique<DirectPlan>(*rt_, 0);
    SobBook sb;

    if (tier_L <= 262144u) {
        const uint64_t sram_b8_meta = br.sram.usable_base;  // <= 1.08 MiB SRAM (100% free during K6 emit!)
        const std::array<DirectTpcTensor, 4> t_b8 = {
            make_t1(idx_valid_len_hbm_.addr(), DType::I32, R),
            make_t2(idx_scores_hbm_.addr(), DType::BF16, tier_L, R, max_idx_L_),
            make_t2(sram_b8_meta, DType::I32, dk::k6_block8::kMetaCols, R),
            make_t2(idx_topk_hbm_.addr(), DType::I32, Dsv41Topology::kCompTileW, R),
        };
        const uint64_t k6_isa = kernels_->get(dk::k6_block8::kSpec);
        const auto k6_grid = dk::k6_block8::grid(R);
        const std::array<int, 4> tags_out = {-1, -1, -1, TAG_IDX_TOPK_OUT};
        const int s_b8_1 = sb.alloc();
        {
            const dk::k6_block8::Srfs s1{dk::k6_block8::kFlagStage1Filter | dk::k6_block8::kFlagRawBf16Scores};
            const auto sw1 = s1.words();
            sb.add(s_b8_1, add_spec_tpc(*p, k6_isa, dk::k6_block8::kSpec, t_b8, sw1, k6_grid, -1, 0, s_b8_1, tags_out));
        }
        if (tier_L <= 32768u) {
            const dk::k6_block8::Srfs s3{dk::k6_block8::kFlagStage3Emit};
            const auto sw3 = s3.words();
            add_spec_tpc(*p, k6_isa, dk::k6_block8::kSpec, t_b8, sw3, k6_grid, s_b8_1, sb.get(s_b8_1), -1, tags_out);
        } else {
            const int s_b8_2 = sb.alloc();
            {
                const dk::k6_block8::Srfs s2{dk::k6_block8::kFlagStage2Load | dk::k6_block8::kFlagRawBf16Scores};
                const auto sw2 = s2.words();
                sb.add(s_b8_2, add_spec_tpc(*p, k6_isa, dk::k6_block8::kSpec, t_b8, sw2, k6_grid,
                                            s_b8_1, sb.get(s_b8_1), s_b8_2));
            }
            {
                const dk::k6_block8::Srfs s3{dk::k6_block8::kFlagStage3Emit};
                const auto sw3 = s3.words();
                add_spec_tpc(*p, k6_isa, dk::k6_block8::kSpec, t_b8, sw3, k6_grid, s_b8_2, sb.get(s_b8_2), -1, tags_out);
            }
        }
        p->prepare();
        return p;
    }

    const uint32_t M = dk::k6_threshold_emit::metadata_cols(tier_L);
    const std::array<DirectTpcTensor, 4> t = {
        make_t1(idx_valid_len_hbm_.addr(), DType::I32, R),
        make_t2(idx_scores_hbm_.addr(), DType::BF16, tier_L, R, max_idx_L_),
        make_t2(idx_meta_hbm_.addr(), DType::I32, M, R),
        make_t2(idx_topk_hbm_.addr(), DType::I32, Dsv41Topology::kCompTileW, R),
    };
    const uint64_t isa = kernels_->get(dk::k6_threshold_emit::kSpec);
    const auto grid = dk::k6_threshold_emit::grid(R);
    const int s_th = sb.alloc();
    {
        const dk::k6_threshold_emit::Srfs srfs{
            dk::k6_threshold_emit::kFlagRunThreshold | dk::k6_threshold_emit::kFlagRawBf16Scores};
        const auto sw = srfs.words();
        sb.add(s_th, add_spec_tpc(*p, isa, dk::k6_threshold_emit::kSpec, t, sw, grid, -1, 0, s_th));
    }
    {
        const std::array<int, 4> tags = {-1, -1, -1, TAG_IDX_TOPK_OUT};
        const dk::k6_threshold_emit::Srfs srfs{dk::k6_threshold_emit::kFlagRunEmit};
        const auto sw = srfs.words();
        add_spec_tpc(*p, isa, dk::k6_threshold_emit::kSpec, t, sw, grid, s_th, sb.get(s_th), -1, tags);
    }
    p->prepare();
    return p;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_idx_l20_cand(const BucketRuntime& br, uint32_t mode) {
    const uint32_t R = br.R;
    const uint32_t cols = std::min<uint32_t>(max_idx_L_, 1048576u);  // Full 1M on-device L20 candidate filter!
    const uint32_t bmax_cap = std::min<uint32_t>(
        131072u, static_cast<uint32_t>(idx_meta_hbm_.size() / (uint64_t(R) * sizeof(uint16_t))));
    auto p = std::make_unique<DirectPlan>(*rt_, 0);
    const std::array<DirectTpcTensor, 5> t = {
        make_t1(idx_valid_len_hbm_.addr(), DType::I32, R),
        make_t2(idx_scores_hbm_.addr(), DType::BF16, cols, R, max_idx_L_),
        make_t2(idx_l20_cand_bits_hbm_.addr(), DType::I32, 4096u, R),
        make_t2(idx_l20_cand_hdr_hbm_.addr(), DType::I32, 64u, R),
        make_t2(idx_meta_hbm_.addr(), DType::I16, std::max<uint32_t>(bmax_cap, 1u), R),
    };
    const std::array<int, 5> tags = {-1, -1, TAG_IDX_CAND_BITS, TAG_IDX_CAND_HDR, -1};
    const std::array<uint32_t, 2> srfs = {mode, Dsv41Topology::kCandTopkBlocks};
    p->add_tpc(kernels_->get("direct_k6_l20_cand"), t, srfs, R, active_tpc_count(R), -1, 0, -1, 0xf, tags, {}, 0);
    p->prepare();
    return p;
}

std::unique_ptr<DirectPlan> Dsv41FullEngine::build_plan_idx_gather(const BucketRuntime& br, uint32_t pool_idx) {
    // Per-pool gather plan using virtual-unit layout [512, unit_rows, total_comp_kv_units_] (0 runtime patching;
    // row_batch_idx_hbm_ holds slot_comp_unit_base_[sid], supporting asymmetric 1M/128K/16K KV pools!).
    const uint32_t R = br.R;
    const uint32_t np = 4u;
    const uint32_t unit_rows = unit_rows_per_pool_[pool_idx];
    auto p = std::make_unique<DirectPlan>(*rt_, 0);
    const std::array<DirectTpcTensor, 7> t = {
        make_t3(global_comp_kv_hbm_[pool_idx].addr(), DType::BF16, Dsv41Dims::KV_DIM, unit_rows, total_comp_kv_units_),
        make_t2(idx_topk_hbm_.addr(), DType::I32, Dsv41Topology::kCompTileW, R),
        make_t1(row_batch_idx_hbm_.addr(), DType::I32, R),
        make_t3(sel_kv_hbm_.addr(), DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kCompTileW, R),
        make_t2(sel_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kCompTileW, R),
        make_t1(rope_pos_hbm_.addr(), DType::I32, R),
        make_t1(rope_pos_hbm_.addr(), DType::I32, R),
    };
    const std::array<uint32_t, 2> srfs = {5u /*mode=gather_kv*/, np};
    p->add_tpc(kernels_->get("direct_aux_ops"), t, srfs, R * np, active_tpc_count(R * np), -1, 0, -1, 0xf, {}, {}, 0);
    p->prepare();
    return p;
}

DirectPlan* Dsv41FullEngine::select_idx_emit_plan(BucketRuntime& br, uint32_t needed_L, uint64_t topk_out_addr) {
    for (auto& tier : br.idx_emit_tiers) {
        if (tier.max_L >= needed_L) {
            if (tier.last_topk_addr != topk_out_addr) {
                tier.plan->patch_addr(TAG_IDX_TOPK_OUT, topk_out_addr);
                tier.last_topk_addr = topk_out_addr;
            }
            return tier.plan.get();
        }
    }
    throw std::runtime_error("Dsv41FullEngine: K6 needed_L=" + std::to_string(needed_L) +
                             " exceeds allocated max_idx_L_=" + std::to_string(max_idx_L_));
}

std::unique_ptr<Dsv41FullEngine::BucketRuntime> Dsv41FullEngine::compile_bucket(uint32_t R) {
    auto br = std::make_unique<BucketRuntime>();
    br->R = R;
    br->sram = FullEngineSramLayout::build(rt_->sram_base(), rt_->sram_size(), R);
    br->mme = load_mme_bundle(R, /*require_mtp_draft=*/false);

    br->plan_embed = build_plan_embed(R, token_ids_hbm_.addr(), x_res_hbm_.addr(), pre_mix_hbm_.addr());
    br->plan_o_group_quant = build_plan_o_group_quant(*br);
    br->plan_post_ffn = build_plan_post_ffn(R, x_res_hbm_.addr());
    br->plan_hc_attn_mix = build_plan_hc_mix(*br, /*is_ffn=*/false);
    br->plan_hc_ffn_mix = build_plan_hc_mix(*br, /*is_ffn=*/true);
    if (enable_ag4_local_ && world_size_ > 1u && R <= 6u) {
        br->plan_ag4_reduce = build_plan_ag4_reduce(R);
    }
    br->plan_engram[0] = build_plan_engram(*br, 1u);
    br->plan_engram[1] = build_plan_engram(*br, 14u);

    const bool compile_single_slot_fast = (R <= 6u);
    const bool compile_per_slot_k6 = (R <= 16u) || (enable_kv_offload_ && R == 48u);
    const bool compile_mla_sel512_fast = (R <= 6u);
    const char* rmw_env = std::getenv("EP4_DIRECT_DECODE_RMW_MOE");
    const bool want_decode_rmw =
        (rmw_env == nullptr || *rmw_env == '\0' || std::strcmp(rmw_env, "0") != 0) &&
        (std::getenv("EP4_DIRECT_PREFILL_MOE_BF16_ACC") == nullptr ||
         std::strcmp(std::getenv("EP4_DIRECT_PREFILL_MOE_BF16_ACC"), "0") == 0) &&
        fs::is_directory(fs::path(desc_dir_) / "moe_w13_half_cap32") &&
        fs::is_directory(fs::path(desc_dir_) / "moe_w2_cap32");
    uint32_t rmw_min_r = 6u;
    if (const char* env = std::getenv("EP4_DIRECT_DECODE_RMW_MIN_R"); env && *env) {
        const long long v = std::atoll(env);
        if (v >= 1 && v <= 96) rmw_min_r = static_cast<uint32_t>(v);
    }
    // Skip superseded RGEMV FFN plans on R >= rmw_min_r (keep L0 on R=48 for run_prefill_l0_diag!) -> saves ~28 MiB hbm_shared!
    const bool skip_rgemv_ffn = (want_decode_rmw && R >= rmw_min_r);
    const uint32_t n_layers = static_cast<uint32_t>(resident_.weights.layers.size());
    br->layers.resize(n_layers);
    for (uint32_t li = 0; li < n_layers; ++li) {
        if (compile_single_slot_fast) {
            br->layers[li].attn_fast = build_plan_attn_fast(*br, li);
        }
        br->layers[li].attn_pre = build_plan_attn_pre(*br, li);
        if (Dsv41Topology::is_kv_source(li) && Dsv41Topology::compress_ratio(li) == 2) {
            if (compile_single_slot_fast) {
                br->layers[li].comp_r2_single = build_plan_comp_r2_single(*br, li);
            }
            if (R > 1u) {
                br->layers[li].comp_r2_multi = build_plan_comp_r2_multi(*br, li);
            }
            if (R == 6u) {
                br->layers[li].comp_r2_finish = build_plan_comp_r2_finish(*br, li);
            }
        }
        if (compile_mla_sel512_fast && br->mme.has_sel_mla && Dsv41Topology::compress_ratio(li) > 0) {
            br->layers[li].mla_sel512 =
                build_plan_mla_slot(*br, /*has_comp=*/true, /*use_sel512=*/true, static_cast<int32_t>(li));
        }
        br->layers[li].attn_post = build_plan_attn_post(*br, li, /*skip_ogq=*/true);
        const char* ihc_e = std::getenv("EP4_DIRECT_INLINE_HC_FAST_AR");
        const bool ihc_on = !(ihc_e && *ihc_e && std::strcmp(ihc_e, "0") == 0);
        br->layers[li].hc_attn_inlined = (ihc_on && use_fast_ar_for(R) && has_hc_fn_bf16_ && (R == 1u || R == 6u));
        // Skip superseded RGEMV FFN plans on R>=rmw_min_r (keep L0 on R=48 for prefill_l0_diag & L0/L1/L2/L14 on R=6 for parity_full!)
        const bool keep_for_diag = (li == 0u && R == 48u) || (R == 6u && (li == 0u || li == 1u || li == 2u || li == 14u));
        if (!skip_rgemv_ffn || keep_for_diag) {
            br->layers[li].ffn = build_plan_ffn(*br, li);
        }
    }

    // D2 + G1c: Compile consolidated 5-plan zero-patch batched-slot MLA + zero-patch K6 bslot_sel512!
    if (!br->mme.bslot_mme_sets.empty() && n_layers > 0u) {
        br->bslot_variants.reserve(br->mme.bslot_mme_sets.size());
        for (const auto& ms : br->mme.bslot_mme_sets) {
            BslotPlanVariant v;
            v.B = ms.B;
            v.rows_per_slot = ms.rows_per_slot;
            for (uint32_t grp = 0u; grp < 5u; ++grp) {
                v.plans[grp] = build_plan_mla_bslot(*br, ms, grp);
            }
            if (br->mme.has_sel_mla && (ms.B * ms.rows_per_slot == R)) {
                v.plan_sel512 = build_plan_mla_bslot_sel512(*br, ms);
            }
            br->bslot_variants.push_back(std::move(v));
        }
    }

    br->plan_lm_head = build_plan_lm_head(*br);
    if (resident_.weights.mtp.size() >= Dsv41Topology::kNumMtpLayers &&
        resident_.weights.mtp[0].f8_main_proj.valid()) {
        br->plan_mtp_seed = build_plan_mtp_seed(*br);
    }

    if (compile_per_slot_k6) {
        br->plan_mla_win_only = build_plan_mla_slot(*br, /*has_comp=*/false, /*use_sel512=*/false);
        br->plan_mla_win_plus_comp = build_plan_mla_slot(*br, /*has_comp=*/true, /*use_sel512=*/false);
    }
    if (br->mme.has_sel_mla) {
        // Always compile per-pool gather for ALL buckets (including R=24/48/96 for multi-slot K6 + bslot_sel512!).
        for (uint32_t p = 0; p < 4u; ++p) {
            br->plan_idx_gather_kv[p] = build_plan_idx_gather(*br, p);
        }
    }
    if (br->mme.has_sel_mla && compile_per_slot_k6) {
        br->plan_mla_win_plus_sel512 = build_plan_mla_slot(*br, /*has_comp=*/true, /*use_sel512=*/true);

        // Compile multi-chunk 131K+ K6 indexer scoring + pooled 8-chunk chain + on-device L20 cand + block-8 emit
        // (used on per-slot buckets R <= 16; multi-slot R=24/48/96 dispatches scoring/L20/emit per slot bucket!)
        br->plan_idx_score_chunk = build_plan_idx_score(*br, /*fixed_pool=*/-1);
        for (uint32_t i = 0; i < BucketRuntime::kIdxScorePoolSize; ++i) {
            br->plan_idx_score_pool[i] = build_plan_idx_score(*br, /*fixed_pool=*/-1);
        }
        for (uint32_t p = 0; p < 4u; ++p) {
            if (compile_single_slot_fast) {
                br->plan_idx_score_ch0[p] = build_plan_idx_score(*br, static_cast<int32_t>(p));
            }
        }
        br->plan_idx_l20_build = build_plan_idx_l20_cand(*br, 0u);
        br->plan_idx_l20_apply = build_plan_idx_l20_cand(*br, 1u);
        std::vector<uint32_t> tier_ls;
        for (uint32_t cand : {32768u, 262144u, 524288u}) {
            if (cand < max_idx_L_) tier_ls.push_back(cand);
        }
        tier_ls.push_back(max_idx_L_);
        br->idx_emit_tiers.reserve(tier_ls.size());
        for (uint32_t tl : tier_ls) {
            IdxEmitTier tier;
            tier.max_L = tl;
            tier.last_topk_addr = idx_topk_hbm_.addr();
            tier.plan = build_plan_idx_emit(*br, tl);
            br->idx_emit_tiers.push_back(std::move(tier));
        }
    }

    return br;
}

std::unique_ptr<Dsv41FullEngine::MtpBucketRuntime> Dsv41FullEngine::compile_mtp_bucket(uint32_t R) {
    auto mbr = std::make_unique<MtpBucketRuntime>();
    mbr->R = R;
    mbr->sram = FullEngineSramLayout::build(rt_->sram_base(), rt_->sram_size(), R);
    mbr->mme = load_mme_bundle(R, /*require_mtp_draft=*/true);
    mbr->plan_embed = build_plan_embed(R, token_ids_hbm_.addr(), mtp_x_res_hbm_.addr(), mtp_pre_mix_hbm_.addr());
    mbr->plan_post_ffn = build_plan_post_ffn(R, mtp_x_res_hbm_.addr());
    const char* rmw_env = std::getenv("EP4_DIRECT_DECODE_RMW_MOE");
    const char* mtp_rmw_env = std::getenv("EP4_DIRECT_MTP_RMW_MOE");
    const bool skip_mtp_rgemv_ffn =
        (R >= 5u) &&
        (rmw_env == nullptr || *rmw_env == '\0' || std::strcmp(rmw_env, "0") != 0) &&
        (mtp_rmw_env == nullptr || *mtp_rmw_env == '\0' || std::strcmp(mtp_rmw_env, "0") != 0) &&
        (std::getenv("EP4_DIRECT_PREFILL_MOE_BF16_ACC") == nullptr ||
         std::strcmp(std::getenv("EP4_DIRECT_PREFILL_MOE_BF16_ACC"), "0") == 0) &&
        fs::is_directory(fs::path(desc_dir_) / "moe_w13_half_cap32") &&
        fs::is_directory(fs::path(desc_dir_) / "moe_w2_cap32");
    for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers; ++st) {
        mbr->attn_prep[st] = build_plan_mtp_attn_prep(*mbr, st);
        if (R == Dsv41Topology::kDsparkBlockSize) {
            mbr->attn_hg01[st] = build_plan_mtp_attn_hg_pair(*mbr, st, 0u, /*include_wob_post=*/false);
            mbr->attn_hg23[st] = build_plan_mtp_attn_hg_pair(*mbr, st, 2u, /*include_wob_post=*/true);
        } else {
            if (mbr->mme.has_mtp_bslot_mla) {
                mbr->bslot_gather[st] = build_plan_mtp_bslot_gather(*mbr, st);
            }
            for (uint32_t hg = 0; hg < 4u; ++hg) {
                mbr->attn_hg_q[st][hg] = build_plan_mtp_hg_q(*mbr, st, hg);
                if (mbr->mme.has_mtp_bslot_mla) {
                    mbr->bslot_mla[st][hg] = build_plan_mtp_bslot_mla(*mbr, st, hg);
                }
                mbr->attn_hg_o[st][hg] = build_plan_mtp_hg_o(*mbr, st, hg, /*include_wob_post=*/(hg == 3u));
            }
        }
        if (!skip_mtp_rgemv_ffn) {
            mbr->ffn[st] = build_plan_mtp_ffn(*mbr, st);
        }
    }
    mbr->plan_draft_head = build_plan_mtp_draft_head(*mbr);
    return mbr;
}

// =============================================================================
// Runtime Execution: Engram, 40L Backbone, TP4 Sampling, 3-MTP DSpark, Prefill, Decode
// =============================================================================

uint32_t Dsv41FullEngine::select_bucket(uint32_t n_rows) const {
    for (uint32_t R : available_buckets_) {
        if (R >= n_rows) return R;
    }
    throw std::runtime_error("Dsv41FullEngine: requested n_rows=" + std::to_string(n_rows) +
                             " exceeds largest compiled bucket=" + std::to_string(available_buckets_.back()));
}

uint32_t Dsv41FullEngine::select_mtp_bucket(uint32_t n_rows) const {
    for (uint32_t R : available_mtp_buckets_) {
        if (R >= n_rows) return R;
    }
    return 0;
}

void Dsv41FullEngine::validate_slot_id(int32_t slot_id) const {
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= max_batch_) {
        throw std::out_of_range("Dsv41FullEngine: slot_id " + std::to_string(slot_id) +
                                " out of range [0, " + std::to_string(max_batch_) + ")");
    }
}

void Dsv41FullEngine::run_engram_layer(BucketRuntime& br,
                                       uint32_t layer_id,
                                       const std::vector<BatchRowSpec>& rows,
                                       const DsparkTreePlan* tree_plan,
                                       bool defer_run) {
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t R = br.R;
    const uint32_t hidx = Dsv41Topology::engram_hash_idx(layer_id);
    const size_t packed_bytes = size_t(R) * EngramDims::kHashCols * EngramDims::kPackedRowBytes;

    if (eng_dec_worker_ && eng_dec_worker_->active) {
        {
            std::unique_lock<std::mutex> lk(eng_dec_worker_->mu);
            eng_dec_worker_->cv.wait(lk, [&]() { return eng_dec_worker_->ready[hidx]; });
        }
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {eng_dec_worker_->packed_host[hidx].data(), engram_packed_hbm_.addr(), packed_bytes},
            {eng_dec_worker_->tok_mask_host.data(), engram_tok_mask_hbm_.addr(), size_t(R) * sizeof(int32_t)},
        }};
        rt_->upload_pinned_batch_sync(ups);
    } else {
        std::vector<int64_t> row_ids(size_t(R) * EngramDims::kHashCols, -1);
        std::vector<int32_t> tok_mask(R, 0);
        const bool is_tb = (tree_plan != nullptr && tree_plan->is_branched && R == DsparkTreePlan::kMaxRows);

        if (engram_hasher_.initialized()) {
            std::array<int64_t, EngramDims::kHashCols> h24{};
            for (uint32_t r = 0; r < R; ++r) {
                if (!rows[r].is_real) continue;
                tok_mask[r] = 1;
                const auto& hist = slots_[static_cast<size_t>(rows[r].slot_id)].engram_history;
                if (is_tb && r >= 4u) {
                    const int32_t p = rows[r].pos;
                    const int32_t p0 = rows[0].pos;
                    std::array<int32_t, EngramDims::kMaxNgram> win4{};
                    for (uint32_t sh = 0u; sh < EngramDims::kMaxNgram; ++sh) {
                        const int32_t idx = p - static_cast<int32_t>(sh);
                        int32_t tok_c = EngramDims::kDeadToken;
                        if (idx == p0 + 1) {
                            tok_c = engram_hasher_.compress_token(rows[4].token_id);
                        } else if (idx == p0 + 2) {
                            tok_c = engram_hasher_.compress_token(rows[5].token_id);
                        } else if (idx >= 0 && static_cast<size_t>(idx) < hist.size()) {
                            tok_c = hist[static_cast<size_t>(idx)];
                        }
                        win4[EngramDims::kMaxNgram - 1u - sh] = tok_c;
                    }
                    engram_hasher_.hash_position(hidx, win4, static_cast<int32_t>(EngramDims::kMaxNgram - 1u), h24);
                } else {
                    engram_hasher_.hash_position(hidx, hist, rows[r].pos, h24);
                }
                std::memcpy(row_ids.data() + size_t(r) * EngramDims::kHashCols, h24.data(), h24.size() * sizeof(int64_t));
            }
        }

        std::vector<uint8_t> packed(packed_bytes, 0u);
        engram_store_.gather_packed(hidx, row_ids, packed.data());

        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {packed.data(), engram_packed_hbm_.addr(), packed.size()},
            {tok_mask.data(), engram_tok_mask_hbm_.addr(), tok_mask.size() * sizeof(int32_t)},
        }};
        rt_->upload_batch_sync(ups);
    }
    if (!defer_run) {
        (void)br.plan_engram[hidx]->run();
    }
    if (in_decode_profile_) {
        profile_.engram_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}

void Dsv41FullEngine::run_backbone_forward(const std::vector<BatchRowSpec>& rows_in,
                                           bool compute_logits,
                                           bool seed_mtp,
                                           const std::vector<SamplingOptions>& row_sampling,
                                           std::vector<int32_t>& out_tokens,
                                           const uint16_t** out_ag_logits_ptr,
                                           std::vector<float>* out_row_max,
                                           const DsparkTreePlan* tree_plan) {
    auto add_prof = [&](double& dst, const std::chrono::steady_clock::time_point& t_start) {
        if (in_decode_profile_) {
            dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        }
    };

    const uint32_t n_real = static_cast<uint32_t>(rows_in.size());
    const uint32_t R = select_bucket(n_real);
    BucketRuntime& br = *buckets_.at(R);

    // Pad rows to bucket size R cleanly (padding rows use slot_id=-1 -> skip all KV scatter & shut Engram gate!)
    std::vector<BatchRowSpec> rows = rows_in;
    rows.resize(R);
    int32_t primary_slot = rows_in.empty() ? 0 : rows_in[0].slot_id;
    int32_t max_real_pos = 0;
    bool single_slot = true;
    for (uint32_t r = 0; r < n_real; ++r) {
        if (rows[r].slot_id != primary_slot) single_slot = false;
        max_real_pos = std::max(max_real_pos, rows[r].pos);
    }

    const bool tree_mode =
        (tree_plan != nullptr && tree_plan->is_branched && single_slot && n_real == DsparkTreePlan::kMaxRows &&
         R == DsparkTreePlan::kMaxRows && !enable_kv_offload_ &&
         rows[0].pos >= 0 && uint32_t(rows[0].pos + 7) <= Dsv41Topology::kCompTileW);

    // Update Engram compressed history for all real tokens before Layer 1, then kick async background gather!
    if (engram_hasher_.initialized()) {
        const uint32_t hist_rows = tree_mode ? 4u : n_real;
        for (uint32_t r = 0; r < hist_rows; ++r) {
            auto& hist = slots_[static_cast<size_t>(rows[r].slot_id)].engram_history;
            const size_t p = static_cast<size_t>(std::max<int32_t>(0, rows[r].pos));
            if (hist.size() <= p) hist.resize(p + 1, EngramDims::kDeadToken);
            hist[p] = engram_hasher_.compress_token(rows[r].token_id);
        }
        if (eng_dec_worker_) {
            {
                std::lock_guard<std::mutex> lk(eng_dec_worker_->mu);
                eng_dec_worker_->req_R = R;
                eng_dec_worker_->req_rows = rows;
                eng_dec_worker_->req_tree_branch = tree_mode;
                eng_dec_worker_->req_tree_pos0 = tree_mode ? rows[0].pos : 0;
                eng_dec_worker_->req_tree_b_comp = {
                    tree_mode ? engram_hasher_.compress_token(rows[4].token_id) : EngramDims::kDeadToken,
                    tree_mode ? engram_hasher_.compress_token(rows[5].token_id) : EngramDims::kDeadToken,
                };
                eng_dec_worker_->ready = {false, false};
                eng_dec_worker_->active = true;
                eng_dec_worker_->pending = true;
            }
            eng_dec_worker_->cv.notify_one();
        }
    }

    // Collect contiguous per-slot groups & detect zero-patch Batched-Slot MLA eligibility!
    struct SlotSpan {
        int32_t slot_id = 0;
        uint32_t row_beg = 0;
        uint32_t row_cnt = 0;
        int32_t max_pos = 0;
    };
    std::vector<SlotSpan> slot_spans;
    for (uint32_t r = 0; r < n_real;) {
        uint32_t j = r + 1;
        int32_t mp = rows[r].pos;
        while (j < n_real && rows[j].slot_id == rows[r].slot_id) {
            mp = std::max(mp, rows[j].pos);
            ++j;
        }
        slot_spans.push_back({rows[r].slot_id, r, j - r, mp});
        r = j;
    }
    const BslotPlanVariant* bslot_var = nullptr;
    if (!single_slot && !slot_spans.empty() && !br.bslot_variants.empty()) {
        const uint32_t rps = slot_spans[0].row_cnt;
        bool uniform_rps = (rps == 1u || rps == 6u);
        for (const auto& sp : slot_spans) {
            if (sp.row_cnt != rps) {
                uniform_rps = false;
                break;
            }
        }
        if (uniform_rps) {
            for (const auto& v : br.bslot_variants) {
                if (v.rows_per_slot == rps && v.B >= slot_spans.size()) {
                    if (!bslot_var || v.B < bslot_var->B) {
                        bslot_var = &v;
                    }
                }
            }
        }
    }
    const bool can_bslot = (bslot_var != nullptr);
    std::array<int32_t, 32> bslot_win_ids{};
    std::array<int32_t, 32> bslot_unit_ids{};
    std::array<int32_t, 2> bslot_lid_init = {0, static_cast<int32_t>(max_batch_)};
    if (can_bslot) {
        const uint32_t Bb = bslot_var->B;
        for (uint32_t b = 0; b < Bb; ++b) {
            const int32_t sid = (b < slot_spans.size()) ? slot_spans[b].slot_id : slot_spans[0].slot_id;
            bslot_win_ids[b] = sid;
            bslot_unit_ids[b] = static_cast<int32_t>(slot_comp_unit_base_[static_cast<size_t>(sid)]);
        }
    }

    // Populate step metadata vectors and upload ALL in ONE batched PDMA sync!
    std::vector<int32_t> tok_ids(R, 0);
    std::vector<int32_t> rope_pos(R, 0);
    std::vector<int32_t> kv_slots(2u * R, -1);
    std::vector<int32_t> comp_gpos_r2(R, 0);
    std::vector<int32_t> comp_slots_r2(2u * R, -1);
    std::vector<int32_t> comp_slots_r1(2u * R, -1);
    std::vector<int32_t> comp_lat_slots_r2(2u * R, -1);
    std::vector<int32_t> comp_lat_slots_r1(2u * R, -1);
    std::vector<int32_t> comp_pos_slot(2u * R, -1);
    const int32_t primary_u = static_cast<int32_t>(slot_unit_base_[static_cast<size_t>(primary_slot)]);
    const int32_t primary_cu = static_cast<int32_t>(slot_comp_unit_base_[static_cast<size_t>(primary_slot)]);
    std::vector<int32_t> row_batch(R, primary_cu);
    std::vector<uint16_t> win_mask(size_t(R) * Dsv41Topology::kWindowBufCap, kBf16NegInf);
    std::vector<uint16_t> comp_mask_r2(size_t(R) * Dsv41Topology::kCompTileW, kBf16NegInf);
    std::vector<uint16_t> comp_mask_r1(size_t(R) * Dsv41Topology::kCompTileW, kBf16NegInf);

    const uint32_t u_rows_r2 = unit_rows_per_pool_[0];
    const uint32_t u_rows_r1 = unit_rows_per_pool_[3];
    for (uint32_t r = 0; r < R; ++r) {
        if (rows[r].is_real) {
            const int32_t pos = rows[r].pos;
            const int32_t sid = rows[r].slot_id;
            const uint32_t u_base = slot_unit_base_[static_cast<size_t>(sid)];
            const uint32_t cu_base = slot_comp_unit_base_[static_cast<size_t>(sid)];
            const uint32_t g2 = static_cast<uint32_t>(pos / 2);
            const uint32_t g1 = static_cast<uint32_t>(pos);
            tok_ids[r] = rows[r].token_id;
            rope_pos[r] = pos;
            comp_pos_slot[2u * r + 0u] = pos;
            comp_pos_slot[2u * r + 1u] = sid;
            row_batch[r] = static_cast<int32_t>(cu_base);
            if (tree_mode && r >= 4u) {
                const int32_t pos0 = rows[0].pos;
                const uint32_t g2_scratch = static_cast<uint32_t>((pos0 + 3) / 2 + 1);
                const uint32_t g1_scratch = static_cast<uint32_t>(pos0) + r;
                kv_slots[2u * r + 0u] = static_cast<int32_t>(Dsv41Topology::kWindowRingDepth + (r - 4u));
                kv_slots[2u * r + 1u] = sid;
                comp_gpos_r2[r] = (r == 4u) ? pos0 : (pos0 + 1);
                comp_slots_r2[2u * r + 0u] = static_cast<int32_t>(g2_scratch % u_rows_r2);
                comp_slots_r2[2u * r + 1u] = static_cast<int32_t>(u_base + (g2_scratch / u_rows_r2));
                comp_slots_r1[2u * r + 0u] = static_cast<int32_t>(g1_scratch % u_rows_r1);
                comp_slots_r1[2u * r + 1u] = static_cast<int32_t>(u_base + (g1_scratch / u_rows_r1));
                comp_lat_slots_r2[2u * r + 0u] = comp_slots_r2[2u * r + 0u];
                comp_lat_slots_r2[2u * r + 1u] = static_cast<int32_t>(cu_base + (g2_scratch / u_rows_r2));
                comp_lat_slots_r1[2u * r + 0u] = comp_slots_r1[2u * r + 0u];
                comp_lat_slots_r1[2u * r + 1u] = static_cast<int32_t>(cu_base + (g1_scratch / u_rows_r1));

                uint16_t* wm = win_mask.data() + size_t(r) * Dsv41Topology::kWindowBufCap;
                std::fill_n(wm, Dsv41Topology::kWindowBufCap, kBf16NegInf);
                const int32_t lo = std::max<int32_t>(0, pos - static_cast<int32_t>(Dsv41Topology::kSlidingWindow) + 1);
                for (int32_t k = lo; k <= pos0; ++k) {
                    wm[static_cast<uint32_t>(k) % Dsv41Topology::kWindowRingDepth] = kBf16Zero;
                }
                wm[Dsv41Topology::kWindowRingDepth + 0u] = kBf16Zero;
                if (r == 5u) wm[Dsv41Topology::kWindowRingDepth + 1u] = kBf16Zero;

                uint16_t* cm2 = comp_mask_r2.data() + size_t(r) * Dsv41Topology::kCompTileW;
                std::fill_n(cm2, Dsv41Topology::kCompTileW, kBf16NegInf);
                const uint32_t base_cl2 = static_cast<uint32_t>(pos0 + 1) / 2u;
                for (uint32_t c = 0u; c < base_cl2; ++c) cm2[c] = kBf16Zero;
                if (r == 5u || ((pos0 + 1) & 1) != 0) {
                    cm2[g2_scratch] = kBf16Zero;
                }

                uint16_t* cm1 = comp_mask_r1.data() + size_t(r) * Dsv41Topology::kCompTileW;
                std::fill_n(cm1, Dsv41Topology::kCompTileW, kBf16NegInf);
                for (uint32_t c = 0u; c <= static_cast<uint32_t>(pos0); ++c) cm1[c] = kBf16Zero;
                cm1[static_cast<uint32_t>(pos0) + 4u] = kBf16Zero;
                if (r == 5u) cm1[static_cast<uint32_t>(pos0) + 5u] = kBf16Zero;
            } else {
                kv_slots[2u * r + 0u] = static_cast<int32_t>(uint32_t(pos) % Dsv41Topology::kWindowRingDepth);
                kv_slots[2u * r + 1u] = sid;
                comp_gpos_r2[r] = std::max<int32_t>(0, pos - 1);
                comp_slots_r2[2u * r + 0u] = static_cast<int32_t>(g2 % u_rows_r2);
                comp_slots_r2[2u * r + 1u] = static_cast<int32_t>(u_base + (g2 / u_rows_r2));
                comp_slots_r1[2u * r + 0u] = static_cast<int32_t>(g1 % u_rows_r1);
                comp_slots_r1[2u * r + 1u] = static_cast<int32_t>(u_base + (g1 / u_rows_r1));
                comp_lat_slots_r2[2u * r + 0u] = static_cast<int32_t>(g2 % u_rows_r2);
                comp_lat_slots_r2[2u * r + 1u] = static_cast<int32_t>(cu_base);
                comp_lat_slots_r1[2u * r + 0u] = static_cast<int32_t>(g1 % u_rows_r1);
                comp_lat_slots_r1[2u * r + 1u] = static_cast<int32_t>(cu_base);
                fill_window_mask_row(pos, true, win_mask.data() + size_t(r) * Dsv41Topology::kWindowBufCap);
                fill_comp_mask_row(pos, true, 2u, comp_mask_r2.data() + size_t(r) * Dsv41Topology::kCompTileW);
                fill_comp_mask_row(pos, true, 1u, comp_mask_r1.data() + size_t(r) * Dsv41Topology::kCompTileW);
            }
        } else {
            // Safe padding positions strictly ahead of real positions so kv_compress_r2 never clobbers real slots!
            const int32_t pad_pos = max_real_pos + 1 + static_cast<int32_t>(r - n_real);
            tok_ids[r] = 0;
            rope_pos[r] = std::min<int32_t>(pad_pos, static_cast<int32_t>(max_rope_seq_ - 1u));
            kv_slots[2u * r + 0u] = -1;
            kv_slots[2u * r + 1u] = primary_slot;
            comp_gpos_r2[r] = 0;
            comp_slots_r2[2u * r + 0u] = -1;
            comp_slots_r2[2u * r + 1u] = primary_u;
            comp_slots_r1[2u * r + 0u] = -1;
            comp_slots_r1[2u * r + 1u] = primary_u;
            comp_lat_slots_r2[2u * r + 0u] = -1;
            comp_lat_slots_r2[2u * r + 1u] = primary_cu;
            comp_lat_slots_r1[2u * r + 0u] = -1;
            comp_lat_slots_r1[2u * r + 1u] = primary_cu;
            comp_pos_slot[2u * r + 0u] = -1;
            comp_pos_slot[2u * r + 1u] = -1;
            row_batch[r] = primary_cu;
            fill_window_mask_row(-1, false, win_mask.data() + size_t(r) * Dsv41Topology::kWindowBufCap);
            fill_comp_mask_row(-1, false, 2u, comp_mask_r2.data() + size_t(r) * Dsv41Topology::kCompTileW);
            fill_comp_mask_row(-1, false, 1u, comp_mask_r1.data() + size_t(r) * Dsv41Topology::kCompTileW);
        }
    }

    const std::array<int32_t, 2> hc_lid_init = {0, static_cast<int32_t>(br.layers.size())};
    std::vector<DirectRuntime::UploadSpan> meta_ups = {
        {tok_ids.data(), token_ids_hbm_.addr(), tok_ids.size() * sizeof(int32_t)},
        {rope_pos.data(), rope_pos_hbm_.addr(), rope_pos.size() * sizeof(int32_t)},
        {kv_slots.data(), kv_slots_hbm_.addr(), kv_slots.size() * sizeof(int32_t)},
        {comp_gpos_r2.data(), comp_gpos_r2_hbm_.addr(), comp_gpos_r2.size() * sizeof(int32_t)},
        {comp_slots_r2.data(), comp_slots_r2_hbm_.addr(), comp_slots_r2.size() * sizeof(int32_t)},
        {comp_slots_r1.data(), comp_slots_r1_hbm_.addr(), comp_slots_r1.size() * sizeof(int32_t)},
        {comp_pos_slot.data(), comp_pos_slot_hbm_.addr(), comp_pos_slot.size() * sizeof(int32_t)},
        {row_batch.data(), row_batch_idx_hbm_.addr(), row_batch.size() * sizeof(int32_t)},
        {win_mask.data(), win_mask_hbm_.addr(), win_mask.size() * sizeof(uint16_t)},
        {comp_mask_r2.data(), comp_mask_r2_hbm_.addr(), comp_mask_r2.size() * sizeof(uint16_t)},
        {comp_mask_r1.data(), comp_mask_r1_hbm_.addr(), comp_mask_r1.size() * sizeof(uint16_t)},
        {hc_lid_init.data(), hc_attn_lid_hbm_.addr(), sizeof(hc_lid_init)},
        {hc_lid_init.data(), hc_ffn_lid_hbm_.addr(), sizeof(hc_lid_init)},
    };
    if (enable_kv_offload_) {
        meta_ups.push_back({comp_lat_slots_r2.data(), comp_lat_slots_r2_hbm_.addr(), comp_lat_slots_r2.size() * sizeof(int32_t)});
        meta_ups.push_back({comp_lat_slots_r1.data(), comp_lat_slots_r1_hbm_.addr(), comp_lat_slots_r1.size() * sizeof(int32_t)});
    }
    if (can_bslot) {
        meta_ups.push_back({bslot_win_ids.data(), bslot_win_ids_hbm_.addr(), size_t(bslot_var->B) * sizeof(int32_t)});
        meta_ups.push_back({bslot_unit_ids.data(), bslot_unit_ids_hbm_.addr(), size_t(bslot_var->B) * sizeof(int32_t)});
        meta_ups.push_back({bslot_lid_init.data(), bslot_layer_id_hbm_.addr(), sizeof(bslot_lid_init)});
    }
    rt_->upload_batch_sync(meta_ups);

    // Step 1 & 2: Chained Embed + 40 Backbone Layers (L0..L39)
    const uint32_t n_layers = static_cast<uint32_t>(br.layers.size());
    std::vector<std::vector<uint8_t>> l20_cand_masks;  // CPU fallback masks only when clen > 262144
    uint32_t l20_cand_width = 0;
    bool l20_cand_on_device = false;
    bool uploaded_vlen_r2 = false;
    bool uploaded_vlen_r1 = false;

    // Cache ALL single-slot addresses (attn_fast + comp_r2_single + mla_sel512 + idx_score_ch0) across steps
    // -> ZERO flush_patches syncs in steady-state single-slot decode (both short-context AND long-context K6)!
    const bool has_fast_single = (!br.layers.empty() && br.layers[0].attn_fast != nullptr);
    if (single_slot && has_fast_single && primary_slot != br.last_fast_slot) {
        std::vector<DirectPlan*> to_flush;
        to_flush.reserve(n_layers * 2u + 8u);
        for (uint32_t li = 0; li < n_layers; ++li) {
            const uint64_t win_a = backbone_win_slot_addr(li, primary_slot);
            DirectPlan& pa = *br.layers[li].attn_fast;
            pa.patch_addr(TAG_WIN_KV, win_a);
            const int pool = Dsv41Topology::kv_pool_index(li);
            const uint32_t ratio = Dsv41Topology::compress_ratio(li);
            if (pool >= 0) {
                pa.patch_addr(TAG_COMP_KV, comp_kv_slot_addr(static_cast<uint32_t>(pool), primary_slot));
                if (Dsv41Topology::is_kv_source(li) && ratio == 2) {
                    const uint64_t kv_st = comp_kv_state_slot_addr(static_cast<uint32_t>(pool), primary_slot);
                    const uint64_t sc_st = comp_score_state_slot_addr(static_cast<uint32_t>(pool), primary_slot);
                    pa.patch_addr(TAG_COMP_KV_STATE, kv_st);
                    pa.patch_addr(TAG_COMP_SC_STATE, sc_st);
                    if (br.layers[li].comp_r2_single) {
                        br.layers[li].comp_r2_single->patch_addr(TAG_COMP_KV_STATE, kv_st);
                        br.layers[li].comp_r2_single->patch_addr(TAG_COMP_SC_STATE, sc_st);
                        to_flush.push_back(br.layers[li].comp_r2_single.get());
                    }
                }
            }
            to_flush.push_back(&pa);
            if (br.layers[li].mla_sel512) {
                br.layers[li].mla_sel512->patch_addr(TAG_WIN_KV, win_a);
                to_flush.push_back(br.layers[li].mla_sel512.get());
            }
        }
        for (uint32_t p = 0; p < 4u; ++p) {
            if (br.plan_idx_score_ch0[p]) {
                br.plan_idx_score_ch0[p]->patch_addr(TAG_IDX_K_CHUNK, idx_k_slot_addr(p, primary_slot));
                to_flush.push_back(br.plan_idx_score_ch0[p].get());
            }
        }
        rt_->flush_patches(to_flush);
        br.last_fast_slot = primary_slot;
    }

    auto ensure_single_slot_k6_vlen = [&](uint32_t ratio, uint32_t max_clen) {
        bool& done = (ratio == 2u) ? uploaded_vlen_r2 : uploaded_vlen_r1;
        if (done) return;
        const uint32_t n_chunks = (max_clen + Dsv41Topology::kIdxChunkL - 1u) / Dsv41Topology::kIdxChunkL;
        if (n_chunks > max_idx_chunks_) {
            throw std::runtime_error("run_backbone_forward: compressed len " + std::to_string(max_clen) +
                                     " exceeds allocated max_idx_L=" + std::to_string(max_idx_L_));
        }
        std::vector<int32_t> ch_vlens(size_t(n_chunks) * R, 0);
        std::vector<int32_t> tot_vlens(R, 0);
        for (uint32_t r = 0; r < n_real; ++r) {
            const uint32_t cl = uint32_t(rows[r].pos + 1) / ratio;
            tot_vlens[r] = static_cast<int32_t>(cl);
            for (uint32_t ch = 0; ch < n_chunks; ++ch) {
                const uint32_t base_c = ch * Dsv41Topology::kIdxChunkL;
                const uint32_t cv = (cl > base_c)
                                        ? std::min<uint32_t>(cl - base_c, Dsv41Topology::kIdxChunkL)
                                        : 0u;
                ch_vlens[size_t(ch) * R + r] = static_cast<int32_t>(cv);
            }
        }
        const std::array<DirectRuntime::UploadSpan, 2> ups = {{
            {ch_vlens.data(), idx_chunk_vlen_hbm_.addr(), ch_vlens.size() * sizeof(int32_t)},
            {tot_vlens.data(), idx_valid_len_hbm_.addr(), tot_vlens.size() * sizeof(int32_t)},
        }};
        rt_->upload_batch_sync(ups);
        done = true;
    };

    // Defer non-HCCL prefix plans (`plan_embed` before L0, `post_ffn[l-1]` + `plan_engram` before L1/L14)
    // so consecutive plans fuse into ONE hardware run_chain with ZERO extra GPU drains!
    DirectPlan* pending_pre = br.plan_embed.get();
    DirectPlan* pending_engram = nullptr;
    auto push_pending = [&](std::vector<DirectPlan*>& dst) {
        if (pending_pre) {
            dst.push_back(pending_pre);
            pending_pre = nullptr;
        }
        if (pending_engram) {
            dst.push_back(pending_engram);
            pending_engram = nullptr;
        }
    };

    // Smart Hybrid Selection:
    //   - R >= 48: always Hybrid decode_rmw (`ffn` freed -> saves ~12 MiB hbm_shared!)
    //   - R == 16: native RGEMV `ffn` for `n_real < rmw_min_nreal` (C=8 NS stays fast!), Hybrid decode_rmw for `n_real >= rmw_min_nreal` (C=16 NS!)
    static const uint32_t rmw_min_nreal = []() -> uint32_t {
        if (const char* e = std::getenv("EP4_DIRECT_DECODE_RMW_MIN_NREAL"); e && *e) {
            return static_cast<uint32_t>(std::max(1, std::atoi(e)));
        }
        return 14u;
    }();
    const bool use_rmw_this_step =
        (n_layers > 0u && br.layers[0].ffn_prep_rmw != nullptr &&
         (br.layers.back().ffn == nullptr || (br.R == 6u && n_real >= 2u) || n_real >= rmw_min_nreal));

    // RMW-Aux: Kick L0 bank-0 async ECB patch staging once before the loop; `run_decode_rmw_moe_layer`
    // drives double-buffered `kick(li+1)` & `submit(li+1)` for L1..L39 overlapped 100% with GPU MoE + HCCL #2!
    if (use_rmw_this_step) {
        const char* ke = std::getenv("EP4_DIRECT_HYBRID_KCUT");
        const bool need_rg_p = (ke && *ke && std::atoi(ke) > 0);
        const uint32_t pmode = need_rg_p ? 3u : ((br.R <= 8u) ? 1u : ((br.R <= 24u) ? 2u : 0u));
        kick_decode_rmw_patch_async((pmode << 28) | 0u);
    }

    for (uint32_t li = 0; li < n_layers; ++li) {

        // Optional Engram (L1, L14) BEFORE Attention: pinned H2D upload + chain {plan_post_ffn, plan_engram[hidx]}
        // straight into L1/L14 Attention (0 extra GPU drains!)
        if (Dsv41Topology::is_engram_layer(li)) {
            run_engram_layer(br, li, rows, tree_mode ? tree_plan : nullptr, /*defer_run=*/true);
            pending_engram = br.plan_engram[Dsv41Topology::engram_hash_idx(li)].get();
        }

        const uint32_t ratio = Dsv41Topology::compress_ratio(li);
        const int pool = Dsv41Topology::kv_pool_index(li);
        const uint32_t max_clen = (ratio > 0) ? (uint32_t(max_real_pos + 1) / ratio) : 0u;
        const bool need_k6_sparse = (ratio > 0 && max_clen > Dsv41Topology::kCompTileW);

        {
            const auto t_attn = std::chrono::steady_clock::now();
            const bool offload_use_ram_gather =
                (enable_kv_offload_ && kv_offload_mgr_ && pool >= 0 &&
                 max_clen > unit_rows_per_pool_[static_cast<uint32_t>(pool)]);
            if (single_slot && has_fast_single && !need_k6_sparse) {
                // ---- ULTRA-FAST FUSED SINGLE-SLOT PATH (chained with embed / prev post_ffn / engram!) ----
                DirectPlan& pa = *br.layers[li].attn_fast;
                if (pending_pre || pending_engram) {
                    std::vector<DirectPlan*> chain;
                    chain.reserve(3);
                    push_pending(chain);
                    chain.push_back(&pa);
                    (void)rt_->run_chain(chain);
                } else {
                    (void)pa.run();
                }
                if (enable_kv_offload_ && Dsv41Topology::is_kv_source(li) && pool >= 0) {
                    sync_offload_comp_kv_rows(static_cast<uint32_t>(pool), rows, n_real, ratio);
                }
            } else if (can_bslot && !need_k6_sparse) {
                // ---- BATCHED-SLOT: ZERO-PATCH BATCHED PER-SLOT SRAM-OVERLAPPED MLA (ONE run_chain!) ----
                const bool need_r2_multi =
                    (pool >= 0 && Dsv41Topology::is_kv_source(li) && ratio == 2u &&
                     br.layers[li].comp_r2_multi != nullptr);
                std::vector<DirectPlan*> bslot_chain;
                bslot_chain.reserve(6);
                push_pending(bslot_chain);
                bslot_chain.push_back(br.layers[li].attn_pre.get());
                if (need_r2_multi) bslot_chain.push_back(br.layers[li].comp_r2_multi.get());
                const uint32_t bslot_grp = (pool < 0) ? 0u : static_cast<uint32_t>(pool + 1);
                bslot_chain.push_back(bslot_var->plans[bslot_grp].get());
                bslot_chain.push_back(br.layers[li].attn_post.get());
                (void)rt_->run_chain(bslot_chain);
                if (enable_kv_offload_ && Dsv41Topology::is_kv_source(li) && pool >= 0) {
                    sync_offload_comp_kv_rows(static_cast<uint32_t>(pool), rows, n_real, ratio);
                }
            } else if (single_slot && need_k6_sparse && pool >= 0 && br.layers[li].mla_sel512 &&
                       br.plan_idx_score_chunk && br.plan_idx_score_ch0[pool] && br.plan_idx_gather_kv[pool]) {
                // ---- FAST CHAINED SINGLE-SLOT LONG-CONTEXT K6 DECODE PATH (up to 1M on-device!) ----
                const uint32_t pool_u = static_cast<uint32_t>(pool);
                const bool is_idx_src = Dsv41Topology::is_index_source(li);
                const bool need_r2_single =
                    (Dsv41Topology::is_kv_source(li) && ratio == 2u && br.layers[li].comp_r2_single != nullptr);

                if (!is_idx_src) {
                    // 30/38 K6 layers: sel_kv_hbm_ & sel_mask_hbm_ are UNCHANGED since pool's last index source!
                    // Run entire layer in ONE single 0-flush hardware run_chain!
                    std::vector<DirectPlan*> chain;
                    chain.reserve(6);
                    push_pending(chain);
                    chain.push_back(br.layers[li].attn_pre.get());
                    chain.push_back(br.layers[li].mla_sel512.get());
                    chain.push_back(br.plan_o_group_quant.get());
                    chain.push_back(br.layers[li].attn_post.get());
                    (void)rt_->run_chain(chain);
                } else {
                    // 8/38 K6 index-source layers (L2, L8, L14, L20, L24, L28, L32, L36):
                    ensure_single_slot_k6_vlen(ratio, max_clen);
                    const uint32_t n_chunks =
                        (max_clen + Dsv41Topology::kIdxChunkL - 1u) / Dsv41Topology::kIdxChunkL;
                    const uint32_t width = n_chunks * Dsv41Topology::kIdxChunkL;
                    DirectPlan* emit_plan = select_idx_emit_plan(br, width, idx_topk_hbm_.addr());
                    const bool need_l20_cand =
                        (li == Dsv41Topology::kCandSourceLayer &&
                         max_clen > Dsv41Topology::kCandTopkBlocks * Dsv41Topology::kCandBlockSize);
                    const bool dev_l20_build =
                        (need_l20_cand && max_clen <= 1048576u && br.plan_idx_l20_build != nullptr);
                    const bool cpu_l20_build = (need_l20_cand && !dev_l20_build);
                    const bool dev_l20_apply =
                        (li > Dsv41Topology::kCandSourceLayer && l20_cand_on_device && max_clen <= 1048576u &&
                         br.plan_idx_l20_apply != nullptr);
                    const bool cpu_l20_apply =
                        (li > Dsv41Topology::kCandSourceLayer && !dev_l20_apply && !l20_cand_masks.empty());
                    DirectPlan* dev_l20_plan = nullptr;
                    if (dev_l20_build) {
                        br.plan_idx_l20_build->patch_addr(TAG_IDX_CAND_BITS, idx_l20_cand_bits_hbm_.addr());
                        br.plan_idx_l20_build->patch_addr(TAG_IDX_CAND_HDR, idx_l20_cand_hdr_hbm_.addr());
                        dev_l20_plan = br.plan_idx_l20_build.get();
                        l20_cand_on_device = true;
                    } else if (dev_l20_apply) {
                        br.plan_idx_l20_apply->patch_addr(TAG_IDX_CAND_BITS, idx_l20_cand_bits_hbm_.addr());
                        br.plan_idx_l20_apply->patch_addr(TAG_IDX_CAND_HDR, idx_l20_cand_hdr_hbm_.addr());
                        dev_l20_plan = br.plan_idx_l20_apply.get();
                    }

                    if (n_chunks == 1u && !need_l20_cand && !dev_l20_apply && !cpu_l20_apply && !offload_use_ram_gather) {
                        // Single-chunk K6 (L <= 8K on ratio-2, L <= 4K on ratio-1):
                        // ENTIRE index-source layer in ONE single 0-flush hardware run_chain!
                        std::vector<DirectPlan*> chain;
                        chain.reserve(9);
                        push_pending(chain);
                        chain.push_back(br.layers[li].attn_pre.get());
                        if (need_r2_single) chain.push_back(br.layers[li].comp_r2_single.get());
                        chain.push_back(br.plan_idx_score_ch0[pool_u].get());
                        chain.push_back(emit_plan);
                        chain.push_back(br.plan_idx_gather_kv[pool_u].get());
                        chain.push_back(br.layers[li].mla_sel512.get());
                        chain.push_back(br.plan_o_group_quant.get());
                        chain.push_back(br.layers[li].attn_post.get());
                        (void)rt_->run_chain(chain);
                        if (enable_kv_offload_ && Dsv41Topology::is_kv_source(li)) {
                            sync_offload_comp_kv_rows(pool_u, rows, n_real, ratio);
                        }
                    } else {
                        // Multi-chunk 131K..1M K6: batch ch 1..n_chunks-1 via plan_idx_score_pool (up to 8/chain!)
                        static const bool k6_prof = (std::getenv("EP4_DIRECT_K6_PROF") != nullptr);
                        const uint64_t idx_k_base = idx_k_slot_addr(pool_u, primary_slot);
                        auto patch_score_chunk = [&](DirectPlan& p, uint32_t ch) {
                            p.patch_addr(TAG_IDX_Q, idx_q_hbm_.addr());
                            p.patch_addr(TAG_IDX_W, idx_w_hbm_.addr());
                            p.patch_addr(
                                TAG_IDX_K_CHUNK,
                                idx_k_base + uint64_t(ch) * Dsv41Topology::kIdxChunkL * Dsv41Topology::kIdxHeadDim * 2ull);
                            p.patch_addr(
                                TAG_IDX_VLEN,
                                idx_chunk_vlen_hbm_.addr() + uint64_t(ch) * R * sizeof(int32_t));
                            p.patch_addr(
                                TAG_IDX_SCORES_OUT,
                                idx_scores_hbm_.addr() + uint64_t(ch) * Dsv41Topology::kIdxChunkL * 2ull);
                        };

                        if (!k6_prof && !cpu_l20_build && !cpu_l20_apply && !offload_use_ram_gather &&
                            (n_chunks - 1u) <= BucketRuntime::kIdxScorePoolSize) {
                            // Up to 36K ratio-1 / 72K ratio-2 with 100% on-device L20 cand: ENTIRE layer in ONE run_chain!
                            std::vector<DirectPlan*> chain;
                            chain.reserve(10u + n_chunks);
                            push_pending(chain);
                            chain.push_back(br.layers[li].attn_pre.get());
                            if (need_r2_single) chain.push_back(br.layers[li].comp_r2_single.get());
                            chain.push_back(br.plan_idx_score_ch0[pool_u].get());
                            for (uint32_t ch = 1u; ch < n_chunks; ++ch) {
                                DirectPlan& sp_plan = *br.plan_idx_score_pool[ch - 1u];
                                patch_score_chunk(sp_plan, ch);
                                chain.push_back(&sp_plan);
                            }
                            if (dev_l20_plan) chain.push_back(dev_l20_plan);
                            chain.push_back(emit_plan);
                            chain.push_back(br.plan_idx_gather_kv[pool_u].get());
                            chain.push_back(br.layers[li].mla_sel512.get());
                            chain.push_back(br.plan_o_group_quant.get());
                            chain.push_back(br.layers[li].attn_post.get());
                            (void)rt_->run_chain(chain);
                            if (enable_kv_offload_ && Dsv41Topology::is_kv_source(li)) {
                                sync_offload_comp_kv_rows(pool_u, rows, n_real, ratio);
                            }
                        } else {
                            const bool offload_fuse_emit =
                                (offload_use_ram_gather && !k6_prof && !cpu_l20_build && !cpu_l20_apply);
                            const auto tk0 = std::chrono::steady_clock::now();
                            std::vector<DirectPlan*> front_chain;
                            front_chain.reserve(7u + BucketRuntime::kIdxScorePoolSize);
                            push_pending(front_chain);
                            front_chain.push_back(br.layers[li].attn_pre.get());
                            if (need_r2_single) front_chain.push_back(br.layers[li].comp_r2_single.get());
                            front_chain.push_back(br.plan_idx_score_ch0[pool_u].get());

                            uint32_t next_ch = 1u;
                            if (!k6_prof) {
                                const uint32_t first_end =
                                    std::min<uint32_t>(n_chunks, 1u + BucketRuntime::kIdxScorePoolSize);
                                for (uint32_t ch = 1u; ch < first_end; ++ch) {
                                    DirectPlan& sp_plan = *br.plan_idx_score_pool[ch - 1u];
                                    patch_score_chunk(sp_plan, ch);
                                    front_chain.push_back(&sp_plan);
                                }
                                next_ch = first_end;
                            }
                            if (offload_fuse_emit && next_ch >= n_chunks) {
                                if (dev_l20_plan) front_chain.push_back(dev_l20_plan);
                                front_chain.push_back(emit_plan);
                            }
                            (void)rt_->run_chain(front_chain);
                            if (enable_kv_offload_ && Dsv41Topology::is_kv_source(li)) {
                                sync_offload_comp_kv_rows(pool_u, rows, n_real, ratio);
                            }
                            const auto tk1 = std::chrono::steady_clock::now();

                            std::vector<DirectPlan*> sc_batch;
                            sc_batch.reserve(BucketRuntime::kIdxScorePoolSize + 2u);
                            for (uint32_t ch = next_ch; ch < n_chunks; ch += BucketRuntime::kIdxScorePoolSize) {
                                sc_batch.clear();
                                const uint32_t batch_end =
                                    std::min<uint32_t>(n_chunks, ch + BucketRuntime::kIdxScorePoolSize);
                                for (uint32_t c = ch; c < batch_end; ++c) {
                                    DirectPlan& sp_plan = *br.plan_idx_score_pool[c - ch];
                                    patch_score_chunk(sp_plan, c);
                                    sc_batch.push_back(&sp_plan);
                                }
                                if (offload_fuse_emit && batch_end >= n_chunks) {
                                    if (dev_l20_plan) sc_batch.push_back(dev_l20_plan);
                                    sc_batch.push_back(emit_plan);
                                }
                                (void)rt_->run_chain(sc_batch);
                            }
                            const auto tk2 = std::chrono::steady_clock::now();

                            if (cpu_l20_build) {
                                std::vector<uint16_t> sc_rows(size_t(n_real) * width);
                                std::vector<DirectRuntime::DownloadSpan> dls(n_real);
                                for (uint32_t r = 0; r < n_real; ++r) {
                                    dls[r] = {idx_scores_hbm_.addr() + uint64_t(r) * max_idx_L_ * 2ull,
                                              sc_rows.data() + size_t(r) * width,
                                              size_t(width) * sizeof(uint16_t)};
                                }
                                rt_->download_batch_sync(dls);
                                l20_cand_width = width;
                                l20_cand_masks.assign(n_real, {});
                                for (uint32_t r = 0; r < n_real; ++r) {
                                    const uint32_t cl_r = uint32_t(rows[r].pos + 1) / ratio;
                                    if (cl_r > Dsv41Topology::kCandTopkBlocks * Dsv41Topology::kCandBlockSize) {
                                        l20_cand_masks[r] = select_l20_candidate_mask_cpu(
                                            std::span<const uint16_t>(sc_rows.data() + size_t(r) * width, width),
                                            width,
                                            cl_r);
                                    }
                                }
                            } else if (cpu_l20_apply) {
                                std::vector<uint16_t> sc_rows(size_t(n_real) * width);
                                std::vector<DirectRuntime::DownloadSpan> dls(n_real);
                                std::vector<DirectRuntime::UploadSpan> ups(n_real);
                                for (uint32_t r = 0; r < n_real; ++r) {
                                    const uint64_t row_a = idx_scores_hbm_.addr() + uint64_t(r) * max_idx_L_ * 2ull;
                                    dls[r] = {row_a, sc_rows.data() + size_t(r) * width, size_t(width) * sizeof(uint16_t)};
                                    ups[r] = {sc_rows.data() + size_t(r) * width, row_a, size_t(width) * sizeof(uint16_t)};
                                }
                                rt_->download_batch_sync(dls);
                                constexpr uint16_t kBf16Neg1e30 = 0xf1a1u;  // ~ -1e30 in BF16 (below candidates, above -inf)
                                for (uint32_t r = 0; r < n_real; ++r) {
                                    if (r >= l20_cand_masks.size() || l20_cand_masks[r].empty()) continue;
                                    const uint32_t cl_r =
                                        std::min<uint32_t>(uint32_t(rows[r].pos + 1) / ratio, l20_cand_width);
                                    uint16_t* row_p = sc_rows.data() + size_t(r) * width;
                                    for (uint32_t c = 0; c < cl_r; ++c) {
                                        if (!l20_cand_masks[r][c]) row_p[c] = kBf16Neg1e30;
                                    }
                                }
                                rt_->upload_batch_sync(ups);
                            }
                            if (offload_use_ram_gather) {
                                if (!offload_fuse_emit) {
                                    std::vector<DirectPlan*> emit_ch;
                                    if (dev_l20_plan) emit_ch.push_back(dev_l20_plan);
                                    emit_ch.push_back(emit_plan);
                                    (void)rt_->run_chain(emit_ch);
                                }
                                (void)run_offload_k6_gather_if_needed(pool_u, rows, n_real);
                                std::array<DirectPlan*, 3> tail_ch = {
                                    br.layers[li].mla_sel512.get(),
                                    br.plan_o_group_quant.get(),
                                    br.layers[li].attn_post.get(),
                                };
                                (void)rt_->run_chain(tail_ch);
                            } else if (k6_prof) {
                                if (dev_l20_plan) (void)dev_l20_plan->run();
                                const auto tk3b = std::chrono::steady_clock::now();
                                (void)emit_plan->run();
                                const auto tk4 = std::chrono::steady_clock::now();
                                (void)br.plan_idx_gather_kv[pool_u]->run();
                                const auto tk5 = std::chrono::steady_clock::now();
                                (void)br.layers[li].mla_sel512->run();
                                const auto tk6 = std::chrono::steady_clock::now();
                                std::array<DirectPlan*, 2> post_ch = {br.plan_o_group_quant.get(), br.layers[li].attn_post.get()};
                                (void)rt_->run_chain(post_ch);
                                const auto tk7 = std::chrono::steady_clock::now();
                                if (rank_ == 0) {
                                    auto ms = [](auto a, auto b) {
                                        return std::chrono::duration<double, std::milli>(b - a).count();
                                    };
                                    std::printf("[k6_prof L%u ch=%u w=%u l20=%d/%d dev=%d] front=%.3f score_rem=%.3f cand=%.3f emit=%.3f gather=%.3f mla=%.3f post=%.3f ms\n",
                                                li, n_chunks, width, int(need_l20_cand), int(dev_l20_apply || cpu_l20_apply),
                                                int(dev_l20_plan != nullptr),
                                                ms(tk0, tk1), ms(tk1, tk2), ms(tk2, tk3b), ms(tk3b, tk4),
                                                ms(tk4, tk5), ms(tk5, tk6), ms(tk6, tk7));
                                    std::fflush(stdout);
                                }
                            } else {
                                std::vector<DirectPlan*> back_chain;
                                back_chain.reserve(6);
                                if (dev_l20_plan) back_chain.push_back(dev_l20_plan);
                                back_chain.push_back(emit_plan);
                                back_chain.push_back(br.plan_idx_gather_kv[pool_u].get());
                                back_chain.push_back(br.layers[li].mla_sel512.get());
                                back_chain.push_back(br.plan_o_group_quant.get());
                                back_chain.push_back(br.layers[li].attn_post.get());
                                (void)rt_->run_chain(back_chain);
                            }
                        }
                    }
                }
            } else {
                // ---- BATCHED-SLOT ZERO-PATCH BSLOT_SEL512 + ON-DEVICE L20 MULTI-SLOT PATH ----
                const bool need_r2_multi =
                    (pool >= 0 && Dsv41Topology::is_kv_source(li) && ratio == 2u &&
                     br.layers[li].comp_r2_multi != nullptr);
                const bool do_k6_idx = (need_k6_sparse && Dsv41Topology::is_index_source(li) && pool >= 0);
                const bool can_bslot_sel512 =
                    (can_bslot && need_k6_sparse && pool >= 0 && bslot_var->plan_sel512 != nullptr &&
                     br.plan_idx_gather_kv[static_cast<uint32_t>(pool)] != nullptr);

                const auto& lw = resident_.weights.layers.at(li);
                const uint64_t cos_a = (ratio > 0) ? rope_yarn_cos_hbm_.addr() : rope_base_cos_hbm_.addr();
                const uint64_t sin_a = (ratio > 0) ? rope_yarn_sin_hbm_.addr() : rope_base_sin_hbm_.addr();
                auto prepare_slot_mla = [&](const SlotSpan& sp, uint32_t pool_idx) -> DirectPlan* {
                    const uint32_t sb_R = select_bucket(sp.row_cnt);
                    BucketRuntime& sbr = *buckets_.at(sb_R);
                    const bool slot_sel = (ratio > 0 && (uint32_t(sp.max_pos + 1) / ratio) > Dsv41Topology::kCompTileW &&
                                           sbr.mme.has_sel_mla);
                    const uint32_t mode = (ratio == 0) ? 0u : (slot_sel ? 2u : 1u);
                    DirectPlan& pm = get_slot_mla_plan(sbr, mode, pool_idx);
                    const uint64_t q_off = uint64_t(sp.row_beg) * Dsv41Dims::QB_DIM * 2ull;
                    pm.patch_addr(TAG_SLOT_Q, q_all_hbm_.addr() + q_off);
                    pm.patch_addr(TAG_SLOT_O, o_bf16_hbm_.addr() + q_off);
                    pm.patch_addr(TAG_WIN_KV, backbone_win_slot_addr(li, sp.slot_id));
                    pm.patch_addr(TAG_SLOT_WIN_MASK,
                                  win_mask_hbm_.addr() + uint64_t(sp.row_beg) * Dsv41Topology::kWindowBufCap * 2ull);
                    pm.patch_addr(TAG_SLOT_ROPE_POS, rope_pos_hbm_.addr() + uint64_t(sp.row_beg) * 4ull);
                    pm.patch_addr(TAG_SLOT_ATTN_SINK, lw.attn_sink.addr);
                    pm.patch_addr(TAG_SLOT_ROPE_COS, cos_a);
                    pm.patch_addr(TAG_SLOT_ROPE_SIN, sin_a);
                    if (ratio > 0 && pool >= 0) {
                        if (slot_sel) {
                            pm.patch_addr(TAG_SLOT_SEL_KV,
                                          sel_kv_hbm_.addr() +
                                              uint64_t(sp.row_beg) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 2ull);
                            pm.patch_addr(TAG_SLOT_SEL_MASK,
                                          sel_mask_hbm_.addr() + uint64_t(sp.row_beg) * Dsv41Topology::kCompTileW * 2ull);
                        } else {
                            const uint64_t cm_base = (ratio == 2) ? comp_mask_r2_hbm_.addr() : comp_mask_r1_hbm_.addr();
                            pm.patch_addr(TAG_COMP_KV, comp_kv_slot_addr(static_cast<uint32_t>(pool), sp.slot_id));
                            pm.patch_addr(TAG_SLOT_COMP_MASK,
                                          cm_base + uint64_t(sp.row_beg) * Dsv41Topology::kCompTileW * 2ull);
                        }
                    }
                    return &pm;
                };

                auto run_slot_mla_and_post = [&](std::vector<DirectPlan*>& first_chain) {
                    if (can_bslot_sel512) {
                        first_chain.push_back(bslot_var->plan_sel512.get());
                        first_chain.push_back(br.layers[li].attn_post.get());
                        (void)rt_->run_chain(first_chain);
                        return;
                    }
                    const uint32_t K = static_cast<uint32_t>(slot_spans.size());
                    const uint32_t first_k = std::min<uint32_t>(K, BucketRuntime::kMaxChainSlots);
                    first_chain.reserve(first_chain.size() + first_k + 2u);
                    for (uint32_t k = 0; k < first_k; ++k) {
                        first_chain.push_back(prepare_slot_mla(slot_spans[k], k));
                    }
                    if (first_k == K) {
                        first_chain.push_back(br.plan_o_group_quant.get());
                        first_chain.push_back(br.layers[li].attn_post.get());
                    }
                    (void)rt_->run_chain(first_chain);

                    for (uint32_t base = first_k; base < K; base += BucketRuntime::kMaxChainSlots) {
                        std::vector<DirectPlan*> batch;
                        const uint32_t end_k = std::min<uint32_t>(K, base + BucketRuntime::kMaxChainSlots);
                        batch.reserve((end_k - base) + 2u);
                        for (uint32_t k = base; k < end_k; ++k) {
                            batch.push_back(prepare_slot_mla(slot_spans[k], k - base));
                        }
                        if (end_k == K) {
                            batch.push_back(br.plan_o_group_quant.get());
                            batch.push_back(br.layers[li].attn_post.get());
                        }
                        (void)rt_->run_chain(batch);
                    }
                };

                if (!do_k6_idx) {
                    // ALL 30 non-index-source K6 layers (and non-bslot short layers):
                    // Fuse {pending_pre, attn_pre, [comp_r2_multi], bslot_sel512 / slot_mla, attn_post} into ONE run_chain!
                    std::vector<DirectPlan*> layer_chain;
                    layer_chain.reserve(6u + (can_bslot_sel512 ? 0u : std::min<size_t>(slot_spans.size(), BucketRuntime::kMaxChainSlots)));
                    push_pending(layer_chain);
                    layer_chain.push_back(br.layers[li].attn_pre.get());
                    if (need_r2_multi) {
                        layer_chain.push_back(br.layers[li].comp_r2_multi.get());
                    }
                    run_slot_mla_and_post(layer_chain);
                    if (enable_kv_offload_ && Dsv41Topology::is_kv_source(li) && pool >= 0) {
                        sync_offload_comp_kv_rows(static_cast<uint32_t>(pool), rows, n_real, ratio);
                    }
                } else {
                    // K6 index-source layers (L2, L8, L14, L20, L24, L28, L32, L36) when max_clen > 512:
                    // 1. Chain front: {pending_pre, pending_engram, attn_pre, [comp_r2_multi]}
                    std::vector<DirectPlan*> front_chain;
                    front_chain.reserve(4);
                    push_pending(front_chain);
                    front_chain.push_back(br.layers[li].attn_pre.get());
                    if (need_r2_multi) {
                        front_chain.push_back(br.layers[li].comp_r2_multi.get());
                    }
                    (void)rt_->run_chain(front_chain);
                    if (enable_kv_offload_ && Dsv41Topology::is_kv_source(li)) {
                        sync_offload_comp_kv_rows(static_cast<uint32_t>(pool), rows, n_real, ratio);
                    }

                    // 2. Per-slot multi-chunk K6 scoring (pooled 8/chain!) + on-device L20 cand + block-8 emit
                    const uint32_t pool_u = static_cast<uint32_t>(pool);
                    if (li == Dsv41Topology::kCandSourceLayer) {
                        l20_cand_masks.assign(n_real, {});
                        l20_cand_width = 0;
                        l20_cand_on_device = false;
                    }
                    for (const auto& sp : slot_spans) {
                        const uint32_t sp_clen = uint32_t(sp.max_pos + 1) / ratio;
                        if (sp_clen <= Dsv41Topology::kCompTileW) {
                            if (can_bslot_sel512) {
                                // Mixed short+long batch: populate direct prefix indices [0..cl-1, -1..] so gather_kv is exact!
                                std::vector<int32_t> short_tk(size_t(sp.row_cnt) * Dsv41Topology::kCompTileW, -1);
                                for (uint32_t dr = 0; dr < sp.row_cnt; ++dr) {
                                    const uint32_t cl = uint32_t(rows[sp.row_beg + dr].pos + 1) / ratio;
                                    const uint32_t vis = std::min<uint32_t>(cl, Dsv41Topology::kCompTileW);
                                    int32_t* dst_r = short_tk.data() + size_t(dr) * Dsv41Topology::kCompTileW;
                                    for (uint32_t j = 0; j < vis; ++j) dst_r[j] = static_cast<int32_t>(j);
                                }
                                std::vector<DirectRuntime::UploadSpan> sups;
                                sups.push_back({short_tk.data(),
                                                idx_topk_hbm_.addr() + uint64_t(sp.row_beg) * Dsv41Topology::kCompTileW * 4ull,
                                                short_tk.size() * sizeof(int32_t)});
                                std::vector<int32_t> zero_hdr;
                                if (li == Dsv41Topology::kCandSourceLayer) {
                                    zero_hdr.assign(size_t(sp.row_cnt) * 64u, 0);
                                    sups.push_back({zero_hdr.data(),
                                                    idx_l20_cand_hdr_hbm_.addr() + uint64_t(sp.row_beg) * 64ull * 4ull,
                                                    zero_hdr.size() * sizeof(int32_t)});
                                }
                                rt_->upload_batch_sync(sups);
                            }
                            continue;
                        }
                        const uint32_t sb_R = select_bucket(sp.row_cnt);
                        BucketRuntime& sbr = *buckets_.at(sb_R);
                        if (!sbr.plan_idx_score_pool[0]) {
                            throw std::runtime_error("run_backbone_forward: missing K6 score pool for slot bucket R=" +
                                                     std::to_string(sb_R) + " (row_cnt=" + std::to_string(sp.row_cnt) + ")");
                        }

                        const uint32_t n_chunks =
                            (sp_clen + Dsv41Topology::kIdxChunkL - 1u) / Dsv41Topology::kIdxChunkL;
                        if (n_chunks > max_idx_chunks_) {
                            throw std::runtime_error("run_backbone_forward: slot compressed len exceeds max_idx_L");
                        }
                        const uint32_t width = n_chunks * Dsv41Topology::kIdxChunkL;
                        std::vector<int32_t> ch_vlens(size_t(n_chunks) * sb_R, 0);
                        std::vector<int32_t> tot_vlens(sb_R, 0);
                        for (uint32_t dr = 0; dr < sp.row_cnt; ++dr) {
                            const uint32_t cl = uint32_t(rows[sp.row_beg + dr].pos + 1) / ratio;
                            tot_vlens[dr] = static_cast<int32_t>(cl);
                            for (uint32_t ch = 0; ch < n_chunks; ++ch) {
                                const uint32_t base_c = ch * Dsv41Topology::kIdxChunkL;
                                const uint32_t cv = (cl > base_c)
                                                        ? std::min<uint32_t>(cl - base_c, Dsv41Topology::kIdxChunkL)
                                                        : 0u;
                                ch_vlens[size_t(ch) * sb_R + dr] = static_cast<int32_t>(cv);
                            }
                        }
                        const std::array<DirectRuntime::UploadSpan, 2> vups = {{
                            {ch_vlens.data(), idx_chunk_vlen_hbm_.addr(), ch_vlens.size() * sizeof(int32_t)},
                            {tot_vlens.data(), idx_valid_len_hbm_.addr(), tot_vlens.size() * sizeof(int32_t)},
                        }};
                        rt_->upload_batch_sync(vups);

                        const bool need_l20_cand_sp =
                            (li == Dsv41Topology::kCandSourceLayer &&
                             sp_clen > Dsv41Topology::kCandTopkBlocks * Dsv41Topology::kCandBlockSize);
                        const bool dev_l20_build_sp =
                            (li == Dsv41Topology::kCandSourceLayer && sp_clen <= 1048576u &&
                             sbr.plan_idx_l20_build != nullptr);
                        const bool cpu_l20_build_sp = (need_l20_cand_sp && !dev_l20_build_sp);
                        const bool dev_l20_apply_sp =
                            (li > Dsv41Topology::kCandSourceLayer && l20_cand_on_device && sp_clen <= 1048576u &&
                             sbr.plan_idx_l20_apply != nullptr);
                        bool cpu_l20_apply_sp = false;
                        if (li > Dsv41Topology::kCandSourceLayer && !dev_l20_apply_sp && !l20_cand_masks.empty()) {
                            for (uint32_t dr = 0; dr < sp.row_cnt; ++dr) {
                                if (sp.row_beg + dr < l20_cand_masks.size() &&
                                    !l20_cand_masks[sp.row_beg + dr].empty()) {
                                    cpu_l20_apply_sp = true;
                                    break;
                                }
                            }
                        }
                        DirectPlan* dev_l20_sp = nullptr;
                        if (dev_l20_build_sp && need_l20_cand_sp) {
                            sbr.plan_idx_l20_build->patch_addr(
                                TAG_IDX_CAND_BITS, idx_l20_cand_bits_hbm_.addr() + uint64_t(sp.row_beg) * 4096ull * 4ull);
                            sbr.plan_idx_l20_build->patch_addr(
                                TAG_IDX_CAND_HDR, idx_l20_cand_hdr_hbm_.addr() + uint64_t(sp.row_beg) * 64ull * 4ull);
                            dev_l20_sp = sbr.plan_idx_l20_build.get();
                            l20_cand_on_device = true;
                        } else if (li == Dsv41Topology::kCandSourceLayer && dev_l20_build_sp) {
                            // <=16K slot on L20: ensure cand_hdr is 0 so L24..36 bypass masking if another slot is >16K
                            sbr.plan_idx_l20_build->patch_addr(
                                TAG_IDX_CAND_BITS, idx_l20_cand_bits_hbm_.addr() + uint64_t(sp.row_beg) * 4096ull * 4ull);
                            sbr.plan_idx_l20_build->patch_addr(
                                TAG_IDX_CAND_HDR, idx_l20_cand_hdr_hbm_.addr() + uint64_t(sp.row_beg) * 64ull * 4ull);
                            dev_l20_sp = sbr.plan_idx_l20_build.get();
                        } else if (dev_l20_apply_sp) {
                            sbr.plan_idx_l20_apply->patch_addr(
                                TAG_IDX_CAND_BITS, idx_l20_cand_bits_hbm_.addr() + uint64_t(sp.row_beg) * 4096ull * 4ull);
                            sbr.plan_idx_l20_apply->patch_addr(
                                TAG_IDX_CAND_HDR, idx_l20_cand_hdr_hbm_.addr() + uint64_t(sp.row_beg) * 64ull * 4ull);
                            dev_l20_sp = sbr.plan_idx_l20_apply.get();
                        }

                        const uint64_t tk_out =
                            idx_topk_hbm_.addr() + uint64_t(sp.row_beg) * Dsv41Topology::kCompTileW * 4ull;
                        DirectPlan* emit_p = select_idx_emit_plan(sbr, width, tk_out);

                        const uint64_t iq_a = idx_q_hbm_.addr() + uint64_t(sp.row_beg) * Dsv41Dims::IDX_Q_DIM * 2ull;
                        const uint64_t iw_a = idx_w_hbm_.addr() + uint64_t(sp.row_beg) * Dsv41Topology::kIdxHeads * 2ull;
                        const uint64_t ik_base = idx_k_slot_addr(pool_u, sp.slot_id);
                        const bool fuse_emit = (!cpu_l20_build_sp && !cpu_l20_apply_sp);

                        std::vector<DirectPlan*> sc_batch;
                        sc_batch.reserve(BucketRuntime::kIdxScorePoolSize + 2u);
                        for (uint32_t ch = 0; ch < n_chunks; ch += BucketRuntime::kIdxScorePoolSize) {
                            sc_batch.clear();
                            const uint32_t batch_end =
                                std::min<uint32_t>(n_chunks, ch + BucketRuntime::kIdxScorePoolSize);
                            for (uint32_t c = ch; c < batch_end; ++c) {
                                DirectPlan& sp_plan = *sbr.plan_idx_score_pool[c - ch];
                                sp_plan.patch_addr(TAG_IDX_Q, iq_a);
                                sp_plan.patch_addr(TAG_IDX_W, iw_a);
                                sp_plan.patch_addr(
                                    TAG_IDX_K_CHUNK,
                                    ik_base + uint64_t(c) * Dsv41Topology::kIdxChunkL * Dsv41Topology::kIdxHeadDim * 2ull);
                                sp_plan.patch_addr(
                                    TAG_IDX_VLEN,
                                    idx_chunk_vlen_hbm_.addr() + uint64_t(c) * sb_R * sizeof(int32_t));
                                sp_plan.patch_addr(
                                    TAG_IDX_SCORES_OUT,
                                    idx_scores_hbm_.addr() + uint64_t(c) * Dsv41Topology::kIdxChunkL * 2ull);
                                sc_batch.push_back(&sp_plan);
                            }
                            if (fuse_emit && batch_end == n_chunks) {
                                if (dev_l20_sp) sc_batch.push_back(dev_l20_sp);
                                sc_batch.push_back(emit_p);
                            }
                            (void)rt_->run_chain(sc_batch);
                        }

                        if (!fuse_emit) {
                            if (cpu_l20_build_sp) {
                                std::vector<uint16_t> sc_rows(size_t(sp.row_cnt) * width);
                                std::vector<DirectRuntime::DownloadSpan> dls(sp.row_cnt);
                                for (uint32_t dr = 0; dr < sp.row_cnt; ++dr) {
                                    dls[dr] = {idx_scores_hbm_.addr() + uint64_t(dr) * max_idx_L_ * 2ull,
                                               sc_rows.data() + size_t(dr) * width,
                                               size_t(width) * sizeof(uint16_t)};
                                }
                                rt_->download_batch_sync(dls);
                                l20_cand_width = std::max(l20_cand_width, width);
                                for (uint32_t dr = 0; dr < sp.row_cnt; ++dr) {
                                    const uint32_t cl_r = uint32_t(rows[sp.row_beg + dr].pos + 1) / ratio;
                                    if (cl_r > Dsv41Topology::kCandTopkBlocks * Dsv41Topology::kCandBlockSize) {
                                        l20_cand_masks[sp.row_beg + dr] = select_l20_candidate_mask_cpu(
                                            std::span<const uint16_t>(sc_rows.data() + size_t(dr) * width, width),
                                            width,
                                            cl_r);
                                    }
                                }
                            } else if (cpu_l20_apply_sp) {
                                std::vector<uint16_t> sc_rows(size_t(sp.row_cnt) * width);
                                std::vector<DirectRuntime::DownloadSpan> dls(sp.row_cnt);
                                std::vector<DirectRuntime::UploadSpan> ups(sp.row_cnt);
                                for (uint32_t dr = 0; dr < sp.row_cnt; ++dr) {
                                    const uint64_t row_a = idx_scores_hbm_.addr() + uint64_t(dr) * max_idx_L_ * 2ull;
                                    dls[dr] = {row_a, sc_rows.data() + size_t(dr) * width, size_t(width) * sizeof(uint16_t)};
                                    ups[dr] = {sc_rows.data() + size_t(dr) * width, row_a, size_t(width) * sizeof(uint16_t)};
                                }
                                rt_->download_batch_sync(dls);
                                constexpr uint16_t kBf16Neg1e30 = 0xf1a1u;
                                for (uint32_t dr = 0; dr < sp.row_cnt; ++dr) {
                                    const auto& m = l20_cand_masks[sp.row_beg + dr];
                                    if (m.empty()) continue;
                                    const uint32_t cl_r = std::min<uint32_t>(
                                        uint32_t(rows[sp.row_beg + dr].pos + 1) / ratio,
                                        static_cast<uint32_t>(m.size()));
                                    uint16_t* row_p = sc_rows.data() + size_t(dr) * width;
                                    for (uint32_t c = 0; c < cl_r; ++c) {
                                        if (!m[c]) row_p[c] = kBf16Neg1e30;
                                    }
                                }
                                rt_->upload_batch_sync(ups);
                            }
                            (void)emit_p->run();
                        }
                    }

                    // Zero out padding rows' idx_topk to -1 when n_real < R so gather_kv never reads stale OOB KV!
                    if (can_bslot_sel512 && n_real < R) {
                        static const std::vector<int32_t> kNeg1Pad(size_t(96u) * Dsv41Topology::kCompTileW, -1);
                        rt_->upload_sync(kNeg1Pad.data(),
                                         idx_topk_hbm_.addr() + uint64_t(n_real) * Dsv41Topology::kCompTileW * 4ull,
                                         size_t(R - n_real) * Dsv41Topology::kCompTileW * sizeof(int32_t));
                    }

                    // 3. Chain back: {plan_idx_gather_kv (or RAM offload gather), bslot_sel512 / slot_mla, attn_post}
                    std::vector<DirectPlan*> back_chain;
                    const bool did_ram_gather =
                        offload_use_ram_gather && run_offload_k6_gather_if_needed(pool_u, rows, n_real);
                    if (!did_ram_gather && br.plan_idx_gather_kv[pool_u]) {
                        back_chain.push_back(br.plan_idx_gather_kv[pool_u].get());
                    }
                    run_slot_mla_and_post(back_chain);
                }
            }
            add_prof(profile_.backbone_attn_ms, t_attn);
        }

        // Async-RMW: L0 submits its staged patch DMA before HCCL #1; L1..L39 already submitted right after L(li-1) MoE!
        if (li == 0u && use_rmw_this_step) {
            submit_decode_rmw_patch_async();
        }

        // Collective #1 || Zero-patch 24-TPC mHC Attn Proj+Sinkhorn (skipped when inlined behind wqa_kv/wob!)
        const bool use_fast_ar_step = use_fast_ar_for(R);
        if (hccl_) {
            const auto t_hc = std::chrono::steady_clock::now();
            if (use_fast_ar_step) {
                if (br.layers[li].hc_attn_inlined) {
                    fast_ar_all_reduce_bf16(size_t(n_real) * Dsv41Dims::H);
                } else {
                    const uint64_t hc_cr = br.plan_hc_attn_mix->submit_async();
                    fast_ar_all_reduce_bf16(size_t(n_real) * Dsv41Dims::H);
                    rt_->wait_async(hc_cr);
                }
            } else if (enable_ag4_local_ && br.plan_ag4_reduce) {
                hccl_->all_gather_bf16(comm_send_hbm_.addr(), comm_ag4_hbm_.addr(), size_t(R) * Dsv41Dims::H, false);
                const uint64_t hc_cr = br.plan_hc_attn_mix->submit_async();
                hccl_->sync();
                rt_->wait_async(hc_cr);
                (void)br.plan_ag4_reduce->run();
            } else {
                hccl_->all_reduce_bf16(comm_send_hbm_.addr(), comm_recv_hbm_.addr(), size_t(n_real) * Dsv41Dims::H, false);
                const uint64_t hc_cr = br.plan_hc_attn_mix->submit_async();
                hccl_->sync();
                rt_->wait_async(hc_cr);
            }
            add_prof(profile_.hccl_ms, t_hc);
            add_prof(profile_.hccl_attn_ms, t_hc);
        } else {
            const auto t_hc = std::chrono::steady_clock::now();
            if (!br.layers[li].hc_attn_inlined) (void)br.plan_hc_attn_mix->run();
            add_prof(profile_.backbone_attn_ms, t_hc);
        }

        // Overlapped FFN (R<=6: 24-TPC FP4 VLM4 RGEMV or RMW-SRAM MME MoE; R>=12: 2-Bank RMW-SRAM MME MoE!)
        {
            const auto t_ffn = std::chrono::steady_clock::now();
            if (use_rmw_this_step) {
                run_decode_rmw_moe_layer(br, li, n_real);
            } else {
                (void)br.layers[li].ffn->run();
            }
            add_prof(profile_.backbone_ffn_ms, t_ffn);
        }

        // Collective #2 || Zero-patch 24-TPC mHC FFN Proj+Sinkhorn (skipped when inlined behind shared_w13/shared_w2!)
        if (hccl_) {
            const auto t_hc = std::chrono::steady_clock::now();
            if (use_fast_ar_step) {
                if (use_rmw_this_step && br.layers[li].hc_ffn_inlined_rmw) {
                    fast_ar_all_reduce_bf16(size_t(n_real) * Dsv41Dims::H);
                } else {
                    const uint64_t hc_cr = br.plan_hc_ffn_mix->submit_async();
                    fast_ar_all_reduce_bf16(size_t(n_real) * Dsv41Dims::H);
                    rt_->wait_async(hc_cr);
                }
            } else if (enable_ag4_local_ && br.plan_ag4_reduce) {
                hccl_->all_gather_bf16(comm_send_hbm_.addr(), comm_ag4_hbm_.addr(), size_t(R) * Dsv41Dims::H, false);
                const uint64_t hc_cr = br.plan_hc_ffn_mix->submit_async();
                hccl_->sync();
                rt_->wait_async(hc_cr);
                (void)br.plan_ag4_reduce->run();
            } else {
                hccl_->all_reduce_bf16(comm_send_hbm_.addr(), comm_recv_hbm_.addr(), size_t(n_real) * Dsv41Dims::H, false);
                const uint64_t hc_cr = br.plan_hc_ffn_mix->submit_async();
                hccl_->sync();
                rt_->wait_async(hc_cr);
            }
            add_prof(profile_.hccl_ms, t_hc);
            add_prof(profile_.hccl_ffn_ms, t_hc);
        } else {
            const auto t_hc = std::chrono::steady_clock::now();
            if (!(use_rmw_this_step && br.layers[li].hc_ffn_inlined_rmw)) (void)br.plan_hc_ffn_mix->run();
            add_prof(profile_.backbone_ffn_ms, t_hc);
        }

        // Non-Engram layers L2..L39 fuse PostFFN(li-1) directly into Stage 0 (`direct_hc_post_pre_rmsnorm_fp8`),
        // eliminating 37 plan_post_ffn chains! Only L1/L14 (before Engram) & L39 (before LM head) run plan_post_ffn.
        const bool need_separate_post_ffn =
            (li + 1u >= n_layers) || Dsv41Topology::is_engram_layer(li + 1u);
        pending_pre = need_separate_post_ffn ? br.plan_post_ffn.get() : nullptr;
    }

    // Ensure background Engram worker finished (always ready after L14; guard for <15L models)
    if (eng_dec_worker_ && eng_dec_worker_->active) {
        std::unique_lock<std::mutex> lk(eng_dec_worker_->mu);
        eng_dec_worker_->cv.wait(lk, [&]() { return eng_dec_worker_->ready[1]; });
        eng_dec_worker_->active = false;
    }

    // Step 3 & 4: Chained PostFFN[39] -> Optional MTP Seed -> Optional TP4 LM Head!
    out_tokens.assign(n_real, 0);
    {
        const auto t_tail = std::chrono::steady_clock::now();
        std::vector<DirectPlan*> tail_chain;
        tail_chain.reserve(3);
        if (pending_pre) tail_chain.push_back(pending_pre);
        if (seed_mtp && br.plan_mtp_seed) tail_chain.push_back(br.plan_mtp_seed.get());
        if (compute_logits) tail_chain.push_back(br.plan_lm_head.get());
        if (!tail_chain.empty()) (void)rt_->run_chain(tail_chain);
        add_prof(compute_logits ? profile_.lm_head_ms : profile_.backbone_ffn_ms, t_tail);
    }

    if (!compute_logits) return;

    bool any_stochastic = false;
    for (uint32_t r = 0; r < n_real; ++r) {
        if (r < row_sampling.size() && row_sampling[r].temperature > 0.0f) {
            any_stochastic = true;
            break;
        }
    }

    // Always collect greedy argmax across all ranks (tiny: 32 bytes/row; 0 D2D copies when world_size==1!)
    std::vector<float> all_vals(size_t(world_size_) * R);
    std::vector<int32_t> all_ids(size_t(world_size_) * R);
    if (hccl_ && use_fast_ar_for(R)) {
        const auto t_hc = std::chrono::steady_clock::now();
        fast_ar_all_gather_argmax(R, all_vals.data(), all_ids.data());
        add_prof(profile_.hccl_ms, t_hc);
    } else if (hccl_) {
        const auto t_hc = std::chrono::steady_clock::now();
        hccl_->all_gather_f32(argmax_val_hbm_.addr(), ag_val_hbm_.addr(), R, false);
        hccl_->all_gather_i32(argmax_id_hbm_.addr(), ag_id_hbm_.addr(), R, true);
        add_prof(profile_.hccl_ms, t_hc);

        const auto t_dl = std::chrono::steady_clock::now();
        const std::array<DirectRuntime::DownloadSpan, 2> dls = {{
            {ag_val_hbm_.addr(), all_vals.data(), all_vals.size() * sizeof(float)},
            {ag_id_hbm_.addr(), all_ids.data(), all_ids.size() * sizeof(int32_t)},
        }};
        rt_->download_batch_sync(dls);
        add_prof(profile_.lm_head_ms, t_dl);
    } else {
        const auto t_dl = std::chrono::steady_clock::now();
        const std::array<DirectRuntime::DownloadSpan, 2> dls = {{
            {argmax_val_hbm_.addr(), all_vals.data(), all_vals.size() * sizeof(float)},
            {argmax_id_hbm_.addr(), all_ids.data(), all_ids.size() * sizeof(int32_t)},
        }};
        rt_->download_batch_sync(dls);
        add_prof(profile_.lm_head_ms, t_dl);
    }

    std::vector<float> rv(world_size_);
    std::vector<int32_t> ri(world_size_);
    std::vector<float> row_maxes(n_real, -1.0e38f);
    for (uint32_t r = 0; r < n_real; ++r) {
        for (uint32_t rk = 0; rk < world_size_; ++rk) {
            rv[rk] = all_vals[size_t(rk) * R + r];
            ri[rk] = all_ids[size_t(rk) * R + r];
        }
        float rmax = -1.0e38f;
        out_tokens[r] = reduce_tp4_argmax(rv, ri, &rmax);
        row_maxes[r] = rmax;
    }
    if (out_row_max) {
        *out_row_max = row_maxes;
    }

    if (any_stochastic) {
        // SINGLE batched AllGather + ZERO-COPY pinned DMA into persistent `logits_ag_host_` (`[world, n_real, shard_v]`)!
        // Eliminates 24.8 MB mmap/page-fault/bounce-memcpy every step (~7.5 ms/step saved at C=32!).
        const uint32_t shard_v = resident_.weights.lm_head.part_vocab_size;
        const size_t send_elems = size_t(n_real) * shard_v;
        uint64_t dl_addr = logits_hbm_.addr();
        if (hccl_) {
            const auto t_hc = std::chrono::steady_clock::now();
            hccl_->all_gather_bf16(logits_hbm_.addr(), logits_ag_hbm_.addr(), send_elems, true);
            add_prof(profile_.hccl_ms, t_hc);
            dl_addr = logits_ag_hbm_.addr();
        }
        const auto t_dl = std::chrono::steady_clock::now();
        const uint64_t ag_bytes = uint64_t(world_size_) * send_elems * sizeof(uint16_t);
        rt_->download_pinned_sync(dl_addr, logits_ag_host_, ag_bytes);
        const uint16_t* ag_ptr = logits_ag_host_.as<uint16_t>();
        if (out_ag_logits_ptr) {
            *out_ag_logits_ptr = ag_ptr;
        } else {
            for (uint32_t r = 0; r < n_real; ++r) {
                const SamplingOptions opt = (r < row_sampling.size()) ? row_sampling[r] : SamplingOptions{};
                if (opt.temperature > 0.0f) {
                    out_tokens[r] = sample_sharded_logits_bf16(
                        ag_ptr,
                        world_size_,
                        n_real,
                        r,
                        shard_v,
                        opt,
                        static_cast<uint64_t>(std::max<int32_t>(0, rows[r].pos)),
                        row_maxes[r]);
                }
            }
        }
        add_prof(profile_.lm_head_ms, t_dl);
    } else if (out_ag_logits_ptr) {
        *out_ag_logits_ptr = nullptr;
    }
}

void Dsv41FullEngine::sync_offload_comp_kv_rows(uint32_t pool_u,
                                                const std::vector<BatchRowSpec>& rows,
                                                uint32_t n_real,
                                                uint32_t ratio) {
    if (!enable_kv_offload_ || !kv_offload_mgr_ || pool_u >= 4u) return;
    const uint32_t u_rows = unit_rows_per_pool_[pool_u];
    constexpr uint64_t kRowBytes = uint64_t(Dsv41Dims::KV_DIM) * sizeof(uint16_t);
    auto* mirror = kv_offload_comp_mirror_host_.as<uint16_t>();
    std::vector<DirectRuntime::DownloadSpan> dls;
    struct RowDest {
        int32_t sid;
        uint32_t comp_row;
        uint32_t idx;
    };
    std::vector<RowDest> dests;
    dls.reserve(n_real);
    dests.reserve(n_real);
    for (uint32_t r = 0; r < n_real; ++r) {
        if (!rows[r].is_real) continue;
        const int32_t pos = rows[r].pos;
        if (ratio == 2u && ((pos & 1) == 0)) continue;  // Ratio-2 only commits a new compressed row on odd positions!
        const int32_t sid = rows[r].slot_id;
        const uint32_t comp_row = (ratio == 2u) ? static_cast<uint32_t>(pos / 2) : static_cast<uint32_t>(pos);
        const uint32_t ring_row = comp_row % u_rows;
        const uint64_t dev_addr = comp_kv_slot_addr(pool_u, sid) + uint64_t(ring_row) * kRowBytes;
        const uint32_t idx = static_cast<uint32_t>(dests.size());
        dls.push_back({dev_addr, mirror + size_t(idx) * Dsv41Dims::KV_DIM, kRowBytes});
        dests.push_back({sid, comp_row, idx});
    }
    if (dls.empty()) return;
    rt_->download_batch_sync(dls);
    for (const auto& d : dests) {
        kv_offload_mgr_->write_ram_rows(d.sid, pool_u, d.comp_row, mirror + size_t(d.idx) * Dsv41Dims::KV_DIM, 1u);
    }
}

bool Dsv41FullEngine::run_offload_k6_gather_if_needed(uint32_t pool_u,
                                                      const std::vector<BatchRowSpec>& rows,
                                                      uint32_t n_real) {
    if (!enable_kv_offload_ || !kv_offload_mgr_ || pool_u >= 4u || n_real == 0u) return false;
    const uint64_t topk_bytes = uint64_t(n_real) * Dsv41Topology::kCompTileW * sizeof(int32_t);
    rt_->download_pinned_sync(idx_topk_hbm_.addr(), kv_offload_topk_host_, topk_bytes);

    std::vector<int32_t> row_sids(n_real);
    for (uint32_t r = 0; r < n_real; ++r) row_sids[r] = rows[r].slot_id;

    (void)kv_offload_mgr_->gather_k6_selected_mt(pool_u,
                                                 row_sids,
                                                 kv_offload_topk_host_.as<int32_t>(),
                                                 kv_offload_sel_kv_host_.as<uint16_t>(),
                                                 kv_offload_sel_mask_host_.as<uint16_t>());

    const uint64_t kv_bytes = uint64_t(n_real) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * sizeof(uint16_t);
    const uint64_t mask_bytes = uint64_t(n_real) * Dsv41Topology::kCompTileW * sizeof(uint16_t);
    const std::array<DirectRuntime::UploadSpan, 2> ups = {{
        {kv_offload_sel_kv_host_.data(), sel_kv_hbm_.addr(), kv_bytes},
        {kv_offload_sel_mask_host_.data(), sel_mask_hbm_.addr(), mask_bytes},
    }};
    rt_->upload_pinned_batch_sync(ups);
    return true;
}

void Dsv41FullEngine::run_dspark_draft(const std::vector<int32_t>& draft_slot_ids,
                                       const std::vector<int32_t>& last_accepted_pos,
                                       const std::vector<int32_t>& bonus_tokens,
                                       std::vector<std::array<int32_t, Dsv41Topology::kDsparkBlockSize>>& out_drafts,
                                       const std::vector<SamplingOptions>* slot_sampling,
                                       std::vector<std::array<DraftDist, Dsv41Topology::kDsparkBlockSize>>* out_dists,
                                       DsparkTreePlan* out_tree_plan) {
    out_drafts.assign(draft_slot_ids.size(), {});
    if (out_dists) out_dists->assign(draft_slot_ids.size(), {});
    if (out_tree_plan) *out_tree_plan = DsparkTreePlan{};
    if (draft_slot_ids.empty() || available_mtp_buckets_.empty()) return;

    auto any_stoch_in_range = [&](size_t beg, size_t cnt) -> bool {
        if (!enable_stoch_dspark_ || !slot_sampling || draft_vocab_ids_host_.empty()) return false;
        for (size_t i = 0; i < cnt; ++i) {
            if (beg + i < slot_sampling->size() && (*slot_sampling)[beg + i].temperature > 0.0f) return true;
        }
        return false;
    };

    auto add_prof = [&](double& dst, const std::chrono::steady_clock::time_point& t_start) {
        if (in_decode_profile_) {
            dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        }
    };

    // Batched-MTP: Batched Multi-Slot 3-Layer MTP + Batched 5-Step Markov (3 HCCL collectives TOTAL for up to 16 slots!)
    const char* mtp_batch_env = std::getenv("EP4_DIRECT_MTP_BATCH");
    const bool allow_batch_mtp =
        (mtp_batch_env == nullptr || *mtp_batch_env == '\0' || std::strcmp(mtp_batch_env, "0") != 0);
    const bool can_batch_mtp =
        (allow_batch_mtp && draft_slot_ids.size() >= 2u && available_mtp_buckets_.size() > 1u &&
         mtp_mla_slot_pool_[0] != nullptr);
    if (can_batch_mtp) {
        const size_t n_tot = draft_slot_ids.size();
        const uint32_t max_mtp_r = available_mtp_buckets_.back();
        const uint32_t max_chunk_slots =
            std::min<uint32_t>(kMaxMtpBatchSlots, max_mtp_r / Dsv41Topology::kDsparkBlockSize);
        if (max_chunk_slots >= 2u) {
            for (size_t off = 0; off < n_tot; off += max_chunk_slots) {
                const uint32_t B = static_cast<uint32_t>(std::min<size_t>(max_chunk_slots, n_tot - off));
                if (B == 1u) {
                    std::vector<std::array<int32_t, Dsv41Topology::kDsparkBlockSize>> sub;
                    std::vector<SamplingOptions> sub_opt;
                    if (slot_sampling && off < slot_sampling->size()) sub_opt.push_back((*slot_sampling)[off]);
                    std::vector<std::array<DraftDist, Dsv41Topology::kDsparkBlockSize>> sub_dists;
                    run_dspark_draft({draft_slot_ids[off]}, {last_accepted_pos[off]}, {bonus_tokens[off]}, sub,
                                     sub_opt.empty() ? nullptr : &sub_opt,
                                     out_dists ? &sub_dists : nullptr);
                    out_drafts[off] = sub[0];
                    if (out_dists && !sub_dists.empty()) (*out_dists)[off] = std::move(sub_dists[0]);
                    continue;
                }
                const uint32_t need_rows = B * Dsv41Topology::kDsparkBlockSize;
                uint32_t R_mtp = select_mtp_bucket(need_rows);
                if (R_mtp <= Dsv41Topology::kDsparkBlockSize) {
                    R_mtp = max_mtp_r;
                }
                uint32_t B_mk = 0u;
                for (uint32_t cand_b : {2u, 4u, 8u, 16u}) {
                    if (cand_b >= B && markov_mme_by_b_.find(cand_b) != markov_mme_by_b_.end()) {
                        B_mk = cand_b;
                        break;
                    }
                }
                if (B_mk == 0u) {
                    // Fallback to single-slot if Markov B template unavailable
                    for (uint32_t bi = 0; bi < B; ++bi) {
                        std::vector<std::array<int32_t, Dsv41Topology::kDsparkBlockSize>> sub;
                        std::vector<SamplingOptions> sub_opt;
                        if (slot_sampling && off + bi < slot_sampling->size()) sub_opt.push_back((*slot_sampling)[off + bi]);
                        std::vector<std::array<DraftDist, Dsv41Topology::kDsparkBlockSize>> sub_dists;
                        run_dspark_draft({draft_slot_ids[off + bi]},
                                         {last_accepted_pos[off + bi]},
                                         {bonus_tokens[off + bi]},
                                         sub,
                                         sub_opt.empty() ? nullptr : &sub_opt,
                                         out_dists ? &sub_dists : nullptr);
                        out_drafts[off + bi] = sub[0];
                        if (out_dists && !sub_dists.empty()) (*out_dists)[off + bi] = std::move(sub_dists[0]);
                    }
                    continue;
                }

                MtpBucketRuntime& mbr = *mtp_buckets_.at(R_mtp);
                std::vector<int32_t> d_in(R_mtp, 0);
                std::vector<int32_t> d_pos(R_mtp, 0);
                std::vector<int32_t> d_slots(2u * R_mtp, -1);
                std::vector<uint16_t> d_mask(size_t(R_mtp) * Dsv41Topology::kWindowBufCap, kBf16NegInf);
                std::vector<int32_t> d_bonus(B_mk, 0);

                for (uint32_t bi = 0; bi < B; ++bi) {
                    const int32_t sid = draft_slot_ids[off + bi];
                    const int32_t lpos = last_accepted_pos[off + bi];
                    const int32_t bonus = bonus_tokens[off + bi];
                    d_bonus[bi] = bonus;
                    const uint32_t r0 = bi * Dsv41Topology::kDsparkBlockSize;
                    d_in[r0 + 0u] = bonus;
                    for (uint32_t k = 1u; k < Dsv41Topology::kDsparkBlockSize; ++k) {
                        d_in[r0 + k] = Dsv41Topology::kDsparkNoiseToken;
                    }
                    for (uint32_t k = 0; k < Dsv41Topology::kDsparkBlockSize; ++k) {
                        d_pos[r0 + k] = std::min<int32_t>(lpos + 1 + static_cast<int32_t>(k),
                                                          static_cast<int32_t>(max_rope_seq_ - 1u));
                        d_slots[2u * (r0 + k) + 0u] = static_cast<int32_t>(Dsv41Topology::kWindowRingDepth + k);
                        d_slots[2u * (r0 + k) + 1u] = sid;
                        fill_mtp_mask_row(lpos, d_mask.data() + size_t(r0 + k) * Dsv41Topology::kWindowBufCap);
                    }
                }

                const bool use_mtp_bslot =
                    (mbr.mme.has_mtp_bslot_mla && B <= mbr.mme.bslot_B && mbr.bslot_gather[0] != nullptr);
                std::array<int32_t, 32> mtp_bslot_ids{};
                if (use_mtp_bslot) {
                    const uint32_t Bm = mbr.mme.bslot_B;
                    for (uint32_t bi = 0; bi < Bm; ++bi) {
                        mtp_bslot_ids[bi] = (bi < B) ? draft_slot_ids[off + bi] : draft_slot_ids[off];
                    }
                    for (uint32_t bi = B; bi < Bm; ++bi) {
                        const uint32_t r0 = bi * Dsv41Topology::kDsparkBlockSize;
                        for (uint32_t k = 0; k < Dsv41Topology::kDsparkBlockSize; ++k) {
                            d_mask[size_t(r0 + k) * Dsv41Topology::kWindowBufCap] = kBf16Zero;
                        }
                    }
                }

                const bool use_mtp_rmw = (mbr.ffn_prep_rmw[0] != nullptr && mbr.plan_moe_finalize_rmw != nullptr);
                if (use_mtp_rmw) {
                    kick_decode_rmw_patch_async((2u << 28) | (1u << 27) | 0u);
                }

                std::vector<DirectRuntime::UploadSpan> mtp_ups = {
                    {d_in.data(), token_ids_hbm_.addr(), d_in.size() * sizeof(int32_t)},
                    {d_pos.data(), mtp_pos_hbm_.addr(), d_pos.size() * sizeof(int32_t)},
                    {d_slots.data(), mtp_kv_slots_hbm_.addr(), d_slots.size() * sizeof(int32_t)},
                    {d_mask.data(), mtp_mask_hbm_.addr(), d_mask.size() * sizeof(uint16_t)},
                    {d_bonus.data(), mtp_markov_toks_hbm_.addr(), d_bonus.size() * sizeof(int32_t)},
                };
                if (use_mtp_bslot) {
                    mtp_ups.push_back({mtp_bslot_ids.data(), mtp_bslot_ids_hbm_.addr(), size_t(mbr.mme.bslot_B) * sizeof(int32_t)});
                }
                rt_->upload_batch_sync(mtp_ups);
                if (use_mtp_rmw) {
                    submit_decode_rmw_patch_async();
                }

                std::vector<DirectPlan*> hg_chain;
                hg_chain.reserve(B + 16u);
                for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers; ++st) {
                    const auto t_mtp = std::chrono::steady_clock::now();
                    if (use_mtp_bslot) {
                        // MTP-Chain: ENTIRE MTP stage (prep + 1x SRAM KV gather + 4x zero-patch bslot MLA + FFN prep) in ONE run_chain!
                        hg_chain.clear();
                        hg_chain.push_back((st == 0u) ? mbr.plan_embed.get() : mbr.plan_post_ffn.get());
                        hg_chain.push_back(mbr.attn_prep[st].get());
                        hg_chain.push_back(mbr.bslot_gather[st].get());
                        for (uint32_t hg = 0; hg < 4u; ++hg) {
                            hg_chain.push_back(mbr.attn_hg_q[st][hg].get());
                            hg_chain.push_back(mbr.bslot_mla[st][hg].get());
                            hg_chain.push_back(mbr.attn_hg_o[st][hg].get());
                        }
                        hg_chain.push_back(use_mtp_rmw ? mbr.ffn_prep_rmw[st].get() : mbr.ffn[st].get());
                        (void)rt_->run_chain(hg_chain);
                        if (use_mtp_rmw) {
                            run_mtp_rmw_moe_layer(mbr, st, need_rows);
                        }
                    } else {
                        const auto& mlw = resident_.weights.mtp.at(st).block;
                        for (uint32_t hg = 0; hg < 4u; ++hg) {
                            hg_chain.clear();
                            if (hg == 0u) {
                                hg_chain.push_back((st == 0u) ? mbr.plan_embed.get() : mbr.plan_post_ffn.get());
                                hg_chain.push_back(mbr.attn_prep[st].get());
                            }
                            hg_chain.push_back(mbr.attn_hg_q[st][hg].get());
                            const uint64_t sink_a = mlw.attn_sink.addr + uint64_t(hg) * Dsv41Dims::N_LOCAL_HEADS * 4ull;
                            for (uint32_t bi = 0; bi < B; ++bi) {
                                DirectPlan& pm = *mtp_mla_slot_pool_[bi];
                                const uint64_t r0 = uint64_t(bi) * Dsv41Topology::kDsparkBlockSize;
                                const uint64_t qo_off = r0 * Dsv41Dims::QB_DIM * 2ull;
                                pm.patch_addr(TAG_SLOT_Q, q_all_hbm_.addr() + qo_off);
                                pm.patch_addr(TAG_SLOT_O, o_bf16_hbm_.addr() + qo_off);
                                pm.patch_addr(TAG_WIN_KV, mtp_win_slot_addr(st, draft_slot_ids[off + bi]));
                                pm.patch_addr(TAG_SLOT_WIN_MASK,
                                              mtp_mask_hbm_.addr() + r0 * Dsv41Topology::kWindowBufCap * 2ull);
                                pm.patch_addr(TAG_SLOT_ROPE_POS, mtp_pos_hbm_.addr() + r0 * 4ull);
                                pm.patch_addr(TAG_SLOT_ATTN_SINK, sink_a);
                                hg_chain.push_back(&pm);
                            }
                            hg_chain.push_back(mbr.attn_hg_o[st][hg].get());
                            if (hg == 3u) {
                                hg_chain.push_back(use_mtp_rmw ? mbr.ffn_prep_rmw[st].get() : mbr.ffn[st].get());
                            }
                            (void)rt_->run_chain(hg_chain);
                        }
                        if (use_mtp_rmw) {
                            run_mtp_rmw_moe_layer(mbr, st, need_rows);
                        }
                    }
                    add_prof(profile_.mtp_3l_ms, t_mtp);

                    if (hccl_) {
                        const auto t_hc = std::chrono::steady_clock::now();
                        if (use_fast_ar_for(mbr.R)) {
                            fast_ar_all_reduce_bf16(size_t(need_rows) * Dsv41Dims::H);
                        } else {
                            hccl_->all_reduce_bf16(comm_send_hbm_.addr(), comm_recv_hbm_.addr(), size_t(need_rows) * Dsv41Dims::H, true);
                        }
                        add_prof(profile_.hccl_ms, t_hc);
                    }
                }

                {
                    const auto t_dh = std::chrono::steady_clock::now();
                    std::array<DirectPlan*, 2> tail_chain = {mbr.plan_post_ffn.get(), mbr.plan_draft_head.get()};
                    (void)rt_->run_chain(tail_chain);
                    add_prof(profile_.mtp_3l_ms, t_dh);
                }

                {
                    const auto t_mk = std::chrono::steady_clock::now();
                    if (any_stoch_in_range(off, B)) {
                        // Decode: True p/q stochastic Markov drafting for T > 0 batches!
                        const auto& mk_stoch = get_or_build_markov_stoch_chain(B_mk);
                        std::vector<int32_t> cur_toks = d_bonus;
                        rt_->upload_sync(cur_toks.data(), mtp_markov_tok_hbm_.addr(), cur_toks.size() * sizeof(int32_t));
                        const uint64_t dl_bytes = uint64_t(B) * Dsv41Topology::kDraftVocab * sizeof(uint16_t);
                        for (uint32_t step_k = 0; step_k < Dsv41Topology::kDsparkBlockSize; ++step_k) {
                            (void)mk_stoch[step_k]->run();
                            rt_->download_pinned_sync(mtp_markov_bias_hbm_.addr(), mtp_markov_comb_host_, dl_bytes);
                            const uint16_t* comb_base = mtp_markov_comb_host_.as<uint16_t>();
                            for (uint32_t bi = 0; bi < B; ++bi) {
                                const SamplingOptions opt_b =
                                    (slot_sampling && off + bi < slot_sampling->size())
                                        ? (*slot_sampling)[off + bi]
                                        : SamplingOptions{};
                                const uint64_t dpos = static_cast<uint64_t>(
                                    std::max<int32_t>(0, last_accepted_pos[off + bi] + 1 + static_cast<int32_t>(step_k)));
                                DraftDist dd = sample_draft_shortlist_bf16(
                                    comb_base + size_t(bi) * Dsv41Topology::kDraftVocab,
                                    Dsv41Topology::kDraftVocab,
                                    draft_vocab_ids_host_.data(),
                                    opt_b,
                                    dpos);
                                out_drafts[off + bi][step_k] = dd.sampled_token;
                                cur_toks[bi] = dd.sampled_token;
                                if (out_dists) (*out_dists)[off + bi][step_k] = std::move(dd);
                            }
                            if (step_k + 1u < Dsv41Topology::kDsparkBlockSize) {
                                rt_->upload_sync(cur_toks.data(), mtp_markov_tok_hbm_.addr(), cur_toks.size() * sizeof(int32_t));
                            }
                        }
                    } else {
                        const auto& mk_plans = get_or_build_markov_chain(B_mk);
                        std::array<DirectPlan*, Dsv41Topology::kDsparkBlockSize> mk_chain = {
                            mk_plans[0].get(),
                            mk_plans[1].get(),
                            mk_plans[2].get(),
                            mk_plans[3].get(),
                            mk_plans[4].get(),
                        };
                        (void)rt_->run_chain(mk_chain);

                        std::array<int32_t, Dsv41Topology::kDsparkBlockSize * 64u> toks_buf{};
                        rt_->download_sync(mtp_markov_toks_hbm_.addr() + 256ull, toks_buf.data(), sizeof(toks_buf));
                        for (uint32_t bi = 0; bi < B; ++bi) {
                            for (uint32_t step_k = 0; step_k < Dsv41Topology::kDsparkBlockSize; ++step_k) {
                                out_drafts[off + bi][step_k] = toks_buf[step_k * 64u + bi];
                            }
                        }
                    }
                    add_prof(profile_.markov_32k_ms, t_mk);
                }
            }
            return;
        }
    }

    MtpBucketRuntime& mbr = *mtp_buckets_.at(Dsv41Topology::kDsparkBlockSize);

    for (size_t i = 0; i < draft_slot_ids.size(); ++i) {
        const int32_t sid = draft_slot_ids[i];
        const int32_t lpos = last_accepted_pos[i];
        const int32_t bonus = bonus_tokens[i];

        // 1. Draft input block: [bonus, noise, noise, noise, noise] at positions lpos+1 .. lpos+5
        std::array<int32_t, 5> d_in = {
            bonus,
            Dsv41Topology::kDsparkNoiseToken,
            Dsv41Topology::kDsparkNoiseToken,
            Dsv41Topology::kDsparkNoiseToken,
            Dsv41Topology::kDsparkNoiseToken,
        };
        std::array<int32_t, 5> d_pos{};
        std::array<int32_t, 10> d_slots{};
        std::vector<uint16_t> d_mask(5u * Dsv41Topology::kWindowBufCap, kBf16NegInf);
        for (uint32_t k = 0; k < 5u; ++k) {
            d_pos[k] = std::min<int32_t>(lpos + 1 + static_cast<int32_t>(k), static_cast<int32_t>(max_rope_seq_ - 1u));
            d_slots[2u * k + 0u] = static_cast<int32_t>(Dsv41Topology::kWindowRingDepth + k);
            d_slots[2u * k + 1u] = sid;
            fill_mtp_mask_row(lpos, d_mask.data() + size_t(k) * Dsv41Topology::kWindowBufCap);
        }

        // Upload ALL MTP step metadata + initial Markov seed token (`bonus`) in ONE batched PDMA sync!
        const std::array<DirectRuntime::UploadSpan, 5> mtp_ups = {{
            {d_in.data(), token_ids_hbm_.addr(), sizeof(d_in)},
            {d_pos.data(), mtp_pos_hbm_.addr(), sizeof(d_pos)},
            {d_slots.data(), mtp_kv_slots_hbm_.addr(), sizeof(d_slots)},
            {d_mask.data(), mtp_mask_hbm_.addr(), d_mask.size() * sizeof(uint16_t)},
            {&bonus, mtp_markov_toks_hbm_.addr(), sizeof(int32_t)},
        }};
        rt_->upload_batch_sync(mtp_ups);

        // Cache per-slot MTP window pointers across steps -> 0 flush_patches syncs in steady-state decode!
        if (sid != mbr.last_draft_slot) {
            std::array<DirectPlan*, 6> to_flush{};
            for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers; ++st) {
                const uint64_t win_addr = mtp_win_slot_addr(st, sid);
                mbr.attn_hg01[st]->patch_addr(TAG_WIN_KV, win_addr);
                mbr.attn_hg23[st]->patch_addr(TAG_WIN_KV, win_addr);
                to_flush[2u * st + 0u] = mbr.attn_hg01[st].get();
                to_flush[2u * st + 1u] = mbr.attn_hg23[st].get();
            }
            rt_->flush_patches(to_flush);
            mbr.last_draft_slot = sid;
        }

        // 2. Chained 3-Layer MTP (Embed -> 3x [64-head Attn + Sharded FFN + PostFFN] -> Draft Head 32K)
        const bool use_mtp_rmw = (mbr.ffn_prep_rmw[0] != nullptr && mbr.plan_moe_finalize_rmw != nullptr);
        if (use_mtp_rmw) {
            kick_decode_rmw_patch_async((2u << 28) | (1u << 27) | 0u);
            submit_decode_rmw_patch_async();
        }
        if (!hccl_) {
            // 1-card: execute in chained hardware-pipelined run_chain
            const auto t_mtp = std::chrono::steady_clock::now();
            if (use_mtp_rmw) {
                for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers; ++st) {
                    DirectPlan* pre = (st == 0) ? mbr.plan_embed.get() : mbr.plan_post_ffn.get();
                    std::array<DirectPlan*, 5> stage_chain = {
                        pre,
                        mbr.attn_prep[st].get(),
                        mbr.attn_hg01[st].get(),
                        mbr.attn_hg23[st].get(),
                        mbr.ffn_prep_rmw[st].get(),
                    };
                    (void)rt_->run_chain(stage_chain);
                    run_mtp_rmw_moe_layer(mbr, st, mbr.R);
                }
                std::array<DirectPlan*, 2> tail_chain = {mbr.plan_post_ffn.get(), mbr.plan_draft_head.get()};
                (void)rt_->run_chain(tail_chain);
            } else {
                std::array<DirectPlan*, 17> full_mtp = {
                    mbr.plan_embed.get(),
                    mbr.attn_prep[0].get(), mbr.attn_hg01[0].get(), mbr.attn_hg23[0].get(), mbr.ffn[0].get(), mbr.plan_post_ffn.get(),
                    mbr.attn_prep[1].get(), mbr.attn_hg01[1].get(), mbr.attn_hg23[1].get(), mbr.ffn[1].get(), mbr.plan_post_ffn.get(),
                    mbr.attn_prep[2].get(), mbr.attn_hg01[2].get(), mbr.attn_hg23[2].get(), mbr.ffn[2].get(), mbr.plan_post_ffn.get(),
                    mbr.plan_draft_head.get(),
                };
                (void)rt_->run_chain(full_mtp);
            }
            add_prof(profile_.mtp_3l_ms, t_mtp);
        } else {
            // 4-card: fuse every consecutive non-HCCL segment into 4 chained launches around the 3 FFN AllReduces!
            for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers; ++st) {
                const auto t_mtp = std::chrono::steady_clock::now();
                DirectPlan* pre = (st == 0) ? mbr.plan_embed.get() : mbr.plan_post_ffn.get();
                std::array<DirectPlan*, 5> stage_chain = {
                    pre,
                    mbr.attn_prep[st].get(),
                    mbr.attn_hg01[st].get(),
                    mbr.attn_hg23[st].get(),
                    use_mtp_rmw ? mbr.ffn_prep_rmw[st].get() : mbr.ffn[st].get(),
                };
                (void)rt_->run_chain(stage_chain);
                if (use_mtp_rmw) {
                    run_mtp_rmw_moe_layer(mbr, st, mbr.R);
                }
                add_prof(profile_.mtp_3l_ms, t_mtp);

                const auto t_hc = std::chrono::steady_clock::now();
                if (use_fast_ar_for(mbr.R)) {
                    fast_ar_all_reduce_bf16(size_t(mbr.R) * Dsv41Dims::H);
                } else {
                    hccl_->all_reduce_bf16(comm_send_hbm_.addr(), comm_recv_hbm_.addr(), size_t(mbr.R) * Dsv41Dims::H, true);
                }
                add_prof(profile_.hccl_ms, t_hc);
            }
            const auto t_dh = std::chrono::steady_clock::now();
            std::array<DirectPlan*, 2> tail_chain = {mbr.plan_post_ffn.get(), mbr.plan_draft_head.get()};
            (void)rt_->run_chain(tail_chain);
            add_prof(profile_.mtp_3l_ms, t_dh);
        }

        // 3. 5-step Markov bigram decoding (True p/q stochastic + S=6 Top-2 root tree for both greedy & T > 0!)
        {
            const auto t_mk = std::chrono::steady_clock::now();
            const bool is_stoch = any_stoch_in_range(i, 1u);
            const bool can_tree =
                (out_tree_plan != nullptr && enable_dspark_tree_ && draft_slot_ids.size() == 1u &&
                 !enable_kv_offload_ && !draft_vocab_ids_host_.empty() &&
                 lpos >= 0 && uint32_t(lpos + 8) <= Dsv41Topology::kCompTileW);
            if (is_stoch) {
                const auto& mk_stoch = get_or_build_markov_stoch_chain(1u);
                SamplingOptions opt_i = (slot_sampling && i < slot_sampling->size()) ? (*slot_sampling)[i] : SamplingOptions{};
                int32_t cur_tok = bonus;
                rt_->upload_sync(&cur_tok, mtp_markov_tok_hbm_.addr(), sizeof(int32_t));
                const uint64_t dl_bytes = uint64_t(Dsv41Topology::kDraftVocab) * sizeof(uint16_t);
                std::array<DraftDist, Dsv41Topology::kDsparkBlockSize> lin_dists{};
                for (uint32_t step_k = 0; step_k < Dsv41Topology::kDsparkBlockSize; ++step_k) {
                    (void)mk_stoch[step_k]->run();
                    rt_->download_pinned_sync(mtp_markov_bias_hbm_.addr(), mtp_markov_comb_host_, dl_bytes);
                    const uint64_t dpos = static_cast<uint64_t>(
                        std::max<int32_t>(0, lpos + 1 + static_cast<int32_t>(step_k)));
                    DraftDist dd = sample_draft_shortlist_bf16(
                        mtp_markov_comb_host_.as<uint16_t>(),
                        Dsv41Topology::kDraftVocab,
                        draft_vocab_ids_host_.data(),
                        opt_i,
                        dpos);
                    out_drafts[i][step_k] = dd.sampled_token;
                    cur_tok = dd.sampled_token;
                    lin_dists[step_k] = std::move(dd);
                    if (step_k + 1u < Dsv41Topology::kDsparkBlockSize) {
                        rt_->upload_sync(&cur_tok, mtp_markov_tok_hbm_.addr(), sizeof(int32_t));
                    }
                }
                if (can_tree) {
                    const DraftDist& root = lin_dists[0];
                    const int32_t a0_tok = root.sampled_token;
                    int32_t b0_tok = -1;
                    double b0_prob = 0.0;
                    if (root.top1_token != a0_tok && root.top1_token >= 0) {
                        b0_tok = root.top1_token;
                        b0_prob = root.top1_prob;
                    } else if (root.top2_token != a0_tok && root.top2_token >= 0) {
                        b0_tok = root.top2_token;
                        b0_prob = root.top2_prob;
                    }
                    if (root.top1_prob < dspark_tree_thresh_ && b0_tok >= 0 && b0_prob >= dspark_tree_min_b2_) {
                        rt_->upload_sync(&b0_tok, mtp_markov_tok_hbm_.addr(), sizeof(int32_t));
                        (void)mk_stoch[1]->run();
                        rt_->download_pinned_sync(mtp_markov_bias_hbm_.addr(), mtp_markov_comb_host_, dl_bytes);
                        const uint64_t b1_pos = static_cast<uint64_t>(std::max<int32_t>(0, lpos + 2));
                        DraftDist b1_dist = sample_draft_shortlist_bf16(
                            mtp_markov_comb_host_.as<uint16_t>(),
                            Dsv41Topology::kDraftVocab,
                            draft_vocab_ids_host_.data(),
                            opt_i,
                            b1_pos);
                        *out_tree_plan = build_dspark_tree_plan(
                            bonus, lin_dists, &b1_dist, dspark_tree_thresh_, dspark_tree_min_b2_);
                    }
                }
                if (out_dists) (*out_dists)[i] = std::move(lin_dists);
            } else if (can_tree) {
                // Ultra-fast 1-download Greedy S=6 Top-2 Root Tree:
                // Only downloads step 0 logits (64 KiB) to inspect root top-1/top-2 confidence; steps 1..4 stay on-device!
                const auto& mk_stoch = get_or_build_markov_stoch_chain(1u);
                const uint64_t dl_bytes = uint64_t(Dsv41Topology::kDraftVocab) * sizeof(uint16_t);
                int32_t cur_tok = bonus;
                rt_->upload_sync(&cur_tok, mtp_markov_tok_hbm_.addr(), sizeof(int32_t));
                (void)mk_stoch[0]->run();
                rt_->download_pinned_sync(mtp_markov_bias_hbm_.addr(), mtp_markov_comb_host_, dl_bytes);
                DraftDist root = sample_draft_shortlist_bf16(
                    mtp_markov_comb_host_.as<uint16_t>(),
                    Dsv41Topology::kDraftVocab,
                    draft_vocab_ids_host_.data(),
                    SamplingOptions{1.0f, 1.0f, 0, 0},
                    static_cast<uint64_t>(std::max<int32_t>(0, lpos + 1)));
                root.sampled_token = root.top1_token;
                out_drafts[i][0] = root.top1_token;

                const bool do_branch =
                    (root.top1_prob < dspark_tree_thresh_ && root.top2_token >= 0 &&
                     root.top2_token != root.top1_token && root.top2_prob >= dspark_tree_min_b2_);
                if (do_branch) {
                    rt_->upload_sync(&root.top1_token, mtp_markov_toks_hbm_.addr() + 256ull, sizeof(int32_t));
                    std::array<DirectPlan*, 2> tk_ch = {markov_plans_b1_[1].get(), markov_plans_b1_[2].get()};
                    (void)rt_->run_chain(tk_ch);
                    std::array<int32_t, 2u * 64u> tk_buf{};
                    rt_->download_sync(mtp_markov_toks_hbm_.addr() + 512ull, tk_buf.data(), sizeof(tk_buf));
                    const int32_t d1 = tk_buf[0];
                    const int32_t d2 = tk_buf[64];

                    rt_->upload_sync(&root.top2_token, mtp_markov_toks_hbm_.addr() + 256ull, sizeof(int32_t));
                    (void)markov_plans_b1_[1]->run();
                    int32_t b1 = 0;
                    rt_->download_sync(mtp_markov_toks_hbm_.addr() + 512ull, &b1, sizeof(int32_t));

                    std::array<DraftDist, Dsv41Topology::kDsparkBlockSize> lin_dists{};
                    lin_dists[0] = root;
                    lin_dists[1].sampled_token = d1;
                    lin_dists[2].sampled_token = d2;
                    DraftDist b1_dist{};
                    b1_dist.sampled_token = b1;
                    *out_tree_plan = build_dspark_tree_plan(
                        bonus, lin_dists, &b1_dist, dspark_tree_thresh_, dspark_tree_min_b2_);
                    out_drafts[i][1] = d1;
                    out_drafts[i][2] = d2;
                    out_drafts[i][3] = d2;
                    out_drafts[i][4] = d2;
                } else {
                    rt_->upload_sync(&root.top1_token, mtp_markov_toks_hbm_.addr() + 256ull, sizeof(int32_t));
                    std::array<DirectPlan*, 4> mk_tail = {
                        markov_plans_b1_[1].get(),
                        markov_plans_b1_[2].get(),
                        markov_plans_b1_[3].get(),
                        markov_plans_b1_[4].get(),
                    };
                    (void)rt_->run_chain(mk_tail);
                    std::array<int32_t, 4u * 64u> toks_buf{};
                    rt_->download_sync(mtp_markov_toks_hbm_.addr() + 512ull, toks_buf.data(), sizeof(toks_buf));
                    for (uint32_t k = 0; k < 4u; ++k) {
                        out_drafts[i][1u + k] = toks_buf[k * 64u];
                    }
                }
            } else {
                std::array<DirectPlan*, Dsv41Topology::kDsparkBlockSize> mk_chain = {
                    markov_plans_b1_[0].get(),
                    markov_plans_b1_[1].get(),
                    markov_plans_b1_[2].get(),
                    markov_plans_b1_[3].get(),
                    markov_plans_b1_[4].get(),
                };
                (void)rt_->run_chain(mk_chain);

                std::array<int32_t, Dsv41Topology::kDsparkBlockSize * 64u> toks_buf{};
                rt_->download_sync(mtp_markov_toks_hbm_.addr() + 256ull, toks_buf.data(), sizeof(toks_buf));
                for (uint32_t step_k = 0; step_k < Dsv41Topology::kDsparkBlockSize; ++step_k) {
                    out_drafts[i][step_k] = toks_buf[step_k * 64u];
                }
            }
            add_prof(profile_.markov_32k_ms, t_mk);
        }
    }
}

void Dsv41FullEngine::prefill(int32_t slot_id,
                              const int32_t* token_ids,
                              uint32_t n_tokens,
                              uint32_t start_pos,
                              const Ep4DirectSamplingParams* sampling,
                              int32_t* out_first_token,
                              int32_t* out_next_draft,
                              uint32_t* io_n_draft) {
    validate_slot_id(slot_id);
    if (!token_ids || n_tokens == 0 || !out_first_token) {
        throw std::invalid_argument("Dsv41FullEngine::prefill: invalid arguments");
    }
    const uint32_t cap_s = slot_kv_cap(slot_id);
    if (start_pos + n_tokens > cap_s) {
        throw std::runtime_error("Dsv41FullEngine::prefill: sequence length " +
                                 std::to_string(start_pos + n_tokens) + " exceeds allocated slot[" +
                                 std::to_string(slot_id) + "] cap " + std::to_string(cap_s));
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto& st = slots_[static_cast<size_t>(slot_id)];
    st.active = true;
    if (start_pos == 0) {
        st.engram_history.clear();
        st.pending_dspark_draft.clear();
        st.pending_dspark_dists.clear();
        st.pending_tree_plan = DsparkTreePlan{};
    }

    SamplingOptions opt{};
    if (sampling) {
        opt.temperature = sampling->temperature;
        opt.top_p = sampling->top_p;
        opt.top_k = sampling->top_k;
        opt.seed = sampling->seed;
    }

    // Cap decode-bucket prefill tail chunks to <= 16 rows so every single-slot Span lands in R in {1, 6, 16}
    // (which always compile full K6 scoring/emit/sel512 plans, crucial for >1K prefix-cache suffix tails!).
    const uint32_t max_chunk = std::min<uint32_t>(available_buckets_.back(), 16u);
    int32_t first_tok = 0;

    static const bool enable_cp_pad = []() {
        const char* e = std::getenv("EP4_DIRECT_CP_PAD");
        return !(e && *e && std::strcmp(e, "0") == 0);
    }();
    static const uint32_t cp_pad_min_len_env = []() -> uint32_t {
        if (const char* e = std::getenv("EP4_DIRECT_CP_PAD_MIN_LEN"); e && *e) {
            return static_cast<uint32_t>(std::max(512, std::atoi(e)));
        }
        return 1024u;
    }();
    static const uint32_t cp_pad_min_tail_env = []() -> uint32_t {
        if (const char* e = std::getenv("EP4_DIRECT_CP_PAD_MIN_TAIL"); e && *e) {
            return static_cast<uint32_t>(std::max(176, std::atoi(e)));
        }
        return 512u;
    }();

    uint32_t off = 0;
    while (off < n_tokens) {
        const uint32_t rem = n_tokens - off;
        const uint32_t cur_pos = start_pos + off;
        if (!enable_kv_offload_ && cp4_rt_ && (cur_pos % 2u) == 0u) {
            constexpr uint32_t cp_w = 4u;
            constexpr uint32_t cp_min_rd = cp_w * Cp4SramLayout::kSliceR;        // 2048
            constexpr uint32_t cp_max_g = cp_w * Cp4SramLayout::kMaxTpPerRank;   // 16384
            const uint32_t cp_min_len = std::max<uint32_t>(cp4_min_len_, cp_min_rd);
            uint32_t take_real = 0u;
            uint32_t round_toks = 0u;
            if (rem >= cp_max_g) {
                take_real = cp_max_g;
                round_toks = cp_max_g;
            } else {
                const uint32_t full_rd = (rem / cp_min_rd) * cp_min_rd;
                const uint32_t tail = rem - full_rd;
                const bool want_pad =
                    enable_cp_pad &&
                    ((full_rd == 0u && rem >= cp_pad_min_len_env) ||
                     (full_rd > 0u && tail >= cp_pad_min_tail_env));
                if (want_pad) {
                    uint32_t cand_real = rem;
                    uint32_t pad_rd = ((cand_real + cp_min_rd - 1u) / cp_min_rd) * cp_min_rd;
                    const uint32_t tp_cand = pad_rd / cp_w;
                    if (cand_real >= Dsv41Topology::kWindowRingDepth) {
                        const uint32_t owner_loc_cnt = ((cand_real - 1u) % tp_cand) + 1u;
                        if (owner_loc_cnt < Dsv41Topology::kWindowRingDepth) {
                            cand_real -= owner_loc_cnt;
                            pad_rd = ((cand_real + cp_min_rd - 1u) / cp_min_rd) * cp_min_rd;
                        }
                    }
                    if (cand_real >= Dsv41Topology::kWindowRingDepth &&
                        pad_rd <= cp_max_g &&
                        cur_pos + pad_rd <= cap_s) {
                        take_real = cand_real;
                        round_toks = pad_rd;
                    }
                }
                if (take_real == 0u && rem >= cp_min_len && full_rd > 0u) {
                    take_real = full_rd;
                    round_toks = full_rd;
                }
            }
            if (take_real > 0u && round_toks > 0u) {
                const uint32_t tp = round_toks / cp_w;
                const bool is_last_chunk = (off + take_real == n_tokens);
                const bool need_mtp_seed = (off + take_real + Dsv41Topology::kWindowRingDepth > n_tokens);
                run_prefill_cp4_round(slot_id,
                                      token_ids + off,
                                      tp,
                                      cur_pos,
                                      /*compute_logits=*/is_last_chunk,
                                      /*seed_mtp=*/need_mtp_seed,
                                      opt,
                                      first_tok,
                                      /*n_real_tokens=*/take_real);
                off += take_real;
                continue;
            }
        }
        if (prefill_rt_ && rem >= 128u) {
            const uint32_t chunk = std::min<uint32_t>(rem, PrefillMacroSramLayout::kMaxMacro);
            const bool is_last_chunk = (off + chunk == n_tokens);
            const bool need_mtp_seed = (off + chunk + Dsv41Topology::kWindowRingDepth > n_tokens);
            run_prefill_macro_chunk(slot_id,
                                    token_ids + off,
                                    chunk,
                                    start_pos + off,
                                    /*compute_logits=*/is_last_chunk,
                                    /*seed_mtp=*/need_mtp_seed,
                                    opt,
                                    first_tok);
            off += chunk;
        } else {
            const uint32_t chunk = std::min<uint32_t>(max_chunk, rem);
            const bool is_last_chunk = (off + chunk == n_tokens);
            const bool need_mtp_seed = (off + chunk + Dsv41Topology::kWindowRingDepth > n_tokens);
            std::vector<BatchRowSpec> rows(chunk);
            for (uint32_t i = 0; i < chunk; ++i) {
                rows[i] = {slot_id, static_cast<int32_t>(start_pos + off + i), token_ids[off + i], true};
            }
            std::vector<SamplingOptions> row_opt(chunk);
            if (is_last_chunk) row_opt[chunk - 1u] = opt;
            std::vector<int32_t> toks;
            run_backbone_forward(rows, /*compute_logits=*/is_last_chunk, /*seed_mtp=*/need_mtp_seed, row_opt, toks);
            if (is_last_chunk && !toks.empty()) {
                first_tok = toks.back();
            }
            off += chunk;
        }
    }

    st.seq_len = start_pos + n_tokens;
    *out_first_token = first_tok;

    // Optional initial DSpark draft block (clamped to remaining slot KV room)!
    if (out_next_draft && io_n_draft && *io_n_draft > 0) {
        if (!available_mtp_buckets_.empty() && st.seq_len < cap_s) {
            std::vector<std::array<int32_t, Dsv41Topology::kDsparkBlockSize>> drafts;
            std::vector<SamplingOptions> opt_v = {opt};
            std::vector<std::array<DraftDist, Dsv41Topology::kDsparkBlockSize>> dists;
            DsparkTreePlan init_tree{};
            run_dspark_draft({slot_id}, {static_cast<int32_t>(st.seq_len - 1u)}, {first_tok}, drafts, &opt_v, &dists, &init_tree);
            const uint32_t room = cap_s - st.seq_len;
            const uint32_t n_copy = std::min<uint32_t>(
                std::min<uint32_t>(*io_n_draft, Dsv41Topology::kDsparkBlockSize), room);
            for (uint32_t k = 0; k < n_copy; ++k) out_next_draft[k] = drafts[0][k];
            *io_n_draft = n_copy;
            st.pending_dspark_draft.assign(drafts[0].begin(), drafts[0].begin() + n_copy);
            st.pending_dspark_dists.clear();
            st.pending_tree_plan = DsparkTreePlan{};
            if (opt.temperature > 0.0f && !dists.empty()) {
                st.pending_dspark_dists.assign(dists[0].begin(), dists[0].begin() + n_copy);
            }
            if (n_copy == Dsv41Topology::kDsparkBlockSize && init_tree.is_branched) {
                st.pending_tree_plan = std::move(init_tree);
            }
        } else {
            *io_n_draft = 0;
            st.pending_dspark_draft.clear();
            st.pending_dspark_dists.clear();
            st.pending_tree_plan = DsparkTreePlan{};
        }
    }

    last_step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Dsv41FullEngine::decode_step(const Ep4DirectDecodeSlot* slots_in,
                                  uint32_t n_slots,
                                  Ep4DirectDecodeOut* out_results) {
    if (!slots_in || !out_results || n_slots == 0) {
        throw std::invalid_argument("Dsv41FullEngine::decode_step: invalid arguments");
    }

    const auto t0 = std::chrono::steady_clock::now();
    struct ProfGuard {
        bool& flag;
        bool prev;
        explicit ProfGuard(bool& f) : flag(f), prev(f) { flag = true; }
        ~ProfGuard() { flag = prev; }
    } prof_guard(in_decode_profile_);

    struct SlotPlanInfo {
        int32_t slot_id = 0;
        int32_t pos = 0;
        uint32_t row_beg = 0;
        std::vector<int32_t> draft_toks;
        std::vector<DraftDist> draft_dists;
        SamplingOptions sampling{};
        bool use_dspark_next = false;
    };

    const char* ext_skip_env = std::getenv("EP4_DIRECT_EXT_SKIP_DSPARK");
    const bool ext_skip_dspark = (ext_skip_env != nullptr && *ext_skip_env != '\0' && std::strcmp(ext_skip_env, "0") != 0);

    std::vector<SlotPlanInfo> infos(n_slots);
    std::vector<BatchRowSpec> rows;
    std::vector<SamplingOptions> row_opt;

    DsparkTreePlan active_tree_plan{};
    bool use_tree_this_step = false;
    if (n_slots == 1u && enable_dspark_tree_ && !enable_kv_offload_) {
        const auto& s0 = slots_in[0];
        validate_slot_id(s0.slot_id);
        const auto& st0 = slots_[static_cast<size_t>(s0.slot_id)];
        if (s0.draft_tokens == nullptr && s0.n_draft == 0 &&
            st0.pending_tree_plan.is_branched && st0.pending_tree_plan.n_rows == DsparkTreePlan::kMaxRows &&
            st0.pending_tree_plan.tokens[0] == s0.anchor_token && s0.pos >= 0 &&
            uint32_t(s0.pos + 7) <= Dsv41Topology::kCompTileW &&
            uint32_t(s0.pos + 7) <= slot_kv_cap(s0.slot_id)) {
            active_tree_plan = st0.pending_tree_plan;
            use_tree_this_step = true;
        }
    }

    for (uint32_t i = 0; i < n_slots; ++i) {
        const auto& s = slots_in[i];
        validate_slot_id(s.slot_id);
        if (s.pos < 0 || s.n_draft < 0 || static_cast<uint32_t>(s.n_draft) > max_draft_tokens_) {
            throw std::invalid_argument("Dsv41FullEngine::decode_step: invalid pos or n_draft");
        }
        auto& st = slots_[static_cast<size_t>(s.slot_id)];
        st.active = true;

        auto& info = infos[i];
        info.slot_id = s.slot_id;
        info.pos = s.pos;
        info.row_beg = static_cast<uint32_t>(rows.size());
        const bool caller_skip_dspark = (s.sampling.flags & EP4_DIRECT_SAMP_SKIP_DSPARK_NEXT) != 0u;
        if (s.draft_tokens != nullptr) {
            info.draft_toks.assign(s.draft_tokens, s.draft_tokens + s.n_draft);
            // Non-NULL with n_draft == 0 is explicit 0-draft mode (dspark=0 / high-batch);
            // Non-NULL with n_draft > 0 is external PromptLookup -> respect EP4_DIRECT_SAMP_SKIP_DSPARK_NEXT!
            info.use_dspark_next =
                (s.n_draft > 0 && !ext_skip_dspark && !caller_skip_dspark && !available_mtp_buckets_.empty());
        } else if (s.n_draft == 0) {
            // Caller passed draft_tokens == NULL & n_draft == 0 => use our pending DSpark drafts & q-dists if available!
            info.draft_toks = st.pending_dspark_draft;
            if (st.pending_dspark_dists.size() >= info.draft_toks.size() && !info.draft_toks.empty()) {
                info.draft_dists.assign(st.pending_dspark_dists.begin(),
                                        st.pending_dspark_dists.begin() + info.draft_toks.size());
            }
            info.use_dspark_next = (!caller_skip_dspark && !available_mtp_buckets_.empty());
        } else {
            info.use_dspark_next = false;
        }

        const uint32_t cap_s = slot_kv_cap(s.slot_id);
        if (static_cast<uint32_t>(s.pos) >= cap_s) {
            throw std::runtime_error("Dsv41FullEngine::decode_step: sequence exceeds slot[" +
                                     std::to_string(s.slot_id) + "] cap " + std::to_string(cap_s));
        }
        // Gracefully trim draft rows so a sequence approaching `cap_s` finishes up to `cap_s - 1` cleanly!
        const uint32_t max_draft_room = cap_s - 1u - static_cast<uint32_t>(s.pos);
        if (info.draft_toks.size() > max_draft_room) {
            info.draft_toks.resize(max_draft_room);
            if (info.draft_dists.size() > max_draft_room) info.draft_dists.resize(max_draft_room);
        }
        if (static_cast<uint32_t>(s.pos) + 1u + info.draft_toks.size() >= cap_s) {
            info.use_dspark_next = false;
        }

        SamplingOptions opt{};
        opt.temperature = s.sampling.temperature;
        opt.top_p = s.sampling.top_p;
        opt.top_k = s.sampling.top_k;
        opt.seed = s.sampling.seed;
        info.sampling = opt;

        if (use_tree_this_step && i == 0u) {
            for (uint32_t k = 0; k < active_tree_plan.n_rows; ++k) {
                rows.push_back({s.slot_id, s.pos + active_tree_plan.rel_pos[k], active_tree_plan.tokens[k], true});
                row_opt.push_back(opt);
            }
        } else {
            rows.push_back({s.slot_id, s.pos, s.anchor_token, true});
            row_opt.push_back(opt);
            for (size_t k = 0; k < info.draft_toks.size(); ++k) {
                rows.push_back({s.slot_id, s.pos + 1 + static_cast<int32_t>(k), info.draft_toks[k], true});
                row_opt.push_back(opt);
            }
        }
    }

    // Run 40L backbone across all packed rows (with 1 batched AllGather if any slot has T > 0!)
    std::vector<int32_t> target_toks;
    const uint16_t* ag_logits_ptr = nullptr;
    std::vector<float> row_maxes;
    run_backbone_forward(rows, /*compute_logits=*/true, /*seed_mtp=*/true, row_opt, target_toks, &ag_logits_ptr, &row_maxes,
                         use_tree_this_step ? &active_tree_plan : nullptr);

    // Speculative verification & emit results
    std::vector<int32_t> dspark_sids;
    std::vector<int32_t> dspark_lpos;
    std::vector<int32_t> dspark_bonus;
    std::vector<SamplingOptions> dspark_sampling;
    std::vector<uint32_t> dspark_out_idx;
    const uint32_t n_real_rows = static_cast<uint32_t>(rows.size());
    const uint32_t shard_v = resident_.weights.lm_head.part_vocab_size;

    for (uint32_t i = 0; i < n_slots; ++i) {
        const auto& info = infos[i];
        auto& out = out_results[i];
        std::memset(&out, 0, sizeof(out));
        out.slot_id = info.slot_id;

        const size_t n_d = info.draft_toks.size();
        SpecVerifyResult vr;
        if (use_tree_this_step && i == 0u) {
            const std::span<const int32_t> g_span(target_toks.data(), active_tree_plan.n_rows);
            vr = verify_speculative_tree_bf16(active_tree_plan,
                                              ag_logits_ptr,
                                              world_size_,
                                              n_real_rows,
                                              0u,
                                              shard_v,
                                              g_span,
                                              info.sampling,
                                              static_cast<uint64_t>(std::max<int32_t>(0, info.pos)),
                                              row_maxes.data());
            // If Branch B won on a tree step (winning_rows == {0, 4} or {0, 4, 5}), commit its scratch KV/idx_k/comp_state!
            if (vr.winning_rows.size() >= 2u && vr.winning_rows[1] == 4) {
                const int32_t sid = info.slot_id;
                const int32_t pos0 = info.pos;
                const uint32_t b_cnt = static_cast<uint32_t>(vr.n_accepted);
                auto& stb = slots_[static_cast<size_t>(sid)];
                if (engram_hasher_.initialized()) {
                    for (uint32_t k = 0u; k < b_cnt; ++k) {
                        const size_t p = static_cast<size_t>(pos0 + 1 + static_cast<int32_t>(k));
                        if (stb.engram_history.size() <= p) stb.engram_history.resize(p + 1u, EngramDims::kDeadToken);
                        stb.engram_history[p] = engram_hasher_.compress_token(active_tree_plan.tokens[4u + k]);
                    }
                }
                std::vector<DirectRuntime::CopySpan> ops;
                ops.reserve(128u);
                const uint64_t kv_row_b = uint64_t(Dsv41Dims::KV_DIM) * sizeof(uint16_t);
                const uint64_t st_row_b = uint64_t(Dsv41Dims::KV_DIM) * sizeof(float);
                const uint64_t ik_row_b = uint64_t(Dsv41Topology::kIdxHeadDim) * sizeof(uint16_t);
                for (uint32_t k = 0u; k < b_cnt; ++k) {
                    const uint64_t src_off = uint64_t(Dsv41Topology::kWindowRingDepth + k) * kv_row_b;
                    const uint64_t dst_off =
                        uint64_t(static_cast<uint32_t>(pos0 + 1 + static_cast<int32_t>(k)) % Dsv41Topology::kWindowRingDepth) *
                        kv_row_b;
                    for (uint32_t li = 0u; li < Dsv41Topology::kNumBackboneLayers; ++li) {
                        const uint64_t base = backbone_win_slot_addr(li, sid);
                        ops.push_back({base + src_off, base + dst_off, kv_row_b});
                    }
                    for (uint32_t st_i = 0u; st_i < Dsv41Topology::kNumMtpLayers; ++st_i) {
                        const uint64_t base = mtp_win_slot_addr(st_i, sid);
                        ops.push_back({base + src_off, base + dst_off, kv_row_b});
                    }
                }
                {
                    const uint64_t src_i = static_cast<uint64_t>(pos0 + 4);
                    const uint64_t dst_i = static_cast<uint64_t>(pos0 + 1);
                    const uint64_t cb = comp_kv_slot_addr(3u, sid);
                    const uint64_t ib = idx_k_slot_addr(3u, sid);
                    ops.push_back({cb + src_i * kv_row_b, cb + dst_i * kv_row_b, uint64_t(b_cnt) * kv_row_b});
                    ops.push_back({ib + src_i * ik_row_b, ib + dst_i * ik_row_b, uint64_t(b_cnt) * ik_row_b});
                }
                if (((pos0 + 1) & 1) != 0 || b_cnt >= 2u) {
                    const uint64_t g2_src = static_cast<uint64_t>((pos0 + 3) / 2 + 1);
                    const int32_t odd_pos = (((pos0 + 1) & 1) != 0) ? (pos0 + 1) : (pos0 + 2);
                    const uint64_t g2_dst = static_cast<uint64_t>(odd_pos / 2);
                    for (uint32_t p = 0u; p < 3u; ++p) {
                        const uint64_t cb = comp_kv_slot_addr(p, sid);
                        const uint64_t ib = idx_k_slot_addr(p, sid);
                        ops.push_back({cb + g2_src * kv_row_b, cb + g2_dst * kv_row_b, kv_row_b});
                        ops.push_back({ib + g2_src * ik_row_b, ib + g2_dst * ik_row_b, ik_row_b});
                    }
                }
                {
                    constexpr uint32_t kStLen = Dsv41Topology::kCompStateLen;
                    constexpr uint32_t kHalf = kStLen >> 1;
                    for (uint32_t k = 0u; k < b_cnt; ++k) {
                        const uint32_t p_k = static_cast<uint32_t>(pos0 + 1 + static_cast<int32_t>(k));
                        const uint64_t src_off = uint64_t((p_k + kHalf) % kStLen) * st_row_b;
                        const uint64_t dst_off = uint64_t(p_k % kStLen) * st_row_b;
                        for (uint32_t p = 0u; p < 3u; ++p) {
                            const uint64_t kb = comp_kv_state_slot_addr(p, sid);
                            const uint64_t sb = comp_score_state_slot_addr(p, sid);
                            ops.push_back({kb + src_off, kb + dst_off, st_row_b});
                            ops.push_back({sb + src_off, sb + dst_off, st_row_b});
                        }
                    }
                }
                rt_->copy_batch_sync(ops);
            }
        } else if (info.sampling.temperature > 0.0f && ag_logits_ptr != nullptr) {
            // Exact lossless stochastic speculative sampling: true min(1, p/q) + relu(p-q) when DSpark q-dists exist!
            vr = verify_speculative_stochastic_bf16(ag_logits_ptr,
                                                    world_size_,
                                                    n_real_rows,
                                                    info.row_beg,
                                                    shard_v,
                                                    info.draft_toks,
                                                    info.sampling,
                                                    static_cast<uint64_t>(std::max<int32_t>(0, info.pos)),
                                                    row_maxes.data(),
                                                    info.draft_dists);
        } else {
            const std::span<const int32_t> t_span(target_toks.data() + info.row_beg, n_d + 1u);
            vr = verify_speculative_tokens(info.draft_toks, t_span);
        }

        out.n_accepted = vr.n_accepted;
        out.n_emitted = std::min<int32_t>(vr.n_emitted, static_cast<int32_t>(EP4_DIRECT_MAX_SPEC_OUT));
        for (int32_t k = 0; k < out.n_emitted; ++k) {
            out.emitted_tokens[k] = vr.emitted_tokens[static_cast<size_t>(k)];
        }

        // Trim slot state & Engram history to accepted prefix (`pos + 1 + n_accepted`)
        auto& st = slots_[static_cast<size_t>(info.slot_id)];
        const uint32_t accepted_end = static_cast<uint32_t>(info.pos + 1 + vr.n_accepted);
        st.seq_len = accepted_end;
        if (st.engram_history.size() > accepted_end) {
            st.engram_history.resize(accepted_end);
        }
        st.pending_dspark_draft.clear();
        st.pending_dspark_dists.clear();
        st.pending_tree_plan = DsparkTreePlan{};

        if (info.use_dspark_next && accepted_end < slot_kv_cap(info.slot_id)) {
            dspark_sids.push_back(info.slot_id);
            dspark_lpos.push_back(static_cast<int32_t>(accepted_end - 1u));
            dspark_bonus.push_back(out.emitted_tokens[out.n_emitted - 1]);
            dspark_sampling.push_back(info.sampling);
            dspark_out_idx.push_back(i);
        }
    }

    // Run on-device 3-Layer DSpark drafting for slots that requested it (draft_tokens == NULL)
    if (!dspark_sids.empty()) {
        std::vector<std::array<int32_t, Dsv41Topology::kDsparkBlockSize>> drafts;
        std::vector<std::array<DraftDist, Dsv41Topology::kDsparkBlockSize>> dists;
        DsparkTreePlan next_tree{};
        run_dspark_draft(dspark_sids, dspark_lpos, dspark_bonus, drafts, &dspark_sampling, &dists,
                         (dspark_sids.size() == 1u) ? &next_tree : nullptr);
        for (size_t di = 0; di < dspark_sids.size(); ++di) {
            auto& out = out_results[dspark_out_idx[di]];
            const uint32_t nd = std::min<uint32_t>(Dsv41Topology::kDsparkBlockSize, EP4_DIRECT_MAX_SPEC_OUT);
            out.next_n_draft = static_cast<int32_t>(nd);
            for (uint32_t k = 0; k < nd; ++k) out.next_draft_tokens[k] = drafts[di][k];
            auto& sst = slots_[static_cast<size_t>(dspark_sids[di])];
            sst.pending_dspark_draft.assign(drafts[di].begin(), drafts[di].begin() + nd);
            if (dspark_sampling[di].temperature > 0.0f && di < dists.size()) {
                sst.pending_dspark_dists.assign(dists[di].begin(), dists[di].begin() + nd);
            }
            if (dspark_sids.size() == 1u && di == 0u && next_tree.is_branched) {
                sst.pending_tree_plan = std::move(next_tree);
            }
        }
    }

    last_step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    profile_.total_ms += last_step_ms_;
    ++profile_.decode_steps;
}

uint64_t Dsv41FullEngine::kv_export(int32_t slot_id,
                                    uint32_t end_pos,
                                    void* dst_buf,
                                    uint64_t dst_cap,
                                    Ep4DirectKvBlobMeta* out_meta) {
    validate_slot_id(slot_id);
    if (!out_meta) throw std::invalid_argument("Dsv41FullEngine::kv_export: out_meta is NULL");
    const uint32_t cap_s = slot_kv_cap(slot_id);
    const auto& st = slots_[static_cast<size_t>(slot_id)];
    if ((end_pos % kKv41Align) != 0 || end_pos > cap_s || end_pos > st.seq_len) {
        throw std::invalid_argument(
            "Dsv41FullEngine::kv_export: end_pos=" + std::to_string(end_pos) +
            " must be even, <= slot_kv_cap=" + std::to_string(cap_s) +
            ", and <= slot seq_len=" + std::to_string(st.seq_len));
    }
    const uint32_t max_win_rollback = Dsv41Topology::kWindowRingDepth - Dsv41Topology::kSlidingWindow;
    if (st.seq_len - end_pos > max_win_rollback) {
        throw std::invalid_argument(
            "Dsv41FullEngine::kv_export: end_pos=" + std::to_string(end_pos) +
            " trails seq_len=" + std::to_string(st.seq_len) +
            " by more than window ring headroom (" + std::to_string(max_win_rollback) + ")");
    }

    const uint32_t hist_sz = static_cast<uint32_t>(st.engram_history.size());
    const uint32_t tail_len = (end_pos <= hist_sz) ? std::min<uint32_t>(end_pos, 4u) : 0u;
    const uint64_t need = calc_kv_blob_bytes(end_pos,
                                             Dsv41Topology::kNumBackboneLayers,
                                             Dsv41Topology::kNumMtpLayers,
                                             Dsv41Topology::kWindowRingDepth,
                                             Dsv41Topology::kCompStateLen,
                                             tail_len);
    out_meta->kv_nbytes = need;
    out_meta->end_pos = end_pos;
    out_meta->kv_align = kKv41Align;
    out_meta->flags = tail_len > 0 ? kKv41FlagEngramTail : 0u;
    out_meta->reserved = 0;

    if (!dst_buf) {
        return need;  // Size-query fast path!
    }
    if (dst_cap < need) {
        return 0;  // Caller checks dst_cap < need -> EP4_DIRECT_ERR_BUF_SMALL
    }

    // Zero-copy SINGLE batched `synMemCopyAsyncMultiple` DMA directly into `dst_buf + 64`!
    uint8_t* p = static_cast<uint8_t*>(dst_buf) + sizeof(KvBlobHeader);
    std::vector<DirectRuntime::DownloadSpan> dls;
    dls.reserve(Dsv41Topology::kNumBackboneLayers + Dsv41Topology::kNumMtpLayers + 14u);
    auto push_dl = [&](uint64_t dev_addr, uint64_t nbytes) {
        if (nbytes > 0) {
            dls.push_back({dev_addr, p, static_cast<size_t>(nbytes)});
            p += nbytes;
        }
    };

    const uint64_t win_bytes = uint64_t(Dsv41Topology::kWindowRingDepth) * Dsv41Dims::KV_DIM * sizeof(uint16_t);
    for (uint32_t li = 0; li < Dsv41Topology::kNumBackboneLayers; ++li) {
        push_dl(backbone_win_slot_addr(li, slot_id), win_bytes);
    }
    for (uint32_t st_i = 0; st_i < Dsv41Topology::kNumMtpLayers; ++st_i) {
        push_dl(mtp_win_slot_addr(st_i, slot_id), win_bytes);
    }
    for (uint32_t pool = 0; pool < 4u; ++pool) {
        const uint64_t rows = (pool < 3u) ? (end_pos / 2u) : end_pos;
        const uint64_t nb = rows * Dsv41Dims::KV_DIM * sizeof(uint16_t);
        if (enable_kv_offload_ && kv_offload_mgr_ && rows > 0u) {
            (void)kv_offload_mgr_->read_ram_rows(slot_id, pool, 0u, reinterpret_cast<uint16_t*>(p),
                                                 static_cast<uint32_t>(rows));
            p += nb;
        } else {
            push_dl(comp_kv_slot_addr(pool, slot_id), nb);
        }
    }
    for (uint32_t pool = 0; pool < 4u; ++pool) {
        const uint64_t rows = (pool < 3u) ? (end_pos / 2u) : end_pos;
        push_dl(idx_k_slot_addr(pool, slot_id), rows * Dsv41Topology::kIdxHeadDim * sizeof(uint16_t));
    }
    const uint64_t st_bytes = uint64_t(Dsv41Topology::kCompStateLen) * Dsv41Dims::KV_DIM * sizeof(float);
    for (uint32_t pool = 0; pool < 3u; ++pool) {
        push_dl(comp_kv_state_slot_addr(pool, slot_id), st_bytes);
        push_dl(comp_score_state_slot_addr(pool, slot_id), st_bytes);
    }
    // Decode: bounded 2x8 MiB ping-pong pinned streaming DMA (never balloons patch_stage on 256K-1M blobs!)
    rt_->download_batch_stream_sync(dls);

    if (tail_len > 0) {
        std::memcpy(p, st.engram_history.data() + (end_pos - tail_len), size_t(tail_len) * sizeof(int32_t));
        p += size_t(tail_len) * sizeof(int32_t);
    }
    const bool fast_swap = []() {
        const char* e = std::getenv("EP4_DIRECT_KV_FAST_SWAP");
        return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
    }();
    if (fast_swap) out_meta->flags |= kKv41FlagNoChecksum;
    return finalize_kv_blob_inplace(dst_buf,
                                    dst_cap,
                                    end_pos,
                                    Dsv41Topology::kNumBackboneLayers,
                                    Dsv41Topology::kNumMtpLayers,
                                    Dsv41Topology::kWindowRingDepth,
                                    Dsv41Topology::kCompStateLen,
                                    tail_len,
                                    fast_swap);
}

void Dsv41FullEngine::kv_import(int32_t slot_id, const void* src_buf, const Ep4DirectKvBlobMeta* meta) {
    validate_slot_id(slot_id);
    if (!src_buf || !meta || meta->kv_nbytes == 0) {
        throw std::invalid_argument("Dsv41FullEngine::kv_import: invalid arguments");
    }

    KvBlobHeader hdr{};
    std::string err;
    if (!verify_kv_blob_header(src_buf, meta->kv_nbytes, hdr, err)) {
        throw std::runtime_error("Dsv41FullEngine::kv_import: " + err);
    }
    const uint32_t cap_s = slot_kv_cap(slot_id);
    if (hdr.end_pos > cap_s || hdr.n_backbone_layers != Dsv41Topology::kNumBackboneLayers ||
        hdr.n_mtp_layers != Dsv41Topology::kNumMtpLayers ||
        hdr.window_ring_depth != Dsv41Topology::kWindowRingDepth ||
        hdr.comp_state_len != Dsv41Topology::kCompStateLen) {
        throw std::runtime_error("Dsv41FullEngine::kv_import: incompatible KV snapshot geometry");
    }

    // Zero-copy SINGLE batched `synMemCopyAsyncMultiple` DMA directly from `src_buf + 64`!
    const uint8_t* p = static_cast<const uint8_t*>(src_buf) + sizeof(KvBlobHeader);
    std::vector<DirectRuntime::UploadSpan> ups;
    ups.reserve(Dsv41Topology::kNumBackboneLayers + Dsv41Topology::kNumMtpLayers + 14u);
    auto push_up = [&](uint64_t dev_addr, uint64_t nbytes) {
        if (nbytes > 0) {
            ups.push_back({p, dev_addr, static_cast<size_t>(nbytes)});
            p += nbytes;
        }
    };

    const uint64_t win_bytes = uint64_t(Dsv41Topology::kWindowRingDepth) * Dsv41Dims::KV_DIM * sizeof(uint16_t);
    for (uint32_t li = 0; li < hdr.n_backbone_layers; ++li) {
        push_up(backbone_win_slot_addr(li, slot_id), win_bytes);
    }
    for (uint32_t st_i = 0; st_i < hdr.n_mtp_layers; ++st_i) {
        push_up(mtp_win_slot_addr(st_i, slot_id), win_bytes);
    }
    for (uint32_t pool = 0; pool < 4u; ++pool) {
        const uint64_t rows = (pool < 3u) ? (hdr.end_pos / 2u) : hdr.end_pos;
        const uint64_t nb = rows * Dsv41Dims::KV_DIM * sizeof(uint16_t);
        if (enable_kv_offload_ && kv_offload_mgr_ && rows > 0u) {
            kv_offload_mgr_->write_ram_rows(slot_id, pool, 0u, reinterpret_cast<const uint16_t*>(p),
                                            static_cast<uint32_t>(rows));
            const uint32_t u_rows = unit_rows_per_pool_[pool];
            if (rows <= u_rows) {
                ups.push_back({p, comp_kv_slot_addr(pool, slot_id), static_cast<size_t>(nb)});
            }
            p += nb;
        } else {
            push_up(comp_kv_slot_addr(pool, slot_id), nb);
        }
    }
    for (uint32_t pool = 0; pool < 4u; ++pool) {
        const uint64_t rows = (pool < 3u) ? (hdr.end_pos / 2u) : hdr.end_pos;
        push_up(idx_k_slot_addr(pool, slot_id), rows * Dsv41Topology::kIdxHeadDim * sizeof(uint16_t));
    }
    const uint64_t st_bytes = uint64_t(hdr.comp_state_len) * Dsv41Dims::KV_DIM * sizeof(float);
    for (uint32_t pool = 0; pool < 3u; ++pool) {
        push_up(comp_kv_state_slot_addr(pool, slot_id), st_bytes);
        push_up(comp_score_state_slot_addr(pool, slot_id), st_bytes);
    }
    // Decode: bounded 2x8 MiB ping-pong pinned streaming DMA
    rt_->upload_batch_stream_sync(ups);

    auto& st = slots_[static_cast<size_t>(slot_id)];
    st.active = true;
    st.seq_len = hdr.end_pos;
    st.pending_dspark_draft.clear();
    st.pending_dspark_dists.clear();
    st.pending_tree_plan = DsparkTreePlan{};
    st.engram_history.assign(hdr.end_pos, EngramDims::kDeadToken);
    if (hdr.engram_tail_len > 0 && hdr.engram_tail_len <= hdr.end_pos) {
        std::memcpy(st.engram_history.data() + (hdr.end_pos - hdr.engram_tail_len),
                    p,
                    size_t(hdr.engram_tail_len) * sizeof(int32_t));
    }
}

void Dsv41FullEngine::free_slot(int32_t slot_id) {
    validate_slot_id(slot_id);
    auto& st = slots_[static_cast<size_t>(slot_id)];
    st.active = false;
    st.seq_len = 0;
    st.engram_history.clear();
    st.pending_dspark_draft.clear();
    st.pending_dspark_dists.clear();
    st.pending_tree_plan = DsparkTreePlan{};
    if (kv_offload_mgr_) kv_offload_mgr_->free_slot(slot_id);
}

Ep4DirectStats Dsv41FullEngine::get_stats() const {
    Ep4DirectStats st{};
    st.vocab_size = Dsv41Topology::kVocabSize;
    st.max_batch = max_batch_;
    st.max_seq_len = slot_kv_cap_;
    uint64_t tot_blks = 0;
    for (uint32_t cap_s : slot_kv_caps_) tot_blks += cap_s / 128u;
    st.total_kv_blocks = static_cast<uint32_t>(tot_blks);
    uint32_t used_blocks = 0;
    uint32_t active = 0;
    for (const auto& s : slots_) {
        if (s.active) {
            ++active;
            used_blocks += (s.seq_len + 127u) / 128u;
        }
    }
    st.active_slots = active;
    st.free_kv_blocks = (used_blocks < st.total_kv_blocks) ? (st.total_kv_blocks - used_blocks) : 0u;
    st.hbm_allocated_bytes = total_hbm_allocated_;
    st.last_step_ms = last_step_ms_;
    return st;
}

std::vector<Dsv41FullEngine::PlanMonitorBudget> Dsv41FullEngine::worst_case_monitor_budgets() {
    // Exact Gaudi2 SM2 private monitor accounting matching DirectRuntime (direct_runtime.cpp):
    //   MME pool: [0..95]   (limit = 96;  +2 per waiting MME stage)
    //   TPC pool: [96..1019] (limit = 1020; +24 per waiting TPC stage; 1020..1023 reserved for run_chain)
    return {
        {"plan_embed", 0u, 96u},
        {"plan_engram (L1/L14)", 2u, 144u},
        {"attn_fast (L2/L8/L14 worst-case)", 22u, 432u},
        {"attn_pre (L20 worst-case)", 10u, 264u},
        {"comp_r2_single (L2/L8/L14 K6)", 2u, 72u},
        {"comp_r2_multi (L2/L8/L14 multi-slot)", 2u, 72u},
        {"comp_r2_1row", 0u, 96u},
        {"comp_r2_finish", 0u, 168u},
        {"attn_post", 4u, 144u},
        {"plan_mla_slot (win+comp/sel512)", 6u, 192u},
        {"ffn (Hot-TP4 + hc_proj MME)", 8u, 312u},
        {"post_ffn", 0u, 96u},
        {"plan_lm_head", 2u, 120u},
        {"plan_mtp_seed (3 stages)", 8u, 288u},
        {"mtp_attn_prep (chain 1/3)", 2u, 192u},
        {"mtp_attn_hg01 (chain 2/3)", 14u, 528u},
        {"mtp_attn_hg23 (chain 3/3)", 16u, 576u},
        {"mtp_ffn (E=128 K=3)", 6u, 288u},
        {"mtp_draft_head (32K)", 2u, 96u},
        {"markov_step (32K bigram)", 2u, 144u},
        {"idx_score_chunk", 0u, 120u},
        {"idx_emit (2-stage threshold+emit)", 0u, 24u},
        {"pf_engram_512", 2u, 48u},
        {"pf_attn_pre_kv_r2 (worst-case)", 12u, 288u},
        {"pf_mla_pf64_comp (win+comp)", 6u, 96u},
        {"pf_idx_score_pf64", 0u, 24u},
        {"pf_attn_post_512", 4u, 72u},
        {"pf_ffn_prep_512", 6u, 120u},
        {"pf_moe_rmw_tile (cap128/256)", 6u, 96u},
        {"pf_mtp_seed_512 (3 stages)", 8u, 192u},
        {"attn_fast_flash_mla_r1 (16-TPC + split8)", 14u, 456u},
        {"plan_ag4_reduce (24-TPC direct mesh)", 0u, 24u},
        {"markov_stoch_step (32K write_comb)", 2u, 48u},
    };
}

int Dsv41FullEngine::run_parity_full(const std::string& golden_dir, const std::string& dump_dir) {
    if (buckets_.find(6u) == buckets_.end()) {
        throw std::runtime_error("run_parity_full: requires compiled R=6 bucket");
    }
    constexpr uint32_t R = 6u;
    BucketRuntime& br = *buckets_.at(R);

    auto bf16_to_f32 = [](uint16_t u) -> float { return std::bit_cast<float>(static_cast<uint32_t>(u) << 16); };
    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t u = std::bit_cast<uint32_t>(v);
        if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        u += 0x7fffu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };

    auto load_bin = [&](const std::string& rel, void* dst, size_t nbytes) {
        const fs::path p = fs::path(golden_dir) / rel;
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("run_parity_full: cannot open golden file " + p.string());
        const auto sz = static_cast<size_t>(ifs.tellg());
        if (sz != nbytes) {
            throw std::runtime_error("run_parity_full: size mismatch on " + p.string() + " (got " +
                                     std::to_string(sz) + ", expected " + std::to_string(nbytes) + ")");
        }
        ifs.seekg(0);
        ifs.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(nbytes));
    };

    auto maybe_dump = [&](const std::string& rel, const void* src, size_t nbytes) {
        if (dump_dir.empty()) return;
        const fs::path p = fs::path(dump_dir) / rel;
        fs::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(nbytes));
    };

    uint32_t n_pass = 0;
    uint32_t n_fail = 0;

    auto check_f32 = [&](const char* label,
                         const std::vector<float>& got,
                         const std::vector<float>& ref,
                         double cos_thresh) {
        double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0, max_abs = 0.0;
        uint64_t bad = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double g = got[i];
            const double r = ref[i];
            if (!std::isfinite(g)) {
                ++bad;
                continue;
            }
            dot += g * r;
            ng += g * g;
            nr += r * r;
            const double d = std::fabs(g - r);
            diff2 += d * d;
            if (d > max_abs) max_abs = d;
        }
        const double cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : ((ng == nr) ? 1.0 : 0.0);
        const double rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
        const bool ok = (bad == 0 && cos >= cos_thresh);
        if (ok) ++n_pass;
        else ++n_fail;
        std::printf("  [%s] %-34s | cos=%.6f rel_l2=%.5f max_abs=%.3e nan_inf=%llu\n",
                    ok ? "PASS" : "FAIL",
                    label,
                    cos,
                    rel_l2,
                    max_abs,
                    (unsigned long long)bad);
        std::fflush(stdout);
    };

    auto check_bf16 = [&](const char* label,
                          const std::vector<uint16_t>& got_u16,
                          const std::string& ref_rel,
                          double cos_thresh) {
        maybe_dump(ref_rel, got_u16.data(), got_u16.size() * sizeof(uint16_t));
        std::vector<uint16_t> ref_u16(got_u16.size());
        load_bin(ref_rel, ref_u16.data(), ref_u16.size() * sizeof(uint16_t));
        std::vector<float> gf(got_u16.size()), rf(ref_u16.size());
        for (size_t i = 0; i < got_u16.size(); ++i) {
            gf[i] = bf16_to_f32(got_u16[i]);
            rf[i] = bf16_to_f32(ref_u16[i]);
        }
        check_f32(label, gf, rf, cos_thresh);
    };

    auto bf16_cos_slice = [&](const std::vector<uint16_t>& a,
                              const std::vector<uint16_t>& b,
                              size_t off,
                              size_t len) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < len; ++i) {
            const double x = bf16_to_f32(a[off + i]);
            const double y = bf16_to_f32(b[off + i]);
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : ((na == nb) ? 1.0 : 0.0);
    };

    auto check_bf16_noted = [&](const char* label,
                                const std::vector<uint16_t>& got_u16,
                                const std::string& ref_rel,
                                double cos_thresh,
                                const std::string& note,
                                double max_rel_l2 = 1.0) {
        maybe_dump(ref_rel, got_u16.data(), got_u16.size() * sizeof(uint16_t));
        std::vector<uint16_t> ref_u16(got_u16.size());
        load_bin(ref_rel, ref_u16.data(), ref_u16.size() * sizeof(uint16_t));
        double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0, max_abs = 0.0;
        uint64_t bad = 0;
        for (size_t i = 0; i < got_u16.size(); ++i) {
            const double g = bf16_to_f32(got_u16[i]);
            const double r = bf16_to_f32(ref_u16[i]);
            if (!std::isfinite(g)) {
                ++bad;
                continue;
            }
            dot += g * r;
            ng += g * g;
            nr += r * r;
            const double d = std::fabs(g - r);
            diff2 += d * d;
            if (d > max_abs) max_abs = d;
        }
        const double cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : ((ng == nr) ? 1.0 : 0.0);
        const double rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
        const bool ok = (bad == 0 && cos >= cos_thresh && rel_l2 <= max_rel_l2);
        if (ok) ++n_pass;
        else ++n_fail;
        std::printf("  [%s] %-34s | cos=%.6f rel_l2=%.5f max_abs=%.3e %s nan_inf=%llu\n",
                    ok ? "PASS" : "FAIL",
                    label,
                    cos,
                    rel_l2,
                    max_abs,
                    note.c_str(),
                    (unsigned long long)bad);
        std::fflush(stdout);
    };

    // Exact bit-for-bit match to engine_snap/kernel_hpu_stub.py:kv_quant_dequant_fp8 & fp4_act_quant (used ONLY for
    // parity comparison against FP8/FP4-KV golden tensors; our live production engine preserves higher-precision
    // BF16 KV caches in HBM, matching production unified_engine.py!).
    auto fp4_pow2 = [](int32_t e) -> float {
        return std::bit_cast<float>(static_cast<uint32_t>(e + 127) << 23);
    };
    auto fp4_pow2_ceil = [&](float v) -> float {
        const uint32_t bits = std::bit_cast<uint32_t>(v);
        const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127;
        const uint32_t man = bits & 0x7fffffu;
        return fp4_pow2(exp + (man != 0u ? 1 : 0));
    };
    auto fp4_round_grid = [&](float v, int32_t mant_bits, int32_t min_exp, float max_val) -> float {
        const float a = std::min(std::fabs(v), max_val);
        const uint32_t abits = std::bit_cast<uint32_t>(a);
        const int32_t e = std::max<int32_t>(static_cast<int32_t>((abits >> 23) & 0xffu) - 127, min_exp);
        const float q = fp4_pow2(e - mant_bits);
        return std::copysign(std::nearbyint(a / q) * q, v);
    };
    auto quant_dequant_fp8_g32_bf16 = [&](std::vector<uint16_t>& buf) {
        for (size_t off = 0; off < buf.size(); off += 32u) {
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                amax = std::max(amax, std::fabs(bf16_to_f32(buf[off + i])));
            }
            const float s = fp4_pow2_ceil(std::max(amax, 1e-4f) * (1.0f / 448.0f));
            for (uint32_t i = 0; i < 32u; ++i) {
                const float y = fp4_round_grid(bf16_to_f32(buf[off + i]) / s, 3, -6, 448.0f);
                buf[off + i] = f32_to_bf16(y * s);
            }
        }
    };
    auto quant_dequant_fp4_g16_bf16 = [&](std::vector<uint16_t>& buf) {
        const float kMinE4m3 = 6.0f * fp4_pow2(-9);
        for (size_t off = 0; off < buf.size(); off += 16u) {
            float amax = 0.0f;
            for (uint32_t i = 0; i < 16u; ++i) {
                amax = std::max(amax, std::fabs(bf16_to_f32(buf[off + i])));
            }
            const float s = fp4_round_grid(std::max(amax, kMinE4m3) / 6.0f, 3, -6, 448.0f);
            for (uint32_t i = 0; i < 16u; ++i) {
                const float y = fp4_round_grid(bf16_to_f32(buf[off + i]) / s, 1, 0, 6.0f);
                buf[off + i] = f32_to_bf16(y * s);
            }
        }
    };

    // Replay MLA + wo_a/wo_b on silicon after quantizing slot-0 KV rows to FP8-g32 / FP4-g16 format.
    auto run_mla_qkv_replay = [&](uint32_t layer_id,
                                  int pool,
                                  bool has_comp,
                                  const std::vector<uint16_t>& q_buf,
                                  std::vector<uint16_t>& out_attn_r0) {
        const auto& lw = resident_.weights.layers.at(layer_id);
        rt_->upload_sync(q_buf.data(), q_all_hbm_.addr(), q_buf.size() * sizeof(uint16_t));

        std::vector<uint16_t> win_rows(size_t(R) * Dsv41Dims::KV_DIM);
        rt_->download_sync(backbone_win_slot_addr(layer_id, 0), win_rows.data(), win_rows.size() * sizeof(uint16_t));
        quant_dequant_fp8_g32_bf16(win_rows);
        rt_->upload_sync(win_rows.data(), backbone_win_slot_addr(layer_id, 0), win_rows.size() * sizeof(uint16_t));

        if (has_comp && pool >= 0) {
            std::vector<uint16_t> comp_rows(3u * Dsv41Dims::KV_DIM);
            rt_->download_sync(comp_kv_slot_addr(static_cast<uint32_t>(pool), 0),
                               comp_rows.data(),
                               comp_rows.size() * sizeof(uint16_t));
            quant_dequant_fp4_g16_bf16(comp_rows);
            rt_->upload_sync(comp_rows.data(),
                             comp_kv_slot_addr(static_cast<uint32_t>(pool), 0),
                             comp_rows.size() * sizeof(uint16_t));
        }

        DirectPlan& pm = has_comp ? *br.plan_mla_win_plus_comp : *br.plan_mla_win_only;
        const uint64_t cos_a = has_comp ? rope_yarn_cos_hbm_.addr() : rope_base_cos_hbm_.addr();
        const uint64_t sin_a = has_comp ? rope_yarn_sin_hbm_.addr() : rope_base_sin_hbm_.addr();
        pm.patch_addr(TAG_SLOT_Q, q_all_hbm_.addr());
        pm.patch_addr(TAG_SLOT_O, o_bf16_hbm_.addr());
        pm.patch_addr(TAG_WIN_KV, backbone_win_slot_addr(layer_id, 0));
        pm.patch_addr(TAG_SLOT_WIN_MASK, win_mask_hbm_.addr());
        pm.patch_addr(TAG_SLOT_ROPE_POS, rope_pos_hbm_.addr());
        pm.patch_addr(TAG_SLOT_ATTN_SINK, lw.attn_sink.addr);
        pm.patch_addr(TAG_SLOT_ROPE_COS, cos_a);
        pm.patch_addr(TAG_SLOT_ROPE_SIN, sin_a);
        if (has_comp && pool >= 0) {
            pm.patch_addr(TAG_COMP_KV, comp_kv_slot_addr(static_cast<uint32_t>(pool), 0));
            pm.patch_addr(TAG_SLOT_COMP_MASK, comp_mask_r2_hbm_.addr());
        }
        std::array<DirectPlan*, 3> rep_chain = {&pm, br.plan_o_group_quant.get(), br.layers[layer_id].attn_post.get()};
        (void)rt_->run_chain(rep_chain);

        out_attn_r0.resize(size_t(R) * Dsv41Dims::H);
        rt_->download_sync(comm_send_hbm_.addr(), out_attn_r0.data(), out_attn_r0.size() * sizeof(uint16_t));
    };
    auto check_bf16_fp4 = [&](const char* label,
                              const std::vector<uint16_t>& got_u16,
                              const std::string& ref_rel,
                              uint32_t block_size,
                              bool use_e4m3_scale,
                              double cos_thresh) {
        maybe_dump(ref_rel, got_u16.data(), got_u16.size() * sizeof(uint16_t));
        std::vector<uint16_t> ref_u16(got_u16.size());
        load_bin(ref_rel, ref_u16.data(), ref_u16.size() * sizeof(uint16_t));
        std::vector<float> qf(got_u16.size()), rf(ref_u16.size());
        const float kMinE4m3 = 6.0f * fp4_pow2(-9);
        const float kMinE8m0 = 6.0f * fp4_pow2(-126);
        double raw_dot = 0.0, raw_ng = 0.0, raw_nr = 0.0;
        for (size_t off = 0; off < got_u16.size(); off += block_size) {
            float amax = 0.0f;
            for (uint32_t i = 0; i < block_size; ++i) {
                const float g = bf16_to_f32(got_u16[off + i]);
                const float r = bf16_to_f32(ref_u16[off + i]);
                amax = std::max(amax, std::fabs(g));
                raw_dot += double(g) * double(r);
                raw_ng += double(g) * double(g);
                raw_nr += double(r) * double(r);
            }
            const float s = use_e4m3_scale
                                ? fp4_round_grid(std::max(amax, kMinE4m3) / 6.0f, 3, -6, 448.0f)
                                : fp4_pow2_ceil(std::max(amax, kMinE8m0) * (1.0f / 6.0f));
            for (uint32_t i = 0; i < block_size; ++i) {
                const float g = bf16_to_f32(got_u16[off + i]);
                const float y = fp4_round_grid(g / s, 1, 0, 6.0f);
                qf[off + i] = bf16_to_f32(f32_to_bf16(y * s));
                rf[off + i] = bf16_to_f32(ref_u16[off + i]);
            }
        }
        const double raw_cos = (raw_ng > 0.0 && raw_nr > 0.0) ? (raw_dot / (std::sqrt(raw_ng) * std::sqrt(raw_nr))) : 1.0;
        double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0, max_abs = 0.0;
        uint64_t bad = 0;
        for (size_t i = 0; i < qf.size(); ++i) {
            const double g = qf[i], r = rf[i];
            if (!std::isfinite(g)) {
                ++bad;
                continue;
            }
            dot += g * r;
            ng += g * g;
            nr += r * r;
            const double d = std::fabs(g - r);
            diff2 += d * d;
            if (d > max_abs) max_abs = d;
        }
        const double cos = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : ((ng == nr) ? 1.0 : 0.0);
        const double rel_l2 = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
        const bool ok = (bad == 0 && cos >= cos_thresh);
        if (ok) ++n_pass;
        else ++n_fail;
        std::printf("  [%s] %-34s | fp4_cos=%.6f rel_l2=%.5f max_abs=%.3e (raw_bf16_cos=%.6f) nan_inf=%llu\n",
                    ok ? "PASS" : "FAIL",
                    label,
                    cos,
                    rel_l2,
                    max_abs,
                    raw_cos,
                    (unsigned long long)bad);
        std::fflush(stdout);
    };

    auto check_f32_file = [&](const char* label,
                              const std::vector<float>& got,
                              const std::string& ref_rel,
                              double cos_thresh) {
        maybe_dump(ref_rel, got.data(), got.size() * sizeof(float));
        std::vector<float> ref(got.size());
        load_bin(ref_rel, ref.data(), ref.size() * sizeof(float));
        check_f32(label, got, ref, cos_thresh);
    };

    auto check_i32_file = [&](const char* label,
                              const std::vector<int32_t>& got,
                              const std::string& ref_rel) {
        maybe_dump(ref_rel, got.data(), got.size() * sizeof(int32_t));
        std::vector<int32_t> ref(got.size());
        load_bin(ref_rel, ref.data(), ref.size() * sizeof(int32_t));
        size_t eq = 0;
        for (size_t i = 0; i < got.size(); ++i) eq += (got[i] == ref[i]);
        const bool ok = (eq == got.size());
        if (ok) ++n_pass;
        else ++n_fail;
        std::printf("  [%s] %-34s | exact=%zu/%zu", ok ? "PASS" : "FAIL", label, eq, got.size());
        if (got.size() <= 8) {
            std::printf(" got=[");
            for (size_t i = 0; i < got.size(); ++i) std::printf("%s%d", i ? "," : "", got[i]);
            std::printf("] ref=[");
            for (size_t i = 0; i < ref.size(); ++i) std::printf("%s%d", i ? "," : "", ref[i]);
            std::printf("]");
        }
        std::printf("\n");
        std::fflush(stdout);
    };

    auto upload_step_meta_r6 = [&](const std::vector<int32_t>& tok_ids) {
        std::vector<int32_t> rope_pos(R), kv_slots(2u * R), comp_gpos_r2(R), comp_slots_r2(2u * R),
            comp_slots_r1(2u * R), row_batch(R, 0);
        std::vector<uint16_t> win_mask(size_t(R) * Dsv41Topology::kWindowBufCap, kBf16NegInf);
        std::vector<uint16_t> comp_mask_r2(size_t(R) * Dsv41Topology::kCompTileW, kBf16NegInf);
        std::vector<uint16_t> comp_mask_r1(size_t(R) * Dsv41Topology::kCompTileW, kBf16NegInf);
        for (uint32_t r = 0; r < R; ++r) {
            const int32_t pos = static_cast<int32_t>(r);
            rope_pos[r] = pos;
            kv_slots[2u * r + 0u] = pos;
            kv_slots[2u * r + 1u] = 0;
            comp_gpos_r2[r] = std::max<int32_t>(0, pos - 1);
            comp_slots_r2[2u * r + 0u] = pos / 2;
            comp_slots_r2[2u * r + 1u] = 0;
            comp_slots_r1[2u * r + 0u] = pos;
            comp_slots_r1[2u * r + 1u] = 0;
            fill_window_mask_row(pos, true, win_mask.data() + size_t(r) * Dsv41Topology::kWindowBufCap);
            fill_comp_mask_row(pos, true, 2u, comp_mask_r2.data() + size_t(r) * Dsv41Topology::kCompTileW);
            fill_comp_mask_row(pos, true, 1u, comp_mask_r1.data() + size_t(r) * Dsv41Topology::kCompTileW);
        }
        rt_->upload_sync(tok_ids.data(), token_ids_hbm_.addr(), tok_ids.size() * sizeof(int32_t));
        rt_->upload_sync(rope_pos.data(), rope_pos_hbm_.addr(), rope_pos.size() * sizeof(int32_t));
        rt_->upload_sync(kv_slots.data(), kv_slots_hbm_.addr(), kv_slots.size() * sizeof(int32_t));
        rt_->upload_sync(comp_gpos_r2.data(), comp_gpos_r2_hbm_.addr(), comp_gpos_r2.size() * sizeof(int32_t));
        rt_->upload_sync(comp_slots_r2.data(), comp_slots_r2_hbm_.addr(), comp_slots_r2.size() * sizeof(int32_t));
        rt_->upload_sync(comp_slots_r1.data(), comp_slots_r1_hbm_.addr(), comp_slots_r1.size() * sizeof(int32_t));
        rt_->upload_sync(row_batch.data(), row_batch_idx_hbm_.addr(), row_batch.size() * sizeof(int32_t));
        rt_->upload_sync(win_mask.data(), win_mask_hbm_.addr(), win_mask.size() * sizeof(uint16_t));
        rt_->upload_sync(comp_mask_r2.data(), comp_mask_r2_hbm_.addr(), comp_mask_r2.size() * sizeof(uint16_t));
        rt_->upload_sync(comp_mask_r1.data(), comp_mask_r1_hbm_.addr(), comp_mask_r1.size() * sizeof(uint16_t));
    };

    std::printf("=== [Full-Model Silicon Parity] golden='%s' (rank %u/%u) ===\n",
                golden_dir.c_str(), rank_, world_size_);

    // -------------------------------------------------------------------------
    // Section 1: embed/
    // -------------------------------------------------------------------------
    std::printf("[Section 1/5] embed/\n");
    std::vector<int32_t> prompt_toks(R);
    load_bin("embed/token_ids.i32.bin", prompt_toks.data(), prompt_toks.size() * sizeof(int32_t));
    upload_step_meta_r6(prompt_toks);

    std::vector<BatchRowSpec> rows(R);
    slots_[0].engram_history.resize(R);
    for (uint32_t r = 0; r < R; ++r) {
        rows[r] = {0, static_cast<int32_t>(r), prompt_toks[r], true};
        if (engram_hasher_.initialized()) {
            slots_[0].engram_history[r] = engram_hasher_.compress_token(prompt_toks[r]);
        }
    }

    (void)br.plan_embed->run();
    {
        std::vector<uint16_t> x_init(size_t(R) * Dsv41Dims::HC_MULT * Dsv41Dims::H);
        std::vector<float> pm_init(size_t(R) * Dsv41Dims::HC_MULT);
        rt_->download_sync(x_res_hbm_.addr(), x_init.data(), x_init.size() * sizeof(uint16_t));
        rt_->download_sync(pre_mix_hbm_.addr(), pm_init.data(), pm_init.size() * sizeof(float));
        check_bf16("embed/x_init", x_init, "embed/x_init.bf16.bin", 0.99999);
        check_f32_file("embed/pre_mix_init", pm_init, "embed/pre_mix_init.f32.bin", 0.99999);
    }

    // -------------------------------------------------------------------------
    // Section 2: L1_engram/ (Engram L1 + Dynamic mHC + Window-Only MLA + FFN Sinkhorn)
    // -------------------------------------------------------------------------
    std::printf("[Section 2/5] L1_engram/\n");
    {
        std::vector<uint16_t> x_in(size_t(R) * Dsv41Dims::HC_MULT * Dsv41Dims::H);
        std::vector<float> pm_in(size_t(R) * Dsv41Dims::HC_MULT);
        load_bin("L1_engram/x_in.bf16.bin", x_in.data(), x_in.size() * sizeof(uint16_t));
        load_bin("L1_engram/pre_mix_in.f32.bin", pm_in.data(), pm_in.size() * sizeof(float));
        rt_->upload_sync(x_in.data(), x_res_hbm_.addr(), x_in.size() * sizeof(uint16_t));
        rt_->upload_sync(pm_in.data(), pre_mix_hbm_.addr(), pm_in.size() * sizeof(float));

        // Verify CPU Engram hash IDs match golden 100% bit-exact
        std::vector<int32_t> hash_i32(size_t(R) * EngramDims::kHashCols, 0);
        std::array<int64_t, EngramDims::kHashCols> h24{};
        for (uint32_t r = 0; r < R; ++r) {
            engram_hasher_.hash_position(0u, slots_[0].engram_history, static_cast<int32_t>(r), h24);
            for (uint32_t c = 0; c < EngramDims::kHashCols; ++c) {
                hash_i32[size_t(r) * EngramDims::kHashCols + c] = static_cast<int32_t>(h24[c]);
            }
        }
        check_i32_file("L1_engram/engram_hash_ids", hash_i32, "L1_engram/engram_hash_ids.i32.bin");

        run_engram_layer(br, 1u, rows);
        std::vector<uint16_t> raw_emb(size_t(R) * EngramDims::kConcatDim);
        std::vector<uint16_t> x_post_eng(x_in.size());
        rt_->download_sync(br.sram.eng_dec, raw_emb.data(), raw_emb.size() * sizeof(uint16_t));
        rt_->download_sync(x_res_hbm_.addr(), x_post_eng.data(), x_post_eng.size() * sizeof(uint16_t));
        check_bf16("L1_engram/engram_raw_emb", raw_emb, "L1_engram/engram_raw_emb.bf16.bin", 0.9999);
        check_bf16("L1_engram/x_post_engram", x_post_eng, "L1_engram/x_post_engram.bf16.bin", 0.9995);

        DirectPlan& pa1 = *br.layers[1].attn_fast;
        br.last_fast_slot = -1;
        pa1.patch_addr(TAG_WIN_KV, backbone_win_slot_addr(1u, 0));
        std::array<DirectPlan*, 1> p1 = {&pa1};
        rt_->flush_patches(p1);
        (void)pa1.run();
        {
            const std::array<int32_t, 2> lid1 = {1, static_cast<int32_t>(br.layers.size())};
            rt_->upload_sync(lid1.data(), hc_attn_lid_hbm_.addr(), sizeof(lid1));
            (void)br.plan_hc_attn_mix->run();
        }

        std::vector<float> a_pre(size_t(R) * 4u), a_post(size_t(R) * 4u), a_comb(size_t(R) * 16u);
        std::vector<uint16_t> attn_r0_raw(size_t(R) * Dsv41Dims::H);
        std::vector<uint16_t> q_l1(size_t(R) * Dsv41Dims::QB_DIM);
        rt_->download_sync(attn_hc_pre_hbm_.addr(), a_pre.data(), a_pre.size() * sizeof(float));
        rt_->download_sync(attn_hc_post_hbm_.addr(), a_post.data(), a_post.size() * sizeof(float));
        rt_->download_sync(attn_hc_comb_hbm_.addr(), a_comb.data(), a_comb.size() * sizeof(float));
        rt_->download_sync(comm_send_hbm_.addr(), attn_r0_raw.data(), attn_r0_raw.size() * sizeof(uint16_t));
        rt_->download_sync(br.sram.q_all, q_l1.data(), q_l1.size() * sizeof(uint16_t));
        check_f32_file("L1_engram/attn_hc_pre", a_pre, "L1_engram/attn_hc_pre.f32.bin", 0.9999);
        check_f32_file("L1_engram/attn_hc_post", a_post, "L1_engram/attn_hc_post.f32.bin", 0.9999);
        check_f32_file("L1_engram/attn_hc_comb", a_comb, "L1_engram/attn_hc_comb.f32.bin", 0.9999);

        std::vector<uint16_t> ref_l1_attn(size_t(R) * Dsv41Dims::H);
        load_bin("L1_engram/attn_out_r0.bf16.bin", ref_l1_attn.data(), ref_l1_attn.size() * sizeof(uint16_t));
        const double raw_l1_cos = bf16_cos_slice(attn_r0_raw, ref_l1_attn, 0, ref_l1_attn.size());
        std::vector<uint16_t> attn_r0_qkv;
        run_mla_qkv_replay(1u, -1, false, q_l1, attn_r0_qkv);
        char note_l1[96];
        std::snprintf(note_l1, sizeof(note_l1), "(fp8kv; raw_bf16_kv_cos=%.6f)", raw_l1_cos);
        check_bf16_noted("L1_engram/attn_out_r0", attn_r0_qkv, "L1_engram/attn_out_r0.bf16.bin", 0.999, note_l1);

        // Inject golden 4-rank attn_out -> run L1 FFN to verify Dynamic mHC FFN Sinkhorn!
        std::vector<uint16_t> attn_full(size_t(R) * Dsv41Dims::H);
        load_bin("L1_engram/attn_out.bf16.bin", attn_full.data(), attn_full.size() * sizeof(uint16_t));
        rt_->upload_sync(attn_full.data(), comm_recv_addr(), attn_full.size() * sizeof(uint16_t));
        (void)br.layers[1].ffn->run();
        {
            const std::array<int32_t, 2> lid1 = {1, static_cast<int32_t>(br.layers.size())};
            rt_->upload_sync(lid1.data(), hc_ffn_lid_hbm_.addr(), sizeof(lid1));
            (void)br.plan_hc_ffn_mix->run();
        }

        std::vector<float> f_pre(size_t(R) * 4u), f_post(size_t(R) * 4u), f_comb(size_t(R) * 16u);
        rt_->download_sync(pre_mix_hbm_.addr(), f_pre.data(), f_pre.size() * sizeof(float));
        rt_->download_sync(ffn_hc_post_hbm_.addr(), f_post.data(), f_post.size() * sizeof(float));
        rt_->download_sync(ffn_hc_comb_hbm_.addr(), f_comb.data(), f_comb.size() * sizeof(float));
        check_f32_file("L1_engram/ffn_hc_pre", f_pre, "L1_engram/ffn_hc_pre.f32.bin", 0.9999);
        check_f32_file("L1_engram/ffn_hc_post", f_post, "L1_engram/ffn_hc_post.f32.bin", 0.9999);
        check_f32_file("L1_engram/ffn_hc_comb", f_comb, "L1_engram/ffn_hc_comb.f32.bin", 0.9999);
    }

    // -------------------------------------------------------------------------
    // Section 3: L2_kvsrc/ (Ratio-2 Compressor + YaRN RoPE + Indexer K/Q/W + Fast & General Path!)
    // -------------------------------------------------------------------------
    std::printf("[Section 3/5] L2_kvsrc/\n");
    {
        std::vector<uint16_t> x_in(size_t(R) * Dsv41Dims::HC_MULT * Dsv41Dims::H);
        std::vector<float> pm_in(size_t(R) * Dsv41Dims::HC_MULT);
        load_bin("L2_kvsrc/x_in.bf16.bin", x_in.data(), x_in.size() * sizeof(uint16_t));
        load_bin("L2_kvsrc/pre_mix_in.f32.bin", pm_in.data(), pm_in.size() * sizeof(float));
        rt_->upload_sync(x_in.data(), x_res_hbm_.addr(), x_in.size() * sizeof(uint16_t));
        rt_->upload_sync(pm_in.data(), pre_mix_hbm_.addr(), pm_in.size() * sizeof(float));

        // Zero slot-0 compressor tail state
        std::vector<float> zero_cs(size_t(Dsv41Topology::kCompStateLen) * Dsv41Dims::KV_DIM, 0.0f);
        rt_->upload_sync(zero_cs.data(), comp_kv_state_slot_addr(0u, 0), zero_cs.size() * sizeof(float));
        rt_->upload_sync(zero_cs.data(), comp_score_state_slot_addr(0u, 0), zero_cs.size() * sizeof(float));
        // L2 fuses PostFFN(L1) into Stage 0 -> inject identity post-FFN (post=0, comb=I_4, y=0) so x_res stays x_in!
        {
            std::vector<uint16_t> z_y(size_t(R) * Dsv41Dims::H, 0u);
            std::vector<float> z_post(size_t(R) * 4u, 0.0f);
            std::vector<float> id_comb(size_t(R) * 16u, 0.0f);
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t d = 0; d < 4u; ++d) id_comb[r * 16u + d * 4u + d] = 1.0f;
            }
            const std::array<DirectRuntime::UploadSpan, 3> id_ups = {{
                {z_y.data(), comm_recv_addr(), z_y.size() * sizeof(uint16_t)},
                {z_post.data(), ffn_hc_post_hbm_.addr(), z_post.size() * sizeof(float)},
                {id_comb.data(), ffn_hc_comb_hbm_.addr(), id_comb.size() * sizeof(float)},
            }};
            rt_->upload_batch_sync(id_ups);
        }

        // 3a. Fused Fast Path (br.layers[2].attn_fast)
        DirectPlan& pa2 = *br.layers[2].attn_fast;
        pa2.patch_addr(TAG_WIN_KV, backbone_win_slot_addr(2u, 0));
        pa2.patch_addr(TAG_COMP_KV, comp_kv_slot_addr(0u, 0));
        pa2.patch_addr(TAG_COMP_KV_STATE, comp_kv_state_slot_addr(0u, 0));
        pa2.patch_addr(TAG_COMP_SC_STATE, comp_score_state_slot_addr(0u, 0));
        std::array<DirectPlan*, 1> p2 = {&pa2};
        rt_->flush_patches(p2);
        (void)pa2.run();

        std::vector<uint16_t> h_in(size_t(R) * Dsv41Dims::H);
        std::vector<uint16_t> wqb_idx(size_t(R) * Dsv41Dims::IDX_Q_DIM);
        std::vector<uint16_t> q_l2_fast(size_t(R) * Dsv41Dims::QB_DIM);
        std::vector<uint16_t> win_l2_fast(size_t(R) * Dsv41Dims::KV_DIM);
        std::vector<uint16_t> comp_out(3u * Dsv41Dims::KV_DIM);
        std::vector<uint16_t> idx_k(3u * Dsv41Topology::kIdxHeadDim);
        std::vector<uint16_t> attn_r0_fast_raw(size_t(R) * Dsv41Dims::H);
        rt_->download_sync(br.sram.x_norm, h_in.data(), h_in.size() * sizeof(uint16_t));
        rt_->download_sync(br.sram.q_all, q_l2_fast.data(), q_l2_fast.size() * sizeof(uint16_t));
        rt_->download_sync(backbone_win_slot_addr(2u, 0), win_l2_fast.data(), win_l2_fast.size() * sizeof(uint16_t));
        rt_->download_sync(comp_kv_slot_addr(0u, 0), comp_out.data(), comp_out.size() * sizeof(uint16_t));
        rt_->download_sync(idx_k_slot_addr(0u, 0), idx_k.data(), idx_k.size() * sizeof(uint16_t));
        rt_->download_sync(comm_send_hbm_.addr(), attn_r0_fast_raw.data(), attn_r0_fast_raw.size() * sizeof(uint16_t));

        check_bf16("L2_kvsrc/h_attn_in", h_in, "L2_kvsrc/h_attn_in.bf16.bin", 0.9999);
        check_bf16_fp4("L2_kvsrc/comp_kv_out (fast)", comp_out, "L2_kvsrc/comp_kv_out.bf16.bin", 16u, true, 0.999);
        check_bf16_fp4("L2_kvsrc/idx_k (fast)", idx_k, "L2_kvsrc/idx_k.bf16.bin", 32u, false, 0.999);

        std::vector<uint16_t> ref_l2_attn(size_t(R) * Dsv41Dims::H);
        load_bin("L2_kvsrc/attn_out_r0.bf16.bin", ref_l2_attn.data(), ref_l2_attn.size() * sizeof(uint16_t));
        const double raw_l2_fast_cos = bf16_cos_slice(attn_r0_fast_raw, ref_l2_attn, 0, ref_l2_attn.size());
        std::vector<uint16_t> attn_r0_fast_qkv;
        run_mla_qkv_replay(2u, 0, true, q_l2_fast, attn_r0_fast_qkv);
        char note_l2f[96];
        std::snprintf(note_l2f, sizeof(note_l2f), "(fp8w+fp4c; raw_bf16_kv_cos=%.6f)", raw_l2_fast_cos);
        check_bf16_noted("L2_kvsrc/attn_out_r0 (fast)", attn_r0_fast_qkv, "L2_kvsrc/attn_out_r0.bf16.bin", 0.999, note_l2f);

        // 3b. General Path (attn_pre + slot-isolated comp_r2_1row + comp_r2_finish + plan_mla_win_plus_comp + attn_post)
        rt_->upload_sync(x_in.data(), x_res_hbm_.addr(), x_in.size() * sizeof(uint16_t));
        rt_->upload_sync(zero_cs.data(), comp_kv_state_slot_addr(0u, 0), zero_cs.size() * sizeof(float));
        rt_->upload_sync(zero_cs.data(), comp_score_state_slot_addr(0u, 0), zero_cs.size() * sizeof(float));
        {
            std::vector<uint16_t> z_y(size_t(R) * Dsv41Dims::H, 0u);
            rt_->upload_sync(z_y.data(), comm_recv_addr(), z_y.size() * sizeof(uint16_t));
        }
        (void)br.layers[2].attn_pre->run();
        {
            const uint32_t qb_full = Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM;
            std::vector<uint16_t> q_dq_tmp(size_t(R) * qb_full);
            rt_->download_sync(br.sram.q_dq_full, q_dq_tmp.data(), q_dq_tmp.size() * sizeof(uint16_t));
            for (uint32_t r = 0; r < R; ++r) {
                std::memcpy(wqb_idx.data() + size_t(r) * Dsv41Dims::IDX_Q_DIM,
                            q_dq_tmp.data() + size_t(r) * qb_full + Dsv41Dims::QB_DIM,
                            Dsv41Dims::IDX_Q_DIM * sizeof(uint16_t));
            }
        }
        check_bf16("L2_kvsrc/wqb_idx_r0", wqb_idx, "L2_kvsrc/wqb_idx_r0.bf16.bin", 0.999);

        const auto& lw2 = resident_.weights.layers.at(2);
        DirectPlan& pc1 = *plan_comp_r2_1row_;
        for (uint32_t r = 0; r < R; ++r) {
            pc1.patch_addr(TAG_COMP1_KV_PROJ, comp_kv_f32_hbm_.addr() + uint64_t(r) * Dsv41Dims::KV_DIM * 4ull);
            pc1.patch_addr(TAG_COMP1_SC_PROJ, comp_sc_f32_hbm_.addr() + uint64_t(r) * Dsv41Dims::KV_DIM * 4ull);
            pc1.patch_addr(TAG_COMP_KV_STATE, comp_kv_state_slot_addr(0u, 0));
            pc1.patch_addr(TAG_COMP_SC_STATE, comp_score_state_slot_addr(0u, 0));
            pc1.patch_addr(TAG_COMP1_NORM_W, lw2.comp_norm.addr);
            pc1.patch_addr(TAG_COMP1_POS, rope_pos_hbm_.addr() + uint64_t(r) * 4ull);
            pc1.patch_addr(TAG_COMP1_LAT_OUT, comp_lat_hbm_.addr() + uint64_t(r) * Dsv41Dims::KV_DIM * 2ull);
            pc1.patch_addr(TAG_COMP1_VAL_OUT, comp_valid_hbm_.addr() + uint64_t(r) * 4ull);
            std::array<DirectPlan*, 1> p_c = {&pc1};
            rt_->flush_patches(p_c);
            (void)pc1.run();
        }
        (void)br.layers[2].comp_r2_finish->run();

        // Extract odd rows {1, 3, 5} of pre-RoPE comp_lat_hbm_ -> [3, 512] & idx_w_hbm_ -> [6, 32]
        std::vector<uint16_t> all_lat(size_t(R) * Dsv41Dims::KV_DIM);
        std::vector<uint16_t> comp_lat3(3u * Dsv41Dims::KV_DIM);
        std::vector<uint16_t> idx_w_raw(size_t(R) * Dsv41Topology::kIdxHeads);
        std::vector<int32_t> comp_val_gen(R, 0);
        std::vector<uint16_t> q_l2_gen(size_t(R) * Dsv41Dims::QB_DIM);
        std::vector<uint16_t> win_l2_gen(size_t(R) * Dsv41Dims::KV_DIM);
        std::vector<uint16_t> comp_out_gen(3u * Dsv41Dims::KV_DIM);
        rt_->download_sync(comp_lat_hbm_.addr(), all_lat.data(), all_lat.size() * sizeof(uint16_t));
        rt_->download_sync(comp_valid_hbm_.addr(), comp_val_gen.data(), comp_val_gen.size() * sizeof(int32_t));
        rt_->download_sync(q_all_hbm_.addr(), q_l2_gen.data(), q_l2_gen.size() * sizeof(uint16_t));
        rt_->download_sync(backbone_win_slot_addr(2u, 0), win_l2_gen.data(), win_l2_gen.size() * sizeof(uint16_t));
        rt_->download_sync(comp_kv_slot_addr(0u, 0), comp_out_gen.data(), comp_out_gen.size() * sizeof(uint16_t));
        for (uint32_t g = 0; g < 3u; ++g) {
            std::memcpy(comp_lat3.data() + size_t(g) * Dsv41Dims::KV_DIM,
                        all_lat.data() + size_t(2u * g + 1u) * Dsv41Dims::KV_DIM,
                        Dsv41Dims::KV_DIM * sizeof(uint16_t));
        }
        rt_->download_sync(idx_w_hbm_.addr(), idx_w_raw.data(), idx_w_raw.size() * sizeof(uint16_t));

        // 1-line silicon diagnostic comparing Fast vs General Path intermediates on L2_kvsrc!
        {
            std::vector<uint16_t> ref_lat3(3u * Dsv41Dims::KV_DIM);
            load_bin("L2_kvsrc/comp_kv_latent.bf16.bin", ref_lat3.data(), ref_lat3.size() * sizeof(uint16_t));
            std::printf("  [DIAG L2_gen] valid=[%d,%d,%d,%d,%d,%d] lat_row_cos=[%.6f,%.6f,%.6f] "
                        "q_f_vs_g=%.6f win_f_vs_g=%.6f comp_f_vs_g=%.6f\n",
                        comp_val_gen[0], comp_val_gen[1], comp_val_gen[2],
                        comp_val_gen[3], comp_val_gen[4], comp_val_gen[5],
                        bf16_cos_slice(comp_lat3, ref_lat3, 0 * Dsv41Dims::KV_DIM, Dsv41Dims::KV_DIM),
                        bf16_cos_slice(comp_lat3, ref_lat3, 1 * Dsv41Dims::KV_DIM, Dsv41Dims::KV_DIM),
                        bf16_cos_slice(comp_lat3, ref_lat3, 2 * Dsv41Dims::KV_DIM, Dsv41Dims::KV_DIM),
                        bf16_cos_slice(q_l2_fast, q_l2_gen, 0, q_l2_fast.size()),
                        bf16_cos_slice(win_l2_fast, win_l2_gen, 0, win_l2_fast.size()),
                        bf16_cos_slice(comp_out, comp_out_gen, 0, comp_out.size()));
            std::fflush(stdout);
        }

        check_bf16("L2_kvsrc/comp_kv_latent (gen)", comp_lat3, "L2_kvsrc/comp_kv_latent.bf16.bin", 0.999);
        check_bf16("L2_kvsrc/idx_weights_raw (gen)", idx_w_raw, "L2_kvsrc/idx_weights_raw.bf16.bin", 0.999);

        DirectPlan& pm2 = *br.plan_mla_win_plus_comp;
        pm2.patch_addr(TAG_SLOT_Q, q_all_hbm_.addr());
        pm2.patch_addr(TAG_SLOT_O, o_bf16_hbm_.addr());
        pm2.patch_addr(TAG_WIN_KV, backbone_win_slot_addr(2u, 0));
        pm2.patch_addr(TAG_SLOT_WIN_MASK, win_mask_hbm_.addr());
        pm2.patch_addr(TAG_SLOT_ROPE_POS, rope_pos_hbm_.addr());
        pm2.patch_addr(TAG_SLOT_ATTN_SINK, lw2.attn_sink.addr);
        pm2.patch_addr(TAG_SLOT_ROPE_COS, rope_yarn_cos_hbm_.addr());
        pm2.patch_addr(TAG_SLOT_ROPE_SIN, rope_yarn_sin_hbm_.addr());
        pm2.patch_addr(TAG_COMP_KV, comp_kv_slot_addr(0u, 0));
        pm2.patch_addr(TAG_SLOT_COMP_MASK, comp_mask_r2_hbm_.addr());
        std::array<DirectPlan*, 3> gen_chain = {&pm2, br.plan_o_group_quant.get(), br.layers[2].attn_post.get()};
        (void)rt_->run_chain(gen_chain);

        std::vector<uint16_t> attn_r0_gen_raw(size_t(R) * Dsv41Dims::H);
        rt_->download_sync(comm_send_hbm_.addr(), attn_r0_gen_raw.data(), attn_r0_gen_raw.size() * sizeof(uint16_t));
        const double raw_l2_gen_cos = bf16_cos_slice(attn_r0_gen_raw, ref_l2_attn, 0, ref_l2_attn.size());
        const double attn_f_vs_g = bf16_cos_slice(attn_r0_fast_raw, attn_r0_gen_raw, 0, attn_r0_gen_raw.size());

        std::vector<uint16_t> attn_r0_gen_qkv;
        run_mla_qkv_replay(2u, 0, true, q_l2_gen, attn_r0_gen_qkv);
        char note_l2g[128];
        std::snprintf(note_l2g, sizeof(note_l2g), "(fp8w+fp4c; raw=%.6f f_vs_g=%.6f)", raw_l2_gen_cos, attn_f_vs_g);
        check_bf16_noted("L2_kvsrc/attn_out_r0 (gen)", attn_r0_gen_qkv, "L2_kvsrc/attn_out_r0.bf16.bin", 0.999, note_l2g);
    }

    // -------------------------------------------------------------------------
    // Section 4: L14_engram/ (Engram L14 safetensors + Ratio-2 KV Source + Indexer + mHC!)
    // -------------------------------------------------------------------------
    std::printf("[Section 4/5] L14_engram/\n");
    {
        std::vector<uint16_t> x_in(size_t(R) * Dsv41Dims::HC_MULT * Dsv41Dims::H);
        std::vector<float> pm_in(size_t(R) * Dsv41Dims::HC_MULT);
        load_bin("L14_engram/x_in.bf16.bin", x_in.data(), x_in.size() * sizeof(uint16_t));
        load_bin("L14_engram/pre_mix_in.f32.bin", pm_in.data(), pm_in.size() * sizeof(float));
        rt_->upload_sync(x_in.data(), x_res_hbm_.addr(), x_in.size() * sizeof(uint16_t));
        rt_->upload_sync(pm_in.data(), pre_mix_hbm_.addr(), pm_in.size() * sizeof(float));

        std::vector<float> zero_cs(size_t(Dsv41Topology::kCompStateLen) * Dsv41Dims::KV_DIM, 0.0f);
        rt_->upload_sync(zero_cs.data(), comp_kv_state_slot_addr(2u, 0), zero_cs.size() * sizeof(float));
        rt_->upload_sync(zero_cs.data(), comp_score_state_slot_addr(2u, 0), zero_cs.size() * sizeof(float));

        std::vector<int32_t> hash_i32(size_t(R) * EngramDims::kHashCols, 0);
        std::array<int64_t, EngramDims::kHashCols> h24{};
        for (uint32_t r = 0; r < R; ++r) {
            engram_hasher_.hash_position(1u, slots_[0].engram_history, static_cast<int32_t>(r), h24);
            for (uint32_t c = 0; c < EngramDims::kHashCols; ++c) {
                hash_i32[size_t(r) * EngramDims::kHashCols + c] = static_cast<int32_t>(h24[c]);
            }
        }
        check_i32_file("L14_engram/engram_hash_ids", hash_i32, "L14_engram/engram_hash_ids.i32.bin");

        run_engram_layer(br, 14u, rows);
        std::vector<uint16_t> raw_emb(size_t(R) * EngramDims::kConcatDim);
        std::vector<uint16_t> x_post_eng(x_in.size());
        rt_->download_sync(br.sram.eng_dec, raw_emb.data(), raw_emb.size() * sizeof(uint16_t));
        rt_->download_sync(x_res_hbm_.addr(), x_post_eng.data(), x_post_eng.size() * sizeof(uint16_t));
        check_bf16("L14_engram/engram_raw_emb", raw_emb, "L14_engram/engram_raw_emb.bf16.bin", 0.9999);
        check_bf16("L14_engram/x_post_engram", x_post_eng, "L14_engram/x_post_engram.bf16.bin", 0.9995);

        DirectPlan& pa14 = *br.layers[14].attn_fast;
        pa14.patch_addr(TAG_WIN_KV, backbone_win_slot_addr(14u, 0));
        pa14.patch_addr(TAG_COMP_KV, comp_kv_slot_addr(2u, 0));
        pa14.patch_addr(TAG_COMP_KV_STATE, comp_kv_state_slot_addr(2u, 0));
        pa14.patch_addr(TAG_COMP_SC_STATE, comp_score_state_slot_addr(2u, 0));
        std::array<DirectPlan*, 1> p14 = {&pa14};
        rt_->flush_patches(p14);
        (void)pa14.run();
        {
            const std::array<int32_t, 2> lid14 = {14, static_cast<int32_t>(br.layers.size())};
            rt_->upload_sync(lid14.data(), hc_attn_lid_hbm_.addr(), sizeof(lid14));
            (void)br.plan_hc_attn_mix->run();
        }

        std::vector<float> a_pre(size_t(R) * 4u), a_post(size_t(R) * 4u), a_comb(size_t(R) * 16u);
        std::vector<uint16_t> wqb_idx(size_t(R) * Dsv41Dims::IDX_Q_DIM);
        std::vector<uint16_t> q_l14(size_t(R) * Dsv41Dims::QB_DIM);
        std::vector<uint16_t> comp_out(3u * Dsv41Dims::KV_DIM);
        std::vector<uint16_t> idx_k(3u * Dsv41Topology::kIdxHeadDim);
        std::vector<uint16_t> attn_r0_raw(size_t(R) * Dsv41Dims::H);
        rt_->download_sync(attn_hc_pre_hbm_.addr(), a_pre.data(), a_pre.size() * sizeof(float));
        rt_->download_sync(attn_hc_post_hbm_.addr(), a_post.data(), a_post.size() * sizeof(float));
        rt_->download_sync(attn_hc_comb_hbm_.addr(), a_comb.data(), a_comb.size() * sizeof(float));
        rt_->download_sync(br.sram.q_all, q_l14.data(), q_l14.size() * sizeof(uint16_t));
        rt_->download_sync(comp_kv_slot_addr(2u, 0), comp_out.data(), comp_out.size() * sizeof(uint16_t));
        rt_->download_sync(idx_k_slot_addr(2u, 0), idx_k.data(), idx_k.size() * sizeof(uint16_t));
        rt_->download_sync(comm_send_hbm_.addr(), attn_r0_raw.data(), attn_r0_raw.size() * sizeof(uint16_t));
        // Verify L14 K6 indexer Q via attn_pre (attn_fast skips idx_q on short-ctx R<=6!)
        (void)br.layers[14].attn_pre->run();
        {
            const uint32_t qb_full = Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM;
            std::vector<uint16_t> q_dq_tmp(size_t(R) * qb_full);
            rt_->download_sync(br.sram.q_dq_full, q_dq_tmp.data(), q_dq_tmp.size() * sizeof(uint16_t));
            for (uint32_t r = 0; r < R; ++r) {
                std::memcpy(wqb_idx.data() + size_t(r) * Dsv41Dims::IDX_Q_DIM,
                            q_dq_tmp.data() + size_t(r) * qb_full + Dsv41Dims::QB_DIM,
                            Dsv41Dims::IDX_Q_DIM * sizeof(uint16_t));
            }
        }
        check_f32_file("L14_engram/attn_hc_pre", a_pre, "L14_engram/attn_hc_pre.f32.bin", 0.9999);
        check_f32_file("L14_engram/attn_hc_post", a_post, "L14_engram/attn_hc_post.f32.bin", 0.9999);
        check_f32_file("L14_engram/attn_hc_comb", a_comb, "L14_engram/attn_hc_comb.f32.bin", 0.9999);
        check_bf16("L14_engram/wqb_idx_r0", wqb_idx, "L14_engram/wqb_idx_r0.bf16.bin", 0.999);
        check_bf16_fp4("L14_engram/comp_kv_out", comp_out, "L14_engram/comp_kv_out.bf16.bin", 16u, true, 0.999);
        check_bf16_fp4("L14_engram/idx_k", idx_k, "L14_engram/idx_k.bf16.bin", 32u, false, 0.999);

        std::vector<uint16_t> ref_l14_attn(size_t(R) * Dsv41Dims::H);
        load_bin("L14_engram/attn_out_r0.bf16.bin", ref_l14_attn.data(), ref_l14_attn.size() * sizeof(uint16_t));
        const double raw_l14_cos = bf16_cos_slice(attn_r0_raw, ref_l14_attn, 0, ref_l14_attn.size());
        std::vector<uint16_t> attn_r0_qkv;
        run_mla_qkv_replay(14u, 2, true, q_l14, attn_r0_qkv);
        char note_l14[96];
        std::snprintf(note_l14, sizeof(note_l14), "(fp8w+fp4c; raw_bf16_kv_cos=%.6f)", raw_l14_cos);
        check_bf16_noted("L14_engram/attn_out_r0", attn_r0_qkv, "L14_engram/attn_out_r0.bf16.bin", 0.999, note_l14);

        std::vector<uint16_t> attn_full(size_t(R) * Dsv41Dims::H);
        load_bin("L14_engram/attn_out.bf16.bin", attn_full.data(), attn_full.size() * sizeof(uint16_t));
        rt_->upload_sync(attn_full.data(), comm_recv_addr(), attn_full.size() * sizeof(uint16_t));
        (void)br.layers[14].ffn->run();
        {
            const std::array<int32_t, 2> lid14 = {14, static_cast<int32_t>(br.layers.size())};
            rt_->upload_sync(lid14.data(), hc_ffn_lid_hbm_.addr(), sizeof(lid14));
            (void)br.plan_hc_ffn_mix->run();
        }

        std::vector<float> f_pre(size_t(R) * 4u), f_post(size_t(R) * 4u), f_comb(size_t(R) * 16u);
        rt_->download_sync(pre_mix_hbm_.addr(), f_pre.data(), f_pre.size() * sizeof(float));
        rt_->download_sync(ffn_hc_post_hbm_.addr(), f_post.data(), f_post.size() * sizeof(float));
        rt_->download_sync(ffn_hc_comb_hbm_.addr(), f_comb.data(), f_comb.size() * sizeof(float));
        check_f32_file("L14_engram/ffn_hc_pre", f_pre, "L14_engram/ffn_hc_pre.f32.bin", 0.9999);
        check_f32_file("L14_engram/ffn_hc_post", f_post, "L14_engram/ffn_hc_post.f32.bin", 0.9999);
        check_f32_file("L14_engram/ffn_hc_comb", f_comb, "L14_engram/ffn_hc_comb.f32.bin", 0.9999);
    }

    // -------------------------------------------------------------------------
    // Section 5: L39_head_mtp/ (Final Norm + TP4 LM Head + MTP Seed + MTP-0 Chain + MTP-2 32K Markov!)
    // -------------------------------------------------------------------------
    std::printf("[Section 5/5] L39_head_mtp/\n");
    {
        // 5a. Final Norm + LM Head + Local Argmax (pos 5 == 11111 ' Paris' on Rank 0!)
        std::vector<uint16_t> x_l39_out(size_t(R) * Dsv41Dims::HC_MULT * Dsv41Dims::H);
        std::vector<float> pm_fin(size_t(R) * Dsv41Dims::HC_MULT);
        load_bin("L39_head_mtp/x_l39_out.bf16.bin", x_l39_out.data(), x_l39_out.size() * sizeof(uint16_t));
        load_bin("L39_head_mtp/pre_mix_final.f32.bin", pm_fin.data(), pm_fin.size() * sizeof(float));
        rt_->upload_sync(x_l39_out.data(), x_res_hbm_.addr(), x_l39_out.size() * sizeof(uint16_t));
        rt_->upload_sync(pm_fin.data(), pre_mix_hbm_.addr(), pm_fin.size() * sizeof(float));

        (void)br.plan_lm_head->run();

        std::vector<uint16_t> h_fin(size_t(R) * Dsv41Dims::H);
        std::vector<uint16_t> lm_r0(size_t(R) * Dsv41Topology::kVocabShardTp4);
        std::vector<float> arg_val(R);
        std::vector<int32_t> arg_idx(R);
        rt_->download_sync(br.sram.head_norm, h_fin.data(), h_fin.size() * sizeof(uint16_t));
        rt_->download_sync(logits_hbm_.addr(), lm_r0.data(), lm_r0.size() * sizeof(uint16_t));
        rt_->download_sync(argmax_val_hbm_.addr(), arg_val.data(), arg_val.size() * sizeof(float));
        rt_->download_sync(argmax_id_hbm_.addr(), arg_idx.data(), arg_idx.size() * sizeof(int32_t));
        check_bf16("L39/h_final_norm", h_fin, "L39_head_mtp/h_final_norm.bf16.bin", 0.9999);
        check_bf16("L39/lm_logits_r0", lm_r0, "L39_head_mtp/lm_logits_r0.bf16.bin", 0.9999);
        check_f32_file("L39/lm_argmax_r0_val", arg_val, "L39_head_mtp/lm_argmax_r0_val.f32.bin", 0.9999);
        check_i32_file("L39/lm_argmax_r0_idx", arg_idx, "L39_head_mtp/lm_argmax_r0_idx.i32.bin");

        // 5b. MTP-0 Seed (`mtp.0.f8.main_proj` + `main_norm` + 3-stage MTP window KV seeding)
        const char* tgt_files[3] = {"L39_head_mtp/x_l37.bf16.bin", "L39_head_mtp/x_l38.bf16.bin", "L39_head_mtp/x_l39.bf16.bin"};
        std::vector<uint16_t> x_tgt(size_t(R) * Dsv41Dims::HC_MULT * Dsv41Dims::H);
        std::vector<uint16_t> h_avg(size_t(R) * Dsv41Dims::H);
        for (uint32_t ti = 0; ti < 3u; ++ti) {
            load_bin(tgt_files[ti], x_tgt.data(), x_tgt.size() * sizeof(uint16_t));
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t c = 0; c < Dsv41Dims::H; ++c) {
                    float sum = 0.0f;
                    for (uint32_t s = 0; s < Dsv41Dims::HC_MULT; ++s) {
                        sum += bf16_to_f32(x_tgt[(size_t(r) * Dsv41Dims::HC_MULT + s) * Dsv41Dims::H + c]);
                    }
                    h_avg[size_t(r) * Dsv41Dims::H + c] = f32_to_bf16(sum * 0.25f);
                }
            }
            rt_->upload_sync(h_avg.data(), target_h_hbm_[ti].addr(), h_avg.size() * sizeof(uint16_t));
        }

        upload_step_meta_r6(prompt_toks);
        std::vector<uint16_t> zero_win(size_t(Dsv41Topology::kWindowBufCap) * Dsv41Dims::KV_DIM, 0u);
        for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers; ++st) {
            rt_->upload_sync(zero_win.data(), mtp_win_slot_addr(st, 0), zero_win.size() * sizeof(uint16_t));
        }

        if (br.plan_mtp_seed) {
            (void)br.plan_mtp_seed->run();
            std::vector<uint16_t> mtp0_proj(size_t(R) * Dsv41Dims::H);
            rt_->download_sync(br.sram.x_norm, mtp0_proj.data(), mtp0_proj.size() * sizeof(uint16_t));
            check_bf16("L39/mtp0_proj_out", mtp0_proj, "L39_head_mtp/mtp0_proj_out.bf16.bin", 0.999);
        } else {
            ++n_fail;
            std::printf("  [FAIL] L39/mtp0_proj_out (plan_mtp_seed not compiled!)\n");
        }

        // 5c. MTP-0 Full Stage Forward (Embed -> 3-plan chained 64-head Attn -> Sharded FFN -> PostFFN -> mtp0_out_r0!)
        if (mtp_buckets_.find(Dsv41Topology::kDsparkBlockSize) == mtp_buckets_.end()) {
            ++n_fail;
            std::printf("  [FAIL] L39/mtp0_out_r0 (MTP R=5 bucket not compiled!)\n");
        } else {
            MtpBucketRuntime& mbr = *mtp_buckets_.at(Dsv41Topology::kDsparkBlockSize);
            constexpr uint32_t Rm = Dsv41Topology::kDsparkBlockSize;

            std::vector<int32_t> d_in(Rm);
            load_bin("L39_head_mtp/mtp_draft_input_ids.i32.bin", d_in.data(), d_in.size() * sizeof(int32_t));
            std::array<int32_t, Rm> d_pos{};
            std::array<int32_t, 2u * Rm> d_slots{};
            std::vector<uint16_t> d_mask(size_t(Rm) * Dsv41Topology::kWindowBufCap, kBf16NegInf);
            for (uint32_t k = 0; k < Rm; ++k) {
                d_pos[k] = static_cast<int32_t>(R + k);  // 6..10
                d_slots[2u * k + 0u] = static_cast<int32_t>(Dsv41Topology::kWindowRingDepth + k);
                d_slots[2u * k + 1u] = 0;
                fill_mtp_mask_row(static_cast<int32_t>(R - 1u), d_mask.data() + size_t(k) * Dsv41Topology::kWindowBufCap);
            }
            rt_->upload_sync(d_in.data(), token_ids_hbm_.addr(), d_in.size() * sizeof(int32_t));
            rt_->upload_sync(d_pos.data(), mtp_pos_hbm_.addr(), sizeof(d_pos));
            rt_->upload_sync(d_slots.data(), mtp_kv_slots_hbm_.addr(), sizeof(d_slots));
            rt_->upload_sync(d_mask.data(), mtp_mask_hbm_.addr(), d_mask.size() * sizeof(uint16_t));

            (void)mbr.plan_embed->run();
            mbr.last_draft_slot = -1;
            const uint64_t win0 = mtp_win_slot_addr(0u, 0);
            mbr.attn_hg01[0]->patch_addr(TAG_WIN_KV, win0);
            mbr.attn_hg23[0]->patch_addr(TAG_WIN_KV, win0);
            std::array<DirectPlan*, 3> m0_chain = {
                mbr.attn_prep[0].get(), mbr.attn_hg01[0].get(), mbr.attn_hg23[0].get()};
            (void)rt_->run_chain(m0_chain);

            (void)mbr.ffn[0]->run();
            rt_->copy_sync(comm_send_hbm_.addr(), comm_recv_addr(), uint64_t(Rm) * Dsv41Dims::H * 2ull);
            (void)mbr.plan_post_ffn->run();

            constexpr uint32_t kMtpRowElems = Dsv41Dims::HC_MULT * Dsv41Dims::H;
            std::vector<uint16_t> mtp0_out_raw(size_t(Rm) * kMtpRowElems);
            std::vector<uint16_t> ref_mtp0_out(size_t(Rm) * kMtpRowElems);
            rt_->download_sync(mtp_x_res_hbm_.addr(), mtp0_out_raw.data(), mtp0_out_raw.size() * sizeof(uint16_t));
            load_bin("L39_head_mtp/mtp0_out_r0.bf16.bin", ref_mtp0_out.data(), ref_mtp0_out.size() * sizeof(uint16_t));
            const double raw_mtp0_cos = bf16_cos_slice(mtp0_out_raw, ref_mtp0_out, 0, ref_mtp0_out.size());

            // 2-line silicon diagnostic for MTP-0 routing, plan1, router logits & FFN output norms!
            {
                std::vector<int32_t> tk_idx(size_t(Rm) * Dsv41Topology::kMtpTopK, -1);
                std::vector<int32_t> pl1(1u + 2u * Rm * Dsv41Topology::kMtpTopK, -1);
                std::vector<float> rl(size_t(Rm) * Dsv41Topology::kMtpRoutedExperts, 0.0f);
                std::vector<uint16_t> ffn_r0(size_t(Rm) * Dsv41Dims::H, 0u);
                rt_->download_sync(mbr.sram.topk_idx, tk_idx.data(), tk_idx.size() * sizeof(int32_t));
                rt_->download_sync(mbr.sram.plan1, pl1.data(), pl1.size() * sizeof(int32_t));
                rt_->download_sync(mbr.sram.router_logits, rl.data(), rl.size() * sizeof(float));
                rt_->download_sync(comm_send_hbm_.addr(), ffn_r0.data(), ffn_r0.size() * sizeof(uint16_t));

                std::printf("  [DIAG MTP0] raw_row_cos=[");
                for (uint32_t r = 0; r < Rm; ++r) {
                    std::printf("%s%.6f", r ? "," : "", bf16_cos_slice(mtp0_out_raw, ref_mtp0_out, size_t(r) * kMtpRowElems, kMtpRowElems));
                }
                std::printf("] topk=[");
                for (uint32_t r = 0; r < Rm; ++r) {
                    std::printf("%s%d,%d,%d", r ? "|" : "", tk_idx[3 * r + 0], tk_idx[3 * r + 1], tk_idx[3 * r + 2]);
                }
                const int32_t s_mtp = int32_t(Rm * Dsv41Topology::kMtpTopK);
                const int32_t used = std::max(0, std::min<int32_t>(pl1[0], s_mtp));
                std::printf("] plan1_used=%d\n", pl1[0]);
                std::printf("  [DIAG MTP0] plan1=[");
                for (int32_t s = 0; s < used; ++s) {
                    std::printf("%s(e%d,r%d)", s ? "," : "", pl1[1 + s], pl1[1 + s_mtp + s]);
                }
                std::printf("] rl_top1=[");
                for (uint32_t r = 0; r < Rm; ++r) {
                    uint32_t be = 0;
                    float bv = -1e30f;
                    for (uint32_t e = 0; e < Dsv41Topology::kMtpRoutedExperts; ++e) {
                        const float v = rl[size_t(r) * Dsv41Topology::kMtpRoutedExperts + e];
                        if (v > bv) {
                            bv = v;
                            be = e;
                        }
                    }
                    std::printf("%sr%u:%u(%.3f)", r ? "," : "", r, be, bv);
                }
                std::printf("] ffn_l2=[");
                for (uint32_t r = 0; r < Rm; ++r) {
                    double s2 = 0.0;
                    for (uint32_t c = 0; c < Dsv41Dims::H; ++c) {
                        const double v = bf16_to_f32(ffn_r0[size_t(r) * Dsv41Dims::H + c]);
                        s2 += v * v;
                    }
                    std::printf("%s%.2f", r ? "," : "", std::sqrt(s2));
                }
                std::printf("]\n");
                std::fflush(stdout);
            }

            // FP8-g32 KV parity replay for MTP-0 (quantize prompt KV [0..5] & draft KV [176..180] in mtp_win_kv[0])
            (void)mbr.plan_embed->run();
            (void)mbr.attn_prep[0]->run();
            {
                std::vector<uint16_t> kv_p(size_t(R) * Dsv41Dims::KV_DIM);
                std::vector<uint16_t> kv_d(size_t(Rm) * Dsv41Dims::KV_DIM);
                const uint64_t draft_off = uint64_t(Dsv41Topology::kWindowRingDepth) * Dsv41Dims::KV_DIM * 2ull;
                rt_->download_sync(win0, kv_p.data(), kv_p.size() * sizeof(uint16_t));
                rt_->download_sync(win0 + draft_off, kv_d.data(), kv_d.size() * sizeof(uint16_t));
                quant_dequant_fp8_g32_bf16(kv_p);
                quant_dequant_fp8_g32_bf16(kv_d);
                rt_->upload_sync(kv_p.data(), win0, kv_p.size() * sizeof(uint16_t));
                rt_->upload_sync(kv_d.data(), win0 + draft_off, kv_d.size() * sizeof(uint16_t));
            }
            std::array<DirectPlan*, 4> m0_fp8_chain = {
                mbr.attn_hg01[0].get(), mbr.attn_hg23[0].get(), mbr.ffn[0].get(), mbr.plan_post_ffn.get()};
            (void)rt_->run_chain(m0_fp8_chain);

            std::vector<uint16_t> mtp0_out_fp8(size_t(Rm) * kMtpRowElems);
            rt_->download_sync(mtp_x_res_hbm_.addr(), mtp0_out_fp8.data(), mtp0_out_fp8.size() * sizeof(uint16_t));
            {
                std::vector<int32_t> tk_idx(size_t(Rm) * Dsv41Topology::kMtpTopK, -1);
                rt_->download_sync(mbr.sram.topk_idx, tk_idx.data(), tk_idx.size() * sizeof(int32_t));
                std::printf("  [DIAG MTP0-FP8KV] row_cos=[");
                for (uint32_t r = 0; r < Rm; ++r) {
                    std::printf("%s%.6f", r ? "," : "", bf16_cos_slice(mtp0_out_fp8, ref_mtp0_out, size_t(r) * kMtpRowElems, kMtpRowElems));
                }
                std::printf("] topk=[");
                for (uint32_t r = 0; r < Rm; ++r) {
                    std::printf("%s%d,%d,%d", r ? "|" : "", tk_idx[3 * r + 0], tk_idx[3 * r + 1], tk_idx[3 * r + 2]);
                }
                std::printf("]\n");
                std::fflush(stdout);
            }
            char note_mtp0[96];
            std::snprintf(note_mtp0, sizeof(note_mtp0), "(fp8kv; raw_bf16_kv_cos=%.6f)", raw_mtp0_cos);
            check_bf16_noted("L39/mtp0_out_r0 (3-plan chain)",
                             mtp0_out_fp8,
                             "L39_head_mtp/mtp0_out_r0.bf16.bin",
                             0.995,
                             note_mtp0,
                             0.05);

            // 5d. MTP-2 32K Draft Head + Zero-Patch Chained 5-Step Autoregressive Markov Bigram Decoding!
            std::vector<uint16_t> h_pre(size_t(Rm) * Dsv41Dims::H);
            load_bin("L39_head_mtp/mtp2_h_pre_norm.bf16.bin", h_pre.data(), h_pre.size() * sizeof(uint16_t));
            std::vector<uint16_t> x_m2(size_t(Rm) * Dsv41Dims::HC_MULT * Dsv41Dims::H, 0u);
            std::vector<float> pm_m2(size_t(Rm) * Dsv41Dims::HC_MULT, 0.0f);
            for (uint32_t k = 0; k < Rm; ++k) {
                std::memcpy(x_m2.data() + size_t(k) * Dsv41Dims::HC_MULT * Dsv41Dims::H,
                            h_pre.data() + size_t(k) * Dsv41Dims::H,
                            Dsv41Dims::H * sizeof(uint16_t));
                pm_m2[size_t(k) * Dsv41Dims::HC_MULT + 0u] = 1.0f;
            }
            rt_->upload_sync(x_m2.data(), mtp_x_res_hbm_.addr(), x_m2.size() * sizeof(uint16_t));
            rt_->upload_sync(pm_m2.data(), mtp_pre_mix_hbm_.addr(), pm_m2.size() * sizeof(float));

            (void)mbr.plan_draft_head->run();

            std::vector<uint16_t> m2_norm(size_t(Rm) * Dsv41Dims::H);
            std::vector<uint16_t> d32k_lg(size_t(Rm) * Dsv41Topology::kDraftVocab);
            rt_->download_sync(mbr.sram.head_norm, m2_norm.data(), m2_norm.size() * sizeof(uint16_t));
            rt_->download_sync(mtp_draft_logits_hbm_.addr(), d32k_lg.data(), d32k_lg.size() * sizeof(uint16_t));
            check_bf16("L39/mtp2_h_normed", m2_norm, "L39_head_mtp/mtp2_h_normed.bf16.bin", 0.9999);
            check_bf16("L39/draft_32k_logits", d32k_lg, "L39_head_mtp/draft_32k_logits.bf16.bin", 0.9999);

            int32_t prev_tok = d_in[0];  // 11111 (' Paris')
            rt_->upload_sync(&prev_tok, mtp_markov_toks_hbm_.addr(), sizeof(int32_t));
            std::array<DirectPlan*, Dsv41Topology::kDsparkBlockSize> mk_chain = {
                markov_plans_b1_[0].get(),
                markov_plans_b1_[1].get(),
                markov_plans_b1_[2].get(),
                markov_plans_b1_[3].get(),
                markov_plans_b1_[4].get(),
            };
            (void)rt_->run_chain(mk_chain);
            std::array<int32_t, Rm * 64u> ids_buf{};
            std::array<int32_t, Rm * 64u> toks_buf{};
            const std::array<DirectRuntime::DownloadSpan, 2> mk_dls = {{
                {mtp_markov_ids_hbm_.addr(), ids_buf.data(), sizeof(ids_buf)},
                {mtp_markov_toks_hbm_.addr() + 256ull, toks_buf.data(), sizeof(toks_buf)},
            }};
            rt_->download_batch_sync(mk_dls);
            std::vector<int32_t> got_argmax(Rm, 0), got_tokens(Rm, 0);
            for (uint32_t k = 0; k < Rm; ++k) {
                got_argmax[k] = ids_buf[k * 64u];
                got_tokens[k] = toks_buf[k * 64u];
            }
            check_i32_file("L39/draft_32k_argmax", got_argmax, "L39_head_mtp/draft_32k_argmax.i32.bin");
            check_i32_file("L39/draft_32k_tokens", got_tokens, "L39_head_mtp/draft_32k_tokens.i32.bin");
        }
    }

    std::printf("=== Full-Model Parity Summary: %u PASSED, %u FAILED ===\n", n_pass, n_fail);
    std::fflush(stdout);
    return (n_fail == 0) ? 0 : 1;
}

}  // namespace ep4_direct
