// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL Chunk-Parallel (CP4) Prefill (`csrc/engine/dsv41_cp4_prefill.cpp`).
//
// Architecture:
//   - At startup (`~0.12 s`), gathers unsharded Attention (qb_main, wo_a, wo_b, attn_sink) + Shared Expert
//     (w13, w2) FP8 weights across all 4 ranks via `hcclAllGather` (~5.70 GiB total, ZERO `.ep4w` repacking!).
//   - Processes `4 * Tp` tokens per round (`Tp in {1024, 2048, 4096}` -> up to 16,384 global tokens/round):
//       * Rank r owns global slice `[H_0 + r*Tp .. H_0 + (r+1)*Tp - 1]`.
//       * Window seam: tiny 176 KiB `hcclAllGather` per layer hands Rank r-1's last 128 rows to Rank r
//         and Rank 3's last 176 rows into every rank's persistent sliding-window ring buffer!
//       * KV-source seam (ONLY 4/40 layers: L2, L8, L14, L20): `hcclAllGather` writes all 4 ranks'
//         compressed KV & idx_k directly in-place into `global_comp_kv_hbm_[pool]` / `global_idx_k_hbm_[pool]`
//         (+ `hcclBroadcast(root=3)` of 64-row ratio-2 compressor state on L2/L8/L14).
//       * Attention (all 64 heads locally via `pfQ64` / `B=64, M=64` FP8-cached K6 MLA) & 4-shard Shared Expert
//         execute with ZERO Attention or Shared-Expert AllReduces!
//       * Routed FP4 MoE runs ONCE per layer across all `4 * Tp <= 16,384` global tokens (with `cap=512`
//         RMW-SRAM tiles -> 46.94/48.00 MiB SRAM!), followed by a single `hcclReduceScatter(bf16)` (`4*Tp -> Tp`).
#include "dsv41_prefill_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace dk = ep4::direct_kernels;

namespace ep4_direct {

using namespace pf_detail;

namespace {

constexpr uint32_t kCp4Moe512Same2Pool = 6u;   // 6 x 2 = 12 hot cap=512 tiles (1x FP4 expand per pair!)
constexpr uint32_t kCp4Moe32QuadPool = 0u;     // 3 singles/wave (rare at Tp=4096)
constexpr uint32_t kCp4Moe64QuadPool = 0u;     // 3 singles/wave (rare at Tp=4096)
constexpr uint32_t kCp4Moe128QuadPool = 2u;    // 2 x 4 = 8 + 3 single = 11 tiles/wave
constexpr uint32_t kCp4Moe256QuadPool = 4u;    // 4 x 4 = 16 + 3 single = 19 tiles/wave
constexpr uint32_t kCp4Moe384QuadPool = 4u;    // 4 x 4 = 16 + 3 single = 19 tiles/wave
constexpr uint32_t kCp4Moe512QuadPool = 4u;    // 4 x 4 = 16 + 3 single = 19 tiles/wave
constexpr uint32_t kCp4MoeSinglePool = 3u;

}  // namespace

// =============================================================================
// Cp4SramLayout (CPU-Testable & Verified <= 48.00 MiB, >= +64 KiB!)
// =============================================================================

Cp4SramLayout Cp4SramLayout::build(uint64_t sram_base, uint64_t sram_size) {
    const uint64_t cap = std::min(sram_size, Dsv41Dims::GAUDI2_SRAM_BYTES);
    const uint64_t limit = sram_base + cap;
    const uint64_t usable_base = sram_base + Dsv41Dims::SRAM_RESERVED_BOTTOM;
    const uint64_t usable_size = cap - Dsv41Dims::SRAM_RESERVED_BOTTOM;

    Cp4SramLayout L{};
    L.sram_base = sram_base;
    L.sram_size = cap;
    L.usable_base = usable_base;

    constexpr uint64_t R = kSliceR;  // 512

    // Stage CP4_MLA: 64 heads x 64 tokens = 4096 q_rows -> 40.13 MiB <= 48.00 MiB (2x ping-pong 8-qt pipeline!)
    {
        constexpr uint64_t q_rows = uint64_t(kQTile) * kNumHeads;  // 4096
        SramBumpAllocator mla(usable_base, limit, "cp4_mla");
        for (int b = 0; b < 2; ++b) {
            const std::string bs = std::to_string(b);
            L.mla_S0[b] = mla.alloc("cp4_mla_S0_" + bs, q_rows * Dsv41Topology::kWindowBufCap * 2ull);  // 2.00 MiB
            L.mla_P0[b] = mla.alloc("cp4_mla_P0_" + bs, q_rows * Dsv41Topology::kWindowBufCap * 2ull);  // 2.00 MiB
            L.mla_S1[b] = mla.alloc("cp4_mla_S1_" + bs, q_rows * Dsv41Topology::kCompTileW * 2ull);     // 4.00 MiB
            L.mla_P1[b] = mla.alloc("cp4_mla_P1_" + bs, q_rows * Dsv41Topology::kCompTileW * 2ull);     // 4.00 MiB
            L.sram_p_f8[b] = L.mla_P1[b];  // Alias mla_P1[b] (4.00 MiB >= 2.00 MiB)
            L.mla_l[b] = mla.alloc("cp4_mla_l_" + bs, q_rows * 4ull);                                   // 16 KiB
        }
        L.mla_PV = mla.alloc("cp4_mla_PV", q_rows * Dsv41Dims::HEAD_DIM * 4ull);           // 8.00 MiB
        L.mla_O_acc = mla.alloc("cp4_mla_O_acc", q_rows * Dsv41Dims::HEAD_DIM * 4ull);     // 8.00 MiB
        L.mla_m = mla.alloc("cp4_mla_m", q_rows * 4ull);                                   // 16 KiB
        L.mla_alpha = mla.alloc("cp4_mla_alpha", q_rows * 4ull);                           // 16 KiB
        L.peak_mla = mla.cursor() - sram_base;
        assert_no_overlap(mla.regions(), usable_base, usable_size, "Cp4SramLayout::MLA");
    }

    // Stage CP4_AttnPost: 2x ping-pong 4-shard wo_a + wo_b in SRAM F32 -> 34.08 MiB <= 48.00 MiB!
    {
        SramBumpAllocator po(usable_base, limit, "cp4_attn_post");
        for (int b = 0; b < 2; ++b) {
            const std::string bs = std::to_string(b);
            L.o_g_fp8[b][0] = po.alloc("cp4_o_g0_fp8_" + bs, R * Dsv41Dims::O_GROUP_IN * 1ull);  // 2.00 MiB
            L.o_g_fp8[b][1] = po.alloc("cp4_o_g1_fp8_" + bs, R * Dsv41Dims::O_GROUP_IN * 1ull);  // 2.00 MiB
            L.o_g_s[b][0] = po.alloc("cp4_o_g0_s_" + bs, R * 4ull);                              // 2 KiB
            L.o_g_s[b][1] = po.alloc("cp4_o_g1_s_" + bs, R * 4ull);                              // 2 KiB
            L.woa_raw[b][0] = po.alloc("cp4_woa0_raw_" + bs, R * Dsv41Dims::O_LORA * 2ull);      // 1.00 MiB
            L.woa_raw[b][1] = po.alloc("cp4_woa1_raw_" + bs, R * Dsv41Dims::O_LORA * 2ull);      // 1.00 MiB
            L.wob_fp8[b] = po.alloc("cp4_wob_fp8_" + bs, R * Dsv41Dims::WOB_IN * 1ull);          // 1.00 MiB
            L.wob_s[b] = po.alloc("cp4_wob_s_" + bs, R * 4ull);                                  // 2 KiB
            L.attn_raw[b] = po.alloc("cp4_attn_raw_" + bs, R * Dsv41Dims::H * 2ull);             // 5.00 MiB
        }
        L.attn_acc_f32 = po.alloc("cp4_attn_acc_f32", R * Dsv41Dims::H * 4ull);                  // 10.00 MiB
        L.peak_attn_post = po.cursor() - sram_base;
        assert_no_overlap(po.regions(), usable_base, usable_size, "Cp4SramLayout::AttnPost");
    }

    // Stage CP4_FFNPrep: 2x ping-pong 4-shard Shared Expert in SRAM F32 -> 31.18 MiB <= 48.00 MiB!
    {
        SramBumpAllocator fp(usable_base, limit, "cp4_ffn_prep");
        L.x_norm = fp.alloc("cp4_x_norm", R * Dsv41Dims::H * 2ull);                        // 5.00 MiB
        L.x_fp8 = fp.alloc("cp4_x_fp8", R * Dsv41Dims::H * 1ull);                          // 2.50 MiB
        L.x_scale = fp.alloc("cp4_x_scale", R * 4ull);                                     // 2 KiB
        L.hc_raw_mixes = fp.alloc("cp4_hc_raw_mixes", R * 24ull * 4ull);                   // 48 KiB
        L.router_logits = fp.alloc("cp4_router_logits", R * Dsv41Dims::N_ROUTED_EXPERTS * 4ull);  // 0.75 MiB
        for (int b = 0; b < 2; ++b) {
            const std::string bs = std::to_string(b);
            L.se_gu_raw[b] = fp.alloc("cp4_se_gu_raw_" + bs, R * Dsv41Dims::SHARED_2I * 2ull);  // 1.125 MiB
            L.se_hq[b] = fp.alloc("cp4_se_hq_" + bs, R * Dsv41Dims::SHARED_I * 1ull);           // 0.281 MiB
            L.se_hs[b] = fp.alloc("cp4_se_hs_" + bs, R * 4ull);                                 // 2 KiB
            L.se_out_raw[b] = fp.alloc("cp4_se_out_raw_" + bs, R * Dsv41Dims::H * 2ull);        // 5.00 MiB
        }
        L.se_acc_f32 = fp.alloc("cp4_se_acc_f32", R * Dsv41Dims::H * 4ull);                     // 10.00 MiB
        L.peak_ffn_prep = fp.cursor() - sram_base;
        assert_no_overlap(fp.regions(), usable_base, usable_size, "Cp4SramLayout::FFNPrep");
    }

    // Stage CP4_FFNMoE: 3 x 11.25 MiB RMW + ping-pong x[2]/hq[2] + aliased g/u/out -> 46.07 MiB <= 48.00 MiB!
    {
        constexpr uint64_t C = kMoeCapMax;  // 512
        SramBumpAllocator moe(usable_base, limit, "cp4_ffn_moe");
        L.rmw_slot[0] = moe.alloc("cp4_rmw_w13_gate", kRmwSlotBytes);                   // 11.25 MiB
        L.rmw_slot[1] = moe.alloc("cp4_rmw_w13_up", kRmwSlotBytes);                     // 11.25 MiB
        L.rmw_slot[2] = moe.alloc("cp4_rmw_w2", kRmwSlotBytes);                         // 11.25 MiB
        for (int b = 0; b < 2; ++b) {
            const std::string bs = std::to_string(b);
            L.moe_x_tile[b] = moe.alloc("cp4_moe_x_tile_" + bs, C * Dsv41Dims::H * 1ull);       // 2.50 MiB
            L.moe_xs_tile[b] = moe.alloc("cp4_moe_xs_tile_" + bs, C * 4ull);                    // 2 KiB
            L.moe_hq_tile[b] = moe.alloc("cp4_moe_hq_tile_" + bs, C * Dsv41Dims::MOE_I * 1ull); // 1.125 MiB
            L.moe_hs_tile[b] = moe.alloc("cp4_moe_hs_tile_" + bs, C * 4ull);                    // 2 KiB
        }
        // Shared 5.00 MiB g/u/out buffer: g_raw (2.25 MiB) + u_raw (2.25 MiB) = 4.50 MiB <= 5.00 MiB out_raw!
        // Lifetimes are strictly disjoint: swiglu finishes reading g_raw+u_raw BEFORE w2 writes out_raw,
        // and scatter_add finishes reading out_raw BEFORE next expert's w13_gate writes g_raw!
        L.moe_out_raw = moe.alloc("cp4_moe_gu_out_raw", C * Dsv41Dims::H * 2ull);       // 5.00 MiB
        L.moe_g_raw = L.moe_out_raw;
        L.moe_u_raw = L.moe_out_raw + C * Dsv41Dims::MOE_I * 2ull;                      // +2.25 MiB (64 KiB aligned!)
        L.peak_ffn_moe = moe.cursor() - sram_base;
        assert_no_overlap(moe.regions(), usable_base, usable_size, "Cp4SramLayout::FFNMoE");
    }

    L.total_peak = std::max({L.peak_mla, L.peak_attn_post, L.peak_ffn_prep, L.peak_ffn_moe});
    if (L.total_peak > cap) {
        throw std::runtime_error("Cp4SramLayout: total peak exceeds 48 MiB Gaudi2 SRAM!");
    }
    return L;
}

std::string Cp4SramLayout::report() const {
    auto mib = [](uint64_t b) { return double(b) / double(1ull << 20); };
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "Cp4SramLayout(64H, cap<=512, base=0x" << std::hex << sram_base << std::dec << "): "
       << "MLA64=" << mib(peak_mla) << " MiB | AttnPost=" << mib(peak_attn_post)
       << " MiB | FFNPrep=" << mib(peak_ffn_prep) << " MiB | FFNMoE(cap512)=" << mib(peak_ffn_moe)
       << " MiB | PEAK=" << mib(total_peak) << "/" << mib(sram_size) << " MiB";
    return os.str();
}

// =============================================================================
// Cp4PrefillRuntime: Gathered Unsharded Weights, CP4 Buffers & Reusable Plans
// =============================================================================

struct Cp4LayerWeightAddrs {
    std::array<uint64_t, 4> qb_w{};
    std::array<uint64_t, 4> qb_s{};
    std::array<uint64_t, 4> wo_a_w{};  // shard sh: group0 = +0, group1 = +4 MiB
    std::array<uint64_t, 4> wo_a_s{};
    std::array<uint64_t, 4> wo_b_w{};
    std::array<uint64_t, 4> wo_b_s{};
    std::array<uint64_t, 4> se_w13_w{};
    std::array<uint64_t, 4> se_w13_s{};
    std::array<uint64_t, 4> se_w2_w{};
    std::array<uint64_t, 4> se_w2_s{};
    uint64_t attn_sink = 0;  // F32 [64]
};

struct Dsv41FullEngine::Cp4PrefillRuntime {
    Cp4SramLayout sram;
    int prof_level = 0;

    // 10 CP4 MME Templates (+ cap=384/512 MoE templates already in mme_descs/)
    MmeTemplate mla_qk_w256;
    MmeTemplate mla_pv_w256;
    MmeTemplate mla_qk_w512;
    MmeTemplate mla_pv_w512;
    MmeTemplate mla_sel_qk_f8;
    MmeTemplate mla_sel_pv_f8;
    bool has_moe_cap384 = false;
    MmeTemplate moe_w13_384;
    MmeTemplate moe_w2_384;
    MmeTemplate moe_w13_512;
    MmeTemplate moe_w2_512;

    // Single contiguous HBM arena holding all 40 layers of AllGathered Attention+Shared weights (~5.70 GiB)
    DeviceMem weights_hbm;
    std::vector<Cp4LayerWeightAddrs> layer_w;

    // CP4 Activation, Seam & Global-MoE HBM buffers (~0.68 GiB)
    DeviceMem q_all_hbm;               // BF16 [512, 64, 512]          32 MiB
    DeviceMem q_all_f8_hbm;            // F8   [512, 64, 512]          16 MiB (fused Q-RoPE + static *0.25 FP8!)
    DeviceMem o_bf16_hbm;              // BF16 [512, 64, 512]          32 MiB
    DeviceMem se_out_bf16_hbm;         // BF16 [5120, 4096]            40 MiB
    DeviceMem win_recv_hbm;            // BF16 [512, 4 * 176]         704 KiB
    DeviceMem win_pad_tail_hbm;        // BF16 [512, 176]             (cross-slice padded tail staging)
    std::array<DeviceMem, 3> mtp_tail_hbm;  // BF16 [5120, 176] x 3   (cross-slice MTP target_h staging)
    DeviceMem comp_send_hbm;           // BF16 [512, 4096]              4 MiB
    DeviceMem idxk_send_hbm;           // BF16 [128, 4096]              1 MiB
    DeviceMem comp_slots_r2_hbm;       // I32  [2, 4096]               32 KiB
    DeviceMem comp_slots_r1_hbm;       // I32  [2, 4096]               32 KiB
    DeviceMem win_prev_src_hbm;        // I32  [256] (constant 0..127 -> 0..127)
    DeviceMem win_prev_dst_hbm;        // I32  [256]
    DeviceMem win_shift_src_hbm;       // I32  [256] (constant 512..639 -> 0..127)
    DeviceMem win_shift_dst_hbm;       // I32  [256]
    DeviceMem win_ring_src_hbm;        // I32  [256] (0..175 -> (H0+4*Tp-176+k)%176)
    DeviceMem win_ring_dst_hbm;        // I32  [256]

    // 4*Tp <= 16,384 global MoE communication & FP32 accumulation buffers
    DeviceMem moe_x_fp8_all_hbm;       // F8   [5120, 16384]           80 MiB
    DeviceMem moe_xs_all_hbm;          // F32  [1, 16384]              64 KiB
    DeviceMem moe_topk_idx_all_hbm;    // I32  [6, 16384]             384 KiB
    DeviceMem moe_topk_w_all_hbm;      // F32  [6, 16384]             384 KiB
    DeviceMem moe_acc_f32_all_hbm;     // F32  [5120, 16384]          320 MiB
    DeviceMem moe_send_bf16_all_hbm;   // BF16 [5120, 16384]          160 MiB

    // Pipelined 4-expert Quad + Same-Expert 2x512 Weight-Reuse RMW-SRAM MoE Pools (1 run_chain/layer!)
    struct Cp4MoeTierPool {
        uint32_t cap = 0;
        uint32_t n_quad = 0;
        uint32_t n_single = 0;
        uint32_t total_slots = 0;  // n_quad * 4 + n_single
        DeviceMem e_sel_hbm;       // I32 [64 * total_slots]
        DeviceMem tok_idx_hbm;     // I32 [cap * total_slots]
        DeviceMem tok_w_hbm;       // F32 [cap * total_slots]
        std::vector<std::unique_ptr<DirectPlan>> quad_plans;
        std::vector<std::unique_ptr<DirectPlan>> single_plans;
    };
    struct Cp4MoeSame2Pool {
        uint32_t n_pairs = 0;
        DeviceMem e_sel_hbm;       // I32 [64 * n_pairs] (1 expert ID shared by both cap=512 tiles!)
        DeviceMem tok_idx_hbm;     // I32 [2 * 512 * n_pairs]
        DeviceMem tok_w_hbm;       // F32 [2 * 512 * n_pairs]
        std::vector<std::unique_ptr<DirectPlan>> pair_plans;
    };
    Cp4MoeSame2Pool moe_512_same2;
    Cp4MoeTierPool moe_32;
    Cp4MoeTierPool moe_64;
    Cp4MoeTierPool moe_128;
    Cp4MoeTierPool moe_256;
    Cp4MoeTierPool moe_384;
    Cp4MoeTierPool moe_512;

    // Reusable host Engram async-prefetch buffers (L1 + L14, up to 4096 local tokens = 24.75 MiB each)
    std::array<std::vector<uint8_t>, 2> eng_host_buf;
    std::vector<int32_t> eng_tok_mask_ones;
    std::vector<int32_t> eng_tok_mask_zeros;

    // Reusable CP4 DirectPlans
    std::unique_ptr<DirectPlan> plan_win_tail;
    std::unique_ptr<DirectPlan> plan_win_prev_copy;   // rank > 0: cp4_win_recv[(r-1)*176+48..+175] -> win_lin[0..127]
    std::unique_ptr<DirectPlan> plan_win_shift;       // sl >= 1:  win_lin[512..639] -> win_lin[0..127]
    std::unique_ptr<DirectPlan> plan_win_ring_store;  // all ranks: cp4_win_recv[3*176..+175] -> backbone_win_slot
    std::unique_ptr<DirectPlan> plan_kv_src_r2;
    std::unique_ptr<DirectPlan> plan_kv_src_r1;
    std::unique_ptr<DirectPlan> plan_attn_pre_plain;
    std::unique_ptr<DirectPlan> plan_attn_pre_idx;
    std::array<std::unique_ptr<DirectPlan>, 8> plan_mla_win;
    std::array<std::unique_ptr<DirectPlan>, 8> plan_mla_comp;
    std::unique_ptr<DirectPlan> plan_mla_win_all8;
    std::unique_ptr<DirectPlan> plan_mla_comp_all8;
    bool has_mla_dense_all8 = false;
    DeviceMem comp_kv_f8_tmp_hbm;  // F8 [512, comp_kv_f8_cap] pre-quantized static-0.25 FP8 KV
    uint32_t comp_kv_f8_cap = 0u;
    uint32_t sram_kv_f8_cap = 0u;
    bool has_gather_f8_pure = false;
    std::unique_ptr<DirectPlan> plan_quant_comp_kv_f8;
    std::unique_ptr<DirectPlan> plan_gather_kv_f8_pure;
    std::unique_ptr<DirectPlan> plan_gather_kv_f8_sram;
    std::unique_ptr<DirectPlan> plan_gather_kv_f8_slice;
    struct K6WaveSpan {
        uint32_t qt_beg = 0u;
        uint32_t qt_cnt = 0u;
        std::unique_ptr<DirectPlan> plan;
    };
    std::array<std::vector<K6WaveSpan>, 8> plan_k6_wave;
    uint32_t max_k6_wave_chunks = 0u;
    bool has_k6_wave_all8 = false;
    std::unique_ptr<DirectPlan> plan_mla_sel_f8_all8;
    std::unique_ptr<DirectPlan> plan_attn_post;
    std::array<std::unique_ptr<DirectPlan>, kMaxSlices> plan_ffn_route;
    std::array<std::unique_ptr<DirectPlan>, kMaxSlices> plan_shared_exp;
    std::array<std::unique_ptr<DirectPlan>, kMaxSlices> plan_moe_zero;      // zeroes 4*(ns+1)*512 rows of moe_acc_f32_all
    std::array<std::unique_ptr<DirectPlan>, kMaxSlices> plan_moe_finalize;  // F32->BF16 for 4*(ns+1)*512 rows
    std::array<std::unique_ptr<DirectPlan>, kMaxSlices> plan_add_se_post_ffn;
};

void Dsv41FullEngine::Cp4RuntimeDeleter::operator()(Cp4PrefillRuntime* p) const noexcept {
    delete p;
}

// =============================================================================
// init_cp4_prefill_runtime()
// =============================================================================

void Dsv41FullEngine::init_cp4_prefill_runtime() {
    if (!enable_cp4_prefill_ || world_size_ != 4u || !hccl_ || !prefill_rt_) {
        return;
    }
    PrefillMacroRuntime& pf = *prefill_rt_;
    if (!pf.has_sel_pf64_f8) {
        if (rank_ == 0) {
            std::fprintf(stderr, "[dsv41_cp4] note: sel_pf64_f8 unavailable -> CP4 disabled\n");
        }
        return;
    }

    auto dir_ok = [&](const char* name) { return fs::is_directory(fs::path(desc_dir_) / name); };
    const char* req_descs[] = {
        "mla_qk_bf16_cp4_pfQ64_W256",
        "mla_pv_bf16_cp4_pfQ64_W256",
        "mla_qk_bf16_cp4_pfQ64_W512",
        "mla_pv_bf16_cp4_pfQ64_W512",
        "mla_sel_qk_f8_cp4_R64_W512",
        "mla_sel_pv_f8_cp4_R64_W512",
        "moe_w13_half_cap512",
        "moe_w2_cap512",
    };
    for (const char* d : req_descs) {
        if (!dir_ok(d)) {
            if (rank_ == 0) {
                std::fprintf(stderr, "[dsv41_cp4] note: missing MME template '%s' -> CP4 disabled\n", d);
            }
            return;
        }
    }

    const uint32_t nl = static_cast<uint32_t>(resident_.weights.layers.size());
    if (nl == 0u) return;

    // Exact per-layer weight gather footprint (4096-byte aligned per tensor):
    constexpr uint64_t kQbWShard = uint64_t(Dsv41Dims::QB_DIM) * Dsv41Dims::Q_LORA;              // 10 MiB
    constexpr uint64_t kQbSShard = uint64_t(Dsv41Dims::QB_DIM) * 4ull;                           // 32 KiB
    constexpr uint64_t kWoaWShard = 2ull * Dsv41Dims::O_LORA * Dsv41Dims::O_GROUP_IN;            // 8 MiB
    constexpr uint64_t kWoaSShard = uint64_t(Dsv41Dims::WOB_IN) * 4ull;                          // 8 KiB
    constexpr uint64_t kWobWShard = uint64_t(Dsv41Dims::H) * Dsv41Dims::WOB_IN;                  // 10 MiB
    constexpr uint64_t kWobSShard = uint64_t(Dsv41Dims::H) * 4ull;                               // 20 KiB
    constexpr uint64_t kSe13WShard = uint64_t(Dsv41Dims::SHARED_2I) * Dsv41Dims::H;              // 5.625 MiB
    constexpr uint64_t kSe13SShard = uint64_t(Dsv41Dims::SHARED_2I) * 4ull;                      // 4,608 B
    constexpr uint64_t kSe2WShard = uint64_t(Dsv41Dims::H) * Dsv41Dims::SHARED_I;                // 2.8125 MiB
    constexpr uint64_t kSe2SShard = uint64_t(Dsv41Dims::H) * 4ull;                               // 20 KiB
    constexpr uint64_t kSinkShard = uint64_t(Dsv41Dims::N_LOCAL_HEADS) * 4ull;                   // 64 B

    auto layer_bytes_calc = [&]() -> uint64_t {
        uint64_t off = 0;
        auto add = [&](uint64_t sz) { off = align_up_pf(off + sz, 4096ull); };
        add(4ull * kQbWShard);
        add(4ull * kQbSShard);
        add(4ull * kWoaWShard);
        add(4ull * kWoaSShard);
        add(4ull * kWobWShard);
        add(4ull * kWobSShard);
        add(4ull * kSe13WShard);
        add(4ull * kSe13SShard);
        add(4ull * kSe2WShard);
        add(4ull * kSe2SShard);
        add(4ull * kSinkShard);
        return off;
    };
    const uint64_t weights_bytes = uint64_t(nl) * layer_bytes_calc();
    const uint64_t est_total_cp4 = weights_bytes + (700ull << 20);
    if (total_hbm_allocated_ + est_total_cp4 > (93ull << 30)) {
        if (rank_ == 0) {
            std::fprintf(stderr,
                         "[dsv41_cp4] note: insufficient HBM headroom (used=%.2f GiB + need=%.2f GiB > 93 GiB) -> CP4 disabled\n",
                         double(total_hbm_allocated_) / double(1ull << 30),
                         double(est_total_cp4) / double(1ull << 30));
        }
        return;
    }

    const auto t_init0 = std::chrono::steady_clock::now();
    std::unique_ptr<Cp4PrefillRuntime, Cp4RuntimeDeleter> cp4(new Cp4PrefillRuntime());
    cp4->sram = Cp4SramLayout::build(rt_->sram_base(), rt_->sram_size());
    if (const char* pe = std::getenv("EP4_DIRECT_PREFILL_PROF"); pe && *pe) {
        cp4->prof_level = std::atoi(pe);
    }

    auto load = [&](const char* name) { return MmeTemplate::load_dir((fs::path(desc_dir_) / name).string()); };
    cp4->mla_qk_w256 = load("mla_qk_bf16_cp4_pfQ64_W256");
    cp4->mla_pv_w256 = load("mla_pv_bf16_cp4_pfQ64_W256");
    cp4->mla_qk_w512 = load("mla_qk_bf16_cp4_pfQ64_W512");
    cp4->mla_pv_w512 = load("mla_pv_bf16_cp4_pfQ64_W512");
    cp4->mla_sel_qk_f8 = load("mla_sel_qk_f8_cp4_R64_W512");
    cp4->mla_sel_pv_f8 = load("mla_sel_pv_f8_cp4_R64_W512");
    if (dir_ok("moe_w13_half_cap384") && dir_ok("moe_w2_cap384")) {
        cp4->moe_w13_384 = load("moe_w13_half_cap384");
        cp4->moe_w2_384 = load("moe_w2_cap384");
        cp4->has_moe_cap384 = true;
    }
    cp4->moe_w13_512 = load("moe_w13_half_cap512");
    cp4->moe_w2_512 = load("moe_w2_cap512");

    const synDeviceId dev = rt_->device_id();
    auto alloc = [&](uint64_t bytes) -> DeviceMem {
        const uint64_t aligned = align_up_pf(std::max<uint64_t>(bytes, 4096ull), 4096ull);
        total_hbm_allocated_ += aligned;
        return DeviceMem(dev, aligned);
    };

    // 1. Allocate single contiguous 5.70 GiB unsharded weight arena & AllGather across 4 ranks!
    cp4->weights_hbm = alloc(weights_bytes);
    cp4->layer_w.resize(nl);
    {
        uint64_t cur = cp4->weights_hbm.addr();
        auto take = [&](uint64_t sz) -> uint64_t {
            const uint64_t a = cur;
            cur = align_up_pf(cur + sz, 4096ull);
            return a;
        };
        for (uint32_t li = 0; li < nl; ++li) {
            const auto& lw = resident_.weights.layers.at(li);
            auto& cw = cp4->layer_w[li];
            const uint64_t a_qb_w = take(4ull * kQbWShard);
            const uint64_t a_qb_s = take(4ull * kQbSShard);
            const uint64_t a_woa_w = take(4ull * kWoaWShard);
            const uint64_t a_woa_s = take(4ull * kWoaSShard);
            const uint64_t a_wob_w = take(4ull * kWobWShard);
            const uint64_t a_wob_s = take(4ull * kWobSShard);
            const uint64_t a_se13_w = take(4ull * kSe13WShard);
            const uint64_t a_se13_s = take(4ull * kSe13SShard);
            const uint64_t a_se2_w = take(4ull * kSe2WShard);
            const uint64_t a_se2_s = take(4ull * kSe2SShard);
            const uint64_t a_sink = take(4ull * kSinkShard);

            for (uint32_t sh = 0; sh < 4u; ++sh) {
                cw.qb_w[sh] = a_qb_w + sh * kQbWShard;
                cw.qb_s[sh] = a_qb_s + sh * kQbSShard;
                cw.wo_a_w[sh] = a_woa_w + sh * kWoaWShard;
                cw.wo_a_s[sh] = a_woa_s + sh * kWoaSShard;
                cw.wo_b_w[sh] = a_wob_w + sh * kWobWShard;
                cw.wo_b_s[sh] = a_wob_s + sh * kWobSShard;
                cw.se_w13_w[sh] = a_se13_w + sh * kSe13WShard;
                cw.se_w13_s[sh] = a_se13_s + sh * kSe13SShard;
                cw.se_w2_w[sh] = a_se2_w + sh * kSe2WShard;
                cw.se_w2_s[sh] = a_se2_s + sh * kSe2SShard;
            }
            cw.attn_sink = a_sink;

            const bool sync_here = ((li % 8u) == 7u) || (li + 1u == nl);
            hccl_->all_gather_u8(lw.qb.w.addr, a_qb_w, kQbWShard, false);
            hccl_->all_gather_f32(lw.qb.s_interleaved.addr, a_qb_s, Dsv41Dims::QB_DIM, false);
            hccl_->all_gather_u8(lw.wo_a.w.addr, a_woa_w, kWoaWShard, false);
            hccl_->all_gather_f32(lw.wo_a.s_interleaved.addr, a_woa_s, Dsv41Dims::WOB_IN, false);
            hccl_->all_gather_u8(lw.wo_b.w.addr, a_wob_w, kWobWShard, false);
            hccl_->all_gather_f32(lw.wo_b.s_interleaved.addr, a_wob_s, Dsv41Dims::H, false);
            hccl_->all_gather_u8(lw.w13.w.addr, a_se13_w, kSe13WShard, false);
            hccl_->all_gather_f32(lw.w13.s.addr, a_se13_s, Dsv41Dims::SHARED_2I, false);
            hccl_->all_gather_u8(lw.w2.w.addr, a_se2_w, kSe2WShard, false);
            hccl_->all_gather_f32(lw.w2.s_interleaved.addr, a_se2_s, Dsv41Dims::H, false);
            hccl_->all_gather_f32(lw.attn_sink.addr, a_sink, Dsv41Dims::N_LOCAL_HEADS, sync_here);
        }
    }

    // 2. Allocate CP4 Activation, Seam & 16K-Token Global MoE Buffers (~0.66 GiB)
    constexpr uint32_t R = Cp4SramLayout::kSliceR;             // 512
    constexpr uint32_t M_loc = Cp4SramLayout::kMaxTpPerRank;   // 4096
    constexpr uint32_t M_all = Cp4SramLayout::kMaxGlobalTokens;  // 16384
    constexpr uint32_t kWinRing = Dsv41Topology::kWindowRingDepth;  // 176

    cp4->q_all_hbm = alloc(uint64_t(R) * Cp4SramLayout::kNumHeads * Dsv41Dims::HEAD_DIM * 2ull);
    cp4->q_all_f8_hbm = alloc(uint64_t(R) * Cp4SramLayout::kNumHeads * Dsv41Dims::HEAD_DIM * 1ull);
    cp4->o_bf16_hbm = alloc(uint64_t(R) * Cp4SramLayout::kNumHeads * Dsv41Dims::HEAD_DIM * 2ull);
    cp4->se_out_bf16_hbm = alloc(uint64_t(M_loc) * Dsv41Dims::H * 2ull);
    cp4->win_recv_hbm = alloc(4ull * kWinRing * Dsv41Dims::KV_DIM * 2ull);
    cp4->win_pad_tail_hbm = alloc(uint64_t(kWinRing) * Dsv41Dims::KV_DIM * 2ull);
    for (uint32_t t = 0u; t < 3u; ++t) {
        cp4->mtp_tail_hbm[t] = alloc(uint64_t(kWinRing) * Dsv41Dims::H * 2ull);
    }
    cp4->comp_send_hbm = alloc(uint64_t(M_loc) * Dsv41Dims::KV_DIM * 2ull);
    cp4->idxk_send_hbm = alloc(uint64_t(M_loc) * Dsv41Topology::kIdxHeadDim * 2ull);
    cp4->comp_slots_r2_hbm = alloc(uint64_t(M_loc) * 2ull * 4ull);
    cp4->comp_slots_r1_hbm = alloc(uint64_t(M_loc) * 2ull * 4ull);
    cp4->win_prev_src_hbm = alloc(256ull * 4ull);
    cp4->win_prev_dst_hbm = alloc(256ull * 4ull);
    cp4->win_shift_src_hbm = alloc(256ull * 4ull);
    cp4->win_shift_dst_hbm = alloc(256ull * 4ull);
    cp4->win_ring_src_hbm = alloc(256ull * 4ull);
    cp4->win_ring_dst_hbm = alloc(256ull * 4ull);

    cp4->moe_x_fp8_all_hbm = alloc(uint64_t(M_all) * Dsv41Dims::H * 1ull);
    cp4->moe_xs_all_hbm = alloc(uint64_t(M_all) * 4ull);
    cp4->moe_topk_idx_all_hbm = alloc(uint64_t(M_all) * Dsv41Dims::TOPK * 4ull);
    cp4->moe_topk_w_all_hbm = alloc(uint64_t(M_all) * Dsv41Dims::TOPK * 4ull);
    cp4->moe_acc_f32_all_hbm = alloc(uint64_t(M_all) * Dsv41Dims::H * 4ull);
    cp4->moe_send_bf16_all_hbm = alloc(uint64_t(M_all) * Dsv41Dims::H * 2ull);

    for (uint32_t h = 0; h < 2u; ++h) {
        cp4->eng_host_buf[h].assign(size_t(M_loc) * EngramDims::kHashCols * EngramDims::kPackedRowBytes, 0u);
    }
    cp4->eng_tok_mask_ones.assign(R, 1);
    cp4->eng_tok_mask_zeros.assign(R, 0);

    // Upload constant index tables once (win_prev, win_shift, comp_slots_r2/r1, zero o_bf16)
    {
        std::vector<int32_t> prev_src(256u, -1), prev_dst(256u, -1);
        std::vector<int32_t> sh_src(256u, -1), sh_dst(256u, -1);
        for (uint32_t k = 0; k < Dsv41Topology::kSlidingWindow; ++k) {
            prev_src[k] = static_cast<int32_t>(k);
            prev_dst[k] = static_cast<int32_t>(k);
            sh_src[k] = static_cast<int32_t>(R + k);  // win_lin_kv[512..639] -> win_lin_kv[0..127]
            sh_dst[k] = static_cast<int32_t>(k);
        }
        std::vector<int32_t> csl_r2(2u * M_loc, 0), csl_r1(2u * M_loc, 0);
        for (uint32_t i = 0; i < M_loc; ++i) {
            csl_r2[2u * i + 0u] = static_cast<int32_t>(i / 2u);
            csl_r2[2u * i + 1u] = 0;
            csl_r1[2u * i + 0u] = static_cast<int32_t>(i);
            csl_r1[2u * i + 1u] = 0;
        }
        const std::array<DirectRuntime::UploadSpan, 6> ups = {{
            {prev_src.data(), cp4->win_prev_src_hbm.addr(), prev_src.size() * sizeof(int32_t)},
            {prev_dst.data(), cp4->win_prev_dst_hbm.addr(), prev_dst.size() * sizeof(int32_t)},
            {sh_src.data(), cp4->win_shift_src_hbm.addr(), sh_src.size() * sizeof(int32_t)},
            {sh_dst.data(), cp4->win_shift_dst_hbm.addr(), sh_dst.size() * sizeof(int32_t)},
            {csl_r2.data(), cp4->comp_slots_r2_hbm.addr(), csl_r2.size() * sizeof(int32_t)},
            {csl_r1.data(), cp4->comp_slots_r1_hbm.addr(), csl_r1.size() * sizeof(int32_t)},
        }};
        rt_->upload_batch_sync(ups);
    }

    const auto& S_pf = pf.sram;
    const auto& Sc = cp4->sram;
    const uint64_t aux_isa = kernels_->get("direct_aux_ops");
    const uint64_t pfm_isa = kernels_->get("direct_prefill_moe");
    const uint64_t add_isa = kernels_->get("direct_bf16_add");
    const uint64_t fsel_isa = kernels_->get("direct_mla_sel_fused");
    const uint64_t fsel_m0_isa = kernels_->try_get("direct_fsel_m0") ? kernels_->try_get("direct_fsel_m0") : fsel_isa;
    const uint64_t fsel_m1_isa = kernels_->try_get("direct_fsel_m1") ? kernels_->try_get("direct_fsel_m1") : fsel_isa;
    const uint64_t fsel_m23_isa = kernels_->try_get("direct_fsel_m23") ? kernels_->try_get("direct_fsel_m23") : fsel_isa;
    const uint64_t fsel_m4_isa = kernels_->try_get("direct_fsel_m4") ? kernels_->try_get("direct_fsel_m4") : fsel_isa;
    const uint64_t fsel_m5_isa = kernels_->try_get("direct_fsel_m5") ? kernels_->try_get("direct_fsel_m5") : fsel_isa;
    const bool cp4_host_ecb = pf_env_flag_default_true("EP4_DIRECT_CP4_HOST_ECB");
    const auto& lw0 = resident_.weights.layers.at(0);
    const auto& lw2 = resident_.weights.layers.at(2);
    const auto& lw20 = resident_.weights.layers.at(20);
    const auto& cw0 = cp4->layer_w.at(0);
    const auto& cw2 = cp4->layer_w.at(2);

    // 3. Window Seam Copy Helpers (Mode 0 direct_prefill_moe: zero host sync inside run_chain!)
    auto build_cp4_win_copy = [&](uint32_t src_cap,
                                  uint32_t dst_cap,
                                  uint64_t src_a,
                                  uint64_t dst_a,
                                  uint64_t src_idx_a,
                                  uint64_t dst_idx_a,
                                  int dst_tag,
                                  int src_tag = -1) -> std::unique_ptr<DirectPlan> {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        constexpr uint32_t kN = 256u;
        const std::array<DirectTpcTensor, 8> t = {
            pf_t2(src_a, DType::BF16, Dsv41Dims::KV_DIM, src_cap),
            pf_t2(dst_a, DType::BF16, Dsv41Dims::KV_DIM, dst_cap),
            pf_t1(src_idx_a, DType::I32, kN),
            pf_t1(dst_idx_a, DType::I32, kN),
            pf_t1(src_idx_a, DType::I32, kN),
            pf_t1(src_idx_a, DType::I32, kN),
            pf_t1(src_idx_a, DType::I32, kN),
            pf_t1(src_idx_a, DType::I32, kN),
        };
        const std::array<int, 8> tags = {src_tag, dst_tag, -1, -1, -1, -1, -1, -1};
        const std::array<uint32_t, 2> srfs = {0u, dk::f32_bits(0.0f)};
        p->add_tpc(pfm_isa, t, srfs, kN, active_tpc_pf(kN), -1, 0, -1, 0xf, tags, {}, 0);
        p->prepare();
        return p;
    };
    if (rank_ > 0u) {
        const uint64_t prev_128_src =
            cp4->win_recv_hbm.addr() +
            (uint64_t(rank_ - 1u) * kWinRing + (kWinRing - Dsv41Topology::kSlidingWindow)) * Dsv41Dims::KV_DIM * 2ull;
        cp4->plan_win_prev_copy = build_cp4_win_copy(Dsv41Topology::kSlidingWindow,
                                                     PrefillMacroSramLayout::kWinLinCap,
                                                     prev_128_src,
                                                     pf.win_lin_kv_hbm.addr(),
                                                     cp4->win_prev_src_hbm.addr(),
                                                     cp4->win_prev_dst_hbm.addr(),
                                                     -1);
    }
    cp4->plan_win_shift = build_cp4_win_copy(PrefillMacroSramLayout::kWinLinCap,
                                             PrefillMacroSramLayout::kWinLinCap,
                                             pf.win_lin_kv_hbm.addr(),
                                             pf.win_lin_kv_hbm.addr(),
                                             cp4->win_shift_src_hbm.addr(),
                                             cp4->win_shift_dst_hbm.addr(),
                                             -1);
    {
        const uint64_t r3_176_src = cp4->win_recv_hbm.addr() + 3ull * kWinRing * Dsv41Dims::KV_DIM * 2ull;
        cp4->plan_win_ring_store = build_cp4_win_copy(kWinRing,
                                                      Dsv41Topology::kWindowBufCap,
                                                      r3_176_src,
                                                      backbone_win_slot_addr(0u, 0),
                                                      cp4->win_ring_src_hbm.addr(),
                                                      cp4->win_ring_dst_hbm.addr(),
                                                      PTAG_WIN_COPY_DST_KV,
                                                      PTAG_WIN_COPY_SRC_KV);
    }

    // 4. plan_win_tail (R=512, last slice only: hc_pre_rmsnorm -> wqa_kv -> dq -> kv_norm+rope -> win_lin_kv[128..639])
    {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        const int s_norm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t3(pf.x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(pf.pre_mix_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t1(lw0.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                pf_t2(S_pf.x_norm, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S_pf.x_fp8, DType::F8, Dsv41Dims::H, R),
                pf_t2(S_pf.x_scale, DType::F32, 1u, R),
            };
            const std::array<int, 6> tags = {PTAG_X_RES, PTAG_PRE_MIX, PTAG_ATTN_NORM, -1, -1, -1};
            const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::H),
                dk::hc_pre_rmsnorm_fp8::kFlagUsePow2,
            };
            const auto sw = srfs.words();
            sb.add(s_norm,
                   pf_add_spec_tpc(*p, kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec), dk::hc_pre_rmsnorm_fp8::kSpec,
                                   t, sw, dk::hc_pre_rmsnorm_fp8::grid(R), -1, 0, s_norm, tags));
        }

        const int s_mme = sb.alloc();
        p->add_mme(pf.wqa_kv, S_pf.x_fp8, lw0.qa_kv.w.addr, S_pf.qa_kv_raw, 0,
                   s_norm, sb.get(s_norm), s_mme, {-1, PTAG_QA_KV_W, -1, -1});
        sb.add(s_mme, pf.wqa_kv.signal_count);

        const int s_dq = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S_pf.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                pf_t2(S_pf.x_scale, DType::F32, 1u, R),
                pf_t1(lw0.qa_kv.s_interleaved.addr, DType::F32, Dsv41Dims::QA_KV_DIM),
                pf_t2(S_pf.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                pf_t2(S_pf.qa_kv_dq, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
            };
            const std::array<int, 5> tags = {-1, -1, PTAG_QA_KV_S, -1, -1};
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
            const auto sw = srfs.words();
            sb.add(s_dq,
                   pf_add_spec_tpc(*p, kernels_->get(dk::fp8_dq_add_bf16::kSpec), dk::fp8_dq_add_bf16::kSpec,
                                   t, sw, dk::fp8_dq_add_bf16::grid(R, 1u), s_mme, sb.get(s_mme), s_dq, tags));
        }

        {
            const std::array<DirectTpcTensor, 9> t = {
                pf_t3(pf.q_all_hbm.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                pf_t3(pf.q_all_hbm.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                pf_t2(S_pf.qa_kv_dq + uint64_t(Dsv41Dims::Q_LORA) * 2ull,
                      DType::BF16, Dsv41Dims::KV_DIM, R, Dsv41Dims::QA_KV_DIM),
                pf_t1(lw0.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                pf_t3(pf.win_lin_kv_hbm.addr(), DType::BF16, Dsv41Dims::KV_DIM, PrefillMacroSramLayout::kWinLinCap, 1u),
                pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                pf_t2(pf.win_lin_slots_hbm.addr(), DType::I32, 2u, R),
                pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
            };
            const std::array<int, 9> tags = {
                -1, -1, -1, PTAG_KV_NORM, -1, PTAG_ROPE_POS, PTAG_WIN_LIN_SLOTS, PTAG_ROPE_COS, PTAG_ROPE_SIN};
            const dk::mla_rope_kv_scatter::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::mla_rope_kv_scatter::kFlagDoKvScatter,
            };
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p, kernels_->get(dk::mla_rope_kv_scatter::kSpec), dk::mla_rope_kv_scatter::kSpec,
                            t, sw, dk::mla_rope_kv_scatter::grid(R), s_dq, sb.get(s_dq), -1, tags);
        }
        p->prepare();
        cp4->plan_win_tail = std::move(p);
    }

    // 5. plan_kv_src_r2 & plan_kv_src_r1 (L2/L8/L14 & L20 pre-pass -> contiguous cp4->comp_send_hbm & idxk_send_hbm)
    auto build_kv_src_plan = [&](uint32_t ratio) -> std::unique_ptr<DirectPlan> {
        const auto& def_lw = (ratio == 2u) ? lw2 : lw20;
        const uint32_t send_cap = (ratio == 2u) ? (M_loc / 2u) : M_loc;
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        const int s_norm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t3(pf.x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(pf.pre_mix_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t1(def_lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                pf_t2(S_pf.x_norm, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S_pf.x_fp8, DType::F8, Dsv41Dims::H, R),
                pf_t2(S_pf.x_scale, DType::F32, 1u, R),
            };
            const std::array<int, 6> tags = {PTAG_X_RES, PTAG_PRE_MIX, PTAG_ATTN_NORM, -1, -1, -1};
            const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::H),
                dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
            };
            const auto sw = srfs.words();
            sb.add(s_norm,
                   pf_add_spec_tpc(*p, kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec), dk::hc_pre_rmsnorm_fp8::kSpec,
                                   t, sw, dk::hc_pre_rmsnorm_fp8::grid(R), -1, 0, s_norm, tags));
        }

        int s_idxwk = -1;
        if (ratio == 2u) {
            const int s_cast = sb.alloc();
            {
                const std::array<DirectTpcTensor, 7> t = {
                    pf_t2(S_pf.x_norm, DType::BF16, Dsv41Dims::H, R),
                    pf_t2(S_pf.comp_x_f32, DType::F32, Dsv41Dims::H, R),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                };
                const std::array<uint32_t, 2> srfs = {0u, 0u};
                p->add_tpc(aux_isa, t, srfs, R, active_tpc_pf(R), s_norm, sb.get(s_norm), s_cast, 0xf, {}, {}, 0);
                sb.add(s_cast, active_tpc_pf(R));
            }

            const int s_cproj = sb.alloc();
            p->add_mme(pf.comp_wkv_f32, S_pf.comp_x_f32, def_lw.comp_wkv.addr, S_pf.comp_kv_f32, 0,
                       s_cast, sb.get(s_cast), s_cproj, {-1, PTAG_COMP_WKV, -1, -1});
            sb.add(s_cproj, pf.comp_wkv_f32.signal_count);
            p->add_mme(pf.comp_wkv_f32, S_pf.comp_x_f32, def_lw.comp_wgate.addr, S_pf.comp_sc_f32, 0,
                       s_cast, sb.get(s_cast), s_cproj, {-1, PTAG_COMP_WGATE, -1, -1});
            sb.add(s_cproj, pf.comp_wkv_f32.signal_count);

            const int s_lat = sb.alloc();
            const std::array<DirectTpcTensor, 8> t_comp = {
                pf_t3(S_pf.comp_kv_f32, DType::F32, Dsv41Dims::KV_DIM, R, 1u),
                pf_t3(S_pf.comp_sc_f32, DType::F32, Dsv41Dims::KV_DIM, R, 1u),
                pf_t3(comp_kv_state_hbm_[0].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1u),
                pf_t3(comp_score_state_hbm_[0].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1u),
                pf_t1(def_lw.comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                pf_t2(pf.comp_pos_hbm.addr(), DType::I32, R, 1u),
                pf_t3(S_pf.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R, 1u),
                pf_t2(S_pf.comp_valid, DType::I32, R, 1u),
            };
            const std::array<int, 8> tags_p1 = {
                -1, -1, TAG_COMP_KV_STATE, TAG_COMP_SC_STATE, PTAG_COMP_NORM, PTAG_COMP_POS, -1, -1};
            const dk::kv_compress_r2::Srfs srfs_p1{dk::dsv41::kRmsNormEps, Dsv41Topology::kCompStateLen, 2u};
            const auto sw_p1 = srfs_p1.words();
            sb.add(s_lat,
                   pf_add_spec_tpc(*p, kernels_->get("direct_kv_compress_r2_safe"), dk::kv_compress_r2::kSpec,
                                   t_comp, sw_p1, dk::GridSpec{{1u, R, 1u, 1u, 1u}, 1u, active_tpc_pf(R)},
                                   s_cproj, sb.get(s_cproj), s_lat, tags_p1));

            s_idxwk = sb.alloc();
            p->add_mme(pf.idx_wk, S_pf.comp_lat_bf16, def_lw.idx_wk.addr, S_pf.idx_k_raw, 0,
                       s_lat, sb.get(s_lat), s_idxwk, {-1, PTAG_IDX_WK, -1, -1});
            sb.add(s_idxwk, pf.idx_wk.signal_count);

            // Pass 2 (flags=4): tail-state scatter (overlaps idx_wk MME, produces exact state on Rank 3!)
            const std::array<int, 8> tags_p2 = {
                -1, -1, TAG_COMP_KV_STATE, TAG_COMP_SC_STATE, -1, PTAG_COMP_POS, -1, -1};
            const dk::kv_compress_r2::Srfs srfs_p2{dk::dsv41::kRmsNormEps, Dsv41Topology::kCompStateLen, 4u};
            const auto sw_p2 = srfs_p2.words();
            pf_add_spec_tpc(*p, kernels_->get("direct_kv_compress_r2_safe"), dk::kv_compress_r2::kSpec,
                            t_comp, sw_p2,
                            dk::GridSpec{{1u, Dsv41Topology::kCompStateLen, 1u, 1u, 1u}, 1u,
                                         active_tpc_pf(Dsv41Topology::kCompStateLen)},
                            s_lat, sb.get(s_lat), -1, tags_p2);
        } else {
            const int s_cproj = sb.alloc();
            p->add_mme(pf.comp_wkv_bf16, S_pf.x_norm, def_lw.comp_wkv.addr, S_pf.comp_kv_f32, 0,
                       s_norm, sb.get(s_norm), s_cproj, {-1, PTAG_COMP_WKV, -1, -1});
            sb.add(s_cproj, pf.comp_wkv_bf16.signal_count);

            const int s_lat = sb.alloc();
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S_pf.comp_kv_f32, DType::BF16, Dsv41Dims::KV_DIM, R),
                pf_t1(def_lw.comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                pf_t2(S_pf.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
                pf_t2(S_pf.x_fp8, DType::F8, Dsv41Dims::KV_DIM, R),
                pf_t2(S_pf.x_scale, DType::F32, 1u, R),
            };
            const std::array<int, 5> tags = {-1, PTAG_COMP_NORM, -1, -1, -1};
            const dk::rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
            };
            const auto sw = srfs.words();
            sb.add(s_lat,
                   pf_add_spec_tpc(*p, kernels_->get(dk::rmsnorm_fp8::kSpec), dk::rmsnorm_fp8::kSpec,
                                   t, sw, dk::rmsnorm_fp8::grid(R), s_cproj, sb.get(s_cproj), s_lat, tags));

            s_idxwk = sb.alloc();
            p->add_mme(pf.idx_wk, S_pf.comp_lat_bf16, def_lw.idx_wk.addr, S_pf.idx_k_raw, 0,
                       s_lat, sb.get(s_lat), s_idxwk, {-1, PTAG_IDX_WK, -1, -1});
            sb.add(s_idxwk, pf.idx_wk.signal_count);
        }

        const int s_idxkn = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S_pf.idx_k_raw, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                pf_t1(def_lw.idx_k_norm.addr, DType::BF16, Dsv41Topology::kIdxHeadDim),
                pf_t2(S_pf.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                pf_t2(S_pf.x_fp8, DType::F8, Dsv41Topology::kIdxHeadDim, R),
                pf_t2(S_pf.x_scale, DType::F32, 1u, R),
            };
            const std::array<int, 5> tags = {-1, PTAG_IDX_K_NORM, -1, -1, -1};
            const dk::rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Topology::kIdxHeadDim),
                dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
            };
            const auto sw = srfs.words();
            sb.add(s_idxkn,
                   pf_add_spec_tpc(*p, kernels_->get(dk::rmsnorm_fp8::kSpec), dk::rmsnorm_fp8::kSpec,
                                   t, sw, dk::rmsnorm_fp8::grid(R), s_idxwk, sb.get(s_idxwk), s_idxkn, tags));
        }

        const uint64_t def_gpos = (ratio == 2u) ? pf.comp_gpos_r2_hbm.addr() : pf.rope_pos_hbm.addr();
        const int gpos_tag = (ratio == 2u) ? PTAG_COMP_GPOS_R2 : PTAG_ROPE_POS;
        const uint64_t def_cslots = (ratio == 2u) ? cp4->comp_slots_r2_hbm.addr() : cp4->comp_slots_r1_hbm.addr();
        const uint32_t always_valid = (ratio == 1u) ? 1u : 0u;
        {
            const std::array<DirectTpcTensor, 7> t_lat = {
                pf_t2(S_pf.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
                pf_t3(cp4->comp_send_hbm.addr(), DType::BF16, Dsv41Dims::KV_DIM, send_cap, 1u),
                pf_t1(def_gpos, DType::I32, R),
                pf_t2(def_cslots, DType::I32, 2u, R),
                pf_t1(S_pf.comp_valid, DType::I32, R),
                pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
            };
            const std::array<int, 7> tags = {-1, -1, gpos_tag, PTAG_COMP_SLOTS, -1, -1, -1};
            const std::array<uint32_t, 2> srfs = {3u /*rope_cond_scatter*/, always_valid};
            p->add_tpc(aux_isa, t_lat, srfs, R, active_tpc_pf(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, tags, {}, 0);
        }
        {
            const std::array<DirectTpcTensor, 7> t_ik = {
                pf_t2(S_pf.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                pf_t3(cp4->idxk_send_hbm.addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, send_cap, 1u),
                pf_t1(def_gpos, DType::I32, R),
                pf_t2(def_cslots, DType::I32, 2u, R),
                pf_t1(S_pf.comp_valid, DType::I32, R),
                pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
            };
            const std::array<int, 7> tags = {-1, -1, gpos_tag, PTAG_COMP_SLOTS, -1, -1, -1};
            const std::array<uint32_t, 2> srfs = {3u /*rope_cond_scatter*/, always_valid};
            p->add_tpc(aux_isa, t_ik, srfs, R, active_tpc_pf(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, tags, {}, 0);
        }

        p->prepare();
        return p;
    };
    cp4->plan_kv_src_r2 = build_kv_src_plan(2u);
    cp4->plan_kv_src_r1 = build_kv_src_plan(1u);

    // 6. plan_attn_pre_plain & plan_attn_pre_idx (64 heads in cp4->q_all_hbm + win_lin_kv scatter + optional idx_q/idx_w!)
    auto build_cp4_attn_pre = [&](bool is_idx_src) -> std::unique_ptr<DirectPlan> {
        const auto& def_lw = is_idx_src ? lw2 : lw0;
        const auto& def_cw = is_idx_src ? cw2 : cw0;
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        const int s_norm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t3(pf.x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(pf.pre_mix_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t1(def_lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                pf_t2(S_pf.x_norm, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S_pf.x_fp8, DType::F8, Dsv41Dims::H, R),
                pf_t2(S_pf.x_scale, DType::F32, 1u, R),
            };
            const std::array<int, 6> tags = {PTAG_X_RES, PTAG_PRE_MIX, PTAG_ATTN_NORM, -1, -1, -1};
            const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::H),
                dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
            };
            const auto sw = srfs.words();
            sb.add(s_norm,
                   pf_add_spec_tpc(*p, kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec), dk::hc_pre_rmsnorm_fp8::kSpec,
                                   t, sw, dk::hc_pre_rmsnorm_fp8::grid(R), -1, 0, s_norm, tags));
        }

        int s_hcp = -1;
        if (pf.has_hc_proj_mme) {
            s_hcp = sb.alloc();
            p->add_mme(pf.hc_proj_bf16, pf.x_res_hbm.addr(), pf.hc_attn_fn_bf16_addr(0u), S_pf.hc_raw_mixes, 0,
                       -1, 0, s_hcp, {PTAG_X_RES, PTAG_HC_ATTN_FN_BF16, -1, -1});
            sb.add(s_hcp, pf.hc_proj_bf16.signal_count);
        }

        const int s_qakv_mme = sb.alloc();
        p->add_mme(pf.wqa_kv, S_pf.x_fp8, def_lw.qa_kv.w.addr, S_pf.qa_kv_raw, 0,
                   s_norm, sb.get(s_norm), s_qakv_mme, {-1, PTAG_QA_KV_W, -1, -1});
        sb.add(s_qakv_mme, pf.wqa_kv.signal_count);
        if (is_idx_src) {
            p->add_mme(pf.idx_wproj, S_pf.x_norm, def_lw.idx_weights_proj.addr, pf.idx_w_hbm.addr(), 0,
                       s_norm, sb.get(s_norm), s_qakv_mme, {-1, PTAG_IDX_WPROJ, -1, -1});
            sb.add(s_qakv_mme, pf.idx_wproj.signal_count);
        }

        // Dynamic mHC Attn Sinkhorn (overlapped behind wqa_kv MME!)
        if (pf.has_hc_proj_mme) {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t3(pf.x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(def_lw.hc_attn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
                pf_t2(S_pf.hc_raw_mixes, DType::F32, 24u, R),
                pf_t1(def_lw.hc_attn_scale.addr, DType::F32, 3u),
                pf_t1(def_lw.hc_attn_base.addr, DType::F32, 24u),
                pf_t2(pf.attn_hc_pre_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t2(pf.attn_hc_post_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t3(pf.attn_hc_comb_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            };
            const std::array<int, 8> tags = {
                PTAG_X_RES, -1, -1, PTAG_HC_ATTN_SCALE,
                PTAG_HC_ATTN_BASE, PTAG_ATTN_HC_PRE, PTAG_ATTN_HC_POST, PTAG_ATTN_HC_COMB};
            dk::hc_sinkhorn::Srfs srfs{};
            srfs.flags = dk::hc_sinkhorn::kFlagUsePrecompMixes;
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p, kernels_->get(dk::hc_sinkhorn::kSpec), dk::hc_sinkhorn::kSpec,
                            t, sw, dk::hc_sinkhorn::grid(R), s_hcp, sb.get(s_hcp), -1, tags);
        } else {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t3(pf.x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(def_lw.hc_attn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
                pf_t2(pf.attn_hc_pre_hbm.addr(), DType::F32, 24u, R),
                pf_t1(def_lw.hc_attn_scale.addr, DType::F32, 3u),
                pf_t1(def_lw.hc_attn_base.addr, DType::F32, 24u),
                pf_t2(pf.attn_hc_pre_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t2(pf.attn_hc_post_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t3(pf.attn_hc_comb_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            };
            const std::array<int, 8> tags = {
                PTAG_X_RES, PTAG_HC_ATTN_FN, -1, PTAG_HC_ATTN_SCALE,
                PTAG_HC_ATTN_BASE, PTAG_ATTN_HC_PRE, PTAG_ATTN_HC_POST, PTAG_ATTN_HC_COMB};
            const dk::hc_sinkhorn::Srfs srfs{};
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p, kernels_->get(dk::hc_sinkhorn::kSpec), dk::hc_sinkhorn::kSpec,
                            t, sw, dk::hc_sinkhorn::grid(R), -1, 0, -1, tags);
        }

        const int s_qakv_dq = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S_pf.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                pf_t2(S_pf.x_scale, DType::F32, 1u, R),
                pf_t1(def_lw.qa_kv.s_interleaved.addr, DType::F32, Dsv41Dims::QA_KV_DIM),
                pf_t2(S_pf.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                pf_t2(S_pf.qa_kv_dq, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
            };
            const std::array<int, 5> tags = {-1, -1, PTAG_QA_KV_S, -1, -1};
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
            const auto sw = srfs.words();
            sb.add(s_qakv_dq,
                   pf_add_spec_tpc(*p, kernels_->get(dk::fp8_dq_add_bf16::kSpec), dk::fp8_dq_add_bf16::kSpec,
                                   t, sw, dk::fp8_dq_add_bf16::grid(R, 1u), s_qakv_mme, sb.get(s_qakv_mme), s_qakv_dq, tags));
        }

        const int s_qnorm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S_pf.qa_kv_dq, DType::BF16, Dsv41Dims::Q_LORA, R, Dsv41Dims::QA_KV_DIM),
                pf_t1(def_lw.q_norm.addr, DType::BF16, Dsv41Dims::Q_LORA),
                pf_t2(S_pf.qa_kv_raw, DType::BF16, Dsv41Dims::Q_LORA, R),
                pf_t2(S_pf.qr_fp8, DType::F8, Dsv41Dims::Q_LORA, R),
                pf_t2(S_pf.qr_s, DType::F32, 1u, R),
            };
            const std::array<int, 5> tags = {-1, PTAG_Q_NORM, -1, -1, -1};
            const dk::rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::Q_LORA),
                dk::rmsnorm_fp8::kFlagUsePow2,
            };
            const auto sw = srfs.words();
            sb.add(s_qnorm,
                   pf_add_spec_tpc(*p, kernels_->get(dk::rmsnorm_fp8::kSpec), dk::rmsnorm_fp8::kSpec,
                                   t, sw, dk::rmsnorm_fp8::grid(R), s_qakv_dq, sb.get(s_qakv_dq), s_qnorm, tags));
        }

        // 4 Shards of wqb -> 2x ping-pong on (S_pf.q_raw, S_pf.q_dq_full) for back-to-back MME || TPC overlap!
        // Fused wqb DQ + Q RoPE + Static FP8 (Mode 3 of direct_mla_sel_fused) eliminates 64 MiB/slice
        // HBM round-trip on ALL plain shards and overlaps 100% with wqb MMEs!
        constexpr uint32_t kFullQStride = 4u * Dsv41Dims::QB_DIM;  // 32768 elements
        auto pf_t3_s2 = [](uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t s2) {
            DirectTpcTensor t{};
            t.addr = addr; t.dtype = dt; t.dims = 3;
            t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
            t.strides[0] = 1u; t.strides[1] = d0; t.strides[2] = s2;
            return t;
        };
        const uint64_t q_buf[2] = {S_pf.q_raw, S_pf.q_dq_full};
        int prev_sob = s_qnorm;
        int s_idxq_ready = -1;
        auto emit_fused_q_dq_rope_f8 = [&](uint32_t sh, uint32_t buf_i, int wait_sob, int sig_sob) {
            const uint64_t sh_q_bf16 = cp4->q_all_hbm.addr() + uint64_t(sh) * Dsv41Dims::QB_DIM * 2ull;
            const uint64_t sh_q_f8 = cp4->q_all_f8_hbm.addr() + uint64_t(sh) * Dsv41Dims::QB_DIM * 1ull;
            const std::array<DirectTpcTensor, 10> t = {
                pf_t3(q_buf[buf_i], DType::BF16, Dsv41Dims::HEAD_DIM, 16u, R),
                pf_t2(S_pf.qr_s, DType::F32, 1u, R),
                pf_t2(def_cw.qb_s[sh], DType::F32, Dsv41Dims::HEAD_DIM, 16u),
                pf_t3_s2(sh_q_bf16, DType::BF16, Dsv41Dims::HEAD_DIM, 16u, R, kFullQStride),
                pf_t3_s2(sh_q_f8, DType::F8, Dsv41Dims::HEAD_DIM, 16u, R, kFullQStride),
                pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const std::array<int, 10> tags = {
                -1, -1, PTAG_CP4_QB_S0 + static_cast<int>(sh), -1, -1,
                PTAG_ROPE_POS, PTAG_ROPE_COS, PTAG_ROPE_SIN, -1, -1};
            const std::array<uint32_t, 3> srfs = {
                dk::f32_bits(0.25f),
                dk::f32_bits(0.0f),
                3u | (16u << 8) | (1u << 16),
            };
            p->add_tpc(fsel_m23_isa, t, srfs, R, active_tpc_pf(R),
                       wait_sob, sb.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
            if (sig_sob >= 0) sb.add(sig_sob, active_tpc_pf(R));
        };
        if (!is_idx_src) {
            const int s_m0 = sb.alloc(), s_d0_m1 = sb.alloc(), s_m2 = sb.alloc(), s_m3 = sb.alloc();
            const int s_d1 = sb.alloc(), s_d23 = sb.alloc();
            auto emit_plain_mme = [&](uint32_t sh, uint32_t buf_i, int wait_sob, int sig_sob) {
                p->add_mme(pf.wqb, S_pf.qr_fp8, def_cw.qb_w[sh], q_buf[buf_i], 0,
                           wait_sob, sb.get(wait_sob), sig_sob, {-1, PTAG_CP4_QB_W0 + static_cast<int>(sh), -1, -1});
                sb.add(sig_sob, pf.wqb.signal_count);
            };
            // Strict total-order fence-monotonic ping-pong across shards 0..3:
            emit_plain_mme(0, 0, s_qnorm, s_m0);
            emit_plain_mme(1, 1, s_qnorm, s_d0_m1);
            emit_fused_q_dq_rope_f8(0, 0, s_m0, s_d0_m1);
            emit_plain_mme(2, 0, s_d0_m1, s_m2);
            emit_fused_q_dq_rope_f8(1, 1, s_d0_m1, s_d1);
            emit_plain_mme(3, 1, s_d1, s_m3);
            emit_fused_q_dq_rope_f8(2, 0, s_m2, s_d23);
            emit_fused_q_dq_rope_f8(3, 1, s_m3, s_d23);
            prev_sob = s_d23;
        } else {
            // 3 plain shards (sh != rank_) ping-ponged with fused Mode 3, then do_idx shard (sh == rank_) last!
            std::array<uint32_t, 3> ps{};
            uint32_t pi = 0;
            for (uint32_t sh = 0; sh < 4u; ++sh) {
                if (sh != rank_) ps[pi++] = sh;
            }
            const int s_m0 = sb.alloc(), s_m1 = sb.alloc(), s_m2 = sb.alloc();
            const int s_d0 = sb.alloc(), s_p12 = sb.alloc();
            auto emit_pm = [&](uint32_t sh, uint32_t bi, int wait_sob, int sig_sob) {
                p->add_mme(pf.wqb, S_pf.qr_fp8, def_cw.qb_w[sh], q_buf[bi], 0,
                           wait_sob, sb.get(wait_sob), sig_sob, {-1, PTAG_CP4_QB_W0 + static_cast<int>(sh), -1, -1});
                sb.add(sig_sob, pf.wqb.signal_count);
            };
            emit_pm(ps[0], 0, s_qnorm, s_m0);
            emit_pm(ps[1], 1, s_qnorm, s_m1);
            emit_fused_q_dq_rope_f8(ps[0], 0, s_m0, s_d0);
            emit_pm(ps[2], 0, s_d0, s_m2);
            emit_fused_q_dq_rope_f8(ps[1], 1, s_m1, s_p12);
            emit_fused_q_dq_rope_f8(ps[2], 0, s_m2, s_p12);  // s_p12 fires only after BOTH ps[1] and ps[2] finish!

            // Index shard (sh == rank_): full 12288 cols -> S_pf.q_raw -> S_pf.q_dq_full -> split_qb
            const uint32_t sh = rank_;
            const uint32_t qb_cols = Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM;
            const int s_mi = sb.alloc();
            p->add_mme(pf.wqb_idx, S_pf.qr_fp8, def_lw.qb.w.addr, S_pf.q_raw, 0,
                       s_p12, sb.get(s_p12), s_mi, {-1, PTAG_CP4_QB_W0 + static_cast<int>(sh), -1, -1});
            sb.add(s_mi, pf.wqb_idx.signal_count);

            const int s_di = sb.alloc();
            {
                const std::array<DirectTpcTensor, 5> t = {
                    pf_t2(S_pf.q_raw, DType::BF16, qb_cols, R),
                    pf_t2(S_pf.qr_s, DType::F32, 1u, R),
                    pf_t1(def_lw.qb.s_interleaved.addr, DType::F32, qb_cols),
                    pf_t2(S_pf.q_raw, DType::BF16, qb_cols, R),
                    pf_t2(S_pf.q_dq_full, DType::BF16, qb_cols, R),
                };
                const std::array<int, 5> tags = {-1, -1, PTAG_CP4_QB_S0 + static_cast<int>(sh), -1, -1};
                const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
                const auto sw = srfs.words();
                sb.add(s_di,
                       pf_add_spec_tpc(*p, kernels_->get(dk::fp8_dq_add_bf16::kSpec), dk::fp8_dq_add_bf16::kSpec,
                                       t, sw, dk::fp8_dq_add_bf16::grid(R, 1u), s_mi, sb.get(s_mi), s_di, tags));
            }

            const int s_sp = sb.alloc();
            const uint64_t sh_q_dst = cp4->q_all_hbm.addr() + uint64_t(sh) * Dsv41Dims::QB_DIM * 2ull;
            {
                const std::array<DirectTpcTensor, 7> t = {
                    pf_t2(S_pf.q_dq_full, DType::BF16, qb_cols, R),
                    pf_t2(sh_q_dst, DType::BF16, Dsv41Dims::QB_DIM, R, kFullQStride),
                    pf_t2(pf.idx_q_hbm.addr(), DType::BF16, Dsv41Dims::IDX_Q_DIM, R),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                };
                const std::array<uint32_t, 2> srfs = {2u /*split_qb*/, 0u};
                p->add_tpc(aux_isa, t, srfs, R, active_tpc_pf(R), s_di, sb.get(s_di), s_sp, 0xf, {}, {}, 0);
                sb.add(s_sp, active_tpc_pf(R));
            }
            prev_sob = s_sp;
            s_idxq_ready = s_sp;
        }

        // Window KV RMSNorm/RoPE/Scatter -> pf.win_lin_kv_hbm[128..639]
        {
            const std::array<DirectTpcTensor, 9> t = {
                pf_t3(cp4->q_all_hbm.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Cp4SramLayout::kNumHeads, R),
                pf_t3(cp4->q_all_hbm.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Cp4SramLayout::kNumHeads, R),
                pf_t2(S_pf.qa_kv_dq + uint64_t(Dsv41Dims::Q_LORA) * 2ull,
                      DType::BF16, Dsv41Dims::KV_DIM, R, Dsv41Dims::QA_KV_DIM),
                pf_t1(def_lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                pf_t3(pf.win_lin_kv_hbm.addr(), DType::BF16, Dsv41Dims::KV_DIM, PrefillMacroSramLayout::kWinLinCap, 1u),
                pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                pf_t2(pf.win_lin_slots_hbm.addr(), DType::I32, 2u, R),
                pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
            };
            const std::array<int, 9> tags = {
                -1, -1, -1, PTAG_KV_NORM, -1, PTAG_ROPE_POS, PTAG_WIN_LIN_SLOTS, PTAG_ROPE_COS, PTAG_ROPE_SIN};
            const dk::mla_rope_kv_scatter::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::mla_rope_kv_scatter::kFlagDoKvScatter,
            };
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p, kernels_->get(dk::mla_rope_kv_scatter::kSpec), dk::mla_rope_kv_scatter::kSpec,
                            t, sw, dk::mla_rope_kv_scatter::grid(R), prev_sob, sb.get(prev_sob), -1, tags);
        }
        // Only the 1 idx_src shard (sh == rank_, 16 heads) still needs Mode 2 Q RoPE + FP8!
        if (is_idx_src) {
            const uint32_t sh = rank_;
            const uint64_t sh_q_bf16 = cp4->q_all_hbm.addr() + uint64_t(sh) * Dsv41Dims::QB_DIM * 2ull;
            const uint64_t sh_q_f8 = cp4->q_all_f8_hbm.addr() + uint64_t(sh) * Dsv41Dims::QB_DIM * 1ull;
            const std::array<DirectTpcTensor, 10> t = {
                pf_t3_s2(sh_q_bf16, DType::BF16, Dsv41Dims::HEAD_DIM, 16u, R, kFullQStride),
                pf_t3_s2(sh_q_f8, DType::F8, Dsv41Dims::HEAD_DIM, 16u, R, kFullQStride),
                pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const std::array<int, 10> tags = {
                -1, -1, PTAG_ROPE_POS, PTAG_ROPE_COS, PTAG_ROPE_SIN, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 3> srfs = {
                dk::f32_bits(0.25f),
                dk::f32_bits(0.0f),
                2u | (16u << 8) | (1u << 16),
            };
            p->add_tpc(fsel_m23_isa, t, srfs, R, active_tpc_pf(R),
                       prev_sob, sb.get(prev_sob), -1, 0xf, tags, {}, 0);
        }

        // Optional idx_q YaRN RoPE in-place (waits on prev_sob strictly >= s_idxq_ready -> fence(3) FIFO safe!)
        if (is_idx_src && s_idxq_ready >= 0) {
            const std::array<DirectTpcTensor, 9> t = {
                pf_t3(pf.idx_q_hbm.addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, Dsv41Topology::kIdxHeads, R),
                pf_t3(pf.idx_q_hbm.addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, Dsv41Topology::kIdxHeads, R),
                pf_t2(pf.win_lin_kv_hbm.addr(), DType::BF16, Dsv41Dims::KV_DIM, R),
                pf_t1(def_lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                pf_t3(pf.win_lin_kv_hbm.addr(), DType::BF16, Dsv41Dims::KV_DIM, PrefillMacroSramLayout::kWinLinCap, 1u),
                pf_t1(pf.rope_pos_hbm.addr(), DType::I32, R),
                pf_t2(pf.win_lin_slots_hbm.addr(), DType::I32, 2u, R),
                pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
            };
            const std::array<int, 9> tags = {-1, -1, -1, -1, -1, PTAG_ROPE_POS, -1, -1, -1};
            const dk::mla_rope_kv_scatter::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::mla_rope_kv_scatter::kFlagDoQRope,
            };
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p, kernels_->get(dk::mla_rope_kv_scatter::kSpec), dk::mla_rope_kv_scatter::kSpec,
                            t, sw, dk::mla_rope_kv_scatter::grid(R), prev_sob, sb.get(prev_sob), -1, tags);
        }

        p->prepare();
        return p;
    };
    cp4->plan_attn_pre_plain = build_cp4_attn_pre(false);
    cp4->plan_attn_pre_idx = build_cp4_attn_pre(true);

    // 7. 64-Head Tiled FlashMLA Plans (qt = 0..7, q_rows = 4096): Dense (Win / Comp) + FP8-Cached K6 Sel-512!
    constexpr uint32_t Qt = Cp4SramLayout::kQTile;               // 64
    constexpr uint32_t NH = Cp4SramLayout::kNumHeads;            // 64
    constexpr uint32_t q_rows = Qt * NH;                         // 4096
    constexpr uint64_t kRow64Bytes = uint64_t(NH) * Dsv41Dims::HEAD_DIM * 2ull;  // 64 KiB/token

    auto build_cp4_mla_dense = [&](uint32_t qt, bool has_comp) -> std::unique_ptr<DirectPlan> {
        const uint64_t q_addr = cp4->q_all_hbm.addr() + uint64_t(qt) * Qt * kRow64Bytes;
        const uint64_t o_addr = cp4->o_bf16_hbm.addr() + uint64_t(qt) * Qt * kRow64Bytes;
        const uint64_t win_addr = pf.win_lin_kv_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::KV_DIM * 2ull;

        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        if (!has_comp) {
            const int s_qk0 = sb.alloc();
            p->add_mme(cp4->mla_qk_w256, q_addr, win_addr, Sc.mla_S0[0], 0, -1, 0, s_qk0);
            sb.add(s_qk0, cp4->mla_qk_w256.signal_count);

            const int s_sm0 = sb.alloc();
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                          dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink |
                                          dk::mla_softmax_sram::kFlagBinaryMask;
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(Sc.mla_S0[0], DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(pf.win_mask_hbm.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, Qt),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t1(cw0.attn_sink, DType::F32, NH),
                    pf_t2(Sc.mla_P0[0], DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(Sc.mla_m, DType::F32, 1u, q_rows),
                    pf_t2(Sc.mla_l[0], DType::F32, 1u, q_rows),
                    pf_t2(Sc.mla_alpha, DType::F32, 1u, q_rows),
                };
                const std::array<int, 8> tags = {-1, TAG_SLOT_WIN_MASK, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, NH, Qt, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm0,
                       pf_add_spec_tpc(*p, kernels_->get(dk::mla_softmax_sram::kSpec), dk::mla_softmax_sram::kSpec,
                                       t, sw, dk::mla_softmax_sram::grid(q_rows), s_qk0, sb.get(s_qk0), s_sm0, tags));
            }

            const int s_pv0 = sb.alloc();
            p->add_mme(cp4->mla_pv_w256, Sc.mla_P0[0], win_addr, Sc.mla_PV, 0, s_sm0, sb.get(s_sm0), s_pv0);
            sb.add(s_pv0, cp4->mla_pv_w256.signal_count);

            {
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(Sc.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(Sc.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(Sc.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t2(Sc.mla_l[0], DType::F32, 1u, q_rows),
                    pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(o_addr, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(Sc.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t2(rope_base_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                    pf_t2(rope_base_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                };
                const std::array<int, 10> tags = {
                    -1, -1, -1, -1, -1, -1, -1, TAG_SLOT_ROPE_POS, TAG_SLOT_ROPE_COS, TAG_SLOT_ROPE_SIN};
                const dk::mla_pv_accum_sram::Srfs srfs{
                    NH, Qt, dk::mla_pv_accum_sram::kFlagIsFirst | dk::mla_pv_accum_sram::kFlagIsLast | dk::mla_pv_accum_sram::kFlagDoInvRope};
                const auto sw = srfs.words();
                pf_add_spec_tpc(*p, kernels_->get(dk::mla_pv_accum_sram::kSpec), dk::mla_pv_accum_sram::kSpec,
                                t, sw, dk::mla_pv_accum_sram::grid(q_rows), s_pv0, sb.get(s_pv0), -1, tags);
            }
        } else {
            // Overlapped Dense Window + Comp (ZERO acc0 memcpy! pv0 writes directly to mla_O_acc; qk1 || sm0; pv0 || sm1!)
            const int s_qk0 = sb.alloc();
            const int s_sm1_in = sb.alloc();
            const int s_sm1 = sb.alloc();
            const int s_acc_in = sb.alloc();

            // MME1: qk0 -> mla_S0[0]
            p->add_mme(cp4->mla_qk_w256, q_addr, win_addr, Sc.mla_S0[0], 0, -1, 0, s_qk0);
            sb.add(s_qk0, cp4->mla_qk_w256.signal_count);

            // MME2: qk1 -> mla_S1[0] (launches immediately back-to-back with qk0, overlaps sm0!)
            p->add_mme(cp4->mla_qk_w512, q_addr, global_comp_kv_hbm_[0].addr(), Sc.mla_S1[0], 0,
                       -1, 0, s_sm1_in, {-1, TAG_COMP_KV, -1, -1});
            sb.add(s_sm1_in, cp4->mla_qk_w512.signal_count);

            // TPC1: sm0 (mla_S0[0] -> mla_P0[0], signals s_sm1_in!)
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagUseMaskTensor |
                                          dk::mla_softmax_sram::kFlagBinaryMask;
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(Sc.mla_S0[0], DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(pf.win_mask_hbm.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, Qt),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t1(cw2.attn_sink, DType::F32, NH),
                    pf_t2(Sc.mla_P0[0], DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(Sc.mla_m, DType::F32, 1u, q_rows),
                    pf_t2(Sc.mla_l[0], DType::F32, 1u, q_rows),
                    pf_t2(Sc.mla_alpha, DType::F32, 1u, q_rows),
                };
                const std::array<int, 8> tags = {-1, TAG_SLOT_WIN_MASK, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, NH, Qt, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm1_in,
                       pf_add_spec_tpc(*p, kernels_->get(dk::mla_softmax_sram::kSpec), dk::mla_softmax_sram::kSpec,
                                       t, sw, dk::mla_softmax_sram::grid(q_rows), s_qk0, sb.get(s_qk0), s_sm1_in, tags));
            }

            // MME3: pv0 -> writes DIRECTLY into Sc.mla_O_acc (eliminates acc0 8 MiB memcpy!), overlaps sm1!
            p->add_mme(cp4->mla_pv_w256, Sc.mla_P0[0], win_addr, Sc.mla_O_acc, 0, s_sm1_in, sb.get(s_sm1_in), s_acc_in);
            sb.add(s_acc_in, cp4->mla_pv_w256.signal_count);

            // TPC2: sm1 (mla_S1[0] -> mla_P1[0], waits on s_sm1_in == qk1 && sm0!)
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink |
                                          dk::mla_softmax_sram::kFlagUseMaskTensor | dk::mla_softmax_sram::kFlagBinaryMask;
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(Sc.mla_S1[0], DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(pf.comp_mask_r2_hbm.addr(), DType::BF16, Dsv41Topology::kCompTileW, Qt),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t1(cw2.attn_sink, DType::F32, NH),
                    pf_t2(Sc.mla_P1[0], DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(Sc.mla_m, DType::F32, 1u, q_rows),
                    pf_t2(Sc.mla_l[0], DType::F32, 1u, q_rows),
                    pf_t2(Sc.mla_alpha, DType::F32, 1u, q_rows),
                };
                const std::array<int, 8> tags = {
                    -1, TAG_SLOT_COMP_MASK, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, NH, Qt, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm1,
                       pf_add_spec_tpc(*p, kernels_->get(dk::mla_softmax_sram::kSpec), dk::mla_softmax_sram::kSpec,
                                       t, sw, dk::mla_softmax_sram::grid(q_rows), s_sm1_in, sb.get(s_sm1_in), s_sm1, tags));
            }

            // MME4: pv1 -> Sc.mla_PV
            p->add_mme(cp4->mla_pv_w512, Sc.mla_P1[0], global_comp_kv_hbm_[0].addr(), Sc.mla_PV, 0,
                       s_sm1, sb.get(s_sm1), s_acc_in, {-1, TAG_COMP_KV, -1, -1});
            sb.add(s_acc_in, cp4->mla_pv_w512.signal_count);

            // TPC3: Finalize (waits on s_acc_in == pv0 && pv1!)
            {
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(Sc.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(Sc.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(Sc.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t2(Sc.mla_l[0], DType::F32, 1u, q_rows),
                    pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(o_addr, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(Sc.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                    pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                };
                const std::array<int, 10> tags = {-1, -1, -1, -1, -1, -1, -1, TAG_SLOT_ROPE_POS, -1, -1};
                const dk::mla_pv_accum_sram::Srfs srfs{
                    NH, Qt, dk::mla_pv_accum_sram::kFlagIsLast | dk::mla_pv_accum_sram::kFlagDoInvRope};
                const auto sw = srfs.words();
                pf_add_spec_tpc(*p, kernels_->get(dk::mla_pv_accum_sram::kSpec), dk::mla_pv_accum_sram::kSpec,
                                t, sw, dk::mla_pv_accum_sram::grid(q_rows), s_acc_in, sb.get(s_acc_in), -1, tags);
            }
        }
        p->prepare();
        return p;
    };

    // Full-Slice Gather (512 tok x 4 parts = 2048 items -> 0.1% TPC imbalance!) +
    //            Single 8-QT Lockstep Wave-Pipelined Sparse MLA Plan (100% of ALL 32 MMEs hidden behind TPC sm+acc!)
    const uint32_t max_pool_cap = comp_cap_per_pool_[3] + 1u;
    {
        constexpr uint32_t kGatherParts = 4u;
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        const std::array<DirectTpcTensor, 8> t = {
            pf_t3(global_comp_kv_hbm_[3].addr(), DType::BF16, Dsv41Dims::KV_DIM, max_pool_cap, 1u),
            pf_t2(pf.idx_topk_all_hbm.addr(), DType::I32, Dsv41Topology::kCompTileW, R),
            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, R),
            pf_t3(pf.sel_kv_f8_hbm.addr(), DType::F8, Dsv41Dims::KV_DIM, Dsv41Topology::kCompTileW, R),
            pf_t2(pf.sel_mask_all_hbm.addr(), DType::BF16, Dsv41Topology::kCompTileW, R),
            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, R),
            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, R),
            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, R),
        };
        const std::array<int, 8> tags = {
            TAG_IDX_COMP_KV, PTAG_IDX_TOPK_IN, -1, PTAG_SEL_KV_F8, PTAG_SEL_MASK_HBM, -1, -1, -1};
        const std::array<uint32_t, 2> srfs = {7u | (kGatherParts << 8), dk::f32_bits(0.25f)};
        p->add_tpc(pfm_isa, t, srfs, R * kGatherParts, active_tpc_pf(R * kGatherParts), -1, 0, -1, 0xf, tags, {}, 0);
        p->prepare();
        cp4->plan_gather_kv_f8_slice = std::move(p);
    }

    // Pre-Quantized Static-FP8 `comp_kv_f8_tmp_hbm` + SRAM-Staged Pure-FP8 Top-K Gather (`direct_gather_kv_f8_pure`)
    const uint64_t gkv_pure_isa = kernels_->try_get("direct_gather_kv_f8_pure");
    if (gkv_pure_isa != 0ull && !pf_env_flag("EP4_DIRECT_NO_GATHER_F8_PURE")) {
        const uint32_t f8_cap = std::min<uint32_t>(max_pool_cap, 262144u);
        cp4->comp_kv_f8_cap = f8_cap;
        cp4->comp_kv_f8_tmp_hbm = alloc(uint64_t(f8_cap) * Dsv41Dims::KV_DIM * 1ull);
        const DirectTpcTensor dum = pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u);
        {
            auto pq = std::make_unique<DirectPlan>(*rt_, 0);
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(global_comp_kv_hbm_[3].addr(), DType::BF16, Dsv41Dims::KV_DIM, f8_cap),
                pf_t2(cp4->comp_kv_f8_tmp_hbm.addr(), DType::F8, Dsv41Dims::KV_DIM, f8_cap),
                dum, dum, dum,
            };
            const std::array<int, 5> tags = {PTAG_CP4_COMP_KV_BF16, -1, -1, -1, -1};
            const std::array<uint32_t, 3> srfs = {0u /*op=0*/, 0u /*n_rows*/, dk::f32_bits(0.25f)};
            const std::array<int, 3> stags = {-1, PTAG_CP4_COMP_NROWS_SRF, -1};
            pq->add_tpc(gkv_pure_isa, t, srfs, 24u, 24u, -1, 0u, -1, 0xf, tags, stags, 0);
            pq->prepare();
            cp4->plan_quant_comp_kv_f8 = std::move(pq);
        }
        {
            constexpr uint32_t kGatherParts = 4u;
            auto pg = std::make_unique<DirectPlan>(*rt_, 0);
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(cp4->comp_kv_f8_tmp_hbm.addr(), DType::F8, Dsv41Dims::KV_DIM, f8_cap),
                pf_t2(pf.idx_topk_all_hbm.addr(), DType::I32, Dsv41Topology::kCompTileW, R),
                pf_t3(pf.sel_kv_f8_hbm.addr(), DType::F8, Dsv41Dims::KV_DIM, Dsv41Topology::kCompTileW, R),
                pf_t2(pf.sel_mask_all_hbm.addr(), DType::BF16, Dsv41Topology::kCompTileW, R),
                dum,
            };
            const std::array<int, 5> tags = {-1, PTAG_IDX_TOPK_IN, PTAG_SEL_KV_F8, PTAG_SEL_MASK_HBM, -1};
            const std::array<uint32_t, 3> srfs = {1u | (kGatherParts << 8), 0u, dk::f32_bits(0.25f)};
            pg->add_tpc(gkv_pure_isa, t, srfs, R * kGatherParts, active_tpc_pf(R * kGatherParts),
                        -1, 0u, -1, 0xf, tags, {}, 0);
            pg->prepare();
            cp4->plan_gather_kv_f8_pure = std::move(pg);
        }
        const uint64_t sram_avail = (Sc.sram_base + Sc.sram_size) - Sc.usable_base;
        const uint32_t sram_cap = static_cast<uint32_t>(
            std::min<uint64_t>(f8_cap, ((sram_avail > (1ull << 20)) ? (sram_avail - (1ull << 20)) : 0ull) / Dsv41Dims::KV_DIM));
        if (sram_cap >= 1024u && !pf_env_flag("EP4_DIRECT_NO_GATHER_F8_SRAM")) {
            constexpr uint32_t kGatherParts = 4u;
            auto pgs = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb_g;
            const int s_cp = sb_g.alloc();
            {
                const std::array<DirectTpcTensor, 5> t_cp = {
                    pf_t2(cp4->comp_kv_f8_tmp_hbm.addr(), DType::F8, Dsv41Dims::KV_DIM, sram_cap),
                    pf_t2(Sc.usable_base, DType::F8, Dsv41Dims::KV_DIM, sram_cap),
                    dum, dum, dum,
                };
                const std::array<uint32_t, 3> srfs_cp = {2u /*op=2: HBM->SRAM*/, 0u /*n_rows*/, dk::f32_bits(0.25f)};
                const std::array<int, 3> stags_cp = {-1, PTAG_CP4_COMP_NROWS_SRF, -1};
                pgs->add_tpc(gkv_pure_isa, t_cp, srfs_cp, 24u, 24u, -1, 0u, s_cp, 0xf, {}, stags_cp, 0);
                sb_g.add(s_cp, 24u);
            }
            {
                const std::array<DirectTpcTensor, 5> t_g = {
                    pf_t2(Sc.usable_base, DType::F8, Dsv41Dims::KV_DIM, sram_cap),
                    pf_t2(pf.idx_topk_all_hbm.addr(), DType::I32, Dsv41Topology::kCompTileW, R),
                    pf_t3(pf.sel_kv_f8_hbm.addr(), DType::F8, Dsv41Dims::KV_DIM, Dsv41Topology::kCompTileW, R),
                    pf_t2(pf.sel_mask_all_hbm.addr(), DType::BF16, Dsv41Topology::kCompTileW, R),
                    dum,
                };
                const std::array<int, 5> tags_g = {-1, PTAG_IDX_TOPK_IN, PTAG_SEL_KV_F8, PTAG_SEL_MASK_HBM, -1};
                const std::array<uint32_t, 3> srfs_g = {1u | (kGatherParts << 8), 0u, dk::f32_bits(0.25f)};
                pgs->add_tpc(gkv_pure_isa, t_g, srfs_g, R * kGatherParts, active_tpc_pf(R * kGatherParts),
                             s_cp, sb_g.get(s_cp), -1, 0xf, tags_g, {}, 0);
            }
            pgs->prepare();
            cp4->plan_gather_kv_f8_sram = std::move(pgs);
            cp4->sram_kv_f8_cap = sram_cap;
        }
        cp4->has_gather_f8_pure = true;
    }

    // Wave-Pipelined 8-QT K6 Score+Emit (`MME idx_qk(qt+1) || TPC k6_block8(qt)`) for N=1..8 chunks (<=32K)
    if (!pf_env_flag("EP4_DIRECT_NO_K6_WAVE8")) {
        const uint32_t max_wave_n = std::min<uint32_t>(8u, pf.max_idx_chunks);
        const uint32_t tier_L = std::min<uint32_t>(32768u, pf.max_idx_L);
        const uint64_t dots_bytes = uint64_t(Qt) * Dsv41Topology::kIdxHeads * Dsv41Topology::kIdxChunkL * 2ull;
        const std::array<uint64_t, 2> sram_dots = {S_pf.usable_base, S_pf.usable_base + dots_bytes};
        const uint64_t sram_b8_meta = S_pf.sram_base + (33ull << 20);
        const dk::k6_indexer_score::Srfs hs_srfs{
            dk::dsv41::kIndexWeightScale,
            dk::k6_indexer_score::kFlagApplyReachMask | dk::k6_indexer_score::kFlagScaleWts |
                dk::k6_indexer_score::kFlagUseFma,
            8u,
        };
        const auto hs_sw = hs_srfs.words();
        const uint64_t hs_isa = kernels_->get(dk::k6_indexer_score::kSpec);
        const auto hs_grid = dk::k6_indexer_score::grid(Qt, 8u);
        const uint64_t k6_isa = kernels_->get(dk::k6_block8::kSpec);
        const uint64_t k6_s1_isa = kernels_->try_get("direct_k6_direct32k_s1")
                                       ? kernels_->get("direct_k6_direct32k_s1")
                                       : k6_isa;
        const uint64_t k6_s3_isa = kernels_->try_get("direct_k6_direct32k_s3")
                                       ? kernels_->get("direct_k6_direct32k_s3")
                                       : k6_isa;
        const auto k6_grid = dk::k6_block8::grid(Qt);
        const dk::k6_block8::Srfs b8_s1{dk::k6_block8::kFlagStage1Filter | dk::k6_block8::kFlagRawBf16Scores};
        const auto b8_sw1 = b8_s1.words();
        const dk::k6_block8::Srfs b8_s3{dk::k6_block8::kFlagStage3Emit};
        const auto b8_sw3 = b8_s3.words();

        auto build_k6_wave_span = [&](uint32_t N, uint32_t qt_beg, uint32_t qt_cnt) -> std::unique_ptr<DirectPlan> {
            auto pw = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;
            auto emit_mme = [&](uint32_t qt, uint32_t j, int wait_sob, int sig_sob) {
                const uint64_t q_a = pf.idx_q_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::IDX_Q_DIM * 2ull;
                pw->add_mme(pf.idx_qk_l4096, q_a, global_idx_k_hbm_[0].addr(), sram_dots[j & 1u], 0,
                            wait_sob, (wait_sob >= 0) ? sb.get(wait_sob) : 0u, sig_sob,
                            {-1, PTAG_IDX_K_CHUNK_0 + static_cast<int>(j), -1, -1});
                sb.add(sig_sob, pf.idx_qk_l4096.signal_count);
            };
            auto emit_hs = [&](uint32_t qt, uint32_t j, int wait_sob, int sig_sob) {
                const uint64_t w_a = pf.idx_w_hbm.addr() + uint64_t(qt) * Qt * Dsv41Topology::kIdxHeads * 2ull;
                const uint64_t vl_a = pf.idx_chunk_vlen_hbm.addr() + (uint64_t(qt) * N + j) * Qt * 4ull;
                const uint64_t sc_a = pf.idx_scores_hbm.addr() + uint64_t(j) * Dsv41Topology::kIdxChunkL * 2ull;
                const std::array<DirectTpcTensor, 4> t = {
                    pf_t3(sram_dots[j & 1u], DType::BF16, Dsv41Topology::kIdxChunkL, Dsv41Topology::kIdxHeads, Qt),
                    pf_t2(w_a, DType::BF16, Dsv41Topology::kIdxHeads, Qt),
                    pf_t1(vl_a, DType::I32, Qt),
                    pf_t2(sc_a, DType::BF16, Dsv41Topology::kIdxChunkL, Qt, pf.max_idx_L),
                };
                const uint32_t c = pf_add_spec_tpc(*pw, hs_isa, dk::k6_indexer_score::kSpec, t, hs_sw, hs_grid,
                                                   wait_sob, sb.get(wait_sob), sig_sob);
                if (sig_sob >= 0) sb.add(sig_sob, c);
            };
            auto emit_b8 = [&](uint32_t qt, int wait_sob, int sig_done) {
                const uint64_t tv_a = pf.idx_total_vlen_hbm.addr() + uint64_t(qt) * Qt * 4ull;
                const std::array<DirectTpcTensor, 4> t_b8 = {
                    pf_t1(tv_a, DType::I32, Qt),
                    pf_t2(pf.idx_scores_hbm.addr(), DType::BF16, tier_L, Qt, pf.max_idx_L),
                    pf_t2(sram_b8_meta, DType::I32, dk::k6_block8::kMetaCols, Qt),
                    pf_t2(pf.idx_topk_all_hbm.addr(), DType::I32, Dsv41Topology::kCompTileW, Qt),
                };
                const std::array<int, 4> tags_out = {-1, -1, -1, PTAG_CP4_K6_TOPK_0 + static_cast<int>(qt)};
                const int s_s1 = sb.alloc();
                sb.add(s_s1, pf_add_spec_tpc(*pw, k6_s1_isa, dk::k6_block8::kSpec,
                                             t_b8, b8_sw1, k6_grid, wait_sob, sb.get(wait_sob), s_s1, tags_out));
                const uint32_t c3 = pf_add_spec_tpc(*pw, k6_s3_isa, dk::k6_block8::kSpec,
                                                    t_b8, b8_sw3, k6_grid, s_s1, sb.get(s_s1), sig_done, tags_out);
                if (sig_done >= 0) sb.add(sig_done, c3);
            };

            int s_qt_hs = -1;
            if (N == 1u) {
                const int s_m0 = sb.alloc();
                s_qt_hs = sb.alloc();
                emit_mme(qt_beg, 0u, -1, s_m0);
                emit_hs(qt_beg, 0u, s_m0, s_qt_hs);
            } else if (N == 2u) {
                const int s_m0 = sb.alloc();
                const int s_m1 = sb.alloc();
                s_qt_hs = sb.alloc();
                emit_mme(qt_beg, 0u, -1, s_m0);
                emit_mme(qt_beg, 1u, -1, s_m1);
                emit_hs(qt_beg, 0u, s_m0, s_qt_hs);
                emit_hs(qt_beg, 1u, s_m1, s_qt_hs);
            } else {
                const int s_m0 = sb.alloc();
                std::vector<int> sc(N - 1u, -1);
                for (uint32_t i = 0u; i + 1u < N; ++i) sc[i] = sb.alloc();
                s_qt_hs = sb.alloc();
                emit_mme(qt_beg, 0u, -1, s_m0);
                emit_mme(qt_beg, 1u, -1, sc[0]);
                emit_hs(qt_beg, 0u, s_m0, sc[0]);
                for (uint32_t j = 2u; j < N; ++j) {
                    emit_mme(qt_beg, j, sc[j - 2u], sc[j - 1u]);
                    emit_hs(qt_beg, j - 1u, sc[j - 2u], sc[j - 1u]);
                }
                emit_hs(qt_beg, N - 1u, sc[N - 2u], s_qt_hs);
            }

            for (uint32_t k = 0u; k + 1u < qt_cnt; ++k) {
                const uint32_t qt = qt_beg + k;
                const uint32_t nqt = qt + 1u;
                const int s_wave = sb.alloc();
                emit_b8(qt, s_qt_hs, s_wave);
                emit_mme(nqt, 0u, s_qt_hs, s_wave);
                if (N >= 2u) emit_mme(nqt, 1u, s_qt_hs, s_wave);

                if (N == 1u) {
                    s_qt_hs = sb.alloc();
                    emit_hs(nqt, 0u, s_wave, s_qt_hs);
                } else if (N == 2u) {
                    s_qt_hs = sb.alloc();
                    emit_hs(nqt, 0u, s_wave, s_qt_hs);
                    emit_hs(nqt, 1u, s_wave, s_qt_hs);
                } else {
                    std::vector<int> sc(N - 1u, -1);
                    for (uint32_t i = 0u; i + 1u < N; ++i) sc[i] = sb.alloc();
                    s_qt_hs = sb.alloc();
                    emit_hs(nqt, 0u, s_wave, sc[0]);
                    emit_mme(nqt, 2u, sc[0], sc[1]);
                    emit_hs(nqt, 1u, s_wave, sc[1]);
                    for (uint32_t j = 3u; j < N; ++j) {
                        emit_mme(nqt, j, sc[j - 2u], sc[j - 1u]);
                        emit_hs(nqt, j - 1u, sc[j - 2u], sc[j - 1u]);
                    }
                    emit_hs(nqt, N - 1u, sc[N - 2u], s_qt_hs);
                }
            }
            emit_b8(qt_beg + qt_cnt - 1u, s_qt_hs, -1);
            pw->prepare();
            return pw;
        };

        for (uint32_t N = 1u; N <= max_wave_n; ++N) {
            auto& spans = cp4->plan_k6_wave[N - 1u];
            if (N <= 2u) {
                spans.push_back({0u, 8u, build_k6_wave_span(N, 0u, 8u)});
            } else if (N <= 7u) {
                spans.push_back({0u, 4u, build_k6_wave_span(N, 0u, 4u)});
                spans.push_back({4u, 4u, build_k6_wave_span(N, 4u, 4u)});
            } else {
                spans.push_back({0u, 3u, build_k6_wave_span(N, 0u, 3u)});
                spans.push_back({3u, 3u, build_k6_wave_span(N, 3u, 3u)});
                spans.push_back({6u, 2u, build_k6_wave_span(N, 6u, 2u)});
            }
        }
        cp4->max_k6_wave_chunks = max_wave_n;
        cp4->has_k6_wave_all8 = true;
    }
    {
        constexpr uint32_t kHeadGroups = 4u;  // 64 tokens x 4 groups (16H each) = 256 items across 24 TPCs!
        constexpr uint64_t kRow64F8Bytes = uint64_t(NH) * Dsv41Dims::HEAD_DIM * 1ull;  // 32 KiB/token
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        auto emit_qk = [&](uint32_t qt, int wait_sob, int sig_sob) {
            const int b = static_cast<int>(qt & 1u);
            const uint64_t q_bf16 = cp4->q_all_hbm.addr() + uint64_t(qt) * Qt * kRow64Bytes;
            const uint64_t q_f8 = cp4->q_all_f8_hbm.addr() + uint64_t(qt) * Qt * kRow64F8Bytes;
            const uint64_t win_a = pf.win_lin_kv_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::KV_DIM * 2ull;
            const uint32_t wt = (wait_sob >= 0) ? sb.get(wait_sob) : 0u;
            p->add_mme(cp4->mla_qk_w256, q_bf16, win_a, Sc.mla_S0[b], 0, wait_sob, wt, sig_sob);
            sb.add(sig_sob, cp4->mla_qk_w256.signal_count);
            p->add_mme(cp4->mla_sel_qk_f8, q_f8, pf.sel_kv_f8_hbm.addr(), Sc.mla_S1[b], 0,
                       wait_sob, wt, sig_sob, {-1, PTAG_CP4_SEL_KV_0 + static_cast<int>(qt), -1, -1});
            sb.add(sig_sob, cp4->mla_sel_qk_f8.signal_count);
        };
        auto emit_pv = [&](uint32_t qt, int wait_sob, int sig_sob) {
            const int b = static_cast<int>(qt & 1u);
            const uint64_t win_a = pf.win_lin_kv_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::KV_DIM * 2ull;
            const uint32_t wt = sb.get(wait_sob);
            p->add_mme(cp4->mla_pv_w256, Sc.mla_P0[b], win_a, Sc.mla_O_acc, 0, wait_sob, wt, sig_sob);
            sb.add(sig_sob, cp4->mla_pv_w256.signal_count);
            p->add_mme(cp4->mla_sel_pv_f8, Sc.sram_p_f8[b], pf.sel_kv_f8_hbm.addr(), Sc.mla_PV, 0,
                       wait_sob, wt, sig_sob, {-1, PTAG_CP4_SEL_KV_0 + static_cast<int>(qt), -1, -1});
            sb.add(sig_sob, cp4->mla_sel_pv_f8.signal_count);
        };
        auto emit_sm = [&](uint32_t qt, int wait_sob, int sig_sob) {
            const int b = static_cast<int>(qt & 1u);
            const std::array<DirectTpcTensor, 10> t = {
                pf_t2(Sc.mla_S0[b], DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                pf_t2(Sc.mla_S1[b], DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                pf_t2(pf.win_mask_hbm.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, Qt),
                pf_t2(pf.sel_mask_all_hbm.addr(), DType::BF16, Dsv41Topology::kCompTileW, Qt),
                pf_t1(cw2.attn_sink, DType::F32, NH),
                pf_t2(Sc.mla_P0[b], DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                pf_t2(Sc.sram_p_f8[b], DType::F8, Dsv41Topology::kCompTileW, q_rows),
                pf_t2(Sc.mla_l[b], DType::F32, 1u, q_rows),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const std::array<int, 10> tags = {
                -1, -1, PTAG_CP4_WIN_MASK_0 + static_cast<int>(qt), PTAG_CP4_SEL_MASK_0 + static_cast<int>(qt),
                TAG_SLOT_ATTN_SINK, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 3> srfs = {
                dk::f32_bits(dk::dsv41::kSoftmaxScale),
                dk::f32_bits(dk::dsv41::kSoftmaxScale * 16.0f),
                0u | (NH << 8) | (kHeadGroups << 16),
            };
            p->add_tpc(fsel_m0_isa, t, srfs, Qt * kHeadGroups, active_tpc_pf(Qt * kHeadGroups),
                       wait_sob, sb.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
            sb.add(sig_sob, active_tpc_pf(Qt * kHeadGroups));
        };
        auto emit_acc = [&](uint32_t qt, int wait_sob, int sig_sob) {
            const int b = static_cast<int>(qt & 1u);
            const uint64_t o_addr = cp4->o_bf16_hbm.addr() + uint64_t(qt) * Qt * kRow64Bytes;
            const std::array<DirectTpcTensor, 10> t = {
                pf_t2(Sc.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                pf_t2(Sc.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                pf_t2(Sc.mla_l[b], DType::F32, 1u, q_rows),
                pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                pf_t1(pf.rope_pos_hbm.addr(), DType::I32, Qt),
                pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const std::array<int, 10> tags = {-1, -1, -1, -1, PTAG_CP4_RPOS_0 + static_cast<int>(qt), -1, -1, -1, -1, -1};
            const std::array<uint32_t, 3> srfs = {
                dk::f32_bits(0.03125f),
                dk::f32_bits(1.0f),
                1u | (NH << 8) | (kHeadGroups << 16),
            };
            p->add_tpc(fsel_m1_isa, t, srfs, Qt * kHeadGroups, active_tpc_pf(Qt * kHeadGroups),
                       wait_sob, sb.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
            if (sig_sob >= 0) sb.add(sig_sob, active_tpc_pf(Qt * kHeadGroups));
        };

        // Zero-Bubble Lockstep Wave Pipeline across qt = 0..7 (17 SOBs):
        const int s_qk0 = sb.alloc();
        const int s_wave0 = sb.alloc();
        emit_qk(0u, -1, s_qk0);
        emit_qk(1u, -1, s_wave0);
        emit_sm(0u, s_qk0, s_wave0);

        int s_prev = s_wave0;
        for (uint32_t k = 1u; k <= 6u; ++k) {
            const int s_pv = sb.alloc();
            const int s_next = sb.alloc();
            emit_pv(k - 1u, s_prev, s_pv);
            emit_qk(k + 1u, s_prev, s_next);
            emit_sm(k, s_prev, s_next);
            emit_acc(k - 1u, s_pv, s_next);
            s_prev = s_next;
        }
        const int s_pv6 = sb.alloc();
        const int s_wave7 = sb.alloc();
        const int s_pv7 = sb.alloc();
        emit_pv(6u, s_prev, s_pv6);
        emit_sm(7u, s_prev, s_wave7);
        emit_acc(6u, s_pv6, s_wave7);
        emit_pv(7u, s_wave7, s_pv7);
        emit_acc(7u, s_pv7, -1);

        p->prepare();
        cp4->plan_mla_sel_f8_all8 = std::move(p);
    }

    // Single 8-QT Wave-Pipelined Dense FlashMLA (`plan_mla_win_all8` for L0/L1, `plan_mla_comp_all8` for L2..L39)
    if (!pf_env_flag("EP4_DIRECT_NO_MLA_DENSE_ALL8")) {
        constexpr uint32_t kHeadGroups = 4u;
        auto build_cp4_mla_dense_all8 = [&](bool has_comp) -> std::unique_ptr<DirectPlan> {
            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;
            const uint64_t sm_isa_d = has_comp ? fsel_m4_isa : fsel_m5_isa;
            const uint32_t sm_mode = has_comp ? 4u : 5u;
            const uint64_t def_cos = has_comp ? rope_yarn_cos_hbm_.addr() : rope_base_cos_hbm_.addr();
            const uint64_t def_sin = has_comp ? rope_yarn_sin_hbm_.addr() : rope_base_sin_hbm_.addr();
            const float acc_pv_scale = has_comp ? 1.0f : 0.0f;

            auto emit_qk = [&](uint32_t qt, int wait_sob, int sig_sob) {
                const int b = static_cast<int>(qt & 1u);
                const uint64_t q_bf16 = cp4->q_all_hbm.addr() + uint64_t(qt) * Qt * kRow64Bytes;
                const uint64_t win_a = pf.win_lin_kv_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::KV_DIM * 2ull;
                const uint32_t wt = (wait_sob >= 0) ? sb.get(wait_sob) : 0u;
                p->add_mme(cp4->mla_qk_w256, q_bf16, win_a, Sc.mla_S0[b], 0, wait_sob, wt, sig_sob);
                sb.add(sig_sob, cp4->mla_qk_w256.signal_count);
                if (has_comp) {
                    p->add_mme(cp4->mla_qk_w512, q_bf16, global_comp_kv_hbm_[0].addr(), Sc.mla_S1[b], 0,
                               wait_sob, wt, sig_sob, {-1, TAG_COMP_KV, -1, -1});
                    sb.add(sig_sob, cp4->mla_qk_w512.signal_count);
                }
            };
            auto emit_pv = [&](uint32_t qt, int wait_sob, int sig_sob) {
                const int b = static_cast<int>(qt & 1u);
                const uint64_t win_a = pf.win_lin_kv_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::KV_DIM * 2ull;
                const uint32_t wt = sb.get(wait_sob);
                p->add_mme(cp4->mla_pv_w256, Sc.mla_P0[b], win_a, Sc.mla_O_acc, 0, wait_sob, wt, sig_sob);
                sb.add(sig_sob, cp4->mla_pv_w256.signal_count);
                if (has_comp) {
                    p->add_mme(cp4->mla_pv_w512, Sc.mla_P1[b], global_comp_kv_hbm_[0].addr(), Sc.mla_PV, 0,
                               wait_sob, wt, sig_sob, {-1, TAG_COMP_KV, -1, -1});
                    sb.add(sig_sob, cp4->mla_pv_w512.signal_count);
                }
            };
            auto emit_sm = [&](uint32_t qt, int wait_sob, int sig_sob) {
                const int b = static_cast<int>(qt & 1u);
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(Sc.mla_S0[b], DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(Sc.mla_S1[b], DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(pf.win_mask_hbm.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, Qt),
                    pf_t2(pf.comp_mask_r2_hbm.addr(), DType::BF16, Dsv41Topology::kCompTileW, Qt),
                    pf_t1(has_comp ? cw2.attn_sink : cw0.attn_sink, DType::F32, NH),
                    pf_t2(Sc.mla_P0[b], DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(Sc.mla_P1[b], DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(Sc.mla_l[b], DType::F32, 1u, q_rows),
                    pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                };
                const std::array<int, 10> tags = {
                    -1, -1, PTAG_CP4_WIN_MASK_0 + static_cast<int>(qt),
                    has_comp ? (PTAG_CP4_COMP_MASK_0 + static_cast<int>(qt)) : -1,
                    TAG_SLOT_ATTN_SINK, -1, -1, -1, -1, -1};
                const std::array<uint32_t, 3> srfs = {
                    dk::f32_bits(dk::dsv41::kSoftmaxScale),
                    dk::f32_bits(0.0f),
                    sm_mode | (NH << 8) | (kHeadGroups << 16),
                };
                p->add_tpc(sm_isa_d, t, srfs, Qt * kHeadGroups, active_tpc_pf(Qt * kHeadGroups),
                           wait_sob, sb.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
                sb.add(sig_sob, active_tpc_pf(Qt * kHeadGroups));
            };
            auto emit_acc = [&](uint32_t qt, int wait_sob, int sig_sob) {
                const int b = static_cast<int>(qt & 1u);
                const uint64_t o_addr = cp4->o_bf16_hbm.addr() + uint64_t(qt) * Qt * kRow64Bytes;
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(Sc.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(Sc.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(Sc.mla_l[b], DType::F32, 1u, q_rows),
                    pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t1(pf.rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t2(def_cos, DType::F32, 32u, max_rope_seq_),
                    pf_t2(def_sin, DType::F32, 32u, max_rope_seq_),
                    pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                };
                const std::array<int, 10> tags = {-1, -1, -1, -1, PTAG_CP4_RPOS_0 + static_cast<int>(qt), -1, -1, -1, -1, -1};
                const std::array<uint32_t, 3> srfs = {
                    dk::f32_bits(acc_pv_scale),
                    dk::f32_bits(1.0f),
                    1u | (NH << 8) | (kHeadGroups << 16),
                };
                p->add_tpc(fsel_m1_isa, t, srfs, Qt * kHeadGroups, active_tpc_pf(Qt * kHeadGroups),
                           wait_sob, sb.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
                if (sig_sob >= 0) sb.add(sig_sob, active_tpc_pf(Qt * kHeadGroups));
            };

            const int s_qk0 = sb.alloc();
            const int s_wave0 = sb.alloc();
            emit_qk(0u, -1, s_qk0);
            emit_qk(1u, -1, s_wave0);
            emit_sm(0u, s_qk0, s_wave0);

            int s_prev = s_wave0;
            for (uint32_t k = 1u; k <= 6u; ++k) {
                const int s_pv = sb.alloc();
                const int s_next = sb.alloc();
                emit_pv(k - 1u, s_prev, s_pv);
                emit_qk(k + 1u, s_prev, s_next);
                emit_sm(k, s_prev, s_next);
                emit_acc(k - 1u, s_pv, s_next);
                s_prev = s_next;
            }
            const int s_pv6 = sb.alloc();
            const int s_wave7 = sb.alloc();
            const int s_pv7 = sb.alloc();
            emit_pv(6u, s_prev, s_pv6);
            emit_sm(7u, s_prev, s_wave7);
            emit_acc(6u, s_pv6, s_wave7);
            emit_pv(7u, s_wave7, s_pv7);
            emit_acc(7u, s_pv7, -1);

            p->prepare();
            return p;
        };
        cp4->plan_mla_win_all8 = build_cp4_mla_dense_all8(false);
        cp4->plan_mla_comp_all8 = build_cp4_mla_dense_all8(true);
        cp4->has_mla_dense_all8 = true;
    }
    for (uint32_t qt = 0; qt < 8u; ++qt) {
        cp4->plan_mla_win[qt] = build_cp4_mla_dense(qt, false);
        cp4->plan_mla_comp[qt] = build_cp4_mla_dense(qt, true);
    }

    // 8. plan_attn_post (2x ping-pong 4-shard wo_a + wo_b -> SRAM F32 sum -> pf.comm_send_hbm[sl], MME||TPC overlapped!)
    {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;
        const uint64_t ogq_isa = kernels_->get("direct_o_group_quant_fp8");
        const uint64_t woaq_isa = kernels_->get("direct_woa_dq_quant_fp8");

        const int s_ogq0 = sb.alloc(), s_ogq1 = sb.alloc(), s_ogq2 = sb.alloc(), s_ogq3 = sb.alloc();
        const int s_woa0 = sb.alloc(), s_wq0_woa1 = sb.alloc(), s_wob0_wq1 = sb.alloc();
        const int s_acc0_wob1 = sb.alloc(), s_acc1_woa2 = sb.alloc();
        const int s_wq2_woa3 = sb.alloc(), s_wq3 = sb.alloc(), s_wob2 = sb.alloc(), s_acc2_wob3 = sb.alloc();
        const int s_acc3 = sb.alloc();

        auto emit_ogq = [&](uint32_t sh, int wait_sob, int sig_sob) {
            const int b = static_cast<int>(sh & 1u);
            const uint32_t items = 2u * R;
            const std::array<DirectTpcTensor, 5> t = {
                pf_t3(cp4->o_bf16_hbm.addr(), DType::BF16, Dsv41Dims::O_GROUP_IN, 8u, R),
                pf_t2(Sc.o_g_fp8[b][0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                pf_t2(Sc.o_g_s[b][0], DType::F32, 1u, R),
                pf_t2(Sc.o_g_fp8[b][1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                pf_t2(Sc.o_g_s[b][1], DType::F32, 1u, R),
            };
            const std::array<uint32_t, 1> srfs = {1u | (sh << 8)};
            p->add_tpc(ogq_isa, t, srfs, items, active_tpc_pf(items),
                       wait_sob, (wait_sob >= 0) ? sb.get(wait_sob) : 0u, sig_sob, 0xf, {}, {}, 0);
            sb.add(sig_sob, active_tpc_pf(items));
        };
        auto emit_woa = [&](uint32_t sh, int wait_sob, int sig_sob) {
            const int b = static_cast<int>(sh & 1u);
            const uint64_t g0_a = cw0.wo_a_w[sh];
            const uint64_t g1_a = cw0.wo_a_w[sh] + uint64_t(Dsv41Dims::O_LORA) * Dsv41Dims::O_GROUP_IN;
            p->add_mme_pair(pf.woa_1g,
                            Sc.o_g_fp8[b][0], g0_a, Sc.woa_raw[b][0],
                            Sc.o_g_fp8[b][1], g1_a, Sc.woa_raw[b][1],
                            wait_sob, sb.get(wait_sob), sig_sob,
                            {-1, PTAG_CP4_WOA_W00 + static_cast<int>(2u * sh), -1, -1},
                            {-1, PTAG_CP4_WOA_W00 + static_cast<int>(2u * sh + 1u), -1, -1});
            sb.add(sig_sob, pf.woa_1g.signal_count * 2u);
        };
        auto emit_woaq = [&](uint32_t sh, int wait_sob, int sig_sob) {
            const int b = static_cast<int>(sh & 1u);
            const std::array<DirectTpcTensor, 7> t = {
                pf_t2(Sc.woa_raw[b][0], DType::BF16, Dsv41Dims::O_LORA, R),
                pf_t2(Sc.woa_raw[b][1], DType::BF16, Dsv41Dims::O_LORA, R),
                pf_t2(Sc.o_g_s[b][0], DType::F32, 1u, R),
                pf_t2(Sc.o_g_s[b][1], DType::F32, 1u, R),
                pf_t1(cw0.wo_a_s[sh], DType::F32, Dsv41Dims::WOB_IN),
                pf_t2(Sc.wob_fp8[b], DType::F8, Dsv41Dims::WOB_IN, R),
                pf_t2(Sc.wob_s[b], DType::F32, 1u, R),
            };
            const std::array<int, 7> tags = {-1, -1, -1, -1, PTAG_CP4_WOA_S0 + static_cast<int>(sh), -1, -1};
            const std::array<uint32_t, 1> srfs = {1u};
            p->add_tpc(woaq_isa, t, srfs, R, active_tpc_pf(R), wait_sob, sb.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
            sb.add(sig_sob, active_tpc_pf(R));
        };
        auto emit_wob = [&](uint32_t sh, int wait_sob, int sig_sob) {
            const int b = static_cast<int>(sh & 1u);
            p->add_mme(pf.wob, Sc.wob_fp8[b], cw0.wo_b_w[sh], Sc.attn_raw[b], 0,
                       wait_sob, sb.get(wait_sob), sig_sob, {-1, PTAG_CP4_WOB_W0 + static_cast<int>(sh), -1, -1});
            sb.add(sig_sob, pf.wob.signal_count);
        };
        auto emit_acc = [&](uint32_t sh, int wait_sob, int sig_sob) {
            const int b = static_cast<int>(sh & 1u);
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(Sc.attn_raw[b], DType::BF16, Dsv41Dims::H, R),
                pf_t2(Sc.wob_s[b], DType::F32, 1u, R),
                pf_t1(cw0.wo_b_s[sh], DType::F32, Dsv41Dims::H),
                pf_t2(Sc.attn_acc_f32, DType::F32, Dsv41Dims::H, R),
                pf_t2(Sc.attn_raw[b], DType::BF16, Dsv41Dims::H, R),
                pf_t2(Sc.attn_raw[b], DType::BF16, Dsv41Dims::H, R),
                pf_t2(Sc.attn_raw[b], DType::BF16, Dsv41Dims::H, R),
                pf_t2(Sc.attn_raw[b], DType::BF16, Dsv41Dims::H, R),
            };
            const std::array<int, 8> tags = {-1, -1, PTAG_CP4_WOB_S0 + static_cast<int>(sh), -1, -1, -1, -1, -1};
            const uint32_t m_arg = ((sh == 0u) ? 0u : 1u) | 2u;  // bit 1: zero-shuffle interleaved SRAM acc!
            const std::array<uint32_t, 2> srfs = {4u | (m_arg << 8), dk::f32_bits(0.0f)};
            p->add_tpc(pfm_isa, t, srfs, R, active_tpc_pf(R), wait_sob, sb.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
            sb.add(sig_sob, active_tpc_pf(R));
        };

        // Strict total-order fence-monotonic 2x ping-pong schedule across shards 0..3:
        //   MME waits: s_ogq0 < s_ogq1 < s_wq0_woa1 < s_ogq2 < s_wob0_wq1 < s_ogq3 < s_wq2_woa3 < s_wq3
        //   TPC waits: (-1) < s_ogq0 < s_woa0 < s_wq0_woa1 < s_ogq2 < s_wob0_wq1 < s_ogq3 < s_acc0_wob1 < s_acc1_woa2 < s_wq2_woa3 < s_wob2 < s_acc2_wob3 < s_acc3
        emit_ogq(0, -1, s_ogq0);
        emit_woa(0, s_ogq0, s_woa0);
        emit_ogq(1, s_ogq0, s_ogq1);
        emit_woa(1, s_ogq1, s_wq0_woa1);
        emit_woaq(0, s_woa0, s_wq0_woa1);
        emit_wob(0, s_wq0_woa1, s_wob0_wq1);
        emit_ogq(2, s_wq0_woa1, s_ogq2);
        emit_woa(2, s_ogq2, s_acc1_woa2);
        emit_woaq(1, s_ogq2, s_wob0_wq1);
        emit_wob(1, s_wob0_wq1, s_acc0_wob1);
        emit_ogq(3, s_wob0_wq1, s_ogq3);
        emit_woa(3, s_ogq3, s_wq2_woa3);
        emit_acc(0, s_ogq3, s_acc0_wob1);
        emit_acc(1, s_acc0_wob1, s_acc1_woa2);
        emit_woaq(2, s_acc1_woa2, s_wq2_woa3);
        emit_wob(2, s_wq2_woa3, s_wob2);
        emit_woaq(3, s_wq2_woa3, s_wq3);
        emit_wob(3, s_wq3, s_acc2_wob3);
        emit_acc(2, s_wob2, s_acc2_wob3);
        emit_acc(3, s_acc2_wob3, s_acc3);

        // Finalize SRAM F32 -> HBM pf.comm_send_hbm[sl] BF16 (Mode 6)
        {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(Sc.attn_acc_f32, DType::F32, Dsv41Dims::H, R),
                pf_t2(pf.comm_send_hbm.addr(), DType::BF16, Dsv41Dims::H, R),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const std::array<int, 8> tags = {-1, PTAG_COMM_SEND, -1, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 2> srfs = {6u | (2u << 8), dk::f32_bits(0.0f)};
            p->add_tpc(pfm_isa, t, srfs, R, active_tpc_pf(R), s_acc3, sb.get(s_acc3), -1, 0xf, tags, {}, 0);
        }
        p->prepare();
        cp4->plan_attn_post = std::move(p);
    }

    // 9. plan_ffn_prep[0..7] (hc_post(attn from comm_send) -> norm -> router+topk + 4-shard Shared Expert -> se_out_bf16!)
    for (uint32_t sl = 0; sl < kMaxSlices; ++sl) {
        const uint64_t comm_send_sl = pf.comm_send_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 2ull;
        const uint64_t x_res_sl = pf.x_res_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull;
        const uint64_t attn_pre_sl = pf.attn_hc_pre_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t attn_post_sl = pf.attn_hc_post_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t attn_comb_sl =
            pf.attn_hc_comb_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t pre_mix_sl = pf.pre_mix_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t ffn_post_sl = pf.ffn_hc_post_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t ffn_comb_sl =
            pf.ffn_hc_comb_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t ffn_fp8_sl = pf.ffn_x_fp8_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 1ull;
        const uint64_t ffn_scale_sl = pf.ffn_x_scale_hbm.addr() + uint64_t(sl) * R * 4ull;
        const uint64_t topk_idx_sl = pf.topk_idx_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::TOPK * 4ull;
        const uint64_t topk_w_sl = pf.topk_w_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::TOPK * 4ull;
        const uint64_t se_out_sl = cp4->se_out_bf16_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 2ull;

        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        // 9.1 hc_post_res(attn): reads local full-summed attention output directly from pf.comm_send_hbm[sl]!
        const int s_post = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> t = {
                pf_t2(comm_send_sl, DType::BF16, Dsv41Dims::H, R),
                pf_t2(pre_mix_sl, DType::F32, 1u, R),
                pf_t1(lw0.wo_b.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(attn_post_sl, DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t3(attn_comb_sl, DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            };
            const dk::hc_post_res::Srfs srfs{0u, 1u};
            const auto sw = srfs.words();
            sb.add(s_post,
                   pf_add_spec_tpc(*p, kernels_->get(dk::hc_post_res::kSpec), dk::hc_post_res::kSpec,
                                   t, sw, dk::hc_post_res::grid(R, 1u), -1, 0, s_post));
        }

        int s_hcp = -1;
        if (pf.has_hc_proj_mme) {
            s_hcp = sb.alloc();
            p->add_mme(pf.hc_proj_bf16, x_res_sl, pf.hc_ffn_fn_bf16_addr(0u), Sc.hc_raw_mixes, 0,
                       s_post, sb.get(s_post), s_hcp, {-1, PTAG_HC_FFN_FN_BF16, -1, -1});
            sb.add(s_hcp, pf.hc_proj_bf16.signal_count);
        }

        const int s_norm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(attn_pre_sl, DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t1(lw0.ffn_norm.addr, DType::BF16, Dsv41Dims::H),
                pf_t2(Sc.x_norm, DType::BF16, Dsv41Dims::H, R),
                pf_t2(ffn_fp8_sl, DType::F8, Dsv41Dims::H, R),
                pf_t2(ffn_scale_sl, DType::F32, 1u, R),
            };
            const std::array<int, 6> tags = {-1, -1, PTAG_FFN_NORM, -1, -1, -1};
            const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::H),
                dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
            };
            const auto sw = srfs.words();
            sb.add(s_norm,
                   pf_add_spec_tpc(*p, kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec), dk::hc_pre_rmsnorm_fp8::kSpec,
                                   t, sw, dk::hc_pre_rmsnorm_fp8::grid(R), s_post, sb.get(s_post), s_norm, tags));
        }

        const int s_router = sb.alloc();
        p->add_mme(pf.router, Sc.x_norm, lw0.gate_weight.addr, Sc.router_logits, 0,
                   s_norm, sb.get(s_norm), s_router, {-1, PTAG_GATE_W, -1, -1});
        sb.add(s_router, pf.router.signal_count);

        // Overlapped FFN Sinkhorn (waits on s_hcp/s_post strictly before s_router -> fence(3) FIFO safe!)
        if (pf.has_hc_proj_mme) {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(lw0.hc_ffn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
                pf_t2(Sc.hc_raw_mixes, DType::F32, 24u, R),
                pf_t1(lw0.hc_ffn_scale.addr, DType::F32, 3u),
                pf_t1(lw0.hc_ffn_base.addr, DType::F32, 24u),
                pf_t2(pre_mix_sl, DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t2(ffn_post_sl, DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t3(ffn_comb_sl, DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            };
            const std::array<int, 8> tags = {-1, -1, -1, PTAG_HC_FFN_SCALE, PTAG_HC_FFN_BASE, -1, -1, -1};
            dk::hc_sinkhorn::Srfs srfs{};
            srfs.flags = dk::hc_sinkhorn::kFlagUsePrecompMixes;
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p, kernels_->get(dk::hc_sinkhorn::kSpec), dk::hc_sinkhorn::kSpec,
                            t, sw, dk::hc_sinkhorn::grid(R), s_hcp, sb.get(s_hcp), -1, tags);
        } else {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(lw0.hc_ffn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
                pf_t2(pre_mix_sl, DType::F32, 24u, R),
                pf_t1(lw0.hc_ffn_scale.addr, DType::F32, 3u),
                pf_t1(lw0.hc_ffn_base.addr, DType::F32, 24u),
                pf_t2(pre_mix_sl, DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t2(ffn_post_sl, DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t3(ffn_comb_sl, DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            };
            const std::array<int, 8> tags = {-1, PTAG_HC_FFN_FN, -1, PTAG_HC_FFN_SCALE, PTAG_HC_FFN_BASE, -1, -1, -1};
            const dk::hc_sinkhorn::Srfs srfs{};
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p, kernels_->get(dk::hc_sinkhorn::kSpec), dk::hc_sinkhorn::kSpec,
                            t, sw, dk::hc_sinkhorn::grid(R), s_post, sb.get(s_post), -1, tags);
        }

        // Parallel Top-K Routing -> pf.topk_idx_hbm[sl] / pf.topk_w_hbm[sl]
        {
            const std::array<DirectTpcTensor, 7> t = {
                pf_t2(Sc.router_logits, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS, R),
                pf_t1(lw0.gate_bias.addr, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS),
                pf_t2(topk_idx_sl, DType::I32, Dsv41Dims::TOPK, R),
                pf_t2(topk_w_sl, DType::F32, Dsv41Dims::TOPK, R),
                pf_t1(topk_idx_sl, DType::I32, 1u),
                pf_t1(topk_idx_sl, DType::I32, 1u),
                pf_t1(topk_w_sl, DType::F32, 1u),
            };
            const std::array<int, 7> tags = {-1, PTAG_GATE_BIAS, -1, -1, -1, -1, -1};
            const dk::moe_route_topk::Srfs s0{1.0f / dk::dsv41::kGateTemp,
                                              dk::dsv41::kRouteScale,
                                              static_cast<uint32_t>(lw0.fp4.start_idx),
                                              lw0.fp4.n_experts,
                                              1u,
                                              1u,
                                              dk::moe_route_topk::kFlagNormTopkProb};
            const auto sw0 = s0.words();
            pf_add_spec_tpc(*p, kernels_->get("direct_moe_route_topk_dsv41"), dk::moe_route_topk::kSpec,
                            t, sw0, dk::moe_route_topk::grid_parallel_topk(R), s_router, sb.get(s_router), -1, tags);
        }

        if (cp4_host_ecb) p->set_host_code(true);
        p->prepare();
        cp4->plan_ffn_route[sl] = std::move(p);

        // 9b. Separate plan_shared_exp[sl] so 4-Shard Shared Expert (~117 ms/rd on MME+TPC)
        //     overlaps 100% concurrently with async HCCL AllGather(topk + ffn_x_fp8 + ffn_x_scale) on RoCE NIC!
        {
            auto ps = std::make_unique<DirectPlan>(*rt_, 0);
            if (cp4_host_ecb) ps->set_host_code(true);
            PfSobBook sb2;
            const int s_se1_0 = sb2.alloc(), s_sw0_se11 = sb2.alloc(), s_sw1 = sb2.alloc();
            const int s_se2_0 = sb2.alloc(), s_acc0_se21 = sb2.alloc(), s_acc1_se12 = sb2.alloc();
            const int s_sw2_se13 = sb2.alloc(), s_sw3 = sb2.alloc(), s_se2_2 = sb2.alloc(), s_acc2_se23 = sb2.alloc();
            const int s_acc3 = sb2.alloc();
            const uint64_t sw_isa = kernels_->get(dk::swiglu_dq_fp8::kSpec);
            const dk::swiglu_dq_fp8::Srfs sw_srfs{dk::dsv41::kSwigluLimit, dk::swiglu_dq_fp8::kFlagUsePow2};
            const auto sw_words = sw_srfs.words();
            const auto sw_grid = dk::swiglu_dq_fp8::grid(R);

            auto emit_se1 = [&](uint32_t sh, int wait_sob, int sig_sob) {
                const int b = static_cast<int>(sh & 1u);
                const uint32_t wt = (wait_sob >= 0) ? sb2.get(wait_sob) : 0u;
                ps->add_mme(pf.shared_w13, ffn_fp8_sl, cw0.se_w13_w[sh], Sc.se_gu_raw[b], 0,
                            wait_sob, wt, sig_sob, {-1, PTAG_CP4_SE13_W0 + static_cast<int>(sh), -1, -1});
                sb2.add(sig_sob, pf.shared_w13.signal_count);
            };
            auto emit_sw = [&](uint32_t sh, int wait_sob, int sig_sob) {
                const int b = static_cast<int>(sh & 1u);
                const std::array<DirectTpcTensor, 5> t = {
                    pf_t2(Sc.se_gu_raw[b], DType::BF16, Dsv41Dims::SHARED_2I, R),
                    pf_t2(ffn_scale_sl, DType::F32, 1u, R),
                    pf_t1(cw0.se_w13_s[sh], DType::F32, Dsv41Dims::SHARED_2I),
                    pf_t2(Sc.se_hq[b], DType::F8, Dsv41Dims::SHARED_I, R),
                    pf_t2(Sc.se_hs[b], DType::F32, 1u, R),
                };
                const std::array<int, 5> tags = {-1, -1, PTAG_CP4_SE13_S0 + static_cast<int>(sh), -1, -1};
                sb2.add(sig_sob, pf_add_spec_tpc(*ps, sw_isa, dk::swiglu_dq_fp8::kSpec, t, sw_words, sw_grid,
                                                 wait_sob, sb2.get(wait_sob), sig_sob, tags));
            };
            auto emit_se2 = [&](uint32_t sh, int wait_sob, int sig_sob) {
                const int b = static_cast<int>(sh & 1u);
                ps->add_mme(pf.shared_w2, Sc.se_hq[b], cw0.se_w2_w[sh], Sc.se_out_raw[b], 0,
                            wait_sob, sb2.get(wait_sob), sig_sob, {-1, PTAG_CP4_SE2_W0 + static_cast<int>(sh), -1, -1});
                sb2.add(sig_sob, pf.shared_w2.signal_count);
            };
            auto emit_se_acc = [&](uint32_t sh, int wait_sob, int sig_sob) {
                const int b = static_cast<int>(sh & 1u);
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(Sc.se_out_raw[b], DType::BF16, Dsv41Dims::H, R),
                    pf_t2(Sc.se_hs[b], DType::F32, 1u, R),
                    pf_t1(cw0.se_w2_s[sh], DType::F32, Dsv41Dims::H),
                    pf_t2(Sc.se_acc_f32, DType::F32, Dsv41Dims::H, R),
                    pf_t2(Sc.se_out_raw[b], DType::BF16, Dsv41Dims::H, R),
                    pf_t2(Sc.se_out_raw[b], DType::BF16, Dsv41Dims::H, R),
                    pf_t2(Sc.se_out_raw[b], DType::BF16, Dsv41Dims::H, R),
                    pf_t2(Sc.se_out_raw[b], DType::BF16, Dsv41Dims::H, R),
                };
                const std::array<int, 8> tags = {-1, -1, PTAG_CP4_SE2_S0 + static_cast<int>(sh), -1, -1, -1, -1, -1};
                const uint32_t m_arg = ((sh == 0u) ? 0u : 1u) | 2u;  // bit 1: zero-shuffle interleaved SRAM acc!
                const std::array<uint32_t, 2> srfs = {4u | (m_arg << 8), dk::f32_bits(0.0f)};
                ps->add_tpc(pfm_isa, t, srfs, R, active_tpc_pf(R), wait_sob, sb2.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
                sb2.add(sig_sob, active_tpc_pf(R));
            };

            // Strict total-order fence-monotonic 2x ping-pong across shards 0..3:
            emit_se1(0, -1, s_se1_0);
            emit_se1(1, -1, s_sw0_se11);
            emit_sw(0, s_se1_0, s_sw0_se11);
            emit_se2(0, s_sw0_se11, s_se2_0);
            emit_se1(2, s_sw0_se11, s_acc1_se12);
            emit_sw(1, s_sw0_se11, s_sw1);
            emit_se2(1, s_sw1, s_acc0_se21);
            emit_se1(3, s_sw1, s_sw2_se13);
            emit_se_acc(0, s_se2_0, s_acc0_se21);
            emit_se_acc(1, s_acc0_se21, s_acc1_se12);
            emit_sw(2, s_acc1_se12, s_sw2_se13);
            emit_se2(2, s_sw2_se13, s_se2_2);
            emit_sw(3, s_sw2_se13, s_sw3);
            emit_se2(3, s_sw3, s_acc2_se23);
            emit_se_acc(2, s_se2_2, s_acc2_se23);
            emit_se_acc(3, s_acc2_se23, s_acc3);

            // Finalize SRAM F32 Sc.se_acc_f32 -> HBM cp4->se_out_bf16_hbm[sl] (zero-shuffle interleaved!)
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(Sc.se_acc_f32, DType::F32, Dsv41Dims::H, R),
                pf_t2(se_out_sl, DType::BF16, Dsv41Dims::H, R),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const std::array<uint32_t, 2> srfs = {6u | (2u << 8), dk::f32_bits(0.0f)};
            ps->add_tpc(pfm_isa, t, srfs, R, active_tpc_pf(R), s_acc3, sb2.get(s_acc3), -1, 0xf, {}, {}, 0);

            ps->prepare();
            cp4->plan_shared_exp[sl] = std::move(ps);
        }
    }

    // 10. Global 16,384-Token Pipelined 4-Expert Quad + Same-Expert 2x512 Weight-Reuse RMW-SRAM MoE!
    const uint32_t moe_E = lw0.fp4.n_experts;
    const uint32_t moe_E2 = 2u * moe_E;
    const uint32_t moe_I = Dsv41Dims::MOE_I;
    const uint32_t moe_H = Dsv41Dims::H;
    const uint64_t moe_exp_isa = kernels_->get(dk::fp4_expand_sram::kSpec);

    auto add_moe_gather = [&](DirectPlan& p, PfSobBook& sb, uint32_t cap, int b,
                              uint64_t e_a, uint64_t i_a, int wait_sob, int sig_sob) {
        const std::array<DirectTpcTensor, 8> t = {
            pf_t2(cp4->moe_x_fp8_all_hbm.addr(), DType::F8, moe_H, M_all),
            pf_t2(cp4->moe_xs_all_hbm.addr(), DType::F32, 1u, M_all),
            pf_t1(i_a, DType::I32, cap),
            pf_t1(e_a, DType::I32, 1u),
            pf_t2(Sc.moe_x_tile[b], DType::F8, moe_H, cap),
            pf_t2(Sc.moe_xs_tile[b], DType::F32, 1u, cap),
            pf_t1(e_a, DType::I32, 1u),
            pf_t1(e_a, DType::I32, 1u),
        };
        const std::array<uint32_t, 2> srfs = {1u, dk::f32_bits(0.0f)};
        p.add_tpc(pfm_isa, t, srfs, cap, active_tpc_pf(cap),
                  wait_sob, (wait_sob >= 0) ? sb.get(wait_sob) : 0u, sig_sob, 0xf, {}, {}, 0);
        if (sig_sob >= 0) sb.add(sig_sob, active_tpc_pf(cap));
    };
    auto add_moe_exp_w13 = [&](DirectPlan& p, PfSobBook& sb, int half_idx, uint64_t rmw_dst,
                               uint64_t e_a, int wait_sob, int sig_sob) {
        const std::array<DirectTpcTensor, 6> t = {
            pf_t3(lw0.fp4.pk13.addr, DType::U8, moe_H / 2u, moe_I, moe_E2),
            pf_t4(lw0.fp4.st13.addr, DType::U8, lw0.fp4.s13_width, lw0.fp4.s13_splits, moe_I / 32u, moe_E2),
            pf_t2(lw0.fp4.rs13.addr, DType::F32, moe_I, moe_E2),
            pf_t1(e_a, DType::I32, 1u),
            pf_t1(fp4_lut_hbm_.addr(), DType::I32, 256u),
            pf_t3(rmw_dst, DType::F8, moe_H, moe_I, 1u),
        };
        const std::array<int, 6> tags = {PTAG_FP4_PK13, PTAG_FP4_ST13, PTAG_FP4_RS13, -1, -1, -1};
        const dk::fp4_expand_sram::Srfs srfs{2, half_idx, -1};
        const auto sw = srfs.words();
        const uint32_t c = pf_add_spec_tpc(p, moe_exp_isa, dk::fp4_expand_sram::kSpec, t, sw,
                                           dk::fp4_expand_sram::grid(moe_I),
                                           wait_sob, (wait_sob >= 0) ? sb.get(wait_sob) : 0u, sig_sob, tags);
        if (sig_sob >= 0) sb.add(sig_sob, c);
    };
    auto add_moe_exp_w2 = [&](DirectPlan& p, PfSobBook& sb, uint64_t rmw_dst,
                              uint64_t e_a, int wait_sob, int sig_sob) {
        const std::array<DirectTpcTensor, 6> t = {
            pf_t3(lw0.fp4.pk2.addr, DType::U8, moe_I / 2u, moe_H, moe_E),
            pf_t4(lw0.fp4.st2.addr, DType::U8, lw0.fp4.s2_width, lw0.fp4.s2_splits, moe_H / 32u, moe_E),
            pf_t2(lw0.fp4.rs2.addr, DType::F32, moe_H, moe_E),
            pf_t1(e_a, DType::I32, 1u),
            pf_t1(fp4_lut_hbm_.addr(), DType::I32, 256u),
            pf_t3(rmw_dst, DType::F8, moe_I, moe_H, 1u),
        };
        const std::array<int, 6> tags = {PTAG_FP4_PK2, PTAG_FP4_ST2, PTAG_FP4_RS2, -1, -1, -1};
        const dk::fp4_expand_sram::Srfs srfs{1, 0, -1};
        const auto sw = srfs.words();
        const uint32_t c = pf_add_spec_tpc(p, moe_exp_isa, dk::fp4_expand_sram::kSpec, t, sw,
                                           dk::fp4_expand_sram::grid(moe_H),
                                           wait_sob, (wait_sob >= 0) ? sb.get(wait_sob) : 0u, sig_sob, tags);
        if (sig_sob >= 0) sb.add(sig_sob, c);
    };
    auto add_moe_swiglu = [&](DirectPlan& p, PfSobBook& sb, uint32_t cap, int b,
                              uint64_t e_a, uint64_t i_a, int wait_sob, int sig_sob) {
        const std::array<DirectTpcTensor, 8> t = {
            pf_t2(Sc.moe_g_raw, DType::BF16, moe_I, cap),
            pf_t2(Sc.moe_u_raw, DType::BF16, moe_I, cap),
            pf_t2(Sc.moe_xs_tile[b], DType::F32, 1u, cap),
            pf_t2(lw0.fp4.rs13.addr, DType::F32, 2u * moe_I, moe_E),
            pf_t1(e_a, DType::I32, 1u),
            pf_t1(i_a, DType::I32, cap),
            pf_t2(Sc.moe_hq_tile[b], DType::F8, moe_I, cap),
            pf_t2(Sc.moe_hs_tile[b], DType::F32, 1u, cap),
        };
        const std::array<int, 8> tags = {-1, -1, -1, PTAG_FP4_RS13, -1, -1, -1, -1};
        const std::array<uint32_t, 2> srfs = {2u, dk::f32_bits(dk::dsv41::kSwigluLimit)};
        p.add_tpc(pfm_isa, t, srfs, cap, active_tpc_pf(cap),
                  wait_sob, sb.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
        if (sig_sob >= 0) sb.add(sig_sob, active_tpc_pf(cap));
    };
    auto add_moe_scatter = [&](DirectPlan& p, PfSobBook& sb, uint32_t cap, int b,
                               uint64_t e_a, uint64_t i_a, uint64_t w_a, int wait_sob, int sig_sob) {
        const std::array<DirectTpcTensor, 8> t = {
            pf_t2(Sc.moe_out_raw, DType::BF16, moe_H, cap),
            pf_t2(Sc.moe_hs_tile[b], DType::F32, 1u, cap),
            pf_t2(lw0.fp4.rs2.addr, DType::F32, moe_H, moe_E),
            pf_t1(e_a, DType::I32, 1u),
            pf_t1(i_a, DType::I32, cap),
            pf_t1(w_a, DType::F32, cap),
            pf_t2(cp4->moe_acc_f32_all_hbm.addr(), DType::F32, moe_H, M_all),
            pf_t1(e_a, DType::I32, 1u),
        };
        const std::array<int, 8> tags = {-1, -1, PTAG_FP4_RS2, -1, -1, -1, -1, -1};
        const std::array<uint32_t, 2> srfs = {5u | (2u << 8) /*zero-shuffle ilv scatter_add_f32*/, dk::f32_bits(0.0f)};
        p.add_tpc(pfm_isa, t, srfs, cap, active_tpc_pf(cap),
                  wait_sob, sb.get(wait_sob), sig_sob, 0xf, tags, {}, 0);
        if (sig_sob >= 0) sb.add(sig_sob, active_tpc_pf(cap));
    };

    // Pipelined K-expert (K=1 single or K=4 quad) RMW-SRAM MoE plan:
    //   Overlaps Expert k+1's gather(x[b^1]) & expand(w13_gate -> rmw[0]) with Expert k's w2 MME!
    //   Strict total-order fence-monotonic on BOTH MME and TPC FIFOs!
    auto build_cp4_moe_k = [&](uint32_t cap,
                               uint32_t k_exp,
                               const MmeTemplate& w13_tmpl,
                               const MmeTemplate& w2_tmpl,
                               uint64_t e_base,
                               uint64_t i_base,
                               uint64_t w_base) -> std::unique_ptr<DirectPlan> {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        if (cp4_host_ecb) p->set_host_code(true);
        PfSobBook sb;

        auto ea = [&](uint32_t k) { return e_base + uint64_t(k) * 256ull; };
        auto ia = [&](uint32_t k) { return i_base + uint64_t(k) * uint64_t(cap) * 4ull; };
        auto wa = [&](uint32_t k) { return w_base + uint64_t(k) * uint64_t(cap) * 4ull; };

        std::array<int, 4> s_gate_in{-1, -1, -1, -1};
        s_gate_in[0] = sb.alloc();
        add_moe_gather(*p, sb, cap, 0, ea(0), ia(0), -1, s_gate_in[0]);
        add_moe_exp_w13(*p, sb, 0, Sc.rmw_slot[0], ea(0), -1, s_gate_in[0]);

        for (uint32_t k = 0; k < k_exp; ++k) {
            const int b = static_cast<int>(k & 1u);
            const bool has_next = (k + 1u < k_exp);
            const int s_up_in = sb.alloc();
            const int s_w13_done = sb.alloc();
            const int s_w2_in = sb.alloc();
            const int s_w2_done = sb.alloc();
            if (has_next) s_gate_in[k + 1u] = sb.alloc();

            // MME: w13_gate(k) -> g_raw
            p->add_mme(w13_tmpl, Sc.moe_x_tile[b], Sc.rmw_slot[0], Sc.moe_g_raw, 0,
                       s_gate_in[k], sb.get(s_gate_in[k]), s_w13_done);
            sb.add(s_w13_done, w13_tmpl.signal_count);
            // TPC: expand(k, up -> rmw[1]) overlaps w13_gate(k)
            add_moe_exp_w13(*p, sb, 1, Sc.rmw_slot[1], ea(k), s_gate_in[k], s_up_in);

            // MME: w13_up(k) -> u_raw
            p->add_mme(w13_tmpl, Sc.moe_x_tile[b], Sc.rmw_slot[1], Sc.moe_u_raw, 0,
                       s_up_in, sb.get(s_up_in), s_w13_done);
            sb.add(s_w13_done, w13_tmpl.signal_count);
            // TPC: expand(k, w2 -> rmw[2]) overlaps w13_up(k)
            add_moe_exp_w2(*p, sb, Sc.rmw_slot[2], ea(k), s_up_in, s_w2_in);

            // TPC: swiglu(k) reads g_raw+u_raw -> hq[b] (releases g_raw/u_raw & rmw[0]!)
            add_moe_swiglu(*p, sb, cap, b, ea(k), ia(k), s_w13_done, s_w2_in);

            // MME: w2(k) -> out_raw (aliases g_raw+u_raw safely!)
            p->add_mme(w2_tmpl, Sc.moe_hq_tile[b], Sc.rmw_slot[2], Sc.moe_out_raw, 0,
                       s_w2_in, sb.get(s_w2_in), s_w2_done);
            sb.add(s_w2_done, w2_tmpl.signal_count);

            // TPC: prefetch next expert k+1 (gather x[b^1] + expand gate -> rmw[0]) OVERLAPS w2(k)!
            if (has_next) {
                add_moe_gather(*p, sb, cap, b ^ 1, ea(k + 1u), ia(k + 1u), s_w2_in, s_gate_in[k + 1u]);
                add_moe_exp_w13(*p, sb, 0, Sc.rmw_slot[0], ea(k + 1u), s_w2_in, s_gate_in[k + 1u]);
            }

            // TPC: scatter_add(k) reads out_raw -> signals s_gate_in[k+1] to release out_raw for k+1's g_raw!
            add_moe_scatter(*p, sb, cap, b, ea(k), ia(k), wa(k), s_w2_done, has_next ? s_gate_in[k + 1u] : -1);
        }

        p->prepare();
        return p;
    };

    // Same-Expert 2x cap=512 Weight-Reuse Plan: expands w13_gate, w13_up, w2 ONCE for 2 tiles (up to 1,024 tokens!)
    auto build_cp4_moe_same2 = [&](uint64_t e_a, uint64_t i0_a, uint64_t w0_a,
                                   uint64_t i1_a, uint64_t w1_a) -> std::unique_ptr<DirectPlan> {
        constexpr uint32_t C = 512u;
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        if (cp4_host_ecb) p->set_host_code(true);
        PfSobBook sb;

        const int s_g0 = sb.alloc();
        const int s_u0 = sb.alloc();
        const int s_w13_0 = sb.alloc();
        const int s_w2_in0 = sb.alloc();
        const int s_w2_0 = sb.alloc();
        const int s_g1 = sb.alloc();
        const int s_w13_1 = sb.alloc();
        const int s_w2_in1 = sb.alloc();
        const int s_w2_1 = sb.alloc();

        // Tile 0 (expands gate -> rmw[0], up -> rmw[1], w2 -> rmw[2] ONCE)
        add_moe_gather(*p, sb, C, 0, e_a, i0_a, -1, s_g0);
        add_moe_exp_w13(*p, sb, 0, Sc.rmw_slot[0], e_a, -1, s_g0);

        p->add_mme(cp4->moe_w13_512, Sc.moe_x_tile[0], Sc.rmw_slot[0], Sc.moe_g_raw, 0, s_g0, sb.get(s_g0), s_w13_0);
        sb.add(s_w13_0, cp4->moe_w13_512.signal_count);
        add_moe_exp_w13(*p, sb, 1, Sc.rmw_slot[1], e_a, s_g0, s_u0);

        p->add_mme(cp4->moe_w13_512, Sc.moe_x_tile[0], Sc.rmw_slot[1], Sc.moe_u_raw, 0, s_u0, sb.get(s_u0), s_w13_0);
        sb.add(s_w13_0, cp4->moe_w13_512.signal_count);
        add_moe_exp_w2(*p, sb, Sc.rmw_slot[2], e_a, s_u0, s_w2_in0);
        add_moe_swiglu(*p, sb, C, 0, e_a, i0_a, s_w13_0, s_w2_in0);

        p->add_mme(cp4->moe_w2_512, Sc.moe_hq_tile[0], Sc.rmw_slot[2], Sc.moe_out_raw, 0,
                   s_w2_in0, sb.get(s_w2_in0), s_w2_0);
        sb.add(s_w2_0, cp4->moe_w2_512.signal_count);
        // Gather Tile 1 into x_tile[1] OVERLAPPING w2(0)!
        add_moe_gather(*p, sb, C, 1, e_a, i1_a, s_w2_in0, s_g1);
        add_moe_scatter(*p, sb, C, 0, e_a, i0_a, w0_a, s_w2_0, s_g1);

        // Tile 1: ZERO fp4_expand_sram! All 3 weights stay hot in rmw_slot[0..2]!
        p->add_mme(cp4->moe_w13_512, Sc.moe_x_tile[1], Sc.rmw_slot[0], Sc.moe_g_raw, 0, s_g1, sb.get(s_g1), s_w13_1);
        sb.add(s_w13_1, cp4->moe_w13_512.signal_count);
        p->add_mme(cp4->moe_w13_512, Sc.moe_x_tile[1], Sc.rmw_slot[1], Sc.moe_u_raw, 0, s_g1, sb.get(s_g1), s_w13_1);
        sb.add(s_w13_1, cp4->moe_w13_512.signal_count);
        add_moe_swiglu(*p, sb, C, 1, e_a, i1_a, s_w13_1, s_w2_in1);
        p->add_mme(cp4->moe_w2_512, Sc.moe_hq_tile[1], Sc.rmw_slot[2], Sc.moe_out_raw, 0,
                   s_w2_in1, sb.get(s_w2_in1), s_w2_1);
        sb.add(s_w2_1, cp4->moe_w2_512.signal_count);
        add_moe_scatter(*p, sb, C, 1, e_a, i1_a, w1_a, s_w2_1, -1);

        p->prepare();
        return p;
    };

    auto init_moe_tier = [&](Cp4PrefillRuntime::Cp4MoeTierPool& pool,
                             uint32_t cap,
                             uint32_t n_quad,
                             uint32_t n_single,
                             const MmeTemplate& w13_tmpl,
                             const MmeTemplate& w2_tmpl) {
        pool.cap = cap;
        pool.n_quad = n_quad;
        pool.n_single = n_single;
        pool.total_slots = n_quad * 4u + n_single;
        pool.e_sel_hbm = alloc(uint64_t(pool.total_slots) * 256ull);
        pool.tok_idx_hbm = alloc(uint64_t(pool.total_slots) * cap * 4ull);
        pool.tok_w_hbm = alloc(uint64_t(pool.total_slots) * cap * 4ull);
        pool.quad_plans.resize(n_quad);
        for (uint32_t q = 0; q < n_quad; ++q) {
            const uint32_t s0 = q * 4u;
            pool.quad_plans[q] = build_cp4_moe_k(cap, 4u, w13_tmpl, w2_tmpl,
                                                 pool.e_sel_hbm.addr() + uint64_t(s0) * 256ull,
                                                 pool.tok_idx_hbm.addr() + uint64_t(s0) * cap * 4ull,
                                                 pool.tok_w_hbm.addr() + uint64_t(s0) * cap * 4ull);
        }
        pool.single_plans.resize(n_single);
        for (uint32_t i = 0; i < n_single; ++i) {
            const uint32_t s0 = n_quad * 4u + i;
            pool.single_plans[i] = build_cp4_moe_k(cap, 1u, w13_tmpl, w2_tmpl,
                                                   pool.e_sel_hbm.addr() + uint64_t(s0) * 256ull,
                                                   pool.tok_idx_hbm.addr() + uint64_t(s0) * cap * 4ull,
                                                   pool.tok_w_hbm.addr() + uint64_t(s0) * cap * 4ull);
        }
    };

    {
        auto& sp = cp4->moe_512_same2;
        sp.n_pairs = kCp4Moe512Same2Pool;
        sp.e_sel_hbm = alloc(uint64_t(sp.n_pairs) * 256ull);
        sp.tok_idx_hbm = alloc(uint64_t(sp.n_pairs) * 2ull * 512ull * 4ull);
        sp.tok_w_hbm = alloc(uint64_t(sp.n_pairs) * 2ull * 512ull * 4ull);
        sp.pair_plans.resize(sp.n_pairs);
        for (uint32_t pi = 0; pi < sp.n_pairs; ++pi) {
            const uint64_t ea = sp.e_sel_hbm.addr() + uint64_t(pi) * 256ull;
            const uint64_t i0 = sp.tok_idx_hbm.addr() + uint64_t(pi) * 2ull * 512ull * 4ull;
            const uint64_t w0 = sp.tok_w_hbm.addr() + uint64_t(pi) * 2ull * 512ull * 4ull;
            sp.pair_plans[pi] = build_cp4_moe_same2(ea, i0, w0, i0 + 512ull * 4ull, w0 + 512ull * 4ull);
        }
    }
    if (pf.has_moe_cap32) init_moe_tier(cp4->moe_32, 32u, kCp4Moe32QuadPool, kCp4MoeSinglePool, pf.moe_w13_32, pf.moe_w2_32);
    if (pf.has_moe_cap64) init_moe_tier(cp4->moe_64, 64u, kCp4Moe64QuadPool, kCp4MoeSinglePool, pf.moe_w13_64, pf.moe_w2_64);
    init_moe_tier(cp4->moe_128, 128u, kCp4Moe128QuadPool, kCp4MoeSinglePool, pf.moe_w13_128, pf.moe_w2_128);
    init_moe_tier(cp4->moe_256, 256u, kCp4Moe256QuadPool, kCp4MoeSinglePool, pf.moe_w13_256, pf.moe_w2_256);
    if (cp4->has_moe_cap384) {
        init_moe_tier(cp4->moe_384, 384u, kCp4Moe384QuadPool, kCp4MoeSinglePool, cp4->moe_w13_384, cp4->moe_w2_384);
    }
    init_moe_tier(cp4->moe_512, 512u, kCp4Moe512QuadPool, kCp4MoeSinglePool, cp4->moe_w13_512, cp4->moe_w2_512);
    // Pre-reserve 32 MiB pinned async patch staging buffer once on the main thread so background CPU
    // MoE ECB shadow patching never makes Synapse API calls!
    rt_->reserve_async_patch_stage(32u << 20);

    // 11. plan_moe_zero[0..7] (Mode 10) & plan_moe_finalize[0..7] (Mode 6) for 4*(ns+1)*512 global rows
    for (uint32_t ns_idx = 0; ns_idx < kMaxSlices; ++ns_idx) {
        const uint32_t R_glob = 4u * (ns_idx + 1u) * R;
        {
            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(cp4->moe_acc_f32_all_hbm.addr(), DType::F32, Dsv41Dims::H, R_glob),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const std::array<uint32_t, 2> srfs = {10u /*pf_f32_zero*/, dk::f32_bits(0.0f)};
            p->add_tpc(pfm_isa, t, srfs, R_glob, active_tpc_pf(R_glob), -1, 0, -1, 0xf, {}, {}, 0);
            p->prepare();
            cp4->plan_moe_zero[ns_idx] = std::move(p);
        }
        {
            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(cp4->moe_acc_f32_all_hbm.addr(), DType::F32, Dsv41Dims::H, R_glob),
                pf_t2(cp4->moe_send_bf16_all_hbm.addr(), DType::BF16, Dsv41Dims::H, R_glob),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const std::array<uint32_t, 2> srfs = {6u | (2u << 8) /*zero-shuffle ilv f32_to_bf16*/, dk::f32_bits(0.0f)};
            p->add_tpc(pfm_isa, t, srfs, R_glob, active_tpc_pf(R_glob), -1, 0, -1, 0xf, {}, {}, 0);
            p->prepare();
            cp4->plan_moe_finalize[ns_idx] = std::move(p);
        }
    }

    // 12. plan_add_se_post_ffn[0..7]: direct_bf16_add(se_out, comm_recv -> comm_send) -> hc_post_res(ffn)!
    for (uint32_t sl = 0; sl < kMaxSlices; ++sl) {
        const uint64_t se_sl = cp4->se_out_bf16_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 2ull;
        const uint64_t rt_sl = pf.comm_recv_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 2ull;
        const uint64_t sum_sl = pf.comm_send_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 2ull;
        const uint64_t x_res_sl = pf.x_res_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull;
        const uint64_t ffn_post_sl = pf.ffn_hc_post_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t ffn_comb_sl =
            pf.ffn_hc_comb_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull;

        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        const int s_add = sb.alloc();
        {
            const std::array<DirectTpcTensor, 3> t = {
                pf_t2(se_sl, DType::BF16, Dsv41Dims::H, R),
                pf_t2(rt_sl, DType::BF16, Dsv41Dims::H, R),
                pf_t2(sum_sl, DType::BF16, Dsv41Dims::H, R),
            };
            p->add_tpc(add_isa, t, {}, R, active_tpc_pf(R), -1, 0, s_add, 0xf, {}, {}, 0);
            sb.add(s_add, active_tpc_pf(R));
        }

        {
            const std::array<DirectTpcTensor, 7> t = {
                pf_t2(sum_sl, DType::BF16, Dsv41Dims::H, R),
                pf_t2(pf.pre_mix_hbm.addr(), DType::F32, 1u, R),
                pf_t1(lw0.w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(ffn_post_sl, DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t3(ffn_comb_sl, DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            };
            const dk::hc_post_res::Srfs srfs{0u, 1u};
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p, kernels_->get(dk::hc_post_res::kSpec), dk::hc_post_res::kSpec,
                            t, sw, dk::hc_post_res::grid(R, 1u), s_add, sb.get(s_add), -1);
        }

        p->prepare();
        cp4->plan_add_se_post_ffn[sl] = std::move(p);
    }

    cp4_rt_ = std::move(cp4);
    const double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
    if (rank_ == 0) {
        std::printf(
            "[dsv41_cp4] READY %s | cp4_weights=%.2f GiB | min_len=%u | cap512=ON | dense8=%s | gkv_f8=%s(sram<=%u) | k6_wave=%s | host_ecb=%s | init=%.2fs\n",
            cp4_rt_->sram.report().c_str(),
            double(weights_bytes) / double(1ull << 30),
            cp4_min_len_,
            cp4_rt_->has_mla_dense_all8 ? "ON" : "OFF",
            cp4_rt_->has_gather_f8_pure ? "ON" : "OFF",
            cp4_rt_->sram_kv_f8_cap,
            cp4_rt_->has_k6_wave_all8 ? "ON" : "OFF",
            cp4_host_ecb ? "ON" : "OFF",
            init_s);
        std::fflush(stdout);
    }
}

// =============================================================================
// run_prefill_cp4_round() — 4 * Tp Global Tokens in Parallel Across All 4 Cards!
// =============================================================================

void Dsv41FullEngine::run_prefill_cp4_round(int32_t slot_id,
                                            const int32_t* token_ids,
                                            uint32_t tp_per_rank,
                                            uint32_t start_pos,
                                            bool compute_logits,
                                            bool seed_mtp,
                                            const SamplingOptions& opt,
                                            int32_t& out_last_token,
                                            uint32_t n_real_tokens) {
    if (!cp4_rt_ || !prefill_rt_ || !hccl_ || tp_per_rank == 0u ||
        tp_per_rank > Cp4SramLayout::kMaxTpPerRank || (tp_per_rank % Cp4SramLayout::kSliceR) != 0u ||
        (start_pos % 2u) != 0u) {
        throw std::invalid_argument("run_prefill_cp4_round: invalid CP4 geometry");
    }

    const auto t_total0 = std::chrono::steady_clock::now();
    auto add_ms = [](double& dst, const std::chrono::steady_clock::time_point& ts) {
        dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
    };

    PrefillMacroRuntime& pf = *prefill_rt_;
    Cp4PrefillRuntime& cp4 = *cp4_rt_;
    constexpr uint32_t R = Cp4SramLayout::kSliceR;                  // 512
    constexpr uint32_t kWinRing = Dsv41Topology::kWindowRingDepth;  // 176
    const uint32_t n_slices = tp_per_rank / R;                      // 1..8
    const uint32_t last_sl = n_slices - 1u;
    const uint32_t round_tokens = 4u * tp_per_rank;                 // 2048..16384
    const uint32_t n_real = (n_real_tokens == 0u || n_real_tokens >= round_tokens) ? round_tokens : n_real_tokens;
    const bool is_padded = (n_real < round_tokens);
    const uint32_t real_end_pos = start_pos + n_real;
    const int owner_rank = is_padded ? static_cast<int>((n_real - 1u) / tp_per_rank) : 3;
    const uint32_t owner_local = is_padded ? ((n_real - 1u) % tp_per_rank) : (tp_per_rank - 1u);
    const uint32_t owner_sl = is_padded ? (owner_local / R) : last_sl;
    const uint32_t owner_sl_real = is_padded ? ((owner_local % R) + 1u) : R;
    if (is_padded && (n_real < kWinRing || (owner_local + 1u) < kWinRing)) {
        throw std::invalid_argument("run_prefill_cp4_round: invalid padded n_real_tokens=" + std::to_string(n_real));
    }
    const bool cross_slice_tail = is_padded && (owner_sl_real < kWinRing);
    const uint32_t need_prev_tail = cross_slice_tail ? (kWinRing - owner_sl_real) : 0u;
    const uint32_t my_start = start_pos + rank_ * tp_per_rank;

    double t_meta = 0, t_emb = 0, t_eng = 0, t_seam = 0, t_attn = 0, t_ffn_p = 0, t_moe_hc = 0, t_moe_hw = 0, t_post = 0;
    double t_a_pre = 0, t_a_k6 = 0, t_a_k6_sc = 0, t_a_k6_em = 0, t_a_dense = 0, t_a_sel = 0, t_a_sel_g = 0, t_a_sel_c = 0, t_a_post = 0;
    double t_m_dl = 0, t_m_pat = 0, t_m_ex = 0, t_hc_ag = 0, t_hc_rs = 0;
    const bool prof2 = (cp4.prof_level >= 2);

    // 1. Update Engram compressed token history with ALL n_real tokens on ALL ranks, then immediately launch
    //    async background Engram host prefetch (L1 overlaps L0; L14 overlaps L1..L13 -> ~0 ms gather stall!)
    const auto t_m0 = std::chrono::steady_clock::now();
    const bool eng_has_hasher = engram_hasher_.initialized();
    if (eng_has_hasher) {
        auto& hist = slots_[static_cast<size_t>(slot_id)].engram_history;
        const size_t need_len = static_cast<size_t>(real_end_pos);
        if (hist.size() < need_len) hist.resize(need_len, EngramDims::kDeadToken);
        for (uint32_t i = 0; i < n_real; ++i) {
            hist[static_cast<size_t>(start_pos + i)] = engram_hasher_.compress_token(token_ids[i]);
        }
    }

    constexpr size_t kEngSliceBytes = size_t(R) * EngramDims::kHashCols * EngramDims::kPackedRowBytes;
    std::mutex eng_mu;
    std::condition_variable eng_cv;
    std::array<bool, 2> eng_ready = {!eng_has_hasher, !eng_has_hasher};
    std::thread eng_prefetch_thr;
    struct EngJoinGuard {
        std::thread& t;
        ~EngJoinGuard() {
            if (t.joinable()) t.join();
        }
    } eng_join_guard{eng_prefetch_thr};
    if (eng_has_hasher) {
        const auto& hist_ref = slots_[static_cast<size_t>(slot_id)].engram_history;
        eng_prefetch_thr = std::thread([this, &cp4, &hist_ref, &eng_mu, &eng_cv, &eng_ready, my_start, tp_per_rank, real_end_pos]() {
            std::vector<int64_t> all_row_ids(size_t(tp_per_rank) * EngramDims::kHashCols, -1);
            std::array<int64_t, EngramDims::kHashCols> h24{};
            for (uint32_t hidx = 0u; hidx < 2u; ++hidx) {
                for (uint32_t i = 0; i < tp_per_rank; ++i) {
                    if (my_start + i >= real_end_pos) continue;
                    engram_hasher_.hash_position(hidx, hist_ref, static_cast<int32_t>(my_start + i), h24);
                    std::memcpy(all_row_ids.data() + size_t(i) * EngramDims::kHashCols, h24.data(),
                                h24.size() * sizeof(int64_t));
                }
                engram_store_.gather_packed(hidx, all_row_ids, cp4.eng_host_buf[hidx].data());
                {
                    std::lock_guard<std::mutex> lk(eng_mu);
                    eng_ready[hidx] = true;
                }
                eng_cv.notify_all();
            }
        });
    }

    // 2. Build & Upload THIS rank's local metadata for `tp_per_rank` tokens ONCE before Layer 0!
    std::vector<int32_t> tok_ids(tp_per_rank, 0);
    std::vector<int32_t> rope_pos(tp_per_rank, 0);
    std::vector<int32_t> comp_pos(tp_per_rank, -1);
    std::vector<int32_t> win_lin_slots(2u * tp_per_rank, -1);
    std::vector<int32_t> comp_gpos_r2(tp_per_rank, 0);
    std::vector<uint16_t> win_mask(size_t(tp_per_rank) * Dsv41Topology::kWindowBufCap, kPfBf16NegInf);
    std::vector<uint16_t> comp_mask_r2(size_t(tp_per_rank) * Dsv41Topology::kCompTileW, kPfBf16NegInf);
    std::vector<uint16_t> comp_mask_r1(size_t(tp_per_rank) * Dsv41Topology::kCompTileW, kPfBf16NegInf);

    // Rank 0 sl=0 gather indices from prior backbone_win_slot ring (when start_pos > 0)
    std::vector<int32_t> win_g_src(256u, -1), win_g_dst(256u, -1);
    if (rank_ == 0u && start_pos > 0u) {
        const uint32_t n_prev = std::min<uint32_t>(start_pos, Dsv41Topology::kSlidingWindow);
        for (uint32_t k = 0; k < n_prev; ++k) {
            const uint32_t p = start_pos - n_prev + k;
            win_g_src[k] = static_cast<int32_t>(p % kWinRing);
            win_g_dst[k] = static_cast<int32_t>(Dsv41Topology::kSlidingWindow - n_prev + k);
        }
    }

    // Final ring-store indices (all ranks scatter owner_rank's final 176 real rows -> backbone_win_slot ring!)
    std::vector<int32_t> win_ring_src(256u, -1), win_ring_dst(256u, -1);
    const uint32_t ring_base_p = real_end_pos - kWinRing;
    for (uint32_t k = 0; k < kWinRing; ++k) {
        win_ring_src[k] = static_cast<int32_t>(k);
        win_ring_dst[k] = static_cast<int32_t>((ring_base_p + k) % kWinRing);
    }

    for (uint32_t sl = 0; sl < n_slices; ++sl) {
        const uint32_t sl_tok_beg = sl * R;
        const uint32_t g_off_sl = rank_ * tp_per_rank + sl_tok_beg;
        const uint32_t slice_start = my_start + sl_tok_beg;
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t idx = sl_tok_beg + r;
            const uint32_t g_idx = g_off_sl + r;
            uint16_t* wm = win_mask.data() + size_t(idx) * Dsv41Topology::kWindowBufCap;
            if (g_idx >= n_real) {
                wm[0] = kPfBf16Zero;
                continue;
            }
            const int32_t pos = static_cast<int32_t>(slice_start + r);
            const uint32_t qt = r / Cp4SramLayout::kQTile;
            const uint32_t dr = r - qt * Cp4SramLayout::kQTile;

            tok_ids[idx] = token_ids[g_idx];
            rope_pos[idx] = pos;
            comp_pos[idx] = pos;
            win_lin_slots[2u * idx + 0u] = static_cast<int32_t>(Dsv41Topology::kSlidingWindow + r);
            win_lin_slots[2u * idx + 1u] = 0;
            comp_gpos_r2[idx] = std::max<int32_t>(0, pos - 1);

            const int32_t base_k = static_cast<int32_t>(slice_start) - 128 + static_cast<int32_t>(qt * 64u);
            for (uint32_t c = dr + 1u; c <= dr + Dsv41Topology::kSlidingWindow; ++c) {
                if (base_k + static_cast<int32_t>(c) >= 0) wm[c] = kPfBf16Zero;
            }

            uint16_t* cm2 = comp_mask_r2.data() + size_t(idx) * Dsv41Topology::kCompTileW;
            const uint32_t vis2 = std::min<uint32_t>(static_cast<uint32_t>(pos + 1) / 2u, Dsv41Topology::kCompTileW);
            for (uint32_t c = 0; c < vis2; ++c) cm2[c] = kPfBf16Zero;

            uint16_t* cm1 = comp_mask_r1.data() + size_t(idx) * Dsv41Topology::kCompTileW;
            const uint32_t vis1 = std::min<uint32_t>(static_cast<uint32_t>(pos + 1), Dsv41Topology::kCompTileW);
            for (uint32_t c = 0; c < vis1; ++c) cm1[c] = kPfBf16Zero;
        }
    }

    const std::array<DirectRuntime::UploadSpan, 12> init_ups = {{
        {tok_ids.data(), pf.tok_ids_hbm.addr(), tok_ids.size() * sizeof(int32_t)},
        {rope_pos.data(), pf.rope_pos_hbm.addr(), rope_pos.size() * sizeof(int32_t)},
        {comp_pos.data(), pf.comp_pos_hbm.addr(), comp_pos.size() * sizeof(int32_t)},
        {win_lin_slots.data(), pf.win_lin_slots_hbm.addr(), win_lin_slots.size() * sizeof(int32_t)},
        {comp_gpos_r2.data(), pf.comp_gpos_r2_hbm.addr(), comp_gpos_r2.size() * sizeof(int32_t)},
        {win_mask.data(), pf.win_mask_hbm.addr(), win_mask.size() * sizeof(uint16_t)},
        {comp_mask_r2.data(), pf.comp_mask_r2_hbm.addr(), comp_mask_r2.size() * sizeof(uint16_t)},
        {comp_mask_r1.data(), pf.comp_mask_r1_hbm.addr(), comp_mask_r1.size() * sizeof(uint16_t)},
        {win_g_src.data(), pf.win_g_src_idx_hbm.addr(), win_g_src.size() * sizeof(int32_t)},
        {win_g_dst.data(), pf.win_g_dst_idx_hbm.addr(), win_g_dst.size() * sizeof(int32_t)},
        {win_ring_src.data(), cp4.win_ring_src_hbm.addr(), win_ring_src.size() * sizeof(int32_t)},
        {win_ring_dst.data(), cp4.win_ring_dst_hbm.addr(), win_ring_dst.size() * sizeof(int32_t)},
    }};
    rt_->upload_batch_sync(init_ups);
    add_ms(t_meta, t_m0);

    auto sl_x_res = [&](uint32_t sl) {
        return pf.x_res_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull;
    };
    auto sl_hc4 = [&](const DeviceMem& m, uint32_t sl) {
        return m.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
    };
    auto sl_hc16 = [&](const DeviceMem& m, uint32_t sl) {
        return m.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull;
    };
    auto sl_comm_send = [&](uint32_t sl) { return pf.comm_send_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 2ull; };

    // 3. Embedding for THIS rank's `tp_per_rank` tokens in ONE run_chain!
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::array<DirectPlan*, kMaxSlices> emb_chain{};
        for (uint32_t sl = 0; sl < n_slices; ++sl) emb_chain[sl] = pf.plan_embed[sl].get();
        (void)rt_->run_chain(std::span<DirectPlan* const>(emb_chain.data(), n_slices));
        add_ms(t_emb, t0);
    }

    // Reusable host MoE scheduling scratch (sized for up to 16,384 global tokens!)
    std::vector<int32_t> host_topk_idx(size_t(round_tokens) * Dsv41Dims::TOPK);
    std::vector<float> host_topk_w(size_t(round_tokens) * Dsv41Dims::TOPK);
    std::array<std::vector<uint32_t>, Dsv41Dims::N_LOCAL_EXPERTS> exp_toks;
    std::array<std::vector<float>, Dsv41Dims::N_LOCAL_EXPERTS> exp_wts;
    struct Cp4MoeJob {
        int32_t e_local = 0;
        uint32_t base_off = 0;
        uint32_t count = 0;
    };
    struct Cp4MoeSame2Job {
        int32_t e_local = 0;
        uint32_t base_off = 0;
        uint32_t take1 = 0;
    };
    std::vector<Cp4MoeSame2Job> pairs_512;
    std::vector<Cp4MoeJob> tiles_32, tiles_64, tiles_128, tiles_256, tiles_384, tiles_512;
    pairs_512.reserve(32);
    tiles_32.reserve(64);
    tiles_64.reserve(64);
    tiles_128.reserve(64);
    tiles_256.reserve(64);
    tiles_384.reserve(64);
    tiles_512.reserve(96);
    struct HostTierBuf {
        std::vector<int32_t> e;
        std::vector<int32_t> idx;
        std::vector<float> wt;
        void init(uint32_t slots, uint32_t cap) {
            e.assign(size_t(slots) * 64u, -1);
            idx.assign(size_t(slots) * cap, -1);
            wt.assign(size_t(slots) * cap, 0.0f);
        }
    };
    HostTierBuf h_same2, h_32, h_64, h_128, h_256, h_384, h_512;
    h_same2.init(cp4.moe_512_same2.n_pairs, 1024u);
    if (pf.has_moe_cap32) h_32.init(cp4.moe_32.total_slots, 32u);
    if (pf.has_moe_cap64) h_64.init(cp4.moe_64.total_slots, 64u);
    h_128.init(cp4.moe_128.total_slots, 128u);
    h_256.init(cp4.moe_256.total_slots, 256u);
    if (cp4.has_moe_cap384) h_384.init(cp4.moe_384.total_slots, 384u);
    h_512.init(cp4.moe_512.total_slots, 512u);

    const uint32_t n_layers = static_cast<uint32_t>(resident_.weights.layers.size());
    const bool owner_cross_wt = cross_slice_tail && (static_cast<int>(rank_) == owner_rank);
    const uint32_t wt_tail_end = (is_padded && static_cast<int>(rank_) == owner_rank && !cross_slice_tail) ? owner_sl_real : R;
    const uint64_t win_tail_send_addr = owner_cross_wt
        ? cp4.win_pad_tail_hbm.addr()
        : (pf.win_lin_kv_hbm.addr() +
           uint64_t(Dsv41Topology::kSlidingWindow + wt_tail_end - kWinRing) * Dsv41Dims::KV_DIM * 2ull);

    // Persistent background CPU worker thread for pure-CPU MoE ECB shadow patching + memcpy staging!
    // Woken at the VERY TOP of Layer `li` (concurrent with seam + attn64 sl=0 -> 0.00 ms CPU stall!),
    // followed by main-thread `submit_staged_patches_async()` at `sl == 1` (PCIe DMA finishes 10+ ms
    // BEFORE ffn_prep starts -> ZERO DMA contention & ZERO multi-thread Synapse API calls!).
    std::vector<DirectPlan*> all_moe_plans;
    all_moe_plans.reserve(64);
    for (auto& pl : cp4.moe_512_same2.pair_plans) all_moe_plans.push_back(pl.get());
    auto collect_tier = [&](Cp4PrefillRuntime::Cp4MoeTierPool& pool) {
        for (auto& pl : pool.quad_plans) all_moe_plans.push_back(pl.get());
        for (auto& pl : pool.single_plans) all_moe_plans.push_back(pl.get());
    };
    collect_tier(cp4.moe_32);
    collect_tier(cp4.moe_64);
    collect_tier(cp4.moe_128);
    collect_tier(cp4.moe_256);
    if (cp4.has_moe_cap384) collect_tier(cp4.moe_384);
    collect_tier(cp4.moe_512);
    std::vector<DirectPlan*> all_bg_plans = all_moe_plans;
    for (uint32_t sl = 0; sl < n_slices; ++sl) {
        all_bg_plans.push_back(cp4.plan_ffn_route[sl].get());
        all_bg_plans.push_back(cp4.plan_shared_exp[sl].get());
    }

    std::mutex mp_mu;
    std::condition_variable mp_cv;
    uint32_t mp_req_layer = UINT32_MAX;
    bool mp_done = true;
    bool mp_stop = false;
    std::thread moe_patch_thr([this, &cp4, &pf, n_slices, &all_moe_plans, &all_bg_plans,
                               &mp_mu, &mp_cv, &mp_req_layer, &mp_done, &mp_stop]() {
        for (;;) {
            uint32_t li = UINT32_MAX;
            {
                std::unique_lock<std::mutex> lk(mp_mu);
                mp_cv.wait(lk, [&]() { return mp_stop || !mp_done; });
                if (mp_stop) return;
                li = mp_req_layer;
            }
            const auto& lw_bg = resident_.weights.layers.at(li);
            const auto& cw_bg = cp4.layer_w.at(li);
            for (DirectPlan* pl : all_moe_plans) {
                pl->patch_addr(PTAG_FP4_PK13, lw_bg.fp4.pk13.addr);
                pl->patch_addr(PTAG_FP4_ST13, lw_bg.fp4.st13.addr);
                pl->patch_addr(PTAG_FP4_RS13, lw_bg.fp4.rs13.addr);
                pl->patch_addr(PTAG_FP4_PK2, lw_bg.fp4.pk2.addr);
                pl->patch_addr(PTAG_FP4_ST2, lw_bg.fp4.st2.addr);
                pl->patch_addr(PTAG_FP4_RS2, lw_bg.fp4.rs2.addr);
            }
            for (uint32_t sl = 0; sl < n_slices; ++sl) {
                DirectPlan& p_fr = *cp4.plan_ffn_route[sl];
                if (pf.has_hc_proj_mme) {
                    p_fr.patch_addr(PTAG_HC_FFN_FN_BF16, pf.hc_ffn_fn_bf16_addr(li));
                } else {
                    p_fr.patch_addr(PTAG_HC_FFN_FN, lw_bg.hc_ffn_fn.addr);
                }
                p_fr.patch_addr(PTAG_HC_FFN_SCALE, lw_bg.hc_ffn_scale.addr);
                p_fr.patch_addr(PTAG_HC_FFN_BASE, lw_bg.hc_ffn_base.addr);
                p_fr.patch_addr(PTAG_FFN_NORM, lw_bg.ffn_norm.addr);
                p_fr.patch_addr(PTAG_GATE_W, lw_bg.gate_weight.addr);
                p_fr.patch_addr(PTAG_GATE_BIAS, lw_bg.gate_bias.addr);
                DirectPlan& p_se = *cp4.plan_shared_exp[sl];
                for (uint32_t sh = 0; sh < 4u; ++sh) {
                    p_se.patch_addr(PTAG_CP4_SE13_W0 + static_cast<int>(sh), cw_bg.se_w13_w[sh]);
                    p_se.patch_addr(PTAG_CP4_SE13_S0 + static_cast<int>(sh), cw_bg.se_w13_s[sh]);
                    p_se.patch_addr(PTAG_CP4_SE2_W0 + static_cast<int>(sh), cw_bg.se_w2_w[sh]);
                    p_se.patch_addr(PTAG_CP4_SE2_S0 + static_cast<int>(sh), cw_bg.se_w2_s[sh]);
                }
            }
            rt_->stage_patches_async(all_bg_plans);
            {
                std::lock_guard<std::mutex> lk(mp_mu);
                mp_done = true;
            }
            mp_cv.notify_one();
        }
    });
    struct MoePatchJoinGuard {
        std::mutex& mu;
        std::condition_variable& cv;
        bool& stop;
        std::thread& t;
        ~MoePatchJoinGuard() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            if (t.joinable()) t.join();
        }
    } mp_join_guard{mp_mu, mp_cv, mp_stop, moe_patch_thr};

    // 4. Full 40-Layer CP4 Backbone!
    int comp_kv_f8_pool = -1;
    uint32_t comp_kv_f8_rows = 0u;
    for (uint32_t li = 0; li < n_layers; ++li) {
        // Trigger background CPU MoE ECB shadow staging for Layer `li` immediately!
        {
            std::lock_guard<std::mutex> lk(mp_mu);
            mp_req_layer = li;
            mp_done = false;
        }
        mp_cv.notify_one();
        bool moe_dma_submitted = false;
        auto ensure_moe_dma_submitted = [&]() {
            if (moe_dma_submitted) return;
            const auto t_p0 = std::chrono::steady_clock::now();
            {
                std::unique_lock<std::mutex> lk(mp_mu);
                mp_cv.wait(lk, [&]() { return mp_done; });
            }
            rt_->submit_staged_patches_async();
            moe_dma_submitted = true;
            add_ms(t_m_pat, t_p0);
        };
        const auto& lw = resident_.weights.layers.at(li);
        const auto& cw = cp4.layer_w.at(li);
        const uint32_t ratio = Dsv41Topology::compress_ratio(li);
        const bool has_comp = (ratio > 0u);
        const bool is_kv_src = Dsv41Topology::is_kv_source(li);
        const bool is_idx_src = Dsv41Topology::is_index_source(li);
        const int pool = Dsv41Topology::kv_pool_index(li);
        const uint64_t cos_addr = has_comp ? rope_yarn_cos_hbm_.addr() : rope_base_cos_hbm_.addr();
        const uint64_t sin_addr = has_comp ? rope_yarn_sin_hbm_.addr() : rope_base_sin_hbm_.addr();

        // 4a. Optional Engram (L1, L14) — consumes async-prefetched `cp4.eng_host_buf[hidx]`!
        if (Dsv41Topology::is_engram_layer(li)) {
            const auto t0 = std::chrono::steady_clock::now();
            const uint32_t hidx = Dsv41Topology::engram_hash_idx(li);
            if (eng_has_hasher) {
                std::unique_lock<std::mutex> lk(eng_mu);
                eng_cv.wait(lk, [&]() { return eng_ready[hidx]; });
            }
            const auto& mask_vec = eng_has_hasher ? cp4.eng_tok_mask_ones : cp4.eng_tok_mask_zeros;
            std::vector<int32_t> pad_eng_mask;
            for (uint32_t sl = 0; sl < n_slices; ++sl) {
                const uint8_t* src_ptr = cp4.eng_host_buf[hidx].data() + size_t(sl) * kEngSliceBytes;
                const uint32_t sl_g_beg = rank_ * tp_per_rank + sl * R;
                const int32_t* m_ptr = mask_vec.data();
                bool upload_mask = (sl == 0u);
                if (is_padded && eng_has_hasher) {
                    pad_eng_mask.assign(R, 0);
                    for (uint32_t r = 0; r < R && sl_g_beg + r < n_real; ++r) pad_eng_mask[r] = 1;
                    m_ptr = pad_eng_mask.data();
                    upload_mask = true;
                }
                if (upload_mask) {
                    const std::array<DirectRuntime::UploadSpan, 2> ups = {{
                        {src_ptr, pf.engram_packed_hbm.addr(), kEngSliceBytes},
                        {m_ptr, pf.engram_tok_mask_hbm.addr(), size_t(R) * sizeof(int32_t)},
                    }};
                    rt_->upload_batch_sync(ups);
                } else {
                    rt_->upload_sync(src_ptr, pf.engram_packed_hbm.addr(), kEngSliceBytes);
                }
                pf.plan_engram[hidx]->patch_addr(PTAG_X_RES, sl_x_res(sl));
                (void)pf.plan_engram[hidx]->run();
            }
            add_ms(profile_.prefill_engram_ms, t0);
            add_ms(t_eng, t0);
        }

        // 4b. Pre-Attention Seam Exchange:
        //     - KV-source layers (L2/L8/L14/L20): compute compressed KV + idx_k across all slices + win_tail -> AllGather!
        //     - Other 36 layers: compute tiny win_tail on last slice -> 176 KiB AllGather!
        {
            const auto t0 = std::chrono::steady_clock::now();
            if (is_kv_src && pool >= 0) {
                DirectPlan& p_kv = (ratio == 2u) ? *cp4.plan_kv_src_r2 : *cp4.plan_kv_src_r1;
                p_kv.patch_addr(PTAG_ATTN_NORM, lw.attn_norm.addr);
                p_kv.patch_addr(PTAG_COMP_WKV, lw.comp_wkv.addr);
                if (ratio == 2u) {
                    p_kv.patch_addr(PTAG_COMP_WGATE, lw.comp_wgate.addr);
                    p_kv.patch_addr(TAG_COMP_KV_STATE, comp_kv_state_slot_addr(static_cast<uint32_t>(pool), slot_id));
                    p_kv.patch_addr(TAG_COMP_SC_STATE, comp_score_state_slot_addr(static_cast<uint32_t>(pool), slot_id));
                }
                p_kv.patch_addr(PTAG_COMP_NORM, lw.comp_norm.addr);
                p_kv.patch_addr(PTAG_IDX_WK, lw.idx_wk.addr);
                p_kv.patch_addr(PTAG_IDX_K_NORM, lw.idx_k_norm.addr);

                for (uint32_t sl = 0; sl < n_slices; ++sl) {
                    p_kv.patch_addr(PTAG_X_RES, sl_x_res(sl));
                    p_kv.patch_addr(PTAG_PRE_MIX, sl_hc4(pf.pre_mix_hbm, sl));
                    if (ratio == 2u) {
                        p_kv.patch_addr(PTAG_COMP_POS, pf.comp_pos_hbm.addr() + uint64_t(sl) * R * 4ull);
                        p_kv.patch_addr(PTAG_COMP_GPOS_R2, pf.comp_gpos_r2_hbm.addr() + uint64_t(sl) * R * 4ull);
                        p_kv.patch_addr(PTAG_COMP_SLOTS, cp4.comp_slots_r2_hbm.addr() + uint64_t(sl) * R * 2ull * 4ull);
                    } else {
                        p_kv.patch_addr(PTAG_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(sl) * R * 4ull);
                        p_kv.patch_addr(PTAG_COMP_SLOTS, cp4.comp_slots_r1_hbm.addr() + uint64_t(sl) * R * 2ull * 4ull);
                    }
                    (void)p_kv.run();
                }
            }

            // Compute window KV tail for seam exchange (handles cross-slice padded tail on owner_rank!)
            DirectPlan& p_wt = *cp4.plan_win_tail;
            p_wt.patch_addr(PTAG_ATTN_NORM, lw.attn_norm.addr);
            p_wt.patch_addr(PTAG_QA_KV_W, lw.qa_kv.w.addr);
            p_wt.patch_addr(PTAG_QA_KV_S, lw.qa_kv.s_interleaved.addr);
            p_wt.patch_addr(PTAG_KV_NORM, lw.kv_norm.addr);
            p_wt.patch_addr(PTAG_ROPE_COS, cos_addr);
            p_wt.patch_addr(PTAG_ROPE_SIN, sin_addr);
            if (owner_cross_wt) {
                const uint32_t prev_sl = owner_sl - 1u;
                p_wt.patch_addr(PTAG_X_RES, sl_x_res(prev_sl));
                p_wt.patch_addr(PTAG_PRE_MIX, sl_hc4(pf.pre_mix_hbm, prev_sl));
                p_wt.patch_addr(PTAG_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(prev_sl) * R * 4ull);
                p_wt.patch_addr(PTAG_WIN_LIN_SLOTS, pf.win_lin_slots_hbm.addr() + uint64_t(prev_sl) * R * 2ull * 4ull);
                (void)p_wt.run();
                const uint64_t prev_src =
                    pf.win_lin_kv_hbm.addr() +
                    uint64_t(Dsv41Topology::kSlidingWindow + R - need_prev_tail) * Dsv41Dims::KV_DIM * 2ull;
                rt_->copy_sync(prev_src, cp4.win_pad_tail_hbm.addr(),
                               uint64_t(need_prev_tail) * Dsv41Dims::KV_DIM * 2ull);

                p_wt.patch_addr(PTAG_X_RES, sl_x_res(owner_sl));
                p_wt.patch_addr(PTAG_PRE_MIX, sl_hc4(pf.pre_mix_hbm, owner_sl));
                p_wt.patch_addr(PTAG_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(owner_sl) * R * 4ull);
                p_wt.patch_addr(PTAG_WIN_LIN_SLOTS, pf.win_lin_slots_hbm.addr() + uint64_t(owner_sl) * R * 2ull * 4ull);
                (void)p_wt.run();
                const uint64_t cur_src =
                    pf.win_lin_kv_hbm.addr() + uint64_t(Dsv41Topology::kSlidingWindow) * Dsv41Dims::KV_DIM * 2ull;
                rt_->copy_sync(cur_src,
                               cp4.win_pad_tail_hbm.addr() + uint64_t(need_prev_tail) * Dsv41Dims::KV_DIM * 2ull,
                               uint64_t(owner_sl_real) * Dsv41Dims::KV_DIM * 2ull);
            } else {
                const uint32_t wt_sl = (is_padded && static_cast<int>(rank_) == owner_rank) ? owner_sl : last_sl;
                p_wt.patch_addr(PTAG_X_RES, sl_x_res(wt_sl));
                p_wt.patch_addr(PTAG_PRE_MIX, sl_hc4(pf.pre_mix_hbm, wt_sl));
                p_wt.patch_addr(PTAG_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(wt_sl) * R * 4ull);
                p_wt.patch_addr(PTAG_WIN_LIN_SLOTS, pf.win_lin_slots_hbm.addr() + uint64_t(wt_sl) * R * 2ull * 4ull);
                (void)p_wt.run();
            }

            const auto t_hc = std::chrono::steady_clock::now();
            if (is_kv_src && pool >= 0) {
                const uint32_t pool_u = static_cast<uint32_t>(pool);
                const uint64_t comp_rows_per_rank = tp_per_rank / ratio;
                const uint64_t comp_dst =
                    comp_kv_slot_addr(pool_u, slot_id) + uint64_t(start_pos / ratio) * Dsv41Dims::KV_DIM * 2ull;
                const uint64_t idxk_dst =
                    idx_k_slot_addr(pool_u, slot_id) + uint64_t(start_pos / ratio) * Dsv41Topology::kIdxHeadDim * 2ull;
                hccl_->all_gather_bf16(cp4.comp_send_hbm.addr(), comp_dst, comp_rows_per_rank * Dsv41Dims::KV_DIM, false);
                hccl_->all_gather_bf16(cp4.idxk_send_hbm.addr(), idxk_dst, comp_rows_per_rank * Dsv41Topology::kIdxHeadDim, false);
                hccl_->all_gather_bf16(win_tail_send_addr, cp4.win_recv_hbm.addr(), size_t(kWinRing) * Dsv41Dims::KV_DIM,
                                       /*sync_after=*/(ratio != 2u));
                if (ratio == 2u) {
                    const uint64_t kst = comp_kv_state_slot_addr(pool_u, slot_id);
                    const uint64_t sst = comp_score_state_slot_addr(pool_u, slot_id);
                    const size_t st_cnt = size_t(Dsv41Topology::kCompStateLen) * Dsv41Dims::KV_DIM;
                    hccl_->broadcast_f32(kst, kst, st_cnt, /*root=*/owner_rank, false);
                    hccl_->broadcast_f32(sst, sst, st_cnt, /*root=*/owner_rank, true);
                }
            } else {
                hccl_->all_gather_bf16(win_tail_send_addr, cp4.win_recv_hbm.addr(), size_t(kWinRing) * Dsv41Dims::KV_DIM, true);
            }
            add_ms(profile_.prefill_hccl_ms, t_hc);
            add_ms(t_seam, t0);
        }

        // 4c. 64-Head Attention Across Slices sl = 0 .. n_slices - 1 (ZERO Attention AllReduce!!)
        {
            const auto t0 = std::chrono::steady_clock::now();

            DirectPlan& p_pre = is_idx_src ? *cp4.plan_attn_pre_idx : *cp4.plan_attn_pre_plain;
            if (pf.has_hc_proj_mme) {
                p_pre.patch_addr(PTAG_HC_ATTN_FN_BF16, pf.hc_attn_fn_bf16_addr(li));
            } else {
                p_pre.patch_addr(PTAG_HC_ATTN_FN, lw.hc_attn_fn.addr);
            }
            p_pre.patch_addr(PTAG_HC_ATTN_SCALE, lw.hc_attn_scale.addr);
            p_pre.patch_addr(PTAG_HC_ATTN_BASE, lw.hc_attn_base.addr);
            p_pre.patch_addr(PTAG_ATTN_NORM, lw.attn_norm.addr);
            p_pre.patch_addr(PTAG_QA_KV_W, lw.qa_kv.w.addr);
            p_pre.patch_addr(PTAG_QA_KV_S, lw.qa_kv.s_interleaved.addr);
            p_pre.patch_addr(PTAG_Q_NORM, lw.q_norm.addr);
            for (uint32_t sh = 0; sh < 4u; ++sh) {
                const bool do_idx = is_idx_src && (sh == rank_);
                p_pre.patch_addr(PTAG_CP4_QB_W0 + static_cast<int>(sh), do_idx ? lw.qb.w.addr : cw.qb_w[sh]);
                p_pre.patch_addr(PTAG_CP4_QB_S0 + static_cast<int>(sh),
                                 do_idx ? lw.qb.s_interleaved.addr : cw.qb_s[sh]);
            }
            p_pre.patch_addr(PTAG_KV_NORM, lw.kv_norm.addr);
            p_pre.patch_addr(PTAG_ROPE_COS, cos_addr);
            p_pre.patch_addr(PTAG_ROPE_SIN, sin_addr);
            if (is_idx_src) {
                p_pre.patch_addr(PTAG_IDX_WPROJ, lw.idx_weights_proj.addr);
            }

            DirectPlan& p_post = *cp4.plan_attn_post;
            for (uint32_t sh = 0; sh < 4u; ++sh) {
                p_post.patch_addr(PTAG_CP4_WOA_W00 + static_cast<int>(2u * sh), cw.wo_a_w[sh]);
                p_post.patch_addr(PTAG_CP4_WOA_W00 + static_cast<int>(2u * sh + 1u),
                                  cw.wo_a_w[sh] + uint64_t(Dsv41Dims::O_LORA) * Dsv41Dims::O_GROUP_IN);
                p_post.patch_addr(PTAG_CP4_WOA_S0 + static_cast<int>(sh), cw.wo_a_s[sh]);
                p_post.patch_addr(PTAG_CP4_WOB_W0 + static_cast<int>(sh), cw.wo_b_w[sh]);
                p_post.patch_addr(PTAG_CP4_WOB_S0 + static_cast<int>(sh), cw.wo_b_s[sh]);
            }

            const uint64_t win_slot_addr = backbone_win_slot_addr(li, slot_id);
            if (rank_ == 0u && start_pos > 0u) {
                pf.plan_win_gather->patch_addr(PTAG_WIN_COPY_SRC_KV, win_slot_addr);
                pf.plan_win_gather->patch_addr(PTAG_WIN_COPY_SRC_IDX, pf.win_g_src_idx_hbm.addr());
                pf.plan_win_gather->patch_addr(PTAG_WIN_COPY_DST_IDX, pf.win_g_dst_idx_hbm.addr());
            }
            cp4.plan_win_ring_store->patch_addr(
                PTAG_WIN_COPY_SRC_KV,
                cp4.win_recv_hbm.addr() + uint64_t(owner_rank) * kWinRing * Dsv41Dims::KV_DIM * 2ull);
            cp4.plan_win_ring_store->patch_addr(PTAG_WIN_COPY_DST_KV, win_slot_addr);

            for (uint32_t sl = 0; sl < n_slices; ++sl) {
                // Submit background-staged MoE ECB DMA right before sl=4 (~12+ ms into layer so CPU
                // shadow patching has 0.00 ms wait and PCIe DMA completes well BEFORE ffn_prep!).
                if (sl == 4u) ensure_moe_dma_submitted();
                const uint32_t sl_tok_beg = sl * R;
                const uint32_t slice_start = my_start + sl_tok_beg;
                const uint32_t slice_end = slice_start + R;
                const uint32_t slice_real_end = std::min<uint32_t>(slice_end, real_end_pos);
                const uint32_t clen_end = (has_comp && slice_start < real_end_pos) ? (slice_real_end / ratio) : 0u;
                const bool need_k6 = (has_comp && clen_end > Dsv41Topology::kCompTileW);
                constexpr uint32_t n_qt = R / Cp4SramLayout::kQTile;  // 8

                std::vector<DirectPlan*> pre_chain;
                pre_chain.reserve(48);

                // Populate win_lin_kv[0..127] with exact 128 previous tokens!
                if (sl == 0u) {
                    if (rank_ == 0u) {
                        if (start_pos > 0u) pre_chain.push_back(pf.plan_win_gather.get());
                    } else {
                        pre_chain.push_back(cp4.plan_win_prev_copy.get());
                    }
                } else {
                    pre_chain.push_back(cp4.plan_win_shift.get());
                }

                // Capture owner_rank's owner_sl (and owner_sl-1 when cross_slice_tail) target_h[0..2] for MTP seed!
                const bool cap_this_sl =
                    seed_mtp && static_cast<int>(rank_) == owner_rank && Dsv41Topology::is_target_layer(li) &&
                    (sl == owner_sl || (cross_slice_tail && sl + 1u == owner_sl));
                if (cap_this_sl) {
                    pf.plan_target_capture->patch_addr(PTAG_X_RES, sl_x_res(sl));
                    pf.plan_target_capture->patch_addr(PTAG_TARGET_H0, pf.target_h_hbm[li - 37u].addr());
                    pre_chain.push_back(pf.plan_target_capture.get());
                }

                p_pre.patch_addr(PTAG_X_RES, sl_x_res(sl));
                p_pre.patch_addr(PTAG_PRE_MIX, sl_hc4(pf.pre_mix_hbm, sl));
                p_pre.patch_addr(PTAG_ATTN_HC_PRE, sl_hc4(pf.attn_hc_pre_hbm, sl));
                p_pre.patch_addr(PTAG_ATTN_HC_POST, sl_hc4(pf.attn_hc_post_hbm, sl));
                p_pre.patch_addr(PTAG_ATTN_HC_COMB, sl_hc16(pf.attn_hc_comb_hbm, sl));
                p_pre.patch_addr(PTAG_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(sl) * R * 4ull);
                p_pre.patch_addr(PTAG_WIN_LIN_SLOTS, pf.win_lin_slots_hbm.addr() + uint64_t(sl) * R * 2ull * 4ull);
                pre_chain.push_back(&p_pre);

                p_post.patch_addr(PTAG_COMM_SEND, sl_comm_send(sl));

                if (!need_k6) {
                    const uint64_t comp_slot_a =
                        (has_comp && pool >= 0) ? comp_kv_slot_addr(static_cast<uint32_t>(pool), slot_id) : 0ull;
                    const uint64_t cmask_base =
                        (ratio == 2u) ? pf.comp_mask_r2_hbm.addr() : pf.comp_mask_r1_hbm.addr();

                    if (cp4.has_mla_dense_all8) {
                        DirectPlan& pm = has_comp ? *cp4.plan_mla_comp_all8 : *cp4.plan_mla_win_all8;
                        pm.patch_addr(TAG_SLOT_ATTN_SINK, cw.attn_sink);
                        if (has_comp) pm.patch_addr(TAG_COMP_KV, comp_slot_a);
                        for (uint32_t qt = 0; qt < n_qt; ++qt) {
                            const uint32_t r0 = sl_tok_beg + qt * Cp4SramLayout::kQTile;
                            pm.patch_addr(PTAG_CP4_WIN_MASK_0 + static_cast<int>(qt),
                                          pf.win_mask_hbm.addr() + uint64_t(r0) * Dsv41Topology::kWindowBufCap * 2ull);
                            pm.patch_addr(PTAG_CP4_RPOS_0 + static_cast<int>(qt),
                                          pf.rope_pos_hbm.addr() + uint64_t(r0) * 4ull);
                            if (has_comp) {
                                pm.patch_addr(PTAG_CP4_COMP_MASK_0 + static_cast<int>(qt),
                                              cmask_base + uint64_t(r0) * Dsv41Topology::kCompTileW * 2ull);
                            }
                        }
                        if (!prof2) {
                            pre_chain.push_back(&pm);
                            pre_chain.push_back(&p_post);
                            if (sl == last_sl) pre_chain.push_back(cp4.plan_win_ring_store.get());
                            (void)rt_->run_chain(pre_chain);
                        } else {
                            auto ts = std::chrono::steady_clock::now();
                            (void)rt_->run_chain(pre_chain);
                            add_ms(t_a_pre, ts);

                            ts = std::chrono::steady_clock::now();
                            (void)pm.run();
                            add_ms(t_a_dense, ts);

                            std::vector<DirectPlan*> pc;
                            pc.push_back(&p_post);
                            if (sl == last_sl) pc.push_back(cp4.plan_win_ring_store.get());
                            ts = std::chrono::steady_clock::now();
                            (void)rt_->run_chain(pc);
                            add_ms(t_a_post, ts);
                        }
                    } else {
                        auto& mla_arr = has_comp ? cp4.plan_mla_comp : cp4.plan_mla_win;
                        if (!prof2) {
                            for (uint32_t qt = 0; qt < n_qt; ++qt) {
                                const uint32_t r0 = sl_tok_beg + qt * Cp4SramLayout::kQTile;
                                DirectPlan& pm = *mla_arr[qt];
                                pm.patch_addr(TAG_SLOT_WIN_MASK,
                                              pf.win_mask_hbm.addr() + uint64_t(r0) * Dsv41Topology::kWindowBufCap * 2ull);
                                pm.patch_addr(TAG_SLOT_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(r0) * 4ull);
                                pm.patch_addr(TAG_SLOT_ATTN_SINK, cw.attn_sink);
                                if (!has_comp) {
                                    pm.patch_addr(TAG_SLOT_ROPE_COS, cos_addr);
                                    pm.patch_addr(TAG_SLOT_ROPE_SIN, sin_addr);
                                } else {
                                    pm.patch_addr(TAG_COMP_KV, comp_slot_a);
                                    pm.patch_addr(TAG_SLOT_COMP_MASK,
                                                  cmask_base + uint64_t(r0) * Dsv41Topology::kCompTileW * 2ull);
                                }
                                pre_chain.push_back(&pm);
                            }
                            pre_chain.push_back(&p_post);
                            if (sl == last_sl) pre_chain.push_back(cp4.plan_win_ring_store.get());
                            (void)rt_->run_chain(pre_chain);
                        } else {
                            auto ts = std::chrono::steady_clock::now();
                            (void)rt_->run_chain(pre_chain);
                            add_ms(t_a_pre, ts);

                            std::vector<DirectPlan*> mc;
                            mc.reserve(n_qt);
                            for (uint32_t qt = 0; qt < n_qt; ++qt) {
                                const uint32_t r0 = sl_tok_beg + qt * Cp4SramLayout::kQTile;
                                DirectPlan& pm = *mla_arr[qt];
                                pm.patch_addr(TAG_SLOT_WIN_MASK,
                                              pf.win_mask_hbm.addr() + uint64_t(r0) * Dsv41Topology::kWindowBufCap * 2ull);
                                pm.patch_addr(TAG_SLOT_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(r0) * 4ull);
                                pm.patch_addr(TAG_SLOT_ATTN_SINK, cw.attn_sink);
                                if (!has_comp) {
                                    pm.patch_addr(TAG_SLOT_ROPE_COS, cos_addr);
                                    pm.patch_addr(TAG_SLOT_ROPE_SIN, sin_addr);
                                } else {
                                    pm.patch_addr(TAG_COMP_KV, comp_slot_a);
                                    pm.patch_addr(TAG_SLOT_COMP_MASK,
                                                  cmask_base + uint64_t(r0) * Dsv41Topology::kCompTileW * 2ull);
                                }
                                mc.push_back(&pm);
                            }
                            ts = std::chrono::steady_clock::now();
                            (void)rt_->run_chain(mc);
                            add_ms(t_a_dense, ts);

                            std::vector<DirectPlan*> pc;
                            pc.push_back(&p_post);
                            if (sl == last_sl) pc.push_back(cp4.plan_win_ring_store.get());
                            ts = std::chrono::steady_clock::now();
                            (void)rt_->run_chain(pc);
                            add_ms(t_a_post, ts);
                        }
                    }
                } else {
                    const uint32_t pool_u = static_cast<uint32_t>(pool);
                    const uint32_t n_chunks =
                        is_idx_src ? ((clen_end + Dsv41Topology::kIdxChunkL - 1u) / Dsv41Topology::kIdxChunkL) : 0u;
                    if (is_idx_src && n_chunks > pf.max_idx_chunks) {
                        throw std::runtime_error("run_prefill_cp4_round: clen_end exceeds allocated max_idx_L");
                    }

                    PrefillMacroRuntime::PfIdxEmitTier* emit_tier = nullptr;
                    if (is_idx_src) {
                        for (auto& tier : pf.idx_emit_tiers) {
                            if (tier.max_L >= clen_end) {
                                emit_tier = &tier;
                                break;
                            }
                        }
                        if (!emit_tier) throw std::runtime_error("run_prefill_cp4_round: no emit tier covers clen_end");

                        std::vector<int32_t> ch_vlens(size_t(n_qt) * n_chunks * 64u, 0);
                        std::vector<int32_t> tot_vlens(size_t(n_qt) * 64u, 0);
                        for (uint32_t qt = 0; qt < n_qt; ++qt) {
                            for (uint32_t dr = 0; dr < Cp4SramLayout::kQTile; ++dr) {
                                const uint32_t r = qt * Cp4SramLayout::kQTile + dr;
                                const uint32_t gpos = slice_start + r;
                                const uint32_t cl = (gpos < real_end_pos) ? ((gpos + 1u) / ratio) : 0u;
                                tot_vlens[size_t(qt) * 64u + dr] = static_cast<int32_t>(cl);
                                for (uint32_t ch = 0; ch < n_chunks; ++ch) {
                                    const uint32_t base_c = ch * Dsv41Topology::kIdxChunkL;
                                    const uint32_t cv = (cl > base_c)
                                                            ? std::min<uint32_t>(cl - base_c, Dsv41Topology::kIdxChunkL)
                                                            : 0u;
                                    ch_vlens[(size_t(qt) * n_chunks + ch) * 64u + dr] = static_cast<int32_t>(cv);
                                }
                            }
                        }
                        const std::array<DirectRuntime::UploadSpan, 2> vl_ups = {{
                            {ch_vlens.data(), pf.idx_chunk_vlen_hbm.addr(), ch_vlens.size() * sizeof(int32_t)},
                            {tot_vlens.data(), pf.idx_total_vlen_hbm.addr(), tot_vlens.size() * sizeof(int32_t)},
                        }};
                        rt_->upload_batch_sync(vl_ups);
                    }

                    const uint64_t idx_k_base = is_idx_src ? idx_k_slot_addr(pool_u, slot_id) : 0ull;
                    auto patch_score_pool = [&](DirectPlan& ps, uint32_t qt, uint32_t ch) {
                        ps.patch_addr(PTAG_IDX_Q, pf.idx_q_hbm.addr() + uint64_t(qt) * 64ull * Dsv41Dims::IDX_Q_DIM * 2ull);
                        ps.patch_addr(PTAG_IDX_W, pf.idx_w_hbm.addr() + uint64_t(qt) * 64ull * Dsv41Topology::kIdxHeads * 2ull);
                        ps.patch_addr(TAG_IDX_K_CHUNK,
                                      idx_k_base + uint64_t(ch) * Dsv41Topology::kIdxChunkL *
                                                       Dsv41Topology::kIdxHeadDim * 2ull);
                        ps.patch_addr(TAG_IDX_SCORES_OUT,
                                      pf.idx_scores_hbm.addr() + uint64_t(ch) * Dsv41Topology::kIdxChunkL * 2ull);
                        ps.patch_addr(PTAG_IDX_VLEN,
                                      pf.idx_chunk_vlen_hbm.addr() + (uint64_t(qt) * n_chunks + ch) * 64ull * 4ull);
                    };
                    auto patch_score_n = [&](DirectPlan& pn, uint32_t qt, uint32_t ch0, uint32_t N) {
                        pn.patch_addr(PTAG_IDX_Q, pf.idx_q_hbm.addr() + uint64_t(qt) * 64ull * Dsv41Dims::IDX_Q_DIM * 2ull);
                        pn.patch_addr(PTAG_IDX_W, pf.idx_w_hbm.addr() + uint64_t(qt) * 64ull * Dsv41Topology::kIdxHeads * 2ull);
                        for (uint32_t j = 0; j < N; ++j) {
                            const uint32_t ch = ch0 + j;
                            pn.patch_addr(PTAG_IDX_K_CHUNK_0 + static_cast<int>(j),
                                          idx_k_base + uint64_t(ch) * Dsv41Topology::kIdxChunkL *
                                                           Dsv41Topology::kIdxHeadDim * 2ull);
                            pn.patch_addr(PTAG_IDX_SCORES_OUT_0 + static_cast<int>(j),
                                          pf.idx_scores_hbm.addr() + uint64_t(ch) * Dsv41Topology::kIdxChunkL * 2ull);
                            pn.patch_addr(PTAG_IDX_VLEN_0 + static_cast<int>(j),
                                          pf.idx_chunk_vlen_hbm.addr() + (uint64_t(qt) * n_chunks + ch) * 64ull * 4ull);
                        }
                    };

                    const uint32_t n_hex = n_chunks / 16u;
                    const uint32_t rem_after_hex = n_chunks % 16u;
                    const uint32_t n_quads = rem_after_hex / 4u;
                    const uint32_t rem_ch = rem_after_hex % 4u;
                    const bool use_k6_wave =
                        is_idx_src && cp4.has_k6_wave_all8 && (n_chunks >= 1u) &&
                        (n_chunks <= cp4.max_k6_wave_chunks) && (clen_end <= 32768u);
                    const bool k6_fits_one =
                        (!is_idx_src) || use_k6_wave || (n_chunks == 1u) ||
                        (n_qt * n_hex <= kK6HexPool && n_qt * n_quads <= kK6QuadPool && n_qt * rem_ch <= kK6ScorePool);
                    std::vector<DirectPlan*> sel_chain;
                    sel_chain.reserve(5u);
                    const uint64_t comp_slot_a = comp_kv_slot_addr(pool_u, slot_id);
                    if (is_idx_src) {
                        const uint32_t pool_clen_max = (real_end_pos > 0u) ? (real_end_pos / ratio) : 0u;
                        const bool use_pure_f8 =
                            cp4.has_gather_f8_pure && (pool_clen_max > 0u) && (pool_clen_max <= cp4.comp_kv_f8_cap);
                        if (use_pure_f8) {
                            if (comp_kv_f8_pool != pool || comp_kv_f8_rows < pool_clen_max) {
                                DirectPlan& pq = *cp4.plan_quant_comp_kv_f8;
                                pq.patch_addr(PTAG_CP4_COMP_KV_BF16, comp_slot_a);
                                pq.patch_srf(PTAG_CP4_COMP_NROWS_SRF, pool_clen_max);
                                sel_chain.push_back(&pq);
                                comp_kv_f8_pool = pool;
                                comp_kv_f8_rows = pool_clen_max;
                            }
                            const bool use_sram_g =
                                (cp4.plan_gather_kv_f8_sram != nullptr) && (pool_clen_max <= cp4.sram_kv_f8_cap);
                            DirectPlan& pg = use_sram_g ? *cp4.plan_gather_kv_f8_sram : *cp4.plan_gather_kv_f8_pure;
                            if (use_sram_g) pg.patch_srf(PTAG_CP4_COMP_NROWS_SRF, pool_clen_max);
                            pg.patch_addr(PTAG_IDX_TOPK_IN,
                                          pf.idx_topk_all_hbm.addr() + uint64_t(sl_tok_beg) * Dsv41Topology::kCompTileW * 4ull);
                            pg.patch_addr(PTAG_SEL_KV_F8,
                                          pf.sel_kv_f8_hbm.addr() +
                                              uint64_t(sl_tok_beg) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 1ull);
                            pg.patch_addr(PTAG_SEL_MASK_HBM,
                                          pf.sel_mask_all_hbm.addr() + uint64_t(sl_tok_beg) * Dsv41Topology::kCompTileW * 2ull);
                            sel_chain.push_back(&pg);
                        } else {
                            DirectPlan& pg = *cp4.plan_gather_kv_f8_slice;
                            pg.patch_addr(TAG_IDX_COMP_KV, comp_slot_a);
                            pg.patch_addr(PTAG_IDX_TOPK_IN,
                                          pf.idx_topk_all_hbm.addr() + uint64_t(sl_tok_beg) * Dsv41Topology::kCompTileW * 4ull);
                            pg.patch_addr(PTAG_SEL_KV_F8,
                                          pf.sel_kv_f8_hbm.addr() +
                                              uint64_t(sl_tok_beg) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 1ull);
                            pg.patch_addr(PTAG_SEL_MASK_HBM,
                                          pf.sel_mask_all_hbm.addr() + uint64_t(sl_tok_beg) * Dsv41Topology::kCompTileW * 2ull);
                            sel_chain.push_back(&pg);
                        }
                    }
                    DirectPlan& pm = *cp4.plan_mla_sel_f8_all8;
                    pm.patch_addr(TAG_SLOT_ATTN_SINK, cw.attn_sink);
                    for (uint32_t qt = 0; qt < n_qt; ++qt) {
                        const uint32_t r0 = sl_tok_beg + qt * Cp4SramLayout::kQTile;
                        pm.patch_addr(PTAG_CP4_SEL_KV_0 + static_cast<int>(qt),
                                      pf.sel_kv_f8_hbm.addr() +
                                          uint64_t(r0) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 1ull);
                        pm.patch_addr(PTAG_CP4_SEL_MASK_0 + static_cast<int>(qt),
                                      pf.sel_mask_all_hbm.addr() + uint64_t(r0) * Dsv41Topology::kCompTileW * 2ull);
                        pm.patch_addr(PTAG_CP4_WIN_MASK_0 + static_cast<int>(qt),
                                      pf.win_mask_hbm.addr() + uint64_t(r0) * Dsv41Topology::kWindowBufCap * 2ull);
                        pm.patch_addr(PTAG_CP4_RPOS_0 + static_cast<int>(qt),
                                      pf.rope_pos_hbm.addr() + uint64_t(r0) * 4ull);
                    }
                    sel_chain.push_back(&pm);
                    const size_t n_mla_plans = sel_chain.size();
                    sel_chain.push_back(&p_post);
                    if (sl == last_sl) sel_chain.push_back(cp4.plan_win_ring_store.get());

                    auto push_k6_wave_spans = [&](std::vector<DirectPlan*>& dst) {
                        auto& spans = cp4.plan_k6_wave[n_chunks - 1u];
                        for (auto& sp : spans) {
                            DirectPlan& pw = *sp.plan;
                            for (uint32_t j = 0u; j < n_chunks; ++j) {
                                pw.patch_addr(PTAG_IDX_K_CHUNK_0 + static_cast<int>(j),
                                              idx_k_base + uint64_t(j) * Dsv41Topology::kIdxChunkL *
                                                               Dsv41Topology::kIdxHeadDim * 2ull);
                            }
                            for (uint32_t qt = sp.qt_beg; qt < sp.qt_beg + sp.qt_cnt; ++qt) {
                                pw.patch_addr(PTAG_CP4_K6_TOPK_0 + static_cast<int>(qt),
                                              pf.idx_topk_all_hbm.addr() +
                                                  uint64_t(sl_tok_beg + qt * 64u) * Dsv41Topology::kCompTileW * 4ull);
                            }
                            dst.push_back(&pw);
                        }
                    };

                    if (!prof2 && k6_fits_one) {
                        if (use_k6_wave) {
                            push_k6_wave_spans(pre_chain);
                        } else if (is_idx_src) {
                            uint32_t hex_i = 0u;
                            uint32_t quad_i = 0u;
                            uint32_t pool_i = 0u;
                            for (uint32_t qt = 0; qt < n_qt; ++qt) {
                                DirectPlan& pe = *emit_tier->plans[qt];
                                pe.patch_addr(PTAG_IDX_TOPK_OUT,
                                              pf.idx_topk_all_hbm.addr() +
                                                  uint64_t(sl_tok_beg + qt * 64u) * Dsv41Topology::kCompTileW * 4ull);
                                if (n_chunks == 1u) {
                                    DirectPlan& ps = *pf.plan_idx_score_pf64[qt];
                                    ps.patch_addr(TAG_IDX_K_CHUNK, idx_k_base);
                                    ps.patch_addr(TAG_IDX_SCORES_OUT, pf.idx_scores_hbm.addr());
                                    ps.patch_addr(PTAG_IDX_VLEN, pf.idx_chunk_vlen_hbm.addr() + uint64_t(qt) * 64ull * 4ull);
                                    pre_chain.push_back(&ps);
                                } else {
                                    for (uint32_t h = 0; h < n_hex; ++h) {
                                        DirectPlan& ph = *pf.plan_idx_score_hex[hex_i++];
                                        patch_score_n(ph, qt, h * 16u, 16u);
                                        pre_chain.push_back(&ph);
                                    }
                                    for (uint32_t q = 0; q < n_quads; ++q) {
                                        DirectPlan& pq = *pf.plan_idx_score_quad[quad_i++];
                                        patch_score_n(pq, qt, n_hex * 16u + q * 4u, 4u);
                                        pre_chain.push_back(&pq);
                                    }
                                    for (uint32_t r = 0; r < rem_ch; ++r) {
                                        DirectPlan& ps = *pf.plan_idx_score_pool[pool_i++];
                                        patch_score_pool(ps, qt, n_hex * 16u + n_quads * 4u + r);
                                        pre_chain.push_back(&ps);
                                    }
                                }
                                pre_chain.push_back(&pe);
                            }
                        }
                        pre_chain.insert(pre_chain.end(), sel_chain.begin(), sel_chain.end());
                        (void)rt_->run_chain(pre_chain);
                    } else {
                        auto ts = std::chrono::steady_clock::now();
                        (void)rt_->run_chain(pre_chain);
                        if (prof2) add_ms(t_a_pre, ts);

                        ts = std::chrono::steady_clock::now();
                        if (use_k6_wave) {
                            std::vector<DirectPlan*> wbatch;
                            wbatch.reserve(4u);
                            push_k6_wave_spans(wbatch);
                            (void)rt_->run_chain(wbatch);
                        } else if (is_idx_src) {
                            std::vector<DirectPlan*> batch;
                            batch.reserve(kK6HexPool + kK6QuadPool + kK6ScorePool + 16u);
                            uint32_t hex_used = 0u;
                            uint32_t quad_used = 0u;
                            uint32_t pool_used = 0u;
                            for (uint32_t qt = 0; qt < n_qt; ++qt) {
                                DirectPlan& pe = *emit_tier->plans[qt];
                                pe.patch_addr(PTAG_IDX_TOPK_OUT,
                                              pf.idx_topk_all_hbm.addr() +
                                                  uint64_t(sl_tok_beg + qt * 64u) * Dsv41Topology::kCompTileW * 4ull);
                                if (prof2) {
                                    // Separate score vs emit timing in prof2 diagnostic mode
                                    auto tsc = std::chrono::steady_clock::now();
                                    uint32_t ch = 0u;
                                    while (ch < n_chunks) {
                                        batch.clear();
                                        uint32_t hu = 0u, qu = 0u, pu = 0u;
                                        while (ch + 16u <= n_chunks && hu < kK6HexPool) {
                                            DirectPlan& ph = *pf.plan_idx_score_hex[hu++];
                                            patch_score_n(ph, qt, ch, 16u);
                                            batch.push_back(&ph);
                                            ch += 16u;
                                        }
                                        while (ch + 4u <= n_chunks && ch + 16u > n_chunks && qu < kK6QuadPool) {
                                            DirectPlan& pq = *pf.plan_idx_score_quad[qu++];
                                            patch_score_n(pq, qt, ch, 4u);
                                            batch.push_back(&pq);
                                            ch += 4u;
                                        }
                                        while (ch < n_chunks && ch + 4u > n_chunks && pu < kK6ScorePool) {
                                            DirectPlan& ps = *pf.plan_idx_score_pool[pu++];
                                            patch_score_pool(ps, qt, ch);
                                            batch.push_back(&ps);
                                            ch += 1u;
                                        }
                                        (void)rt_->run_chain(batch);
                                    }
                                    add_ms(t_a_k6_sc, tsc);
                                    auto tem = std::chrono::steady_clock::now();
                                    (void)pe.run();
                                    add_ms(t_a_k6_em, tem);
                                } else if (n_hex <= kK6HexPool && n_quads <= kK6QuadPool && rem_ch <= kK6ScorePool) {
                                    if (hex_used + n_hex > kK6HexPool || quad_used + n_quads > kK6QuadPool ||
                                        pool_used + rem_ch > kK6ScorePool) {
                                        (void)rt_->run_chain(batch);
                                        batch.clear();
                                        hex_used = 0u;
                                        quad_used = 0u;
                                        pool_used = 0u;
                                    }
                                    for (uint32_t h = 0; h < n_hex; ++h) {
                                        DirectPlan& ph = *pf.plan_idx_score_hex[hex_used++];
                                        patch_score_n(ph, qt, h * 16u, 16u);
                                        batch.push_back(&ph);
                                    }
                                    for (uint32_t q = 0; q < n_quads; ++q) {
                                        DirectPlan& pq = *pf.plan_idx_score_quad[quad_used++];
                                        patch_score_n(pq, qt, n_hex * 16u + q * 4u, 4u);
                                        batch.push_back(&pq);
                                    }
                                    for (uint32_t r = 0; r < rem_ch; ++r) {
                                        DirectPlan& ps = *pf.plan_idx_score_pool[pool_used++];
                                        patch_score_pool(ps, qt, n_hex * 16u + n_quads * 4u + r);
                                        batch.push_back(&ps);
                                    }
                                    batch.push_back(&pe);
                                } else {
                                    if (!batch.empty()) {
                                        (void)rt_->run_chain(batch);
                                        batch.clear();
                                        hex_used = 0u;
                                        quad_used = 0u;
                                        pool_used = 0u;
                                    }
                                    uint32_t ch = 0u;
                                    while (ch < n_chunks) {
                                        batch.clear();
                                        uint32_t hu = 0u, qu = 0u, pu = 0u;
                                        while (ch + 16u <= n_chunks && hu < kK6HexPool) {
                                            DirectPlan& ph = *pf.plan_idx_score_hex[hu++];
                                            patch_score_n(ph, qt, ch, 16u);
                                            batch.push_back(&ph);
                                            ch += 16u;
                                        }
                                        while (ch + 4u <= n_chunks && ch + 16u > n_chunks && qu < kK6QuadPool) {
                                            DirectPlan& pq = *pf.plan_idx_score_quad[qu++];
                                            patch_score_n(pq, qt, ch, 4u);
                                            batch.push_back(&pq);
                                            ch += 4u;
                                        }
                                        while (ch < n_chunks && ch + 4u > n_chunks && pu < kK6ScorePool) {
                                            DirectPlan& ps = *pf.plan_idx_score_pool[pu++];
                                            patch_score_pool(ps, qt, ch);
                                            batch.push_back(&ps);
                                            ch += 1u;
                                        }
                                        if (ch >= n_chunks) batch.push_back(&pe);
                                        (void)rt_->run_chain(batch);
                                    }
                                    batch.clear();
                                }
                            }
                            if (!prof2 && !batch.empty()) (void)rt_->run_chain(batch);
                        }
                        if (prof2) {
                            add_ms(t_a_k6, ts);
                            // Split sel_chain into MLA sel plans vs attn_post
                            std::vector<DirectPlan*> mla_only(sel_chain.begin(), sel_chain.begin() + n_mla_plans);
                            std::vector<DirectPlan*> post_only(sel_chain.begin() + n_mla_plans, sel_chain.end());
                            ts = std::chrono::steady_clock::now();
                            (void)rt_->run_chain(mla_only);
                            const double sel_dt =
                                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                            t_a_sel += sel_dt;
                            if (is_idx_src) t_a_sel_g += sel_dt;
                            else t_a_sel_c += sel_dt;
                            ts = std::chrono::steady_clock::now();
                            (void)rt_->run_chain(post_only);
                            add_ms(t_a_post, ts);
                        } else {
                            (void)rt_->run_chain(sel_chain);
                        }
                    }
                }
                if (cross_slice_tail && cap_this_sl) {
                    const uint32_t ti = li - 37u;
                    if (sl + 1u == owner_sl) {
                        rt_->copy_sync(pf.target_h_hbm[ti].addr() + uint64_t(R - need_prev_tail) * Dsv41Dims::H * 2ull,
                                       cp4.mtp_tail_hbm[ti].addr(),
                                       uint64_t(need_prev_tail) * Dsv41Dims::H * 2ull);
                    } else {
                        rt_->copy_sync(pf.target_h_hbm[ti].addr(),
                                       cp4.mtp_tail_hbm[ti].addr() + uint64_t(need_prev_tail) * Dsv41Dims::H * 2ull,
                                       uint64_t(owner_sl_real) * Dsv41Dims::H * 2ull);
                    }
                }
            }
            ensure_moe_dma_submitted();
            add_ms(profile_.prefill_attn_ms, t0);
            add_ms(t_attn, t0);
        }

        // 4d + 4e. Split 4-Shard Shared Expert across BOTH RoCE collectives!
        //          - `plan_moe_zero` + `plan_shared_exp[0..ag_sl-1]` overlap async `AllGather` (~75 ms/rd wire)
        //          - `plan_shared_exp[ag_sl..n_slices-1]` overlap async `ReduceScatter` (~150 ms/rd wire)
        //          -> 100% of Shared Expert compute + MoE zeroing hidden behind RoCE wire time!
        const uint32_t se_ag_slices = (n_slices * 3u) / 8u;
        {
            const auto t0 = std::chrono::steady_clock::now();
            rt_->sync_patches();
            std::array<DirectPlan*, kMaxSlices> route_chain{};
            std::array<DirectPlan*, kMaxSlices + 1u> ag_ov_chain{};
            uint32_t ag_ov_n = 0u;
            for (uint32_t sl = 0; sl < n_slices; ++sl) {
                route_chain[sl] = cp4.plan_ffn_route[sl].get();
            }
            ag_ov_chain[ag_ov_n++] = cp4.plan_moe_zero[n_slices - 1u].get();
            for (uint32_t sl = 0; sl < se_ag_slices; ++sl) {
                ag_ov_chain[ag_ov_n++] = cp4.plan_shared_exp[sl].get();
            }
            (void)rt_->run_chain(std::span<DirectPlan* const>(route_chain.data(), n_slices));

            // Fire all 4 AllGathers asynchronously on HCCL RoCE stream while MME+TPC runs moe_zero + first SE slices!
            hccl_->all_gather_i32(pf.topk_idx_hbm.addr(), cp4.moe_topk_idx_all_hbm.addr(),
                                  size_t(tp_per_rank) * Dsv41Dims::TOPK, false);
            hccl_->all_gather_f32(pf.topk_w_hbm.addr(), cp4.moe_topk_w_all_hbm.addr(),
                                  size_t(tp_per_rank) * Dsv41Dims::TOPK, false);
            hccl_->all_gather_u8(pf.ffn_x_fp8_hbm.addr(), cp4.moe_x_fp8_all_hbm.addr(),
                                 size_t(tp_per_rank) * Dsv41Dims::H, false);
            hccl_->all_gather_f32(pf.ffn_x_scale_hbm.addr(), cp4.moe_xs_all_hbm.addr(),
                                  size_t(tp_per_rank), false);

            (void)rt_->run_chain(std::span<DirectPlan* const>(ag_ov_chain.data(), ag_ov_n));
            add_ms(profile_.prefill_shared_ffn_ms, t0);
            add_ms(t_ffn_p, t0);
        }

        // 4e. Wait for overlapped AllGathers (usually already finished!) -> TopK Download/Bucketing + MoE!
        {
            const auto t_hc = std::chrono::steady_clock::now();
            hccl_->sync();
            add_ms(profile_.prefill_hccl_ms, t_hc);
            add_ms(t_moe_hc, t_hc);
            add_ms(t_hc_ag, t_hc);

            const auto t_moe = std::chrono::steady_clock::now();
            const auto t_dl0 = t_moe;
            const std::array<DirectRuntime::DownloadSpan, 2> r_dls = {{
                {cp4.moe_topk_idx_all_hbm.addr(), host_topk_idx.data(), host_topk_idx.size() * sizeof(int32_t)},
                {cp4.moe_topk_w_all_hbm.addr(), host_topk_w.data(), host_topk_w.size() * sizeof(float)},
            }};
            rt_->download_batch_sync(r_dls);

            // Fast 2-pass flat counting-sort bucketing (zero std::vector::push_back reallocs!)
            const uint32_t n_exp = lw.fp4.n_experts;
            const int32_t e_start = lw.fp4.start_idx;
            const uint32_t n_exp_u = n_exp;
            static thread_local std::array<uint32_t, Dsv41Dims::N_LOCAL_EXPERTS + 1> exp_cnt{};
            static thread_local std::array<uint32_t, Dsv41Dims::N_LOCAL_EXPERTS + 1> exp_off{};
            static thread_local std::vector<uint32_t> flat_tok;
            static thread_local std::vector<float> flat_w;
            std::memset(exp_cnt.data(), 0, size_t(n_exp) * sizeof(uint32_t));
            const int32_t* tk_ptr = host_topk_idx.data();
            const float* tw_ptr = host_topk_w.data();
            const size_t total_pairs = size_t(n_real) * Dsv41Dims::TOPK;
            for (size_t idx = 0; idx < total_pairs; ++idx) {
                const uint32_t el = static_cast<uint32_t>(tk_ptr[idx] - e_start);
                if (el < n_exp_u) ++exp_cnt[el];
            }
            uint32_t tot_local = 0u;
            for (uint32_t e = 0; e < n_exp; ++e) {
                exp_off[e] = tot_local;
                tot_local += exp_cnt[e];
            }
            exp_off[n_exp] = tot_local;
            if (flat_tok.size() < tot_local) {
                flat_tok.resize(std::max<size_t>(tot_local, 65536u));
                flat_w.resize(flat_tok.size());
            }
            std::array<uint32_t, Dsv41Dims::N_LOCAL_EXPERTS> cur_off{};
            std::memcpy(cur_off.data(), exp_off.data(), size_t(n_exp) * sizeof(uint32_t));
            for (uint32_t r = 0; r < n_real; ++r) {
                const size_t base = size_t(r) * Dsv41Dims::TOPK;
                for (uint32_t k = 0; k < Dsv41Dims::TOPK; ++k) {
                    const uint32_t el = static_cast<uint32_t>(tk_ptr[base + k] - e_start);
                    if (el < n_exp_u) {
                        const uint32_t dst = cur_off[el]++;
                        flat_tok[dst] = r;
                        flat_w[dst] = tw_ptr[base + k];
                    }
                }
            }

            pairs_512.clear();
            tiles_32.clear();
            tiles_64.clear();
            tiles_128.clear();
            tiles_256.clear();
            tiles_384.clear();
            tiles_512.clear();
            auto pack_tile = [&](std::vector<Cp4MoeJob>& dst, uint32_t el, uint32_t base_off, uint32_t take) {
                dst.push_back({static_cast<int32_t>(el), base_off, take});
            };
            for (uint32_t el = 0; el < n_exp; ++el) {
                const uint32_t cnt = exp_cnt[el];
                const uint32_t e0 = exp_off[el];
                uint32_t pos = 0;
                // Only fuse 2x cap=512 when second tile has >128 real tokens (otherwise 512 + <=128 is faster!)
                while (cnt - pos > 640u) {
                    const uint32_t take1 = std::min<uint32_t>(cnt - pos - 512u, 512u);
                    pairs_512.push_back({static_cast<int32_t>(el), e0 + pos, take1});
                    pos += 512u + take1;
                }
                while (cnt - pos > 512u) {
                    pack_tile(tiles_512, el, e0 + pos, 512u);
                    pos += 512u;
                }
                if (pos < cnt) {
                    const uint32_t rem = cnt - pos;
                    if (pf.has_moe_cap32 && rem <= 32u) {
                        pack_tile(tiles_32, el, e0 + pos, rem);
                    } else if (pf.has_moe_cap64 && rem <= 64u) {
                        pack_tile(tiles_64, el, e0 + pos, rem);
                    } else if (rem <= 128u) {
                        pack_tile(tiles_128, el, e0 + pos, rem);
                    } else if (rem <= 256u) {
                        pack_tile(tiles_256, el, e0 + pos, rem);
                    } else if (cp4.has_moe_cap384 && rem <= 384u) {
                        pack_tile(tiles_384, el, e0 + pos, rem);
                    } else {
                        pack_tile(tiles_512, el, e0 + pos, rem);
                    }
                }
            }

            add_ms(t_m_dl, t_dl0);
            const auto t_pat0 = std::chrono::steady_clock::now();
            rt_->sync_patches();
            add_ms(t_m_pat, t_pat0);

            const auto t_ex0 = std::chrono::steady_clock::now();

            DirectPlan* zero_plan = cp4.plan_moe_zero[n_slices - 1u].get();
            DirectPlan* fin_plan = cp4.plan_moe_finalize[n_slices - 1u].get();
            bool zero_done = true;  // Already executed overlapped with AllGather in step 4d!

            auto copy_same2 = [&](uint32_t dst_i, const Cp4MoeSame2Job& pj) {
                h_same2.e[size_t(dst_i) * 64u] = pj.e_local;
                int32_t* di = h_same2.idx.data() + size_t(dst_i) * 1024u;
                float* dw = h_same2.wt.data() + size_t(dst_i) * 1024u;
                const uint32_t n_copy = 512u + pj.take1;
                std::memcpy(di, flat_tok.data() + pj.base_off, size_t(n_copy) * sizeof(int32_t));
                std::memcpy(dw, flat_w.data() + pj.base_off, size_t(n_copy) * sizeof(float));
                if (n_copy < 1024u) {
                    std::fill(di + n_copy, di + 1024u, -1);
                    std::fill(dw + n_copy, dw + 1024u, 0.0f);
                }
            };

            auto drain_same2_full = [&]() -> size_t {
                size_t off = 0;
                const uint32_t np_cap = cp4.moe_512_same2.n_pairs;
                std::vector<DirectRuntime::UploadSpan> ups;
                std::vector<DirectPlan*> ch;
                while (off + np_cap < pairs_512.size()) {
                    ups.clear();
                    ch.clear();
                    if (!zero_done) { ch.push_back(zero_plan); zero_done = true; }
                    for (uint32_t i = 0; i < np_cap; ++i) {
                        copy_same2(i, pairs_512[off + i]);
                        ch.push_back(cp4.moe_512_same2.pair_plans[i].get());
                    }
                    ups.push_back({h_same2.e.data(), cp4.moe_512_same2.e_sel_hbm.addr(), uint64_t(np_cap) * 256ull});
                    ups.push_back({h_same2.idx.data(), cp4.moe_512_same2.tok_idx_hbm.addr(), uint64_t(np_cap) * 1024ull * sizeof(int32_t)});
                    ups.push_back({h_same2.wt.data(), cp4.moe_512_same2.tok_w_hbm.addr(), uint64_t(np_cap) * 1024ull * sizeof(float)});
                    rt_->upload_batch_sync(ups);
                    (void)rt_->run_chain(ch);
                    off += np_cap;
                }
                return off;
            };

            auto copy_job = [&](HostTierBuf& hb, uint32_t slot, uint32_t cap, const Cp4MoeJob& jb) {
                hb.e[size_t(slot) * 64u] = jb.e_local;
                int32_t* di = hb.idx.data() + size_t(slot) * cap;
                float* dw = hb.wt.data() + size_t(slot) * cap;
                std::memcpy(di, flat_tok.data() + jb.base_off, size_t(jb.count) * sizeof(int32_t));
                std::memcpy(dw, flat_w.data() + jb.base_off, size_t(jb.count) * sizeof(float));
                if (jb.count < cap) {
                    std::fill(di + jb.count, di + cap, -1);
                    std::fill(dw + jb.count, dw + cap, 0.0f);
                }
            };

            auto stage_tier_pool = [&](const std::vector<Cp4MoeJob>& tv, size_t off, uint32_t cnt,
                                       Cp4PrefillRuntime::Cp4MoeTierPool& pool, HostTierBuf& hb,
                                       std::vector<DirectRuntime::UploadSpan>& ups, std::vector<DirectPlan*>& ch) {
                const uint32_t cap = pool.cap;
                const uint32_t nq = std::min<uint32_t>(pool.n_quad, cnt / 4u);
                const uint32_t ns = cnt - nq * 4u;
                for (uint32_t q = 0; q < nq; ++q) {
                    const uint32_t s0 = q * 4u;
                    for (uint32_t k = 0; k < 4u; ++k) {
                        copy_job(hb, s0 + k, cap, tv[off + s0 + k]);
                    }
                    ch.push_back(pool.quad_plans[q].get());
                }
                if (nq > 0u) {
                    const uint32_t qslots = nq * 4u;
                    ups.push_back({hb.e.data(), pool.e_sel_hbm.addr(), uint64_t(qslots) * 256ull});
                    ups.push_back({hb.idx.data(), pool.tok_idx_hbm.addr(), uint64_t(qslots) * cap * sizeof(int32_t)});
                    ups.push_back({hb.wt.data(), pool.tok_w_hbm.addr(), uint64_t(qslots) * cap * sizeof(float)});
                }
                if (ns > 0u) {
                    const uint32_t sb0 = pool.n_quad * 4u;
                    for (uint32_t i = 0; i < ns; ++i) {
                        copy_job(hb, sb0 + i, cap, tv[off + nq * 4u + i]);
                        ch.push_back(pool.single_plans[i].get());
                    }
                    ups.push_back({hb.e.data() + size_t(sb0) * 64u, pool.e_sel_hbm.addr() + uint64_t(sb0) * 256ull,
                                   uint64_t(ns) * 256ull});
                    ups.push_back({hb.idx.data() + size_t(sb0) * cap, pool.tok_idx_hbm.addr() + uint64_t(sb0) * cap * 4ull,
                                   uint64_t(ns) * cap * sizeof(int32_t)});
                    ups.push_back({hb.wt.data() + size_t(sb0) * cap, pool.tok_w_hbm.addr() + uint64_t(sb0) * cap * 4ull,
                                   uint64_t(ns) * cap * sizeof(float)});
                }
            };

            auto drain_tier_overflow = [&](const std::vector<Cp4MoeJob>& tv,
                                           Cp4PrefillRuntime::Cp4MoeTierPool& pool, HostTierBuf& hb) -> size_t {
                size_t off = 0;
                const uint32_t wave_slots = (pool.n_quad > 0u) ? (pool.n_quad * 4u) : pool.n_single;
                std::vector<DirectRuntime::UploadSpan> ups;
                std::vector<DirectPlan*> ch;
                while (wave_slots > 0u && off + pool.total_slots < tv.size()) {
                    ups.clear();
                    ch.clear();
                    if (!zero_done) { ch.push_back(zero_plan); zero_done = true; }
                    stage_tier_pool(tv, off, wave_slots, pool, hb, ups, ch);
                    rt_->upload_batch_sync(ups);
                    (void)rt_->run_chain(ch);
                    off += wave_slots;
                }
                return off;
            };

            const size_t op512 = drain_same2_full();
            const size_t o512 = drain_tier_overflow(tiles_512, cp4.moe_512, h_512);
            const size_t o384 = cp4.has_moe_cap384 ? drain_tier_overflow(tiles_384, cp4.moe_384, h_384) : 0u;
            const size_t o256 = drain_tier_overflow(tiles_256, cp4.moe_256, h_256);
            const size_t o128 = drain_tier_overflow(tiles_128, cp4.moe_128, h_128);
            const size_t o64 = pf.has_moe_cap64 ? drain_tier_overflow(tiles_64, cp4.moe_64, h_64) : 0u;
            const size_t o32 = pf.has_moe_cap32 ? drain_tier_overflow(tiles_32, cp4.moe_32, h_32) : 0u;

            // Single coalesced wave across ALL tiers: {zero, same2_512, quads, singles, finalize} in ONE run_chain!
            {
                std::vector<DirectRuntime::UploadSpan> ups;
                std::vector<DirectPlan*> ch;
                ups.reserve(32);
                ch.reserve(96);
                if (!zero_done) {
                    ch.push_back(zero_plan);
                    zero_done = true;
                }
                if (op512 < pairs_512.size()) {
                    const uint32_t cnt = static_cast<uint32_t>(pairs_512.size() - op512);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        copy_same2(i, pairs_512[op512 + i]);
                        ch.push_back(cp4.moe_512_same2.pair_plans[i].get());
                    }
                    ups.push_back({h_same2.e.data(), cp4.moe_512_same2.e_sel_hbm.addr(), uint64_t(cnt) * 256ull});
                    ups.push_back({h_same2.idx.data(), cp4.moe_512_same2.tok_idx_hbm.addr(), uint64_t(cnt) * 1024ull * sizeof(int32_t)});
                    ups.push_back({h_same2.wt.data(), cp4.moe_512_same2.tok_w_hbm.addr(), uint64_t(cnt) * 1024ull * sizeof(float)});
                }
                if (o512 < tiles_512.size()) {
                    stage_tier_pool(tiles_512, o512, static_cast<uint32_t>(tiles_512.size() - o512), cp4.moe_512, h_512, ups, ch);
                }
                if (cp4.has_moe_cap384 && o384 < tiles_384.size()) {
                    stage_tier_pool(tiles_384, o384, static_cast<uint32_t>(tiles_384.size() - o384), cp4.moe_384, h_384, ups, ch);
                }
                if (o256 < tiles_256.size()) {
                    stage_tier_pool(tiles_256, o256, static_cast<uint32_t>(tiles_256.size() - o256), cp4.moe_256, h_256, ups, ch);
                }
                if (o128 < tiles_128.size()) {
                    stage_tier_pool(tiles_128, o128, static_cast<uint32_t>(tiles_128.size() - o128), cp4.moe_128, h_128, ups, ch);
                }
                if (pf.has_moe_cap64 && o64 < tiles_64.size()) {
                    stage_tier_pool(tiles_64, o64, static_cast<uint32_t>(tiles_64.size() - o64), cp4.moe_64, h_64, ups, ch);
                }
                if (pf.has_moe_cap32 && o32 < tiles_32.size()) {
                    stage_tier_pool(tiles_32, o32, static_cast<uint32_t>(tiles_32.size() - o32), cp4.moe_32, h_32, ups, ch);
                }
                ch.push_back(fin_plan);
                if (!ups.empty()) rt_->upload_batch_sync(ups);
                (void)rt_->run_chain(ch);
            }
            add_ms(t_m_ex, t_ex0);
            add_ms(profile_.prefill_routed_moe_ms, t_moe);
            add_ms(t_moe_hw, t_moe);
        }

        // 4f. Single ReduceScatter (4*Tp -> Tp) for Routed MoE output, OVERLAPPED with remaining Shared Expert slices!
        {
            const auto t_hc = std::chrono::steady_clock::now();
            const uint32_t se_rs_n = n_slices - se_ag_slices;
            hccl_->reduce_scatter_bf16(cp4.moe_send_bf16_all_hbm.addr(),
                                       pf.comm_recv_hbm.addr(),
                                       size_t(tp_per_rank) * Dsv41Dims::H,
                                       /*sync_after=*/(se_rs_n == 0u));
            if (se_rs_n > 0u) {
                const auto t_se = std::chrono::steady_clock::now();
                std::array<DirectPlan*, kMaxSlices> rs_se_chain{};
                for (uint32_t i = 0; i < se_rs_n; ++i) {
                    rs_se_chain[i] = cp4.plan_shared_exp[se_ag_slices + i].get();
                }
                (void)rt_->run_chain(std::span<DirectPlan* const>(rs_se_chain.data(), se_rs_n));
                add_ms(profile_.prefill_shared_ffn_ms, t_se);
                add_ms(t_ffn_p, t_se);
                const auto t_w = std::chrono::steady_clock::now();
                hccl_->sync();
                add_ms(profile_.prefill_hccl_ms, t_w);
                add_ms(t_moe_hc, t_w);
                add_ms(t_hc_rs, t_w);
            } else {
                add_ms(profile_.prefill_hccl_ms, t_hc);
                add_ms(t_moe_hc, t_hc);
                add_ms(t_hc_rs, t_hc);
            }
        }

        // 4g. Add Shared Expert + Routed MoE & apply Post-FFN HC residual across all slices in ONE chain!
        {
            const auto t0 = std::chrono::steady_clock::now();
            std::array<DirectPlan*, kMaxSlices> post_chain{};
            for (uint32_t sl = 0; sl < n_slices; ++sl) post_chain[sl] = cp4.plan_add_se_post_ffn[sl].get();
            (void)rt_->run_chain(std::span<DirectPlan* const>(post_chain.data(), n_slices));
            add_ms(profile_.prefill_shared_ffn_ms, t0);
            add_ms(t_post, t0);
        }
    }

    // 5. Optional MTP Window Seed (broadcast owner_rank's target_h[0..2] -> ALL ranks seed final 176 real slots!)
    if (seed_mtp && pf.plan_mtp_seed) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> mtp_rpos(R, 0);
        std::vector<int32_t> mtp_slots(2u * R, -1);
        if (cross_slice_tail) {
            for (uint32_t t = 0; t < 3u; ++t) {
                hccl_->broadcast_bf16(cp4.mtp_tail_hbm[t].addr(),
                                      pf.target_h_hbm[t].addr(),
                                      size_t(kWinRing) * Dsv41Dims::H,
                                      /*root=*/owner_rank,
                                      /*sync_after=*/(t == 2u));
            }
            const uint32_t base_p = real_end_pos - kWinRing;
            for (uint32_t r = 0; r < kWinRing; ++r) {
                const uint32_t gpos = base_p + r;
                mtp_rpos[r] = static_cast<int32_t>(gpos);
                mtp_slots[2u * r + 0u] = static_cast<int32_t>(gpos % kWinRing);
                mtp_slots[2u * r + 1u] = slot_id;
            }
        } else {
            for (uint32_t t = 0; t < 3u; ++t) {
                hccl_->broadcast_bf16(pf.target_h_hbm[t].addr(),
                                      pf.target_h_hbm[t].addr(),
                                      size_t(R) * Dsv41Dims::H,
                                      /*root=*/owner_rank,
                                      /*sync_after=*/(t == 2u));
            }
            const uint32_t owner_sl_start = start_pos + uint32_t(owner_rank) * tp_per_rank + owner_sl * R;
            for (uint32_t r = 0; r < owner_sl_real; ++r) {
                const uint32_t gpos = owner_sl_start + r;
                mtp_rpos[r] = static_cast<int32_t>(gpos);
                if (r >= owner_sl_real - kWinRing) {
                    mtp_slots[2u * r + 0u] = static_cast<int32_t>(gpos % kWinRing);
                    mtp_slots[2u * r + 1u] = slot_id;
                }
            }
        }
        const std::array<DirectRuntime::UploadSpan, 2> mups = {{
            {mtp_rpos.data(), pf.rope_pos_hbm.addr(), mtp_rpos.size() * sizeof(int32_t)},
            {mtp_slots.data(), pf.mtp_kv_slots_hbm.addr(), mtp_slots.size() * sizeof(int32_t)},
        }};
        rt_->upload_batch_sync(mups);

        pf.plan_mtp_seed->patch_addr(PTAG_TARGET_H0, pf.target_h_hbm[0].addr());
        pf.plan_mtp_seed->patch_addr(PTAG_TARGET_H1, pf.target_h_hbm[1].addr());
        pf.plan_mtp_seed->patch_addr(PTAG_TARGET_H2, pf.target_h_hbm[2].addr());
        pf.plan_mtp_seed->patch_addr(PTAG_ROPE_POS, pf.rope_pos_hbm.addr());
        pf.plan_mtp_seed->patch_addr(PTAG_MTP_KV_SLOTS, pf.mtp_kv_slots_hbm.addr());
        (void)pf.plan_mtp_seed->run();
        add_ms(profile_.prefill_mtp_seed_ms, t0);
    }

    // 6. Optional Final-Token LM Head + TP4 Argmax / Sampling (broadcast owner_rank's final real row -> R=1 TP4 lm_head!)
    if (compute_logits) {
        const auto t_lm = std::chrono::steady_clock::now();
        const uint32_t last_local = owner_local;
        const uint64_t last_x_addr = pf.x_res_hbm.addr() + uint64_t(last_local) * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull;
        const uint64_t last_pm_addr = pf.pre_mix_hbm.addr() + uint64_t(last_local) * Dsv41Dims::HC_MULT * 4ull;
        hccl_->broadcast_bf16(last_x_addr, x_res_hbm_.addr(), size_t(Dsv41Dims::HC_MULT) * Dsv41Dims::H, /*root=*/owner_rank, false);
        hccl_->broadcast_f32(last_pm_addr, pre_mix_hbm_.addr(), Dsv41Dims::HC_MULT, /*root=*/owner_rank, true);

        const uint32_t lm_R = select_bucket(1u);
        BucketRuntime& lm_br = *buckets_.at(lm_R);
        (void)lm_br.plan_lm_head->run();

        if (opt.temperature <= 0.0f) {
            std::vector<float> all_vals(size_t(world_size_) * lm_R);
            std::vector<int32_t> all_ids(size_t(world_size_) * lm_R);
            const auto t_hc = std::chrono::steady_clock::now();
            if (use_fast_ar_for(lm_R)) {
                fast_ar_all_gather_argmax(lm_R, all_vals.data(), all_ids.data());
                add_ms(profile_.prefill_hccl_ms, t_hc);
            } else {
                hccl_->all_gather_f32(argmax_val_hbm_.addr(), ag_val_hbm_.addr(), lm_R, false);
                hccl_->all_gather_i32(argmax_id_hbm_.addr(), ag_id_hbm_.addr(), lm_R, true);
                add_ms(profile_.prefill_hccl_ms, t_hc);
                const std::array<DirectRuntime::DownloadSpan, 2> dls = {{
                    {ag_val_hbm_.addr(), all_vals.data(), all_vals.size() * sizeof(float)},
                    {ag_id_hbm_.addr(), all_ids.data(), all_ids.size() * sizeof(int32_t)},
                }};
                rt_->download_batch_sync(dls);
            }
            std::vector<float> rv(world_size_);
            std::vector<int32_t> ri(world_size_);
            for (uint32_t rk = 0; rk < world_size_; ++rk) {
                rv[rk] = all_vals[size_t(rk) * lm_R];
                ri[rk] = all_ids[size_t(rk) * lm_R];
            }
            out_last_token = reduce_tp4_argmax(rv, ri);
        } else {
            const uint32_t shard_v = resident_.weights.lm_head.part_vocab_size;
            const auto t_hc = std::chrono::steady_clock::now();
            hccl_->all_gather_bf16(logits_hbm_.addr(), logits_ag_hbm_.addr(), shard_v, true);
            add_ms(profile_.prefill_hccl_ms, t_hc);
            std::vector<uint16_t> full_logits(size_t(shard_v) * world_size_);
            rt_->download_sync(logits_ag_hbm_.addr(), full_logits.data(), full_logits.size() * sizeof(uint16_t));
            out_last_token = sample_logits_bf16(full_logits, opt, static_cast<uint64_t>(real_end_pos - 1u));
        }
        add_ms(profile_.prefill_lm_head_ms, t_lm);
    }

    profile_.prefill_calls += 1u;
    profile_.prefill_tokens += n_real;
    add_ms(profile_.prefill_total_ms, t_total0);

    if (cp4.prof_level > 0 && (rank_ == 0u || cp4.prof_level >= 3)) {
        const double tot = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
        std::printf(
            "[cp4_prof r%u round=%u real=%u (4x%u) start=%u tot=%.2fms (%.1f tok/s)] "
            "meta=%.2f emb=%.2f eng=%.2f seam=%.2f attn64=%.2f ffn_prep=%.2f moe_hc=%.2f moe_hw=%.2f post=%.2f\n",
            rank_, round_tokens, n_real, tp_per_rank, start_pos, tot, (tot > 1e-3) ? (double(n_real) * 1000.0 / tot) : 0.0,
            t_meta, t_emb, t_eng, t_seam, t_attn, t_ffn_p, t_moe_hc, t_moe_hw, t_post);
        if (prof2) {
            std::printf(
                "  [cp4_detail r%u] attn64=(pre=%.2f k6=%.2f[sc=%.2f em=%.2f] dense=%.2f sel=%.2f[g=%.2f c=%.2f] post=%.2f) | "
                "moe_hc=(ag=%.2f rs=%.2f) | moe_hw=(dl_cpu=%.2f patch=%.2f exec=%.2f)\n",
                rank_, t_a_pre, t_a_k6, t_a_k6_sc, t_a_k6_em, t_a_dense, t_a_sel, t_a_sel_g, t_a_sel_c, t_a_post,
                t_hc_ag, t_hc_rs, t_m_dl, t_m_pat, t_m_ex);
        }
        std::fflush(stdout);
    }
}

}  // namespace ep4_direct
