// SPDX-License-Identifier: Apache-2.0
// macro-chunk High-Throughput Macro-Chunk Prefill with 45 MiB RMW-SRAM MoE (`csrc/engine/dsv41_prefill.cpp`).
//
// Architecture:
//   - Macro-chunk up to kMaxMacro = 4096 tokens (up to 8 x 512-token slices) per call:
//       * Dense projections, Engram, Dynamic mHC, Attention, Shared Expert run in pt = 512 slices
//         with tiled FlashMLA (pfQ64 for dense clen <= 512; K6 Indexer pfQ64 + 10xR48 + 2xR16 sel512
//         for long-context clen > 512).
//       * Routed FP4 MoE runs ONCE per layer across ALL Tp <= 4096 tokens, reading each local FP4
//         expert from HBM at most ONCE via 24-TPC `direct_fp4_expand_sram` (small_vlm = 1) into 3x 11.25 MiB
//         RMW-SRAM weight slots overlapped in hardware with MME `moe_w13_half_cap{128,256}` and `moe_w2_cap{128,256}`!
//   - All cross-HCCL state & macro buffers live strictly in HBM; ALL SRAM arenas start at `sram_base + 0x10000`
//     and are verified with `assert_no_overlap(..., usable_base, usable_size)` <= 48.00 MiB (peak 40.38 MiB!).
#include "dsv41_prefill_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace dk = ep4::direct_kernels;

namespace ep4_direct {

using namespace pf_detail;

// =============================================================================
// PrefillMacroSramLayout (CPU-Testable & Verified <= 48.00 MiB, >= +64 KiB!)
// =============================================================================

PrefillMacroSramLayout PrefillMacroSramLayout::build(uint64_t sram_base, uint64_t sram_size) {
    const uint64_t cap = std::min(sram_size, Dsv41Dims::GAUDI2_SRAM_BYTES);
    const uint64_t limit = sram_base + cap;
    const uint64_t usable_base = sram_base + Dsv41Dims::SRAM_RESERVED_BOTTOM;
    const uint64_t usable_size = cap - Dsv41Dims::SRAM_RESERVED_BOTTOM;

    PrefillMacroSramLayout L{};
    L.sram_base = sram_base;
    L.sram_size = cap;
    L.usable_base = usable_base;

    constexpr uint64_t R = kSliceR;  // 512

    // Stage E: Engram (L1, L14; R = 512; kWkvOutDim = 25600 -> 34.07 MiB <= 48 MiB!)
    {
        SramBumpAllocator eng(usable_base, limit, "pf_engram");
        L.eng_dec = eng.alloc("eng_dec", R * EngramDims::kConcatDim * 2ull);       // 6.00 MiB
        L.eng_fp8 = eng.alloc("eng_fp8", R * EngramDims::kConcatDim * 1ull);       // 3.00 MiB
        L.eng_s = eng.alloc("eng_s", R * 4ull);                                    // 2 KiB
        L.eng_wkv_raw = eng.alloc("eng_wkv_raw", R * EngramDims::kWkvOutDim * 2ull);  // 25.00 MiB
        L.peak_engram = eng.cursor() - sram_base;
        assert_no_overlap(eng.regions(), usable_base, usable_size, "PrefillMacroSramLayout::Engram");
    }

    // Phase A_pre: Common Norm Prefix + Sub A_q (35.74 MiB) & Sub A_comp (20.37 MiB, disjoint from A_q!)
    {
        SramBumpAllocator cm(usable_base, limit, "pf_common");
        L.x_norm = cm.alloc("x_norm", R * Dsv41Dims::H * 2ull);           // 5.00 MiB
        L.x_fp8 = cm.alloc("x_fp8", R * Dsv41Dims::H * 1ull);             // 2.50 MiB
        L.x_scale = cm.alloc("x_scale", R * 4ull);                        // 2 KiB
        L.hc_raw_mixes = cm.alloc("hc_raw_mixes", R * 24ull * 4ull);      // 48 KiB (MME hc_proj_bf16_R512 -> sinkhorn Mode 1)
        const uint64_t sub_base = align_up_pf(cm.cursor(), Dsv41Dims::SRAM_ALIGN);

        // Sub-stage A_q: wqa_kv -> q_norm -> wqb(_idx) -> split
        SramBumpAllocator aq(sub_base, limit, "pf_attn_q");
        L.qa_kv_raw = aq.alloc("qa_kv_raw", R * Dsv41Dims::QA_KV_DIM * 2ull);                          // 1.75 MiB
        L.qa_kv_dq = aq.alloc("qa_kv_dq", R * Dsv41Dims::QA_KV_DIM * 2ull);                            // 1.75 MiB
        L.qr_fp8 = aq.alloc("qr_fp8", R * Dsv41Dims::Q_LORA * 1ull);                                   // 0.625 MiB
        L.qr_s = aq.alloc("qr_s", R * 4ull);                                                           // 2 KiB
        L.q_raw = aq.alloc("q_raw", R * (Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM) * 2ull);            // 12.00 MiB
        L.q_dq_full = aq.alloc("q_dq_full", R * (Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM) * 2ull);    // 12.00 MiB
        L.peak_attn_q = aq.cursor() - sram_base;
        {
            std::vector<SramRegion> all = cm.regions();
            all.insert(all.end(), aq.regions().begin(), aq.regions().end());
            assert_no_overlap(all, usable_base, usable_size, "PrefillMacroSramLayout::AttnQ");
        }

        // Sub-stage A_comp: KV compressor + idx_wk (strictly AFTER A_q finishes!)
        SramBumpAllocator ac(sub_base, limit, "pf_attn_comp");
        L.comp_x_f32 = ac.alloc("comp_x_f32", R * Dsv41Dims::H * 4ull);                 // 10.00 MiB
        L.comp_kv_f32 = ac.alloc("comp_kv_f32", R * Dsv41Dims::KV_DIM * 4ull);          // 1.00 MiB
        L.comp_sc_f32 = ac.alloc("comp_sc_f32", R * Dsv41Dims::KV_DIM * 4ull);          // 1.00 MiB
        L.comp_lat_bf16 = ac.alloc("comp_lat_bf16", R * Dsv41Dims::KV_DIM * 2ull);      // 0.50 MiB
        L.comp_valid = ac.alloc("comp_valid", R * 4ull);                                // 2 KiB
        L.idx_k_raw = ac.alloc("idx_k_raw", R * Dsv41Topology::kIdxHeadDim * 2ull);     // 0.125 MiB
        L.idx_k_norm = ac.alloc("idx_k_norm", R * Dsv41Topology::kIdxHeadDim * 2ull);   // 0.125 MiB
        L.peak_attn_comp = ac.cursor() - sram_base;
        {
            std::vector<SramRegion> all = cm.regions();
            all.insert(all.end(), ac.regions().begin(), ac.regions().end());
            assert_no_overlap(all, usable_base, usable_size, "PrefillMacroSramLayout::AttnComp");
        }

        // Phase B_prep: FFN norm (reuses x_norm!) + router + shared expert (14.74 MiB <= 48 MiB)
        SramBumpAllocator fp(sub_base, limit, "pf_ffn_prep");
        L.router_logits = fp.alloc("router_logits", R * Dsv41Dims::N_ROUTED_EXPERTS * 4ull);  // 0.75 MiB
        L.se_gu_raw = fp.alloc("se_gu_raw", R * Dsv41Dims::SHARED_2I * 2ull);                 // 1.125 MiB
        L.se_hq = fp.alloc("se_hq", R * Dsv41Dims::SHARED_I * 1ull);                          // 0.281 MiB
        L.se_hs = fp.alloc("se_hs", R * 4ull);                                                // 2 KiB
        L.se_out_raw = fp.alloc("se_out_raw", R * Dsv41Dims::H * 2ull);                       // 5.00 MiB
        L.peak_ffn_prep = fp.cursor() - sram_base;
        {
            std::vector<SramRegion> all = cm.regions();
            all.insert(all.end(), fp.regions().begin(), fp.regions().end());
            assert_no_overlap(all, usable_base, usable_size, "PrefillMacroSramLayout::FFNPrep");
        }

        // Phase H_mtp: MTP Seed (reuses x_norm/x_fp8/x_scale + qa_kv_raw/qa_kv_dq + mtp_main_* -> 28.57 MiB <= 48 MiB)
        SramBumpAllocator ms(align_up_pf(L.qa_kv_dq + R * Dsv41Dims::QA_KV_DIM * 2ull, Dsv41Dims::SRAM_ALIGN),
                             limit,
                             "pf_mtp_seed");
        L.mtp_main_fp8 = ms.alloc("mtp_main_fp8", R * 3ull * Dsv41Dims::H * 1ull);   // 7.50 MiB
        L.mtp_main_s = ms.alloc("mtp_main_s", R * 4ull);                             // 2 KiB
        L.mtp_main_raw = ms.alloc("mtp_main_raw", R * Dsv41Dims::H * 2ull);          // 5.00 MiB
        L.mtp_main_dq = ms.alloc("mtp_main_dq", R * Dsv41Dims::H * 2ull);            // 5.00 MiB
        L.peak_mtp_seed = ms.cursor() - sram_base;
        {
            std::vector<SramRegion> all = cm.regions();
            // Include qa_kv_raw and qa_kv_dq which are live during MTP seed's wqa_kv stage!
            all.push_back(aq.regions()[0]);
            all.push_back(aq.regions()[1]);
            all.insert(all.end(), ms.regions().begin(), ms.regions().end());
            assert_no_overlap(all, usable_base, usable_size, "PrefillMacroSramLayout::MTPSeed");
        }
    }

    // Phase A_mla: Tiled FlashMLA (q_tile = 64 -> q_rows = 1024, W <= 512 -> 6.08 MiB)
    //              + SRAM-Resident K6 Top-512 Selected KV (sel_kv 32.00 MiB + sel_mask 64 KiB -> 38.20 MiB <= 48 MiB!)
    {
        constexpr uint64_t q_rows = uint64_t(kQTile) * Dsv41Dims::N_LOCAL_HEADS;  // 1024
        SramBumpAllocator mla(usable_base, limit, "pf_attn_mla");
        L.mla_S = mla.alloc("mla_S", q_rows * Dsv41Topology::kCompTileW * 2ull);      // 1.00 MiB
        L.mla_P = mla.alloc("mla_P", q_rows * Dsv41Topology::kCompTileW * 2ull);      // 1.00 MiB
        L.mla_PV = mla.alloc("mla_PV", q_rows * Dsv41Dims::HEAD_DIM * 4ull);          // 2.00 MiB
        L.mla_O_acc = mla.alloc("mla_O_acc", q_rows * Dsv41Dims::HEAD_DIM * 4ull);    // 2.00 MiB
        L.mla_m = mla.alloc("mla_m", q_rows * 4ull);                                  // 4 KiB
        L.mla_l = mla.alloc("mla_l", q_rows * 4ull);                                  // 4 KiB
        L.mla_alpha = mla.alloc("mla_alpha", q_rows * 4ull);                          // 4 KiB
        L.peak_attn_mla = mla.cursor() - sram_base;
        L.sel_kv = mla.alloc("sel_kv", uint64_t(kQTile) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 2ull);  // 32.00 MiB
        L.sel_mask = mla.alloc("sel_mask", uint64_t(kQTile) * Dsv41Topology::kCompTileW * 2ull);                   // 64 KiB
        L.peak_attn_mla_sel = mla.cursor() - sram_base;
        assert_no_overlap(mla.regions(), usable_base, usable_size, "PrefillMacroSramLayout::AttnMLASel");
    }

    // Phase A_post: Output LoRA (wo_a pair + wo_b -> 12.08 MiB <= 48 MiB!)
    {
        SramBumpAllocator po(usable_base, limit, "pf_attn_post");
        L.o_g_fp8[0] = po.alloc("o_g0_fp8", R * Dsv41Dims::O_GROUP_IN * 1ull);  // 2.00 MiB
        L.o_g_fp8[1] = po.alloc("o_g1_fp8", R * Dsv41Dims::O_GROUP_IN * 1ull);  // 2.00 MiB
        L.o_g_s[0] = po.alloc("o_g0_s", R * 4ull);                              // 2 KiB
        L.o_g_s[1] = po.alloc("o_g1_s", R * 4ull);                              // 2 KiB
        L.woa_raw[0] = po.alloc("woa0_raw", R * Dsv41Dims::O_LORA * 2ull);      // 1.00 MiB
        L.woa_raw[1] = po.alloc("woa1_raw", R * Dsv41Dims::O_LORA * 2ull);      // 1.00 MiB
        L.wob_fp8 = po.alloc("wob_fp8", R * Dsv41Dims::WOB_IN * 1ull);          // 1.00 MiB
        L.wob_s = po.alloc("wob_s", R * 4ull);                                  // 2 KiB
        L.attn_raw = po.alloc("attn_raw", R * Dsv41Dims::H * 2ull);             // 5.00 MiB
        L.peak_attn_post = po.cursor() - sram_base;
        assert_no_overlap(po.regions(), usable_base, usable_size, "PrefillMacroSramLayout::AttnPost");
    }

    // Phase B_moe: 45 MiB RMW-SRAM Routed FP4 MoE (3 x 11.25 MiB FP8 weight slots + cap <= 256 activations -> 40.38 MiB!)
    {
        constexpr uint64_t C = kMoeCapMax;  // 256
        SramBumpAllocator moe(usable_base, limit, "pf_ffn_moe");
        L.rmw_slot[0] = moe.alloc("rmw_w13_gate", kRmwSlotBytes);                    // 11.25 MiB
        L.rmw_slot[1] = moe.alloc("rmw_w13_up", kRmwSlotBytes);                      // 11.25 MiB
        L.rmw_slot[2] = moe.alloc("rmw_w2", kRmwSlotBytes);                          // 11.25 MiB
        L.moe_x_tile = moe.alloc("moe_x_tile", C * Dsv41Dims::H * 1ull);             // 1.25 MiB
        L.moe_xs_tile = moe.alloc("moe_xs_tile", C * 4ull);                          // 1 KiB
        L.moe_g_raw = moe.alloc("moe_g_raw", C * Dsv41Dims::MOE_I * 2ull);           // 1.125 MiB
        L.moe_u_raw = moe.alloc("moe_u_raw", C * Dsv41Dims::MOE_I * 2ull);           // 1.125 MiB
        L.moe_hq_tile = moe.alloc("moe_hq_tile", C * Dsv41Dims::MOE_I * 1ull);       // 0.5625 MiB
        L.moe_hs_tile = moe.alloc("moe_hs_tile", C * 4ull);                          // 1 KiB
        L.moe_out_raw = moe.alloc("moe_out_raw", C * Dsv41Dims::H * 2ull);           // 2.50 MiB
        L.peak_ffn_moe = moe.cursor() - sram_base;
        assert_no_overlap(moe.regions(), usable_base, usable_size, "PrefillMacroSramLayout::FFNMoE");
    }

    L.total_peak = std::max({L.peak_engram,
                             L.peak_attn_q,
                             L.peak_attn_comp,
                             L.peak_attn_mla,
                             L.peak_attn_mla_sel,
                             L.peak_attn_post,
                             L.peak_ffn_prep,
                             L.peak_ffn_moe,
                             L.peak_mtp_seed});
    if (L.total_peak > cap) {
        throw std::runtime_error("PrefillMacroSramLayout: total peak exceeds 48 MiB Gaudi2 SRAM!");
    }
    return L;
}

std::string PrefillMacroSramLayout::report() const {
    auto mib = [](uint64_t b) { return double(b) / double(1ull << 20); };
    std::ostringstream os;
    os << std::fixed << std::setprecision(2)
       << "PrefillMacroSramLayout(pt=" << kSliceR << ", macro<=" << kMaxMacro << ", base=0x" << std::hex << sram_base
       << std::dec << "): Engram=" << mib(peak_engram) << " MiB | AttnQ=" << mib(peak_attn_q)
       << " MiB | AttnComp=" << mib(peak_attn_comp) << " MiB | AttnMLA=" << mib(peak_attn_mla)
       << " MiB | AttnMLASel=" << mib(peak_attn_mla_sel) << " MiB | AttnPost=" << mib(peak_attn_post)
       << " MiB | FFNPrep=" << mib(peak_ffn_prep) << " MiB | FFNMoE(3x11.25M)=" << mib(peak_ffn_moe)
       << " MiB | MTPSeed=" << mib(peak_mtp_seed) << " MiB | PEAK=" << mib(total_peak) << "/" << mib(sram_size)
       << " MiB";
    return os.str();
}

void Dsv41FullEngine::PrefillRuntimeDeleter::operator()(PrefillMacroRuntime* p) const noexcept {
    delete p;
}

// =============================================================================
// PrefillMacroRuntime Initialization & DirectPlan Builders
// =============================================================================

void Dsv41FullEngine::init_prefill_macro_runtime() {
    auto dir_ok = [&](const char* name) { return fs::is_directory(fs::path(desc_dir_) / name); };
    const char* req_descs[] = {
        "wqa_kv_R512",         "wqb_R512",           "wqb_idx_R512",       "woa_1g_R512",
        "wob_R512",            "router_R512",        "shared_w13_R512",    "shared_w2_R512",
        "engram_wkv_R512",     "comp_wkv_f32_R512",  "comp_wkv_bf16_R512", "idx_wk_R512",
        "idx_wproj_R512",      "mtp_main_proj_R512", "mla_qk_bf16_pfQ64_W256",
        "mla_pv_bf16_pfQ64_W256", "mla_qk_bf16_pfQ64_W512", "mla_pv_bf16_pfQ64_W512",
        "idx_qk_pfQ64_L4096",  "moe_w13_half_cap128", "moe_w2_cap128",
        "moe_w13_half_cap256", "moe_w2_cap256",
    };
    for (const char* d : req_descs) {
        if (!dir_ok(d)) {
            if (rank_ == 0) {
                std::fprintf(stderr,
                             "[dsv41_prefill] note: missing MME template '%s' in %s -> macro prefill disabled\n",
                             d,
                             desc_dir_.c_str());
            }
            return;
        }
    }

    std::unique_ptr<PrefillMacroRuntime, PrefillRuntimeDeleter> pf(new PrefillMacroRuntime());
    pf->sram = PrefillMacroSramLayout::build(rt_->sram_base(), rt_->sram_size());
    const auto& S = pf->sram;
    constexpr uint32_t R = PrefillMacroSramLayout::kSliceR;      // 512
    constexpr uint32_t M = PrefillMacroSramLayout::kMaxMacro;    // 4096

    auto load = [&](const char* name) { return MmeTemplate::load_dir((fs::path(desc_dir_) / name).string()); };
    pf->wqa_kv = load("wqa_kv_R512");
    pf->wqb = load("wqb_R512");
    pf->wqb_idx = load("wqb_idx_R512");
    pf->woa_1g = load("woa_1g_R512");
    pf->wob = load("wob_R512");
    pf->router = load("router_R512");
    pf->shared_w13 = load("shared_w13_R512");
    pf->shared_w2 = load("shared_w2_R512");
    pf->engram_wkv = load("engram_wkv_R512");
    pf->comp_wkv_f32 = load("comp_wkv_f32_R512");
    pf->comp_wkv_bf16 = load("comp_wkv_bf16_R512");
    pf->idx_wk = load("idx_wk_R512");
    pf->idx_wproj = load("idx_wproj_R512");
    pf->mtp_main_proj = load("mtp_main_proj_R512");
    pf->mla_qk_w256 = load("mla_qk_bf16_pfQ64_W256");
    pf->mla_pv_w256 = load("mla_pv_bf16_pfQ64_W256");
    pf->mla_qk_w512 = load("mla_qk_bf16_pfQ64_W512");
    pf->mla_pv_w512 = load("mla_pv_bf16_pfQ64_W512");
    pf->idx_qk_l4096 = load("idx_qk_pfQ64_L4096");
    pf->moe_w13_128 = load("moe_w13_half_cap128");
    pf->moe_w2_128 = load("moe_w2_cap128");
    pf->moe_w13_256 = load("moe_w13_half_cap256");
    pf->moe_w2_256 = load("moe_w2_cap256");

    // Optional Speedup MME templates & runtime controls
    pf->moe_bf16_acc = pf_env_flag("EP4_DIRECT_PREFILL_MOE_BF16_ACC");
    pf->prof_enabled = pf_env_flag("EP4_DIRECT_PREFILL_PROF");
    const bool disable_hc_mme =
        pf_env_flag("EP4_DIRECT_PREFILL_HC_F32") || (std::getenv("EP4_DIRECT_HC_MODE0") != nullptr);

    if (!disable_hc_mme && dir_ok("hc_proj_bf16_R512")) {
        if (has_hc_fn_bf16_) {
            pf->hc_proj_bf16 = load("hc_proj_bf16_R512");
            pf->hc_attn_fn_bf16_base = hc_attn_fn_bf16_hbm_.addr();
            pf->hc_ffn_fn_bf16_base = hc_ffn_fn_bf16_hbm_.addr();
            pf->has_hc_proj_mme = true;
        } else if (loader_) {
            const uint32_t nl = static_cast<uint32_t>(resident_.weights.layers.size());
            constexpr size_t kElemsPerLayer = size_t(24u) * 4u * Dsv41Dims::H;  // 491,520
            bool all_hc_ok = (nl > 0u);
            for (uint32_t li = 0; li < nl && all_hc_ok; ++li) {
                const auto* ea = loader_->find_entry("layers." + std::to_string(li) + ".hc_attn_fn");
                const auto* ef = loader_->find_entry("layers." + std::to_string(li) + ".hc_ffn_fn");
                if (!ea || !ef || ea->nbytes != kElemsPerLayer * sizeof(float) ||
                    ef->nbytes != kElemsPerLayer * sizeof(float)) {
                    all_hc_ok = false;
                }
            }
            if (all_hc_ok) {
                pf->hc_proj_bf16 = load("hc_proj_bf16_R512");
                const uint64_t tot_bytes = uint64_t(nl) * PrefillMacroRuntime::kHcFnLayerBytes;
                const synDeviceId dev_hc = rt_->device_id();
                const uint64_t aligned_hc = align_up_pf(tot_bytes, 4096ull);
                pf->hc_attn_fn_bf16_hbm = DeviceMem(dev_hc, aligned_hc);
                pf->hc_ffn_fn_bf16_hbm = DeviceMem(dev_hc, aligned_hc);
                total_hbm_allocated_ += 2ull * aligned_hc;

                std::vector<uint16_t> attn_bf16(size_t(nl) * kElemsPerLayer);
                std::vector<uint16_t> ffn_bf16(size_t(nl) * kElemsPerLayer);
                for (uint32_t li = 0; li < nl; ++li) {
                    const auto* sa = static_cast<const float*>(loader_->host_ptr("layers." + std::to_string(li) + ".hc_attn_fn"));
                    const auto* sf = static_cast<const float*>(loader_->host_ptr("layers." + std::to_string(li) + ".hc_ffn_fn"));
                    uint16_t* da = attn_bf16.data() + size_t(li) * kElemsPerLayer;
                    uint16_t* df = ffn_bf16.data() + size_t(li) * kElemsPerLayer;
                    for (size_t k = 0; k < kElemsPerLayer; ++k) {
                        da[k] = pf_f32_to_bf16_rne(sa[k]);
                        df[k] = pf_f32_to_bf16_rne(sf[k]);
                    }
                }
                const std::array<DirectRuntime::UploadSpan, 2> hc_ups = {{
                    {attn_bf16.data(), pf->hc_attn_fn_bf16_hbm.addr(), tot_bytes},
                    {ffn_bf16.data(), pf->hc_ffn_fn_bf16_hbm.addr(), tot_bytes},
                }};
                rt_->upload_batch_sync(hc_ups);
                pf->hc_attn_fn_bf16_base = pf->hc_attn_fn_bf16_hbm.addr();
                pf->hc_ffn_fn_bf16_base = pf->hc_ffn_fn_bf16_hbm.addr();
                pf->has_hc_proj_mme = true;
            }
        }
    }
    if (dir_ok("mla_sel_qk_bf16_R64_W512") && dir_ok("mla_sel_pv_bf16_R64_W512")) {
        pf->mla_sel_qk_r64 = load("mla_sel_qk_bf16_R64_W512");
        pf->mla_sel_pv_r64 = load("mla_sel_pv_bf16_R64_W512");
        pf->has_sel_pf64 = true;
    }
    if (dir_ok("moe_w13_full_cap8") && dir_ok("moe_w2_cap8") && dir_ok("moe_w13_full_cap32")) {
        pf->moe_w13_full_8 = load("moe_w13_full_cap8");
        pf->moe_w2_8 = load("moe_w2_cap8");
        pf->moe_w13_full_32 = load("moe_w13_full_cap32");
        pf->has_moe_cap8 = true;
    }
    if (dir_ok("moe_w13_half_cap8")) {
        pf->moe_w13_half_8 = load("moe_w13_half_cap8");
        pf->has_moe_half_cap8 = true;
    }
    if (dir_ok("moe_w13_half_cap32") && dir_ok("moe_w2_cap32")) {
        pf->moe_w13_32 = load("moe_w13_half_cap32");
        pf->moe_w2_32 = load("moe_w2_cap32");
        pf->has_moe_cap32 = true;
    }
    if (dir_ok("moe_w13_half_cap64") && dir_ok("moe_w2_cap64")) {
        pf->moe_w13_64 = load("moe_w13_half_cap64");
        pf->moe_w2_64 = load("moe_w2_cap64");
        pf->has_moe_cap64 = true;
    }

    // Allocate HBM buffers (~316 MiB on 1-card, ~356 MiB on 4-card)
    const synDeviceId dev = rt_->device_id();
    auto alloc = [&](uint64_t bytes) -> DeviceMem {
        const uint64_t aligned = align_up_pf(std::max<uint64_t>(bytes, 4096ull), 4096ull);
        total_hbm_allocated_ += aligned;
        return DeviceMem(dev, aligned);
    };

    pf->max_idx_chunks =
        std::max<uint32_t>(1u, (comp_cap_per_pool_[3] + Dsv41Topology::kIdxChunkL - 1u) / Dsv41Topology::kIdxChunkL);
    pf->max_idx_L = pf->max_idx_chunks * Dsv41Topology::kIdxChunkL;

    pf->x_res_hbm = alloc(uint64_t(M) * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull);
    pf->pre_mix_hbm = alloc(uint64_t(M) * Dsv41Dims::HC_MULT * 4ull);
    pf->attn_hc_pre_hbm = alloc(uint64_t(M) * Dsv41Dims::HC_MULT * 4ull);
    pf->attn_hc_post_hbm = alloc(uint64_t(M) * Dsv41Dims::HC_MULT * 4ull);
    pf->attn_hc_comb_hbm = alloc(uint64_t(M) * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull);
    pf->ffn_hc_post_hbm = alloc(uint64_t(M) * Dsv41Dims::HC_MULT * 4ull);
    pf->ffn_hc_comb_hbm = alloc(uint64_t(M) * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull);
    if (!pf->moe_bf16_acc) {
        pf->comm_acc_f32_hbm = alloc(uint64_t(M) * Dsv41Dims::H * 4ull);
    }
    pf->comm_send_hbm = alloc(uint64_t(M) * Dsv41Dims::H * 2ull);
    if (world_size_ > 1u) {
        pf->comm_recv_hbm = alloc(uint64_t(M) * Dsv41Dims::H * 2ull);
    }
    for (uint32_t t = 0; t < 3u; ++t) {
        pf->target_h_hbm[t] = alloc(2ull * uint64_t(R) * Dsv41Dims::H * 2ull);
    }
    pf->ffn_x_fp8_hbm = alloc(uint64_t(M) * Dsv41Dims::H * 1ull);
    pf->ffn_x_scale_hbm = alloc(uint64_t(M) * 4ull);
    pf->topk_idx_hbm = alloc(uint64_t(M) * Dsv41Dims::TOPK * 4ull);
    pf->topk_w_hbm = alloc(uint64_t(M) * Dsv41Dims::TOPK * 4ull);
    pf->idx_topk_all_hbm = alloc(uint64_t(M) * Dsv41Topology::kCompTileW * 4ull);

    pf->tok_ids_hbm = alloc(uint64_t(M) * 4ull);
    pf->rope_pos_hbm = alloc(uint64_t(M) * 4ull);
    pf->comp_pos_hbm = alloc(uint64_t(M) * 4ull);
    pf->win_lin_slots_hbm = alloc(uint64_t(M) * 2ull * 4ull);
    pf->comp_gpos_r2_hbm = alloc(uint64_t(M) * 4ull);
    pf->comp_slots_r2_hbm = alloc(uint64_t(M) * 2ull * 4ull);
    pf->comp_slots_r1_hbm = alloc(uint64_t(M) * 2ull * 4ull);
    pf->comp_lat_slots_r2_hbm = alloc(uint64_t(M) * 2ull * 4ull);
    pf->comp_lat_slots_r1_hbm = alloc(uint64_t(M) * 2ull * 4ull);
    pf->mtp_kv_slots_hbm = alloc(uint64_t(M) * 2ull * 4ull);
    pf->win_mask_hbm = alloc(uint64_t(M) * Dsv41Topology::kWindowBufCap * 2ull);
    pf->sel_win_mask_hbm = alloc(uint64_t(M) * Dsv41Topology::kWindowBufCap * 2ull);
    pf->comp_mask_r2_hbm = alloc(uint64_t(M) * Dsv41Topology::kCompTileW * 2ull);
    pf->comp_mask_r1_hbm = alloc(uint64_t(M) * Dsv41Topology::kCompTileW * 2ull);
    pf->win_g_src_idx_hbm = alloc(uint64_t(kMaxSlices) * 256ull * 4ull);
    pf->win_g_dst_idx_hbm = alloc(uint64_t(kMaxSlices) * 256ull * 4ull);
    pf->win_s_src_idx_hbm = alloc(uint64_t(kMaxSlices) * 256ull * 4ull);
    pf->win_s_dst_idx_hbm = alloc(uint64_t(kMaxSlices) * 256ull * 4ull);

    pf->win_lin_kv_hbm = alloc(uint64_t(PrefillMacroSramLayout::kWinLinCap) * Dsv41Dims::KV_DIM * 2ull);
    pf->q_all_hbm = alloc(uint64_t(R) * Dsv41Dims::QB_DIM * 2ull);
    pf->o_bf16_hbm = alloc(uint64_t(R) * Dsv41Dims::QB_DIM * 2ull);
    pf->idx_q_hbm = alloc(uint64_t(R) * Dsv41Dims::IDX_Q_DIM * 2ull);
    pf->idx_w_hbm = alloc(uint64_t(R) * Dsv41Topology::kIdxHeads * 2ull);
    pf->idx_dots_hbm =
        alloc(uint64_t(PrefillMacroSramLayout::kQTile) * Dsv41Topology::kIdxHeads * Dsv41Topology::kIdxChunkL * 2ull);
    pf->idx_scores_hbm = alloc(uint64_t(PrefillMacroSramLayout::kQTile) * uint64_t(pf->max_idx_L) * 2ull);
    pf->idx_meta_hbm =
        alloc(uint64_t(PrefillMacroSramLayout::kQTile) * uint64_t(dk::k6_threshold_emit::metadata_cols(pf->max_idx_L)) * 4ull);
    pf->idx_chunk_vlen_hbm = alloc(uint64_t(kMaxSlices) * uint64_t(pf->max_idx_chunks) * 64ull * 4ull);
    pf->idx_total_vlen_hbm = alloc(uint64_t(kMaxSlices) * 64ull * 4ull);
    pf->zero_batch_idx_hbm = alloc(uint64_t(R) * 4ull);
    pf->engram_packed_hbm = alloc(uint64_t(R) * EngramDims::kHashCols * EngramDims::kPackedRowBytes);
    pf->engram_tok_mask_hbm = alloc(uint64_t(R) * 4ull);

    if (pf->has_moe_cap32) {
        pf->moe32_e_sel_hbm = alloc(uint64_t(kMoe32Wave) * 256ull);
        pf->moe32_tok_idx_hbm = alloc(uint64_t(kMoe32Wave) * 32ull * 4ull);
        pf->moe32_tok_w_hbm = alloc(uint64_t(kMoe32Wave) * 32ull * 4ull);
    }
    if (pf->has_moe_cap64) {
        pf->moe64_e_sel_hbm = alloc(uint64_t(kMoe64Wave) * 256ull);
        pf->moe64_tok_idx_hbm = alloc(uint64_t(kMoe64Wave) * 64ull * 4ull);
        pf->moe64_tok_w_hbm = alloc(uint64_t(kMoe64Wave) * 64ull * 4ull);
    }
    pf->moe128_e_sel_hbm = alloc(uint64_t(kMoe128Wave) * 256ull);
    pf->moe128_tok_idx_hbm = alloc(uint64_t(kMoe128Wave) * 128ull * 4ull);
    pf->moe128_tok_w_hbm = alloc(uint64_t(kMoe128Wave) * 128ull * 4ull);
    pf->moe256_e_sel_hbm = alloc(uint64_t(kMoe256Wave) * 256ull);
    pf->moe256_tok_idx_hbm = alloc(uint64_t(kMoe256Wave) * 256ull * 4ull);
    pf->moe256_tok_w_hbm = alloc(uint64_t(kMoe256Wave) * 256ull * 4ull);

    // Optional Cached FP8 Selected-KV HBM Cache (1.00 GiB + 4 MiB; gated by EP4_DIRECT_PREFILL_SEL_FP8 != 0 & 92 GiB HBM cap!)
    if (pf_env_flag_default_true("EP4_DIRECT_PREFILL_SEL_FP8") &&
        dir_ok("mla_sel_qk_f8_R64_W512") && dir_ok("mla_sel_pv_f8_R64_W512") &&
        total_hbm_allocated_ + (1100ull << 20) <= (92ull << 30)) {
        pf->mla_sel_qk_f8_r64 = load("mla_sel_qk_f8_R64_W512");
        pf->mla_sel_pv_f8_r64 = load("mla_sel_pv_f8_R64_W512");
        pf->sel_kv_f8_hbm = alloc(uint64_t(M) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 1ull);
        pf->sel_mask_all_hbm = alloc(uint64_t(M) * Dsv41Topology::kCompTileW * 2ull);
        pf->has_sel_pf64_f8 = true;
    }

    // Zero-initialize zero_batch_idx_hbm, win_lin_kv_hbm, and o_bf16_hbm once (guarantees finite padding rows!)
    {
        std::vector<int32_t> zeros_i32(R, 0);
        std::vector<uint16_t> zeros_win(size_t(PrefillMacroSramLayout::kWinLinCap) * Dsv41Dims::KV_DIM, 0u);
        std::vector<uint16_t> zeros_o(size_t(R) * Dsv41Dims::QB_DIM, 0u);
        const std::array<DirectRuntime::UploadSpan, 3> z_ups = {{
            {zeros_i32.data(), pf->zero_batch_idx_hbm.addr(), zeros_i32.size() * sizeof(int32_t)},
            {zeros_win.data(), pf->win_lin_kv_hbm.addr(), zeros_win.size() * sizeof(uint16_t)},
            {zeros_o.data(), pf->o_bf16_hbm.addr(), zeros_o.size() * sizeof(uint16_t)},
        }};
        rt_->upload_batch_sync(z_ups);
    }

    const uint64_t aux_isa = kernels_->get("direct_aux_ops");
    const uint64_t pfm_isa = kernels_->get("direct_prefill_moe");
    const auto& lw0 = resident_.weights.layers.at(0);
    const auto& lw2 = resident_.weights.layers.at(2);
    const auto& lw20 = resident_.weights.layers.at(20);
    const uint64_t pf_comm_recv = pf->comm_recv_addr(world_size_);

    // 1. plan_embed[0..7] (R=512 per slice, 0 patch tags -> all n_slices run in ONE rt_->run_chain!)
    for (uint32_t sl = 0; sl < kMaxSlices; ++sl) {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        const dk::embed_hc_init::Srfs srfs{
            dk::embed_hc_init::kFlagWriteIdentityPreMix | dk::embed_hc_init::kFlagClampOobZero,
            1u,
        };
        const auto sw = srfs.words();
        const std::array<DirectTpcTensor, 4> t = {
            pf_t2(resident_.weights.embed.embed.addr, DType::BF16, Dsv41Dims::H, Dsv41Topology::kVocabSize),
            pf_t1(pf->tok_ids_hbm.addr() + uint64_t(sl) * R * 4ull, DType::I32, R),
            pf_t3(pf->x_res_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull,
                  DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            pf_t2(pf->pre_mix_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull,
                  DType::F32, Dsv41Dims::HC_MULT, R),
        };
        pf_add_spec_tpc(*p,
                        kernels_->get(dk::embed_hc_init::kSpec),
                        dk::embed_hc_init::kSpec,
                        t,
                        sw,
                        dk::embed_hc_init::grid(R, 1u),
                        -1,
                        0,
                        -1);
        p->prepare();
        pf->plan_embed[sl] = std::move(p);
    }

    // 2. plan_engram[0..1] (L1, L14; R=512, slice-patchable x_res)
    for (uint32_t ei = 0; ei < 2u; ++ei) {
        const uint32_t lid = (ei == 0) ? 1u : 14u;
        const auto& lw = resident_.weights.layers.at(lid);
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        const int s_dec = sb.alloc();
        {
            const uint32_t n_rows = R * EngramDims::kHashCols;
            const std::array<DirectTpcTensor, 3> t = {
                pf_t2(pf->engram_packed_hbm.addr(), DType::U8, EngramDims::kPackedRowBytes, n_rows),
                pf_t1(engram_lut_hbm_.addr(), DType::I32, 256u),
                pf_t2(S.eng_dec, DType::BF16, EngramDims::kHeadDim, n_rows),
            };
            const dk::engram_decode::Srfs srfs{};
            const auto sw = srfs.words();
            sb.add(s_dec,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::engram_decode::kSpec),
                                   dk::engram_decode::kSpec,
                                   t,
                                   sw,
                                   dk::engram_decode::grid(n_rows),
                                   -1,
                                   0,
                                   s_dec));
        }

        const int s_q = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> t = {
                pf_t2(S.eng_dec, DType::BF16, EngramDims::kConcatDim, R),
                pf_t2(S.eng_fp8, DType::F8, EngramDims::kConcatDim, R),
                pf_t2(S.eng_s, DType::F32, 1u, R),
                pf_t1(pf->engram_tok_mask_hbm.addr(), DType::I32, R),
                pf_t1(pf->engram_tok_mask_hbm.addr(), DType::I32, R),
                pf_t1(pf->engram_tok_mask_hbm.addr(), DType::I32, R),
                pf_t1(pf->engram_tok_mask_hbm.addr(), DType::I32, R),
            };
            const std::array<uint32_t, 2> srfs = {1u /*quant*/, 1u /*pow2*/};
            p->add_tpc(aux_isa, t, srfs, R, active_tpc_pf(R), s_dec, sb.get(s_dec), s_q, 0xf, {}, {}, 0);
            sb.add(s_q, active_tpc_pf(R));
        }

        const int s_wkv = sb.alloc();
        p->add_mme(pf->engram_wkv, S.eng_fp8, lw.engram_wkv.w.addr, S.eng_wkv_raw, 0, s_q, sb.get(s_q), s_wkv);
        sb.add(s_wkv, pf->engram_wkv.signal_count);

        {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t3(pf->x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(S.eng_wkv_raw, DType::BF16, EngramDims::kWkvOutDim, R),
                pf_t2(lw.engram_q.addr, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT),
                pf_t2(lw.engram_k.addr, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT),
                pf_t2(S.eng_s, DType::F32, 1u, R),
                pf_t1(lw.engram_wkv.s_interleaved.addr, DType::F32, EngramDims::kWkvOutDim),
                pf_t1(pf->engram_tok_mask_hbm.addr(), DType::I32, R),
                pf_t3(pf->x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            };
            const std::array<int, 8> tags = {PTAG_X_RES, -1, -1, -1, -1, -1, -1, PTAG_X_RES};
            const dk::engram_gate::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                dk::dsv41::kEngramClamp,
                dk::dsv41::kEngramInvSqrtD,
                dk::engram_gate::kFlagFoldWkvDq | dk::engram_gate::kFlagUseTokenMask,
            };
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::engram_gate::kSpec),
                            dk::engram_gate::kSpec,
                            t,
                            sw,
                            dk::engram_gate::grid(R),
                            s_wkv,
                            sb.get(s_wkv),
                            -1,
                            tags);
        }
        p->prepare();
        pf->plan_engram[ei] = std::move(p);
    }

    // 3. plan_target_capture (L37/38/39 tail slices only, direct_aux_ops Mode 4)
    {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        const std::array<DirectTpcTensor, 7> t = {
            pf_t3(pf->x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            pf_t2(pf->target_h_hbm[0].addr(), DType::BF16, Dsv41Dims::H, R),
            pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
            pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
            pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
            pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
            pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
        };
        const std::array<int, 7> tags = {PTAG_X_RES, PTAG_TARGET_H0, -1, -1, -1, -1, -1};
        const std::array<uint32_t, 2> srfs = {4u /*hc_mean*/, 0u};
        p->add_tpc(aux_isa, t, srfs, R, active_tpc_pf(R), -1, 0, -1, 0xf, tags, {}, 0);
        p->prepare();
        pf->plan_target_capture = std::move(p);
    }

    // 4. plan_win_gather (Ring[256] -> Lin[768]) & plan_win_scatter (Lin[768] -> Ring[256]) via direct_prefill_moe Mode 0
    auto build_win_copy = [&](uint32_t src_cap, uint32_t dst_cap, uint64_t def_src, uint64_t def_dst,
                              int src_tag, int dst_tag) -> std::unique_ptr<DirectPlan> {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        constexpr uint32_t kN = 256u;
        const std::array<DirectTpcTensor, 8> t = {
            pf_t2(def_src, DType::BF16, Dsv41Dims::KV_DIM, src_cap),
            pf_t2(def_dst, DType::BF16, Dsv41Dims::KV_DIM, dst_cap),
            pf_t1(pf->win_g_src_idx_hbm.addr(), DType::I32, kN),
            pf_t1(pf->win_g_dst_idx_hbm.addr(), DType::I32, kN),
            pf_t1(pf->win_g_src_idx_hbm.addr(), DType::I32, kN),
            pf_t1(pf->win_g_src_idx_hbm.addr(), DType::I32, kN),
            pf_t1(pf->win_g_src_idx_hbm.addr(), DType::I32, kN),
            pf_t1(pf->win_g_src_idx_hbm.addr(), DType::I32, kN),
        };
        const std::array<int, 8> tags = {src_tag, dst_tag, PTAG_WIN_COPY_SRC_IDX, PTAG_WIN_COPY_DST_IDX, -1, -1, -1, -1};
        const std::array<uint32_t, 2> srfs = {0u /*mode=0*/, dk::f32_bits(0.0f)};
        p->add_tpc(pfm_isa, t, srfs, kN, active_tpc_pf(kN), -1, 0, -1, 0xf, tags, {}, 0);
        p->prepare();
        return p;
    };
    pf->plan_win_gather = build_win_copy(Dsv41Topology::kWindowBufCap,
                                         PrefillMacroSramLayout::kWinLinCap,
                                         backbone_win_slot_addr(0u, 0),
                                         pf->win_lin_kv_hbm.addr(),
                                         PTAG_WIN_COPY_SRC_KV,
                                         -1);
    pf->plan_win_scatter = build_win_copy(PrefillMacroSramLayout::kWinLinCap,
                                          Dsv41Topology::kWindowBufCap,
                                          pf->win_lin_kv_hbm.addr(),
                                          backbone_win_slot_addr(0u, 0),
                                          -1,
                                          PTAG_WIN_COPY_DST_KV);

    // 5. Four reusable Layer/Slice-Patchable Pre-MLA Attention Plans (R = 512):
    //    (a) plain (L0,L1, non-idx layers), (b) idx (L24,L28,L32,L36),
    //    (c) kv_r2 (L2,L8,L14),            (d) kv_r1 (L20)
    auto build_attn_pre_variant = [&](bool is_idx_src, bool is_kv_src, uint32_t ratio) -> std::unique_ptr<DirectPlan> {
        const auto& def_lw = is_kv_src ? ((ratio == 2) ? lw2 : lw20) : (is_idx_src ? lw20 : lw0);
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        // 5.1 Decoupled Step 0: TPC hc_pre_rmsnorm_fp8 (wait=-1 -> sig=s_norm) || MME hc_proj_bf16 (wait=-1 -> sig=s_hcp)!
        //     `s_norm` reads `pre_mix_hbm` (from embed or L-1 ffn_sinkhorn), NEVER `attn_hc_*`, so both run in parallel!
        const int s_norm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t3(pf->x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(pf->pre_mix_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t1(def_lw.attn_norm.addr, DType::BF16, Dsv41Dims::H),
                pf_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
                pf_t2(S.x_scale, DType::F32, 1u, R),
            };
            const std::array<int, 6> tags = {PTAG_X_RES, PTAG_PRE_MIX, PTAG_ATTN_NORM, -1, -1, -1};
            const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::H),
                dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
            };
            const auto sw = srfs.words();
            sb.add(s_norm,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec),
                                   dk::hc_pre_rmsnorm_fp8::kSpec,
                                   t,
                                   sw,
                                   dk::hc_pre_rmsnorm_fp8::grid(R),
                                   -1,
                                   0,
                                   s_norm,
                                   tags));
        }

        int s_hcp = -1;
        if (pf->has_hc_proj_mme) {
            s_hcp = sb.alloc();
            p->add_mme(pf->hc_proj_bf16,
                       pf->x_res_hbm.addr(),
                       pf->hc_attn_fn_bf16_addr(0u),
                       S.hc_raw_mixes,
                       0,
                       -1,
                       0,
                       s_hcp,
                       {PTAG_X_RES, PTAG_HC_ATTN_FN_BF16, -1, -1});
            sb.add(s_hcp, pf->hc_proj_bf16.signal_count);
        }

        // 5.2 wqa_kv MME (+ optional idx_wproj MME on index sources) gated by s_norm
        const int s_qakv_mme = sb.alloc();
        p->add_mme(pf->wqa_kv,
                   S.x_fp8,
                   def_lw.qa_kv.w.addr,
                   S.qa_kv_raw,
                   0,
                   s_norm,
                   sb.get(s_norm),
                   s_qakv_mme,
                   {-1, PTAG_QA_KV_W, -1, -1});
        sb.add(s_qakv_mme, pf->wqa_kv.signal_count);
        if (is_idx_src) {
            p->add_mme(pf->idx_wproj,
                       S.x_norm,
                       def_lw.idx_weights_proj.addr,
                       pf->idx_w_hbm.addr(),
                       0,
                       s_norm,
                       sb.get(s_norm),
                       s_qakv_mme,
                       {-1, PTAG_IDX_WPROJ, -1, -1});
            sb.add(s_qakv_mme, pf->idx_wproj.signal_count);
        }

        // 5.3 Dynamic mHC Attn Sinkhorn (sig=-1, overlapped on TPC behind wqa_kv MME!
        //     Emitted strictly before qakv_dq(wait=s_qakv_mme) since hc_proj precedes wqa_kv on MME -> s_hcp < s_qakv_mme!)
        if (pf->has_hc_proj_mme) {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t3(pf->x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(def_lw.hc_attn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
                pf_t2(S.hc_raw_mixes, DType::F32, 24u, R),
                pf_t1(def_lw.hc_attn_scale.addr, DType::F32, 3u),
                pf_t1(def_lw.hc_attn_base.addr, DType::F32, 24u),
                pf_t2(pf->attn_hc_pre_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t2(pf->attn_hc_post_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t3(pf->attn_hc_comb_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            };
            const std::array<int, 8> tags = {
                PTAG_X_RES,       -1,               -1,               PTAG_HC_ATTN_SCALE,
                PTAG_HC_ATTN_BASE, PTAG_ATTN_HC_PRE, PTAG_ATTN_HC_POST, PTAG_ATTN_HC_COMB,
            };
            dk::hc_sinkhorn::Srfs srfs{};
            srfs.flags = dk::hc_sinkhorn::kFlagUsePrecompMixes;
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::hc_sinkhorn::kSpec),
                            dk::hc_sinkhorn::kSpec,
                            t,
                            sw,
                            dk::hc_sinkhorn::grid(R),
                            s_hcp,
                            sb.get(s_hcp),
                            -1,
                            tags);
        } else {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t3(pf->x_res_hbm.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(def_lw.hc_attn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
                pf_t2(pf->attn_hc_pre_hbm.addr(), DType::F32, 24u, R),
                pf_t1(def_lw.hc_attn_scale.addr, DType::F32, 3u),
                pf_t1(def_lw.hc_attn_base.addr, DType::F32, 24u),
                pf_t2(pf->attn_hc_pre_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t2(pf->attn_hc_post_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t3(pf->attn_hc_comb_hbm.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            };
            const std::array<int, 8> tags = {
                PTAG_X_RES,       PTAG_HC_ATTN_FN,   -1,               PTAG_HC_ATTN_SCALE,
                PTAG_HC_ATTN_BASE, PTAG_ATTN_HC_PRE, PTAG_ATTN_HC_POST, PTAG_ATTN_HC_COMB,
            };
            const dk::hc_sinkhorn::Srfs srfs{};
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::hc_sinkhorn::kSpec),
                            dk::hc_sinkhorn::kSpec,
                            t,
                            sw,
                            dk::hc_sinkhorn::grid(R),
                            -1,
                            0,
                            -1,
                            tags);
        }

        // 5.4 wqa_kv dequant -> q_norm -> wqb(_idx) -> dq -> [split if idx_src]
        const int s_qakv_dq = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                pf_t2(S.x_scale, DType::F32, 1u, R),
                pf_t1(def_lw.qa_kv.s_interleaved.addr, DType::F32, Dsv41Dims::QA_KV_DIM),
                pf_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                pf_t2(S.qa_kv_dq, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
            };
            const std::array<int, 5> tags = {-1, -1, PTAG_QA_KV_S, -1, -1};
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
            const auto sw = srfs.words();
            sb.add(s_qakv_dq,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                                   dk::fp8_dq_add_bf16::kSpec,
                                   t,
                                   sw,
                                   dk::fp8_dq_add_bf16::grid(R, 1u),
                                   s_qakv_mme,
                                   sb.get(s_qakv_mme),
                                   s_qakv_dq,
                                   tags));
        }

        const int s_qnorm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S.qa_kv_dq, DType::BF16, Dsv41Dims::Q_LORA, R, Dsv41Dims::QA_KV_DIM),
                pf_t1(def_lw.q_norm.addr, DType::BF16, Dsv41Dims::Q_LORA),
                pf_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::Q_LORA, R),
                pf_t2(S.qr_fp8, DType::F8, Dsv41Dims::Q_LORA, R),
                pf_t2(S.qr_s, DType::F32, 1u, R),
            };
            const std::array<int, 5> tags = {-1, PTAG_Q_NORM, -1, -1, -1};
            const dk::rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::Q_LORA),
                dk::rmsnorm_fp8::kFlagUsePow2,
            };
            const auto sw = srfs.words();
            sb.add(s_qnorm,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::rmsnorm_fp8::kSpec),
                                   dk::rmsnorm_fp8::kSpec,
                                   t,
                                   sw,
                                   dk::rmsnorm_fp8::grid(R),
                                   s_qakv_dq,
                                   sb.get(s_qakv_dq),
                                   s_qnorm,
                                   tags));
        }

        const uint32_t qb_cols = is_idx_src ? (Dsv41Dims::QB_DIM + Dsv41Dims::IDX_Q_DIM) : Dsv41Dims::QB_DIM;
        const MmeTemplate& qb_tmpl = is_idx_src ? pf->wqb_idx : pf->wqb;
        const int s_qb_mme = sb.alloc();
        p->add_mme(qb_tmpl,
                   S.qr_fp8,
                   def_lw.qb.w.addr,
                   S.q_raw,
                   0,
                   s_qnorm,
                   sb.get(s_qnorm),
                   s_qb_mme,
                   {-1, PTAG_QB_W, -1, -1});
        sb.add(s_qb_mme, qb_tmpl.signal_count);

        const int s_qb_dq = sb.alloc();
        {
            const uint64_t dq_dst = is_idx_src ? S.q_dq_full : pf->q_all_hbm.addr();
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S.q_raw, DType::BF16, qb_cols, R),
                pf_t2(S.qr_s, DType::F32, 1u, R),
                pf_t1(def_lw.qb.s_interleaved.addr, DType::F32, qb_cols),
                pf_t2(S.q_raw, DType::BF16, qb_cols, R),
                pf_t2(dq_dst, DType::BF16, qb_cols, R),
            };
            const std::array<int, 5> tags = {-1, -1, PTAG_QB_S, -1, -1};
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
            const auto sw = srfs.words();
            sb.add(s_qb_dq,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                                   dk::fp8_dq_add_bf16::kSpec,
                                   t,
                                   sw,
                                   dk::fp8_dq_add_bf16::grid(R, 1u),
                                   s_qb_mme,
                                   sb.get(s_qb_mme),
                                   s_qb_dq,
                                   tags));
        }

        int s_q_ready = s_qb_dq;
        if (is_idx_src) {
            s_q_ready = sb.alloc();
            const std::array<DirectTpcTensor, 7> t = {
                pf_t2(S.q_dq_full, DType::BF16, qb_cols, R),
                pf_t2(pf->q_all_hbm.addr(), DType::BF16, Dsv41Dims::QB_DIM, R),
                pf_t2(pf->idx_q_hbm.addr(), DType::BF16, Dsv41Dims::IDX_Q_DIM, R),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
            };
            const std::array<uint32_t, 2> srfs = {2u /*split_qb*/, 0u};
            p->add_tpc(aux_isa, t, srfs, R, active_tpc_pf(R), s_qb_dq, sb.get(s_qb_dq), s_q_ready, 0xf, {}, {}, 0);
            sb.add(s_q_ready, active_tpc_pf(R));
        }

        // 5.5 Q RoPE + Window KV RMSNorm/RoPE/Scatter linearly into pf->win_lin_kv_hbm [512, 768, 1]!
        //     Only needs to signal s_rope when Phase A_comp will reuse sub_base SRAM (is_kv_src == true).
        const int s_rope = is_kv_src ? sb.alloc() : -1;
        {
            const std::array<DirectTpcTensor, 9> t = {
                pf_t3(pf->q_all_hbm.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                pf_t3(pf->q_all_hbm.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                pf_t2(S.qa_kv_dq + uint64_t(Dsv41Dims::Q_LORA) * 2ull,
                      DType::BF16,
                      Dsv41Dims::KV_DIM,
                      R,
                      Dsv41Dims::QA_KV_DIM),
                pf_t1(def_lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                pf_t3(pf->win_lin_kv_hbm.addr(), DType::BF16, Dsv41Dims::KV_DIM, PrefillMacroSramLayout::kWinLinCap, 1u),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                pf_t2(pf->win_lin_slots_hbm.addr(), DType::I32, 2u, R),
                pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
            };
            const std::array<int, 9> tags = {
                -1, -1, -1, PTAG_KV_NORM, -1, PTAG_ROPE_POS, PTAG_WIN_LIN_SLOTS, PTAG_ROPE_COS, PTAG_ROPE_SIN};
            const dk::mla_rope_kv_scatter::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::mla_rope_kv_scatter::kFlagDoQRope | dk::mla_rope_kv_scatter::kFlagDoKvScatter,
            };
            const auto sw = srfs.words();
            const uint32_t c = pf_add_spec_tpc(*p,
                                               kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                                               dk::mla_rope_kv_scatter::kSpec,
                                               t,
                                               sw,
                                               dk::mla_rope_kv_scatter::grid(R),
                                               s_q_ready,
                                               sb.get(s_q_ready),
                                               s_rope,
                                               tags);
            if (s_rope >= 0) sb.add(s_rope, c);
        }

        // Helper to emit HBM-only idx_q YaRN RoPE in-place (sig=-1, zero SRAM dependency!)
        auto emit_idxq_rope = [&](int wait_sob) {
            const std::array<DirectTpcTensor, 9> t = {
                pf_t3(pf->idx_q_hbm.addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, Dsv41Topology::kIdxHeads, R),
                pf_t3(pf->idx_q_hbm.addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, Dsv41Topology::kIdxHeads, R),
                pf_t2(pf->win_lin_kv_hbm.addr(), DType::BF16, Dsv41Dims::KV_DIM, R),
                pf_t1(def_lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                pf_t3(pf->win_lin_kv_hbm.addr(), DType::BF16, Dsv41Dims::KV_DIM, PrefillMacroSramLayout::kWinLinCap, 1u),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                pf_t2(pf->win_lin_slots_hbm.addr(), DType::I32, 2u, R),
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
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                            dk::mla_rope_kv_scatter::kSpec,
                            t,
                            sw,
                            dk::mla_rope_kv_scatter::grid(R),
                            wait_sob,
                            sb.get(wait_sob),
                            -1,
                            tags);
        };

        // 5.6 Non-KV-source index layers (L24,L28,L32,L36): launch idx_q RoPE immediately after s_q_ready (no s_rope!)
        if (is_idx_src && !is_kv_src) {
            emit_idxq_rope(s_q_ready);
        }

        // 5.7 Optional KV Compressor + Indexer K Update (Phase A_comp: strictly AFTER S.qa_kv_dq reads finish at s_rope!)
        if (is_kv_src) {
            const uint32_t def_pool = (ratio == 2) ? 0u : 3u;
            const uint32_t comp_cap = unit_rows_per_pool_[def_pool];
            int s_lat_ready = -1;
            int s_idxwk = -1;

            if (ratio == 2) {
                const int s_cast = sb.alloc();
                {
                    const std::array<DirectTpcTensor, 7> t = {
                        pf_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                        pf_t2(S.comp_x_f32, DType::F32, Dsv41Dims::H, R),
                        pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                        pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                        pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                        pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                        pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                    };
                    const std::array<uint32_t, 2> srfs = {0u /*bf16->f32*/, 0u};
                    p->add_tpc(aux_isa, t, srfs, R, active_tpc_pf(R), s_rope, sb.get(s_rope), s_cast, 0xf, {}, {}, 0);
                    sb.add(s_cast, active_tpc_pf(R));
                }

                const int s_cproj = sb.alloc();
                p->add_mme(pf->comp_wkv_f32,
                           S.comp_x_f32,
                           def_lw.comp_wkv.addr,
                           S.comp_kv_f32,
                           0,
                           s_cast,
                           sb.get(s_cast),
                           s_cproj,
                           {-1, PTAG_COMP_WKV, -1, -1});
                sb.add(s_cproj, pf->comp_wkv_f32.signal_count);
                p->add_mme(pf->comp_wkv_f32,
                           S.comp_x_f32,
                           def_lw.comp_wgate.addr,
                           S.comp_sc_f32,
                           0,
                           s_cast,
                           sb.get(s_cast),
                           s_cproj,
                           {-1, PTAG_COMP_WGATE, -1, -1});
                sb.add(s_cproj, pf->comp_wkv_f32.signal_count);

                // Overlap idx_q RoPE on TPC behind the two FP32 compressor MME GEMMs (s_cast fires strictly before s_cproj!)
                if (is_idx_src) emit_idxq_rope(s_cast);

                // 24-TPC 2-Stage Ratio-2 KV Compressor (~48x faster than 1-TPC sequential!):
                //   Pass 1 (flags=2, grid {1, R, 1, 1, 1}): 100% READ-ONLY on kv_state/score_state -> writes S.comp_lat_bf16 + S.comp_valid
                //   Pass 2 (flags=4, grid {1, 64, 1, 1, 1}): tail-state scatter to kv_state/score_state, overlapped behind idx_wk MME!
                s_lat_ready = sb.alloc();
                const std::array<DirectTpcTensor, 8> t_comp = {
                    pf_t3(S.comp_kv_f32, DType::F32, Dsv41Dims::KV_DIM, R, 1u),
                    pf_t3(S.comp_sc_f32, DType::F32, Dsv41Dims::KV_DIM, R, 1u),
                    pf_t3(comp_kv_state_hbm_[0].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1u),
                    pf_t3(comp_score_state_hbm_[0].addr(), DType::F32, Dsv41Dims::KV_DIM, Dsv41Topology::kCompStateLen, 1u),
                    pf_t1(def_lw.comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                    pf_t2(pf->comp_pos_hbm.addr(), DType::I32, R, 1u),
                    pf_t3(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R, 1u),
                    pf_t2(S.comp_valid, DType::I32, R, 1u),
                };
                const std::array<int, 8> tags_p1 = {
                    -1, -1, TAG_COMP_KV_STATE, TAG_COMP_SC_STATE, PTAG_COMP_NORM, PTAG_COMP_POS, -1, -1};
                const dk::kv_compress_r2::Srfs srfs_p1{dk::dsv41::kRmsNormEps, Dsv41Topology::kCompStateLen, 2u};
                const auto sw_p1 = srfs_p1.words();
                sb.add(s_lat_ready,
                       pf_add_spec_tpc(*p,
                                       kernels_->get("direct_kv_compress_r2_safe"),
                                       dk::kv_compress_r2::kSpec,
                                       t_comp,
                                       sw_p1,
                                       dk::GridSpec{{1u, R, 1u, 1u, 1u}, 1u, active_tpc_pf(R)},
                                       s_cproj,
                                       sb.get(s_cproj),
                                       s_lat_ready,
                                       tags_p1));

                s_idxwk = sb.alloc();
                p->add_mme(pf->idx_wk,
                           S.comp_lat_bf16,
                           def_lw.idx_wk.addr,
                           S.idx_k_raw,
                           0,
                           s_lat_ready,
                           sb.get(s_lat_ready),
                           s_idxwk,
                           {-1, PTAG_IDX_WK, -1, -1});
                sb.add(s_idxwk, pf->idx_wk.signal_count);

                // Pass 2 (flags=4): waits on s_lat_ready (strictly before s_idxwk -> fence(3) FIFO safe!), overlaps idx_wk MME!
                const std::array<int, 8> tags_p2 = {
                    -1, -1, TAG_COMP_KV_STATE, TAG_COMP_SC_STATE, -1, PTAG_COMP_POS, -1, -1};
                const dk::kv_compress_r2::Srfs srfs_p2{dk::dsv41::kRmsNormEps, Dsv41Topology::kCompStateLen, 4u};
                const auto sw_p2 = srfs_p2.words();
                pf_add_spec_tpc(*p,
                                kernels_->get("direct_kv_compress_r2_safe"),
                                dk::kv_compress_r2::kSpec,
                                t_comp,
                                sw_p2,
                                dk::GridSpec{{1u, Dsv41Topology::kCompStateLen, 1u, 1u, 1u},
                                             1u,
                                             active_tpc_pf(Dsv41Topology::kCompStateLen)},
                                s_lat_ready,
                                sb.get(s_lat_ready),
                                -1,
                                tags_p2);
            } else {
                const int s_cproj = sb.alloc();
                p->add_mme(pf->comp_wkv_bf16,
                           S.x_norm,
                           def_lw.comp_wkv.addr,
                           S.comp_kv_f32,
                           0,
                           s_rope,
                           sb.get(s_rope),
                           s_cproj,
                           {-1, PTAG_COMP_WKV, -1, -1});
                sb.add(s_cproj, pf->comp_wkv_bf16.signal_count);

                // Overlap idx_q RoPE on TPC behind comp_wkv_bf16 MME (s_rope fires strictly before s_cproj!)
                if (is_idx_src) emit_idxq_rope(s_rope);

                s_lat_ready = sb.alloc();
                const std::array<DirectTpcTensor, 5> t = {
                    pf_t2(S.comp_kv_f32, DType::BF16, Dsv41Dims::KV_DIM, R),
                    pf_t1(def_lw.comp_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                    pf_t2(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
                    pf_t2(S.x_fp8, DType::F8, Dsv41Dims::KV_DIM, R),
                    pf_t2(S.x_scale, DType::F32, 1u, R),
                };
                const std::array<int, 5> tags = {-1, PTAG_COMP_NORM, -1, -1, -1};
                const dk::rmsnorm_fp8::Srfs srfs{
                    dk::dsv41::kRmsNormEps,
                    1.0f / float(Dsv41Dims::KV_DIM),
                    dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
                };
                const auto sw = srfs.words();
                sb.add(s_lat_ready,
                       pf_add_spec_tpc(*p,
                                       kernels_->get(dk::rmsnorm_fp8::kSpec),
                                       dk::rmsnorm_fp8::kSpec,
                                       t,
                                       sw,
                                       dk::rmsnorm_fp8::grid(R),
                                       s_cproj,
                                       sb.get(s_cproj),
                                       s_lat_ready,
                                       tags));

                s_idxwk = sb.alloc();
                p->add_mme(pf->idx_wk,
                           S.comp_lat_bf16,
                           def_lw.idx_wk.addr,
                           S.idx_k_raw,
                           0,
                           s_lat_ready,
                           sb.get(s_lat_ready),
                           s_idxwk,
                           {-1, PTAG_IDX_WK, -1, -1});
                sb.add(s_idxwk, pf->idx_wk.signal_count);
            }

            const int s_idxkn = sb.alloc();
            {
                const std::array<DirectTpcTensor, 5> t = {
                    pf_t2(S.idx_k_raw, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                    pf_t1(def_lw.idx_k_norm.addr, DType::BF16, Dsv41Topology::kIdxHeadDim),
                    pf_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                    pf_t2(S.x_fp8, DType::F8, Dsv41Topology::kIdxHeadDim, R),
                    pf_t2(S.x_scale, DType::F32, 1u, R),
                };
                const std::array<int, 5> tags = {-1, PTAG_IDX_K_NORM, -1, -1, -1};
                const dk::rmsnorm_fp8::Srfs srfs{
                    dk::dsv41::kRmsNormEps,
                    1.0f / float(Dsv41Topology::kIdxHeadDim),
                    dk::rmsnorm_fp8::kFlagWriteNormed | dk::rmsnorm_fp8::kFlagSkipQuant,
                };
                const auto sw = srfs.words();
                sb.add(s_idxkn,
                       pf_add_spec_tpc(*p,
                                       kernels_->get(dk::rmsnorm_fp8::kSpec),
                                       dk::rmsnorm_fp8::kSpec,
                                       t,
                                       sw,
                                       dk::rmsnorm_fp8::grid(R),
                                       s_idxwk,
                                       sb.get(s_idxwk),
                                       s_idxkn,
                                       tags));
            }

            const uint64_t def_gpos = (ratio == 2) ? pf->comp_gpos_r2_hbm.addr() : pf->rope_pos_hbm.addr();
            const int gpos_tag = (ratio == 2) ? PTAG_COMP_GPOS_R2 : PTAG_ROPE_POS;
            const uint64_t def_cslots = (ratio == 2) ? pf->comp_slots_r2_hbm.addr() : pf->comp_slots_r1_hbm.addr();
            const uint64_t def_lat_cslots = (ratio == 2) ? pf->comp_lat_slots_r2_hbm.addr() : pf->comp_lat_slots_r1_hbm.addr();
            const uint32_t always_valid = (ratio == 1) ? 1u : 0u;
            {
                const std::array<DirectTpcTensor, 7> t_lat = {
                    pf_t2(S.comp_lat_bf16, DType::BF16, Dsv41Dims::KV_DIM, R),
                    pf_t3(global_comp_kv_hbm_[def_pool].addr(), DType::BF16, Dsv41Dims::KV_DIM, comp_cap, total_comp_kv_units_),
                    pf_t1(def_gpos, DType::I32, R),
                    pf_t2(def_lat_cslots, DType::I32, 2u, R),
                    pf_t1(S.comp_valid, DType::I32, R),
                    pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                    pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                };
                const std::array<int, 7> tags = {-1, PTAG_GLOBAL_COMP_KV, gpos_tag, PTAG_COMP_LAT_SLOTS, -1, -1, -1};
                const std::array<uint32_t, 2> srfs = {3u /*rope_cond_scatter*/, always_valid};
                p->add_tpc(aux_isa, t_lat, srfs, R, active_tpc_pf(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, tags, {}, 0);
            }
            {
                const std::array<DirectTpcTensor, 7> t_ik = {
                    pf_t2(S.idx_k_norm, DType::BF16, Dsv41Topology::kIdxHeadDim, R),
                    pf_t3(global_idx_k_hbm_[def_pool].addr(), DType::BF16, Dsv41Topology::kIdxHeadDim, comp_cap, total_kv_units_),
                    pf_t1(def_gpos, DType::I32, R),
                    pf_t2(def_cslots, DType::I32, 2u, R),
                    pf_t1(S.comp_valid, DType::I32, R),
                    pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                    pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                };
                const std::array<int, 7> tags = {-1, PTAG_GLOBAL_IDX_K, gpos_tag, PTAG_COMP_SLOTS, -1, -1, -1};
                const std::array<uint32_t, 2> srfs = {3u /*rope_cond_scatter*/, always_valid};
                p->add_tpc(aux_isa, t_ik, srfs, R, active_tpc_pf(R), s_idxkn, sb.get(s_idxkn), -1, 0xf, tags, {}, 0);
            }
        }

        p->prepare();
        return p;
    };

    pf->plan_attn_pre_plain = build_attn_pre_variant(false, false, 0u);
    pf->plan_attn_pre_idx = build_attn_pre_variant(true, false, 1u);
    pf->plan_attn_pre_kv_r2 = build_attn_pre_variant(true, true, 2u);
    pf->plan_attn_pre_kv_r1 = build_attn_pre_variant(true, true, 1u);

    // 6. Tiled FlashMLA plans (qt = 0..7, q_tile = 64 -> q_rows = 1024) for dense clen <= 512
    auto build_mla_pf64_tile = [&](uint32_t qt, bool has_comp) -> std::unique_ptr<DirectPlan> {
        constexpr uint32_t Qt = PrefillMacroSramLayout::kQTile;          // 64
        constexpr uint32_t q_rows = Qt * Dsv41Dims::N_LOCAL_HEADS;       // 1024
        const uint64_t q_addr = pf->q_all_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::QB_DIM * 2ull;
        const uint64_t o_addr = pf->o_bf16_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::QB_DIM * 2ull;
        const uint64_t win_addr = pf->win_lin_kv_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::KV_DIM * 2ull;

        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        // Tile 0: Linear Sliding Window W = 256
        const int s_qk0 = sb.alloc();
        p->add_mme(pf->mla_qk_w256, q_addr, win_addr, S.mla_S, 0, -1, 0, s_qk0);
        sb.add(s_qk0, pf->mla_qk_w256.signal_count);

        const int s_sm0 = sb.alloc();
        {
            uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagUseMaskTensor;
            if (!has_comp) sm_flags |= dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink;
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                pf_t2(pf->win_mask_hbm.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, Qt),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                pf_t1(lw0.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                pf_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                pf_t2(S.mla_m, DType::F32, 1u, q_rows),
                pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
            };
            const std::array<int, 8> tags = {-1, TAG_SLOT_WIN_MASK, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
            const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, Qt, sm_flags};
            const auto sw = srfs.words();
            sb.add(s_sm0,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::mla_softmax_sram::kSpec),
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
        p->add_mme(pf->mla_pv_w256, S.mla_P, win_addr, S.mla_PV, 0, s_sm0, sb.get(s_sm0), s_pv0);
        sb.add(s_pv0, pf->mla_pv_w256.signal_count);

        const int s_tile0 = has_comp ? sb.alloc() : -1;
        {
            uint32_t acc_flags = dk::mla_pv_accum_sram::kFlagIsFirst;
            if (!has_comp) acc_flags |= dk::mla_pv_accum_sram::kFlagIsLast | dk::mla_pv_accum_sram::kFlagDoInvRope;
            const std::array<DirectTpcTensor, 10> t = {
                pf_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                pf_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                pf_t2(o_addr, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                pf_t2(rope_base_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_base_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
            };
            const std::array<int, 10> tags = {
                -1, -1, -1, -1, -1, -1, -1, TAG_SLOT_ROPE_POS, TAG_SLOT_ROPE_COS, TAG_SLOT_ROPE_SIN};
            const dk::mla_pv_accum_sram::Srfs srfs{Dsv41Dims::N_LOCAL_HEADS, Qt, acc_flags};
            const auto sw = srfs.words();
            const uint32_t c = pf_add_spec_tpc(*p,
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

        // Optional Tile 1: Dense Compressed KV W = 512
        if (has_comp) {
            const int s_qk1 = sb.alloc();
            p->add_mme(pf->mla_qk_w512,
                       q_addr,
                       global_comp_kv_hbm_[0].addr(),
                       S.mla_S,
                       0,
                       s_tile0,
                       sb.get(s_tile0),
                       s_qk1,
                       {-1, TAG_COMP_KV, -1, -1});
            sb.add(s_qk1, pf->mla_qk_w512.signal_count);

            const int s_sm1 = sb.alloc();
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink |
                                          dk::mla_softmax_sram::kFlagUseMaskTensor;
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(S.mla_S, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(pf->comp_mask_r2_hbm.addr(), DType::BF16, Dsv41Topology::kCompTileW, Qt),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t1(lw2.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                    pf_t2(S.mla_P, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(S.mla_m, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                };
                const std::array<int, 8> tags = {
                    -1, TAG_SLOT_COMP_MASK, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, Qt, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm1,
                       pf_add_spec_tpc(*p,
                                       kernels_->get(dk::mla_softmax_sram::kSpec),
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
            p->add_mme(pf->mla_pv_w512,
                       S.mla_P,
                       global_comp_kv_hbm_[0].addr(),
                       S.mla_PV,
                       0,
                       s_sm1,
                       sb.get(s_sm1),
                       s_pv1,
                       {-1, TAG_COMP_KV, -1, -1});
            sb.add(s_pv1, pf->mla_pv_w512.signal_count);

            {
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(o_addr, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                    pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                };
                const std::array<int, 10> tags = {-1, -1, -1, -1, -1, -1, -1, TAG_SLOT_ROPE_POS, -1, -1};
                const dk::mla_pv_accum_sram::Srfs srfs{
                    Dsv41Dims::N_LOCAL_HEADS,
                    Qt,
                    dk::mla_pv_accum_sram::kFlagIsLast | dk::mla_pv_accum_sram::kFlagDoInvRope,
                };
                const auto sw = srfs.words();
                pf_add_spec_tpc(*p,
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
        p->prepare();
        return p;
    };
    for (uint32_t qt = 0; qt < 8u; ++qt) {
        pf->plan_mla_pf64_win[qt] = build_mla_pf64_tile(qt, /*has_comp=*/false);
        pf->plan_mla_pf64_comp[qt] = build_mla_pf64_tile(qt, /*has_comp=*/true);
    }

    // 6b. Cached FP8 Selected-KV MLA Plans (qt = 0..7, 2 variants: gather [8 idx layers] & cached [30 layers!])
    //     Reuses S.sel_kv (32 MiB SRAM arena) for transient sram_q_f8 (0.5 MiB) + sram_p_f8 (0.5 MiB), strictly non-overlapping!
    //     Exact pow2 scaling: Q/4, K/4 -> S_raw=(QK^T)/16 -> Softmax(scale*16) -> 128*P -> PV_raw=32*(PV) -> PV*=1/32!
    if (pf->has_sel_pf64_f8) {
        const uint32_t max_pool_cap = comp_cap_per_pool_[3] + 1u;
        const uint64_t sram_q_f8 = S.sel_kv;                       // 0.50 MiB inside S.sel_kv [0 .. 0.50 MiB)
        const uint64_t sram_p_f8 = S.sel_kv + 512ull * 1024ull;    // 0.50 MiB inside S.sel_kv [0.50 .. 1.00 MiB)
        auto build_mla_pf64_sel_f8_tile = [&](uint32_t qt, bool do_gather) -> std::unique_ptr<DirectPlan> {
            constexpr uint32_t Qt = PrefillMacroSramLayout::kQTile;     // 64
            constexpr uint32_t q_rows = Qt * Dsv41Dims::N_LOCAL_HEADS;  // 1024
            constexpr uint32_t kGatherParts = 3u;                       // 64 * 3 = 192 = 8 * 24 exact TPC balance!
            const uint64_t q_addr = pf->q_all_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::QB_DIM * 2ull;
            const uint64_t o_addr = pf->o_bf16_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::QB_DIM * 2ull;
            const uint64_t win_addr = pf->win_lin_kv_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::KV_DIM * 2ull;

            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;

            const int s_qk0 = sb.alloc();
            const int s_ready_sel = sb.alloc();  // satisfied when q_to_f8 + [gather_kv_f8] + acc0 ALL complete!

            // Stage 0a (MME, wait=-1 -> sig=s_qk0): Sliding-Window QK (W=256), overlaps with Stage 0b/0c on TPC!
            p->add_mme(pf->mla_qk_w256, q_addr, win_addr, S.mla_S, 0, -1, 0, s_qk0);
            sb.add(s_qk0, pf->mla_qk_w256.signal_count);

            // Stage 0b (TPC, wait=-1 -> sig=s_ready_sel): Cast Q BF16 * 0.25 -> sram_q_f8 F8 (0.5 MiB, <2 us!)
            {
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(q_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(sram_q_f8, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                };
                const std::array<uint32_t, 2> srfs = {8u /*mode=bf16_scale_to_f8*/, dk::f32_bits(0.25f)};
                p->add_tpc(pfm_isa, t, srfs, q_rows, active_tpc_pf(q_rows), -1, 0, s_ready_sel, 0xf, {}, {}, 0);
                sb.add(s_ready_sel, active_tpc_pf(q_rows));
            }

            // Stage 0c (TPC, ONLY on 8 index-source layers, wait=-1 -> sig=s_ready_sel):
            //   4-row pipelined gather BF16 comp_kv * 0.25 -> sel_kv_f8_hbm (16 MiB) + sel_mask_all_hbm (64 KiB)!
            //   Skipped completely on the 30/38 shared-index layers!
            if (do_gather) {
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t3(global_comp_kv_hbm_[3].addr(), DType::BF16, Dsv41Dims::KV_DIM, max_pool_cap, 1u),
                    pf_t2(pf->idx_topk_all_hbm.addr(), DType::I32, Dsv41Topology::kCompTileW, Qt),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, Qt),
                    pf_t3(pf->sel_kv_f8_hbm.addr(), DType::F8, Dsv41Dims::KV_DIM, Dsv41Topology::kCompTileW, Qt),
                    pf_t2(pf->sel_mask_all_hbm.addr(), DType::BF16, Dsv41Topology::kCompTileW, Qt),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, Qt),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, Qt),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, Qt),
                };
                const std::array<int, 8> tags = {
                    TAG_IDX_COMP_KV, PTAG_IDX_TOPK_IN, -1, PTAG_SEL_KV_F8, PTAG_SEL_MASK_HBM, -1, -1, -1};
                const std::array<uint32_t, 2> srfs = {7u | (kGatherParts << 8), dk::f32_bits(0.25f)};
                p->add_tpc(pfm_isa, t, srfs, Qt * kGatherParts, active_tpc_pf(Qt * kGatherParts),
                           -1, 0, s_ready_sel, 0xf, tags, {}, 0);
                sb.add(s_ready_sel, active_tpc_pf(Qt * kGatherParts));
            }

            // Stage 1 (TPC, wait=s_qk0 -> sig=s_sm0): Window Softmax (is_first=1, explicit win_mask)
            const int s_sm0 = sb.alloc();
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagUseMaskTensor;
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(pf->win_mask_hbm.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, Qt),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t1(lw2.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                    pf_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(S.mla_m, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                };
                const std::array<int, 8> tags = {
                    -1, TAG_SLOT_WIN_MASK, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, Qt, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm0,
                       pf_add_spec_tpc(*p,
                                       kernels_->get(dk::mla_softmax_sram::kSpec),
                                       dk::mla_softmax_sram::kSpec,
                                       t,
                                       sw,
                                       dk::mla_softmax_sram::grid(q_rows),
                                       s_qk0,
                                       sb.get(s_qk0),
                                       s_sm0,
                                       tags));
            }

            // Stage 2 (MME, wait=s_sm0 -> sig=s_pv0): Window PV (W=256)
            const int s_pv0 = sb.alloc();
            p->add_mme(pf->mla_pv_w256, S.mla_P, win_addr, S.mla_PV, 0, s_sm0, sb.get(s_sm0), s_pv0);
            sb.add(s_pv0, pf->mla_pv_w256.signal_count);

            // Stage 3 (TPC, wait=s_pv0 -> sig=s_ready_sel): Window PV Accumulate (is_first=1, is_last=0)
            {
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(o_addr, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                    pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                };
                const std::array<int, 10> tags = {-1, -1, -1, -1, -1, -1, -1, TAG_SLOT_ROPE_POS, -1, -1};
                const dk::mla_pv_accum_sram::Srfs srfs{
                    Dsv41Dims::N_LOCAL_HEADS, Qt, dk::mla_pv_accum_sram::kFlagIsFirst};
                const auto sw = srfs.words();
                sb.add(s_ready_sel,
                       pf_add_spec_tpc(*p,
                                       kernels_->get(dk::mla_pv_accum_sram::kSpec),
                                       dk::mla_pv_accum_sram::kSpec,
                                       t,
                                       sw,
                                       dk::mla_pv_accum_sram::grid(q_rows),
                                       s_pv0,
                                       sb.get(s_pv0),
                                       s_ready_sel,
                                       tags));
            }

            // Stage 4 (MME, wait=s_ready_sel -> sig=s_qk1): FP8 Sel-512 QK BGEMM (sram_q_f8 @ cached sel_kv_f8_hbm!)
            const int s_qk1 = sb.alloc();
            p->add_mme(pf->mla_sel_qk_f8_r64, sram_q_f8, pf->sel_kv_f8_hbm.addr(), S.mla_S, 0,
                       s_ready_sel, sb.get(s_ready_sel), s_qk1, {-1, PTAG_SEL_KV_F8, -1, -1});
            sb.add(s_qk1, pf->mla_sel_qk_f8_r64.signal_count);

            // Stage 5 (TPC, wait=s_qk1 -> sig=s_sm1): Sel-512 Softmax (scale = kSoftmaxScale * 16.0f cancels Q/4*K/4!)
            const int s_sm1 = sb.alloc();
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink |
                                          dk::mla_softmax_sram::kFlagUseMaskTensor;
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(S.mla_S, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(pf->sel_mask_all_hbm.addr(), DType::BF16, Dsv41Topology::kCompTileW, Qt),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t1(lw2.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                    pf_t2(S.mla_P, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(S.mla_m, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                };
                const std::array<int, 8> tags = {
                    -1, PTAG_SEL_MASK_HBM, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
                const dk::mla_softmax_sram::Srfs srfs{
                    dk::dsv41::kSoftmaxScale * 16.0f, 0, Dsv41Dims::N_LOCAL_HEADS, Qt, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm1,
                       pf_add_spec_tpc(*p,
                                       kernels_->get(dk::mla_softmax_sram::kSpec),
                                       dk::mla_softmax_sram::kSpec,
                                       t,
                                       sw,
                                       dk::mla_softmax_sram::grid(q_rows),
                                       s_qk1,
                                       sb.get(s_qk1),
                                       s_sm1,
                                       tags));
            }

            // Stage 6 (TPC, wait=s_sm1 -> sig=s_p_f8): Cast S.mla_P BF16 * 128.0f -> sram_p_f8 F8 (0.5 MiB, <2 us!)
            const int s_p_f8 = sb.alloc();
            {
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(S.mla_P, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(sram_p_f8, DType::F8, Dsv41Topology::kCompTileW, q_rows),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                };
                const std::array<uint32_t, 2> srfs = {8u /*mode=bf16_scale_to_f8*/, dk::f32_bits(128.0f)};
                p->add_tpc(pfm_isa, t, srfs, q_rows, active_tpc_pf(q_rows), s_sm1, sb.get(s_sm1), s_p_f8, 0xf, {}, {}, 0);
                sb.add(s_p_f8, active_tpc_pf(q_rows));
            }

            // Stage 7 (MME, wait=s_p_f8 -> sig=s_pv1): FP8 Sel-512 PV BGEMM -> 32.0 * (P @ V) in F32 S.mla_PV!
            const int s_pv1 = sb.alloc();
            p->add_mme(pf->mla_sel_pv_f8_r64, sram_p_f8, pf->sel_kv_f8_hbm.addr(), S.mla_PV, 0,
                       s_p_f8, sb.get(s_p_f8), s_pv1, {-1, PTAG_SEL_KV_F8, -1, -1});
            sb.add(s_pv1, pf->mla_sel_pv_f8_r64.signal_count);

            // Stage 8 (TPC, wait=s_pv1 -> sig=s_pv1_sc): Rescale S.mla_PV *= 0.03125f (1/32) in-place in SRAM (<1 us!)
            const int s_pv1_sc = sb.alloc();
            {
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                };
                const std::array<uint32_t, 2> srfs = {9u /*mode=f32_scale_inplace*/, dk::f32_bits(0.03125f)};
                p->add_tpc(pfm_isa, t, srfs, q_rows, active_tpc_pf(q_rows), s_pv1, sb.get(s_pv1), s_pv1_sc, 0xf, {}, {}, 0);
                sb.add(s_pv1_sc, active_tpc_pf(q_rows));
            }

            // Stage 9 (TPC, wait=s_pv1_sc -> sig=-1): Online PV Finalize + Inverse YaRN RoPE -> o_addr!
            {
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(o_addr, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                    pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                };
                const std::array<int, 10> tags = {-1, -1, -1, -1, -1, -1, -1, TAG_SLOT_ROPE_POS, -1, -1};
                const dk::mla_pv_accum_sram::Srfs srfs{
                    Dsv41Dims::N_LOCAL_HEADS,
                    Qt,
                    dk::mla_pv_accum_sram::kFlagIsLast | dk::mla_pv_accum_sram::kFlagDoInvRope,
                };
                const auto sw = srfs.words();
                pf_add_spec_tpc(*p,
                                kernels_->get(dk::mla_pv_accum_sram::kSpec),
                                dk::mla_pv_accum_sram::kSpec,
                                t,
                                sw,
                                dk::mla_pv_accum_sram::grid(q_rows),
                                s_pv1_sc,
                                sb.get(s_pv1_sc),
                                -1,
                                tags);
            }

            p->prepare();
            return p;
        };
        for (uint32_t qt = 0; qt < 8u; ++qt) {
            pf->plan_mla_pf64_sel_f8_gather[qt] = build_mla_pf64_sel_f8_tile(qt, /*do_gather=*/true);
            pf->plan_mla_pf64_sel_f8_cached[qt] = build_mla_pf64_sel_f8_tile(qt, /*do_gather=*/false);
        }
    } else if (pf->has_sel_pf64) {
        // Fallback: SRAM-Resident BF16 K6 Sparse Top-512 Selected MLA Plans (EP4_DIRECT_PREFILL_SEL_FP8=0)
        const uint32_t max_pool_cap = comp_cap_per_pool_[3] + 1u;
        auto build_mla_pf64_sel_tile = [&](uint32_t qt) -> std::unique_ptr<DirectPlan> {
            constexpr uint32_t Qt = PrefillMacroSramLayout::kQTile;     // 64
            constexpr uint32_t q_rows = Qt * Dsv41Dims::N_LOCAL_HEADS;  // 1024
            constexpr uint32_t kGatherParts = 3u;                       // 64 * 3 = 192 = 8 * 24 exact TPC balance!
            const uint64_t q_addr = pf->q_all_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::QB_DIM * 2ull;
            const uint64_t o_addr = pf->o_bf16_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::QB_DIM * 2ull;
            const uint64_t win_addr = pf->win_lin_kv_hbm.addr() + uint64_t(qt) * Qt * Dsv41Dims::KV_DIM * 2ull;

            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;

            const int s_qk0 = sb.alloc();
            const int s_ready_sel = sb.alloc();  // satisfied when BOTH gather_kv AND acc0 complete!

            // Stage 0a (MME, wait=-1 -> sig=s_qk0): Sliding-Window QK (W=256), overlaps with Stage 0b gather_kv!
            p->add_mme(pf->mla_qk_w256, q_addr, win_addr, S.mla_S, 0, -1, 0, s_qk0);
            sb.add(s_qk0, pf->mla_qk_w256.signal_count);

            // Stage 0b (TPC, wait=-1 -> sig=s_ready_sel): Gather top-512 KV directly into SRAM S.sel_kv + S.sel_mask!
            {
                const std::array<DirectTpcTensor, 7> t = {
                    pf_t3(global_comp_kv_hbm_[3].addr(), DType::BF16, Dsv41Dims::KV_DIM, max_pool_cap, 1u),
                    pf_t2(pf->idx_topk_all_hbm.addr(), DType::I32, Dsv41Topology::kCompTileW, Qt),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, Qt),
                    pf_t3(S.sel_kv, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kCompTileW, Qt),
                    pf_t2(S.sel_mask, DType::BF16, Dsv41Topology::kCompTileW, Qt),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, Qt),
                    pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, Qt),
                };
                const std::array<int, 7> tags = {TAG_IDX_COMP_KV, PTAG_IDX_TOPK_IN, -1, -1, -1, -1, -1};
                const std::array<uint32_t, 2> srfs = {5u /*gather_kv*/, kGatherParts};
                p->add_tpc(aux_isa, t, srfs, Qt * kGatherParts, active_tpc_pf(Qt * kGatherParts),
                           -1, 0, s_ready_sel, 0xf, tags, {}, 0);
                sb.add(s_ready_sel, active_tpc_pf(Qt * kGatherParts));
            }

            // Stage 1 (TPC, wait=s_qk0 -> sig=s_sm0): Window Softmax (is_first=1, explicit win_mask)
            const int s_sm0 = sb.alloc();
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsFirst | dk::mla_softmax_sram::kFlagUseMaskTensor;
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(S.mla_S, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(pf->win_mask_hbm.addr(), DType::BF16, Dsv41Topology::kWindowBufCap, Qt),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t1(lw2.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                    pf_t2(S.mla_P, DType::BF16, Dsv41Topology::kWindowBufCap, q_rows),
                    pf_t2(S.mla_m, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                };
                const std::array<int, 8> tags = {
                    -1, TAG_SLOT_WIN_MASK, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, Qt, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm0,
                       pf_add_spec_tpc(*p,
                                       kernels_->get(dk::mla_softmax_sram::kSpec),
                                       dk::mla_softmax_sram::kSpec,
                                       t,
                                       sw,
                                       dk::mla_softmax_sram::grid(q_rows),
                                       s_qk0,
                                       sb.get(s_qk0),
                                       s_sm0,
                                       tags));
            }

            // Stage 2 (MME, wait=s_sm0 -> sig=s_pv0): Window PV (W=256)
            const int s_pv0 = sb.alloc();
            p->add_mme(pf->mla_pv_w256, S.mla_P, win_addr, S.mla_PV, 0, s_sm0, sb.get(s_sm0), s_pv0);
            sb.add(s_pv0, pf->mla_pv_w256.signal_count);

            // Stage 3 (TPC, wait=s_pv0 -> sig=s_ready_sel): Window PV Accumulate (is_first=1, is_last=0)
            {
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(o_addr, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                    pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                };
                const std::array<int, 10> tags = {-1, -1, -1, -1, -1, -1, -1, TAG_SLOT_ROPE_POS, -1, -1};
                const dk::mla_pv_accum_sram::Srfs srfs{
                    Dsv41Dims::N_LOCAL_HEADS, Qt, dk::mla_pv_accum_sram::kFlagIsFirst};
                const auto sw = srfs.words();
                sb.add(s_ready_sel,
                       pf_add_spec_tpc(*p,
                                       kernels_->get(dk::mla_pv_accum_sram::kSpec),
                                       dk::mla_pv_accum_sram::kSpec,
                                       t,
                                       sw,
                                       dk::mla_pv_accum_sram::grid(q_rows),
                                       s_pv0,
                                       sb.get(s_pv0),
                                       s_ready_sel,
                                       tags));
            }

            // Stage 4 (MME, wait=s_ready_sel -> sig=s_qk1): Sel-512 QK BGEMM reading S.sel_kv straight from SRAM!
            const int s_qk1 = sb.alloc();
            p->add_mme(pf->mla_sel_qk_r64, q_addr, S.sel_kv, S.mla_S, 0, s_ready_sel, sb.get(s_ready_sel), s_qk1);
            sb.add(s_qk1, pf->mla_sel_qk_r64.signal_count);

            // Stage 5 (TPC, wait=s_qk1 -> sig=s_sm1): Sel-512 Softmax reading S.sel_mask from SRAM (is_last + sink!)
            const int s_sm1 = sb.alloc();
            {
                const uint32_t sm_flags = dk::mla_softmax_sram::kFlagIsLast | dk::mla_softmax_sram::kFlagUseSink |
                                          dk::mla_softmax_sram::kFlagUseMaskTensor;
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(S.mla_S, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(S.sel_mask, DType::BF16, Dsv41Topology::kCompTileW, Qt),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t1(lw2.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS),
                    pf_t2(S.mla_P, DType::BF16, Dsv41Topology::kCompTileW, q_rows),
                    pf_t2(S.mla_m, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                };
                const std::array<int, 8> tags = {-1, -1, TAG_SLOT_ROPE_POS, TAG_SLOT_ATTN_SINK, -1, -1, -1, -1};
                const dk::mla_softmax_sram::Srfs srfs{dk::dsv41::kSoftmaxScale, 0, Dsv41Dims::N_LOCAL_HEADS, Qt, sm_flags};
                const auto sw = srfs.words();
                sb.add(s_sm1,
                       pf_add_spec_tpc(*p,
                                       kernels_->get(dk::mla_softmax_sram::kSpec),
                                       dk::mla_softmax_sram::kSpec,
                                       t,
                                       sw,
                                       dk::mla_softmax_sram::grid(q_rows),
                                       s_qk1,
                                       sb.get(s_qk1),
                                       s_sm1,
                                       tags));
            }

            // Stage 6 (MME, wait=s_sm1 -> sig=s_pv1): Sel-512 PV BGEMM reading S.sel_kv straight from SRAM!
            const int s_pv1 = sb.alloc();
            p->add_mme(pf->mla_sel_pv_r64, S.mla_P, S.sel_kv, S.mla_PV, 0, s_sm1, sb.get(s_sm1), s_pv1);
            sb.add(s_pv1, pf->mla_sel_pv_r64.signal_count);

            // Stage 7 (TPC, wait=s_pv1 -> sig=-1): Online PV Finalize + Inverse YaRN RoPE -> o_addr!
            {
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(S.mla_PV, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t2(S.mla_l, DType::F32, 1u, q_rows),
                    pf_t2(o_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(o_addr, DType::F8, Dsv41Dims::HEAD_DIM, q_rows),
                    pf_t2(S.mla_alpha, DType::F32, 1u, q_rows),
                    pf_t1(pf->rope_pos_hbm.addr(), DType::I32, Qt),
                    pf_t2(rope_yarn_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                    pf_t2(rope_yarn_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                };
                const std::array<int, 10> tags = {-1, -1, -1, -1, -1, -1, -1, TAG_SLOT_ROPE_POS, -1, -1};
                const dk::mla_pv_accum_sram::Srfs srfs{
                    Dsv41Dims::N_LOCAL_HEADS,
                    Qt,
                    dk::mla_pv_accum_sram::kFlagIsLast | dk::mla_pv_accum_sram::kFlagDoInvRope,
                };
                const auto sw = srfs.words();
                pf_add_spec_tpc(*p,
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

            p->prepare();
            return p;
        };
        for (uint32_t qt = 0; qt < 8u; ++qt) {
            pf->plan_mla_pf64_sel[qt] = build_mla_pf64_sel_tile(qt);
        }
    }

    // 7. Long-context K6 Indexer Score (SRAM-resident double-buffered idx_dots[2] = 32.06/48 MiB:
    //    ZERO HBM dots traffic + 4-chunk MME||TPC pipelined quad pool covering 256 chunks in ONE run_chain!)
    //    + Tiered Emit (4096..max_idx_L) with 2-stage STU->LDU SOB split + Gather
    {
        constexpr uint32_t Qt = PrefillMacroSramLayout::kQTile;  // 64
        constexpr uint64_t kIdxDotsBytes =
            uint64_t(Qt) * Dsv41Topology::kIdxHeads * Dsv41Topology::kIdxChunkL * 2ull;  // 16.00 MiB
        const uint64_t sram_dots[2] = {
            S.usable_base,
            align_up_pf(S.usable_base + kIdxDotsBytes, Dsv41Dims::SRAM_ALIGN),
        };
        if (sram_dots[1] + kIdxDotsBytes > S.sram_base + S.sram_size) {
            throw std::runtime_error("dsv41_prefill: double-buffered K6 SRAM idx_dots exceeds 48 MiB SRAM!");
        }

        auto build_idx_score_plan = [&](int32_t fixed_qt) -> std::unique_ptr<DirectPlan> {
            const bool is_fixed = (fixed_qt >= 0);
            const uint32_t qti = is_fixed ? static_cast<uint32_t>(fixed_qt) : 0u;
            const uint64_t iq_a = pf->idx_q_hbm.addr() + uint64_t(qti) * Qt * Dsv41Dims::IDX_Q_DIM * 2ull;
            const uint64_t iw_a = pf->idx_w_hbm.addr() + uint64_t(qti) * Qt * Dsv41Topology::kIdxHeads * 2ull;
            const uint64_t cv_a = pf->idx_chunk_vlen_hbm.addr() + uint64_t(qti) * Qt * 4ull;

            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;
            const int s_qk = sb.alloc();
            p->add_mme(pf->idx_qk_l4096,
                       iq_a,
                       global_idx_k_hbm_[0].addr(),
                       sram_dots[0],
                       0,
                       -1,
                       0,
                       s_qk,
                       {is_fixed ? -1 : PTAG_IDX_Q, TAG_IDX_K_CHUNK, -1, -1});
            sb.add(s_qk, pf->idx_qk_l4096.signal_count);

            const std::array<DirectTpcTensor, 4> t = {
                pf_t3(sram_dots[0], DType::BF16, Dsv41Topology::kIdxChunkL, Dsv41Topology::kIdxHeads, Qt),
                pf_t2(iw_a, DType::BF16, Dsv41Topology::kIdxHeads, Qt),
                pf_t1(cv_a, DType::I32, Qt),
                // Hardware dim-1 stride = max_idx_L allows arbitrary multi-chunk (4096, 8192, 16384...) scoring!
                pf_t2(pf->idx_scores_hbm.addr(), DType::BF16, Dsv41Topology::kIdxChunkL, Qt, pf->max_idx_L),
            };
            const std::array<int, 4> tags = {-1, is_fixed ? -1 : PTAG_IDX_W, PTAG_IDX_VLEN, TAG_IDX_SCORES_OUT};
            const dk::k6_indexer_score::Srfs srfs{
                dk::dsv41::kIndexWeightScale,
                dk::k6_indexer_score::kFlagApplyReachMask | dk::k6_indexer_score::kFlagScaleWts |
                    dk::k6_indexer_score::kFlagUseFma,
                4u,
            };
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::k6_indexer_score::kSpec),
                            dk::k6_indexer_score::kSpec,
                            t,
                            sw,
                            dk::k6_indexer_score::grid(Qt, 4u),
                            s_qk,
                            sb.get(s_qk),
                            -1,
                            tags);
            p->prepare();
            return p;
        };

        // N-Chunk Double-Buffered SRAM K6 Score Plan (overlaps MME chunk j+1 with TPC headsum chunk j!)
        // Combined s_sync[j] (j=1..N-2) collects BOTH MME(j) and HS(j-1) -> strict total-order fence
        // monotonicity across all N chunks on BOTH MME FIFO & TPC FIFO using only N SOBs!
        auto build_idx_score_n = [&](uint32_t N) -> std::unique_ptr<DirectPlan> {
            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;
            const int s_qk0 = sb.alloc();
            std::vector<int> s_sync(N, -1);
            for (uint32_t j = 1u; j + 1u < N; ++j) s_sync[j] = sb.alloc();
            const int s_qk_last = sb.alloc();

            const dk::k6_indexer_score::Srfs srfs{
                dk::dsv41::kIndexWeightScale,
                dk::k6_indexer_score::kFlagApplyReachMask | dk::k6_indexer_score::kFlagScaleWts |
                    dk::k6_indexer_score::kFlagUseFma,
                4u,
            };
            const auto sw = srfs.words();
            const uint64_t hs_isa = kernels_->get(dk::k6_indexer_score::kSpec);
            const auto hs_grid = dk::k6_indexer_score::grid(Qt, 4u);

            auto emit_mme = [&](uint32_t j, int wait_sob, int sig_sob) {
                const uint64_t dots_a = sram_dots[j & 1u];
                p->add_mme(pf->idx_qk_l4096,
                           pf->idx_q_hbm.addr(),
                           global_idx_k_hbm_[0].addr(),
                           dots_a,
                           0,
                           wait_sob,
                           (wait_sob >= 0) ? sb.get(wait_sob) : 0u,
                           sig_sob,
                           {PTAG_IDX_Q, PTAG_IDX_K_CHUNK_0 + static_cast<int>(j), -1, -1});
                sb.add(sig_sob, pf->idx_qk_l4096.signal_count);
            };
            auto emit_hs = [&](uint32_t j, int wait_sob, int sig_sob) {
                const uint64_t dots_a = sram_dots[j & 1u];
                const std::array<DirectTpcTensor, 4> t = {
                    pf_t3(dots_a, DType::BF16, Dsv41Topology::kIdxChunkL, Dsv41Topology::kIdxHeads, Qt),
                    pf_t2(pf->idx_w_hbm.addr(), DType::BF16, Dsv41Topology::kIdxHeads, Qt),
                    pf_t1(pf->idx_chunk_vlen_hbm.addr(), DType::I32, Qt),
                    pf_t2(pf->idx_scores_hbm.addr(), DType::BF16, Dsv41Topology::kIdxChunkL, Qt, pf->max_idx_L),
                };
                const std::array<int, 4> tags = {
                    -1, PTAG_IDX_W, PTAG_IDX_VLEN_0 + static_cast<int>(j), PTAG_IDX_SCORES_OUT_0 + static_cast<int>(j)};
                const uint32_t c = pf_add_spec_tpc(*p, hs_isa, dk::k6_indexer_score::kSpec, t, sw, hs_grid,
                                                   wait_sob, sb.get(wait_sob), sig_sob, tags);
                if (sig_sob >= 0) sb.add(sig_sob, c);
            };

            emit_mme(0u, -1, s_qk0);
            emit_mme(1u, -1, (N == 2u) ? s_qk_last : s_sync[1]);
            emit_hs(0u, s_qk0, (N == 2u) ? -1 : s_sync[1]);
            for (uint32_t j = 2u; j < N; ++j) {
                const int w_sob = s_sync[j - 1u];
                const int m_sig = (j + 1u == N) ? s_qk_last : s_sync[j];
                const int h_sig = (j + 1u == N) ? -1 : s_sync[j];
                emit_mme(j, w_sob, m_sig);
                emit_hs(j - 1u, w_sob, h_sig);
            }
            emit_hs(N - 1u, s_qk_last, -1);

            p->prepare();
            return p;
        };

        for (uint32_t qt = 0; qt < 8u; ++qt) {
            pf->plan_idx_score_pf64[qt] = build_idx_score_plan(static_cast<int32_t>(qt));
        }
        for (uint32_t pi = 0; pi < kK6ScorePool; ++pi) {
            pf->plan_idx_score_pool[pi] = build_idx_score_plan(-1);
        }
        for (uint32_t qi = 0; qi < kK6QuadPool; ++qi) {
            pf->plan_idx_score_quad[qi] = build_idx_score_n(4u);
        }
        for (uint32_t hi = 0; hi < kK6HexPool; ++hi) {
            pf->plan_idx_score_hex[hi] = build_idx_score_n(16u);
        }

        // Tiered 1-kernel Zero-HBM-Metadata Exact Block-8 VLM Emit plans (falls back to 2-stage if tier_L > 262144!)
        auto build_idx_emit_plan = [&](uint32_t qt, uint32_t tier_L) -> std::unique_ptr<DirectPlan> {
            const uint64_t tv_a = pf->idx_total_vlen_hbm.addr() + uint64_t(qt) * Qt * 4ull;
            const uint32_t Mcols = dk::k6_threshold_emit::metadata_cols(tier_L);
            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;

            const std::array<DirectTpcTensor, 4> t = {
                pf_t1(tv_a, DType::I32, Qt),
                // Hardware dim-1 stride = max_idx_L lets every tight tier_L read directly from idx_scores_hbm!
                pf_t2(pf->idx_scores_hbm.addr(), DType::BF16, tier_L, Qt, pf->max_idx_L),
                pf_t2(pf->idx_meta_hbm.addr(), DType::I32, Mcols, Qt),
                pf_t2(pf->idx_topk_all_hbm.addr(), DType::I32, Dsv41Topology::kCompTileW, Qt),
            };

            if (tier_L <= 262144u) {
                // 3-Stage Exact Block-8 VLM + On-Chip SRAM Metadata (736 KiB SRAM, 1.03x HBM reads vs 5.0x!):
                const uint64_t sram_b8_meta = S.usable_base;  // 736 KiB <= 47.94 MiB SRAM (100% free during K6 emit!)
                const std::array<DirectTpcTensor, 4> t_b8 = {
                    pf_t1(tv_a, DType::I32, Qt),
                    pf_t2(pf->idx_scores_hbm.addr(), DType::BF16, tier_L, Qt, pf->max_idx_L),
                    pf_t2(sram_b8_meta, DType::I32, dk::k6_block8::kMetaCols, Qt),
                    pf_t2(pf->idx_topk_all_hbm.addr(), DType::I32, Dsv41Topology::kCompTileW, Qt),
                };
                const int s_b8_1 = sb.alloc();
                const uint64_t k6_isa = kernels_->get(dk::k6_block8::kSpec);
                const uint64_t k6_d32k_s1 = kernels_->try_get("direct_k6_direct32k_s1");
                const uint64_t k6_d32k_s3 = kernels_->try_get("direct_k6_direct32k_s3");
                const bool use_d32k_split = (tier_L <= 32768u) && (k6_d32k_s1 != 0ull) && (k6_d32k_s3 != 0ull);
                const auto k6_grid = dk::k6_block8::grid(Qt);
                const std::array<int, 4> tags_out = {-1, -1, -1, PTAG_IDX_TOPK_OUT};
                {
                    const dk::k6_block8::Srfs s1{
                        dk::k6_block8::kFlagStage1Filter | dk::k6_block8::kFlagRawBf16Scores};
                    const auto sw1 = s1.words();
                    sb.add(s_b8_1, pf_add_spec_tpc(*p, use_d32k_split ? k6_d32k_s1 : k6_isa, dk::k6_block8::kSpec,
                                                   t_b8, sw1, k6_grid, -1, 0, s_b8_1, tags_out));
                }
                if (tier_L <= 32768u) {
                    // Direct-VLM <= 32K tier: Stage 1 writes bitmaps directly -> skip Stage 2 completely!
                    const dk::k6_block8::Srfs s3{dk::k6_block8::kFlagStage3Emit};
                    const auto sw3 = s3.words();
                    pf_add_spec_tpc(*p, use_d32k_split ? k6_d32k_s3 : k6_isa, dk::k6_block8::kSpec,
                                    t_b8, sw3, k6_grid, s_b8_1, sb.get(s_b8_1), -1, tags_out);
                } else {
                    const int s_b8_2 = sb.alloc();
                    {
                        const dk::k6_block8::Srfs s2{
                            dk::k6_block8::kFlagStage2Load | dk::k6_block8::kFlagRawBf16Scores};
                        const auto sw2 = s2.words();
                        sb.add(s_b8_2, pf_add_spec_tpc(*p, k6_isa, dk::k6_block8::kSpec,
                                                       t_b8, sw2, k6_grid, s_b8_1, sb.get(s_b8_1), s_b8_2));
                    }
                    {
                        const dk::k6_block8::Srfs s3{dk::k6_block8::kFlagStage3Emit};
                        const auto sw3 = s3.words();
                        pf_add_spec_tpc(*p, k6_isa, dk::k6_block8::kSpec,
                                        t_b8, sw3, k6_grid, s_b8_2, sb.get(s_b8_2), -1, tags_out);
                    }
                }
            } else {
                // Legacy 2-stage STU->LDU-safe fallback for ultra-long >262K tiers
                const int s_th = sb.alloc();
                {
                    const dk::k6_threshold_emit::Srfs s1{
                        dk::k6_threshold_emit::kFlagRunThreshold | dk::k6_threshold_emit::kFlagRawBf16Scores};
                    const auto sw1 = s1.words();
                    sb.add(s_th,
                           pf_add_spec_tpc(*p,
                                           kernels_->get(dk::k6_threshold_emit::kSpec),
                                           dk::k6_threshold_emit::kSpec,
                                           t,
                                           sw1,
                                           dk::k6_threshold_emit::grid(Qt),
                                           -1,
                                           0,
                                           s_th));
                }
                {
                    const std::array<int, 4> tags2 = {-1, -1, -1, PTAG_IDX_TOPK_OUT};
                    const dk::k6_threshold_emit::Srfs s2{dk::k6_threshold_emit::kFlagRunEmit};
                    const auto sw2 = s2.words();
                    pf_add_spec_tpc(*p,
                                    kernels_->get(dk::k6_threshold_emit::kSpec),
                                    dk::k6_threshold_emit::kSpec,
                                    t,
                                    sw2,
                                    dk::k6_threshold_emit::grid(Qt),
                                    s_th,
                                    sb.get(s_th),
                                    -1,
                                    tags2);
                }
            }
            p->prepare();
            return p;
        };

        // direct_k6_block8 bounds all runtime work strictly by valid_t (NOT tier_L), so only the
        // mode-switching boundaries {32768 (2-stage direct-VLM), 262144 (3-stage block-8)} + max_idx_L
        // are needed -> saves 32 plans (~2.5 MiB hbm_shared) with ZERO runtime overhead!
        std::vector<uint32_t> tier_ls;
        for (uint32_t cand : {32768u, 262144u, 524288u}) {
            if (cand < pf->max_idx_L) tier_ls.push_back(cand);
        }
        tier_ls.push_back(pf->max_idx_L);
        pf->idx_emit_tiers.reserve(tier_ls.size());
        for (uint32_t tl : tier_ls) {
            PrefillMacroRuntime::PfIdxEmitTier tier{};
            tier.max_L = tl;
            for (uint32_t qt = 0; qt < 8u; ++qt) {
                tier.plans[qt] = build_idx_emit_plan(qt, tl);
            }
            pf->idx_emit_tiers.push_back(std::move(tier));
        }
    }
    auto build_idx_gather_sub = [&](uint32_t sub_R) -> std::unique_ptr<DirectPlan> {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        const uint32_t np = 2u;
        const uint32_t max_pool_cap = comp_cap_per_pool_[3] + 1u;
        const std::array<DirectTpcTensor, 7> t = {
            pf_t3(global_comp_kv_hbm_[3].addr(), DType::BF16, Dsv41Dims::KV_DIM, max_pool_cap, 1u),
            pf_t2(pf->idx_topk_all_hbm.addr(), DType::I32, Dsv41Topology::kCompTileW, sub_R),
            pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, sub_R),
            pf_t3(sel_kv_hbm_.addr(), DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kCompTileW, sub_R),
            pf_t2(sel_mask_hbm_.addr(), DType::BF16, Dsv41Topology::kCompTileW, sub_R),
            pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, sub_R),
            pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, sub_R),
        };
        const std::array<int, 7> tags = {TAG_IDX_COMP_KV, PTAG_IDX_TOPK_IN, -1, -1, -1, -1, -1};
        const std::array<uint32_t, 2> srfs = {5u /*gather_kv*/, np};
        p->add_tpc(aux_isa, t, srfs, sub_R * np, active_tpc_pf(sub_R * np), -1, 0, -1, 0xf, tags, {}, 0);
        p->prepare();
        return p;
    };
    pf->plan_idx_gather_r48 = build_idx_gather_sub(48u);
    pf->plan_idx_gather_r16 = build_idx_gather_sub(16u);

    // 8. plan_attn_post (R=512, Layer + Slice-Patchable: o_bf16_hbm -> wo_a pair -> wo_b -> comm_send slice)
    {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        const int s_ogq = sb.alloc();
        {
            const uint32_t items = 2u * R;
            const std::array<DirectTpcTensor, 5> t = {
                pf_t3(pf->o_bf16_hbm.addr(), DType::BF16, Dsv41Dims::O_GROUP_IN, Dsv41Dims::O_LOCAL_GROUPS, R),
                pf_t2(S.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                pf_t2(S.o_g_s[0], DType::F32, 1u, R),
                pf_t2(S.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
                pf_t2(S.o_g_s[1], DType::F32, 1u, R),
            };
            const std::array<uint32_t, 1> srfs = {1u /*pow2*/};
            p->add_tpc(kernels_->get("direct_o_group_quant_fp8"), t, srfs, items, active_tpc_pf(items), -1, 0, s_ogq, 0xf, {}, {}, 0);
            sb.add(s_ogq, active_tpc_pf(items));
        }

        const int s_woa = sb.alloc();
        p->add_mme_pair(pf->woa_1g,
                        S.o_g_fp8[0],
                        lw0.wo_a.group_w_addr(0),
                        S.woa_raw[0],
                        S.o_g_fp8[1],
                        lw0.wo_a.group_w_addr(1),
                        S.woa_raw[1],
                        s_ogq,
                        sb.get(s_ogq),
                        s_woa,
                        {-1, PTAG_WOA_W0, -1, -1},
                        {-1, PTAG_WOA_W1, -1, -1});
        sb.add(s_woa, pf->woa_1g.signal_count * 2u);

        const int s_woa_q = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> t = {
                pf_t2(S.woa_raw[0], DType::BF16, Dsv41Dims::O_LORA, R),
                pf_t2(S.woa_raw[1], DType::BF16, Dsv41Dims::O_LORA, R),
                pf_t2(S.o_g_s[0], DType::F32, 1u, R),
                pf_t2(S.o_g_s[1], DType::F32, 1u, R),
                pf_t1(lw0.wo_a.s_interleaved.addr, DType::F32, Dsv41Dims::WOB_IN),
                pf_t2(S.wob_fp8, DType::F8, Dsv41Dims::WOB_IN, R),
                pf_t2(S.wob_s, DType::F32, 1u, R),
            };
            const std::array<int, 7> tags = {-1, -1, -1, -1, PTAG_WOA_S, -1, -1};
            const std::array<uint32_t, 1> srfs = {1u /*pow2*/};
            p->add_tpc(kernels_->get("direct_woa_dq_quant_fp8"), t, srfs, R, active_tpc_pf(R), s_woa, sb.get(s_woa), s_woa_q, 0xf, tags, {}, 0);
            sb.add(s_woa_q, active_tpc_pf(R));
        }

        const int s_wob = sb.alloc();
        p->add_mme(pf->wob, S.wob_fp8, lw0.wo_b.w.addr, S.attn_raw, 0, s_woa_q, sb.get(s_woa_q), s_wob, {-1, PTAG_WOB_W, -1, -1});
        sb.add(s_wob, pf->wob.signal_count);

        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S.attn_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.wob_s, DType::F32, 1u, R),
                pf_t1(lw0.wo_b.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                pf_t2(S.attn_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(pf->comm_send_hbm.addr(), DType::BF16, Dsv41Dims::H, R),
            };
            const std::array<int, 5> tags = {-1, -1, PTAG_WOB_S, -1, PTAG_COMM_SEND};
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                            dk::fp8_dq_add_bf16::kSpec,
                            t,
                            sw,
                            dk::fp8_dq_add_bf16::grid(R, 1u),
                            s_wob,
                            sb.get(s_wob),
                            -1,
                            tags);
        }
        p->prepare();
        pf->plan_attn_post = std::move(p);
    }

    // 9. plan_ffn_prep[0..7] (R=512 per slice, pre-baked slice addresses -> ALL n_slices execute in ONE rt_->run_chain!
    //    Decouples hc_proj_bf16(wait=s_post) || s_norm(wait=s_post), and overlaps ffn_sinkhorn(sig=-1) behind router+shared_w13!
    //    Stage 9.6c writes Shared Expert W2 directly into FP32 comm_acc_f32_hbm for bit-exact FP32 MoE combine!)
    for (uint32_t sl = 0; sl < kMaxSlices; ++sl) {
        const uint64_t comm_recv_sl = pf_comm_recv + uint64_t(sl) * R * Dsv41Dims::H * 2ull;
        const uint64_t x_res_sl = pf->x_res_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull;
        const uint64_t attn_pre_sl = pf->attn_hc_pre_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t attn_post_sl = pf->attn_hc_post_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t attn_comb_sl = pf->attn_hc_comb_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t pre_mix_sl = pf->pre_mix_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t ffn_post_sl = pf->ffn_hc_post_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t ffn_comb_sl = pf->ffn_hc_comb_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t ffn_fp8_sl = pf->ffn_x_fp8_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 1ull;
        const uint64_t ffn_scale_sl = pf->ffn_x_scale_hbm.addr() + uint64_t(sl) * R * 4ull;
        const uint64_t topk_idx_sl = pf->topk_idx_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::TOPK * 4ull;
        const uint64_t topk_w_sl = pf->topk_w_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::TOPK * 4ull;
        const uint64_t comm_send_sl = pf->comm_send_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 2ull;

        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        // 9.1 hc_post_res(attn)
        const int s_post = sb.alloc();
        {
            const std::array<DirectTpcTensor, 7> t = {
                pf_t2(comm_recv_sl, DType::BF16, Dsv41Dims::H, R),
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
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::hc_post_res::kSpec),
                                   dk::hc_post_res::kSpec,
                                   t,
                                   sw,
                                   dk::hc_post_res::grid(R, 1u),
                                   -1,
                                   0,
                                   s_post));
        }

        // 9.2a Decoupled after s_post: MME hc_proj_bf16 (wait=s_post -> sig=s_hcp) || TPC s_norm (wait=s_post -> sig=s_norm)!
        int s_hcp = -1;
        if (pf->has_hc_proj_mme) {
            s_hcp = sb.alloc();
            p->add_mme(pf->hc_proj_bf16,
                       x_res_sl,
                       pf->hc_ffn_fn_bf16_addr(0u),
                       S.hc_raw_mixes,
                       0,
                       s_post,
                       sb.get(s_post),
                       s_hcp,
                       {-1, PTAG_HC_FFN_FN_BF16, -1, -1});
            sb.add(s_hcp, pf->hc_proj_bf16.signal_count);
        }

        // 9.3 hc_pre(x_res, attn_hc_pre) + ffn_norm -> S.x_norm + HBM (ffn_x_fp8, ffn_x_scale)
        const int s_norm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(attn_pre_sl, DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t1(lw0.ffn_norm.addr, DType::BF16, Dsv41Dims::H),
                pf_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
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
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec),
                                   dk::hc_pre_rmsnorm_fp8::kSpec,
                                   t,
                                   sw,
                                   dk::hc_pre_rmsnorm_fp8::grid(R),
                                   s_post,
                                   sb.get(s_post),
                                   s_norm,
                                   tags));
        }

        // 9.4 MME #1 (Router) & MME #2 (Shared W13) both gated by s_norm
        const int s_router = sb.alloc();
        p->add_mme(pf->router, S.x_norm, lw0.gate_weight.addr, S.router_logits, 0, s_norm, sb.get(s_norm), s_router,
                   {-1, PTAG_GATE_W, -1, -1});
        sb.add(s_router, pf->router.signal_count);

        const int s_se1 = sb.alloc();
        p->add_mme(pf->shared_w13, ffn_fp8_sl, lw0.w13.w.addr, S.se_gu_raw, 0, s_norm, sb.get(s_norm), s_se1,
                   {-1, PTAG_SE_W13_W, -1, -1});
        sb.add(s_se1, pf->shared_w13.signal_count);

        // 9.2b Dynamic mHC FFN Sinkhorn (sig=-1, overlapped on TPC behind router + shared_w13 MMEs!
        //      Waits on s_hcp (or s_post) strictly before s_router/s_se1 -> 100% fence(3) FIFO safe!)
        if (pf->has_hc_proj_mme) {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                pf_t2(lw0.hc_ffn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
                pf_t2(S.hc_raw_mixes, DType::F32, 24u, R),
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
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::hc_sinkhorn::kSpec),
                            dk::hc_sinkhorn::kSpec,
                            t,
                            sw,
                            dk::hc_sinkhorn::grid(R),
                            s_hcp,
                            sb.get(s_hcp),
                            -1,
                            tags);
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
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::hc_sinkhorn::kSpec),
                            dk::hc_sinkhorn::kSpec,
                            t,
                            sw,
                            dk::hc_sinkhorn::grid(R),
                            s_post,
                            sb.get(s_post),
                            -1,
                            tags);
        }

        // 9.5 Parallel Top-K Routing (Mode 0, runs on TPC while Shared W13 finishes on MME!) -> HBM topk_idx/topk_w
        {
            const std::array<DirectTpcTensor, 7> t = {
                pf_t2(S.router_logits, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS, R),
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
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::moe_route_topk::kSpec),
                            dk::moe_route_topk::kSpec,
                            t,
                            sw0,
                            dk::moe_route_topk::grid_parallel_topk(R),
                            s_router,
                            sb.get(s_router),
                            -1,
                            tags);
        }

        // 9.6 Shared Expert SwiGLU -> Shared W2 MME -> DQ directly into comm_acc_f32 (or legacy comm_send BF16)
        const int s_se_sw = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S.se_gu_raw, DType::BF16, Dsv41Dims::SHARED_2I, R),
                pf_t2(ffn_scale_sl, DType::F32, 1u, R),
                pf_t1(lw0.w13.s.addr, DType::F32, Dsv41Dims::SHARED_2I),
                pf_t2(S.se_hq, DType::F8, Dsv41Dims::SHARED_I, R),
                pf_t2(S.se_hs, DType::F32, 1u, R),
            };
            const std::array<int, 5> tags = {-1, -1, PTAG_SE_W13_S, -1, -1};
            const dk::swiglu_dq_fp8::Srfs srfs{dk::dsv41::kSwigluLimit, dk::swiglu_dq_fp8::kFlagUsePow2};
            const auto sw = srfs.words();
            sb.add(s_se_sw,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::swiglu_dq_fp8::kSpec),
                                   dk::swiglu_dq_fp8::kSpec,
                                   t,
                                   sw,
                                   dk::swiglu_dq_fp8::grid(R),
                                   s_se1,
                                   sb.get(s_se1),
                                   s_se_sw,
                                   tags));
        }

        const int s_se2 = sb.alloc();
        p->add_mme(pf->shared_w2, S.se_hq, lw0.w2.w.addr, S.se_out_raw, 0, s_se_sw, sb.get(s_se_sw), s_se2,
                   {-1, PTAG_SE_W2_W, -1, -1});
        sb.add(s_se2, pf->shared_w2.signal_count);

        if (!pf->moe_bf16_acc) {
            const uint64_t comm_acc_sl = pf->comm_acc_f32_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::H * 4ull;
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.se_hs, DType::F32, 1u, R),
                pf_t1(lw0.w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                pf_t2(comm_acc_sl, DType::F32, Dsv41Dims::H, R),
                pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
            };
            const std::array<int, 8> tags = {-1, -1, PTAG_SE_W2_S, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 2> srfs = {4u /*mode=se_dq_to_f32*/, dk::f32_bits(0.0f)};
            p->add_tpc(pfm_isa, t, srfs, R, active_tpc_pf(R), s_se2, sb.get(s_se2), -1, 0xf, tags, {}, 0);
        } else {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.se_hs, DType::F32, 1u, R),
                pf_t1(lw0.w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(comm_send_sl, DType::BF16, Dsv41Dims::H, R),
            };
            const std::array<int, 5> tags = {-1, -1, PTAG_SE_W2_S, -1, -1};
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
            const auto sw = srfs.words();
            pf_add_spec_tpc(*p,
                            kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                            dk::fp8_dq_add_bf16::kSpec,
                            t,
                            sw,
                            dk::fp8_dq_add_bf16::grid(R, 1u),
                            s_se2,
                            sb.get(s_se2),
                            -1,
                            tags);
        }

        p->prepare();
        pf->plan_ffn_prep[sl] = std::move(p);
    }

    // 10. 45 MiB RMW-SRAM MoE Tile Plans (16 x cap128 + 8 x cap256) with TRUE MME || 24-TPC Overlap!
    auto build_moe_tile_plan = [&](uint32_t cap,
                                   const MmeTemplate& w13_tmpl,
                                   const MmeTemplate& w2_tmpl,
                                   uint64_t e_sel_addr,
                                   uint64_t tok_idx_addr,
                                   uint64_t tok_w_addr) -> std::unique_ptr<DirectPlan> {
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        const uint32_t E = lw0.fp4.n_experts;       // 96
        const uint32_t E2 = 2u * E;                 // 192 (gate + up halves zero-copy view!)
        const uint32_t I = Dsv41Dims::MOE_I;        // 2304
        const uint32_t H = Dsv41Dims::H;            // 5120
        const uint64_t exp_isa = kernels_->get(dk::fp4_expand_sram::kSpec);

        const int s_s0 = sb.alloc();
        const int s_exp1 = sb.alloc();
        const int s_w13 = sb.alloc();
        const int s_ready_w2 = sb.alloc();
        const int s_w2 = sb.alloc();

        // Stage 1 (TPC, wait -1 -> sig s_s0): Gather `cap` FP8 activations + scales into SRAM
        {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(pf->ffn_x_fp8_hbm.addr(), DType::F8, H, M),
                pf_t2(pf->ffn_x_scale_hbm.addr(), DType::F32, 1u, M),
                pf_t1(tok_idx_addr, DType::I32, cap),
                pf_t1(e_sel_addr, DType::I32, 1u),
                pf_t2(S.moe_x_tile, DType::F8, H, cap),
                pf_t2(S.moe_xs_tile, DType::F32, 1u, cap),
                pf_t1(e_sel_addr, DType::I32, 1u),
                pf_t1(e_sel_addr, DType::I32, 1u),
            };
            const std::array<uint32_t, 2> srfs = {1u /*mode=gather_tile*/, dk::f32_bits(0.0f)};
            p->add_tpc(pfm_isa, t, srfs, cap, active_tpc_pf(cap), -1, 0, s_s0, 0xf, {}, {}, 0);
            sb.add(s_s0, active_tpc_pf(cap));
        }

        // Stage 2 (TPC small_vlm=1, wait -1 -> sig s_s0): Expand w13_gate -> rmw_slot[0]
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t3(lw0.fp4.pk13.addr, DType::U8, H / 2u, I, E2),
                pf_t4(lw0.fp4.st13.addr, DType::U8, lw0.fp4.s13_width, lw0.fp4.s13_splits, I / 32u, E2),
                pf_t2(lw0.fp4.rs13.addr, DType::F32, I, E2),
                pf_t1(e_sel_addr, DType::I32, 1u),
                pf_t1(fp4_lut_hbm_.addr(), DType::I32, 256u),
                pf_t3(S.rmw_slot[0], DType::F8, H, I, 1u),
            };
            const std::array<int, 6> tags = {PTAG_FP4_PK13, PTAG_FP4_ST13, PTAG_FP4_RS13, -1, -1, -1};
            const dk::fp4_expand_sram::Srfs srfs{2, 0, -1};
            const auto sw = srfs.words();
            sb.add(s_s0,
                   pf_add_spec_tpc(*p, exp_isa, dk::fp4_expand_sram::kSpec, t, sw,
                                   dk::fp4_expand_sram::grid(I), -1, 0, s_s0, tags));
        }

        // Stage 3 (MME, wait s_s0 -> sig s_w13): w13_gate MME!
        p->add_mme(w13_tmpl, S.moe_x_tile, S.rmw_slot[0], S.moe_g_raw, 0, s_s0, sb.get(s_s0), s_w13);
        sb.add(s_w13, w13_tmpl.signal_count);

        // Stage 4 (TPC small_vlm=1, wait s_s0 -> sig s_exp1): Expand w13_up -> rmw_slot[1] (OVERLAPS w13_gate MME!)
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t3(lw0.fp4.pk13.addr, DType::U8, H / 2u, I, E2),
                pf_t4(lw0.fp4.st13.addr, DType::U8, lw0.fp4.s13_width, lw0.fp4.s13_splits, I / 32u, E2),
                pf_t2(lw0.fp4.rs13.addr, DType::F32, I, E2),
                pf_t1(e_sel_addr, DType::I32, 1u),
                pf_t1(fp4_lut_hbm_.addr(), DType::I32, 256u),
                pf_t3(S.rmw_slot[1], DType::F8, H, I, 1u),
            };
            const std::array<int, 6> tags = {PTAG_FP4_PK13, PTAG_FP4_ST13, PTAG_FP4_RS13, -1, -1, -1};
            const dk::fp4_expand_sram::Srfs srfs{2, 1, -1};
            const auto sw = srfs.words();
            sb.add(s_exp1,
                   pf_add_spec_tpc(*p, exp_isa, dk::fp4_expand_sram::kSpec, t, sw,
                                   dk::fp4_expand_sram::grid(I), s_s0, sb.get(s_s0), s_exp1, tags));
        }

        // Stage 5 (MME, wait s_exp1 -> sig s_w13): w13_up MME!
        p->add_mme(w13_tmpl, S.moe_x_tile, S.rmw_slot[1], S.moe_u_raw, 0, s_exp1, sb.get(s_exp1), s_w13);
        sb.add(s_w13, w13_tmpl.signal_count);

        // Stage 6 (TPC small_vlm=1, wait s_exp1 -> sig s_ready_w2): Expand w2 -> rmw_slot[2] (OVERLAPS w13_up MME!)
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t3(lw0.fp4.pk2.addr, DType::U8, I / 2u, H, E),
                pf_t4(lw0.fp4.st2.addr, DType::U8, lw0.fp4.s2_width, lw0.fp4.s2_splits, H / 32u, E),
                pf_t2(lw0.fp4.rs2.addr, DType::F32, H, E),
                pf_t1(e_sel_addr, DType::I32, 1u),
                pf_t1(fp4_lut_hbm_.addr(), DType::I32, 256u),
                pf_t3(S.rmw_slot[2], DType::F8, I, H, 1u),
            };
            const std::array<int, 6> tags = {PTAG_FP4_PK2, PTAG_FP4_ST2, PTAG_FP4_RS2, -1, -1, -1};
            const dk::fp4_expand_sram::Srfs srfs{1, 0, -1};
            const auto sw = srfs.words();
            sb.add(s_ready_w2,
                   pf_add_spec_tpc(*p, exp_isa, dk::fp4_expand_sram::kSpec, t, sw,
                                   dk::fp4_expand_sram::grid(H), s_exp1, sb.get(s_exp1), s_ready_w2, tags));
        }

        // Stage 7 (TPC, wait s_w13 -> sig s_ready_w2): Split Gate/Up DQ + SwiGLU(10.0) + FP8 Quant in SRAM
        {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(S.moe_g_raw, DType::BF16, I, cap),
                pf_t2(S.moe_u_raw, DType::BF16, I, cap),
                pf_t2(S.moe_xs_tile, DType::F32, 1u, cap),
                pf_t2(lw0.fp4.rs13.addr, DType::F32, 2u * I, E),
                pf_t1(e_sel_addr, DType::I32, 1u),
                pf_t1(tok_idx_addr, DType::I32, cap),
                pf_t2(S.moe_hq_tile, DType::F8, I, cap),
                pf_t2(S.moe_hs_tile, DType::F32, 1u, cap),
            };
            const std::array<int, 8> tags = {-1, -1, -1, PTAG_FP4_RS13, -1, -1, -1, -1};
            const std::array<uint32_t, 2> srfs = {2u /*mode=swiglu_split*/, dk::f32_bits(dk::dsv41::kSwigluLimit)};
            p->add_tpc(pfm_isa, t, srfs, cap, active_tpc_pf(cap), s_w13, sb.get(s_w13), s_ready_w2, 0xf, tags, {}, 0);
            sb.add(s_ready_w2, active_tpc_pf(cap));
        }

        // Stage 8 (MME, wait s_ready_w2 -> sig s_w2): w2 MME!
        p->add_mme(w2_tmpl, S.moe_hq_tile, S.rmw_slot[2], S.moe_out_raw, 0, s_ready_w2, sb.get(s_ready_w2), s_w2);
        sb.add(s_w2, w2_tmpl.signal_count);

        // Stage 9 (TPC, wait s_w2 -> sig -1): W2 DQ + Routing Weight + FP32 In-Place Scatter-Add into comm_acc_f32!
        //   (Eliminates all intermediate BF16 roundings across experts; legacy Mode 3 BF16 available via EP4_DIRECT_PREFILL_MOE_BF16_ACC=1)
        {
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(S.moe_out_raw, DType::BF16, H, cap),
                pf_t2(S.moe_hs_tile, DType::F32, 1u, cap),
                pf_t2(lw0.fp4.rs2.addr, DType::F32, H, E),
                pf_t1(e_sel_addr, DType::I32, 1u),
                pf_t1(tok_idx_addr, DType::I32, cap),
                pf_t1(tok_w_addr, DType::F32, cap),
                pf->moe_bf16_acc ? pf_t2(pf->comm_send_hbm.addr(), DType::BF16, H, M)
                                 : pf_t2(pf->comm_acc_f32_hbm.addr(), DType::F32, H, M),
                pf_t1(e_sel_addr, DType::I32, 1u),
            };
            const std::array<int, 8> tags = {-1, -1, PTAG_FP4_RS2, -1, -1, -1, -1, -1};
            const std::array<uint32_t, 2> srfs = {
                pf->moe_bf16_acc ? 3u /*scatter_add_bf16*/ : 5u /*scatter_add_f32*/,
                dk::f32_bits(0.0f),
            };
            p->add_tpc(pfm_isa, t, srfs, cap, active_tpc_pf(cap), s_w2, sb.get(s_w2), -1, 0xf, tags, {}, 0);
        }

        p->prepare();
        return p;
    };

    if (pf->has_moe_cap32) {
        for (uint32_t i = 0; i < kMoe32Wave; ++i) {
            pf->plan_moe_32[i] = build_moe_tile_plan(32u,
                                                     pf->moe_w13_32,
                                                     pf->moe_w2_32,
                                                     pf->moe32_e_sel_hbm.addr() + uint64_t(i) * 256ull,
                                                     pf->moe32_tok_idx_hbm.addr() + uint64_t(i) * 32ull * 4ull,
                                                     pf->moe32_tok_w_hbm.addr() + uint64_t(i) * 32ull * 4ull);
        }
    }
    if (pf->has_moe_cap64) {
        for (uint32_t i = 0; i < kMoe64Wave; ++i) {
            pf->plan_moe_64[i] = build_moe_tile_plan(64u,
                                                     pf->moe_w13_64,
                                                     pf->moe_w2_64,
                                                     pf->moe64_e_sel_hbm.addr() + uint64_t(i) * 256ull,
                                                     pf->moe64_tok_idx_hbm.addr() + uint64_t(i) * 64ull * 4ull,
                                                     pf->moe64_tok_w_hbm.addr() + uint64_t(i) * 64ull * 4ull);
        }
    }
    for (uint32_t i = 0; i < kMoe128Wave; ++i) {
        pf->plan_moe_128[i] = build_moe_tile_plan(128u,
                                                  pf->moe_w13_128,
                                                  pf->moe_w2_128,
                                                  pf->moe128_e_sel_hbm.addr() + uint64_t(i) * 256ull,
                                                  pf->moe128_tok_idx_hbm.addr() + uint64_t(i) * 128ull * 4ull,
                                                  pf->moe128_tok_w_hbm.addr() + uint64_t(i) * 128ull * 4ull);
    }
    for (uint32_t i = 0; i < kMoe256Wave; ++i) {
        pf->plan_moe_256[i] = build_moe_tile_plan(256u,
                                                  pf->moe_w13_256,
                                                  pf->moe_w2_256,
                                                  pf->moe256_e_sel_hbm.addr() + uint64_t(i) * 256ull,
                                                  pf->moe256_tok_idx_hbm.addr() + uint64_t(i) * 256ull * 4ull,
                                                  pf->moe256_tok_w_hbm.addr() + uint64_t(i) * 256ull * 4ull);
    }

    // 10b. plan_moe_finalize[0..7]: Single-round FP32 comm_acc_f32 -> BF16 comm_send for R_tot = (ns_idx+1)*512 (0 patches!)
    if (!pf->moe_bf16_acc) {
        for (uint32_t ns_idx = 0; ns_idx < kMaxSlices; ++ns_idx) {
            const uint32_t R_tot = (ns_idx + 1u) * R;
            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(pf->comm_acc_f32_hbm.addr(), DType::F32, Dsv41Dims::H, R_tot),
                pf_t2(pf->comm_send_hbm.addr(), DType::BF16, Dsv41Dims::H, R_tot),
                pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf->zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const std::array<uint32_t, 2> srfs = {6u /*mode=f32_to_bf16*/, dk::f32_bits(0.0f)};
            p->add_tpc(pfm_isa, t, srfs, R_tot, active_tpc_pf(R_tot), -1, 0, -1, 0xf, {}, {}, 0);
            p->prepare();
            pf->plan_moe_finalize[ns_idx] = std::move(p);
        }
    }

    // 11. plan_post_ffn[0..7] (R=512 per slice, 0 patch tags -> ALL n_slices run in ONE rt_->run_chain!)
    for (uint32_t sl = 0; sl < kMaxSlices; ++sl) {
        const uint64_t comm_recv_sl = pf_comm_recv + uint64_t(sl) * R * Dsv41Dims::H * 2ull;
        const uint64_t x_res_sl = pf->x_res_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull;
        const uint64_t ffn_post_sl = pf->ffn_hc_post_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * 4ull;
        const uint64_t ffn_comb_sl = pf->ffn_hc_comb_hbm.addr() + uint64_t(sl) * R * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4ull;
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        const std::array<DirectTpcTensor, 7> t = {
            pf_t2(comm_recv_sl, DType::BF16, Dsv41Dims::H, R),
            pf_t2(pf->pre_mix_hbm.addr(), DType::F32, 1u, R),
            pf_t1(lw0.w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
            pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
            pf_t2(ffn_post_sl, DType::F32, Dsv41Dims::HC_MULT, R),
            pf_t3(ffn_comb_sl, DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
            pf_t3(x_res_sl, DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
        };
        const dk::hc_post_res::Srfs srfs{0u, 1u};
        const auto sw = srfs.words();
        pf_add_spec_tpc(*p,
                        kernels_->get(dk::hc_post_res::kSpec),
                        dk::hc_post_res::kSpec,
                        t,
                        sw,
                        dk::hc_post_res::grid(R, 1u),
                        -1,
                        0,
                        -1);
        p->prepare();
        pf->plan_post_ffn[sl] = std::move(p);
    }

    // 12. plan_mtp_seed (R=512, slice-patchable; scatters ONLY final <= 176 unique slots into mtp_win_kv_hbm_!)
    if (resident_.weights.mtp.size() >= Dsv41Topology::kNumMtpLayers &&
        resident_.weights.mtp[0].f8_main_proj.valid()) {
        const auto& mtp0 = resident_.weights.mtp.at(0);
        auto p = std::make_unique<DirectPlan>(*rt_, 0);
        PfSobBook sb;

        const int s_cat = sb.alloc();
        {
            const std::array<DirectTpcTensor, 6> t = {
                pf_t2(pf->target_h_hbm[0].addr(), DType::BF16, Dsv41Dims::H, R),
                pf_t2(pf->target_h_hbm[1].addr(), DType::BF16, Dsv41Dims::H, R),
                pf_t2(pf->target_h_hbm[2].addr(), DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.mtp_main_fp8, DType::F8, 3u * Dsv41Dims::H, R),
                pf_t2(S.mtp_main_s, DType::F32, 1u, R),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
            };
            const std::array<int, 6> tags = {PTAG_TARGET_H0, PTAG_TARGET_H1, PTAG_TARGET_H2, -1, -1, -1};
            const dk::mtp_dspark_prep::Srfs srfs{
                dk::mtp_dspark_prep::kModeMtp0FuseQuant,
                dk::mtp_dspark_prep::kFlagM0UsePow2 | dk::mtp_dspark_prep::kFlagM0PreAveraged,
                1u,
            };
            const auto sw = srfs.words();
            sb.add(s_cat,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::mtp_dspark_prep::kSpec),
                                   dk::mtp_dspark_prep::kSpec,
                                   t,
                                   sw,
                                   dk::mtp_dspark_prep::grid(R),
                                   -1,
                                   0,
                                   s_cat,
                                   tags));
        }

        const int s_mp = sb.alloc();
        p->add_mme(pf->mtp_main_proj, S.mtp_main_fp8, mtp0.f8_main_proj.w.addr, S.mtp_main_raw, 0, s_cat, sb.get(s_cat), s_mp);
        sb.add(s_mp, pf->mtp_main_proj.signal_count);

        const int s_mdq = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S.mtp_main_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.mtp_main_s, DType::F32, 1u, R),
                pf_t1(mtp0.f8_main_proj.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                pf_t2(S.mtp_main_raw, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.mtp_main_dq, DType::BF16, Dsv41Dims::H, R),
            };
            const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
            const auto sw = srfs.words();
            sb.add(s_mdq,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::fp8_dq_add_bf16::kSpec),
                                   dk::fp8_dq_add_bf16::kSpec,
                                   t,
                                   sw,
                                   dk::fp8_dq_add_bf16::grid(R, 1u),
                                   s_mp,
                                   sb.get(s_mp),
                                   s_mdq));
        }

        const int s_mnorm = sb.alloc();
        {
            const std::array<DirectTpcTensor, 5> t = {
                pf_t2(S.mtp_main_dq, DType::BF16, Dsv41Dims::H, R),
                pf_t1(mtp0.main_norm.addr, DType::BF16, Dsv41Dims::H),
                pf_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                pf_t2(S.x_fp8, DType::F8, Dsv41Dims::H, R),
                pf_t2(S.x_scale, DType::F32, 1u, R),
            };
            const dk::rmsnorm_fp8::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::H),
                dk::rmsnorm_fp8::kFlagUsePow2 | dk::rmsnorm_fp8::kFlagWriteNormed,
            };
            const auto sw = srfs.words();
            sb.add(s_mnorm,
                   pf_add_spec_tpc(*p,
                                   kernels_->get(dk::rmsnorm_fp8::kSpec),
                                   dk::rmsnorm_fp8::kSpec,
                                   t,
                                   sw,
                                   dk::rmsnorm_fp8::grid(R),
                                   s_mdq,
                                   sb.get(s_mdq),
                                   s_mnorm));
        }

        int prev_sob = s_mnorm;
        for (uint32_t st = 0; st < Dsv41Topology::kNumMtpLayers; ++st) {
            const auto& mlw = resident_.weights.mtp.at(st).block;
            const int s_mme = sb.alloc();
            p->add_mme(pf->wqa_kv, S.x_fp8, mlw.qa_kv.w.addr, S.qa_kv_raw, 0, prev_sob, sb.get(prev_sob), s_mme);
            sb.add(s_mme, pf->wqa_kv.signal_count);

            const int s_dq = sb.alloc();
            {
                const std::array<DirectTpcTensor, 5> t = {
                    pf_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                    pf_t2(S.x_scale, DType::F32, 1u, R),
                    pf_t1(mlw.qa_kv.s_interleaved.addr, DType::F32, Dsv41Dims::QA_KV_DIM),
                    pf_t2(S.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                    pf_t2(S.qa_kv_dq, DType::BF16, Dsv41Dims::QA_KV_DIM, R),
                };
                const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, 1u};
                const auto sw = srfs.words();
                sb.add(s_dq,
                       pf_add_spec_tpc(*p,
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
                pf_t3(pf->q_all_hbm.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                pf_t3(pf->q_all_hbm.addr(), DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R),
                pf_t2(S.qa_kv_dq + uint64_t(Dsv41Dims::Q_LORA) * 2ull,
                      DType::BF16,
                      Dsv41Dims::KV_DIM,
                      R,
                      Dsv41Dims::QA_KV_DIM),
                pf_t1(mlw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM),
                pf_t3(mtp_ring_base, DType::BF16, Dsv41Dims::KV_DIM, Dsv41Topology::kWindowBufCap, max_batch_),
                pf_t1(pf->rope_pos_hbm.addr(), DType::I32, R),
                pf_t2(pf->mtp_kv_slots_hbm.addr(), DType::I32, 2u, R),
                pf_t2(rope_base_cos_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
                pf_t2(rope_base_sin_hbm_.addr(), DType::F32, 32u, max_rope_seq_),
            };
            const std::array<int, 9> tags = {-1, -1, -1, -1, -1, PTAG_ROPE_POS, PTAG_MTP_KV_SLOTS, -1, -1};
            const dk::mla_rope_kv_scatter::Srfs srfs{
                dk::dsv41::kRmsNormEps,
                1.0f / float(Dsv41Dims::KV_DIM),
                dk::mla_rope_kv_scatter::kFlagDoKvScatter,
            };
            const auto sw = srfs.words();
            const uint32_t c = pf_add_spec_tpc(*p,
                                               kernels_->get(dk::mla_rope_kv_scatter::kSpec),
                                               dk::mla_rope_kv_scatter::kSpec,
                                               t,
                                               sw,
                                               dk::mla_rope_kv_scatter::grid(R),
                                               s_dq,
                                               sb.get(s_dq),
                                               s_sc,
                                               tags);
            if (s_sc >= 0) sb.add(s_sc, c);
            prev_sob = s_sc;
        }
        p->prepare();
        pf->plan_mtp_seed = std::move(p);
    }

    prefill_rt_ = std::move(pf);
    if (rank_ == 0) {
        const char* sel_mode = prefill_rt_->has_sel_pf64_f8 ? "fp8-cached"
                                                            : (prefill_rt_->has_sel_pf64 ? "bf16-sram" : "fallback-r48");
        std::printf(
            "[dsv41_prefill] %s | hc_proj_mme=%s | sel_pf64=%s | moe_acc=%s | cap32=%s cap64=%s wave=%u/%u/%u/%u | emit_tiers=%zu\n",
            prefill_rt_->sram.report().c_str(),
            prefill_rt_->has_hc_proj_mme ? "ON" : "fallback-tpc",
            sel_mode,
            prefill_rt_->moe_bf16_acc ? "bf16" : "f32",
            prefill_rt_->has_moe_cap32 ? "ON" : "off",
            prefill_rt_->has_moe_cap64 ? "ON" : "off",
            kMoe32Wave,
            kMoe64Wave,
            kMoe128Wave,
            kMoe256Wave,
            prefill_rt_->idx_emit_tiers.size());
        std::fflush(stdout);
    }
}

// =============================================================================
// Macro-Chunk Prefill Execution (Up to 4096 Tokens per 96-Expert FP4 MoE Pass!)
// =============================================================================

void Dsv41FullEngine::run_prefill_macro_chunk(int32_t slot_id,
                                              const int32_t* token_ids,
                                              uint32_t n_tokens,
                                              uint32_t start_pos,
                                              bool compute_logits,
                                              bool seed_mtp,
                                              const SamplingOptions& opt,
                                              int32_t& out_last_token) {
    if (!prefill_rt_ || n_tokens == 0 || n_tokens > PrefillMacroSramLayout::kMaxMacro) {
        throw std::invalid_argument("run_prefill_macro_chunk: invalid n_tokens or uninitialized prefill_rt_");
    }

    const auto t_total0 = std::chrono::steady_clock::now();
    auto add_ms = [](double& dst, const std::chrono::steady_clock::time_point& ts) {
        dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
    };

    PrefillMacroRuntime& pf = *prefill_rt_;
    PrefillMacroRuntime::SubProf sp{};
    constexpr uint32_t R = PrefillMacroSramLayout::kSliceR;  // 512
    const uint32_t n_slices = (n_tokens + R - 1u) / R;       // 1..8
    const uint32_t Tp_pad = n_slices * R;

    // 1. Update Engram compressed token history for all real tokens before Layer 1
    const auto t_meta0 = std::chrono::steady_clock::now();
    if (engram_hasher_.initialized()) {
        auto& hist = slots_[static_cast<size_t>(slot_id)].engram_history;
        const size_t need_len = static_cast<size_t>(start_pos + n_tokens);
        if (hist.size() < need_len) hist.resize(need_len, EngramDims::kDeadToken);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            hist[static_cast<size_t>(start_pos + i)] = engram_hasher_.compress_token(token_ids[i]);
        }
    }

    // 2. Build & Upload ALL slice metadata ONCE before Layer 0 (ZERO per-layer metadata uploads!)
    const uint32_t mtp_keep_beg =
        (n_tokens > Dsv41Topology::kWindowRingDepth) ? (n_tokens - Dsv41Topology::kWindowRingDepth) : 0u;
    const uint32_t tail_sl_beg = mtp_keep_beg / R;  // at most 2 slices overlap [n_tokens - 176 .. n_tokens - 1]!

    std::vector<int32_t> tok_ids(Tp_pad, 0);
    std::vector<int32_t> rope_pos(Tp_pad, 0);
    std::vector<int32_t> comp_pos(Tp_pad, -1);
    std::vector<int32_t> win_lin_slots(2u * Tp_pad, -1);
    std::vector<int32_t> comp_gpos_r2(Tp_pad, 0);
    std::vector<int32_t> comp_slots_r2(2u * Tp_pad, -1);
    std::vector<int32_t> comp_slots_r1(2u * Tp_pad, -1);
    std::vector<int32_t> comp_lat_slots_r2(2u * Tp_pad, -1);
    std::vector<int32_t> comp_lat_slots_r1(2u * Tp_pad, -1);
    std::vector<int32_t> mtp_kv_slots(2u * Tp_pad, -1);
    std::vector<uint16_t> win_mask(size_t(Tp_pad) * Dsv41Topology::kWindowBufCap, kPfBf16NegInf);
    std::vector<uint16_t> sel_win_mask(size_t(Tp_pad) * Dsv41Topology::kWindowBufCap, kPfBf16NegInf);
    std::vector<uint16_t> comp_mask_r2(size_t(Tp_pad) * Dsv41Topology::kCompTileW, kPfBf16NegInf);
    std::vector<uint16_t> comp_mask_r1(size_t(Tp_pad) * Dsv41Topology::kCompTileW, kPfBf16NegInf);
    std::vector<int32_t> win_g_src(size_t(n_slices) * 256u, -1);
    std::vector<int32_t> win_g_dst(size_t(n_slices) * 256u, -1);
    std::vector<int32_t> win_s_src(size_t(n_slices) * 256u, -1);
    std::vector<int32_t> win_s_dst(size_t(n_slices) * 256u, -1);

    // Sub-tile layout for K6 long-context attention: 10 x 48 + 2 x 16 = 512
    constexpr std::array<uint32_t, 12> kSubBeg = {0, 48, 96, 144, 192, 240, 288, 336, 384, 432, 480, 496};
    constexpr std::array<uint32_t, 12> kSubLen = {48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 16, 16};

    for (uint32_t sl = 0; sl < n_slices; ++sl) {
        const uint32_t sl_tok_beg = sl * R;
        const uint32_t n_real = std::min<uint32_t>(R, n_tokens - sl_tok_beg);
        const uint32_t slice_start = start_pos + sl_tok_beg;

        // Pre-slice window gather indices (up to 128 prior rows from ring -> win_lin_kv[128 - n_prev .. 127])
        const uint32_t n_prev = std::min<uint32_t>(slice_start, Dsv41Topology::kSlidingWindow);
        for (uint32_t k = 0; k < n_prev; ++k) {
            const uint32_t p = slice_start - n_prev + k;
            win_g_src[size_t(sl) * 256u + k] = static_cast<int32_t>(p % Dsv41Topology::kWindowRingDepth);
            win_g_dst[size_t(sl) * 256u + k] = static_cast<int32_t>(Dsv41Topology::kSlidingWindow - n_prev + k);
        }

        // Post-slice window scatter indices (final min(n_real, 176) rows of win_lin_kv[128..] -> ring)
        const uint32_t n_save = std::min<uint32_t>(n_real, Dsv41Topology::kWindowRingDepth);
        const uint32_t save_r0 = n_real - n_save;
        for (uint32_t k = 0; k < n_save; ++k) {
            const uint32_t r = save_r0 + k;
            const uint32_t p = slice_start + r;
            win_s_src[size_t(sl) * 256u + k] = static_cast<int32_t>(Dsv41Topology::kSlidingWindow + r);
            win_s_dst[size_t(sl) * 256u + k] = static_cast<int32_t>(p % Dsv41Topology::kWindowRingDepth);
        }

        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t idx = sl_tok_beg + r;
            const bool is_real = (r < n_real);
            const uint32_t qt = r / PrefillMacroSramLayout::kQTile;
            const uint32_t dr = r - qt * PrefillMacroSramLayout::kQTile;

            uint16_t* wm = win_mask.data() + size_t(idx) * Dsv41Topology::kWindowBufCap;
            uint16_t* cm2 = comp_mask_r2.data() + size_t(idx) * Dsv41Topology::kCompTileW;
            uint16_t* cm1 = comp_mask_r1.data() + size_t(idx) * Dsv41Topology::kCompTileW;

            if (is_real) {
                const int32_t pos = static_cast<int32_t>(slice_start + r);
                tok_ids[idx] = token_ids[idx];
                rope_pos[idx] = pos;
                comp_pos[idx] = pos;
                win_lin_slots[2u * idx + 0u] = static_cast<int32_t>(Dsv41Topology::kSlidingWindow + r);
                win_lin_slots[2u * idx + 1u] = 0;
                const uint32_t u_base = slot_unit_base_[static_cast<size_t>(slot_id)];
                const uint32_t cu_base = slot_comp_unit_base_[static_cast<size_t>(slot_id)];
                const uint32_t u_rows_r2 = unit_rows_per_pool_[0];
                const uint32_t u_rows_r1 = unit_rows_per_pool_[3];
                const uint32_t g2 = static_cast<uint32_t>(pos / 2);
                const uint32_t g1 = static_cast<uint32_t>(pos);
                comp_gpos_r2[idx] = std::max<int32_t>(0, pos - 1);
                comp_slots_r2[2u * idx + 0u] = static_cast<int32_t>(g2 % u_rows_r2);
                comp_slots_r2[2u * idx + 1u] = static_cast<int32_t>(u_base + (g2 / u_rows_r2));
                comp_slots_r1[2u * idx + 0u] = static_cast<int32_t>(g1 % u_rows_r1);
                comp_slots_r1[2u * idx + 1u] = static_cast<int32_t>(u_base + (g1 / u_rows_r1));
                comp_lat_slots_r2[2u * idx + 0u] = static_cast<int32_t>(g2 % u_rows_r2);
                comp_lat_slots_r2[2u * idx + 1u] =
                    static_cast<int32_t>(enable_kv_offload_ ? cu_base : (u_base + (g2 / u_rows_r2)));
                comp_lat_slots_r1[2u * idx + 0u] = static_cast<int32_t>(g1 % u_rows_r1);
                comp_lat_slots_r1[2u * idx + 1u] =
                    static_cast<int32_t>(enable_kv_offload_ ? cu_base : (u_base + (g1 / u_rows_r1)));
                if (idx >= mtp_keep_beg) {
                    mtp_kv_slots[2u * idx + 0u] = static_cast<int32_t>(uint32_t(pos) % Dsv41Topology::kWindowRingDepth);
                    mtp_kv_slots[2u * idx + 1u] = slot_id;
                }

                // pfQ64 sliding-window mask: col c corresponds to p_k = slice_start - 128 + qt*64 + c
                const int32_t base_k = static_cast<int32_t>(slice_start) - 128 + static_cast<int32_t>(qt * 64u);
                const uint32_t c_lo = dr + 1u;
                const uint32_t c_hi = dr + Dsv41Topology::kSlidingWindow;
                for (uint32_t c = c_lo; c <= c_hi; ++c) {
                    if (base_k + static_cast<int32_t>(c) >= 0) wm[c] = kPfBf16Zero;
                }

                // Compressed dense masks (used when clen_end <= 512)
                const uint32_t vis2 = std::min<uint32_t>(static_cast<uint32_t>(pos + 1) / 2u, Dsv41Topology::kCompTileW);
                for (uint32_t c = 0; c < vis2; ++c) cm2[c] = kPfBf16Zero;
                const uint32_t vis1 = std::min<uint32_t>(static_cast<uint32_t>(pos + 1), Dsv41Topology::kCompTileW);
                for (uint32_t c = 0; c < vis1; ++c) cm1[c] = kPfBf16Zero;
            } else {
                tok_ids[idx] = 0;
                rope_pos[idx] = 0;
                comp_pos[idx] = -1;  // causes direct_kv_compress_r2_safe to mark valid=0 and skip scatter!
                win_lin_slots[2u * idx + 0u] = -1;
                win_lin_slots[2u * idx + 1u] = 0;
                comp_gpos_r2[idx] = 0;
                comp_slots_r2[2u * idx + 0u] = -1;
                comp_slots_r2[2u * idx + 1u] = slot_id;
                comp_slots_r1[2u * idx + 0u] = -1;
                comp_slots_r1[2u * idx + 1u] = slot_id;
                comp_lat_slots_r2[2u * idx + 0u] = -1;
                comp_lat_slots_r2[2u * idx + 1u] = slot_id;
                comp_lat_slots_r1[2u * idx + 0u] = -1;
                comp_lat_slots_r1[2u * idx + 1u] = slot_id;
                mtp_kv_slots[2u * idx + 0u] = -1;
                mtp_kv_slots[2u * idx + 1u] = slot_id;
                wm[0] = kPfBf16Zero;  // keep col 0 unmasked on pad rows so tile-0 softmax never sees all -inf!
            }
        }

        // Sub-tile sliding-window masks for long-context K6 (10 x 48 + 2 x 16)
        for (size_t si = 0; si < kSubBeg.size(); ++si) {
            const uint32_t rb = kSubBeg[si];
            const uint32_t rl = kSubLen[si];
            const int32_t base_k = static_cast<int32_t>(slice_start) - 128 + static_cast<int32_t>(rb);
            for (uint32_t dr = 0; dr < rl; ++dr) {
                const uint32_t r = rb + dr;
                const uint32_t idx = sl_tok_beg + r;
                uint16_t* swm = sel_win_mask.data() + size_t(idx) * Dsv41Topology::kWindowBufCap;
                if (r < n_real) {
                    const uint32_t c_lo = dr + 1u;
                    const uint32_t c_hi = dr + Dsv41Topology::kSlidingWindow;
                    for (uint32_t c = c_lo; c <= c_hi; ++c) {
                        if (base_k + static_cast<int32_t>(c) >= 0) swm[c] = kPfBf16Zero;
                    }
                } else {
                    swm[0] = kPfBf16Zero;
                }
            }
        }
    }

    const std::array<DirectRuntime::UploadSpan, 18> init_ups = {{
        {tok_ids.data(), pf.tok_ids_hbm.addr(), tok_ids.size() * sizeof(int32_t)},
        {rope_pos.data(), pf.rope_pos_hbm.addr(), rope_pos.size() * sizeof(int32_t)},
        {comp_pos.data(), pf.comp_pos_hbm.addr(), comp_pos.size() * sizeof(int32_t)},
        {win_lin_slots.data(), pf.win_lin_slots_hbm.addr(), win_lin_slots.size() * sizeof(int32_t)},
        {comp_gpos_r2.data(), pf.comp_gpos_r2_hbm.addr(), comp_gpos_r2.size() * sizeof(int32_t)},
        {comp_slots_r2.data(), pf.comp_slots_r2_hbm.addr(), comp_slots_r2.size() * sizeof(int32_t)},
        {comp_slots_r1.data(), pf.comp_slots_r1_hbm.addr(), comp_slots_r1.size() * sizeof(int32_t)},
        {comp_lat_slots_r2.data(), pf.comp_lat_slots_r2_hbm.addr(), comp_lat_slots_r2.size() * sizeof(int32_t)},
        {comp_lat_slots_r1.data(), pf.comp_lat_slots_r1_hbm.addr(), comp_lat_slots_r1.size() * sizeof(int32_t)},
        {mtp_kv_slots.data(), pf.mtp_kv_slots_hbm.addr(), mtp_kv_slots.size() * sizeof(int32_t)},
        {win_mask.data(), pf.win_mask_hbm.addr(), win_mask.size() * sizeof(uint16_t)},
        {sel_win_mask.data(), pf.sel_win_mask_hbm.addr(), sel_win_mask.size() * sizeof(uint16_t)},
        {comp_mask_r2.data(), pf.comp_mask_r2_hbm.addr(), comp_mask_r2.size() * sizeof(uint16_t)},
        {comp_mask_r1.data(), pf.comp_mask_r1_hbm.addr(), comp_mask_r1.size() * sizeof(uint16_t)},
        {win_g_src.data(), pf.win_g_src_idx_hbm.addr(), win_g_src.size() * sizeof(int32_t)},
        {win_g_dst.data(), pf.win_g_dst_idx_hbm.addr(), win_g_dst.size() * sizeof(int32_t)},
        {win_s_src.data(), pf.win_s_src_idx_hbm.addr(), win_s_src.size() * sizeof(int32_t)},
        {win_s_dst.data(), pf.win_s_dst_idx_hbm.addr(), win_s_dst.size() * sizeof(int32_t)},
    }};
    rt_->upload_batch_sync(init_ups);
    add_ms(sp.meta_ms, t_meta0);

    // Slice byte-offset helpers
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

    // 3. Embedding across all slices in ONE rt_->run_chain (0 patch_addr, 1 host sync!)
    {
        const auto t_emb = std::chrono::steady_clock::now();
        std::array<DirectPlan*, kMaxSlices> emb_chain{};
        for (uint32_t sl = 0; sl < n_slices; ++sl) emb_chain[sl] = pf.plan_embed[sl].get();
        (void)rt_->run_chain(std::span<DirectPlan* const>(emb_chain.data(), n_slices));
        add_ms(sp.embed_ms, t_emb);
    }

    // Host scratch buffers reused across all 40 layers (ZERO per-layer heap churn!)
    std::vector<int32_t> host_topk_idx(size_t(n_tokens) * Dsv41Dims::TOPK);
    std::vector<float> host_topk_w(size_t(n_tokens) * Dsv41Dims::TOPK);
    std::array<std::vector<uint32_t>, Dsv41Dims::N_LOCAL_EXPERTS> exp_toks;
    std::array<std::vector<float>, Dsv41Dims::N_LOCAL_EXPERTS> exp_wts;
    struct MoeTileJob {
        int32_t e_local = 0;
        uint32_t count = 0;
        std::array<int32_t, 256> tok_idx{};
        std::array<float, 256> tok_w{};
    };
    std::vector<MoeTileJob> tiles_32;
    std::vector<MoeTileJob> tiles_64;
    std::vector<MoeTileJob> tiles_128;
    std::vector<MoeTileJob> tiles_256;
    tiles_32.reserve(96);
    tiles_64.reserve(64);
    tiles_128.reserve(64);
    tiles_256.reserve(64);
    std::vector<int32_t> wave32_esel(size_t(kMoe32Wave) * 64u, -1);
    std::vector<int32_t> wave32_idx(size_t(kMoe32Wave) * 32u, -1);
    std::vector<float> wave32_w(size_t(kMoe32Wave) * 32u, 0.0f);
    std::vector<int32_t> wave64_esel(size_t(kMoe64Wave) * 64u, -1);
    std::vector<int32_t> wave64_idx(size_t(kMoe64Wave) * 64u, -1);
    std::vector<float> wave64_w(size_t(kMoe64Wave) * 64u, 0.0f);
    std::vector<int32_t> wave128_esel(size_t(kMoe128Wave) * 64u, -1);
    std::vector<int32_t> wave128_idx(size_t(kMoe128Wave) * 128u, -1);
    std::vector<float> wave128_w(size_t(kMoe128Wave) * 128u, 0.0f);
    std::vector<int32_t> wave256_esel(size_t(kMoe256Wave) * 64u, -1);
    std::vector<int32_t> wave256_idx(size_t(kMoe256Wave) * 256u, -1);
    std::vector<float> wave256_w(size_t(kMoe256Wave) * 256u, 0.0f);

    const uint32_t n_layers = static_cast<uint32_t>(resident_.weights.layers.size());

    // 4. Full 40-Layer Backbone (Layer-Outer -> Slice-Inner Attention/Shared + Macro-Amortized 45 MiB RMW-SRAM MoE!)
    for (uint32_t li = 0; li < n_layers; ++li) {
        const auto& lw = resident_.weights.layers.at(li);
        const uint32_t ratio = Dsv41Topology::compress_ratio(li);
        const bool has_comp = (ratio > 0u);
        const bool is_kv_src = Dsv41Topology::is_kv_source(li);
        const bool is_idx_src = Dsv41Topology::is_index_source(li);
        const int pool = Dsv41Topology::kv_pool_index(li);
        const uint64_t cos_addr = has_comp ? rope_yarn_cos_hbm_.addr() : rope_base_cos_hbm_.addr();
        const uint64_t sin_addr = has_comp ? rope_yarn_sin_hbm_.addr() : rope_base_sin_hbm_.addr();

        // 4a. Optional Engram (L1, L14) across slices
        if (Dsv41Topology::is_engram_layer(li)) {
            const auto t_eng = std::chrono::steady_clock::now();
            const uint32_t hidx = Dsv41Topology::engram_hash_idx(li);
            const auto& hist = slots_[static_cast<size_t>(slot_id)].engram_history;
            std::vector<int64_t> row_ids(size_t(R) * EngramDims::kHashCols, -1);
            std::vector<int32_t> tok_mask(R, 0);
            std::vector<uint8_t> packed(size_t(R) * EngramDims::kHashCols * EngramDims::kPackedRowBytes, 0u);

            for (uint32_t sl = 0; sl < n_slices; ++sl) {
                const uint32_t sl_tok_beg = sl * R;
                const uint32_t n_real = std::min<uint32_t>(R, n_tokens - sl_tok_beg);
                std::fill(row_ids.begin(), row_ids.end(), -1);
                std::fill(tok_mask.begin(), tok_mask.end(), 0);
                if (engram_hasher_.initialized()) {
                    std::array<int64_t, EngramDims::kHashCols> h24{};
                    for (uint32_t r = 0; r < n_real; ++r) {
                        tok_mask[r] = 1;
                        engram_hasher_.hash_position(hidx, hist, static_cast<int32_t>(start_pos + sl_tok_beg + r), h24);
                        std::memcpy(row_ids.data() + size_t(r) * EngramDims::kHashCols, h24.data(), h24.size() * sizeof(int64_t));
                    }
                }
                engram_store_.gather_packed(hidx, row_ids, packed.data());
                const std::array<DirectRuntime::UploadSpan, 2> ups = {{
                    {packed.data(), pf.engram_packed_hbm.addr(), packed.size()},
                    {tok_mask.data(), pf.engram_tok_mask_hbm.addr(), tok_mask.size() * sizeof(int32_t)},
                }};
                rt_->upload_batch_sync(ups);
                pf.plan_engram[hidx]->patch_addr(PTAG_X_RES, sl_x_res(sl));
                (void)pf.plan_engram[hidx]->run();
            }
            add_ms(profile_.prefill_engram_ms, t_eng);
            add_ms(sp.engram_ms, t_eng);
        }

        // 4b. Attention across slices sl = 0 .. n_slices - 1
        {
            const auto t_attn = std::chrono::steady_clock::now();

            // Select & patch layer weights ONCE for this layer!
            DirectPlan& p_pre = is_kv_src ? ((ratio == 2) ? *pf.plan_attn_pre_kv_r2 : *pf.plan_attn_pre_kv_r1)
                                          : (is_idx_src ? *pf.plan_attn_pre_idx : *pf.plan_attn_pre_plain);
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
            p_pre.patch_addr(PTAG_QB_W, lw.qb.w.addr);
            p_pre.patch_addr(PTAG_QB_S, lw.qb.s_interleaved.addr);
            p_pre.patch_addr(PTAG_KV_NORM, lw.kv_norm.addr);
            p_pre.patch_addr(PTAG_ROPE_COS, cos_addr);
            p_pre.patch_addr(PTAG_ROPE_SIN, sin_addr);
            if (is_idx_src) {
                p_pre.patch_addr(PTAG_IDX_WPROJ, lw.idx_weights_proj.addr);
            }
            if (is_kv_src && pool >= 0) {
                p_pre.patch_addr(PTAG_COMP_WKV, lw.comp_wkv.addr);
                if (ratio == 2) {
                    p_pre.patch_addr(PTAG_COMP_WGATE, lw.comp_wgate.addr);
                    p_pre.patch_addr(TAG_COMP_KV_STATE, comp_kv_state_slot_addr(static_cast<uint32_t>(pool), slot_id));
                    p_pre.patch_addr(TAG_COMP_SC_STATE, comp_score_state_slot_addr(static_cast<uint32_t>(pool), slot_id));
                }
                p_pre.patch_addr(PTAG_COMP_NORM, lw.comp_norm.addr);
                p_pre.patch_addr(PTAG_IDX_WK, lw.idx_wk.addr);
                p_pre.patch_addr(PTAG_IDX_K_NORM, lw.idx_k_norm.addr);
                p_pre.patch_addr(PTAG_GLOBAL_COMP_KV, global_comp_kv_hbm_[pool].addr());
                p_pre.patch_addr(PTAG_GLOBAL_IDX_K, global_idx_k_hbm_[pool].addr());
            }

            DirectPlan& p_post = *pf.plan_attn_post;
            p_post.patch_addr(PTAG_WOA_W0, lw.wo_a.group_w_addr(0));
            p_post.patch_addr(PTAG_WOA_W1, lw.wo_a.group_w_addr(1));
            p_post.patch_addr(PTAG_WOA_S, lw.wo_a.s_interleaved.addr);
            p_post.patch_addr(PTAG_WOB_W, lw.wo_b.w.addr);
            p_post.patch_addr(PTAG_WOB_S, lw.wo_b.s_interleaved.addr);

            const uint64_t win_slot_addr = backbone_win_slot_addr(li, slot_id);
            pf.plan_win_gather->patch_addr(PTAG_WIN_COPY_SRC_KV, win_slot_addr);
            pf.plan_win_scatter->patch_addr(PTAG_WIN_COPY_DST_KV, win_slot_addr);

            for (uint32_t sl = 0; sl < n_slices; ++sl) {
                const uint32_t sl_tok_beg = sl * R;
                const uint32_t n_real = std::min<uint32_t>(R, n_tokens - sl_tok_beg);
                const uint32_t slice_start = start_pos + sl_tok_beg;
                const uint32_t slice_end = slice_start + n_real;
                const uint32_t clen_end = has_comp ? (slice_end / ratio) : 0u;
                const bool need_k6 = (has_comp && clen_end > Dsv41Topology::kCompTileW);
                const uint32_t n_qt = (n_real + PrefillMacroSramLayout::kQTile - 1u) / PrefillMacroSramLayout::kQTile;

                // Patch slice addresses on p_pre, win_gather, win_scatter, target_capture
                std::vector<DirectPlan*> pre_chain;
                pre_chain.reserve(32);

                if (slice_start > 0u) {
                    pf.plan_win_gather->patch_addr(PTAG_WIN_COPY_SRC_IDX,
                                                   pf.win_g_src_idx_hbm.addr() + uint64_t(sl) * 256ull * 4ull);
                    pf.plan_win_gather->patch_addr(PTAG_WIN_COPY_DST_IDX,
                                                   pf.win_g_dst_idx_hbm.addr() + uint64_t(sl) * 256ull * 4ull);
                    pre_chain.push_back(pf.plan_win_gather.get());
                }

                if (Dsv41Topology::is_target_layer(li) && sl >= tail_sl_beg) {
                    const uint32_t tslot = sl - tail_sl_beg;  // 0 or 1
                    pf.plan_target_capture->patch_addr(PTAG_X_RES, sl_x_res(sl));
                    pf.plan_target_capture->patch_addr(
                        PTAG_TARGET_H0,
                        pf.target_h_hbm[li - 37u].addr() + uint64_t(tslot) * R * Dsv41Dims::H * 2ull);
                    pre_chain.push_back(pf.plan_target_capture.get());
                }

                p_pre.patch_addr(PTAG_X_RES, sl_x_res(sl));
                p_pre.patch_addr(PTAG_PRE_MIX, sl_hc4(pf.pre_mix_hbm, sl));
                p_pre.patch_addr(PTAG_ATTN_HC_PRE, sl_hc4(pf.attn_hc_pre_hbm, sl));
                p_pre.patch_addr(PTAG_ATTN_HC_POST, sl_hc4(pf.attn_hc_post_hbm, sl));
                p_pre.patch_addr(PTAG_ATTN_HC_COMB, sl_hc16(pf.attn_hc_comb_hbm, sl));
                p_pre.patch_addr(PTAG_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(sl) * R * 4ull);
                p_pre.patch_addr(PTAG_WIN_LIN_SLOTS, pf.win_lin_slots_hbm.addr() + uint64_t(sl) * R * 2ull * 4ull);
                if (is_kv_src) {
                    if (ratio == 2) {
                        p_pre.patch_addr(PTAG_COMP_POS, pf.comp_pos_hbm.addr() + uint64_t(sl) * R * 4ull);
                        p_pre.patch_addr(PTAG_COMP_GPOS_R2, pf.comp_gpos_r2_hbm.addr() + uint64_t(sl) * R * 4ull);
                        p_pre.patch_addr(PTAG_COMP_SLOTS, pf.comp_slots_r2_hbm.addr() + uint64_t(sl) * R * 2ull * 4ull);
                        p_pre.patch_addr(PTAG_COMP_LAT_SLOTS, pf.comp_lat_slots_r2_hbm.addr() + uint64_t(sl) * R * 2ull * 4ull);
                    } else {
                        p_pre.patch_addr(PTAG_COMP_SLOTS, pf.comp_slots_r1_hbm.addr() + uint64_t(sl) * R * 2ull * 4ull);
                        p_pre.patch_addr(PTAG_COMP_LAT_SLOTS, pf.comp_lat_slots_r1_hbm.addr() + uint64_t(sl) * R * 2ull * 4ull);
                    }
                }
                pre_chain.push_back(&p_pre);

                // Decode: Mirror newly written compressed KV rows from 1-unit HBM ring to Host RAM offload pool!
                auto mirror_pf_slice_comp_kv = [&]() {
                    if (!enable_kv_offload_ || !kv_offload_mgr_ || !is_kv_src || pool < 0 || n_real == 0u) return;
                    const uint32_t pool_u = static_cast<uint32_t>(pool);
                    const uint32_t u_rows = unit_rows_per_pool_[pool_u];
                    uint32_t c_beg = 0u, c_cnt = 0u;
                    if (ratio == 1u) {
                        c_beg = slice_start;
                        c_cnt = n_real;
                    } else {
                        const uint32_t p0 = slice_start | 1u;  // first odd position >= slice_start
                        if (p0 < slice_end) {
                            const uint32_t p1 = ((slice_end - 1u) & ~1u) | 1u;
                            const uint32_t last_odd = (p1 < slice_end) ? p1 : (p1 - 2u);
                            c_beg = p0 / 2u;
                            c_cnt = (last_odd / 2u) - c_beg + 1u;
                        }
                    }
                    if (c_cnt == 0u) return;
                    constexpr uint64_t kRowB = uint64_t(Dsv41Dims::KV_DIM) * sizeof(uint16_t);
                    std::vector<uint16_t> host_buf(size_t(c_cnt) * Dsv41Dims::KV_DIM);
                    const uint32_t r0_ring = c_beg % u_rows;
                    const uint32_t first_part = std::min<uint32_t>(c_cnt, u_rows - r0_ring);
                    const uint64_t slot_base = comp_kv_slot_addr(pool_u, slot_id);
                    if (first_part == c_cnt) {
                        rt_->download_sync(slot_base + uint64_t(r0_ring) * kRowB, host_buf.data(), uint64_t(c_cnt) * kRowB);
                    } else {
                        const uint32_t second_part = c_cnt - first_part;
                        const std::array<DirectRuntime::DownloadSpan, 2> dls = {{
                            {slot_base + uint64_t(r0_ring) * kRowB, host_buf.data(), uint64_t(first_part) * kRowB},
                            {slot_base, host_buf.data() + size_t(first_part) * Dsv41Dims::KV_DIM, uint64_t(second_part) * kRowB},
                        }};
                        rt_->download_batch_sync(dls);
                    }
                    kv_offload_mgr_->write_ram_rows(slot_id, pool_u, c_beg, host_buf.data(), c_cnt);
                };

                // Patch attn_post + win_scatter once for this slice
                p_post.patch_addr(PTAG_COMM_SEND, sl_comm_send(sl));
                pf.plan_win_scatter->patch_addr(PTAG_WIN_COPY_SRC_IDX,
                                                pf.win_s_src_idx_hbm.addr() + uint64_t(sl) * 256ull * 4ull);
                pf.plan_win_scatter->patch_addr(PTAG_WIN_COPY_DST_IDX,
                                                pf.win_s_dst_idx_hbm.addr() + uint64_t(sl) * 256ull * 4ull);

                if (!need_k6) {
                    // ---- FAST DENSE TILED FLASHMLA (pfQ64, fused with pre_chain + attn_post + win_scatter!) ----
                    auto& mla_arr = has_comp ? pf.plan_mla_pf64_comp : pf.plan_mla_pf64_win;
                    const uint64_t comp_slot_a =
                        (has_comp && pool >= 0) ? comp_kv_slot_addr(static_cast<uint32_t>(pool), slot_id) : 0ull;
                    const uint64_t cmask_base =
                        (ratio == 2) ? pf.comp_mask_r2_hbm.addr() : pf.comp_mask_r1_hbm.addr();

                    std::vector<DirectPlan*> mla_chain;
                    mla_chain.reserve(n_qt);
                    for (uint32_t qt = 0; qt < n_qt; ++qt) {
                        const uint32_t r0 = sl_tok_beg + qt * PrefillMacroSramLayout::kQTile;
                        DirectPlan& pm = *mla_arr[qt];
                        pm.patch_addr(TAG_SLOT_WIN_MASK,
                                      pf.win_mask_hbm.addr() + uint64_t(r0) * Dsv41Topology::kWindowBufCap * 2ull);
                        pm.patch_addr(TAG_SLOT_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(r0) * 4ull);
                        pm.patch_addr(TAG_SLOT_ATTN_SINK, lw.attn_sink.addr);
                        if (!has_comp) {
                            pm.patch_addr(TAG_SLOT_ROPE_COS, cos_addr);
                            pm.patch_addr(TAG_SLOT_ROPE_SIN, sin_addr);
                        } else {
                            pm.patch_addr(TAG_COMP_KV, comp_slot_a);
                            pm.patch_addr(TAG_SLOT_COMP_MASK,
                                          cmask_base + uint64_t(r0) * Dsv41Topology::kCompTileW * 2ull);
                        }
                        mla_chain.push_back(&pm);
                    }

                    if (pf.prof_enabled || (enable_kv_offload_ && is_kv_src && pool >= 0)) {
                        const auto t0 = std::chrono::steady_clock::now();
                        (void)rt_->run_chain(pre_chain);
                        mirror_pf_slice_comp_kv();
                        add_ms(sp.attn_pre_ms, t0);
                        const auto t1 = std::chrono::steady_clock::now();
                        (void)rt_->run_chain(mla_chain);
                        add_ms(sp.mla_dense_ms, t1);
                        const auto t2 = std::chrono::steady_clock::now();
                        std::array<DirectPlan*, 2> post_chain = {&p_post, pf.plan_win_scatter.get()};
                        (void)rt_->run_chain(post_chain);
                        add_ms(sp.attn_post_ms, t2);
                    } else {
                        pre_chain.insert(pre_chain.end(), mla_chain.begin(), mla_chain.end());
                        pre_chain.push_back(&p_post);
                        pre_chain.push_back(pf.plan_win_scatter.get());
                        (void)rt_->run_chain(pre_chain);
                    }
                } else {
                    // ---- LONG-CONTEXT K6 SPARSE INDEXER (Tiered 2-stage Emit + Chained Multi-Chunk)
                    //      + CACHED FP8 / SRAM BF16 pfQ64 SEL-512 MLA (or R48/R16 fallback) ----
                    if (pool < 0) {
                        throw std::runtime_error("run_prefill_macro_chunk: K6 long-context requires valid KV pool");
                    }
                    const uint32_t pool_u = static_cast<uint32_t>(pool);
                    // Host-RAM KV Offload Macro Prefill Fast Path:
                    //   - Uses `plan_mla_pf64_sel_f8_cached[qt]` on ALL 38 K6 layers (30/38 shared layers run 100% HBM!).
                    //   - For `clen_end <= unit_rows_per_pool_[pool_u]` (<= 16K), the 1-unit HBM ring has not wrapped yet,
                    //     so on-device `plan_mla_pf64_sel_f8_gather` runs with 0 PCIe upload while still mirroring to RAM!
                    //   - For `clen_end > unit_rows_per_pool_[pool_u]` (> 16K), ONLY the 8 `is_idx_src` layers gather from
                    //     Host RAM directly to FP8 (`gather_k6_selected_fp8_mt`, 64 KiB LUT) and stream-upload to
                    //     `pf.sel_kv_f8_hbm` + `pf.sel_mask_all_hbm` (~8x faster than legacy R48/16 BF16 fallback!).
                    const bool offload_pf64_f8 = (enable_kv_offload_ && kv_offload_mgr_ && pf.has_sel_pf64_f8);
                    const bool offload_slice_ram_gather =
                        (offload_pf64_f8 && clen_end > unit_rows_per_pool_[pool_u]);
                    const bool has_pf64_sel =
                        offload_pf64_f8 || (!enable_kv_offload_ && (pf.has_sel_pf64_f8 || pf.has_sel_pf64));
                    if (!has_pf64_sel &&
                        (!buckets_.count(48u) || !buckets_.count(16u) ||
                         !buckets_.at(48u)->plan_mla_win_plus_sel512 || !buckets_.at(16u)->plan_mla_win_plus_sel512)) {
                        throw std::runtime_error("run_prefill_macro_chunk: K6 long-context requires sel_pf64 or R=48/16 sel512 buckets");
                    }

                    const uint32_t n_chunks =
                        is_idx_src ? ((clen_end + Dsv41Topology::kIdxChunkL - 1u) / Dsv41Topology::kIdxChunkL) : 0u;
                    if (is_idx_src && n_chunks > pf.max_idx_chunks) {
                        throw std::runtime_error("run_prefill_macro_chunk: clen_end exceeds allocated max_idx_L");
                    }

                    // Select tightest tiered emit bucket (4096, 16384, 65536, max_idx_L) covering clen_end!
                    PrefillMacroRuntime::PfIdxEmitTier* emit_tier = nullptr;
                    if (is_idx_src) {
                        for (auto& tier : pf.idx_emit_tiers) {
                            if (tier.max_L >= clen_end) {
                                emit_tier = &tier;
                                break;
                            }
                        }
                        if (!emit_tier) {
                            throw std::runtime_error("run_prefill_macro_chunk: no emit tier covers clen_end");
                        }
                    }

                    // Upload K6 valid lengths BEFORE pre_chain so single/multi-chunk (<= 32 score ops) fuses cleanly!
                    const uint64_t idx_k_base = is_idx_src ? idx_k_slot_addr(static_cast<uint32_t>(pool), slot_id) : 0ull;
                    if (is_idx_src) {
                        const auto t_k6u = std::chrono::steady_clock::now();
                        std::vector<int32_t> ch_vlens(size_t(n_qt) * n_chunks * 64u, 0);
                        std::vector<int32_t> tot_vlens(size_t(n_qt) * 64u, 0);
                        for (uint32_t qt = 0; qt < n_qt; ++qt) {
                            for (uint32_t dr = 0; dr < PrefillMacroSramLayout::kQTile; ++dr) {
                                const uint32_t r = qt * PrefillMacroSramLayout::kQTile + dr;
                                const uint32_t cl = (r < n_real) ? ((slice_start + r + 1u) / ratio) : 0u;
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
                        add_ms(sp.k6_idx_ms, t_k6u);
                    }

                    // Helper to patch one score pool plan for (qt, ch)
                    auto patch_score_pool = [&](DirectPlan& ps, uint32_t qt, uint32_t ch) {
                        const uint64_t iq_a = pf.idx_q_hbm.addr() + uint64_t(qt) * 64ull * Dsv41Dims::IDX_Q_DIM * 2ull;
                        const uint64_t iw_a = pf.idx_w_hbm.addr() + uint64_t(qt) * 64ull * Dsv41Topology::kIdxHeads * 2ull;
                        ps.patch_addr(PTAG_IDX_Q, iq_a);
                        ps.patch_addr(PTAG_IDX_W, iw_a);
                        ps.patch_addr(TAG_IDX_K_CHUNK,
                                      idx_k_base + uint64_t(ch) * Dsv41Topology::kIdxChunkL *
                                                       Dsv41Topology::kIdxHeadDim * 2ull);
                        ps.patch_addr(TAG_IDX_SCORES_OUT,
                                      pf.idx_scores_hbm.addr() + uint64_t(ch) * Dsv41Topology::kIdxChunkL * 2ull);
                        ps.patch_addr(PTAG_IDX_VLEN,
                                      pf.idx_chunk_vlen_hbm.addr() + (uint64_t(qt) * n_chunks + ch) * 64ull * 4ull);
                    };

                    // Can ALL K6 score+emit ops for this slice fit in ONE single chain? (True for L <= 16384: 8*4 <= 32!)
                    const bool k6_fits_one_chain = (!is_idx_src) || (n_chunks == 1u) || (n_qt * n_chunks <= kK6ScorePool);
                    std::vector<DirectPlan*> k6_chain;
                    if (is_idx_src && k6_fits_one_chain) {
                        k6_chain.reserve(size_t(n_qt) * (n_chunks + 1u));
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
                                k6_chain.push_back(&ps);
                            } else {
                                for (uint32_t ch = 0; ch < n_chunks; ++ch) {
                                    DirectPlan& ps = *pf.plan_idx_score_pool[pool_i++];
                                    patch_score_pool(ps, qt, ch);
                                    k6_chain.push_back(&ps);
                                }
                            }
                            k6_chain.push_back(&pe);
                        }
                    }

                    // Helper to run chained multi-chunk K6 when n_qt * n_chunks > kK6ScorePool (32K..131K+!)
                    auto run_k6_batched_chains = [&]() {
                        std::vector<DirectPlan*> batch;
                        batch.reserve(kK6ScorePool + 8u);
                        uint32_t pool_used = 0u;
                        for (uint32_t qt = 0; qt < n_qt; ++qt) {
                            DirectPlan& pe = *emit_tier->plans[qt];
                            pe.patch_addr(PTAG_IDX_TOPK_OUT,
                                          pf.idx_topk_all_hbm.addr() +
                                              uint64_t(sl_tok_beg + qt * 64u) * Dsv41Topology::kCompTileW * 4ull);
                            if (n_chunks <= kK6ScorePool) {
                                if (pool_used + n_chunks > kK6ScorePool) {
                                    (void)rt_->run_chain(batch);
                                    batch.clear();
                                    pool_used = 0u;
                                }
                                for (uint32_t ch = 0; ch < n_chunks; ++ch) {
                                    DirectPlan& ps = *pf.plan_idx_score_pool[pool_used++];
                                    patch_score_pool(ps, qt, ch);
                                    batch.push_back(&ps);
                                }
                                batch.push_back(&pe);
                            } else {
                                if (!batch.empty()) {
                                    (void)rt_->run_chain(batch);
                                    batch.clear();
                                    pool_used = 0u;
                                }
                                for (uint32_t ch0 = 0; ch0 < n_chunks; ch0 += kK6ScorePool) {
                                    const uint32_t cnt = std::min<uint32_t>(kK6ScorePool, n_chunks - ch0);
                                    batch.clear();
                                    for (uint32_t j = 0; j < cnt; ++j) {
                                        DirectPlan& ps = *pf.plan_idx_score_pool[j];
                                        patch_score_pool(ps, qt, ch0 + j);
                                        batch.push_back(&ps);
                                    }
                                    if (ch0 + cnt >= n_chunks) batch.push_back(&pe);
                                    (void)rt_->run_chain(batch);
                                }
                                batch.clear();
                            }
                        }
                        if (!batch.empty()) (void)rt_->run_chain(batch);
                    };

                    const uint64_t comp_slot_a = comp_kv_slot_addr(pool_u, slot_id);
                    if (has_pf64_sel) {
                        const bool use_dev_gather_f8 = (is_idx_src && !offload_slice_ram_gather);
                        std::vector<DirectPlan*> sel_chain;
                        sel_chain.reserve(n_qt);
                        for (uint32_t qt = 0; qt < n_qt; ++qt) {
                            const uint32_t r0 = sl_tok_beg + qt * PrefillMacroSramLayout::kQTile;
                            if (pf.has_sel_pf64_f8) {
                                DirectPlan& pm = use_dev_gather_f8 ? *pf.plan_mla_pf64_sel_f8_gather[qt]
                                                                   : *pf.plan_mla_pf64_sel_f8_cached[qt];
                                if (use_dev_gather_f8) {
                                    pm.patch_addr(TAG_IDX_COMP_KV, comp_slot_a);
                                    pm.patch_addr(PTAG_IDX_TOPK_IN,
                                                  pf.idx_topk_all_hbm.addr() +
                                                      uint64_t(r0) * Dsv41Topology::kCompTileW * 4ull);
                                }
                                pm.patch_addr(PTAG_SEL_KV_F8,
                                              pf.sel_kv_f8_hbm.addr() +
                                                  uint64_t(r0) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 1ull);
                                pm.patch_addr(PTAG_SEL_MASK_HBM,
                                              pf.sel_mask_all_hbm.addr() +
                                                  uint64_t(r0) * Dsv41Topology::kCompTileW * 2ull);
                                pm.patch_addr(TAG_SLOT_WIN_MASK,
                                              pf.win_mask_hbm.addr() +
                                                  uint64_t(r0) * Dsv41Topology::kWindowBufCap * 2ull);
                                pm.patch_addr(TAG_SLOT_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(r0) * 4ull);
                                pm.patch_addr(TAG_SLOT_ATTN_SINK, lw.attn_sink.addr);
                                sel_chain.push_back(&pm);
                            } else {
                                DirectPlan& pm = *pf.plan_mla_pf64_sel[qt];
                                pm.patch_addr(TAG_IDX_COMP_KV, comp_slot_a);
                                pm.patch_addr(PTAG_IDX_TOPK_IN,
                                              pf.idx_topk_all_hbm.addr() + uint64_t(r0) * Dsv41Topology::kCompTileW * 4ull);
                                pm.patch_addr(TAG_SLOT_WIN_MASK,
                                              pf.win_mask_hbm.addr() + uint64_t(r0) * Dsv41Topology::kWindowBufCap * 2ull);
                                pm.patch_addr(TAG_SLOT_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(r0) * 4ull);
                                pm.patch_addr(TAG_SLOT_ATTN_SINK, lw.attn_sink.addr);
                                sel_chain.push_back(&pm);
                            }
                        }

                        const bool need_offload_mirror = (offload_pf64_f8 && is_kv_src);
                        const bool need_offload_ram_fp8 = (offload_slice_ram_gather && is_idx_src);
                        if (!pf.prof_enabled && k6_fits_one_chain && !need_offload_mirror && !need_offload_ram_fp8) {
                            // MAXIMUM-THROUGHPUT PATH (all of L <= 16384 AND all 30/38 shared layers at ANY length!):
                            // pre_chain + [k6_chain] + sel_chain + attn_post + win_scatter in ONE SINGLE rt_->run_chain!
                            pre_chain.insert(pre_chain.end(), k6_chain.begin(), k6_chain.end());
                            pre_chain.insert(pre_chain.end(), sel_chain.begin(), sel_chain.end());
                            pre_chain.push_back(&p_post);
                            pre_chain.push_back(pf.plan_win_scatter.get());
                            (void)rt_->run_chain(pre_chain);
                        } else {
                            const auto t0 = std::chrono::steady_clock::now();
                            (void)rt_->run_chain(pre_chain);
                            if (need_offload_mirror) {
                                mirror_pf_slice_comp_kv();
                            }
                            add_ms(sp.attn_pre_ms, t0);

                            if (is_idx_src) {
                                const auto t_k6 = std::chrono::steady_clock::now();
                                if (k6_fits_one_chain) {
                                    (void)rt_->run_chain(k6_chain);
                                } else {
                                    run_k6_batched_chains();
                                }
                                add_ms(sp.k6_idx_ms, t_k6);

                                if (need_offload_ram_fp8) {
                                    const auto t_og = std::chrono::steady_clock::now();
                                    const uint32_t n_pad = n_qt * PrefillMacroSramLayout::kQTile;
                                    const uint64_t tk_off =
                                        uint64_t(sl_tok_beg) * Dsv41Topology::kCompTileW * sizeof(int32_t);
                                    const size_t tk_elems = size_t(n_pad) * Dsv41Topology::kCompTileW;
                                    const size_t kv_bytes = tk_elems * Dsv41Dims::KV_DIM;
                                    if (pf.offload_sel_topk_host.size() < tk_elems) {
                                        pf.offload_sel_topk_host.resize(tk_elems);
                                    }
                                    if (pf.offload_sel_kv_f8_host.size() < kv_bytes) {
                                        pf.offload_sel_kv_f8_host.resize(kv_bytes);
                                    }
                                    if (pf.offload_sel_mask_host.size() < tk_elems) {
                                        pf.offload_sel_mask_host.resize(tk_elems);
                                    }
                                    rt_->download_sync(pf.idx_topk_all_hbm.addr() + tk_off,
                                                       pf.offload_sel_topk_host.data(),
                                                       uint64_t(n_real) * Dsv41Topology::kCompTileW * sizeof(int32_t));
                                    if (n_real < n_pad) {
                                        std::fill(pf.offload_sel_topk_host.begin() +
                                                      static_cast<std::ptrdiff_t>(size_t(n_real) * Dsv41Topology::kCompTileW),
                                                  pf.offload_sel_topk_host.begin() + static_cast<std::ptrdiff_t>(tk_elems),
                                                  -1);
                                    }
                                    std::vector<int32_t> sids(n_pad, slot_id);
                                    for (uint32_t r = n_real; r < n_pad; ++r) sids[r] = -1;
                                    (void)kv_offload_mgr_->gather_k6_selected_fp8_mt(
                                        pool_u,
                                        sids,
                                        pf.offload_sel_topk_host.data(),
                                        pf.offload_sel_kv_f8_host.data(),
                                        pf.offload_sel_mask_host.data());
                                    const std::array<DirectRuntime::UploadSpan, 2> ups = {{
                                        {pf.offload_sel_kv_f8_host.data(),
                                         pf.sel_kv_f8_hbm.addr() +
                                             uint64_t(sl_tok_beg) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * 1ull,
                                         kv_bytes},
                                        {pf.offload_sel_mask_host.data(),
                                         pf.sel_mask_all_hbm.addr() + uint64_t(sl_tok_beg) * Dsv41Topology::kCompTileW * 2ull,
                                         tk_elems * sizeof(uint16_t)},
                                    }};
                                    rt_->upload_batch_stream_sync(ups);
                                    add_ms(sp.mla_sel_ms, t_og);
                                }
                            }

                            if (pf.prof_enabled) {
                                const auto t1 = std::chrono::steady_clock::now();
                                (void)rt_->run_chain(sel_chain);
                                add_ms(sp.mla_sel_ms, t1);
                                const auto t2 = std::chrono::steady_clock::now();
                                std::array<DirectPlan*, 2> post_chain = {&p_post, pf.plan_win_scatter.get()};
                                (void)rt_->run_chain(post_chain);
                                add_ms(sp.attn_post_ms, t2);
                            } else {
                                sel_chain.push_back(&p_post);
                                sel_chain.push_back(pf.plan_win_scatter.get());
                                (void)rt_->run_chain(sel_chain);
                            }
                        }
                    } else {
                        // Fallback: Gather selected top-512 KV to HBM (or RAM offload gather!) + buckets_[48/16]->plan_mla_win_plus_sel512
                        const auto t0 = std::chrono::steady_clock::now();
                        (void)rt_->run_chain(pre_chain);
                        mirror_pf_slice_comp_kv();
                        add_ms(sp.attn_pre_ms, t0);

                        if (is_idx_src) {
                            const auto t_k6 = std::chrono::steady_clock::now();
                            if (k6_fits_one_chain) {
                                (void)rt_->run_chain(k6_chain);
                            } else {
                                run_k6_batched_chains();
                            }
                            add_ms(sp.k6_idx_ms, t_k6);
                        }

                        const auto t1 = std::chrono::steady_clock::now();
                        if (!enable_kv_offload_) {
                            pf.plan_idx_gather_r48->patch_addr(TAG_IDX_COMP_KV, comp_slot_a);
                            pf.plan_idx_gather_r16->patch_addr(TAG_IDX_COMP_KV, comp_slot_a);
                        }

                        DirectPlan& pm48 = *buckets_.at(48u)->plan_mla_win_plus_sel512;
                        DirectPlan& pm16 = *buckets_.at(16u)->plan_mla_win_plus_sel512;
                        for (DirectPlan* pm : {&pm48, &pm16}) {
                            pm->patch_addr(TAG_SLOT_ATTN_SINK, lw.attn_sink.addr);
                            pm->patch_addr(TAG_SLOT_ROPE_COS, rope_yarn_cos_hbm_.addr());
                            pm->patch_addr(TAG_SLOT_ROPE_SIN, rope_yarn_sin_hbm_.addr());
                            pm->patch_addr(TAG_SLOT_SEL_KV, sel_kv_hbm_.addr());
                            pm->patch_addr(TAG_SLOT_SEL_MASK, sel_mask_hbm_.addr());
                        }

                        for (size_t si = 0; si < kSubBeg.size(); ++si) {
                            const uint32_t rb = kSubBeg[si];
                            if (rb >= n_real) break;
                            const bool is48 = (kSubLen[si] == 48u);
                            const uint32_t sub_r = is48 ? 48u : 16u;
                            DirectPlan& pg = is48 ? *pf.plan_idx_gather_r48 : *pf.plan_idx_gather_r16;
                            DirectPlan& pm = is48 ? pm48 : pm16;

                            const uint64_t topk_sub_a =
                                pf.idx_topk_all_hbm.addr() +
                                uint64_t(sl_tok_beg + rb) * Dsv41Topology::kCompTileW * 4ull;
                            pm.patch_addr(TAG_SLOT_Q, pf.q_all_hbm.addr() + uint64_t(rb) * Dsv41Dims::QB_DIM * 2ull);
                            pm.patch_addr(TAG_SLOT_O, pf.o_bf16_hbm.addr() + uint64_t(rb) * Dsv41Dims::QB_DIM * 2ull);
                            pm.patch_addr(TAG_WIN_KV, pf.win_lin_kv_hbm.addr() + uint64_t(rb) * Dsv41Dims::KV_DIM * 2ull);
                            pm.patch_addr(TAG_SLOT_WIN_MASK,
                                          pf.sel_win_mask_hbm.addr() +
                                              uint64_t(sl_tok_beg + rb) * Dsv41Topology::kWindowBufCap * 2ull);
                            pm.patch_addr(TAG_SLOT_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(sl_tok_beg + rb) * 4ull);

                            if (enable_kv_offload_ && kv_offload_mgr_) {
                                const uint32_t sub_real = std::min<uint32_t>(sub_r, n_real - rb);
                                const uint64_t topk_b = uint64_t(sub_r) * Dsv41Topology::kCompTileW * sizeof(int32_t);
                                rt_->download_pinned_sync(topk_sub_a, kv_offload_topk_host_, topk_b);
                                int32_t* tk_ptr = kv_offload_topk_host_.as<int32_t>();
                                if (sub_real < sub_r) {
                                    std::fill(tk_ptr + size_t(sub_real) * Dsv41Topology::kCompTileW,
                                              tk_ptr + size_t(sub_r) * Dsv41Topology::kCompTileW,
                                              -1);
                                }
                                std::vector<int32_t> sids(sub_r, slot_id);
                                (void)kv_offload_mgr_->gather_k6_selected_mt(
                                    static_cast<uint32_t>(pool),
                                    sids,
                                    tk_ptr,
                                    kv_offload_sel_kv_host_.as<uint16_t>(),
                                    kv_offload_sel_mask_host_.as<uint16_t>());
                                rt_->upload_pinned_sync(
                                    kv_offload_sel_kv_host_,
                                    sel_kv_hbm_.addr(),
                                    uint64_t(sub_r) * Dsv41Topology::kCompTileW * Dsv41Dims::KV_DIM * sizeof(uint16_t));
                                rt_->upload_pinned_sync(
                                    kv_offload_sel_mask_host_,
                                    sel_mask_hbm_.addr(),
                                    uint64_t(sub_r) * Dsv41Topology::kCompTileW * sizeof(uint16_t));
                                (void)pm.run();
                            } else {
                                pg.patch_addr(PTAG_IDX_TOPK_IN, topk_sub_a);
                                std::array<DirectPlan*, 2> sub_chain = {&pg, &pm};
                                (void)rt_->run_chain(sub_chain);
                            }
                        }
                        add_ms(sp.mla_sel_ms, t1);

                        const auto t2 = std::chrono::steady_clock::now();
                        std::array<DirectPlan*, 2> post_chain = {&p_post, pf.plan_win_scatter.get()};
                        (void)rt_->run_chain(post_chain);
                        add_ms(sp.attn_post_ms, t2);
                    }
                }
            }
            add_ms(profile_.prefill_attn_ms, t_attn);
        }

        // 4c. HCCL AllReduce #1 (Attention output across ALL Tp_pad tokens in ONE collective!)
        if (hccl_) {
            const auto t_hc = std::chrono::steady_clock::now();
            hccl_->all_reduce_bf16(pf.comm_send_hbm.addr(), pf.comm_recv_hbm.addr(), size_t(Tp_pad) * Dsv41Dims::H, true);
            add_ms(profile_.prefill_hccl_ms, t_hc);
            add_ms(sp.hccl_ms, t_hc);
        }

        // 4d. FFN Prep across ALL n_slices in ONE rt_->run_chain (0 slice patches, 1 batched flush_patches, 1 host sync!)
        {
            const auto t_se = std::chrono::steady_clock::now();
            std::array<DirectPlan*, kMaxSlices> ffn_chain{};
            for (uint32_t sl = 0; sl < n_slices; ++sl) {
                DirectPlan& p_fp = *pf.plan_ffn_prep[sl];
                if (pf.has_hc_proj_mme) {
                    p_fp.patch_addr(PTAG_HC_FFN_FN_BF16, pf.hc_ffn_fn_bf16_addr(li));
                } else {
                    p_fp.patch_addr(PTAG_HC_FFN_FN, lw.hc_ffn_fn.addr);
                }
                p_fp.patch_addr(PTAG_HC_FFN_SCALE, lw.hc_ffn_scale.addr);
                p_fp.patch_addr(PTAG_HC_FFN_BASE, lw.hc_ffn_base.addr);
                p_fp.patch_addr(PTAG_FFN_NORM, lw.ffn_norm.addr);
                p_fp.patch_addr(PTAG_GATE_W, lw.gate_weight.addr);
                p_fp.patch_addr(PTAG_GATE_BIAS, lw.gate_bias.addr);
                p_fp.patch_addr(PTAG_SE_W13_W, lw.w13.w.addr);
                p_fp.patch_addr(PTAG_SE_W13_S, lw.w13.s.addr);
                p_fp.patch_addr(PTAG_SE_W2_W, lw.w2.w.addr);
                p_fp.patch_addr(PTAG_SE_W2_S, lw.w2.s_interleaved.addr);
                ffn_chain[sl] = &p_fp;
            }
            (void)rt_->run_chain(std::span<DirectPlan* const>(ffn_chain.data(), n_slices));
            add_ms(profile_.prefill_shared_ffn_ms, t_se);
            add_ms(sp.ffn_prep_ms, t_se);
        }

        // 4e. 45 MiB RMW-SRAM Routed FP4 MoE (4-tier cap=32/64/128/256 + compact 16/8/12/8 PCIe waves!)
        {
            const auto t_moe = std::chrono::steady_clock::now();
            const std::array<DirectRuntime::DownloadSpan, 2> r_dls = {{
                {pf.topk_idx_hbm.addr(), host_topk_idx.data(), host_topk_idx.size() * sizeof(int32_t)},
                {pf.topk_w_hbm.addr(), host_topk_w.data(), host_topk_w.size() * sizeof(float)},
            }};
            rt_->download_batch_sync(r_dls);

            const int32_t e_start = lw.fp4.start_idx;
            const int32_t e_end = e_start + static_cast<int32_t>(lw.fp4.n_experts);
            for (uint32_t e = 0; e < lw.fp4.n_experts; ++e) {
                exp_toks[e].clear();
                exp_wts[e].clear();
            }
            for (uint32_t r = 0; r < n_tokens; ++r) {
                for (uint32_t k = 0; k < Dsv41Dims::TOPK; ++k) {
                    const int32_t eg = host_topk_idx[size_t(r) * Dsv41Dims::TOPK + k];
                    if (eg >= e_start && eg < e_end) {
                        const uint32_t el = static_cast<uint32_t>(eg - e_start);
                        exp_toks[el].push_back(r);
                        exp_wts[el].push_back(host_topk_w[size_t(r) * Dsv41Dims::TOPK + k]);
                    }
                }
            }

            // Pack each active local expert in-place into tightest cap={32,64,128,256} tiles (zero struct copies!)
            tiles_32.clear();
            tiles_64.clear();
            tiles_128.clear();
            tiles_256.clear();
            auto pack_tile = [&](std::vector<MoeTileJob>& dst, uint32_t cap, uint32_t el, uint32_t pos, uint32_t take) {
                MoeTileJob& job = dst.emplace_back();
                job.e_local = static_cast<int32_t>(el);
                job.count = take;
                for (uint32_t j = 0; j < take; ++j) {
                    job.tok_idx[j] = static_cast<int32_t>(exp_toks[el][pos + j]);
                    job.tok_w[j] = exp_wts[el][pos + j];
                }
                std::fill(job.tok_idx.begin() + take, job.tok_idx.begin() + cap, -1);
                std::fill(job.tok_w.begin() + take, job.tok_w.begin() + cap, 0.0f);
            };
            for (uint32_t el = 0; el < lw.fp4.n_experts; ++el) {
                const uint32_t cnt = static_cast<uint32_t>(exp_toks[el].size());
                if (cnt == 0u) continue;
                sp.moe_active_exps += 1u;
                sp.moe_total_assigns += cnt;
                if (cnt <= 32u) sp.moe_exp_hist[0] += 1u;
                else if (cnt <= 64u) sp.moe_exp_hist[1] += 1u;
                else if (cnt <= 128u) sp.moe_exp_hist[2] += 1u;
                else if (cnt <= 256u) sp.moe_exp_hist[3] += 1u;
                else sp.moe_exp_hist[4] += 1u;

                uint32_t pos = 0;
                while (pos < cnt) {
                    const uint32_t rem = cnt - pos;
                    if (pf.has_moe_cap32 && rem <= 32u) {
                        pack_tile(tiles_32, 32u, el, pos, rem);
                        pos += rem;
                    } else if (pf.has_moe_cap64 && rem <= 64u) {
                        pack_tile(tiles_64, 64u, el, pos, rem);
                        pos += rem;
                    } else if (rem <= 128u) {
                        pack_tile(tiles_128, 128u, el, pos, rem);
                        pos += rem;
                    } else {
                        const uint32_t take = std::min<uint32_t>(rem, 256u);
                        pack_tile(tiles_256, 256u, el, pos, take);
                        pos += take;
                    }
                }
            }

            sp.moe_t32 += tiles_32.size();
            sp.moe_t64 += tiles_64.size();
            sp.moe_t128 += tiles_128.size();
            sp.moe_t256 += tiles_256.size();
            profile_.prefill_moe_tiles_128 += tiles_32.size() + tiles_64.size() + tiles_128.size();
            profile_.prefill_moe_tiles_256 += tiles_256.size();

            // Patch layer FP4 weights ONCE for compact active wave sizes (<= 16+8+12+8 = 44 plans -> 3x less PCIe traffic!)
            auto patch_moe_layer_weights = [&](DirectPlan& pl) {
                pl.patch_addr(PTAG_FP4_PK13, lw.fp4.pk13.addr);
                pl.patch_addr(PTAG_FP4_ST13, lw.fp4.st13.addr);
                pl.patch_addr(PTAG_FP4_RS13, lw.fp4.rs13.addr);
                pl.patch_addr(PTAG_FP4_PK2, lw.fp4.pk2.addr);
                pl.patch_addr(PTAG_FP4_ST2, lw.fp4.st2.addr);
                pl.patch_addr(PTAG_FP4_RS2, lw.fp4.rs2.addr);
            };
            const uint32_t n32_plans = std::min<uint32_t>(static_cast<uint32_t>(tiles_32.size()), kMoe32Wave);
            const uint32_t n64_plans = std::min<uint32_t>(static_cast<uint32_t>(tiles_64.size()), kMoe64Wave);
            const uint32_t n128_plans = std::min<uint32_t>(static_cast<uint32_t>(tiles_128.size()), kMoe128Wave);
            const uint32_t n256_plans = std::min<uint32_t>(static_cast<uint32_t>(tiles_256.size()), kMoe256Wave);
            std::vector<DirectPlan*> moe_flush;
            moe_flush.reserve(n32_plans + n64_plans + n128_plans + n256_plans);
            for (uint32_t i = 0; i < n32_plans; ++i) {
                patch_moe_layer_weights(*pf.plan_moe_32[i]);
                moe_flush.push_back(pf.plan_moe_32[i].get());
            }
            for (uint32_t i = 0; i < n64_plans; ++i) {
                patch_moe_layer_weights(*pf.plan_moe_64[i]);
                moe_flush.push_back(pf.plan_moe_64[i].get());
            }
            for (uint32_t i = 0; i < n128_plans; ++i) {
                patch_moe_layer_weights(*pf.plan_moe_128[i]);
                moe_flush.push_back(pf.plan_moe_128[i].get());
            }
            for (uint32_t i = 0; i < n256_plans; ++i) {
                patch_moe_layer_weights(*pf.plan_moe_256[i]);
                moe_flush.push_back(pf.plan_moe_256[i].get());
            }
            if (!moe_flush.empty()) rt_->flush_patches(moe_flush);
            add_ms(sp.moe_host_ms, t_moe);

            // Execute overflow full waves per tier, then coalesce ALL remaining partial waves + fin_plan into ONE chain!
            const auto t_moe_hw = std::chrono::steady_clock::now();
            DirectPlan* fin_plan = pf.moe_bf16_acc ? nullptr : pf.plan_moe_finalize[n_slices - 1u].get();

            auto stage_tier_slice = [&](const std::vector<MoeTileJob>& tiles,
                                        size_t off,
                                        uint32_t wcnt,
                                        uint32_t cap,
                                        std::vector<int32_t>& w_esel,
                                        std::vector<int32_t>& w_idx,
                                        std::vector<float>& w_wt,
                                        uint64_t esel_hbm,
                                        uint64_t idx_hbm,
                                        uint64_t wt_hbm,
                                        auto& plan_arr,
                                        std::vector<DirectRuntime::UploadSpan>& ups,
                                        std::vector<DirectPlan*>& chain) {
                for (uint32_t i = 0; i < wcnt; ++i) {
                    const auto& jb = tiles[off + i];
                    w_esel[size_t(i) * 64u] = jb.e_local;
                    std::memcpy(w_idx.data() + size_t(i) * cap, jb.tok_idx.data(), size_t(cap) * sizeof(int32_t));
                    std::memcpy(w_wt.data() + size_t(i) * cap, jb.tok_w.data(), size_t(cap) * sizeof(float));
                    chain.push_back(plan_arr[i].get());
                }
                ups.push_back({w_esel.data(), esel_hbm, uint64_t(wcnt) * 256ull});
                ups.push_back({w_idx.data(), idx_hbm, uint64_t(wcnt) * uint64_t(cap) * sizeof(int32_t)});
                ups.push_back({w_wt.data(), wt_hbm, uint64_t(wcnt) * uint64_t(cap) * sizeof(float)});
            };

            auto drain_full_waves = [&](const std::vector<MoeTileJob>& tiles,
                                        uint32_t wave_sz,
                                        uint32_t cap,
                                        std::vector<int32_t>& w_esel,
                                        std::vector<int32_t>& w_idx,
                                        std::vector<float>& w_wt,
                                        uint64_t esel_hbm,
                                        uint64_t idx_hbm,
                                        uint64_t wt_hbm,
                                        auto& plan_arr) -> size_t {
                size_t off = 0;
                std::vector<DirectRuntime::UploadSpan> ups;
                std::vector<DirectPlan*> chain;
                ups.reserve(3);
                chain.reserve(wave_sz);
                while (off + wave_sz < tiles.size()) {
                    ups.clear();
                    chain.clear();
                    stage_tier_slice(tiles, off, wave_sz, cap, w_esel, w_idx, w_wt,
                                     esel_hbm, idx_hbm, wt_hbm, plan_arr, ups, chain);
                    rt_->upload_batch_sync(ups);
                    (void)rt_->run_chain(chain);
                    sp.moe_waves += 1u;
                    off += wave_sz;
                }
                return off;
            };

            const size_t off32 = drain_full_waves(tiles_32, kMoe32Wave, 32u, wave32_esel, wave32_idx, wave32_w,
                                                  pf.moe32_e_sel_hbm.addr(), pf.moe32_tok_idx_hbm.addr(),
                                                  pf.moe32_tok_w_hbm.addr(), pf.plan_moe_32);
            const size_t off64 = drain_full_waves(tiles_64, kMoe64Wave, 64u, wave64_esel, wave64_idx, wave64_w,
                                                  pf.moe64_e_sel_hbm.addr(), pf.moe64_tok_idx_hbm.addr(),
                                                  pf.moe64_tok_w_hbm.addr(), pf.plan_moe_64);
            const size_t off128 = drain_full_waves(tiles_128, kMoe128Wave, 128u, wave128_esel, wave128_idx, wave128_w,
                                                   pf.moe128_e_sel_hbm.addr(), pf.moe128_tok_idx_hbm.addr(),
                                                   pf.moe128_tok_w_hbm.addr(), pf.plan_moe_128);
            const size_t off256 = drain_full_waves(tiles_256, kMoe256Wave, 256u, wave256_esel, wave256_idx, wave256_w,
                                                   pf.moe256_e_sel_hbm.addr(), pf.moe256_tok_idx_hbm.addr(),
                                                   pf.moe256_tok_w_hbm.addr(), pf.plan_moe_256);

            // Final coalesced wave: ALL remaining tiles across cap={32,64,128,256} + FP32->BF16 finalize in 1 chain!
            {
                std::vector<DirectRuntime::UploadSpan> m_ups;
                m_ups.reserve(12);
                std::vector<DirectPlan*> mchain;
                mchain.reserve(kMoe32Wave + kMoe64Wave + kMoe128Wave + kMoe256Wave + 1u);
                if (off32 < tiles_32.size()) {
                    stage_tier_slice(tiles_32, off32, static_cast<uint32_t>(tiles_32.size() - off32), 32u,
                                     wave32_esel, wave32_idx, wave32_w,
                                     pf.moe32_e_sel_hbm.addr(), pf.moe32_tok_idx_hbm.addr(), pf.moe32_tok_w_hbm.addr(),
                                     pf.plan_moe_32, m_ups, mchain);
                }
                if (off64 < tiles_64.size()) {
                    stage_tier_slice(tiles_64, off64, static_cast<uint32_t>(tiles_64.size() - off64), 64u,
                                     wave64_esel, wave64_idx, wave64_w,
                                     pf.moe64_e_sel_hbm.addr(), pf.moe64_tok_idx_hbm.addr(), pf.moe64_tok_w_hbm.addr(),
                                     pf.plan_moe_64, m_ups, mchain);
                }
                if (off128 < tiles_128.size()) {
                    stage_tier_slice(tiles_128, off128, static_cast<uint32_t>(tiles_128.size() - off128), 128u,
                                     wave128_esel, wave128_idx, wave128_w,
                                     pf.moe128_e_sel_hbm.addr(), pf.moe128_tok_idx_hbm.addr(), pf.moe128_tok_w_hbm.addr(),
                                     pf.plan_moe_128, m_ups, mchain);
                }
                if (off256 < tiles_256.size()) {
                    stage_tier_slice(tiles_256, off256, static_cast<uint32_t>(tiles_256.size() - off256), 256u,
                                     wave256_esel, wave256_idx, wave256_w,
                                     pf.moe256_e_sel_hbm.addr(), pf.moe256_tok_idx_hbm.addr(), pf.moe256_tok_w_hbm.addr(),
                                     pf.plan_moe_256, m_ups, mchain);
                }
                if (fin_plan) mchain.push_back(fin_plan);
                if (!m_ups.empty()) rt_->upload_batch_sync(m_ups);
                if (!mchain.empty()) {
                    (void)rt_->run_chain(mchain);
                    sp.moe_waves += 1u;
                }
            }

            add_ms(sp.moe_hw_ms, t_moe_hw);
            add_ms(profile_.prefill_routed_moe_ms, t_moe);
        }

        // 4f. HCCL AllReduce #2 (FFN output across ALL Tp_pad tokens in ONE collective!)
        if (hccl_) {
            const auto t_hc = std::chrono::steady_clock::now();
            hccl_->all_reduce_bf16(pf.comm_send_hbm.addr(), pf.comm_recv_hbm.addr(), size_t(Tp_pad) * Dsv41Dims::H, true);
            add_ms(profile_.prefill_hccl_ms, t_hc);
            add_ms(sp.hccl_ms, t_hc);
        }

        // 4g. Post-FFN HC Residual across ALL n_slices in ONE rt_->run_chain (0 patch_addr, 1 host sync!)
        {
            const auto t_pf = std::chrono::steady_clock::now();
            std::array<DirectPlan*, kMaxSlices> post_chain{};
            for (uint32_t sl = 0; sl < n_slices; ++sl) post_chain[sl] = pf.plan_post_ffn[sl].get();
            (void)rt_->run_chain(std::span<DirectPlan* const>(post_chain.data(), n_slices));
            add_ms(profile_.prefill_shared_ffn_ms, t_pf);
            add_ms(sp.post_ffn_ms, t_pf);
        }
    }

    // 5. Optional MTP Window Seed (tail slices overlapping [n_tokens - 176 .. n_tokens - 1] only!)
    if (seed_mtp && pf.plan_mtp_seed) {
        const auto t_mtp = std::chrono::steady_clock::now();
        for (uint32_t sl = tail_sl_beg; sl < n_slices; ++sl) {
            const uint32_t tslot = sl - tail_sl_beg;  // 0 or 1
            pf.plan_mtp_seed->patch_addr(PTAG_TARGET_H0,
                                         pf.target_h_hbm[0].addr() + uint64_t(tslot) * R * Dsv41Dims::H * 2ull);
            pf.plan_mtp_seed->patch_addr(PTAG_TARGET_H1,
                                         pf.target_h_hbm[1].addr() + uint64_t(tslot) * R * Dsv41Dims::H * 2ull);
            pf.plan_mtp_seed->patch_addr(PTAG_TARGET_H2,
                                         pf.target_h_hbm[2].addr() + uint64_t(tslot) * R * Dsv41Dims::H * 2ull);
            pf.plan_mtp_seed->patch_addr(PTAG_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(sl) * R * 4ull);
            pf.plan_mtp_seed->patch_addr(PTAG_MTP_KV_SLOTS, pf.mtp_kv_slots_hbm.addr() + uint64_t(sl) * R * 2ull * 4ull);
            (void)pf.plan_mtp_seed->run();
        }
        add_ms(profile_.prefill_mtp_seed_ms, t_mtp);
        add_ms(sp.mtp_seed_ms, t_mtp);
    }

    // 6. Optional Final-Token LM Head + TP4 Argmax / Sampling (ONLY 1 row -> ~0.18 ms via certified R=1 bucket!)
    if (compute_logits) {
        const auto t_lm = std::chrono::steady_clock::now();
        const uint32_t last = n_tokens - 1u;
        const uint64_t last_x_addr = pf.x_res_hbm.addr() + uint64_t(last) * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2ull;
        const uint64_t last_pm_addr = pf.pre_mix_hbm.addr() + uint64_t(last) * Dsv41Dims::HC_MULT * 4ull;
        rt_->copy_sync(last_x_addr, x_res_hbm_.addr(), uint64_t(Dsv41Dims::HC_MULT) * Dsv41Dims::H * 2ull);
        rt_->copy_sync(last_pm_addr, pre_mix_hbm_.addr(), uint64_t(Dsv41Dims::HC_MULT) * 4ull);

        const uint32_t lm_R = select_bucket(1u);
        BucketRuntime& lm_br = *buckets_.at(lm_R);
        (void)lm_br.plan_lm_head->run();

        if (opt.temperature <= 0.0f) {
            std::vector<float> all_vals(size_t(world_size_) * lm_R);
            std::vector<int32_t> all_ids(size_t(world_size_) * lm_R);
            if (hccl_ && use_fast_ar_for(lm_R)) {
                const auto t_hc = std::chrono::steady_clock::now();
                fast_ar_all_gather_argmax(lm_R, all_vals.data(), all_ids.data());
                add_ms(profile_.prefill_hccl_ms, t_hc);
            } else if (hccl_) {
                const auto t_hc = std::chrono::steady_clock::now();
                hccl_->all_gather_f32(argmax_val_hbm_.addr(), ag_val_hbm_.addr(), lm_R, true);
                hccl_->all_gather_i32(argmax_id_hbm_.addr(), ag_id_hbm_.addr(), lm_R, true);
                add_ms(profile_.prefill_hccl_ms, t_hc);
                const std::array<DirectRuntime::DownloadSpan, 2> dls = {{
                    {ag_val_hbm_.addr(), all_vals.data(), all_vals.size() * sizeof(float)},
                    {ag_id_hbm_.addr(), all_ids.data(), all_ids.size() * sizeof(int32_t)},
                }};
                rt_->download_batch_sync(dls);
            } else {
                const std::array<DirectRuntime::DownloadSpan, 2> dls = {{
                    {argmax_val_hbm_.addr(), all_vals.data(), all_vals.size() * sizeof(float)},
                    {argmax_id_hbm_.addr(), all_ids.data(), all_ids.size() * sizeof(int32_t)},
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
            uint64_t dl_addr = logits_hbm_.addr();
            if (hccl_) {
                const auto t_hc = std::chrono::steady_clock::now();
                hccl_->all_gather_bf16(logits_hbm_.addr(), logits_ag_hbm_.addr(), shard_v, true);
                add_ms(profile_.prefill_hccl_ms, t_hc);
                dl_addr = logits_ag_hbm_.addr();
            }
            std::vector<uint16_t> full_logits(size_t(shard_v) * world_size_);
            rt_->download_sync(dl_addr, full_logits.data(), full_logits.size() * sizeof(uint16_t));
            out_last_token = sample_logits_bf16(full_logits, opt, static_cast<uint64_t>(start_pos + last));
        }
        add_ms(profile_.prefill_lm_head_ms, t_lm);
        add_ms(sp.lm_head_ms, t_lm);
    }

    profile_.prefill_calls += 1u;
    profile_.prefill_tokens += n_tokens;
    add_ms(profile_.prefill_total_ms, t_total0);

    if (pf.prof_enabled && rank_ == 0) {
        const double call_tot =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();
        std::printf(
            "[prefill_sub L=%u sl=%u tot=%.2fms] meta=%.2f emb=%.2f eng=%.2f | "
            "attn_pre=%.2f k6_idx=%.2f mla_dense=%.2f mla_sel=%.2f attn_post=%.2f | "
            "ffn_prep=%.2f moe_host=%.2f moe_hw=%.2f post_ffn=%.2f | hccl=%.2f mtp=%.2f lm=%.2f\n",
            n_tokens, n_slices, call_tot, sp.meta_ms, sp.embed_ms, sp.engram_ms,
            sp.attn_pre_ms, sp.k6_idx_ms, sp.mla_dense_ms, sp.mla_sel_ms, sp.attn_post_ms,
            sp.ffn_prep_ms, sp.moe_host_ms, sp.moe_hw_ms, sp.post_ffn_ms,
            sp.hccl_ms, sp.mtp_seed_ms, sp.lm_head_ms);
        std::printf(
            "[prefill_moe_hist L=%u] active_exps=%llu assigns=%llu waves=%llu | "
            "t32=%llu t64=%llu t128=%llu t256=%llu | "
            "1..32=%llu 33..64=%llu 65..128=%llu 129..256=%llu >256=%llu\n",
            n_tokens,
            static_cast<unsigned long long>(sp.moe_active_exps),
            static_cast<unsigned long long>(sp.moe_total_assigns),
            static_cast<unsigned long long>(sp.moe_waves),
            static_cast<unsigned long long>(sp.moe_t32),
            static_cast<unsigned long long>(sp.moe_t64),
            static_cast<unsigned long long>(sp.moe_t128),
            static_cast<unsigned long long>(sp.moe_t256),
            static_cast<unsigned long long>(sp.moe_exp_hist[0]),
            static_cast<unsigned long long>(sp.moe_exp_hist[1]),
            static_cast<unsigned long long>(sp.moe_exp_hist[2]),
            static_cast<unsigned long long>(sp.moe_exp_hist[3]),
            static_cast<unsigned long long>(sp.moe_exp_hist[4]));
        std::fflush(stdout);
    }
}

bool Dsv41FullEngine::run_prefill_l0_diag(const int32_t* token_ids, uint32_t n_tokens) {
    if (!prefill_rt_ || world_size_ != 1u || !token_ids || n_tokens == 0u ||
        n_tokens > PrefillMacroSramLayout::kSliceR || !buckets_.count(16u)) {
        return false;
    }

    const auto& lw0 = resident_.weights.layers.at(0);
    PrefillMacroRuntime& pf = *prefill_rt_;
    constexpr uint32_t R = PrefillMacroSramLayout::kSliceR;  // 512
    constexpr uint32_t H = Dsv41Dims::H;                     // 5120

    auto bf16_to_f32 = [](uint16_t b) -> float {
        return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
    };
    auto cmp_f32 = [](const char* label, const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double x = a[i], y = b[i];
            if (!std::isfinite(x) || !std::isfinite(y)) return -1.0;
            dot += x * y;
            na += x * x;
            nb += y * y;
            const double d = std::abs(x - y);
            diff2 += d * d;
            if (d > max_abs) max_abs = d;
        }
        const double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : ((na == nb) ? 1.0 : 0.0);
        const double rel = (na > 0.0) ? std::sqrt(diff2 / na) : std::sqrt(diff2);
        const double nrm_a = std::sqrt(na), nrm_b = std::sqrt(nb);
        std::printf("         [DIAG L0 %-10s] cos=%.6f rel_l2=%.5f max_abs=%.4e (norm dec=%.3f vs mac=%.3f, ratio=%.4f)\n",
                    label, cos, rel, max_abs, nrm_a, nrm_b, (nrm_a > 1e-12) ? (nrm_b / nrm_a) : 0.0);
        return cos;
    };

    // Download Layer-0 shared expert w2 linear col scales (5120 F32) to reconstruct exact decode shared_out
    std::vector<float> w2_s_host(H, 1.0f);
    rt_->download_sync(lw0.w2.s.addr, w2_s_host.data(), w2_s_host.size() * sizeof(float));

    // ---- Part A: Decode-16 Layer-0 Reference across all n_tokens (16 x 16 for L=256) ----
    std::vector<float> attn_dec(size_t(n_tokens) * H, 0.0f);
    std::vector<float> shared_dec(size_t(n_tokens) * H, 0.0f);
    std::vector<float> ffn_dec(size_t(n_tokens) * H, 0.0f);
    std::vector<float> routed_dec(size_t(n_tokens) * H, 0.0f);
    std::vector<float> xpost_dec(size_t(n_tokens) * Dsv41Dims::HC_MULT * H, 0.0f);
    std::vector<int32_t> topk_idx_dec(size_t(n_tokens) * Dsv41Dims::TOPK, 0);
    std::vector<float> topk_w_dec(size_t(n_tokens) * Dsv41Dims::TOPK, 0.0f);

    for (uint32_t off = 0; off < n_tokens; off += 16u) {
        const uint32_t ch = std::min<uint32_t>(16u, n_tokens - off);
        const uint32_t bR = select_bucket(ch);
        BucketRuntime& br = *buckets_.at(bR);

        std::vector<int32_t> tids(bR, 0), rpos(bR, 0), kvsl(2u * bR, -1);
        std::vector<uint16_t> wmask(size_t(bR) * Dsv41Topology::kWindowBufCap, kPfBf16NegInf);
        for (uint32_t r = 0; r < bR; ++r) {
            uint16_t* wm = wmask.data() + size_t(r) * Dsv41Topology::kWindowBufCap;
            if (r < ch) {
                const int32_t pos = static_cast<int32_t>(off + r);
                tids[r] = token_ids[off + r];
                rpos[r] = pos;
                kvsl[2u * r + 0u] = static_cast<int32_t>(uint32_t(pos) % Dsv41Topology::kWindowRingDepth);
                kvsl[2u * r + 1u] = 0;
                const int32_t lo = std::max<int32_t>(0, pos - static_cast<int32_t>(Dsv41Topology::kSlidingWindow) + 1);
                for (int32_t k = lo; k <= pos; ++k) {
                    wm[uint32_t(k) % Dsv41Topology::kWindowRingDepth] = kPfBf16Zero;
                }
            } else {
                wm[0] = kPfBf16Zero;
            }
        }
        const std::array<DirectRuntime::UploadSpan, 4> ups = {{
            {tids.data(), token_ids_hbm_.addr(), tids.size() * sizeof(int32_t)},
            {rpos.data(), rope_pos_hbm_.addr(), rpos.size() * sizeof(int32_t)},
            {kvsl.data(), kv_slots_hbm_.addr(), kvsl.size() * sizeof(int32_t)},
            {wmask.data(), win_mask_hbm_.addr(), wmask.size() * sizeof(uint16_t)},
        }};
        rt_->upload_batch_sync(ups);

        br.last_fast_slot = -1;
        (void)br.plan_embed->run();
        if (br.layers[0].attn_fast) {
            br.layers[0].attn_fast->patch_addr(TAG_WIN_KV, backbone_win_slot_addr(0u, 0));
            (void)br.layers[0].attn_fast->run();
        } else {
            DirectPlan& pm = *br.plan_mla_win_only;
            pm.patch_addr(TAG_SLOT_Q, q_all_hbm_.addr());
            pm.patch_addr(TAG_SLOT_O, o_bf16_hbm_.addr());
            pm.patch_addr(TAG_WIN_KV, backbone_win_slot_addr(0u, 0));
            pm.patch_addr(TAG_SLOT_WIN_MASK, win_mask_hbm_.addr());
            pm.patch_addr(TAG_SLOT_ROPE_POS, rope_pos_hbm_.addr());
            pm.patch_addr(TAG_SLOT_ATTN_SINK, resident_.weights.layers[0].attn_sink.addr);
            pm.patch_addr(TAG_SLOT_ROPE_COS, rope_base_cos_hbm_.addr());
            pm.patch_addr(TAG_SLOT_ROPE_SIN, rope_base_sin_hbm_.addr());
            std::array<DirectPlan*, 3> ch = {br.layers[0].attn_pre.get(), &pm, br.layers[0].attn_post.get()};
            (void)rt_->run_chain(ch);
        }

        std::vector<uint16_t> tmp_bf16(size_t(ch) * H);
        rt_->download_sync(comm_send_hbm_.addr(), tmp_bf16.data(), tmp_bf16.size() * sizeof(uint16_t));
        for (size_t i = 0; i < tmp_bf16.size(); ++i) attn_dec[size_t(off) * H + i] = bf16_to_f32(tmp_bf16[i]);

        if (br.layers[0].ffn) {
            (void)br.layers[0].ffn->run();
        } else {
            run_decode_rmw_moe_layer(br, 0u, ch);
        }

        std::vector<uint16_t> se_raw(size_t(ch) * H);
        std::vector<float> se_hs(ch);
        const uint64_t ti_src = br.layers[0].ffn
            ? br.sram.topk_idx
            : ((pf.dec_pcie_va != 0ull) ? (pf.dec_pcie_va + PrefillMacroRuntime::kDecPcieOffTopkIdx) : pf.topk_idx_hbm.addr());
        const uint64_t tw_src = br.layers[0].ffn
            ? br.sram.topk_w
            : ((pf.dec_pcie_va != 0ull) ? (pf.dec_pcie_va + PrefillMacroRuntime::kDecPcieOffTopkW) : pf.topk_w_hbm.addr());
        if (!br.layers[0].ffn && pf.dec_pcie_host != nullptr) {
            const std::array<DirectRuntime::DownloadSpan, 3> dls = {{
                {comm_send_addr(bR), tmp_bf16.data(), tmp_bf16.size() * sizeof(uint16_t)},
                {br.sram.se_out_raw, se_raw.data(), se_raw.size() * sizeof(uint16_t)},
                {br.sram.se_hs, se_hs.data(), se_hs.size() * sizeof(float)},
            }};
            rt_->download_batch_sync(dls);
            std::memcpy(topk_idx_dec.data() + size_t(off) * Dsv41Dims::TOPK,
                        static_cast<const uint8_t*>(pf.dec_pcie_host) + PrefillMacroRuntime::kDecPcieOffTopkIdx,
                        size_t(ch) * Dsv41Dims::TOPK * sizeof(int32_t));
            std::memcpy(topk_w_dec.data() + size_t(off) * Dsv41Dims::TOPK,
                        static_cast<const uint8_t*>(pf.dec_pcie_host) + PrefillMacroRuntime::kDecPcieOffTopkW,
                        size_t(ch) * Dsv41Dims::TOPK * sizeof(float));
        } else {
            const std::array<DirectRuntime::DownloadSpan, 5> dls = {{
                {comm_send_addr(bR), tmp_bf16.data(), tmp_bf16.size() * sizeof(uint16_t)},
                {br.sram.se_out_raw, se_raw.data(), se_raw.size() * sizeof(uint16_t)},
                {br.sram.se_hs, se_hs.data(), se_hs.size() * sizeof(float)},
                {ti_src, topk_idx_dec.data() + size_t(off) * Dsv41Dims::TOPK, size_t(ch) * Dsv41Dims::TOPK * sizeof(int32_t)},
                {tw_src, topk_w_dec.data() + size_t(off) * Dsv41Dims::TOPK, size_t(ch) * Dsv41Dims::TOPK * sizeof(float)},
            }};
            rt_->download_batch_sync(dls);
        }
        for (uint32_t r = 0; r < ch; ++r) {
            const float hs = se_hs[r];
            for (uint32_t c = 0; c < H; ++c) {
                const size_t loc = size_t(r) * H + c;
                const size_t dst = size_t(off + r) * H + c;
                const float tot = bf16_to_f32(tmp_bf16[loc]);
                const float se = bf16_to_f32(pf_f32_to_bf16_rne(bf16_to_f32(se_raw[loc]) * hs * w2_s_host[c]));
                ffn_dec[dst] = tot;
                shared_dec[dst] = se;
                routed_dec[dst] = tot - se;
            }
        }

        (void)br.plan_post_ffn->run();
        std::vector<uint16_t> xp_bf16(size_t(ch) * Dsv41Dims::HC_MULT * H);
        rt_->download_sync(x_res_hbm_.addr(), xp_bf16.data(), xp_bf16.size() * sizeof(uint16_t));
        for (size_t i = 0; i < xp_bf16.size(); ++i) {
            xpost_dec[size_t(off) * Dsv41Dims::HC_MULT * H + i] = bf16_to_f32(xp_bf16[i]);
        }
    }

    // ---- Part B: Macro-RMW Layer-0 on ALL n_tokens (sl = 0, slot 1) ----
    std::vector<int32_t> tok_ids(R, 0), rope_pos(R, 0), win_lin_slots(2u * R, -1);
    std::vector<uint16_t> win_mask(size_t(R) * Dsv41Topology::kWindowBufCap, kPfBf16NegInf);
    std::vector<int32_t> win_s_src(256u, -1), win_s_dst(256u, -1);
    const uint32_t n_save = std::min<uint32_t>(n_tokens, Dsv41Topology::kWindowRingDepth);
    const uint32_t save_r0 = n_tokens - n_save;
    for (uint32_t k = 0; k < n_save; ++k) {
        const uint32_t r = save_r0 + k;
        win_s_src[k] = static_cast<int32_t>(Dsv41Topology::kSlidingWindow + r);
        win_s_dst[k] = static_cast<int32_t>(r % Dsv41Topology::kWindowRingDepth);
    }
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t qt = r / PrefillMacroSramLayout::kQTile;
        const uint32_t dr = r - qt * PrefillMacroSramLayout::kQTile;
        uint16_t* wm = win_mask.data() + size_t(r) * Dsv41Topology::kWindowBufCap;
        if (r < n_tokens) {
            tok_ids[r] = token_ids[r];
            rope_pos[r] = static_cast<int32_t>(r);
            win_lin_slots[2u * r + 0u] = static_cast<int32_t>(Dsv41Topology::kSlidingWindow + r);
            win_lin_slots[2u * r + 1u] = 0;
            const int32_t base_k = -128 + static_cast<int32_t>(qt * 64u);
            for (uint32_t c = dr + 1u; c <= dr + Dsv41Topology::kSlidingWindow; ++c) {
                if (base_k + static_cast<int32_t>(c) >= 0) wm[c] = kPfBf16Zero;
            }
        } else {
            win_lin_slots[2u * r + 0u] = -1;
            win_lin_slots[2u * r + 1u] = 0;
            wm[0] = kPfBf16Zero;
        }
    }
    const std::array<DirectRuntime::UploadSpan, 6> pf_ups = {{
        {tok_ids.data(), pf.tok_ids_hbm.addr(), tok_ids.size() * sizeof(int32_t)},
        {rope_pos.data(), pf.rope_pos_hbm.addr(), rope_pos.size() * sizeof(int32_t)},
        {win_lin_slots.data(), pf.win_lin_slots_hbm.addr(), win_lin_slots.size() * sizeof(int32_t)},
        {win_mask.data(), pf.win_mask_hbm.addr(), win_mask.size() * sizeof(uint16_t)},
        {win_s_src.data(), pf.win_s_src_idx_hbm.addr(), win_s_src.size() * sizeof(int32_t)},
        {win_s_dst.data(), pf.win_s_dst_idx_hbm.addr(), win_s_dst.size() * sizeof(int32_t)},
    }};
    rt_->upload_batch_sync(pf_ups);

    (void)pf.plan_embed[0]->run();

    DirectPlan& p_pre = *pf.plan_attn_pre_plain;
    if (pf.has_hc_proj_mme) {
        p_pre.patch_addr(PTAG_HC_ATTN_FN_BF16, pf.hc_attn_fn_bf16_addr(0u));
    } else {
        p_pre.patch_addr(PTAG_HC_ATTN_FN, lw0.hc_attn_fn.addr);
    }
    p_pre.patch_addr(PTAG_HC_ATTN_SCALE, lw0.hc_attn_scale.addr);
    p_pre.patch_addr(PTAG_HC_ATTN_BASE, lw0.hc_attn_base.addr);
    p_pre.patch_addr(PTAG_ATTN_NORM, lw0.attn_norm.addr);
    p_pre.patch_addr(PTAG_QA_KV_W, lw0.qa_kv.w.addr);
    p_pre.patch_addr(PTAG_QA_KV_S, lw0.qa_kv.s_interleaved.addr);
    p_pre.patch_addr(PTAG_Q_NORM, lw0.q_norm.addr);
    p_pre.patch_addr(PTAG_QB_W, lw0.qb.w.addr);
    p_pre.patch_addr(PTAG_QB_S, lw0.qb.s_interleaved.addr);
    p_pre.patch_addr(PTAG_KV_NORM, lw0.kv_norm.addr);
    p_pre.patch_addr(PTAG_ROPE_COS, rope_base_cos_hbm_.addr());
    p_pre.patch_addr(PTAG_ROPE_SIN, rope_base_sin_hbm_.addr());
    p_pre.patch_addr(PTAG_X_RES, pf.x_res_hbm.addr());
    p_pre.patch_addr(PTAG_PRE_MIX, pf.pre_mix_hbm.addr());
    p_pre.patch_addr(PTAG_ATTN_HC_PRE, pf.attn_hc_pre_hbm.addr());
    p_pre.patch_addr(PTAG_ATTN_HC_POST, pf.attn_hc_post_hbm.addr());
    p_pre.patch_addr(PTAG_ATTN_HC_COMB, pf.attn_hc_comb_hbm.addr());
    p_pre.patch_addr(PTAG_ROPE_POS, pf.rope_pos_hbm.addr());
    p_pre.patch_addr(PTAG_WIN_LIN_SLOTS, pf.win_lin_slots_hbm.addr());
    (void)p_pre.run();

    const uint32_t n_qt = (n_tokens + PrefillMacroSramLayout::kQTile - 1u) / PrefillMacroSramLayout::kQTile;
    std::vector<DirectPlan*> mla_chain;
    for (uint32_t qt = 0; qt < n_qt; ++qt) {
        const uint32_t r0 = qt * PrefillMacroSramLayout::kQTile;
        DirectPlan& pm = *pf.plan_mla_pf64_win[qt];
        pm.patch_addr(TAG_SLOT_WIN_MASK, pf.win_mask_hbm.addr() + uint64_t(r0) * Dsv41Topology::kWindowBufCap * 2ull);
        pm.patch_addr(TAG_SLOT_ROPE_POS, pf.rope_pos_hbm.addr() + uint64_t(r0) * 4ull);
        pm.patch_addr(TAG_SLOT_ATTN_SINK, lw0.attn_sink.addr);
        pm.patch_addr(TAG_SLOT_ROPE_COS, rope_base_cos_hbm_.addr());
        pm.patch_addr(TAG_SLOT_ROPE_SIN, rope_base_sin_hbm_.addr());
        mla_chain.push_back(&pm);
    }
    DirectPlan& p_post = *pf.plan_attn_post;
    p_post.patch_addr(PTAG_WOA_W0, lw0.wo_a.group_w_addr(0));
    p_post.patch_addr(PTAG_WOA_W1, lw0.wo_a.group_w_addr(1));
    p_post.patch_addr(PTAG_WOA_S, lw0.wo_a.s_interleaved.addr);
    p_post.patch_addr(PTAG_WOB_W, lw0.wo_b.w.addr);
    p_post.patch_addr(PTAG_WOB_S, lw0.wo_b.s_interleaved.addr);
    p_post.patch_addr(PTAG_COMM_SEND, pf.comm_send_hbm.addr());
    pf.plan_win_scatter->patch_addr(PTAG_WIN_COPY_DST_KV, backbone_win_slot_addr(0u, 1));
    pf.plan_win_scatter->patch_addr(PTAG_WIN_COPY_SRC_IDX, pf.win_s_src_idx_hbm.addr());
    pf.plan_win_scatter->patch_addr(PTAG_WIN_COPY_DST_IDX, pf.win_s_dst_idx_hbm.addr());
    mla_chain.push_back(&p_post);
    mla_chain.push_back(pf.plan_win_scatter.get());
    (void)rt_->run_chain(mla_chain);

    std::vector<uint16_t> mac_bf16(size_t(n_tokens) * H);
    std::vector<float> attn_mac(size_t(n_tokens) * H);
    rt_->download_sync(pf.comm_send_hbm.addr(), mac_bf16.data(), mac_bf16.size() * sizeof(uint16_t));
    for (size_t i = 0; i < mac_bf16.size(); ++i) attn_mac[i] = bf16_to_f32(mac_bf16[i]);

    DirectPlan& p_fp = *pf.plan_ffn_prep[0];
    if (pf.has_hc_proj_mme) {
        p_fp.patch_addr(PTAG_HC_FFN_FN_BF16, pf.hc_ffn_fn_bf16_addr(0u));
    } else {
        p_fp.patch_addr(PTAG_HC_FFN_FN, lw0.hc_ffn_fn.addr);
    }
    p_fp.patch_addr(PTAG_HC_FFN_SCALE, lw0.hc_ffn_scale.addr);
    p_fp.patch_addr(PTAG_HC_FFN_BASE, lw0.hc_ffn_base.addr);
    p_fp.patch_addr(PTAG_FFN_NORM, lw0.ffn_norm.addr);
    p_fp.patch_addr(PTAG_GATE_W, lw0.gate_weight.addr);
    p_fp.patch_addr(PTAG_GATE_BIAS, lw0.gate_bias.addr);
    p_fp.patch_addr(PTAG_SE_W13_W, lw0.w13.w.addr);
    p_fp.patch_addr(PTAG_SE_W13_S, lw0.w13.s.addr);
    p_fp.patch_addr(PTAG_SE_W2_W, lw0.w2.w.addr);
    p_fp.patch_addr(PTAG_SE_W2_S, lw0.w2.s_interleaved.addr);
    (void)p_fp.run();

    std::vector<float> shared_mac(size_t(n_tokens) * H);
    std::vector<int32_t> topk_idx_mac(size_t(n_tokens) * Dsv41Dims::TOPK);
    std::vector<float> topk_w_mac(size_t(n_tokens) * Dsv41Dims::TOPK);
    if (!pf.moe_bf16_acc) {
        const std::array<DirectRuntime::DownloadSpan, 3> se_dls = {{
            {pf.comm_acc_f32_hbm.addr(), shared_mac.data(), shared_mac.size() * sizeof(float)},
            {pf.topk_idx_hbm.addr(), topk_idx_mac.data(), topk_idx_mac.size() * sizeof(int32_t)},
            {pf.topk_w_hbm.addr(), topk_w_mac.data(), topk_w_mac.size() * sizeof(float)},
        }};
        rt_->download_batch_sync(se_dls);
    } else {
        const std::array<DirectRuntime::DownloadSpan, 3> se_dls = {{
            {pf.comm_send_hbm.addr(), mac_bf16.data(), mac_bf16.size() * sizeof(uint16_t)},
            {pf.topk_idx_hbm.addr(), topk_idx_mac.data(), topk_idx_mac.size() * sizeof(int32_t)},
            {pf.topk_w_hbm.addr(), topk_w_mac.data(), topk_w_mac.size() * sizeof(float)},
        }};
        rt_->download_batch_sync(se_dls);
        for (size_t i = 0; i < mac_bf16.size(); ++i) shared_mac[i] = bf16_to_f32(mac_bf16[i]);
    }

    // Run Macro RMW-SRAM MoE for Layer 0 (identical to run_prefill_macro_chunk 4e!)
    std::array<std::vector<uint32_t>, Dsv41Dims::N_LOCAL_EXPERTS> exp_toks;
    std::array<std::vector<float>, Dsv41Dims::N_LOCAL_EXPERTS> exp_wts;
    const int32_t e_start = lw0.fp4.start_idx;
    const int32_t e_end = e_start + static_cast<int32_t>(lw0.fp4.n_experts);
    for (uint32_t r = 0; r < n_tokens; ++r) {
        for (uint32_t k = 0; k < Dsv41Dims::TOPK; ++k) {
            const int32_t eg = topk_idx_mac[size_t(r) * Dsv41Dims::TOPK + k];
            if (eg >= e_start && eg < e_end) {
                const uint32_t el = static_cast<uint32_t>(eg - e_start);
                exp_toks[el].push_back(r);
                exp_wts[el].push_back(topk_w_mac[size_t(r) * Dsv41Dims::TOPK + k]);
            }
        }
    }
    struct DiagTile {
        int32_t e_local = 0;
        std::array<int32_t, 256> tok_idx{};
        std::array<float, 256> tok_w{};
    };
    std::vector<DiagTile> t32, t64, t128, t256;
    for (uint32_t el = 0; el < lw0.fp4.n_experts; ++el) {
        const uint32_t cnt = static_cast<uint32_t>(exp_toks[el].size());
        uint32_t pos = 0;
        while (pos < cnt) {
            const uint32_t rem = cnt - pos;
            DiagTile jb;
            jb.e_local = static_cast<int32_t>(el);
            jb.tok_idx.fill(-1);
            jb.tok_w.fill(0.0f);
            const uint32_t take = (rem <= 128u) ? rem : std::min<uint32_t>(rem, 256u);
            for (uint32_t j = 0; j < take; ++j) {
                jb.tok_idx[j] = static_cast<int32_t>(exp_toks[el][pos + j]);
                jb.tok_w[j] = exp_wts[el][pos + j];
            }
            if (pf.has_moe_cap32 && rem <= 32u) t32.push_back(jb);
            else if (pf.has_moe_cap64 && rem <= 64u) t64.push_back(jb);
            else if (rem <= 128u) t128.push_back(jb);
            else t256.push_back(jb);
            pos += take;
        }
    }
    auto patch_moe_w = [&](DirectPlan& pl) {
        pl.patch_addr(PTAG_FP4_PK13, lw0.fp4.pk13.addr);
        pl.patch_addr(PTAG_FP4_ST13, lw0.fp4.st13.addr);
        pl.patch_addr(PTAG_FP4_RS13, lw0.fp4.rs13.addr);
        pl.patch_addr(PTAG_FP4_PK2, lw0.fp4.pk2.addr);
        pl.patch_addr(PTAG_FP4_ST2, lw0.fp4.st2.addr);
        pl.patch_addr(PTAG_FP4_RS2, lw0.fp4.rs2.addr);
    };
    std::vector<DirectPlan*> mfl;
    for (uint32_t i = 0; i < std::min<uint32_t>(static_cast<uint32_t>(t32.size()), kMoe32Wave); ++i) {
        patch_moe_w(*pf.plan_moe_32[i]);
        mfl.push_back(pf.plan_moe_32[i].get());
    }
    for (uint32_t i = 0; i < std::min<uint32_t>(static_cast<uint32_t>(t64.size()), kMoe64Wave); ++i) {
        patch_moe_w(*pf.plan_moe_64[i]);
        mfl.push_back(pf.plan_moe_64[i].get());
    }
    for (uint32_t i = 0; i < std::min<uint32_t>(static_cast<uint32_t>(t128.size()), kMoe128Wave); ++i) {
        patch_moe_w(*pf.plan_moe_128[i]);
        mfl.push_back(pf.plan_moe_128[i].get());
    }
    for (uint32_t i = 0; i < std::min<uint32_t>(static_cast<uint32_t>(t256.size()), kMoe256Wave); ++i) {
        patch_moe_w(*pf.plan_moe_256[i]);
        mfl.push_back(pf.plan_moe_256[i].get());
    }
    if (!mfl.empty()) rt_->flush_patches(mfl);

    auto run_diag_tier = [&](const std::vector<DiagTile>& tv, uint32_t wave_sz, uint32_t cap,
                             uint64_t e_hbm, uint64_t i_hbm, uint64_t w_hbm, auto& plans) {
        std::vector<int32_t> we(size_t(wave_sz) * 64u, -1), wi(size_t(wave_sz) * cap, -1);
        std::vector<float> ww(size_t(wave_sz) * cap, 0.0f);
        std::vector<DirectPlan*> wc(wave_sz);
        for (size_t off = 0; off < tv.size(); off += wave_sz) {
            const uint32_t wcnt = static_cast<uint32_t>(std::min<size_t>(wave_sz, tv.size() - off));
            for (uint32_t i = 0; i < wcnt; ++i) {
                we[size_t(i) * 64u] = tv[off + i].e_local;
                std::memcpy(wi.data() + size_t(i) * cap, tv[off + i].tok_idx.data(), size_t(cap) * sizeof(int32_t));
                std::memcpy(ww.data() + size_t(i) * cap, tv[off + i].tok_w.data(), size_t(cap) * sizeof(float));
                wc[i] = plans[i].get();
            }
            const std::array<DirectRuntime::UploadSpan, 3> wu = {{
                {we.data(), e_hbm, uint64_t(wcnt) * 256ull},
                {wi.data(), i_hbm, uint64_t(wcnt) * uint64_t(cap) * sizeof(int32_t)},
                {ww.data(), w_hbm, uint64_t(wcnt) * uint64_t(cap) * sizeof(float)},
            }};
            rt_->upload_batch_sync(wu);
            (void)rt_->run_chain(std::span<DirectPlan* const>(wc.data(), wcnt));
        }
    };
    if (!t32.empty()) {
        run_diag_tier(t32, kMoe32Wave, 32u, pf.moe32_e_sel_hbm.addr(), pf.moe32_tok_idx_hbm.addr(),
                      pf.moe32_tok_w_hbm.addr(), pf.plan_moe_32);
    }
    if (!t64.empty()) {
        run_diag_tier(t64, kMoe64Wave, 64u, pf.moe64_e_sel_hbm.addr(), pf.moe64_tok_idx_hbm.addr(),
                      pf.moe64_tok_w_hbm.addr(), pf.plan_moe_64);
    }
    if (!t128.empty()) {
        run_diag_tier(t128, kMoe128Wave, 128u, pf.moe128_e_sel_hbm.addr(), pf.moe128_tok_idx_hbm.addr(),
                      pf.moe128_tok_w_hbm.addr(), pf.plan_moe_128);
    }
    if (!t256.empty()) {
        run_diag_tier(t256, kMoe256Wave, 256u, pf.moe256_e_sel_hbm.addr(), pf.moe256_tok_idx_hbm.addr(),
                      pf.moe256_tok_w_hbm.addr(), pf.plan_moe_256);
    }

    if (!pf.moe_bf16_acc) {
        (void)pf.plan_moe_finalize[0]->run();
    }

    std::vector<float> ffn_mac(size_t(n_tokens) * H), routed_mac(size_t(n_tokens) * H);
    rt_->download_sync(pf.comm_send_hbm.addr(), mac_bf16.data(), mac_bf16.size() * sizeof(uint16_t));
    for (size_t i = 0; i < mac_bf16.size(); ++i) {
        ffn_mac[i] = bf16_to_f32(mac_bf16[i]);
        routed_mac[i] = ffn_mac[i] - shared_mac[i];
    }

    (void)pf.plan_post_ffn[0]->run();

    std::vector<uint16_t> xp_mac_bf16(size_t(n_tokens) * Dsv41Dims::HC_MULT * H);
    std::vector<float> xpost_mac(xp_mac_bf16.size());
    rt_->download_sync(pf.x_res_hbm.addr(), xp_mac_bf16.data(), xp_mac_bf16.size() * sizeof(uint16_t));
    for (size_t i = 0; i < xp_mac_bf16.size(); ++i) xpost_mac[i] = bf16_to_f32(xp_mac_bf16[i]);

    // Compare TopK routing exactness + all Layer-0 sub-stages!
    size_t idx_eq = 0;
    for (size_t i = 0; i < topk_idx_dec.size(); ++i) idx_eq += (topk_idx_dec[i] == topk_idx_mac[i]);
    std::printf("         [DIAG L0 topk      ] exact_idx=%zu/%zu | t32=%zu t64=%zu t128=%zu t256=%zu | ",
                idx_eq, topk_idx_dec.size(), t32.size(), t64.size(), t128.size(), t256.size());
    double wdot = 0.0, wna = 0.0, wnb = 0.0, wmax = 0.0;
    for (size_t i = 0; i < topk_w_dec.size(); ++i) {
        wdot += double(topk_w_dec[i]) * topk_w_mac[i];
        wna += double(topk_w_dec[i]) * topk_w_dec[i];
        wnb += double(topk_w_mac[i]) * topk_w_mac[i];
        wmax = std::max(wmax, std::abs(double(topk_w_dec[i]) - topk_w_mac[i]));
    }
    std::printf("topk_w cos=%.6f max_abs=%.3e\n",
                (wna > 0.0 && wnb > 0.0) ? (wdot / (std::sqrt(wna) * std::sqrt(wnb))) : 1.0, wmax);
    const double c_attn = cmp_f32("attn_out", attn_dec, attn_mac);
    const double c_se = cmp_f32("shared_out", shared_dec, shared_mac);
    const double c_rt = cmp_f32("routed_out", routed_dec, routed_mac);
    (void)cmp_f32("ffn_total", ffn_dec, ffn_mac);
    const double c_xp = cmp_f32("x_post_ffn", xpost_dec, xpost_mac);
    std::fflush(stdout);

    free_slot(0);
    free_slot(1);

    return (idx_eq == topk_idx_dec.size()) && (c_attn >= 0.9999) && (c_se >= 0.999) &&
           (c_rt >= 0.999) && (c_xp >= 0.9995);
}

// =============================================================================
// High-Batch Decode (R >= 48) RMW-SRAM MME MoE Acceleration
//   Reuses prefill_rt_'s already-compiled cap={32,64,128} RMW-SRAM MME tile plans
//   & FP32 accumulation buffer to replace TPC-compute-bound fp4_rgemv at C=8/16/32!
// =============================================================================

void Dsv41FullEngine::compile_decode_rmw_moe_plans() {
    if (!prefill_rt_ || !prefill_rt_->has_moe_cap32 || prefill_rt_->moe_bf16_acc) {
        return;
    }
    if (const char* env = std::getenv("EP4_DIRECT_DECODE_RMW_MOE"); env && *env && std::strcmp(env, "0") == 0) {
        return;
    }
    // Default R >= 48 (C=8/16 per pod) with pipelined 4-expert quads + async background
    // ECB patching! Frees 39 huge R=48 RGEMV FFN plans (~5.5 MiB hbm_shared) and eliminates EP4 straggler HCCL wait!
    uint32_t min_r = 6u;
    if (const char* env = std::getenv("EP4_DIRECT_DECODE_RMW_MIN_R"); env && *env) {
        const long long v = std::atoll(env);
        if (v >= 1 && v <= 96) min_r = static_cast<uint32_t>(v);
    }

    PrefillMacroRuntime& pf = *prefill_rt_;
    const uint64_t pfm_isa = kernels_->get("direct_dec_rmw_se_fin");
    const uint64_t route_isa = kernels_->get("direct_moe_route_topk_dsv41");
    const uint32_t n_layers = static_cast<uint32_t>(resident_.weights.layers.size());
    constexpr uint64_t kSlabOffM8Meta  = 0ull;      // 31 * 9 * 4  = 1116 B -> align 256 -> 1280
    constexpr uint64_t kSlabOffM8W     = 1280ull;   // 31 * 8 * 4  = 992 B  -> align 256 -> 2304
    constexpr uint64_t kSlabOffM32Meta = 2304ull;   // 7  * 33 * 4 = 924 B  -> align 256 -> 3328
    constexpr uint64_t kSlabOffM32W    = 3328ull;   // 7  * 32 * 4 = 896 B  -> align 256 -> 4352
    constexpr uint64_t kSlabOffRgP1    = 4352ull;   // 769 * 4     = 3076 B -> align 256 -> 7680
    constexpr uint64_t kSlabOffRgP2    = 7680ull;   // 769 * 4     = 3076 B -> align 256 -> 11008
    constexpr uint64_t kSlabOffRgSw    = 11008ull;  // 384 * 4     = 1536 B -> align 256 -> 12800
    constexpr uint64_t kSlabTotalBytes = 12800ull;
    const bool want_pcie_meta = pf_env_flag_default_true("EP4_DIRECT_DECODE_PCIE_META");
    if (want_pcie_meta && pf.dec_pcie_va == 0ull) {
        constexpr size_t kAllocBytes = PrefillMacroRuntime::kDecPcieBytes * 2u;  // 64 KiB guarantees a non-4G-crossing 32 KiB half
        void* raw = nullptr;
        if (::posix_memalign(&raw, 4096u, kAllocBytes) == 0 && raw != nullptr) {
            std::memset(raw, 0, kAllocBytes);
            const uint64_t va = rt_->map_host_pcie(raw, kAllocBytes);
            if (va != 0ull) {
                const bool lo_cross = ((va >> 32) != ((va + PrefillMacroRuntime::kDecPcieBytes - 1ull) >> 32));
                const size_t shift = lo_cross ? PrefillMacroRuntime::kDecPcieBytes : 0u;
                pf.dec_pcie_raw = raw;
                pf.dec_pcie_raw_va = va;
                pf.dec_pcie_host = static_cast<uint8_t*>(raw) + shift;
                pf.dec_pcie_va = va + shift;
                pf.dec_pcie_rt = rt_.get();
            } else {
                std::free(raw);
            }
        }
    }
    if (pf.dec_moe_32.e_sel_hbm.addr() == 0ull) {
        const uint64_t aligned_slab = align_up_pf(kSlabTotalBytes, 4096ull);
        pf.dec_moe_32.e_sel_hbm = DeviceMem(rt_->device_id(), aligned_slab);
        total_hbm_allocated_ += aligned_slab;
    }
    if (pf.dec_rmw_slab_host.data() == nullptr) {
        pf.dec_rmw_slab_host = HostMem(rt_->device_id(), kSlabTotalBytes);
        std::memset(pf.dec_rmw_slab_host.data(), 0, kSlabTotalBytes);
    }
    const uint64_t dec_topk_idx_va = (pf.dec_pcie_va != 0ull)
        ? (pf.dec_pcie_va + PrefillMacroRuntime::kDecPcieOffTopkIdx)
        : pf.topk_idx_hbm.addr();
    const uint64_t dec_topk_w_va = (pf.dec_pcie_va != 0ull)
        ? (pf.dec_pcie_va + PrefillMacroRuntime::kDecPcieOffTopkW)
        : pf.topk_w_hbm.addr();
    // Keep RMW-MoE meta/weight slab in HBM so all 24 TPCs avoid serialized scalar PCIe reads per expert!
    const uint64_t pre_slab_a = pf.dec_moe_32.e_sel_hbm.addr();
    const uint64_t rmw_route_isa = kernels_->try_get("direct_moe_route_rmw");
    const bool want_ondev_route =
        (rmw_route_isa != 0ull) && (pf.dec_pcie_va != 0ull) && pf_env_flag_default_true("EP4_DIRECT_DECODE_ONDEV_R6");
    const uint64_t dec_count_pcie_va =
        (pf.dec_pcie_va != 0ull) ? (pf.dec_pcie_va + PrefillMacroRuntime::kDecPcieOffCount) : 0ull;
    uint32_t upgraded = 0u;

    for (auto& [R, br_ptr] : buckets_) {
        if (R < min_r || !br_ptr) continue;
        BucketRuntime& br = *br_ptr;
        const auto& S = br.sram;

        // 1. Finalize plan: FP32 pf.comm_acc_f32_hbm[0..R) -> BF16 comm_send_addr(R)[0..R) (0 patches!)
        {
            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            const std::array<DirectTpcTensor, 8> t = {
                pf_t2(pf.comm_acc_f32_hbm.addr(), DType::F32, Dsv41Dims::H, R),
                pf_t2(comm_send_addr(R), DType::BF16, Dsv41Dims::H, R),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
            };
            const uint32_t fin_parts = (R <= 6u) ? 4u : 1u;
            const std::array<uint32_t, 2> srfs = {6u | (fin_parts << 8u) /*mode=f32_to_bf16*/, dk::f32_bits(0.0f)};
            p->add_tpc(pfm_isa, t, srfs, R * fin_parts, active_tpc_pf(R * fin_parts), -1, 0, -1, 0xf, {}, {}, 0);
            p->prepare();
            br.plan_moe_finalize_rmw = std::move(p);
        }

        // 2. Per-layer ffn_prep_rmw: fused hc_post(attn)+norm->pf.ffn_x_fp8 + router/topk->dec_topk +
        //    shared_w13/swiglu/shared_w2 -> direct_dec_rmw_se_fin Mode 4 (se_dq_to_f32 -> pf.comm_acc_f32)!
        //    When Fast-AR is active (R <= 6), overlaps FFN hc_proj_m0 behind router+shared_w13 and hc_sinkhorn_m1
        //    behind shared_w2, eliminating standalone plan_hc_ffn_mix from Collective #2!
        const uint64_t hpp_isa = kernels_->get("direct_hc_post_pre_rmsnorm_fp8");
        const uint64_t hpp_rrms_isa = kernels_->try_get("direct_hc_post_pre_rmsnorm_fp8_rrms");
        const bool enable_inline_hc = pf_env_flag_default_true("EP4_DIRECT_INLINE_HC_FAST_AR");
        const bool inline_hc_ffn =
            enable_inline_hc && use_fast_ar_for(R) && has_hc_fn_bf16_ && (R == 1u || R == 6u);
        const uint64_t hcps_m0_isa = inline_hc_ffn ? kernels_->get("direct_hc_proj_m0_small") : 0ull;
        const uint64_t hcps_m1_isa = inline_hc_ffn ? kernels_->get("direct_hc_sinkhorn_m1") : 0ull;
        for (uint32_t li = 0; li < n_layers; ++li) {
            const auto& lw = resident_.weights.layers.at(li);
            auto plan = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;

            // Stage 1: Fused hc_post_res(attn) + hc_pre + ffn_norm + FP8 quant (+ x_rrms when inline_hc_ffn!)
            const int s_norm = sb.alloc();
            const bool wrote_ffn_rrms = (inline_hc_ffn && hpp_rrms_isa != 0ull);
            if (wrote_ffn_rrms) {
                const std::array<DirectTpcTensor, 10> t = {
                    pf_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
                    pf_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                    pf_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                    pf_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                    pf_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                    pf_t1(lw.ffn_norm.addr, DType::BF16, Dsv41Dims::H),
                    pf_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                    pf_t2(pf.ffn_x_fp8_hbm.addr(), DType::F8, Dsv41Dims::H, R),
                    pf_t2(pf.ffn_x_scale_hbm.addr(), DType::F32, 1u, R),
                    pf_t2(hc_rrms_hbm_.addr(), DType::F32, 1u, R),
                };
                const std::array<uint32_t, 3> srfs = {
                    dk::f32_bits(dk::dsv41::kRmsNormEps),
                    dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                    3u /*use_pow2 | write_normed*/,
                };
                plan->add_tpc(hpp_rrms_isa, t, srfs, R, active_tpc_pf(R), -1, 0, s_norm, 0xf, {}, {}, 0);
                sb.add(s_norm, active_tpc_pf(R));
            } else {
                const std::array<DirectTpcTensor, 9> t = {
                    pf_t2(comm_recv_addr(R), DType::BF16, Dsv41Dims::H, R),
                    pf_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R),
                    pf_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                    pf_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                    pf_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                    pf_t1(lw.ffn_norm.addr, DType::BF16, Dsv41Dims::H),
                    pf_t2(S.x_norm, DType::BF16, Dsv41Dims::H, R),
                    pf_t2(pf.ffn_x_fp8_hbm.addr(), DType::F8, Dsv41Dims::H, R),
                    pf_t2(pf.ffn_x_scale_hbm.addr(), DType::F32, 1u, R),
                };
                const std::array<uint32_t, 3> srfs = {
                    dk::f32_bits(dk::dsv41::kRmsNormEps),
                    dk::f32_bits(1.0f / float(Dsv41Dims::H)),
                    3u /*use_pow2 | write_normed*/,
                };
                plan->add_tpc(hpp_isa, t, srfs, R, active_tpc_pf(R), -1, 0, s_norm, 0xf, {}, {}, 0);
                sb.add(s_norm, active_tpc_pf(R));
            }

            // Stage 2: Router MME + Shared w13 MME (+ MME hc_proj_bf16) immediately after s_norm!
            // Strictly monotonic TPC wait schedule (`s_se1 -> s_se2` [or `s_norm -> s_se1 -> s_se2` for TPC hc_proj]):
            //   - router(-1) -> shared_w13(s_se1) -> hc_proj_bf16(-1) ensures s_se1 proves router+w13 done
            //   - swiglu(wait=s_se1, sig=s_se_sw) -> shared_w2(wait=s_se_sw, sig=s_se2) || moe_route_topk(wait=-1, sig=s_se2)
            //   - s_se2 proves hc_proj_bf16 + shared_w2 + all moe_route_topk TPCs done, strictly after s_se1!
            plan->add_mme(br.mme.router, S.x_norm, lw.gate_weight.addr, S.router_logits, 0, s_norm, sb.get(s_norm), -1);

            const int s_se1 = sb.alloc();
            plan->add_mme(br.mme.shared_w13, pf.ffn_x_fp8_hbm.addr(), lw.w13.w.addr, S.se_gu_raw, 0,
                          s_norm, sb.get(s_norm), s_se1);
            sb.add(s_se1, br.mme.shared_w13.signal_count);

            const std::array<DirectTpcTensor, 10> hc_t = {
                pf_t2(x_res_hbm_.addr(), DType::BF16, 4u * Dsv41Dims::H, R),
                pf_t3(inline_hc_ffn ? hc_ffn_fn_bf16_addr(li) : x_res_hbm_.addr(), DType::BF16, 4u * Dsv41Dims::H, 24u, 1u),
                pf_t2(hc_raw_mixes_hbm_.addr(), DType::F32, 24u, R),
                pf_t2(hc_rrms_hbm_.addr(), DType::F32, 1u, R),
                pf_t2(hc_ffn_scale_all_hbm_.addr() + uint64_t(li) * 3ull * 4ull, DType::F32, 3u, 1u),
                pf_t2(hc_ffn_base_all_hbm_.addr() + uint64_t(li) * 24ull * 4ull, DType::F32, 24u, 1u),
                pf_t2(pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R),
                pf_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R),
                pf_t1(hc_ffn_lid_hbm_.addr(), DType::I32, 2u),
            };
            if (inline_hc_ffn) {
                if (wrote_ffn_rrms && br.mme.has_hc_proj_bf16) {
                    plan->add_mme(br.mme.hc_proj_bf16, x_res_hbm_.addr(), hc_ffn_fn_bf16_addr(li),
                                  hc_raw_mixes_hbm_.addr(), 0, s_norm, sb.get(s_norm), -1);
                } else {
                    const std::array<uint32_t, 5> srfs0 = {
                        0u, dk::f32_bits(dk::dsv41::kRmsNormEps), dk::f32_bits(1.0e-6f), 20u,
                        4u /*force_li0*/ | (wrote_ffn_rrms ? 8u /*skip_rrms*/ : 0u)};
                    plan->add_tpc(hcps_m0_isa, hc_t, srfs0, 24u, 24u, s_norm, sb.get(s_norm), -1, 0xf, {}, {}, 0);
                }
            }

            // Stage 3: Shared Expert SwiGLU (wait=s_se1) -> shared_w2 MME (sig=s_se2) || moe_route_topk (wait=-1, sig=s_se2)
            const int s_se_sw = sb.alloc();
            {
                const std::array<DirectTpcTensor, 5> t = {
                    pf_t2(S.se_gu_raw, DType::BF16, Dsv41Dims::SHARED_2I, R),
                    pf_t2(pf.ffn_x_scale_hbm.addr(), DType::F32, 1u, R),
                    pf_t1(lw.w13.s.addr, DType::F32, Dsv41Dims::SHARED_2I),
                    pf_t2(S.se_hq, DType::F8, Dsv41Dims::SHARED_I, R),
                    pf_t2(S.se_hs, DType::F32, 1u, R),
                };
                const dk::swiglu_dq_fp8::Srfs srfs{dk::dsv41::kSwigluLimit, dk::swiglu_dq_fp8::kFlagUsePow2};
                const auto sw = srfs.words();
                sb.add(s_se_sw,
                       pf_add_spec_tpc(*plan, kernels_->get("direct_swiglu_se576"), dk::swiglu_dq_fp8::kSpec,
                                       t, sw, dk::swiglu_dq_fp8::grid(R), s_se1, sb.get(s_se1), s_se_sw));
            }
            const int s_se2 = sb.alloc();
            plan->add_mme(br.mme.shared_w2, S.se_hq, lw.w2.w.addr, S.se_out_raw, 0, s_se_sw, sb.get(s_se_sw), s_se2);
            sb.add(s_se2, br.mme.shared_w2.signal_count);

            const bool use_ondev_r6 = want_ondev_route && (R == 6u);
            const uint64_t tk_i_a = use_ondev_r6 ? pf.topk_idx_hbm.addr() : dec_topk_idx_va;
            const uint64_t tk_w_a = use_ondev_r6 ? pf.topk_w_hbm.addr() : dec_topk_w_va;
            {
                const std::array<DirectTpcTensor, 7> t = {
                    pf_t2(S.router_logits, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS, R),
                    pf_t1(lw.gate_bias.addr, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS),
                    pf_t2(tk_i_a, DType::I32, Dsv41Dims::TOPK, R),
                    pf_t2(tk_w_a, DType::F32, Dsv41Dims::TOPK, R),
                    pf_t1(tk_i_a, DType::I32, 1u),
                    pf_t1(tk_i_a, DType::I32, 1u),
                    pf_t1(tk_w_a, DType::F32, 1u),
                };
                const dk::moe_route_topk::Srfs s0{1.0f / dk::dsv41::kGateTemp, dk::dsv41::kRouteScale,
                                                  static_cast<uint32_t>(lw.fp4.start_idx), lw.fp4.n_experts,
                                                  1u, 1u, dk::moe_route_topk::kFlagNormTopkProb};
                const auto sw0 = s0.words();
                const uint32_t sig_tk = pf_add_spec_tpc(
                    *plan, route_isa, dk::moe_route_topk::kSpec,
                    t, sw0, dk::moe_route_topk::grid_parallel_topk(R), -1, 0u, use_ondev_r6 ? s_se2 : -1);
                if (use_ondev_r6) sb.add(s_se2, sig_tk);
            }

            if (use_ondev_r6) {
                // Stage 4a (TPC0, wait=s_se2): packs ascending-sorted meta/tok_w in HBM + writes 4B n_used to PCIe!
                const std::array<DirectTpcTensor, 6> t_rmw = {
                    pf_t2(pf.topk_idx_hbm.addr(), DType::I32, Dsv41Dims::TOPK, R),
                    pf_t2(pf.topk_w_hbm.addr(), DType::F32, Dsv41Dims::TOPK, R),
                    pf_t2(kv_slots_hbm_.addr(), DType::I32, 2u, R),
                    pf_t2(pre_slab_a + kSlabOffM8Meta, DType::I32, 9u, 31u),
                    pf_t2(pre_slab_a + kSlabOffM8W, DType::F32, 8u, 31u),
                    pf_t1(dec_count_pcie_va, DType::I32, 1u),
                };
                const std::array<uint32_t, 5> srfs_rmw = {
                    static_cast<uint32_t>(lw.fp4.start_idx),
                    lw.fp4.n_experts,
                    8u,
                    31u /*max_exps*/,
                    1u /*check_valid via kv_slots*/,
                };
                plan->add_tpc(rmw_route_isa, t_rmw, srfs_rmw, 1u, 1u, s_se2, sb.get(s_se2), -1, 0xf, {}, {}, 0);
                pf.dec_ondev_r6 = true;
            }

            {
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                    pf_t2(S.se_hs, DType::F32, 1u, R),
                    pf_t1(lw.w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                    pf_t2(pf.comm_acc_f32_hbm.addr(), DType::F32, Dsv41Dims::H, R),
                    pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                    pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                    pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                    pf_t2(S.se_out_raw, DType::BF16, Dsv41Dims::H, R),
                };
                const uint32_t se_parts = (R <= 6u) ? 4u : 1u;
                const std::array<uint32_t, 2> srfs = {4u | (se_parts << 8u) /*mode=se_dq_to_f32*/, dk::f32_bits(0.0f)};
                plan->add_tpc(pfm_isa, t, srfs, R * se_parts, active_tpc_pf(R * se_parts),
                              use_ondev_r6 ? -1 : s_se2, use_ondev_r6 ? 0u : sb.get(s_se2), -1, 0xf, {}, {}, 0);
            }

            if (inline_hc_ffn) {
                const std::array<uint32_t, 5> srfs1 = {
                    1u, dk::f32_bits(dk::dsv41::kRmsNormEps), dk::f32_bits(1.0e-6f), 20u, 4u /*force_li0*/};
                plan->add_tpc(hcps_m1_isa, hc_t, srfs1, R, active_tpc_pf(R), -1, 0u, -1, 0xf, {}, {}, 0);
                br.layers[li].hc_ffn_inlined_rmw = true;
            }

            plan->prepare();
            br.layers[li].ffn_prep_rmw = std::move(plan);
            // Free superseded TPC-RGEMV FFN plan on R >= min_r (keep L0 on R=48 for prefill_l0_diag & L0/L1/L2/L14 on R=6 for parity_full!)
            const bool keep_for_diag = (li == 0u && R == 48u) || (R == 6u && (li == 0u || li == 1u || li == 2u || li == 14u));
            if (R >= min_r && !keep_for_diag) {
                br.layers[li].ffn.reset();
            }
        }
        ++upgraded;
    }
    if (upgraded == 0u) return;

    // 3. RMW-Aux: Zero-Transition (ALL small_vlm=1), Zero-Shuffle (pre-deinterleaved rs13), Zero-Bubble
    //    2-Tier Decode RMW-SRAM MoE Pool:
    //      - Tier 1 (`cap=8`, 4-way striped gather/scatter, fused expand_w13_both + MME moe_w13_full_cap8):
    //        2-Bank `{16, 8, 4, 2, 1}` = 31 slots/bank (1 single wave even at SP_C16!)
    //      - Tier 2 (`cap=32`, fused expand_w13_both + MME moe_w13_full_cap32):
    //        2-Bank `{4, 2, 1}` = 7 slots/bank (hot experts cnt in 9..32)
    //      - Optional 2-Bank `rg_plan` fallback for EP4_DIRECT_HYBRID_KCUT > 0 A/B comparison.
    {
        auto alloc_d = [&](uint64_t bytes) {
            const uint64_t sz = align_up_pf(std::max<uint64_t>(bytes, 256ull), 256ull);
            total_hbm_allocated_ += sz;
            return DeviceMem(session_->id(), sz);
        };

        const auto& lw0 = resident_.weights.layers.at(0);
        const uint32_t E = lw0.fp4.n_experts;
        const uint32_t E2 = 2u * E;
        const uint32_t I = Dsv41Dims::MOE_I;
        const uint32_t H = Dsv41Dims::H;

        // Pre-deinterleave lw.fp4.rs13 [4608, E] F32 once at init into `pf.fp4_rs13_int_hbm` (70.3 MiB HBM, ~15 ms)
        // Layout per 128-float block: [even lanes 0,2..126 (64), odd lanes 1,3..127 (64)] -> ZERO VPU shuffles in SwiGLU!
        {
            const uint32_t elems_per_layer = E * 2u * I;
            const uint64_t layer_bytes = uint64_t(elems_per_layer) * sizeof(float);
            pf.fp4_rs13_int_layer_bytes = layer_bytes;
            pf.fp4_rs13_int_hbm = alloc_d(uint64_t(n_layers) * layer_bytes);
            std::vector<float> all_int(size_t(n_layers) * elems_per_layer);
            std::vector<float> tmp_src;
            for (uint32_t li = 0; li < n_layers; ++li) {
                const float* src = nullptr;
                const std::string tname = "layers." + std::to_string(li) + ".ffn.fp4.rs13";
                if (loader_) {
                    const auto* ent = loader_->find_entry(tname);
                    if (ent && ent->nbytes == layer_bytes) {
                        src = static_cast<const float*>(loader_->host_ptr(tname));
                    }
                }
                if (!src) {
                    tmp_src.resize(elems_per_layer);
                    rt_->download_sync(resident_.weights.layers.at(li).fp4.rs13.addr, tmp_src.data(), layer_bytes);
                    src = tmp_src.data();
                }
                float* dst = all_int.data() + size_t(li) * elems_per_layer;
                for (uint32_t e = 0; e < E; ++e) {
                    const float* se = src + size_t(e) * (2u * I);
                    float* de = dst + size_t(e) * (2u * I);
                    for (uint32_t c = 0; c < 2u * I; c += 128u) {
                        for (uint32_t j = 0; j < 64u; ++j) {
                            de[c + j]       = se[c + 2u * j];
                            de[c + 64u + j] = se[c + 2u * j + 1u];
                        }
                    }
                }
            }
            rt_->upload_sync(all_int.data(), pf.fp4_rs13_int_hbm.addr(), uint64_t(n_layers) * layer_bytes);
        }

        // MTP-Chain: Pre-deinterleave MTP 3-layer FP4 w13 row scales [4608, 32, 3] F32 (1.77 MiB) & compile
        // `mbr.ffn_prep_rmw[0..2]` + `mbr.plan_moe_finalize_rmw` for multi-slot MTP buckets (R >= 16)!
        uint32_t upgraded_mtp = 0u;
        const bool enable_mtp_rmw = pf_env_flag_default_true("EP4_DIRECT_MTP_RMW_MOE");
        if (enable_mtp_rmw && resident_.weights.mtp.size() >= Dsv41Topology::kNumMtpLayers && !mtp_buckets_.empty()) {
            const auto& mlw0 = resident_.weights.mtp.at(0).block;
            const uint32_t E_mtp = mlw0.fp4.n_experts;
            const bool geom_ok = (E_mtp > 0u && E_mtp <= E &&
                                  mlw0.fp4.s13_width == lw0.fp4.s13_width &&
                                  mlw0.fp4.s13_splits == lw0.fp4.s13_splits &&
                                  mlw0.fp4.s2_width == lw0.fp4.s2_width &&
                                  mlw0.fp4.s2_splits == lw0.fp4.s2_splits);
            if (geom_ok) {
                const uint32_t n_mtp = Dsv41Topology::kNumMtpLayers;
                const uint32_t elems_mtp = E_mtp * 2u * I;
                const uint64_t layer_bytes_mtp = uint64_t(elems_mtp) * sizeof(float);
                pf.mtp_fp4_rs13_int_layer_bytes = layer_bytes_mtp;
                pf.mtp_fp4_rs13_int_hbm = alloc_d(uint64_t(n_mtp) * layer_bytes_mtp);
                std::vector<float> all_mtp_int(size_t(n_mtp) * elems_mtp);
                std::vector<float> tmp_src;
                for (uint32_t st = 0; st < n_mtp; ++st) {
                    const float* src = nullptr;
                    const std::string tname = "mtp." + std::to_string(st) + ".block.ffn.fp4.rs13";
                    if (loader_) {
                        const auto* ent = loader_->find_entry(tname);
                        if (ent && ent->nbytes == layer_bytes_mtp) {
                            src = static_cast<const float*>(loader_->host_ptr(tname));
                        }
                    }
                    if (!src) {
                        tmp_src.resize(elems_mtp);
                        rt_->download_sync(resident_.weights.mtp.at(st).block.fp4.rs13.addr,
                                           tmp_src.data(), layer_bytes_mtp);
                        src = tmp_src.data();
                    }
                    float* dst = all_mtp_int.data() + size_t(st) * elems_mtp;
                    for (uint32_t e = 0; e < E_mtp; ++e) {
                        const float* se = src + size_t(e) * (2u * I);
                        float* de = dst + size_t(e) * (2u * I);
                        for (uint32_t c = 0; c < 2u * I; c += 128u) {
                            for (uint32_t j = 0; j < 64u; ++j) {
                                de[c + j]       = se[c + 2u * j];
                                de[c + 64u + j] = se[c + 2u * j + 1u];
                            }
                        }
                    }
                }
                rt_->upload_sync(all_mtp_int.data(), pf.mtp_fp4_rs13_int_hbm.addr(), uint64_t(n_mtp) * layer_bytes_mtp);

                for (auto& [Rm, mbr_ptr] : mtp_buckets_) {
                    if (Rm < 5u || !mbr_ptr) continue;
                    MtpBucketRuntime& mbr = *mbr_ptr;
                    const auto& Sm = mbr.sram;

                    // Finalize: FP32 pf.comm_acc_f32_hbm[0..Rm) -> BF16 comm_send_addr(Rm)[0..Rm)
                    {
                        auto p = std::make_unique<DirectPlan>(*rt_, 0);
                        const std::array<DirectTpcTensor, 8> t = {
                            pf_t2(pf.comm_acc_f32_hbm.addr(), DType::F32, Dsv41Dims::H, Rm),
                            pf_t2(comm_send_addr(Rm), DType::BF16, Dsv41Dims::H, Rm),
                            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                            pf_t1(pf.zero_batch_idx_hbm.addr(), DType::I32, 1u),
                        };
                        const uint32_t fin_parts = (Rm <= 6u) ? 4u : 1u;
                        const std::array<uint32_t, 2> srfs = {6u | (fin_parts << 8u) /*mode=f32_to_bf16*/, dk::f32_bits(0.0f)};
                        p->add_tpc(pfm_isa, t, srfs, Rm * fin_parts, active_tpc_pf(Rm * fin_parts), -1, 0, -1, 0xf, {}, {}, 0);
                        p->prepare();
                        mbr.plan_moe_finalize_rmw = std::move(p);
                    }

                    // Per-stage ffn_prep_rmw[0..2]: hc_proj || hc_pre_rmsnorm_fp8 -> router + shared_w13 || hc_sinkhorn
                    //   -> top-3 -> shared SwiGLU -> shared_w2 -> se_dq_to_f32 -> pf.comm_acc_f32_hbm!
                    const bool use_hc_mme = mbr.mme.has_hc_proj_bf16 && has_mtp_hc_fn_bf16_;
                    for (uint32_t st = 0; st < n_mtp; ++st) {
                        const auto& mlw = resident_.weights.mtp.at(st).block;
                        auto plan = std::make_unique<DirectPlan>(*rt_, 0);
                        PfSobBook sb;

                        if (use_hc_mme) {
                            plan->add_mme(mbr.mme.hc_proj_bf16, mtp_x_res_hbm_.addr(), mtp_hc_ffn_fn_bf16_addr(st),
                                          Sm.hc_raw_mixes, 0, -1, 0, -1);
                        }

                        const int s_norm = sb.alloc();
                        {
                            const std::array<DirectTpcTensor, 6> t = {
                                pf_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, Rm),
                                pf_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Rm),
                                pf_t1(mlw.ffn_norm.addr, DType::BF16, Dsv41Dims::H),
                                pf_t2(Sm.x_norm, DType::BF16, Dsv41Dims::H, Rm),
                                pf_t2(pf.ffn_x_fp8_hbm.addr(), DType::F8, Dsv41Dims::H, Rm),
                                pf_t2(pf.ffn_x_scale_hbm.addr(), DType::F32, 1u, Rm),
                            };
                            const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
                                dk::dsv41::kRmsNormEps,
                                1.0f / float(Dsv41Dims::H),
                                dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed,
                            };
                            const auto sw = srfs.words();
                            sb.add(s_norm,
                                   pf_add_spec_tpc(*plan,
                                                   kernels_->get(dk::hc_pre_rmsnorm_fp8::kSpec),
                                                   dk::hc_pre_rmsnorm_fp8::kSpec,
                                                   t,
                                                   sw,
                                                   dk::hc_pre_rmsnorm_fp8::grid(Rm),
                                                   -1,
                                                   0,
                                                   s_norm));
                        }

                        plan->add_mme(mbr.mme.mtp_router, Sm.x_norm, mlw.gate_weight.addr, Sm.router_logits, 0,
                                      s_norm, sb.get(s_norm), -1);

                        const int s_se1 = sb.alloc();
                        plan->add_mme(mbr.mme.shared_w13, pf.ffn_x_fp8_hbm.addr(), mlw.w13.w.addr, Sm.se_gu_raw, 0,
                                      s_norm, sb.get(s_norm), s_se1);
                        sb.add(s_se1, mbr.mme.shared_w13.signal_count);

                        const int s_se_sw = sb.alloc();
                        {
                            const std::array<DirectTpcTensor, 5> t = {
                                pf_t2(Sm.se_gu_raw, DType::BF16, Dsv41Dims::SHARED_2I, Rm),
                                pf_t2(pf.ffn_x_scale_hbm.addr(), DType::F32, 1u, Rm),
                                pf_t1(mlw.w13.s.addr, DType::F32, Dsv41Dims::SHARED_2I),
                                pf_t2(Sm.se_hq, DType::F8, Dsv41Dims::SHARED_I, Rm),
                                pf_t2(Sm.se_hs, DType::F32, 1u, Rm),
                            };
                            const dk::swiglu_dq_fp8::Srfs srfs{dk::dsv41::kSwigluLimit, dk::swiglu_dq_fp8::kFlagUsePow2};
                            const auto sw = srfs.words();
                            sb.add(s_se_sw,
                                   pf_add_spec_tpc(*plan, kernels_->get("direct_swiglu_se576"), dk::swiglu_dq_fp8::kSpec,
                                                   t, sw, dk::swiglu_dq_fp8::grid(Rm), s_se1, sb.get(s_se1), s_se_sw));
                        }

                        const int s_se2 = sb.alloc();
                        plan->add_mme(mbr.mme.shared_w2, Sm.se_hq, mlw.w2.w.addr, Sm.se_out_raw, 0,
                                      s_se_sw, sb.get(s_se_sw), s_se2);
                        sb.add(s_se2, mbr.mme.shared_w2.signal_count);

                        const bool use_ondev_mtp5 =
                            want_ondev_route && (Rm == 5u) &&
                            (Rm * Dsv41Topology::kMtpTopK <= PrefillMacroRuntime::kDecExactM8Max);
                        const uint64_t mtk_i_a = use_ondev_mtp5 ? pf.topk_idx_hbm.addr() : dec_topk_idx_va;
                        const uint64_t mtk_w_a = use_ondev_mtp5 ? pf.topk_w_hbm.addr() : dec_topk_w_va;
                        {
                            const std::array<DirectTpcTensor, 7> t = {
                                pf_t2(Sm.router_logits, DType::F32, Dsv41Topology::kMtpRoutedExperts, Rm),
                                pf_t1(mlw.gate_bias.addr, DType::F32, Dsv41Topology::kMtpRoutedExperts),
                                pf_t2(mtk_i_a, DType::I32, Dsv41Topology::kMtpTopK, Rm),
                                pf_t2(mtk_w_a, DType::F32, Dsv41Topology::kMtpTopK, Rm),
                                pf_t1(mtk_i_a, DType::I32, 1u),
                                pf_t1(mtk_i_a, DType::I32, 1u),
                                pf_t1(mtk_w_a, DType::F32, 1u),
                            };
                            const dk::moe_route_topk::Srfs s0{1.0f / dk::dsv41::kGateTemp, dk::dsv41::kRouteScale,
                                                              static_cast<uint32_t>(mlw.fp4.start_idx),
                                                              mlw.fp4.n_experts, 1u, 1u,
                                                              dk::moe_route_topk::kFlagNormTopkProb};
                            const auto sw0 = s0.words();
                            const uint32_t sig_mtk = pf_add_spec_tpc(
                                *plan, route_isa, dk::moe_route_topk::kSpec,
                                t, sw0, dk::moe_route_topk::grid_parallel_topk(Rm),
                                -1, 0u, use_ondev_mtp5 ? s_se2 : -1);
                            if (use_ondev_mtp5) sb.add(s_se2, sig_mtk);
                        }

                        if (use_ondev_mtp5) {
                            const std::array<DirectTpcTensor, 6> t_rmw = {
                                pf_t2(pf.topk_idx_hbm.addr(), DType::I32, Dsv41Topology::kMtpTopK, Rm),
                                pf_t2(pf.topk_w_hbm.addr(), DType::F32, Dsv41Topology::kMtpTopK, Rm),
                                pf_t2(mtp_kv_slots_hbm_.addr(), DType::I32, 2u, Rm),
                                pf_t2(pre_slab_a + kSlabOffM8Meta, DType::I32, 9u, 31u),
                                pf_t2(pre_slab_a + kSlabOffM8W, DType::F32, 8u, 31u),
                                pf_t1(dec_count_pcie_va, DType::I32, 1u),
                            };
                            const std::array<uint32_t, 5> srfs_rmw = {
                                static_cast<uint32_t>(mlw.fp4.start_idx),
                                mlw.fp4.n_experts,
                                8u,
                                PrefillMacroRuntime::kDecExactM8Max,
                                1u /*check_valid via mtp_kv_slots*/,
                            };
                            plan->add_tpc(rmw_route_isa, t_rmw, srfs_rmw, 1u, 1u, s_se2, sb.get(s_se2), -1, 0xf, {}, {}, 0);
                            pf.dec_ondev_mtp5 = true;
                        }

                        {
                            const std::array<DirectTpcTensor, 8> t = {
                                pf_t2(Sm.se_out_raw, DType::BF16, Dsv41Dims::H, Rm),
                                pf_t2(Sm.se_hs, DType::F32, 1u, Rm),
                                pf_t1(mlw.w2.s_interleaved.addr, DType::F32, Dsv41Dims::H),
                                pf_t2(pf.comm_acc_f32_hbm.addr(), DType::F32, Dsv41Dims::H, Rm),
                                pf_t2(Sm.se_out_raw, DType::BF16, Dsv41Dims::H, Rm),
                                pf_t2(Sm.se_out_raw, DType::BF16, Dsv41Dims::H, Rm),
                                pf_t2(Sm.se_out_raw, DType::BF16, Dsv41Dims::H, Rm),
                                pf_t2(Sm.se_out_raw, DType::BF16, Dsv41Dims::H, Rm),
                            };
                            const uint32_t se_parts = (Rm <= 6u) ? 4u : 1u;
                            const std::array<uint32_t, 2> srfs = {4u | (se_parts << 8u) /*mode=se_dq_to_f32*/, dk::f32_bits(0.0f)};
                            plan->add_tpc(pfm_isa, t, srfs, Rm * se_parts, active_tpc_pf(Rm * se_parts),
                                          use_ondev_mtp5 ? -1 : s_se2, use_ondev_mtp5 ? 0u : sb.get(s_se2), -1, 0xf, {}, {}, 0);
                        }

                        {
                            const std::array<DirectTpcTensor, 8> t = {
                                pf_t3(mtp_x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, Rm),
                                pf_t2(mlw.hc_ffn_fn.addr, DType::F32, 4u * Dsv41Dims::H, 24u),
                                pf_t2(use_hc_mme ? Sm.hc_raw_mixes : mtp_pre_mix_hbm_.addr(), DType::F32, 24u, Rm),
                                pf_t1(mlw.hc_ffn_scale.addr, DType::F32, 3u),
                                pf_t1(mlw.hc_ffn_base.addr, DType::F32, 24u),
                                pf_t2(mtp_pre_mix_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Rm),
                                pf_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Rm),
                                pf_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, Rm),
                            };
                            dk::hc_sinkhorn::Srfs srfs{};
                            if (use_hc_mme) srfs.flags = dk::hc_sinkhorn::kFlagUsePrecompMixes;
                            const auto sw = srfs.words();
                            pf_add_spec_tpc(*plan,
                                            kernels_->get(dk::hc_sinkhorn::kSpec),
                                            dk::hc_sinkhorn::kSpec,
                                            t,
                                            sw,
                                            dk::hc_sinkhorn::grid(Rm),
                                            -1,
                                            0u,
                                            -1);
                        }

                        plan->prepare();
                        mbr.ffn_prep_rmw[st] = std::move(plan);
                        mbr.ffn[st].reset();  // Free superseded multi-slot MTP RGEMV FFN plan!
                    }
                    ++upgraded_mtp;
                }
            }
        }
        (void)upgraded_mtp;

        const uint64_t sram_base = rt_->sram_base();
        const uint64_t cap_sram = std::min(rt_->sram_size(), Dsv41Dims::GAUDI2_SRAM_BYTES);
        const uint64_t usable_base = sram_base + Dsv41Dims::SRAM_RESERVED_BOTTOM;
        const uint64_t limit = sram_base + cap_sram;
        constexpr uint32_t kDecCapMax = 32u;
        constexpr uint32_t kM = PrefillMacroSramLayout::kMaxMacro;  // pf.ffn_x_fp8_hbm / comm_acc_f32_hbm dim1
        SramBumpAllocator dm(usable_base, limit, "dec_rmw_moe");
        // RMW-2Op: 4-Slot SRAM (rmw_slot[0..1] = contiguous w13 gate+up, rmw_slot[2..3] = double-buffered w2 -> 45.00 + 1.64 = 46.70 MiB!)
        uint64_t rmw_slot[4] = {
            dm.alloc("rmw0", PrefillMacroSramLayout::kRmwSlotBytes),
            dm.alloc("rmw1", PrefillMacroSramLayout::kRmwSlotBytes),
            dm.alloc("rmw2", PrefillMacroSramLayout::kRmwSlotBytes),
            dm.alloc("rmw3", PrefillMacroSramLayout::kRmwSlotBytes),
        };
        if (rmw_slot[1] != rmw_slot[0] + uint64_t(I) * uint64_t(H)) {
            throw std::runtime_error("dsv41_decode_rmw: rmw_slot[0..1] must be contiguous for moe_w13_full!");
        }
        uint64_t x_tile[2] = {
            dm.alloc("x0", uint64_t(kDecCapMax) * H * 1ull),
            dm.alloc("x1", uint64_t(kDecCapMax) * H * 1ull),
        };
        uint64_t xs_tile[2] = {
            dm.alloc("xs0", uint64_t(kDecCapMax) * 4ull),
            dm.alloc("xs1", uint64_t(kDecCapMax) * 4ull),
        };
        uint64_t hq_tile[2] = {
            dm.alloc("hq0", uint64_t(kDecCapMax) * I * 1ull),
            dm.alloc("hq1", uint64_t(kDecCapMax) * I * 1ull),
        };
        uint64_t hs_tile[2] = {
            dm.alloc("hs0", uint64_t(kDecCapMax) * 4ull),
            dm.alloc("hs1", uint64_t(kDecCapMax) * 4ull),
        };
        const uint64_t gu_full_bytes = align_up_pf(uint64_t(kDecCapMax) * (2ull * I) * 2ull, Dsv41Dims::SRAM_ALIGN);
        const uint64_t out_tile_bytes = align_up_pf(uint64_t(kDecCapMax) * H * 2ull, Dsv41Dims::SRAM_ALIGN);
        uint64_t gu_raw[2] = {dm.alloc("gu0", gu_full_bytes), dm.alloc("gu1", gu_full_bytes)};
        uint64_t out_raw[2] = {dm.alloc("out0", out_tile_bytes), dm.alloc("out1", out_tile_bytes)};
        assert_no_overlap(dm.regions(), usable_base, cap_sram - Dsv41Dims::SRAM_RESERVED_BOTTOM, "DecRmwMoeSram");

        const uint64_t isa_2op = kernels_->get("direct_fp4_rmw_2op_g1p");

        // RMW-2Op: Strict 1-wait-per-engine-per-expert 2-MME + 2-TPC Single-ISA 4-Slot Chain (28.58 us/expert on silicon!):
        //   - TPC waits: s_w13[0] < s_w13[1] < ... < s_w13[K-1] < s_last_w2 (exact MME FIFO order!)
        //   - MME waits: s_k1_0 < s_both[0] < s_both[1] < ... < s_both[K-1] (exact TPC FIFO order!)
        //   - ZERO I-cache switches, ZERO small_vlm transitions, 2x smaller ECBs!
        const bool want_host_ecb = pf_env_flag_default_true("EP4_DIRECT_DECODE_HOST_ECB");
        auto build_dec_moe_k = [&](uint32_t cap, uint32_t total_slots, uint32_t s0, uint32_t k_exp,
                                   const MmeTemplate& w13_full_t, const MmeTemplate& w2_t,
                                   uint64_t meta_a, uint64_t wt_a,
                                   bool use_host_ecb = false,
                                   uint32_t fin_rows = 0u, uint64_t fin_dst_a = 0ull,
                                   uint32_t fixed_layer = 0u, bool keep_tags = true) -> std::unique_ptr<DirectPlan> {
            const auto& lwf = resident_.weights.layers.at(fixed_layer);
            const uint64_t rs13_int_f = pf.fp4_rs13_int_addr(fixed_layer);
            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;

            auto add_k1 = [&](int sw_slot, int sw_b, int g_slot, int g_b, int ws, int ss, uint32_t k1_mode = 1u) {
                const std::array<DirectTpcTensor, 15> t = {
                    pf_t3(lwf.fp4.pk13.addr, DType::U8, H / 2u, I, E2),
                    pf_t4(lwf.fp4.st13.addr, DType::U8, lwf.fp4.s13_width, lwf.fp4.s13_splits, I / 32u, E2),
                    pf_t2(lwf.fp4.rs13.addr, DType::F32, I, E2),
                    pf_t2(rs13_int_f, DType::F32, 2u * I, E),
                    pf_t1(fp4_lut_hbm_.addr(), DType::I32, 256u),
                    pf_t3(rmw_slot[0], DType::F8, H, 2u * I, 1u),
                    pf_t2(meta_a, DType::I32, cap + 1u, total_slots),
                    pf_t2(pf.ffn_x_fp8_hbm.addr(), DType::F8, H, kM),
                    pf_t2(pf.ffn_x_scale_hbm.addr(), DType::F32, 1u, kM),
                    pf_t2(x_tile[g_b], DType::F8, H, cap),
                    pf_t2(xs_tile[g_b], DType::F32, 1u, cap),
                    pf_t2(gu_raw[sw_b], DType::BF16, 2u * I, cap),
                    pf_t2(xs_tile[sw_b], DType::F32, 1u, cap),
                    pf_t2(hq_tile[sw_b], DType::F8, I, cap),
                    pf_t2(hs_tile[sw_b], DType::F32, 1u, cap),
                };
                const std::array<int, 15> tags = keep_tags
                    ? std::array<int, 15>{PTAG_FP4_PK13, PTAG_FP4_ST13, PTAG_FP4_RS13, PTAG_FP4_RS13_INT, -1, -1, -1,
                                          -1, -1, -1, -1, -1, -1, -1, -1}
                    : std::array<int, 15>{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                const std::array<uint32_t, 4> srfs = {
                    (cap << 8) | k1_mode, static_cast<uint32_t>(sw_slot), static_cast<uint32_t>(g_slot),
                    dk::f32_bits(dk::dsv41::kSwigluLimit),
                };
                p->add_tpc(isa_2op, t, srfs, 24u, 24u, ws, (ws >= 0) ? sb.get(ws) : 0u, ss, 0xf, tags, {}, 1);
                if (ss >= 0) sb.add(ss, 24u);
            };
            auto add_k2 = [&](int sc_slot, int sc_b, int e2_slot, int e2_b, int ws, int ss,
                              uint32_t fr = 0u, uint64_t fdst = 0ull) {
                const std::array<DirectTpcTensor, 15> t = {
                    pf_t3(lwf.fp4.pk2.addr, DType::U8, I / 2u, H, E),
                    pf_t4(lwf.fp4.st2.addr, DType::U8, lwf.fp4.s2_width, lwf.fp4.s2_splits, H / 32u, E),
                    pf_t2(lwf.fp4.rs2.addr, DType::F32, H, E),
                    pf_t2(lwf.fp4.rs2.addr, DType::F32, H, E),
                    pf_t1(fp4_lut_hbm_.addr(), DType::I32, 256u),
                    pf_t3(rmw_slot[2 + e2_b], DType::F8, I, H, 1u),
                    pf_t2(meta_a, DType::I32, cap + 1u, total_slots),
                    pf_t2(out_raw[sc_b], DType::BF16, H, cap),
                    pf_t2(hs_tile[sc_b], DType::F32, 1u, cap),
                    pf_t2(pf.comm_acc_f32_hbm.addr(), DType::F32, H, kM),
                    pf_t2(wt_a, DType::F32, cap, total_slots),
                    (fr > 0u) ? pf_t2(fdst, DType::BF16, H, fr) : pf_t2(gu_raw[0], DType::BF16, 2u * I, cap),
                    pf_t2(xs_tile[0], DType::F32, 1u, cap),
                    pf_t2(hq_tile[0], DType::F8, I, cap),
                    pf_t2(hs_tile[0], DType::F32, 1u, cap),
                };
                const std::array<int, 15> tags = keep_tags
                    ? std::array<int, 15>{PTAG_FP4_PK2, PTAG_FP4_ST2, PTAG_FP4_RS2, PTAG_FP4_RS2, -1, -1, -1,
                                          -1, -1, -1, -1, -1, -1, -1, -1}
                    : std::array<int, 15>{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                const std::array<uint32_t, 4> srfs = {
                    (fr << 24) | (cap << 8) | 0u, static_cast<uint32_t>(sc_slot), static_cast<uint32_t>(e2_slot),
                    dk::f32_bits(dk::dsv41::kSwigluLimit),
                };
                p->add_tpc(isa_2op, t, srfs, 24u, 24u, ws, (ws >= 0) ? sb.get(ws) : 0u, ss, 0xf, tags, {}, 1);
                if (ss >= 0) sb.add(ss, 24u);
            };

            const bool use_3op_2mme =
                pf_env_flag_default_true("EP4_DIRECT_RMW_3OP") && (k_exp <= 22u) &&
                (3u * k_exp + 2u < rt_->sob_count());
            std::vector<int> s_both(k_exp, -1);
            std::vector<int> s_e13(k_exp, -1);
            std::vector<int> s_w13(k_exp, -1);
            for (uint32_t k = 0; k < k_exp; ++k) {
                s_both[k] = sb.alloc();
                if (use_3op_2mme && k + 1u < k_exp) s_e13[k] = sb.alloc();
                s_w13[k] = sb.alloc();
            }
            const int s_k1_0 = sb.alloc();
            const int s_last_w2 = sb.alloc();

            // Prologue: g(0)+e13(0) -> MME w13(0) || e2(0) -> both join s_w13[0]
            add_k1(-1, 0, static_cast<int>(s0), 0, -1, s_k1_0);
            p->add_mme(w13_full_t, x_tile[0], rmw_slot[0], gu_raw[0], 0, s_k1_0, sb.get(s_k1_0), s_w13[0]);
            sb.add(s_w13[0], w13_full_t.signal_count);
            add_k2(-1, 0, static_cast<int>(s0), 0, -1, s_w13[0]);

            for (uint32_t k = 0; k < k_exp; ++k) {
                const int b = static_cast<int>(k & 1u);
                const int bn = b ^ 1;
                const bool hn = (k + 1u < k_exp);

                if (use_3op_2mme && hn) {
                    // 3-OP Overlapped Schedule (same Single-ISA, 0 I-cache switch!):
                    //   TPC K1a(mode=3: sw[k] on TPC0..7 || gather[k+1] on idle TPC8..23!) waits s_w13[k] -> fires s_both[k]!
                    //   MME w2(k) waits s_both[k] -> overlaps 100% with balanced 24-TPC K1b(mode=5: pure e13[k+1])!
                    //   TPC K1b(e13[k+1]) fires s_e13[k] -> MME w13(k+1) overlaps TPC K2(sc[k-1]+e2[k+1])!
                    add_k1(static_cast<int>(s0 + k), b, static_cast<int>(s0 + k + 1u), bn, s_w13[k], s_both[k], 3u);
                    p->add_mme(w2_t, hq_tile[b], rmw_slot[2 + b], out_raw[b], 0, s_both[k], sb.get(s_both[k]), -1);
                    add_k1(-1, 0, static_cast<int>(s0 + k + 1u), bn, -1, s_e13[k], 5u);
                    p->add_mme(w13_full_t, x_tile[bn], rmw_slot[0], gu_raw[bn], 0, s_e13[k], sb.get(s_e13[k]), s_w13[k + 1u]);
                    sb.add(s_w13[k + 1u], w13_full_t.signal_count);
                    add_k2((k >= 1u) ? static_cast<int>(s0 + k - 1u) : -1, bn, static_cast<int>(s0 + k + 1u), bn, -1, s_w13[k + 1u]);
                } else {
                    // Last expert (hn == false) OR legacy 2-op (EP4_DIRECT_RMW_3OP=0):
                    add_k1(static_cast<int>(s0 + k), b, hn ? static_cast<int>(s0 + k + 1u) : -1, bn, s_w13[k], s_both[k]);
                    const int w2_sig = hn ? -1 : s_last_w2;
                    p->add_mme(w2_t, hq_tile[b], rmw_slot[2 + b], out_raw[b], 0, s_both[k], sb.get(s_both[k]), w2_sig);
                    if (w2_sig >= 0) sb.add(w2_sig, w2_t.signal_count);
                    if (hn) {
                        p->add_mme(w13_full_t, x_tile[bn], rmw_slot[0], gu_raw[bn], 0, s_both[k], sb.get(s_both[k]), s_w13[k + 1u]);
                        sb.add(s_w13[k + 1u], w13_full_t.signal_count);
                        add_k2((k >= 1u) ? static_cast<int>(s0 + k - 1u) : -1, bn, static_cast<int>(s0 + k + 1u), bn, -1, s_w13[k + 1u]);
                    }
                }
            }
            // Epilogue: sc(K-2) signals s_last_w2 (zero comm_acc_f32 race with sc(K-1)!), then sc(K-1) waits s_last_w2!
            if (k_exp >= 2u) {
                add_k2(static_cast<int>(s0 + k_exp - 2u), static_cast<int>((k_exp - 2u) & 1u), -1, 0, -1, s_last_w2);
            }
            add_k2(static_cast<int>(s0 + k_exp - 1u), static_cast<int>((k_exp - 1u) & 1u), -1, 0,
                   s_last_w2, -1, fin_rows, fin_dst_a);

            if (use_host_ecb) p->set_host_code(true);
            p->prepare();
            return p;
        };

        if (!pf.has_moe_cap8) {
            throw std::runtime_error("dsv41_decode_rmw: missing moe_w13_full_cap{8,32} / moe_w2_cap8 descriptors!");
        }
        static constexpr std::array<uint32_t, 5> kM8BinSizes = {16u, 8u, 4u, 2u, 1u};
        static constexpr std::array<uint32_t, 5> kM8BinOffs  = {0u, 16u, 24u, 28u, 30u};
        static constexpr std::array<uint32_t, 3> kM32BinSizes = {4u, 2u, 1u};
        static constexpr std::array<uint32_t, 3> kM32BinOffs  = {0u, 4u, 6u};
        constexpr uint32_t kM8Cap = 8u, kM8Slots = 31u, kM8Plans = 5u;
        constexpr uint32_t kM32Cap = 32u, kM32Slots = 7u, kM32Plans = 3u;
        constexpr uint32_t kDecRgMaxSlots = 384u;
        constexpr uint32_t kDecRgMaxRows = 96u;
        // Ultra-compact packed control slab (already allocated at pre_slab_a before ffn_prep_rmw!)
        pf.dec_moe_64.cap = kDecRgMaxSlots;
        auto& pool8 = pf.dec_moe_8;
        pool8.cap = kM8Cap;
        pool8.n_quad = kM8Plans;
        pool8.total_slots = kM8Slots;

        auto& pool = pf.dec_moe_32;
        pool.cap = kM32Cap;
        pool.n_quad = kM32Plans;
        pool.n_single = 2u;  // single_plans[0..1] = optional double-buffered plan_dec_rgemv[bank]
        pool.total_slots = kM32Slots;
        const uint64_t slab_a = pre_slab_a;

        const uint64_t rg_y13_sram = rmw_slot[0];
        const uint64_t rg_hq_sram = rmw_slot[1];
        const uint64_t rg_hs_sram = align_up_pf(rg_hq_sram + uint64_t(I) * kDecRgMaxSlots, Dsv41Dims::SRAM_ALIGN);
        const uint64_t rg_x_sram = align_up_pf(rg_hs_sram + uint64_t(kDecRgMaxSlots) * 4ull, Dsv41Dims::SRAM_ALIGN);
        const uint64_t rg_y2_sram = rmw_slot[2];
        const uint64_t rg_isa = kernels_->get(dk::fp4_rgemv::kSpec);
        const uint64_t aux_isa = kernels_->get("direct_dec_rgemv_aux");

        auto build_dec_rgemv_plan = [&](bool use_host_ecb) -> std::unique_ptr<DirectPlan> {
            auto p = std::make_unique<DirectPlan>(*rt_, 0);
            PfSobBook sb;
            const uint64_t p1_a = slab_a + kSlabOffRgP1;
            const uint64_t p2_a = slab_a + kSlabOffRgP2;
            const uint64_t sw_a = slab_a + kSlabOffRgSw;

            const int s_xcp = sb.alloc();
            {
                const std::array<DirectTpcTensor, 7> t = {
                    pf_t2(pf.ffn_x_fp8_hbm.addr(), DType::BF16, H / 2u, kDecRgMaxRows),
                    pf_t2(rg_x_sram, DType::BF16, H / 2u, kDecRgMaxRows),
                    pf_t1(p1_a, DType::I32, 1u),
                    pf_t1(p1_a, DType::I32, 1u),
                    pf_t1(p1_a, DType::I32, 1u),
                    pf_t1(p1_a, DType::I32, 1u),
                    pf_t1(p1_a, DType::I32, 1u),
                };
                const std::array<uint32_t, 2> srfs = {6u /*mode=copy_bf16*/, 0u};
                p->add_tpc(aux_isa, t, srfs, kDecRgMaxRows, active_tpc_pf(kDecRgMaxRows), -1, 0u, s_xcp, 0xf, {}, {}, 0);
                sb.add(s_xcp, active_tpc_pf(kDecRgMaxRows));
            }
            const int s_rg1 = sb.alloc();
            {
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t3(lw0.fp4.pk13.addr, DType::U8, H / 2u, 2u * I, E),
                    pf_t4(lw0.fp4.st13.addr, DType::U8, lw0.fp4.s13_width, lw0.fp4.s13_splits, (2u * I) / 32u, E),
                    pf_t2(lw0.fp4.rs13.addr, DType::F32, 2u * I, E),
                    pf_t1(fp4_lut_hbm_.addr(), DType::I32, 256u),
                    pf_t2(rg_x_sram, DType::F8, H, kDecRgMaxRows),
                    pf_t1(p1_a, DType::I32, 1u + 2u * kDecRgMaxSlots),
                    pf_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
                    pf_t2(rg_y13_sram, DType::F32, 2u * I, kDecRgMaxSlots),
                };
                const std::array<int, 8> tags = {PTAG_FP4_PK13, PTAG_FP4_ST13, PTAG_FP4_RS13, -1, -1, -1, -1, -1};
                const dk::fp4_rgemv::Srfs srfs{H, 2u * I, 0u};
                const auto sw = srfs.words();
                sb.add(s_rg1, pf_add_spec_tpc(*p, rg_isa, dk::fp4_rgemv::kSpec, t, sw,
                                              dk::fp4_rgemv::grid(2u * I), s_xcp, sb.get(s_xcp), s_rg1, tags));
            }
            const int s_sw = sb.alloc();
            {
                const std::array<DirectTpcTensor, 7> t = {
                    pf_t2(rg_y13_sram, DType::F32, 2u * I, kDecRgMaxSlots),
                    pf_t2(pf.ffn_x_scale_hbm.addr(), DType::F32, 1u, kM),
                    pf_t2(lw0.fp4.rs13.addr, DType::F32, 2u * I, E),
                    pf_t1(p1_a, DType::I32, 1u + 2u * kDecRgMaxSlots),
                    pf_t2(rg_hq_sram, DType::F8, I, kDecRgMaxSlots),
                    pf_t2(rg_hs_sram, DType::F32, 1u, kDecRgMaxSlots),
                    pf_t1(p1_a, DType::I32, 1u),
                };
                const std::array<int, 7> tags = {-1, -1, PTAG_FP4_RS13, -1, -1, -1, -1};
                const std::array<uint32_t, 2> srfs = {10u /*mode=strided_fp4_swiglu_quant*/,
                                                      dk::f32_bits(dk::dsv41::kSwigluLimit)};
                p->add_tpc(aux_isa, t, srfs, 24u, 24u, s_rg1, sb.get(s_rg1), s_sw, 0xf, tags, {}, 0);
                sb.add(s_sw, 24u);
            }
            const int s_rg2 = sb.alloc();
            {
                const std::array<DirectTpcTensor, 8> t = {
                    pf_t3(lw0.fp4.pk2.addr, DType::U8, I / 2u, H, E),
                    pf_t4(lw0.fp4.st2.addr, DType::U8, lw0.fp4.s2_width, lw0.fp4.s2_splits, H / 32u, E),
                    pf_t2(lw0.fp4.rs2.addr, DType::F32, H, E),
                    pf_t1(fp4_lut_hbm_.addr(), DType::I32, 256u),
                    pf_t2(rg_hq_sram, DType::F8, I, kDecRgMaxSlots),
                    pf_t1(p2_a, DType::I32, 1u + 2u * kDecRgMaxSlots),
                    pf_t1(dummy_hot_map_hbm_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
                    pf_t2(rg_y2_sram, DType::F32, H, kDecRgMaxSlots),
                };
                const std::array<int, 8> tags = {PTAG_FP4_PK2, PTAG_FP4_ST2, PTAG_FP4_RS2, -1, -1, -1, -1, -1};
                const dk::fp4_rgemv::Srfs srfs{I, H, 0u};
                const auto sw = srfs.words();
                sb.add(s_rg2, pf_add_spec_tpc(*p, rg_isa, dk::fp4_rgemv::kSpec, t, sw,
                                              dk::fp4_rgemv::grid(H), s_sw, sb.get(s_sw), s_rg2, tags));
            }
            {
                const std::array<DirectTpcTensor, 7> t = {
                    pf_t2(rg_y2_sram, DType::F32, H, kDecRgMaxSlots),
                    pf_t2(rg_hs_sram, DType::F32, 1u, kDecRgMaxSlots),
                    pf_t2(lw0.fp4.rs2.addr, DType::F32, H, E),
                    pf_t1(p1_a, DType::I32, 1u + 2u * kDecRgMaxSlots),
                    pf_t1(sw_a, DType::F32, kDecRgMaxSlots),
                    pf_t2(pf.comm_acc_f32_hbm.addr(), DType::F32, H, kM),
                    pf_t1(p1_a, DType::I32, 1u),
                };
                const std::array<int, 7> tags = {-1, -1, PTAG_FP4_RS2, -1, -1, -1, -1};
                const std::array<uint32_t, 2> srfs = {9u /*mode=rgemv_scatter_add_f32*/, 0u};
                const uint32_t n_tiles = H / 128u;
                p->add_tpc(aux_isa, t, srfs, n_tiles, active_tpc_pf(n_tiles), s_rg2, sb.get(s_rg2), -1, 0xf, tags, {}, 0);
            }
            if (use_host_ecb) p->set_host_code(true);
            p->prepare();
            return p;
        };

        // Compile Host-ECB zero-DMA plans first (1 bank + exact K=1..16 cap8); fall back to 2-bank async DMA if unavailable!
        const bool use_3op_rmw = pf_env_flag_default_true("EP4_DIRECT_RMW_3OP");
        bool all_host_ecb = want_host_ecb;
        if (want_host_ecb) {
            pool8.quad_plans.resize(kM8Plans);
            pool.quad_plans.resize(kM32Plans);
            pool.single_plans.resize(1u);
            for (uint32_t k = 1u; k <= PrefillMacroRuntime::kDecExactM8Max; ++k) {
                auto pl = build_dec_moe_k(kM8Cap, kM8Slots, 0u, k, pf.moe_w13_full_8, pf.moe_w2_8,
                                          slab_a + kSlabOffM8Meta, slab_a + kSlabOffM8W, true);
                if (!pl->is_host_code()) all_host_ecb = false;
                pf.dec_exact_m8_plans[k - 1u] = std::move(pl);
                auto pl6 = build_dec_moe_k(kM8Cap, kM8Slots, 0u, k, pf.moe_w13_full_8, pf.moe_w2_8,
                                           slab_a + kSlabOffM8Meta, slab_a + kSlabOffM8W, true, 6u, comm_send_addr(6u));
                if (!pl6->is_host_code()) all_host_ecb = false;
                pf.dec_exact_m8_r6_plans[k - 1u] = std::move(pl6);

                auto pl5 = build_dec_moe_k(kM8Cap, kM8Slots, 0u, k, pf.moe_w13_full_8, pf.moe_w2_8,
                                           slab_a + kSlabOffM8Meta, slab_a + kSlabOffM8W, true, 5u, comm_send_addr(5u));
                if (!pl5->is_host_code()) all_host_ecb = false;
                pf.dec_exact_m8_mtp5_plans[k - 1u] = std::move(pl5);
            }
            for (uint32_t i = 0u; i < kM8Plans; ++i) {
                const uint32_t s0 = kM8BinOffs[i];
                auto pl = build_dec_moe_k(kM8Cap, kM8Slots, s0, kM8BinSizes[i], pf.moe_w13_full_8, pf.moe_w2_8,
                                          slab_a + kSlabOffM8Meta, slab_a + kSlabOffM8W, true);
                if (!pl->is_host_code()) all_host_ecb = false;
                pool8.quad_plans[i] = std::move(pl);
            }
            for (uint32_t i = 0u; i < kM32Plans; ++i) {
                const uint32_t s0 = kM32BinOffs[i];
                auto pl = build_dec_moe_k(kM32Cap, kM32Slots, s0, kM32BinSizes[i], pf.moe_w13_full_32, pf.moe_w2_32,
                                          slab_a + kSlabOffM32Meta, slab_a + kSlabOffM32W, true);
                if (!pl->is_host_code()) all_host_ecb = false;
                pool.quad_plans[i] = std::move(pl);
            }
            auto rg_pl = build_dec_rgemv_plan(true);
            if (!rg_pl->is_host_code()) all_host_ecb = false;
            pool.single_plans[0] = std::move(rg_pl);
            if (!all_host_ecb) {
                pf.dec_exact_m8_plans = {};
                pf.dec_exact_m8_r6_plans = {};
                pf.dec_exact_m8_mtp5_plans = {};
                pool8.quad_plans.clear();
                pool.quad_plans.clear();
                pool.single_plans.clear();
            }
        }
        pf.dec_host_ecb = all_host_ecb;
        pf.dec_rmw_3op = all_host_ecb && use_3op_rmw;

        if (!pf.dec_host_ecb) {
            auto pw = std::make_unique<PrefillMacroRuntime::DecodeRmwPatchWorker>();
            pool8.quad_plans.resize(2u * kM8Plans);
            pool.quad_plans.resize(2u * kM32Plans);
            pool.single_plans.resize(2u);
            for (uint32_t bank = 0u; bank < 2u; ++bank) {
                // [0..4]: cap=8 {16, 8, 4, 2, 1}
                for (uint32_t i = 0u; i < kM8Plans; ++i) {
                    const uint32_t s0 = kM8BinOffs[i];
                    auto pl = build_dec_moe_k(kM8Cap, kM8Slots, s0, kM8BinSizes[i], pf.moe_w13_full_8, pf.moe_w2_8,
                                              slab_a + kSlabOffM8Meta, slab_a + kSlabOffM8W, false);
                    pl->pin_shadow();
                    pw->all_plans.push_back(pl.get());
                    pool8.quad_plans[bank * kM8Plans + i] = std::move(pl);
                }
                // [5..7]: cap=32 {4, 2, 1}
                for (uint32_t i = 0u; i < kM32Plans; ++i) {
                    const uint32_t s0 = kM32BinOffs[i];
                    auto pl = build_dec_moe_k(kM32Cap, kM32Slots, s0, kM32BinSizes[i], pf.moe_w13_full_32, pf.moe_w2_32,
                                              slab_a + kSlabOffM32Meta, slab_a + kSlabOffM32W, false);
                    pl->pin_shadow();
                    pw->all_plans.push_back(pl.get());
                    pool.quad_plans[bank * kM32Plans + i] = std::move(pl);
                }
                // [8]: optional rg_plan
                auto rg_pl = build_dec_rgemv_plan(false);
                rg_pl->pin_shadow();
                pw->all_plans.push_back(rg_pl.get());
                pool.single_plans[bank] = std::move(rg_pl);
            }
            rt_->reserve_async_patch_stage(24u << 20);

            auto* wptr = pw.get();
            pw->thr = std::thread([this, wptr]() {
                const size_t bank_n = wptr->all_plans.size() / 2u;  // 9 plans/bank: [0..4]=m8, [5..7]=m32, [8]=rg
                while (true) {
                    uint32_t raw_li = 0u;
                    {
                        std::unique_lock<std::mutex> lk(wptr->mu);
                        wptr->cv.wait(lk, [&]() { return wptr->stop || wptr->pending; });
                        if (wptr->stop) return;
                        wptr->pending = false;
                        raw_li = wptr->req_layer;
                    }
                    const uint32_t pmode = raw_li >> 28;
                    const bool is_mtp = ((raw_li >> 27) & 1u) != 0u;
                    const uint32_t li = raw_li & 0x07ffffffu;
                    const auto& fp4w = is_mtp ? resident_.weights.mtp.at(li).block.fp4 : resident_.weights.layers.at(li).fp4;
                    const uint64_t rs13_int_a = is_mtp ? prefill_rt_->mtp_fp4_rs13_int_addr(li) : prefill_rt_->fp4_rs13_int_addr(li);
                    const size_t b0 = (li & 1u) ? bank_n : 0u;
                    // pmode: 1 (R<=8, k_cut=0) -> m8 {8,4,2,1} [1..5); 0/2 -> m8+m32 [0..8); 3 -> [0..9)
                    size_t p_beg = 0u, p_end = bank_n;
                    if (pmode == 1u) { p_beg = 1u; p_end = 5u; }
                    else if (pmode == 0u || pmode == 2u) { p_beg = 0u; p_end = 8u; }
                    std::span<DirectPlan* const> bank_plans(wptr->all_plans.data() + b0 + p_beg, p_end - p_beg);
                    for (DirectPlan* pl : bank_plans) {
                        pl->patch_addr(PTAG_FP4_PK13, fp4w.pk13.addr);
                        pl->patch_addr(PTAG_FP4_ST13, fp4w.st13.addr);
                        pl->patch_addr(PTAG_FP4_RS13, fp4w.rs13.addr);
                        pl->patch_addr(PTAG_FP4_RS13_INT, rs13_int_a);
                        pl->patch_addr(PTAG_FP4_PK2, fp4w.pk2.addr);
                        pl->patch_addr(PTAG_FP4_ST2, fp4w.st2.addr);
                        pl->patch_addr(PTAG_FP4_RS2, fp4w.rs2.addr);
                    }
                    rt_->stage_patches_async(bank_plans);
                    {
                        std::lock_guard<std::mutex> lk(wptr->mu);
                        wptr->done = true;
                    }
                    wptr->cv.notify_one();
                }
            });
            pf.dec_patch_worker = std::move(pw);
        }
        pf.has_dec_rmw_quads = true;
    }

    if (rank_ == 0 && upgraded > 0u) {
        std::printf("[dsv41_decode_rmw] Upgraded %u decode buckets (R >= %u) to %s 4-Slot RMW-SRAM MoE (host_ecb=%d pcie_meta=%d ondev_r6=%d ondev_mtp5=%d exact_k=1..%u)\n",
                    upgraded, min_r, pf.dec_rmw_3op ? "3-OP" : "2-OP", pf.dec_host_ecb ? 1 : 0, (pf.dec_pcie_va != 0ull) ? 1 : 0,
                    pf.dec_ondev_r6 ? 1 : 0, pf.dec_ondev_mtp5 ? 1 : 0,
                    pf.dec_host_ecb ? PrefillMacroRuntime::kDecExactM8Max : 0u);
        std::fflush(stdout);
    }
}

void Dsv41FullEngine::kick_decode_rmw_patch_async(uint32_t li) {
    if (!prefill_rt_ || !prefill_rt_->has_dec_rmw_quads || prefill_rt_->dec_host_ecb || !prefill_rt_->dec_patch_worker) return;
    auto& w = *prefill_rt_->dec_patch_worker;
    {
        std::lock_guard<std::mutex> lk(w.mu);
        w.req_layer = li;
        w.pending = true;
        w.done = false;
        w.dma_submitted = false;
    }
    w.cv.notify_one();
}

void Dsv41FullEngine::submit_decode_rmw_patch_async() {
    if (!prefill_rt_ || !prefill_rt_->has_dec_rmw_quads || prefill_rt_->dec_host_ecb || !prefill_rt_->dec_patch_worker) return;
    auto& w = *prefill_rt_->dec_patch_worker;
    if (w.dma_submitted) return;
    {
        std::unique_lock<std::mutex> lk(w.mu);
        w.cv.wait(lk, [&]() { return w.done; });
    }
    rt_->submit_staged_patches_async();
    w.dma_submitted = true;
}

void Dsv41FullEngine::run_decode_rmw_moe_layer(BucketRuntime& br, uint32_t li, uint32_t n_real) {
    PrefillMacroRuntime& pf = *prefill_rt_;
    const auto& lw = resident_.weights.layers.at(li);
    const uint32_t n_layers = static_cast<uint32_t>(resident_.weights.layers.size());
    const bool has_next_layer = (li + 1u < n_layers) && (br.layers[li + 1u].ffn_prep_rmw != nullptr);

    static const bool prof_on = []() {
        const char* e = std::getenv("EP4_DIRECT_RMW_PROF");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    using Clk = std::chrono::steady_clock;
    auto ms_since = [](Clk::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clk::now() - t0).count();
    };
    struct RmwAcc {
        double prep = 0, d2h = 0, sync_p = 0, h2d = 0, gpu = 0, sub_p = 0;
        uint64_t calls = 0, rg_exps = 0, rg_slots = 0, m8_exps = 0, m32_exps = 0, waves = 0;
    };
    static thread_local RmwAcc rp;

    static const int k_cut_env = []() -> int {
        const char* e = std::getenv("EP4_DIRECT_HYBRID_KCUT");
        if (!e || !*e) return 0;  // RMW-Aux default: 0 (pure cap8+cap32 zero-transition RMW-MoE beats RGEMV at all cnt>=1!)
        return std::max(0, std::atoi(e));
    }();
    const uint32_t k_cut = static_cast<uint32_t>(k_cut_env);
    const uint32_t pmode = (k_cut > 0u) ? 3u : ((br.R <= 6u) ? 1u : ((br.R <= 24u) ? 2u : 0u));

    // 1. Run hc_post(attn) + norm->pf.ffn_x_fp8 + hc_sinkhorn + router/topk + shared->pf.comm_acc_f32
    //    For R == 6 on-device HBM-meta fast path: poison 4B PCIe count (-99), submit ffn_prep_rmw asynchronously
    //    with hardware chain_next=true, spin for count_out (lands behind shared_w2 MME!), patch Host-ECB, and
    //    chain MoE directly onto ffn_prep_rmw with ZERO intermediate GPU drain!
    const bool try_ondev_r6 =
        pf.dec_ondev_r6 && (br.R == 6u) && (k_cut == 0u) && pf.dec_host_ecb && (pf.dec_pcie_host != nullptr);
    static const bool enable_ondev_async = pf_env_flag_default_true("EP4_DIRECT_ONDEV_ASYNC");
    if (try_ondev_r6) {
        auto* v_cnt = reinterpret_cast<volatile int32_t*>(
            static_cast<uint8_t*>(pf.dec_pcie_host) + PrefillMacroRuntime::kDecPcieOffCount);
        const auto t0 = Clk::now();
        uint64_t prep_cr = 0ull;
        if (enable_ondev_async && rt_->chain_enabled()) {
            *v_cnt = -99;
            std::atomic_thread_fence(std::memory_order_release);
            prep_cr = br.layers[li].ffn_prep_rmw->submit_async(/*chain_next=*/true);
            uint32_t iters = 0u;
            while (*v_cnt == -99) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
                if ((++iters & 1023u) == 0u && ms_since(t0) > 5000.0) {
                    rt_->wait_async(prep_cr);
                    prep_cr = 0ull;
                    break;
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
        } else {
            (void)br.layers[li].ffn_prep_rmw->run();
            std::atomic_thread_fence(std::memory_order_acquire);
        }
        if (prof_on) rp.prep += ms_since(t0);

        const int32_t n_used_s = *v_cnt;
        if (n_used_s >= 0 && n_used_s <= 31) {
            const uint32_t n_used = static_cast<uint32_t>(n_used_s);
            const auto tg = Clk::now();
            const uint64_t rs13_int_a = pf.fp4_rs13_int_addr(li);
            auto patch_fp4 = [&](DirectPlan* pl) {
                pl->patch_addr(PTAG_FP4_PK13, lw.fp4.pk13.addr);
                pl->patch_addr(PTAG_FP4_ST13, lw.fp4.st13.addr);
                pl->patch_addr(PTAG_FP4_RS13, lw.fp4.rs13.addr);
                pl->patch_addr(PTAG_FP4_RS13_INT, rs13_int_a);
                pl->patch_addr(PTAG_FP4_PK2, lw.fp4.pk2.addr);
                pl->patch_addr(PTAG_FP4_ST2, lw.fp4.st2.addr);
                pl->patch_addr(PTAG_FP4_RS2, lw.fp4.rs2.addr);
            };
            if (n_used == 0u) {
                (void)br.plan_moe_finalize_rmw->run();
            } else if (n_used <= PrefillMacroRuntime::kDecExactM8Max) {
                DirectPlan* ep = pf.dec_exact_m8_r6_plans[n_used - 1u].get();
                patch_fp4(ep);
                (void)ep->run();
            } else {
                // Rare 17..31 local experts: quad_plans[0] covers [0..15], quad_plans[1..4] cover [16..30] (padded -1)
                const auto& pool8 = pf.dec_moe_8;
                std::vector<DirectPlan*> ch;
                ch.reserve(6);
                DirectPlan* p0 = pool8.quad_plans[0].get();
                patch_fp4(p0);
                ch.push_back(p0);
                static constexpr std::array<uint32_t, 4> kBinBeg = {16u, 24u, 28u, 30u};
                for (uint32_t bi = 0u; bi < 4u; ++bi) {
                    if (n_used > kBinBeg[bi]) {
                        DirectPlan* pb = pool8.quad_plans[bi + 1u].get();
                        patch_fp4(pb);
                        ch.push_back(pb);
                    }
                }
                ch.push_back(br.plan_moe_finalize_rmw.get());
                (void)rt_->run_chain(ch);
            }
            if (prep_cr != 0ull) rt_->wait_async(prep_cr);
            if (prof_on) {
                rp.gpu += ms_since(tg);
                rp.m8_exps += n_used;
                if (n_used > 0u) ++rp.waves;
                ++rp.calls;
                if (rank_ == 0 && (rp.calls % 400u) == 0u) {
                    const double s = double(rp.calls) / 40.0;
                    const double tot_e = std::max<double>(1.0, double(rp.m8_exps));
                    std::printf("  [RMW_PROF R=%u ONDEV] per-step(40L): prep=%.2f d2h=%.2f gpu=%.2f | m8=%.1f/L (%.1f us/e) waves=%.1f/L\n",
                                br.R, rp.prep / s, rp.d2h / s, rp.gpu / s,
                                double(rp.m8_exps) / double(rp.calls), (rp.gpu * 1e3) / tot_e,
                                double(rp.waves) / double(rp.calls));
                    std::fflush(stdout);
                    rp = {};
                }
            }
            return;
        }
        // Overflow fallback (< 0): drain async prep before downloading topk from HBM
        if (prep_cr != 0ull) rt_->wait_async(prep_cr);
    } else {
        const auto t0 = Clk::now();
        (void)br.layers[li].ffn_prep_rmw->run();
        if (prof_on) rp.prep += ms_since(t0);
    }

    // 2. Read real rows' Top-6 routing indices & weights (0-DMA via PCIe-mapped host RAM, or D2H fallback!)
    const auto t1 = Clk::now();
    const uint32_t rows_u = std::min<uint32_t>(n_real, br.R);
    static thread_local std::vector<int32_t> host_topk_idx;
    static thread_local std::vector<float> host_topk_w;
    const int32_t* topk_idx_ptr = nullptr;
    const float* topk_w_ptr = nullptr;
    if (pf.dec_pcie_host != nullptr && !(pf.dec_ondev_r6 && br.R == 6u)) {
        __sync_synchronize();
        topk_idx_ptr = reinterpret_cast<const int32_t*>(
            static_cast<const uint8_t*>(pf.dec_pcie_host) + PrefillMacroRuntime::kDecPcieOffTopkIdx);
        topk_w_ptr = reinterpret_cast<const float*>(
            static_cast<const uint8_t*>(pf.dec_pcie_host) + PrefillMacroRuntime::kDecPcieOffTopkW);
    } else {
        host_topk_idx.resize(size_t(rows_u) * Dsv41Dims::TOPK);
        host_topk_w.resize(size_t(rows_u) * Dsv41Dims::TOPK);
        if (rows_u > 0u) {
            const std::array<DirectRuntime::DownloadSpan, 2> r_dls = {{
                {pf.topk_idx_hbm.addr(), host_topk_idx.data(), host_topk_idx.size() * sizeof(int32_t)},
                {pf.topk_w_hbm.addr(), host_topk_w.data(), host_topk_w.size() * sizeof(float)},
            }};
            rt_->download_batch_sync(r_dls);
        }
        topk_idx_ptr = host_topk_idx.data();
        topk_w_ptr = host_topk_w.data();
    }

    // 3. Fast 2-pass flat counting-sort bucketing (zero std::vector reallocs!)
    const int32_t e_start = lw.fp4.start_idx;
    const uint32_t e_cnt = lw.fp4.n_experts;
    static thread_local std::array<uint32_t, Dsv41Dims::N_LOCAL_EXPERTS + 1> exp_cnt{};
    static thread_local std::array<uint32_t, Dsv41Dims::N_LOCAL_EXPERTS + 1> exp_off{};
    static thread_local std::array<uint32_t, Dsv41Dims::N_LOCAL_EXPERTS> cur_off{};
    static thread_local std::vector<int32_t> flat_tok;
    static thread_local std::vector<float> flat_w;
    std::memset(exp_cnt.data(), 0, size_t(e_cnt) * sizeof(uint32_t));
    const size_t n_pairs = size_t(rows_u) * Dsv41Dims::TOPK;
    for (size_t i = 0; i < n_pairs; ++i) {
        const uint32_t el = static_cast<uint32_t>(topk_idx_ptr[i] - e_start);
        if (el < e_cnt) ++exp_cnt[el];
    }
    uint32_t tot_local = 0u;
    for (uint32_t el = 0; el < e_cnt; ++el) {
        exp_off[el] = tot_local;
        tot_local += exp_cnt[el];
    }
    exp_off[e_cnt] = tot_local;
    if (prof_on) rp.d2h += ms_since(t1);

    if (tot_local == 0u) {
        if (pf.has_dec_rmw_quads && !pf.dec_host_ecb) {
            submit_decode_rmw_patch_async();
            rt_->sync_patches();
            if (has_next_layer) kick_decode_rmw_patch_async((pmode << 28) | (li + 1u));
        }
        (void)br.plan_moe_finalize_rmw->run();
        if (pf.has_dec_rmw_quads && !pf.dec_host_ecb && has_next_layer) submit_decode_rmw_patch_async();
        return;
    }
    if (flat_tok.size() < tot_local) {
        flat_tok.resize(std::max<size_t>(tot_local, 1024u));
        flat_w.resize(flat_tok.size());
    }
    std::memcpy(cur_off.data(), exp_off.data(), size_t(e_cnt) * sizeof(uint32_t));
    for (uint32_t r = 0; r < rows_u; ++r) {
        const size_t base = size_t(r) * Dsv41Dims::TOPK;
        for (uint32_t k = 0; k < Dsv41Dims::TOPK; ++k) {
            const uint32_t el = static_cast<uint32_t>(topk_idx_ptr[base + k] - e_start);
            if (el < e_cnt) {
                const uint32_t dst = cur_off[el]++;
                flat_tok[dst] = static_cast<int32_t>(r);
                flat_w[dst] = topk_w_ptr[base + k];
            }
        }
    }

    struct DecMoeJob {
        int32_t e_local = 0;
        std::array<int32_t, 128> tok_idx{};
        std::array<float, 128> tok_w{};
    };
    static thread_local std::vector<DecMoeJob> tiles_8, tiles_32, tiles_64, tiles_128;
    tiles_8.clear();
    tiles_32.clear();
    tiles_64.clear();
    tiles_128.clear();

    auto pack_job = [&](std::vector<DecMoeJob>& dst, uint32_t cap, uint32_t el, uint32_t e0, uint32_t sz) {
        DecMoeJob& jb = dst.emplace_back();
        jb.e_local = static_cast<int32_t>(el);
        const uint32_t take = std::min<uint32_t>(sz, cap);
        std::memcpy(jb.tok_idx.data(), flat_tok.data() + e0, size_t(take) * sizeof(int32_t));
        std::memcpy(jb.tok_w.data(), flat_w.data() + e0, size_t(take) * sizeof(float));
        std::fill(jb.tok_idx.begin() + take, jb.tok_idx.begin() + cap, -1);
        std::fill(jb.tok_w.begin() + take, jb.tok_w.begin() + cap, 0.0f);
    };

    constexpr uint32_t kDecRgMaxSlots = 384u;
    constexpr uint32_t kDecRgMaxRows = 96u;
    constexpr uint64_t kSlabOffM8Meta  = 0ull;
    constexpr uint64_t kSlabOffM8W     = 1280ull;
    constexpr uint64_t kSlabOffM32Meta = 2304ull;
    constexpr uint64_t kSlabOffM32W    = 3328ull;
    constexpr uint64_t kSlabOffRgP1    = 4352ull;
    constexpr uint64_t kSlabOffRgP2    = 7680ull;
    constexpr uint64_t kSlabOffRgSw    = 11008ull;
    uint8_t* slab_ptr = pf.dec_rmw_slab_host.as<uint8_t>();
    auto* hb_m8_meta  = reinterpret_cast<int32_t*>(slab_ptr + kSlabOffM8Meta);
    auto* hb_m8_wt    = reinterpret_cast<float*>(slab_ptr + kSlabOffM8W);
    auto* hb_m32_meta = reinterpret_cast<int32_t*>(slab_ptr + kSlabOffM32Meta);
    auto* hb_m32_wt   = reinterpret_cast<float*>(slab_ptr + kSlabOffM32W);
    auto* hb_rg_p1    = reinterpret_cast<int32_t*>(slab_ptr + kSlabOffRgP1);
    auto* hb_rg_p2    = reinterpret_cast<int32_t*>(slab_ptr + kSlabOffRgP2);
    auto* hb_rg_sw    = reinterpret_cast<float*>(slab_ptr + kSlabOffRgSw);
    const bool allow_rg = pf.has_dec_rmw_quads && (k_cut > 0u) && (rows_u <= kDecRgMaxRows);
    uint32_t rg_used = 0u;
    uint32_t rg_exps = 0u;

    for (uint32_t el = 0; el < e_cnt; ++el) {
        const uint32_t sz = exp_cnt[el];
        if (sz == 0u) continue;
        if (allow_rg && sz <= k_cut && (rg_used + sz) <= kDecRgMaxSlots) {
            const uint32_t e0 = exp_off[el];
            for (uint32_t j = 0u; j < sz; ++j) {
                const uint32_t pos = rg_used + j;
                hb_rg_p1[1u + pos] = static_cast<int32_t>(el);
                hb_rg_p1[1u + kDecRgMaxSlots + pos] = flat_tok[e0 + j];
                hb_rg_p2[1u + pos] = static_cast<int32_t>(el);
                hb_rg_p2[1u + kDecRgMaxSlots + pos] = static_cast<int32_t>(pos);
                hb_rg_sw[pos] = flat_w[e0 + j];
            }
            rg_used += sz;
            ++rg_exps;
        } else if (sz <= 8u) {
            pack_job(tiles_8, 8u, el, exp_off[el], sz);
        } else if (sz <= 32u) {
            pack_job(tiles_32, 32u, el, exp_off[el], sz);
        } else if (sz <= 64u && pf.has_moe_cap64) {
            pack_job(tiles_64, 64u, el, exp_off[el], sz);
        } else {
            pack_job(tiles_128, 128u, el, exp_off[el], sz);
        }
    }
    hb_rg_p1[0] = static_cast<int32_t>(rg_used);
    hb_rg_p2[0] = static_cast<int32_t>(rg_used);

    // 4. RMW-Aux Fast Path: Zero-DMA Host-ECB Exact K=1..12 + cap=8 {16,8,4,2,1} + cap=32 {4,2,1}!
    if (pf.has_dec_rmw_quads) {
        const uint64_t rs13_int_a = pf.fp4_rs13_int_addr(li);
        auto patch_dec_fp4 = [&](DirectPlan* pl) {
            pl->patch_addr(PTAG_FP4_PK13, lw.fp4.pk13.addr);
            pl->patch_addr(PTAG_FP4_ST13, lw.fp4.st13.addr);
            pl->patch_addr(PTAG_FP4_RS13, lw.fp4.rs13.addr);
            pl->patch_addr(PTAG_FP4_RS13_INT, rs13_int_a);
            pl->patch_addr(PTAG_FP4_PK2, lw.fp4.pk2.addr);
            pl->patch_addr(PTAG_FP4_ST2, lw.fp4.st2.addr);
            pl->patch_addr(PTAG_FP4_RS2, lw.fp4.rs2.addr);
        };

        if (!pf.dec_host_ecb) {
            const auto ts = Clk::now();
            submit_decode_rmw_patch_async();
            rt_->sync_patches();
            if (prof_on) rp.sync_p += ms_since(ts);

            // Immediately start background CPU ECB staging for layer `li+1` on the OTHER bank `(li+1)&1`!
            if (has_next_layer) {
                kick_decode_rmw_patch_async((pmode << 28) | (li + 1u));
            }
        }

        static constexpr std::array<uint32_t, 5> kM8BinSizes = {16u, 8u, 4u, 2u, 1u};
        static constexpr std::array<uint32_t, 5> kM8BinOffs  = {0u, 16u, 24u, 28u, 30u};
        static constexpr std::array<uint32_t, 3> kM32BinSizes = {4u, 2u, 1u};
        static constexpr std::array<uint32_t, 3> kM32BinOffs  = {0u, 4u, 6u};
        const auto& pool8 = pf.dec_moe_8;
        const auto& pool32 = pf.dec_moe_32;
        const uint32_t bank = pf.dec_host_ecb ? 0u : (li & 1u);
        const uint32_t m8_base = bank * pool8.n_quad;
        const uint32_t m32_base = bank * pool32.n_quad;
        const uint32_t m8_bin_start = (!pf.dec_host_ecb && pmode == 1u) ? 1u : 0u;
        const uint32_t m8_bank_slots = (!pf.dec_host_ecb && pmode == 1u) ? 15u : pool8.total_slots;
        const uint32_t m32_bank_slots = pool32.total_slots;
        // 1-Wave Overflow Promotion (up to 31 + 7 = 38 experts in ONE wave!)
        if (pf.dec_host_ecb || pmode != 1u) {
            while (tiles_8.size() > m8_bank_slots && tiles_32.size() < m32_bank_slots) {
                DecMoeJob jb = tiles_8.back();
                tiles_8.pop_back();
                std::fill(jb.tok_idx.begin() + 8, jb.tok_idx.begin() + 32, -1);
                std::fill(jb.tok_w.begin() + 8, jb.tok_w.begin() + 32, 0.0f);
                tiles_32.push_back(jb);
            }
        }
        DirectPlan* rg_plan = pool32.single_plans[bank].get();
        const uint64_t slab_a = pool32.e_sel_hbm.addr();

        auto run_wave = [&](size_t off8, uint32_t cnt8, size_t off32, uint32_t cnt32,
                            bool prepend_rg, bool append_finalize) {
            std::vector<DirectPlan*> ch;
            ch.reserve(10);
            if (prepend_rg) {
                if (pf.dec_host_ecb) patch_dec_fp4(rg_plan);
                ch.push_back(rg_plan);
            }

            bool has_m8 = false;
            bool fused_fin = false;
            {
                auto fill_m8_range = [&](uint32_t s0, uint32_t plan_k, size_t& cur, uint32_t real_k) {
                    for (uint32_t j = 0u; j < real_k; ++j) {
                        const auto& jb = tiles_8[cur++];
                        int32_t* md = hb_m8_meta + size_t(s0 + j) * 9u;
                        md[0] = jb.e_local;
                        std::memcpy(md + 1u, jb.tok_idx.data(), 8u * sizeof(int32_t));
                        std::memcpy(hb_m8_wt + size_t(s0 + j) * 8u, jb.tok_w.data(), 8u * sizeof(float));
                    }
                    for (uint32_t j = real_k; j < plan_k; ++j) {
                        int32_t* md = hb_m8_meta + size_t(s0 + j) * 9u;
                        md[0] = -1;
                        std::fill(md + 1u, md + 9u, -1);
                        std::memset(hb_m8_wt + size_t(s0 + j) * 8u, 0, 8u * sizeof(float));
                    }
                };
                if (pf.dec_host_ecb && cnt8 >= 1u && cnt8 <= PrefillMacroRuntime::kDecExactM8Max &&
                    pf.dec_exact_m8_plans[cnt8 - 1u] != nullptr) {
                    size_t cur = off8;
                    fill_m8_range(0u, cnt8, cur, cnt8);
                    DirectPlan* ep = pf.dec_exact_m8_plans[cnt8 - 1u].get();
                    if (br.R == 6u && append_finalize && cnt32 == 0u && !prepend_rg &&
                        pf.dec_exact_m8_r6_plans[cnt8 - 1u] != nullptr) {
                        ep = pf.dec_exact_m8_r6_plans[cnt8 - 1u].get();
                        fused_fin = true;
                    }
                    patch_dec_fp4(ep);
                    ch.push_back(ep);
                    has_m8 = true;
                } else {
                    uint32_t rem = cnt8;
                    size_t cur = off8;
                    if (cnt8 == 3u && m8_bin_start <= 2u) {
                        fill_m8_range(kM8BinOffs[2], 4u, cur, 3u);
                        DirectPlan* pl = pool8.quad_plans[m8_base + 2u].get();
                        if (pf.dec_host_ecb) patch_dec_fp4(pl);
                        ch.push_back(pl);
                        has_m8 = true;
                        rem = 0u;
                    } else if ((cnt8 == 6u || cnt8 == 7u) && m8_bin_start <= 1u) {
                        fill_m8_range(kM8BinOffs[1], 8u, cur, cnt8);
                        DirectPlan* pl = pool8.quad_plans[m8_base + 1u].get();
                        if (pf.dec_host_ecb) patch_dec_fp4(pl);
                        ch.push_back(pl);
                        has_m8 = true;
                        rem = 0u;
                    }
                    for (uint32_t i = m8_bin_start; i < 5u && rem > 0u; ++i) {
                        const uint32_t k = kM8BinSizes[i];
                        if (rem >= k) {
                            fill_m8_range(kM8BinOffs[i], k, cur, k);
                            DirectPlan* pl = pool8.quad_plans[m8_base + i].get();
                            if (pf.dec_host_ecb) patch_dec_fp4(pl);
                            ch.push_back(pl);
                            has_m8 = true;
                            rem -= k;
                        }
                    }
                }
            }
            bool has_m32 = false;
            {
                uint32_t rem = cnt32;
                size_t cur = off32;
                for (uint32_t i = 0u; i < 3u; ++i) {
                    const uint32_t k = kM32BinSizes[i];
                    if (rem >= k) {
                        const uint32_t s0 = kM32BinOffs[i];
                        for (uint32_t j = 0u; j < k; ++j) {
                            const auto& jb = tiles_32[cur++];
                            int32_t* md = hb_m32_meta + size_t(s0 + j) * 33u;
                            md[0] = jb.e_local;
                            std::memcpy(md + 1u, jb.tok_idx.data(), 32u * sizeof(int32_t));
                            std::memcpy(hb_m32_wt + size_t(s0 + j) * 32u, jb.tok_w.data(), 32u * sizeof(float));
                        }
                        DirectPlan* pl = pool32.quad_plans[m32_base + i].get();
                        if (pf.dec_host_ecb) patch_dec_fp4(pl);
                        ch.push_back(pl);
                        has_m32 = true;
                        rem -= k;
                    }
                }
            }
            if (append_finalize && !fused_fin) ch.push_back(br.plan_moe_finalize_rmw.get());

            const auto th = Clk::now();
            if (has_m8 || has_m32 || prepend_rg) {
                const uint64_t u_beg = has_m8 ? kSlabOffM8Meta : (has_m32 ? kSlabOffM32Meta : kSlabOffRgP1);
                const uint64_t u_end = prepend_rg ? (kSlabOffRgSw + uint64_t(rg_used) * sizeof(float))
                                                  : (has_m32 ? kSlabOffRgP1 : kSlabOffM32Meta);
                if (u_beg == 0ull) {
                    rt_->upload_pinned_sync(pf.dec_rmw_slab_host, slab_a, u_end);
                } else {
                    rt_->upload_sync(slab_ptr + u_beg, slab_a + u_beg, u_end - u_beg);
                }
            }
            if (prof_on) rp.h2d += ms_since(th);
            const auto tg = Clk::now();
            (void)rt_->run_chain(ch);
            if (prof_on) { rp.gpu += ms_since(tg); ++rp.waves; }
        };

        const bool has_rare_big = !tiles_64.empty() || !tiles_128.empty();
        const bool need_rg = (rg_used > 0u);
        if (!tiles_8.empty() || !tiles_32.empty()) {
            size_t off8 = 0u, off32 = 0u;
            bool first_w = true;
            while (off8 < tiles_8.size() || off32 < tiles_32.size()) {
                const uint32_t take8 = static_cast<uint32_t>(std::min<size_t>(m8_bank_slots, tiles_8.size() - off8));
                const uint32_t take32 = static_cast<uint32_t>(std::min<size_t>(m32_bank_slots, tiles_32.size() - off32));
                const bool is_last = (off8 + take8 >= tiles_8.size()) && (off32 + take32 >= tiles_32.size()) && !has_rare_big;
                run_wave(off8, take8, off32, take32, first_w && need_rg, is_last);
                off8 += take8;
                off32 += take32;
                first_w = false;
            }
        } else if (need_rg) {
            run_wave(0u, 0u, 0u, 0u, true, !has_rare_big);
        }
        if (has_rare_big) {
            auto patch_w = [&](DirectPlan& pl) {
                pl.patch_addr(PTAG_FP4_PK13, lw.fp4.pk13.addr);
                pl.patch_addr(PTAG_FP4_ST13, lw.fp4.st13.addr);
                pl.patch_addr(PTAG_FP4_RS13, lw.fp4.rs13.addr);
                pl.patch_addr(PTAG_FP4_PK2, lw.fp4.pk2.addr);
                pl.patch_addr(PTAG_FP4_ST2, lw.fp4.st2.addr);
                pl.patch_addr(PTAG_FP4_RS2, lw.fp4.rs2.addr);
            };
            auto run_big = [&](const std::vector<DecMoeJob>& tv, uint32_t bcap, uint32_t wmax,
                               uint64_t es_a, uint64_t ix_a, uint64_t wt_a, auto& parr) {
                if (tv.empty()) return;
                const uint32_t n_p = std::min<uint32_t>(static_cast<uint32_t>(tv.size()), wmax);
                std::vector<DirectPlan*> fl;
                for (uint32_t i = 0; i < n_p; ++i) { patch_w(*parr[i]); fl.push_back(parr[i].get()); }
                rt_->flush_patches(fl);
                std::vector<int32_t> we(wmax * 64u, -1), wi(wmax * bcap, -1);
                std::vector<float> ww(wmax * bcap, 0.0f);
                for (size_t o = 0; o < tv.size(); o += wmax) {
                    const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(wmax, tv.size() - o));
                    std::vector<DirectPlan*> ch;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        we[size_t(i) * 64u] = tv[o + i].e_local;
                        std::memcpy(wi.data() + size_t(i) * bcap, tv[o + i].tok_idx.data(), size_t(bcap) * 4u);
                        std::memcpy(ww.data() + size_t(i) * bcap, tv[o + i].tok_w.data(), size_t(bcap) * 4u);
                        ch.push_back(parr[i].get());
                    }
                    const std::array<DirectRuntime::UploadSpan, 3> ups = {{
                        {we.data(), es_a, uint64_t(cnt) * 256ull},
                        {wi.data(), ix_a, uint64_t(cnt) * bcap * 4ull},
                        {ww.data(), wt_a, uint64_t(cnt) * bcap * 4ull},
                    }};
                    rt_->upload_batch_sync(ups);
                    (void)rt_->run_chain(ch);
                }
            };
            run_big(tiles_64, 64u, kMoe64Wave, pf.moe64_e_sel_hbm.addr(), pf.moe64_tok_idx_hbm.addr(),
                    pf.moe64_tok_w_hbm.addr(), pf.plan_moe_64);
            run_big(tiles_128, 128u, kMoe128Wave, pf.moe128_e_sel_hbm.addr(), pf.moe128_tok_idx_hbm.addr(),
                    pf.moe128_tok_w_hbm.addr(), pf.plan_moe_128);
            (void)br.plan_moe_finalize_rmw->run();
        } else if (tiles_8.empty() && tiles_32.empty() && !need_rg) {
            (void)br.plan_moe_finalize_rmw->run();
        }

        // Submit layer `li+1`'s staged ECB patch DMA RIGHT NOW so PCIe DMA overlaps HCCL #2 + L(li+1) Attention + HCCL #1 + ffn_prep!
        if (!pf.dec_host_ecb && has_next_layer) {
            const auto tsub = Clk::now();
            submit_decode_rmw_patch_async();
            if (prof_on) rp.sub_p += ms_since(tsub);
        }
        if (prof_on) {
            rp.rg_exps += rg_exps;
            rp.rg_slots += rg_used;
            rp.m8_exps += tiles_8.size();
            rp.m32_exps += tiles_32.size() + tiles_64.size() + tiles_128.size();
            ++rp.calls;
            if (rank_ == 0 && (rp.calls % 400u) == 0u) {
                const double s = double(rp.calls) / 40.0;
                const double tot_e = std::max<double>(1.0, double(rp.rg_exps + rp.m8_exps + rp.m32_exps));
                std::printf("  [RMW_PROF R=%u K=%u] per-step(40L): prep=%.2f d2h=%.2f sync_p=%.2f h2d=%.2f gpu=%.2f sub_p=%.2f | rg=%.1f/L m8=%.1f/L m32=%.1f/L (%.1f us/e) waves=%.1f/L\n",
                            br.R, k_cut, rp.prep / s, rp.d2h / s, rp.sync_p / s, rp.h2d / s, rp.gpu / s, rp.sub_p / s,
                            double(rp.rg_exps) / double(rp.calls), double(rp.m8_exps) / double(rp.calls),
                            double(rp.m32_exps) / double(rp.calls), (rp.gpu * 1e3) / tot_e,
                            double(rp.waves) / double(rp.calls));
                std::fflush(stdout);
                rp = {};
            }
        }
        return;
    }

    // Legacy single-expert fallback
    auto patch_w = [&](DirectPlan& pl) {
        pl.patch_addr(PTAG_FP4_PK13, lw.fp4.pk13.addr);
        pl.patch_addr(PTAG_FP4_ST13, lw.fp4.st13.addr);
        pl.patch_addr(PTAG_FP4_RS13, lw.fp4.rs13.addr);
        pl.patch_addr(PTAG_FP4_PK2, lw.fp4.pk2.addr);
        pl.patch_addr(PTAG_FP4_ST2, lw.fp4.st2.addr);
        pl.patch_addr(PTAG_FP4_RS2, lw.fp4.rs2.addr);
    };
    const uint32_t n32 = std::min<uint32_t>(static_cast<uint32_t>(tiles_32.size()), kMoe32Wave);
    const uint32_t n64 = std::min<uint32_t>(static_cast<uint32_t>(tiles_64.size()), kMoe64Wave);
    const uint32_t n128 = std::min<uint32_t>(static_cast<uint32_t>(tiles_128.size()), kMoe128Wave);
    std::vector<DirectPlan*> flush_list;
    flush_list.reserve(n32 + n64 + n128);
    for (uint32_t i = 0; i < n32; ++i) {
        patch_w(*pf.plan_moe_32[i]);
        flush_list.push_back(pf.plan_moe_32[i].get());
    }
    for (uint32_t i = 0; i < n64; ++i) {
        patch_w(*pf.plan_moe_64[i]);
        flush_list.push_back(pf.plan_moe_64[i].get());
    }
    for (uint32_t i = 0; i < n128; ++i) {
        patch_w(*pf.plan_moe_128[i]);
        flush_list.push_back(pf.plan_moe_128[i].get());
    }
    rt_->flush_patches(flush_list);

    static thread_local std::vector<int32_t> w32_e(kMoe32Wave * 64u, -1), w32_i(kMoe32Wave * 32u, -1);
    static thread_local std::vector<float> w32_w(kMoe32Wave * 32u, 0.0f);
    static thread_local std::vector<int32_t> w64_e(kMoe64Wave * 64u, -1), w64_i(kMoe64Wave * 64u, -1);
    static thread_local std::vector<float> w64_w(kMoe64Wave * 64u, 0.0f);
    static thread_local std::vector<int32_t> w128_e(kMoe128Wave * 64u, -1), w128_i(kMoe128Wave * 128u, -1);
    static thread_local std::vector<float> w128_w(kMoe128Wave * 128u, 0.0f);

    auto stage_slice = [&](const std::vector<DecMoeJob>& tiles,
                           size_t off,
                           uint32_t wcnt,
                           uint32_t cap,
                           std::vector<int32_t>& we,
                           std::vector<int32_t>& wi,
                           std::vector<float>& ww,
                           uint64_t esel_hbm,
                           uint64_t idx_hbm,
                           uint64_t wt_hbm,
                           auto& plan_arr,
                           std::vector<DirectRuntime::UploadSpan>& ups,
                           std::vector<DirectPlan*>& chain) {
        for (uint32_t i = 0; i < wcnt; ++i) {
            const auto& jb = tiles[off + i];
            we[size_t(i) * 64u] = jb.e_local;
            std::memcpy(wi.data() + size_t(i) * cap, jb.tok_idx.data(), size_t(cap) * sizeof(int32_t));
            std::memcpy(ww.data() + size_t(i) * cap, jb.tok_w.data(), size_t(cap) * sizeof(float));
            chain.push_back(plan_arr[i].get());
        }
        ups.push_back({we.data(), esel_hbm, uint64_t(wcnt) * 256ull});
        ups.push_back({wi.data(), idx_hbm, uint64_t(wcnt) * uint64_t(cap) * sizeof(int32_t)});
        ups.push_back({ww.data(), wt_hbm, uint64_t(wcnt) * uint64_t(cap) * sizeof(float)});
    };

    auto drain_waves = [&](const std::vector<DecMoeJob>& tiles,
                           uint32_t wave_sz,
                           uint32_t cap,
                           std::vector<int32_t>& we,
                           std::vector<int32_t>& wi,
                           std::vector<float>& ww,
                           uint64_t esel_hbm,
                           uint64_t idx_hbm,
                           uint64_t wt_hbm,
                           auto& plan_arr) -> size_t {
        size_t off = 0;
        std::vector<DirectRuntime::UploadSpan> ups;
        std::vector<DirectPlan*> chain;
        ups.reserve(3);
        chain.reserve(wave_sz);
        while (off + wave_sz < tiles.size()) {
            ups.clear();
            chain.clear();
            stage_slice(tiles, off, wave_sz, cap, we, wi, ww, esel_hbm, idx_hbm, wt_hbm, plan_arr, ups, chain);
            rt_->upload_batch_sync(ups);
            (void)rt_->run_chain(chain);
            off += wave_sz;
        }
        return off;
    };

    const size_t off32 = drain_waves(tiles_32, kMoe32Wave, 32u, w32_e, w32_i, w32_w,
                                     pf.moe32_e_sel_hbm.addr(), pf.moe32_tok_idx_hbm.addr(),
                                     pf.moe32_tok_w_hbm.addr(), pf.plan_moe_32);
    const size_t off64 = drain_waves(tiles_64, kMoe64Wave, 64u, w64_e, w64_i, w64_w,
                                     pf.moe64_e_sel_hbm.addr(), pf.moe64_tok_idx_hbm.addr(),
                                     pf.moe64_tok_w_hbm.addr(), pf.plan_moe_64);
    const size_t off128 = drain_waves(tiles_128, kMoe128Wave, 128u, w128_e, w128_i, w128_w,
                                      pf.moe128_e_sel_hbm.addr(), pf.moe128_tok_idx_hbm.addr(),
                                      pf.moe128_tok_w_hbm.addr(), pf.plan_moe_128);

    std::vector<DirectRuntime::UploadSpan> fin_ups;
    std::vector<DirectPlan*> fin_chain;
    fin_ups.reserve(9);
    fin_chain.reserve(kMoe32Wave + kMoe64Wave + kMoe128Wave + 1u);
    if (off32 < tiles_32.size()) {
        stage_slice(tiles_32, off32, static_cast<uint32_t>(tiles_32.size() - off32), 32u, w32_e, w32_i, w32_w,
                    pf.moe32_e_sel_hbm.addr(), pf.moe32_tok_idx_hbm.addr(), pf.moe32_tok_w_hbm.addr(),
                    pf.plan_moe_32, fin_ups, fin_chain);
    }
    if (off64 < tiles_64.size()) {
        stage_slice(tiles_64, off64, static_cast<uint32_t>(tiles_64.size() - off64), 64u, w64_e, w64_i, w64_w,
                    pf.moe64_e_sel_hbm.addr(), pf.moe64_tok_idx_hbm.addr(), pf.moe64_tok_w_hbm.addr(),
                    pf.plan_moe_64, fin_ups, fin_chain);
    }
    if (off128 < tiles_128.size()) {
        stage_slice(tiles_128, off128, static_cast<uint32_t>(tiles_128.size() - off128), 128u, w128_e, w128_i, w128_w,
                    pf.moe128_e_sel_hbm.addr(), pf.moe128_tok_idx_hbm.addr(), pf.moe128_tok_w_hbm.addr(),
                    pf.plan_moe_128, fin_ups, fin_chain);
    }
    fin_chain.push_back(br.plan_moe_finalize_rmw.get());
    if (!fin_ups.empty()) rt_->upload_batch_sync(fin_ups);
    (void)rt_->run_chain(fin_chain);
}

void Dsv41FullEngine::run_mtp_rmw_moe_layer(MtpBucketRuntime& mbr, uint32_t st, uint32_t n_real) {
    PrefillMacroRuntime& pf = *prefill_rt_;
    const auto& mlw = resident_.weights.mtp.at(st).block;
    const bool has_next_st = (st + 1u < Dsv41Topology::kNumMtpLayers) && (mbr.ffn_prep_rmw[st + 1u] != nullptr);
    const uint32_t rows_u = std::min<uint32_t>(n_real, mbr.R);

    // 0. Zero-CPU-Bucketing On-Device HBM-Meta Fast Path for MTP R == 5!
    if (pf.dec_ondev_mtp5 && mbr.R == 5u && pf.dec_host_ecb && pf.dec_pcie_host != nullptr) {
        __sync_synchronize();
        const int32_t n_used_s = *reinterpret_cast<const volatile int32_t*>(
            static_cast<const uint8_t*>(pf.dec_pcie_host) + PrefillMacroRuntime::kDecPcieOffCount);
        if (n_used_s >= 0 && n_used_s <= static_cast<int32_t>(PrefillMacroRuntime::kDecExactM8Max)) {
            const uint32_t n_used = static_cast<uint32_t>(n_used_s);
            if (n_used == 0u) {
                (void)mbr.plan_moe_finalize_rmw->run();
            } else {
                DirectPlan* ep = pf.dec_exact_m8_mtp5_plans[n_used - 1u].get();
                const uint64_t mtp_rs13_int_a = pf.mtp_fp4_rs13_int_addr(st);
                ep->patch_addr(PTAG_FP4_PK13, mlw.fp4.pk13.addr);
                ep->patch_addr(PTAG_FP4_ST13, mlw.fp4.st13.addr);
                ep->patch_addr(PTAG_FP4_RS13, mlw.fp4.rs13.addr);
                ep->patch_addr(PTAG_FP4_RS13_INT, mtp_rs13_int_a);
                ep->patch_addr(PTAG_FP4_PK2, mlw.fp4.pk2.addr);
                ep->patch_addr(PTAG_FP4_ST2, mlw.fp4.st2.addr);
                ep->patch_addr(PTAG_FP4_RS2, mlw.fp4.rs2.addr);
                (void)ep->run();
            }
            return;
        }
    }

    // 1. Read real rows' Top-3 routing indices & weights (0-DMA via PCIe-mapped host RAM, or D2H fallback!)
    static thread_local std::vector<int32_t> mtp_topk_idx;
    static thread_local std::vector<float> mtp_topk_w;
    const int32_t* mtp_idx_ptr = nullptr;
    const float* mtp_w_ptr = nullptr;
    if (pf.dec_pcie_host != nullptr) {
        __sync_synchronize();
        mtp_idx_ptr = reinterpret_cast<const int32_t*>(
            static_cast<const uint8_t*>(pf.dec_pcie_host) + PrefillMacroRuntime::kDecPcieOffTopkIdx);
        mtp_w_ptr = reinterpret_cast<const float*>(
            static_cast<const uint8_t*>(pf.dec_pcie_host) + PrefillMacroRuntime::kDecPcieOffTopkW);
    } else {
        mtp_topk_idx.resize(size_t(rows_u) * Dsv41Topology::kMtpTopK);
        mtp_topk_w.resize(size_t(rows_u) * Dsv41Topology::kMtpTopK);
        if (rows_u > 0u) {
            const std::array<DirectRuntime::DownloadSpan, 2> r_dls = {{
                {pf.topk_idx_hbm.addr(), mtp_topk_idx.data(), mtp_topk_idx.size() * sizeof(int32_t)},
                {pf.topk_w_hbm.addr(), mtp_topk_w.data(), mtp_topk_w.size() * sizeof(float)},
            }};
            rt_->download_batch_sync(r_dls);
        }
        mtp_idx_ptr = mtp_topk_idx.data();
        mtp_w_ptr = mtp_topk_w.data();
    }

    // 2. Fast 2-pass flat counting sort over E_mtp = 32 local experts
    const int32_t e_start = mlw.fp4.start_idx;
    const uint32_t e_cnt = mlw.fp4.n_experts;
    static thread_local std::array<uint32_t, Dsv41Dims::N_LOCAL_EXPERTS + 1> exp_cnt{};
    static thread_local std::array<uint32_t, Dsv41Dims::N_LOCAL_EXPERTS + 1> exp_off{};
    static thread_local std::array<uint32_t, Dsv41Dims::N_LOCAL_EXPERTS> cur_off{};
    static thread_local std::vector<int32_t> flat_tok;
    static thread_local std::vector<float> flat_w;
    std::memset(exp_cnt.data(), 0, size_t(e_cnt) * sizeof(uint32_t));
    const size_t n_pairs = size_t(rows_u) * Dsv41Topology::kMtpTopK;
    for (size_t i = 0; i < n_pairs; ++i) {
        const uint32_t el = static_cast<uint32_t>(mtp_idx_ptr[i] - e_start);
        if (el < e_cnt) ++exp_cnt[el];
    }
    uint32_t tot_local = 0u;
    for (uint32_t el = 0; el < e_cnt; ++el) {
        exp_off[el] = tot_local;
        tot_local += exp_cnt[el];
    }
    exp_off[e_cnt] = tot_local;

    if (tot_local == 0u) {
        if (!pf.dec_host_ecb) {
            submit_decode_rmw_patch_async();
            rt_->sync_patches();
            if (has_next_st) kick_decode_rmw_patch_async((2u << 28) | (1u << 27) | (st + 1u));
        }
        (void)mbr.plan_moe_finalize_rmw->run();
        if (!pf.dec_host_ecb && has_next_st) submit_decode_rmw_patch_async();
        return;
    }

    if (flat_tok.size() < tot_local) {
        flat_tok.resize(std::max<size_t>(tot_local, 512u));
        flat_w.resize(flat_tok.size());
    }
    std::memcpy(cur_off.data(), exp_off.data(), size_t(e_cnt) * sizeof(uint32_t));
    for (uint32_t r = 0; r < rows_u; ++r) {
        const size_t base = size_t(r) * Dsv41Topology::kMtpTopK;
        for (uint32_t k = 0; k < Dsv41Topology::kMtpTopK; ++k) {
            const uint32_t el = static_cast<uint32_t>(mtp_idx_ptr[base + k] - e_start);
            if (el < e_cnt) {
                const uint32_t dst = cur_off[el]++;
                flat_tok[dst] = static_cast<int32_t>(r);
                flat_w[dst] = mtp_w_ptr[base + k];
            }
        }
    }

    struct MtpMoeJob {
        int32_t e_local = 0;
        std::array<int32_t, 32> tok_idx{};
        std::array<float, 32> tok_w{};
    };
    static thread_local std::vector<MtpMoeJob> tiles_8, tiles_32;
    tiles_8.clear();
    tiles_32.clear();

    auto pack_job = [&](std::vector<MtpMoeJob>& dst, uint32_t cap, uint32_t el, uint32_t e0, uint32_t sz) {
        MtpMoeJob& jb = dst.emplace_back();
        jb.e_local = static_cast<int32_t>(el);
        const uint32_t take = std::min<uint32_t>(sz, cap);
        std::memcpy(jb.tok_idx.data(), flat_tok.data() + e0, size_t(take) * sizeof(int32_t));
        std::memcpy(jb.tok_w.data(), flat_w.data() + e0, size_t(take) * sizeof(float));
        std::fill(jb.tok_idx.begin() + take, jb.tok_idx.begin() + cap, -1);
        std::fill(jb.tok_w.begin() + take, jb.tok_w.begin() + cap, 0.0f);
    };

    for (uint32_t el = 0; el < e_cnt; ++el) {
        const uint32_t sz = exp_cnt[el];
        if (sz == 0u) continue;
        if (sz <= 8u) {
            pack_job(tiles_8, 8u, el, exp_off[el], sz);
        } else {
            // Split super-hot MTP experts (sz > 32) cleanly into cap=32 tiles -> zero legacy plan patching!
            uint32_t pos = 0u;
            while (pos < sz) {
                const uint32_t take = std::min<uint32_t>(32u, sz - pos);
                pack_job(tiles_32, 32u, el, exp_off[el] + pos, take);
                pos += take;
            }
        }
    }

    const uint64_t mtp_rs13_int_a = pf.mtp_fp4_rs13_int_addr(st);
    auto patch_mtp_fp4 = [&](DirectPlan* pl) {
        pl->patch_addr(PTAG_FP4_PK13, mlw.fp4.pk13.addr);
        pl->patch_addr(PTAG_FP4_ST13, mlw.fp4.st13.addr);
        pl->patch_addr(PTAG_FP4_RS13, mlw.fp4.rs13.addr);
        pl->patch_addr(PTAG_FP4_RS13_INT, mtp_rs13_int_a);
        pl->patch_addr(PTAG_FP4_PK2, mlw.fp4.pk2.addr);
        pl->patch_addr(PTAG_FP4_ST2, mlw.fp4.st2.addr);
        pl->patch_addr(PTAG_FP4_RS2, mlw.fp4.rs2.addr);
    };

    if (!pf.dec_host_ecb) {
        submit_decode_rmw_patch_async();
        rt_->sync_patches();
        if (has_next_st) {
            kick_decode_rmw_patch_async((2u << 28) | (1u << 27) | (st + 1u));
        }
    }

    static constexpr std::array<uint32_t, 5> kM8BinSizes = {16u, 8u, 4u, 2u, 1u};
    static constexpr std::array<uint32_t, 5> kM8BinOffs  = {0u, 16u, 24u, 28u, 30u};
    static constexpr std::array<uint32_t, 3> kM32BinSizes = {4u, 2u, 1u};
    static constexpr std::array<uint32_t, 3> kM32BinOffs  = {0u, 4u, 6u};
    constexpr uint64_t kSlabOffM8Meta  = 0ull;
    constexpr uint64_t kSlabOffM8W     = 1280ull;
    constexpr uint64_t kSlabOffM32Meta = 2304ull;
    constexpr uint64_t kSlabOffM32W    = 3328ull;
    constexpr uint64_t kSlabOffRgP1    = 4352ull;
    uint8_t* slab_ptr = pf.dec_rmw_slab_host.as<uint8_t>();
    auto* hb_m8_meta  = reinterpret_cast<int32_t*>(slab_ptr + kSlabOffM8Meta);
    auto* hb_m8_wt    = reinterpret_cast<float*>(slab_ptr + kSlabOffM8W);
    auto* hb_m32_meta = reinterpret_cast<int32_t*>(slab_ptr + kSlabOffM32Meta);
    auto* hb_m32_wt   = reinterpret_cast<float*>(slab_ptr + kSlabOffM32W);

    const auto& pool8 = pf.dec_moe_8;
    const auto& pool32 = pf.dec_moe_32;
    const uint32_t bank = pf.dec_host_ecb ? 0u : (st & 1u);
    const uint32_t m8_base = bank * pool8.n_quad;
    const uint32_t m32_base = bank * pool32.n_quad;
    const uint32_t m8_bank_slots = pool8.total_slots;   // 31
    const uint32_t m32_bank_slots = pool32.total_slots; // 7
    const uint64_t slab_a = pool32.e_sel_hbm.addr();

    // 1-wave promotion: 32 MTP experts <= 31 + 7 = 38 -> GUARANTEED 1 single wave whenever tiles_32 <= 7!
    while (tiles_8.size() > m8_bank_slots && tiles_32.size() < m32_bank_slots) {
        MtpMoeJob jb = tiles_8.back();
        tiles_8.pop_back();
        std::fill(jb.tok_idx.begin() + 8, jb.tok_idx.begin() + 32, -1);
        std::fill(jb.tok_w.begin() + 8, jb.tok_w.begin() + 32, 0.0f);
        tiles_32.push_back(jb);
    }

    size_t off8 = 0u, off32 = 0u;
    while (off8 < tiles_8.size() || off32 < tiles_32.size()) {
        const uint32_t cnt8 = static_cast<uint32_t>(std::min<size_t>(m8_bank_slots, tiles_8.size() - off8));
        const uint32_t cnt32 = static_cast<uint32_t>(std::min<size_t>(m32_bank_slots, tiles_32.size() - off32));
        const bool is_last = (off8 + cnt8 >= tiles_8.size()) && (off32 + cnt32 >= tiles_32.size());

        std::vector<DirectPlan*> ch;
        ch.reserve(10);
        bool has_m8 = false;
        bool fused_fin = false;
        {
            auto fill_m8_range = [&](uint32_t s0, uint32_t plan_k, size_t& cur, uint32_t real_k) {
                for (uint32_t j = 0u; j < real_k; ++j) {
                    const auto& jb = tiles_8[cur++];
                    int32_t* md = hb_m8_meta + size_t(s0 + j) * 9u;
                    md[0] = jb.e_local;
                    std::memcpy(md + 1u, jb.tok_idx.data(), 8u * sizeof(int32_t));
                    std::memcpy(hb_m8_wt + size_t(s0 + j) * 8u, jb.tok_w.data(), 8u * sizeof(float));
                }
                for (uint32_t j = real_k; j < plan_k; ++j) {
                    int32_t* md = hb_m8_meta + size_t(s0 + j) * 9u;
                    md[0] = -1;
                    std::fill(md + 1u, md + 9u, -1);
                    std::memset(hb_m8_wt + size_t(s0 + j) * 8u, 0, 8u * sizeof(float));
                }
            };
            if (pf.dec_host_ecb && cnt8 >= 1u && cnt8 <= PrefillMacroRuntime::kDecExactM8Max &&
                pf.dec_exact_m8_plans[cnt8 - 1u] != nullptr) {
                size_t cur = off8;
                fill_m8_range(0u, cnt8, cur, cnt8);
                DirectPlan* ep = pf.dec_exact_m8_plans[cnt8 - 1u].get();
                if (mbr.R == 5u && is_last && cnt32 == 0u &&
                    pf.dec_exact_m8_mtp5_plans[cnt8 - 1u] != nullptr) {
                    ep = pf.dec_exact_m8_mtp5_plans[cnt8 - 1u].get();
                    fused_fin = true;
                }
                patch_mtp_fp4(ep);
                ch.push_back(ep);
                has_m8 = true;
            } else {
                uint32_t rem = cnt8;
                size_t cur = off8;
                if (cnt8 == 3u) {
                    fill_m8_range(kM8BinOffs[2], 4u, cur, 3u);
                    DirectPlan* pl = pool8.quad_plans[m8_base + 2u].get();
                    if (pf.dec_host_ecb) patch_mtp_fp4(pl);
                    ch.push_back(pl);
                    has_m8 = true;
                    rem = 0u;
                } else if (cnt8 == 6u || cnt8 == 7u) {
                    fill_m8_range(kM8BinOffs[1], 8u, cur, cnt8);
                    DirectPlan* pl = pool8.quad_plans[m8_base + 1u].get();
                    if (pf.dec_host_ecb) patch_mtp_fp4(pl);
                    ch.push_back(pl);
                    has_m8 = true;
                    rem = 0u;
                }
                for (uint32_t i = 0u; i < 5u && rem > 0u; ++i) {
                    const uint32_t k = kM8BinSizes[i];
                    if (rem >= k) {
                        fill_m8_range(kM8BinOffs[i], k, cur, k);
                        DirectPlan* pl = pool8.quad_plans[m8_base + i].get();
                        if (pf.dec_host_ecb) patch_mtp_fp4(pl);
                        ch.push_back(pl);
                        has_m8 = true;
                        rem -= k;
                    }
                }
            }
        }
        bool has_m32 = false;
        {
            uint32_t rem = cnt32;
            size_t cur = off32;
            for (uint32_t i = 0u; i < 3u; ++i) {
                const uint32_t k = kM32BinSizes[i];
                if (rem >= k) {
                    const uint32_t s0 = kM32BinOffs[i];
                    for (uint32_t j = 0u; j < k; ++j) {
                        const auto& jb = tiles_32[cur++];
                        int32_t* md = hb_m32_meta + size_t(s0 + j) * 33u;
                        md[0] = jb.e_local;
                        std::memcpy(md + 1u, jb.tok_idx.data(), 32u * sizeof(int32_t));
                        std::memcpy(hb_m32_wt + size_t(s0 + j) * 32u, jb.tok_w.data(), 32u * sizeof(float));
                    }
                    DirectPlan* pl = pool32.quad_plans[m32_base + i].get();
                    if (pf.dec_host_ecb) patch_mtp_fp4(pl);
                    ch.push_back(pl);
                    has_m32 = true;
                    rem -= k;
                }
            }
        }
        if (is_last && !fused_fin) ch.push_back(mbr.plan_moe_finalize_rmw.get());

        if (has_m8 || has_m32) {
            const uint64_t u_beg = has_m8 ? kSlabOffM8Meta : kSlabOffM32Meta;
            const uint64_t u_end = has_m32 ? kSlabOffRgP1 : kSlabOffM32Meta;
            if (u_beg == 0ull) {
                rt_->upload_pinned_sync(pf.dec_rmw_slab_host, slab_a, u_end);
            } else {
                rt_->upload_sync(slab_ptr + u_beg, slab_a + u_beg, u_end - u_beg);
            }
        }
        (void)rt_->run_chain(ch);
        off8 += cnt8;
        off32 += cnt32;
    }

    if (!pf.dec_host_ecb && has_next_st) {
        submit_decode_rmw_patch_async();
    }
}

}  // namespace ep4_direct
