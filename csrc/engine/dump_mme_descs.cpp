// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash TP4+EP4 MME Hardware Descriptor Dumper (`csrc/engine/dump_mme_descs.cpp`).
//
// Builds minimal 1-node FP8/BF16 GEMM and BGEMM Synapse graphs with PRINT_MME_DESCRIPTORS=1,
// compiles them for Gaudi2 (synDeviceGaudi2), captures all act_*_mme_descriptor_dump_*.txt files
// into `<out-dir>/<shape_name>/`, and self-validates every dumped template via MmeTemplate::load_dir().
//
// Exact DeepSeek-V4.1-Flash-1017 TP4+EP4 layer geometry (verified from config.json, dspark/model.py,
// densefp8/dense_fp8.py, ep4/tp4_ep4_engine.py):
//   H = 5120, q_lora_rank = 1280, head_dim = 512 (rope=64, nope=448), n_heads = 64 -> TP4 = 16 heads/card,
//   o_groups = 8 -> TP4 = 2 groups/card (8 heads * 512 = 4096 -> o_lora_rank = 1024),
//   shared_experts I = 2304 -> TP4 = 576 (w13 = 1152, w2 = 576 -> 5120),
//   index_n_heads = 32, index_head_dim = 128 -> 4096 (wqb_idx = 8192 + 4096 = 12288),
//   router = 384 routed experts (MTP = 128), vocab_size = 129280 -> TP4 = 32320, draft_head_32k = 32768.
#include "direct_runtime.hpp"

#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <synapse_types.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ep4_direct;

namespace {

struct ShapeSpec {
    std::string name;
    std::string group;  // "decode" or "prefill"
    bool is_bgemm = false;
    uint64_t B = 1;  // batch dim for bgemm
    uint64_t M = 0;
    uint64_t K = 0;
    uint64_t N = 0;
    bool trans_a = false;
    bool trans_b = true;
    DType in_dt = DType::F8;
    DType out_dt = DType::BF16;
};

std::vector<ShapeSpec> build_manifest(const std::string& mode) {
    std::vector<ShapeSpec> specs;
    const bool want_decode = (mode == "decode" || mode == "all");
    const bool want_prefill = (mode == "prefill" || mode == "all");
    const bool want_aux_mtp = (mode == "aux_mtp" || mode == "decode" || mode == "all");
    const bool want_prefill_ext = (mode == "prefill_ext" || mode == "all");
    const bool want_cp4 = (mode == "cp4" || mode == "all");
    const bool want_bslot = (mode == "bslot" || mode == "all");
    const bool want_decode_rmw = (mode == "decode_rmw" || mode == "all");

    auto add_dense_for_R = [&](uint64_t R, const std::string& grp) {
        const std::string rs = "_R" + std::to_string(R);
        // Attention Q/KV input projections (exact DSv4.1: wqa=1280, wkv=512, fused wqa_kv=1792)
        specs.push_back({"wqa" + rs, grp, false, 1, R, 5120, 1280, false, true, DType::F8, DType::BF16});
        specs.push_back({"wkv" + rs, grp, false, 1, R, 5120, 512, false, true, DType::F8, DType::BF16});
        specs.push_back({"wqa_kv" + rs, grp, false, 1, R, 5120, 1792, false, true, DType::F8, DType::BF16});

        // Attention Q_b projection (TP4: 16 heads * 512 = 8192; + 32*128=4096 indexer = 12288 on index sources)
        specs.push_back({"wqb" + rs, grp, false, 1, R, 1280, 8192, false, true, DType::F8, DType::BF16});
        specs.push_back({"wqb_idx" + rs, grp, false, 1, R, 1280, 12288, false, true, DType::F8, DType::BF16});

        // Attention output LoRA (TP4: o_groups=2/card, 8 heads*512=4096 -> 1024; wob: 2*1024=2048 -> 5120)
        specs.push_back({"woa" + rs, grp, true, 2, R, 4096, 1024, false, true, DType::F8, DType::BF16});
        specs.push_back({"woa_1g" + rs, grp, false, 1, R, 4096, 1024, false, true, DType::F8, DType::BF16});
        specs.push_back({"wob" + rs, grp, false, 1, R, 2048, 5120, false, true, DType::F8, DType::BF16});

        // Shared expert (TP4: I = 2304/4 = 576 -> w13=1152, w2=576->5120)
        specs.push_back({"shared_w13" + rs, grp, false, 1, R, 5120, 1152, false, true, DType::F8, DType::BF16});
        specs.push_back({"shared_w2" + rs, grp, false, 1, R, 576, 5120, false, true, DType::F8, DType::BF16});

        // MoE Router (BF16 -> F32 logits for exact sqrtsoftplus routing, plus BF16 out)
        specs.push_back({"router" + rs, grp, false, 1, R, 5120, 384, false, true, DType::BF16, DType::F32});
        specs.push_back({"router_bf16" + rs, grp, false, 1, R, 5120, 384, false, true, DType::BF16, DType::BF16});
    };

    auto add_aux_ops_for_R = [&](uint64_t R, const std::string& grp) {
        const std::string rs = "_R" + std::to_string(R);
        // Engram L1 & L14 wkv projection: [R, 6144] F8 x [25600, 6144]^T F8 -> [R, 25600] BF16
        specs.push_back({"engram_wkv" + rs, grp, false, 1, R, 6144, 25600, false, true, DType::F8, DType::BF16});
        // Ratio-2 KV Compressor (L2, L8, L14) F32 wkv/wgate: [R, 5120] F32 x [512, 5120]^T F32 -> [R, 512] F32
        specs.push_back({"comp_wkv_f32" + rs, grp, false, 1, R, 5120, 512, false, true, DType::F32, DType::F32});
        // Ratio-1 KV Compressor (L20) BF16 wkv: [R, 5120] BF16 x [512, 5120]^T BF16 -> [R, 512] BF16
        specs.push_back({"comp_wkv_bf16" + rs, grp, false, 1, R, 5120, 512, false, true, DType::BF16, DType::BF16});
        // Sparse K6 Indexer wk (L2, L8, L14, L20): [R, 512] BF16 x [128, 512]^T BF16 -> [R, 128] BF16
        specs.push_back({"idx_wk" + rs, grp, false, 1, R, 512, 128, false, true, DType::BF16, DType::BF16});
        // Sparse K6 Indexer weights_proj (8 index sources): [R, 5120] BF16 x [32, 5120]^T BF16 -> [R, 32] BF16
        specs.push_back({"idx_wproj" + rs, grp, false, 1, R, 5120, 32, false, true, DType::BF16, DType::BF16});
    };

    if (want_decode) {
        const std::vector<uint64_t> decode_Rs = {6, 48, 96, 192};
        for (uint64_t R : decode_Rs) {
            add_dense_for_R(R, "decode");
        }
        // LM Head TP4 (V/4 = 32320) & DSpark Draft Head 32K (32768)
        for (uint64_t R : {1ull, 6ull, 48ull, 96ull, 192ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"lm_head_tp4" + rs, "decode", false, 1, R, 5120, 32320, false, true, DType::BF16, DType::F32});
            specs.push_back({"lm_head_tp4_bf16" + rs, "decode", false, 1, R, 5120, 32320, false, true, DType::BF16, DType::BF16});
        }
        for (uint64_t R : {5ull, 6ull, 48ull, 96ull, 192ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"draft_head_32k" + rs, "decode", false, 1, R, 5120, 32768, false, true, DType::BF16, DType::F32});
            specs.push_back({"draft_head_32k_bf16" + rs, "decode", false, 1, R, 5120, 32768, false, true, DType::BF16, DType::BF16});
        }
        // MLA Attention QK & PV (TP4: 16 Q heads/card, 1 shared 512-dim KV head)
        //   1. Tiled shared-KV MLA for W in {1024, 2048, 4096} and R in {6, 48, 96, 192} -> Q rows = R * 16
        for (uint64_t R : decode_Rs) {
            const uint64_t q_rows = R * 16;
            for (uint64_t W : {1024ull, 2048ull, 4096ull}) {
                const std::string tag = "_R" + std::to_string(R) + "_W" + std::to_string(W);
                specs.push_back({"mla_qk_bf16" + tag, "decode", false, 1, q_rows, 512, W, false, true, DType::BF16, DType::BF16});
                specs.push_back({"mla_pv_bf16" + tag, "decode", false, 1, q_rows, W, 512, false, false, DType::BF16, DType::F32});
                specs.push_back({"mla_qk_f8" + tag, "decode", false, 1, q_rows, 512, W, false, true, DType::F8, DType::BF16});
                specs.push_back({"mla_pv_f8" + tag, "decode", false, 1, q_rows, W, 512, false, false, DType::F8, DType::F32});
            }
            // 2. Selected-640 MLA (128 window + 512 compressed top-k = 640 per token, batched over R)
            const std::string stag = "_R" + std::to_string(R) + "_W640";
            specs.push_back({"mla_sel_qk_bf16" + stag, "decode", true, R, 16, 512, 640, false, true, DType::BF16, DType::F32});
            specs.push_back({"mla_sel_pv_bf16" + stag, "decode", true, R, 16, 640, 512, false, false, DType::BF16, DType::F32});
        }
    }

    if (want_aux_mtp) {
        // Additional decode buckets R in {1, 5, 16} (greedy single-slot, DSpark block=5, wide PromptLookup S=16)
        for (uint64_t R : {1ull, 5ull, 16ull}) {
            add_dense_for_R(R, "aux_mtp");
        }
        for (uint64_t R : {5ull, 16ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"lm_head_tp4" + rs, "aux_mtp", false, 1, R, 5120, 32320, false, true, DType::BF16, DType::F32});
            specs.push_back({"lm_head_tp4_bf16" + rs, "aux_mtp", false, 1, R, 5120, 32320, false, true, DType::BF16, DType::BF16});
        }
        for (uint64_t R : {1ull, 16ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"draft_head_32k" + rs, "aux_mtp", false, 1, R, 5120, 32768, false, true, DType::BF16, DType::F32});
            specs.push_back({"draft_head_32k_bf16" + rs, "aux_mtp", false, 1, R, 5120, 32768, false, true, DType::BF16, DType::BF16});
        }

        // Full-model Engram + Compressor + Indexer dense projections for all decode buckets
        for (uint64_t R : {1ull, 5ull, 6ull, 16ull, 48ull, 96ull, 192ull}) {
            add_aux_ops_for_R(R, "aux_mtp");
        }

        // Sliding-window (W=256) & Compressed-KV (W=512) MLA tiles for decode & DSpark MTP
        for (uint64_t R : {1ull, 5ull, 6ull, 16ull, 48ull, 96ull}) {
            const uint64_t q_rows = R * 16;
            for (uint64_t W : {256ull, 512ull}) {
                const std::string tag = "_R" + std::to_string(R) + "_W" + std::to_string(W);
                specs.push_back({"mla_qk_bf16" + tag, "aux_mtp", false, 1, q_rows, 512, W, false, true, DType::BF16, DType::BF16});
                specs.push_back({"mla_pv_bf16" + tag, "aux_mtp", false, 1, q_rows, W, 512, false, false, DType::BF16, DType::F32});
            }
        }
        // Long-context K6 top-512 selected MLA (batched per query token R, BF16 scores -> direct_mla_softmax_sram!)
        for (uint64_t R : {1ull, 6ull, 16ull, 48ull}) {
            const std::string stag = "_R" + std::to_string(R) + "_W512";
            specs.push_back({"mla_sel_qk_bf16" + stag, "aux_mtp", true, R, 16, 512, 512, false, true, DType::BF16, DType::BF16});
            specs.push_back({"mla_sel_pv_bf16" + stag, "aux_mtp", true, R, 16, 512, 512, false, false, DType::BF16, DType::F32});
            // Sparse K6 Indexer QK dot products in 4096-key chunks: [R*32, 128] x [4096, 128]^T -> [R*32, 4096] BF16
            specs.push_back({"idx_qk_R" + std::to_string(R) + "_L4096", "aux_mtp", false, 1, R * 32, 128, 4096, false, true, DType::BF16, DType::BF16});
        }

        // 3-Layer DSpark MTP projections (unsharded 8-group wo_b=8192->5120, E_mtp=128 router, main_proj 15360->5120, Markov 256->32768)
        for (uint64_t R : {1ull, 5ull, 6ull, 16ull, 48ull, 96ull, 512ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"mtp_main_proj" + rs, "aux_mtp", false, 1, R, 15360, 5120, false, true, DType::F8, DType::BF16});
        }
        for (uint64_t R : {5ull, 16ull, 48ull, 96ull, 192ull}) {
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"mtp_wob" + rs, "aux_mtp", false, 1, R, 8192, 5120, false, true, DType::F8, DType::BF16});
            specs.push_back({"mtp_router" + rs, "aux_mtp", false, 1, R, 5120, 128, false, true, DType::BF16, DType::F32});
        }
        for (uint64_t B : {1ull, 2ull, 4ull, 8ull, 16ull, 32ull}) {
            const std::string bs = "_R" + std::to_string(B);
            specs.push_back({"draft_markov_32k" + bs, "aux_mtp", false, 1, B, 256, 32768, false, true, DType::BF16, DType::BF16});
        }

        // Prefill R=512 auxiliary + window/compressed MLA tiles
        add_aux_ops_for_R(512ull, "aux_mtp");
        for (uint64_t Rq : {64ull, 128ull}) {
            const uint64_t q_rows = Rq * 16;
            for (uint64_t W : {256ull, 512ull}) {
                const std::string tag = "_pfQ" + std::to_string(Rq) + "_W" + std::to_string(W);
                specs.push_back({"mla_qk_bf16" + tag, "aux_mtp", false, 1, q_rows, 512, W, false, true, DType::BF16, DType::BF16});
                specs.push_back({"mla_pv_bf16" + tag, "aux_mtp", false, 1, q_rows, W, 512, false, false, DType::BF16, DType::F32});
            }
        }
        specs.push_back({"idx_qk_pfQ64_L4096", "aux_mtp", false, 1, 64 * 32, 128, 4096, false, true, DType::BF16, DType::BF16});
    }

    if (want_prefill) {
        const std::vector<uint64_t> prefill_Rs = {512, 1024, 2048, 4096};
        for (uint64_t R : prefill_Rs) {
            add_dense_for_R(R, "prefill");
            const std::string rs = "_R" + std::to_string(R);
            specs.push_back({"lm_head_tp4" + rs, "prefill", false, 1, R, 5120, 32320, false, true, DType::BF16, DType::BF16});
            specs.push_back({"draft_head_32k" + rs, "prefill", false, 1, R, 5120, 32768, false, true, DType::BF16, DType::BF16});
        }
        // Prefill SRAM-tiled MLA QK & PV: Q-tiles of {64, 128, 256} tokens ({1024, 2048, 4096} head-rows) x W {1024, 2048, 4096}
        for (uint64_t Rq : {64ull, 128ull, 256ull}) {
            const uint64_t q_rows = Rq * 16;
            for (uint64_t W : {1024ull, 2048ull, 4096ull}) {
                const std::string tag = "_pfQ" + std::to_string(Rq) + "_W" + std::to_string(W);
                specs.push_back({"mla_qk_bf16" + tag, "prefill", false, 1, q_rows, 512, W, false, true, DType::BF16, DType::BF16});
                specs.push_back({"mla_pv_bf16" + tag, "prefill", false, 1, q_rows, W, 512, false, false, DType::BF16, DType::F32});
                specs.push_back({"mla_qk_f8" + tag, "prefill", false, 1, q_rows, 512, W, false, true, DType::F8, DType::BF16});
                specs.push_back({"mla_pv_f8" + tag, "prefill", false, 1, q_rows, W, 512, false, false, DType::F8, DType::F32});
            }
        }
        // Routed FP4->FP8 SRAM MoE expert tiles (I=2304 full per local expert, caps 128, 256, 384, 512)
        for (uint64_t cap : {128ull, 256ull, 384ull, 512ull}) {
            const std::string cs = "_cap" + std::to_string(cap);
            specs.push_back({"moe_w13_half" + cs, "prefill", false, 1, cap, 5120, 2304, false, true, DType::F8, DType::BF16});
            specs.push_back({"moe_w2" + cs, "prefill", false, 1, cap, 2304, 5120, false, true, DType::F8, DType::BF16});
        }
    }

    if (want_prefill_ext) {
        // Prefill + Decode Speedup MME Templates (<1s dump on Gaudi2!):
        //   1. Dynamic mHC Sinkhorn pre-projection on MME (x_res BF16 [512, 20480] x hc_fn BF16 [24, 20480]^T -> F32 [512, 24])
        specs.push_back({"hc_proj_bf16_R512", "prefill_ext", false, 1, 512, 20480, 24, false, true, DType::BF16, DType::F32});
        //   2. SRAM-resident pfQ64 K6 Sparse Top-512 Selected MLA (B=64, M=16, K=512, N=512, BF16 & FP8)
        specs.push_back({"mla_sel_qk_bf16_R64_W512", "prefill_ext", true, 64, 16, 512, 512, false, true, DType::BF16, DType::BF16});
        specs.push_back({"mla_sel_pv_bf16_R64_W512", "prefill_ext", true, 64, 16, 512, 512, false, false, DType::BF16, DType::F32});
        specs.push_back({"mla_sel_qk_f8_R64_W512", "prefill_ext", true, 64, 16, 512, 512, false, true, DType::F8, DType::BF16});
        specs.push_back({"mla_sel_pv_f8_R64_W512", "prefill_ext", true, 64, 16, 512, 512, false, false, DType::F8, DType::F32});
        //   3. Small-tile Routed FP4->FP8 SRAM MoE expert tiles (cap=32, cap=64 -> covers 68% of L<=4096 active experts!)
        for (uint64_t cap : {32ull, 64ull}) {
            const std::string cs = "_cap" + std::to_string(cap);
            specs.push_back({"moe_w13_half" + cs, "prefill_ext", false, 1, cap, 5120, 2304, false, true, DType::F8, DType::BF16});
            specs.push_back({"moe_w2" + cs, "prefill_ext", false, 1, cap, 2304, 5120, false, true, DType::F8, DType::BF16});
        }
        //   4. Decode & MTP Dynamic mHC Sinkhorn pre-projection on MME (R in {1, 5, 6, 16, 48}):
        //      x_res BF16 [R, 20480] x hc_fn BF16 [24, 20480]^T -> F32 [R, 24]
        for (uint64_t R : {1ull, 5ull, 6ull, 16ull, 48ull}) {
            specs.push_back({"hc_proj_bf16_R" + std::to_string(R),
                             "prefill_ext",
                             false,
                             1,
                             R,
                             20480,
                             24,
                             false,
                             true,
                             DType::BF16,
                             DType::F32});
        }
    }

    if (want_cp4) {
        // Wave B1 (CP4 64-head Prefill) + (R=96 High-Concurrency Decode) — 12 unsliced MME templates:
        //   1. CP4 64-head Dense pfQ64 MLA (q_rows = 64 * 64 = 4096, W in {256, 512}):
        for (uint64_t W : {256ull, 512ull}) {
            const std::string tag = "_cp4_pfQ64_W" + std::to_string(W);
            specs.push_back({"mla_qk_bf16" + tag, "cp4", false, 1, 4096, 512, W, false, true, DType::BF16, DType::BF16});
            specs.push_back({"mla_pv_bf16" + tag, "cp4", false, 1, 4096, W, 512, false, false, DType::BF16, DType::F32});
        }
        //   2. CP4 64-head K6 Sparse Selected-512 MLA BGEMM (B=64, M=64, K=512, N=512, BF16 & FP8):
        specs.push_back({"mla_sel_qk_bf16_cp4_R64_W512", "cp4", true, 64, 64, 512, 512, false, true, DType::BF16, DType::BF16});
        specs.push_back({"mla_sel_pv_bf16_cp4_R64_W512", "cp4", true, 64, 64, 512, 512, false, false, DType::BF16, DType::F32});
        specs.push_back({"mla_sel_qk_f8_cp4_R64_W512", "cp4", true, 64, 64, 512, 512, false, true, DType::F8, DType::BF16});
        specs.push_back({"mla_sel_pv_f8_cp4_R64_W512", "cp4", true, 64, 64, 512, 512, false, false, DType::F8, DType::F32});
        //   3. R=96 Decode & Batched MTP shapes:
        specs.push_back({"hc_proj_bf16_R96", "cp4", false, 1, 96, 20480, 24, false, true, DType::BF16, DType::F32});
        specs.push_back({"mla_sel_qk_bf16_R96_W512", "cp4", true, 96, 16, 512, 512, false, true, DType::BF16, DType::BF16});
        specs.push_back({"mla_sel_pv_bf16_R96_W512", "cp4", true, 96, 16, 512, 512, false, false, DType::BF16, DType::F32});
        specs.push_back({"idx_qk_R96_L4096", "cp4", false, 1, 96 * 32, 128, 4096, false, true, DType::BF16, DType::BF16});
    }

    if (want_bslot) {
        // Batched Per-Slot Decode MLA (B slots x {6*16=96 backbone, 5*16=80 MTP} Q-rows x W {256, 512}):
        for (uint64_t B : {2ull, 4ull, 8ull, 16ull}) {
            for (uint64_t W : {256ull, 512ull}) {
                const std::string tag = "_B" + std::to_string(B) + "_M96_W" + std::to_string(W);
                specs.push_back({"mla_bslot_qk_bf16" + tag, "bslot", true, B, 96, 512, W, false, true, DType::BF16, DType::BF16});
                specs.push_back({"mla_bslot_pv_bf16" + tag, "bslot", true, B, 96, W, 512, false, false, DType::BF16, DType::F32});
            }
            const std::string mtag = "_B" + std::to_string(B) + "_M80_W256";
            specs.push_back({"mla_bslot_qk_bf16" + mtag, "bslot", true, B, 80, 512, 256, false, true, DType::BF16, DType::BF16});
            specs.push_back({"mla_bslot_pv_bf16" + mtag, "bslot", true, B, 80, 256, 512, false, false, DType::BF16, DType::F32});
        }
        // Non-Spec Zero-Patch Batched Per-Slot Decode MLA (B slots x 1 row/slot x 16 heads = M16, W {256, 512}):
        for (uint64_t B : {2ull, 4ull, 6ull, 8ull, 16ull}) {
            for (uint64_t W : {256ull, 512ull}) {
                const std::string tag = "_B" + std::to_string(B) + "_M16_W" + std::to_string(W);
                specs.push_back({"mla_bslot_qk_bf16" + tag, "bslot", true, B, 16, 512, W, false, true, DType::BF16, DType::BF16});
                specs.push_back({"mla_bslot_pv_bf16" + tag, "bslot", true, B, 16, W, 512, false, false, DType::BF16, DType::F32});
            }
        }
    }

    if (want_decode_rmw) {
        // Decode1d: Exact C=4/pod decode bucket R=24 (4x6) & MTP bucket R=20 (4x5)!
        for (uint64_t R : {20ull, 24ull}) {
            const std::string rs = "_R" + std::to_string(R);
            add_dense_for_R(R, "decode_rmw");
            add_aux_ops_for_R(R, "decode_rmw");
            specs.push_back({"lm_head_tp4_bf16" + rs, "decode_rmw", false, 1, R, 5120, 32320, false, true, DType::BF16, DType::BF16});
            specs.push_back({"mtp_main_proj" + rs, "decode_rmw", false, 1, R, 15360, 5120, false, true, DType::F8, DType::BF16});
            specs.push_back({"hc_proj_bf16" + rs, "decode_rmw", false, 1, R, 20480, 24, false, true, DType::BF16, DType::F32});
            const uint64_t q_rows = R * 16;
            for (uint64_t W : {256ull, 512ull}) {
                const std::string tag = "_R" + std::to_string(R) + "_W" + std::to_string(W);
                specs.push_back({"mla_qk_bf16" + tag, "decode_rmw", false, 1, q_rows, 512, W, false, true, DType::BF16, DType::BF16});
                specs.push_back({"mla_pv_bf16" + tag, "decode_rmw", false, 1, q_rows, W, 512, false, false, DType::BF16, DType::F32});
            }
        }
        // R=24 K6 sparse selected-512 & indexer QK
        specs.push_back({"mla_sel_qk_bf16_R24_W512", "decode_rmw", true, 24, 16, 512, 512, false, true, DType::BF16, DType::BF16});
        specs.push_back({"mla_sel_pv_bf16_R24_W512", "decode_rmw", true, 24, 16, 512, 512, false, false, DType::BF16, DType::F32});
        specs.push_back({"idx_qk_R24_L4096", "decode_rmw", false, 1, 24 * 32, 128, 4096, false, true, DType::BF16, DType::BF16});
        // R=20 MTP draft shapes
        specs.push_back({"mtp_wob_R20", "decode_rmw", false, 1, 20, 8192, 5120, false, true, DType::F8, DType::BF16});
        specs.push_back({"mtp_router_R20", "decode_rmw", false, 1, 20, 5120, 128, false, true, DType::BF16, DType::F32});
        specs.push_back({"draft_head_32k_bf16_R20", "decode_rmw", false, 1, 20, 5120, 32768, false, true, DType::BF16, DType::BF16});
        // RMW-Aux: Small-tile decode RMW-SRAM MoE expert templates (cap=8, cap=16, plus fused w13 N=4608)
        for (uint64_t cap : {8ull, 16ull}) {
            const std::string cs = "_cap" + std::to_string(cap);
            specs.push_back({"moe_w13_half" + cs, "decode_rmw", false, 1, cap, 5120, 2304, false, true, DType::F8, DType::BF16});
            specs.push_back({"moe_w2" + cs, "decode_rmw", false, 1, cap, 2304, 5120, false, true, DType::F8, DType::BF16});
        }
        for (uint64_t cap : {8ull, 16ull, 32ull}) {
            const std::string cs = "_cap" + std::to_string(cap);
            specs.push_back({"moe_w13_full" + cs, "decode_rmw", false, 1, cap, 5120, 4608, false, true, DType::F8, DType::BF16});
        }
    }

    return specs;
}

synTensor make_persistent_tensor(synGraphHandle graph,
                                 std::vector<synSectionHandle>& sections,
                                 std::vector<synFpQuantParam>& fp8_params,
                                 const std::string& name,
                                 const std::vector<uint64_t>& logical_shape,
                                 DType dt) {
    synTensor t = nullptr;
    syn_check(synTensorHandleCreate(&t, graph, DATA_TENSOR, name.c_str()), ("create " + name).c_str());
    synTensorGeometry geo{};
    geo.dims = static_cast<uint32_t>(logical_shape.size());
    // Synapse FCD-first dimension order (reverse of row-major logical shape).
    for (size_t d = 0; d < logical_shape.size(); ++d) {
        geo.sizes[d] = logical_shape[logical_shape.size() - 1 - d];
    }
    syn_check(synTensorSetGeometry(t, &geo, synGeometrySizes), ("geo " + name).c_str());
    syn_check(synTensorSetDeviceDataType(t, sdk_type(dt)), ("dt " + name).c_str());
    if (dt == DType::F8) {
        fp8_params.push_back(synFpQuantParam{1.0, 7});
        synFpQuantMetadata meta{syn_type_fp8_143, &fp8_params.back(), 1};
        syn_check(synTensorSetQuantizationData(t, SYN_FP_QUANT_METADATA, &meta, sizeof(meta)), "fp8 meta");
    }
    synSectionHandle sec = nullptr;
    syn_check(synSectionCreate(&sec, 0, graph), "synSectionCreate");
    syn_check(synSectionSetPersistent(sec, true), "synSectionSetPersistent");
    syn_check(synTensorAssignToSection(t, sec, 0), ("assign " + name).c_str());
    sections.push_back(sec);
    return t;
}

void clear_dump_files(const std::vector<fs::path>& search_dirs) {
    const std::regex re(R"(act_\d+_mme_descriptor_dump_\d+\.(txt|bin)$)");
    for (const auto& d : search_dirs) {
        if (!fs::is_directory(d)) continue;
        for (const auto& e : fs::directory_iterator(d)) {
            if (!e.is_regular_file()) continue;
            if (std::regex_search(e.path().filename().string(), re)) {
                fs::remove(e.path());
            }
        }
    }
}

size_t collect_dump_files(const std::vector<fs::path>& search_dirs, const fs::path& dst_dir) {
    const std::regex txt_re(R"(act_\d+_mme_descriptor_dump_\d+\.txt$)");
    fs::create_directories(dst_dir);
    // Clear any stale files in dst_dir first.
    for (const auto& e : fs::directory_iterator(dst_dir)) {
        if (e.is_regular_file() && std::regex_search(e.path().filename().string(), txt_re)) {
            fs::remove(e.path());
        }
    }
    size_t moved = 0;
    for (const auto& d : search_dirs) {
        if (!fs::is_directory(d)) continue;
        for (const auto& e : fs::directory_iterator(d)) {
            if (!e.is_regular_file()) continue;
            const std::string fn = e.path().filename().string();
            if (!std::regex_search(fn, txt_re)) continue;
            fs::copy_file(e.path(), dst_dir / fn, fs::copy_options::overwrite_existing);
            fs::remove(e.path());
            ++moved;
        }
        if (moved > 0) break;
    }
    return moved;
}

bool check_unsliced_geometry(const ShapeSpec& s, const MmeTemplate& tmpl, std::string& reason) {
    if (tmpl.descs.empty()) {
        reason = "empty descriptor list";
        return false;
    }
    const auto& w = tmpl.descs[0].words;
    auto get = [&](uint32_t off) -> uint32_t { return w[(off - 8) / 4]; };
    // Gaudi2 MME tensor descriptor layout: validElements[0..4] at base+0..base+16.
    // tensorA base = 0x40, tensorB base = 0x98, tensorCout base = 0xF0.
    const uint64_t fcdA = get(0x40), totA = get(0x50);
    const uint64_t fcdB = get(0x98), totB = get(0xA8);
    const uint64_t fcdC = get(0xF0), totC = get(0x100);

    const uint64_t exp_fcdA = s.trans_a ? s.M : s.K;
    const uint64_t exp_totA = s.B * s.M * s.K;
    const uint64_t exp_fcdB = s.trans_b ? s.K : s.N;
    const uint64_t exp_totB = s.B * s.K * s.N;
    const uint64_t exp_fcdC = s.N;
    const uint64_t exp_totC = s.B * s.M * s.N;

    if (fcdA != exp_fcdA || totA != exp_totA || fcdB != exp_fcdB || totB != exp_totB || fcdC != exp_fcdC ||
        totC != exp_totC) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "sliced MME descriptor detected for %s: "
                      "A=[%llu,%llu] (exp [%llu,%llu]) "
                      "B=[%llu,%llu] (exp [%llu,%llu]) "
                      "C=[%llu,%llu] (exp [%llu,%llu])",
                      s.name.c_str(),
                      (unsigned long long)fcdA, (unsigned long long)totA,
                      (unsigned long long)exp_fcdA, (unsigned long long)exp_totA,
                      (unsigned long long)fcdB, (unsigned long long)totB,
                      (unsigned long long)exp_fcdB, (unsigned long long)exp_totB,
                      (unsigned long long)fcdC, (unsigned long long)totC,
                      (unsigned long long)exp_fcdC, (unsigned long long)exp_totC);
        reason = buf;
        return false;
    }
    return true;
}

void dump_one_shape(const ShapeSpec& s, const fs::path& out_dir, const std::vector<fs::path>& search_dirs) {
    const fs::path shape_dir = out_dir / s.name;

    std::vector<uint64_t> a_shape, b_shape, o_shape;
    if (s.is_bgemm) {
        a_shape = s.trans_a ? std::vector<uint64_t>{s.B, s.K, s.M} : std::vector<uint64_t>{s.B, s.M, s.K};
        b_shape = s.trans_b ? std::vector<uint64_t>{s.B, s.N, s.K} : std::vector<uint64_t>{s.B, s.K, s.N};
        o_shape = std::vector<uint64_t>{s.B, s.M, s.N};
    } else {
        a_shape = s.trans_a ? std::vector<uint64_t>{s.K, s.M} : std::vector<uint64_t>{s.M, s.K};
        b_shape = s.trans_b ? std::vector<uint64_t>{s.N, s.K} : std::vector<uint64_t>{s.K, s.N};
        o_shape = std::vector<uint64_t>{s.M, s.N};
    }

    auto compile_and_dump = [&](bool use_eager) -> MmeTemplate {
        clear_dump_files(search_dirs);

        synGraphHandle graph = nullptr;
        synRecipeHandle recipe = nullptr;
        std::vector<synSectionHandle> sections;
        std::vector<synFpQuantParam> fp8_params;
        fp8_params.reserve(4);

        if (use_eager) {
            syn_check(synGraphCreateEager(&graph, synDeviceGaudi2), "synGraphCreateEager");
        } else {
            syn_check(synGraphCreate(&graph, synDeviceGaudi2), "synGraphCreate");
        }

        synTensor ta = make_persistent_tensor(graph, sections, fp8_params, "A", a_shape, s.in_dt);
        synTensor tb = make_persistent_tensor(graph, sections, fp8_params, "B", b_shape, s.in_dt);
        synTensor to = make_persistent_tensor(graph, sections, fp8_params, "C", o_shape, s.out_dt);

        synTensor ins[2] = {ta, tb};
        synGEMMParams gp(s.trans_a, s.trans_b);
        const char* guid = s.is_bgemm ? "batch_gemm" : "gemm";
        syn_check(synNodeCreate(graph, ins, &to, 2, 1, &gp, sizeof(gp), guid, s.name.c_str(), nullptr, nullptr),
                  ("synNodeCreate " + s.name).c_str());

        syn_check(synGraphCompile(&recipe, graph, s.name.c_str(), nullptr), ("synGraphCompile " + s.name).c_str());

        const size_t n_files = collect_dump_files(search_dirs, shape_dir);

        (void)synRecipeDestroy(recipe);
        (void)synGraphDestroy(graph);
        for (auto sec : sections) (void)synSectionDestroy(sec);

        if (n_files == 0) {
            throw std::runtime_error("dump_mme_descs: no act_*_mme_descriptor_dump_*.txt emitted for " + s.name);
        }
        return MmeTemplate::load_dir(shape_dir.string());
    };

    bool used_eager = false;
    MmeTemplate tmpl = compile_and_dump(/*use_eager=*/false);
    std::string slice_err;
    if (!check_unsliced_geometry(s, tmpl, slice_err)) {
        // Fallback to eager graph (never invokes graph-level pipeline/SRAM slicers).
        used_eager = true;
        tmpl = compile_and_dump(/*use_eager=*/true);
        if (!check_unsliced_geometry(s, tmpl, slice_err)) {
            throw std::runtime_error("dump_mme_descs: " + slice_err);
        }
    }

    std::printf("[%s] %-28s %s (%s->%s) %s[%llu,%llu]x[%llu,%llu]%s -> descs=%zu signals=%u eng_mask=0x%x\n",
                used_eager ? "eager" : "ok",
                s.name.c_str(),
                s.is_bgemm ? ("B=" + std::to_string(s.B)).c_str() : "2D ",
                dtype_name(s.in_dt),
                dtype_name(s.out_dt),
                s.trans_a ? "T" : "N",
                (unsigned long long)s.M,
                (unsigned long long)s.K,
                (unsigned long long)(s.trans_b ? s.N : s.K),
                (unsigned long long)(s.trans_b ? s.K : s.N),
                s.trans_b ? "^T" : "  ",
                tmpl.descs.size(),
                tmpl.signal_count,
                tmpl.engine_mask);
    std::fflush(stdout);
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [--mode decode|prefill|aux_mtp|prefill_ext|cp4|bslot|decode_rmw|all] [--out-dir <path>] [--filter <substr>] [--list]\n"
        "  --mode     Shape set to dump (default: decode; aux_mtp = full-model/MTP/Engram/K6; prefill_ext = prefill mHC/MoE shapes)\n"
        "  --out-dir  Output root directory (default: ./build/mme_descs)\n"
        "  --filter   Only dump shapes whose name contains <substr>\n"
        "  --list     Print manifest and exit without calling Synapse\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "decode";
    std::string out_dir_str = "./build/mme_descs";
    std::string filter;
    bool list_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (a == "--out-dir" && i + 1 < argc) {
            out_dir_str = argv[++i];
        } else if (a == "--filter" && i + 1 < argc) {
            filter = argv[++i];
        } else if (a == "--list") {
            list_only = true;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }
    if (mode != "decode" && mode != "prefill" && mode != "aux_mtp" && mode != "prefill_ext" && mode != "cp4" &&
        mode != "bslot" && mode != "decode_rmw" && mode != "all") {
        std::fprintf(stderr, "Invalid --mode '%s' (expected decode|prefill|aux_mtp|prefill_ext|cp4|bslot|decode_rmw|all)\n", mode.c_str());
        return 2;
    }

    auto all_specs = build_manifest(mode);
    std::vector<ShapeSpec> specs;
    for (const auto& s : all_specs) {
        if (!filter.empty() && s.name.find(filter) == std::string::npos) continue;
        specs.push_back(s);
    }

    if (list_only) {
        std::printf("Manifest (mode=%s, filter='%s', count=%zu):\n", mode.c_str(), filter.c_str(), specs.size());
        for (const auto& s : specs) {
            std::printf("  %-28s %-7s %-5s B=%-3llu M=%-5llu K=%-5llu N=%-5llu tb=%d %s->%s\n",
                        s.name.c_str(),
                        s.group.c_str(),
                        s.is_bgemm ? "bgemm" : "gemm",
                        (unsigned long long)s.B,
                        (unsigned long long)s.M,
                        (unsigned long long)s.K,
                        (unsigned long long)s.N,
                        int(s.trans_b),
                        dtype_name(s.in_dt),
                        dtype_name(s.out_dt));
        }
        return 0;
    }

    try {
        const fs::path out_dir = fs::absolute(fs::path(out_dir_str));
        const fs::path stage_dir = out_dir / "_mme_dump_stage";
        fs::create_directories(stage_dir / "mme_debug");

        // Synapse 1.24.2 MmeLogger::printMmeDescriptor gates Gaudi2 dumpDescriptors() on TWO flags:
        //   1) GCFG_PRINT_MME_DESCRIPTORS == true (private gcfg -> requires ENABLE_EXPERIMENTAL_FLAGS=true)
        //   2) hl_logger levels[LogType::MME_STACK] == 0 (TRACE -> requires LOG_LEVEL_MME_STACK=0)
        // Plus MME_DESCRIPTORS_CACHE_SIZE=0 disables descriptor caching, and HABANA_LOGS directs
        // MmeDescriptorDumper<Gaudi2::Mme::_Desc>::dump() to emit `${HABANA_LOGS}/mme_debug/act_*_mme_descriptor_dump_*.txt`.
        // Because libhl_logger/libhl_gcfg/libSynapse read env vars during .init_array / initialization,
        // self-reexec once if we haven't bootstrapped our clean environment yet.
        auto apply_dump_env = [&]() {
            setenv("ENABLE_EXPERIMENTAL_FLAGS", "true", 1);
            setenv("PRINT_MME_DESCRIPTORS", "1", 1);
            setenv("MME_DESCRIPTORS_CACHE_SIZE", "0", 1);
            setenv("LOG_LEVEL_MME_STACK", "0", 1);
            setenv("HABANA_LOGS", stage_dir.c_str(), 1);
            // Disable all graph-level slicers so every 1-node GEMM/BGEMM emits a single unsliced
            // MME node (otherwise Layered Pipeline Brain / SRAM slicer splits large M/N into multiple
            // nodes that overwrite act_0..N_mme_descriptor_dump_*.txt on disk).
            setenv("ENABLE_LAYERED_PIPELINE_BRAIN", "false", 1);
            setenv("ENABLE_PIPELINE_MANAGEMENT", "false", 1);
            setenv("ENABLE_HUGE_TENSOR_SLICING", "false", 1);
            setenv("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false", 1);
            setenv("SRAM_SLICER_MAX_CAPACITY_BYTES", "0", 1);
            if (!std::getenv("GC_KERNEL_PATH") && fs::is_regular_file("/usr/lib/habanalabs/libtpc_kernels.so")) {
                setenv("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so", 0);
            }
        };
        if (std::getenv("_EP4_MME_DUMP_REEXEC") == nullptr) {
            apply_dump_env();
            setenv("_EP4_MME_DUMP_REEXEC", "1", 1);
            execv("/proc/self/exe", argv);
            // Fall through if /proc/self/exe is unavailable.
        } else {
            apply_dump_env();
        }

        const std::vector<fs::path> search_dirs = {
            stage_dir / "mme_debug",
            stage_dir,
            fs::current_path() / "mme_debug",
        };

        const auto t0 = std::chrono::steady_clock::now();
        syn_check(synInitialize(), "synInitialize");
        (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
        (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
        (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
        (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
        (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
        (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
        (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");

        std::printf("=== Dumping %zu DeepSeek-V4.1-Flash TP4+EP4 MME descriptors (mode=%s) -> %s ===\n",
                    specs.size(), mode.c_str(), out_dir.c_str());
        std::fflush(stdout);

        size_t ok_cnt = 0;
        for (const auto& s : specs) {
            dump_one_shape(s, out_dir, search_dirs);
            ++ok_cnt;
        }

        (void)synDestroy();
        std::error_code ec;
        fs::remove_all(stage_dir, ec);

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("=== DONE: %zu/%zu MME descriptor templates dumped & verified in %.2f s ===\n",
                    ok_cnt, specs.size(), sec);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
