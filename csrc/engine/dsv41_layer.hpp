// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash-1017 Direct-SCAL C++20 Layer & 40-Layer Engine (`csrc/engine/dsv41_layer.hpp`).
//
// Wires DirectRuntime / DirectPlan / DirectHcclBridge directly with the core TPC
// `csrc/tpc_core/kernel_abi.hpp` (all 14 standalone Gaudi2 TPC ELFs + HW-LUT `small_vlm` flag)!
//
// Compiles reusable per-layer DirectPlans once at startup (ZERO Synapse GC, ZERO runtime compiles):
//   - PlanAttn      (A_l): direct_hc_pre_rmsnorm_fp8 -> wqa_kv -> direct_fp8_dq_add_bf16 ->
//                          direct_rmsnorm_fp8 -> wqb -> direct_fp8_dq_add_bf16 -> direct_mla_rope_kv_scatter ->
//                          DirectMlaCore (double-buffered SRAM S[2]/P[2]/PV[2], direct_mla_softmax_sram,
//                          direct_mla_pv_accum_sram + inv RoPE) -> direct_o_group_quant_fp8 ->
//                          wo_a (add_mme_pair across 2 groups!) -> direct_woa_dq_quant_fp8 ->
//                          wo_b -> direct_fp8_dq_add_bf16 -> HBM partial ready for HCCL AllReduce
//   - PlanFfnDecode (B_l): direct_hc_post_res(attn) -> direct_hc_pre_rmsnorm_fp8 -> router MME (384) ->
//                          direct_moe_route_topk (or direct_moe_route_hot_plan when Hot-TP4 enabled) ->
//                          TRUE HARDWARE OVERLAP in ONE DirectPlan:
//                            MME track:    shared_w13 -> (direct_swiglu_dq_fp8) -> shared_w2
//                            24-TPC track: direct_fp4_rgemv(w13, small_vlm=1) -> direct_fp4_swiglu_quant ->
//                                          direct_fp4_rgemv(w2, small_vlm=1) (+ optional Hot-TP4 slices)
//                          -> post-join direct_moe_combine_sram (fuses routed combine + shared w2 dq + add!) ->
//                          HBM partial ready for HCCL AllReduce
//   - PlanPostFfn   (C_l): direct_hc_post_res(ffn) updating SRAM-resident x_res in-place (chainable with A_{l+1}!)
//   - PlanFfnPrefill     : Prefill Shared Expert MME + 45 MiB RMW-SRAM tiled MoE (moe_w13_half + swiglu + moe_w2)
#pragma once

#include "direct_hccl.hpp"
#include "direct_runtime.hpp"
#include "dsv41_sram_layout.hpp"
#include "ep4w_loader.hpp"
#include "kernel_abi.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ep4_direct {

// Dynamic ECB patch tags for zero-recompile per-step patching via DirectPlan::patch_addr / patch_srf.
struct Dsv41PatchTags {
    static constexpr int KV_CACHE_SCATTER = 1;
    static constexpr int ATTN_OUT_HBM = 10;
    static constexpr int ATTN_IN_HBM = 11;
    static constexpr int FFN_OUT_HBM = 12;
    static constexpr int FFN_IN_HBM = 13;
    static constexpr int ROPE_POS_PTR = 14;
    static constexpr int KV_SLOTS_PTR = 15;
    static constexpr int KV_TILE_BASE = 100;       // 100 + tile_idx (K/V HBM tile pointers)
    static constexpr int SM_COL_START_BASE = 200;  // 200 + tile_idx (softmax col_start SRF)
    static constexpr int SM_FLAGS_BASE = 300;      // 300 + tile_idx (softmax flags SRF)
};

// Loads and caches standalone Direct-SCAL TPC ELF `.o` binaries across configurable search directories.
class KernelRegistry {
public:
    explicit KernelRegistry(DirectRuntime& rt, std::vector<std::string> search_dirs = {});

    // Load by name (searches explicit dirs, EP4_DIRECT_TPC_DIRS, csrc/tpc_core/build, build/tpc).
    uint64_t get(const std::string& kernel_name);
    // Load by KernelSpec and verify ELF `.tpc_metadata[4]` matches `spec.uses_hw_lut`!
    uint64_t get(const ep4::direct_kernels::KernelSpec& spec);
    uint64_t try_get(const std::string& kernel_name);
    std::string resolve_path(const std::string& kernel_name) const;
    const std::vector<std::string>& search_dirs() const { return search_dirs_; }

private:
    DirectRuntime& rt_;
    std::vector<std::string> search_dirs_;
    std::unordered_map<std::string, uint64_t> cache_;
};

// Loaded MME hardware descriptor templates for a given decode R (or prefill Tp).
struct Dsv41MmeTemplates {
    uint32_t R = 0;
    uint32_t mla_q_tile = 0;
    uint32_t kv_tile_w = 1024;
    bool p_is_fp8 = false;

    MmeTemplate wqa_kv;
    MmeTemplate wqb;
    MmeTemplate woa_1g;
    MmeTemplate wob;
    MmeTemplate mla_qk;
    MmeTemplate mla_pv;
    MmeTemplate router;
    MmeTemplate shared_w13;
    MmeTemplate shared_w2;

    // Optional prefill MoE templates
    bool has_prefill_moe = false;
    uint32_t moe_cap = 256;
    MmeTemplate moe_w13_half;
    MmeTemplate moe_w2;

    static Dsv41MmeTemplates load_decode(const std::string& desc_dir,
                                         uint32_t R,
                                         uint32_t mla_q_tile,
                                         uint32_t kv_tile_w = 1024,
                                         bool p_is_fp8 = false);

    static Dsv41MmeTemplates load_prefill(const std::string& desc_dir,
                                          uint32_t proj_tile = 512,
                                          uint32_t q_tile = 128,
                                          uint32_t kv_tile = 1024,
                                          uint32_t moe_cap = 256,
                                          bool p_is_fp8 = false);
};

struct Dsv41LayerPlans {
    uint32_t layer_id = 0;
    bool use_hot_tp4 = false;
    uint32_t n_kv_tiles = 1;
    std::unique_ptr<DirectPlan> plan_attn;
    std::unique_ptr<DirectPlan> plan_ffn;
    std::unique_ptr<DirectPlan> plan_post_ffn;
};

struct Dsv41StepPatch {
    uint64_t kv_cache_base = 0;
    uint32_t kv_seq_len = 0;
    std::vector<int32_t> rope_pos;  // [R]
    std::vector<int32_t> kv_slots;  // [2 * R] packed [slot_r, batch_r] per row
    uint64_t attn_partial_hbm = 0;
    uint64_t attn_reduced_hbm = 0;
    uint64_t ffn_partial_hbm = 0;
    uint64_t ffn_reduced_hbm = 0;
};

struct Dsv41LayerTiming {
    double attn_plan_us = 0.0;
    double ar_attn_us = 0.0;
    double ffn_plan_us = 0.0;
    double ar_ffn_us = 0.0;
    double post_ffn_us = 0.0;
    double total_us() const { return attn_plan_us + ar_attn_us + ffn_plan_us + ar_ffn_us + post_ffn_us; }
};

struct Dsv41OverlapTiming {
    double mme_shared_only_us = 0.0;
    double tpc_fp4_moe_only_us = 0.0;
    double overlapped_ffn_us = 0.0;
    double sequential_sum_us() const { return mme_shared_only_us + tpc_fp4_moe_only_us; }
    double overlap_gain_us() const { return sequential_sum_us() - overlapped_ffn_us; }
    double hidden_pct() const {
        const double smaller = std::min(mme_shared_only_us, tpc_fp4_moe_only_us);
        return smaller > 1e-6 ? (100.0 * overlap_gain_us() / smaller) : 0.0;
    }
};

struct Dsv41DecodeConfig {
    uint32_t R = 6;
    uint32_t kv_tile_w = 1024;
    uint32_t n_kv_tiles = 1;
    uint32_t kv_cache_cap = 2048;
    uint32_t kv_batch = 1;
    uint32_t max_rope_seq = 8192;
    uint32_t rank = 0;
    uint32_t world_size = 4;
    uint32_t n_layers = 1;
    bool use_hot_tp4 = false;
    bool p_is_fp8 = false;
    bool include_attn_hc_post = true;
    std::string desc_dir;
    std::vector<std::string> tpc_dirs;
};

struct Dsv41SyntheticModel {
    DeviceMem dense_arena;
    DeviceMem fp4_arena;
    Ep4wModelWeights weights;
    uint64_t total_bytes = 0;
};

// Exact 256-entry u32 FP4 LUT matching `experts_fp4/fast/layout.py:lut()`.
std::array<uint32_t, 256> build_fp4_lut();

// Precomputes RoPE cos/sin tables [max_seq, 32] F32.
void build_rope_tables(uint32_t max_seq, float rope_theta, std::vector<float>& cos_out, std::vector<float>& sin_out);

// Allocates a realistic-sized HBM synthetic DeepSeek-V4.1-Flash weight set for silicon benchmarking without `.ep4w`.
Dsv41SyntheticModel create_synthetic_weights(DirectRuntime& rt,
                                             uint32_t n_layers,
                                             uint32_t rank,
                                             uint32_t world_size,
                                             bool include_hot_tp4 = false,
                                             bool share_fp4_across_layers = true);

class Dsv41DecodeEngine {
public:
    Dsv41DecodeEngine(DirectRuntime& rt,
                      const Dsv41DecodeConfig& cfg,
                      const Ep4wModelWeights& weights);

    const Dsv41DecodeConfig& config() const { return cfg_; }
    const DecodeSramLayout& sram() const { return sram_; }
    const Dsv41MmeTemplates& mme() const { return mme_; }

    void init_state(const std::vector<uint16_t>& x_res_bf16,
                    const std::vector<int32_t>& rope_pos,
                    const std::vector<int32_t>& kv_slots);

    // Upload separate Attn and FFN Hyper-Connection mix tensors directly into persistent SRAM slots.
    // Note DSv4.1 mHC ordering: ffn_pre is the `pre` vector emitted by `hc_attn_mixes` (golden `attn_hc_pre.f32.bin`)!
    void set_hc_mixes(const std::vector<float>& attn_pre,
                      const std::vector<float>& attn_post,
                      const std::vector<float>& attn_comb,
                      const std::vector<float>& ffn_pre,
                      const std::vector<float>& ffn_post,
                      const std::vector<float>& ffn_comb);

    std::vector<uint16_t> download_x_res();
    std::vector<uint16_t> download_attn_out();
    std::vector<uint16_t> download_ffn_out();
    std::vector<uint16_t> download_attn_reduced();
    std::vector<uint16_t> download_ffn_reduced();
    void upload_attn_reduced(const std::vector<uint16_t>& buf);
    void upload_ffn_reduced(const std::vector<uint16_t>& buf);

    // Stage-by-stage SRAM / KV-cache inspection helpers for golden parity verification
    std::vector<uint16_t> download_sram_x_norm();
    std::vector<uint16_t> download_sram_qa_kv();
    std::vector<uint16_t> download_sram_qb();
    std::vector<uint16_t> download_sram_q_rope();
    std::vector<uint16_t> download_sram_mla_o();
    std::vector<uint16_t> download_kv_cache_prefix(uint32_t layer_idx, uint32_t n_rows);
    std::vector<float> download_sram_router_logits();
    std::vector<int32_t> download_sram_topk_idx();
    std::vector<float> download_sram_topk_w();

    // Granular single-plan runners (for stage-by-stage parity dumps & debugging)
    double run_plan_attn(uint32_t layer_idx);
    double run_plan_ffn(uint32_t layer_idx);
    double run_plan_post_ffn(uint32_t layer_idx);
    // Run isolated Shared-Expert-only or Routed-MoE-only FFN on current SRAM x_res (include_hc_post=false) -> comm_ffn_send_.
    std::vector<uint16_t> run_isolated_shared_ffn(uint32_t layer_idx);
    std::vector<uint16_t> run_isolated_routed_ffn(uint32_t layer_idx);

    void patch_step(const Dsv41StepPatch& patch);
    Dsv41LayerTiming run_layer(uint32_t layer_idx, DirectHcclBridge* hccl = nullptr);
    Dsv41LayerTiming run_all_layers(DirectHcclBridge* hccl = nullptr);
    Dsv41OverlapTiming measure_ffn_overlap(uint32_t layer_idx = 0, int warmup = 5, int iters = 30);

    uint64_t x_res_hbm() const { return x_res_hbm_.addr(); }
    uint64_t attn_partial_hbm() const { return comm_attn_send_.addr(); }
    uint64_t attn_reduced_hbm() const { return comm_attn_recv_.addr(); }
    uint64_t ffn_partial_hbm() const { return comm_ffn_send_.addr(); }
    uint64_t ffn_reduced_hbm() const { return comm_ffn_recv_.addr(); }
    uint64_t kv_cache_hbm(uint32_t layer_idx) const {
        return kv_cache_.addr() + uint64_t(layer_idx) * kv_layer_bytes_;
    }

private:
    DirectRuntime& rt_;
    Dsv41DecodeConfig cfg_;
    DecodeSramLayout sram_;
    KernelRegistry kernels_;
    Dsv41MmeTemplates mme_;
    const Ep4wModelWeights& weights_;

    // Persistent cross-HCCL buffers in HBM (100% immune to libhcl.so / SCAL SRAM scratchpad reuse!):
    DeviceMem x_res_hbm_;         // BF16 [5120, 4, R]
    DeviceMem attn_hc_pre_hbm_;   // F32  [4, R]
    DeviceMem attn_hc_post_hbm_;  // F32  [4, R]
    DeviceMem attn_hc_comb_hbm_;  // F32  [4, 4, R]
    DeviceMem ffn_hc_pre_hbm_;    // F32  [4, R]
    DeviceMem ffn_hc_post_hbm_;   // F32  [4, R]
    DeviceMem ffn_hc_comb_hbm_;   // F32  [4, 4, R]
    DeviceMem rope_pos_hbm_;      // I32  [R]
    DeviceMem kv_slots_hbm_;      // I32  [2, R]
    DeviceMem fp4_lut_hbm_;       // U32  [256]

    DeviceMem rope_cos_;        // F32 [32, max_rope_seq]
    DeviceMem rope_sin_;        // F32 [32, max_rope_seq]
    DeviceMem kv_cache_;        // BF16 [512, kv_cache_cap, kv_batch] x n_layers
    uint64_t kv_layer_bytes_ = 0;
    DeviceMem comm_attn_send_;  // BF16 [5120, R]
    DeviceMem comm_attn_recv_;  // BF16 [5120, R]
    DeviceMem comm_ffn_send_;   // BF16 [5120, R]
    DeviceMem comm_ffn_recv_;   // BF16 [5120, R]
    DeviceMem dummy_hot_map_;   // I32 [384] filled with -1

    std::vector<Dsv41LayerPlans> layers_;

    std::unique_ptr<DirectPlan> build_plan_attn(uint32_t layer_idx, const LayerWeights& lw);
    std::unique_ptr<DirectPlan> build_plan_ffn_decode(uint32_t layer_idx,
                                                      const LayerWeights& lw,
                                                      bool enable_shared,
                                                      bool enable_routed,
                                                      bool include_hc_post);
    std::unique_ptr<DirectPlan> build_plan_post_ffn(uint32_t layer_idx);
};

// Prefill FFN + 45 MiB RMW-SRAM MoE Runner (Tp in {512, 1024, 2048, 4096}).
struct Dsv41PrefillConfig {
    uint32_t Tp = 1024;
    uint32_t proj_tile = 512;
    uint32_t q_tile = 128;
    uint32_t kv_tile = 1024;
    uint32_t moe_cap = 256;
    bool p_is_fp8 = false;
    std::string desc_dir;
    std::vector<std::string> tpc_dirs;
};

struct Dsv41PrefillTiming {
    double shared_ffn_us = 0.0;
    double moe_tile_us = 0.0;
    double total_layer_ffn_us = 0.0;
    double tokens_per_sec = 0.0;
};

class Dsv41PrefillFfnRunner {
public:
    Dsv41PrefillFfnRunner(DirectRuntime& rt,
                          const Dsv41PrefillConfig& cfg,
                          const LayerWeights& lw);

    const PrefillSramLayout& sram() const { return sram_; }
    Dsv41PrefillTiming run_ffn_layer(uint32_t n_moe_tiles = 4, DirectHcclBridge* hccl = nullptr);

private:
    DirectRuntime& rt_;
    Dsv41PrefillConfig cfg_;
    PrefillSramLayout sram_;
    KernelRegistry kernels_;
    Dsv41MmeTemplates mme_;

    DeviceMem x_res_hbm_;
    DeviceMem hc_pre_hbm_;
    DeviceMem ffn_out_hbm_;
    DeviceMem ffn_recv_hbm_;
    DeviceMem moe_gu_hbm_;
    DeviceMem moe_out_hbm_;
    DeviceMem moe_xs_hbm_;
    DeviceMem moe_sw13_hbm_;

    std::unique_ptr<DirectPlan> plan_shared_;
    std::unique_ptr<DirectPlan> plan_moe_tile_;
};

}  // namespace ep4_direct
