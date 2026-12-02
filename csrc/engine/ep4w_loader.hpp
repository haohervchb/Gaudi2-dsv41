// SPDX-License-Identifier: Apache-2.0
// Zero-copy mmap reader & async HBM streaming loader for pre-packed DeepSeek-V4.1-Flash `.ep4w` rank files.
// Matches `python/packer/pack_weights.py` and `python/packer/direct_pack_loader.py` exact binary format (magic "EP4W0001", version 1).
#pragma once

#include "direct_runtime.hpp"

#include <synapse_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ep4_direct {

static constexpr char kEp4wMagic[8] = {'E', 'P', '4', 'W', '0', '0', '0', '1'};
static constexpr uint32_t kEp4wVersion = 1;
static constexpr uint64_t kEp4wHeaderSize = 64;
static constexpr uint64_t kEp4wAlign = 4096;

struct Ep4wHeader {
    char magic[8];
    uint64_t manifest_offset;
    uint64_t manifest_len;
    uint64_t data_offset;
    uint64_t data_nbytes;
    uint32_t version;
    uint32_t flags;
    uint32_t rank;
    uint32_t world_size;
    uint64_t reserved;
};
static_assert(sizeof(Ep4wHeader) == 64, "Ep4wHeader must be exactly 64 bytes");

struct Ep4wTensorEntry {
    std::string name;
    std::string dtype_str;
    DType dtype = DType::U8;
    std::vector<int64_t> shape;
    uint64_t offset = 0;  // relative to header.data_offset, 4096-byte aligned
    uint64_t nbytes = 0;

    uint64_t numel() const {
        if (shape.empty()) return 0;
        uint64_t n = 1;
        for (int64_t d : shape) n *= static_cast<uint64_t>(d);
        return n;
    }
};

struct Ep4wEngramTableMeta {
    std::string name;
    uint32_t layer_id = 0;
    std::string file;
    std::string scale_file;
    std::string shm_json;
    uint64_t rows = 0;
    uint64_t weight_offset = 0;
    std::vector<int64_t> weight_shape;
    uint64_t scale_offset = 0;
    std::vector<int64_t> scale_shape;
};

struct Ep4wManifest {
    std::string format;
    uint32_t version = 1;
    uint32_t rank = 0;
    uint32_t world_size = 4;
    uint64_t align = 4096;
    uint64_t data_offset = 0;
    uint64_t data_nbytes = 0;
    uint32_t tp_size = 4;
    uint32_t ep_size = 4;
    uint32_t n_layers = 40;
    uint32_t packed_layers = 40;
    uint32_t n_mtp_layers = 3;
    uint32_t n_routed_experts = 384;
    uint32_t n_local_experts = 96;
    uint32_t experts_start_idx = 0;
    uint32_t mtp_n_routed_experts = 128;
    uint32_t mtp_n_local_experts = 32;
    uint32_t mtp_experts_start_idx = 0;
    uint32_t hot_top_r = 0;
    uint32_t draft_vocab_n = 32768;
    uint32_t vocab_size = 129280;
    std::array<uint32_t, 2> head_vocab_slice = {0, 32320};
    std::vector<Ep4wEngramTableMeta> engram_tables;
    std::vector<Ep4wTensorEntry> tensors;
};

// Lightweight typed view pointing to either an HBM virtual address (after load_to_hbm) or a relative offset.
struct TensorView {
    uint64_t addr = 0;
    uint64_t nbytes = 0;
    DType dtype = DType::U8;
    std::vector<int64_t> shape;

    bool valid() const { return addr != 0 && nbytes != 0; }
    int64_t dim(size_t i) const { return i < shape.size() ? shape[i] : 0; }
};

struct Fp8WeightView {
    TensorView w;              // F8 [out_features, in_features] or [groups, out_per_group, in_features]
    TensorView s;              // F32 linear column/output scales
    TensorView s_interleaved;  // F32 pre-interleaved [even 64, odd 64] per 128 cols (for zero-shuffle TPC dequant)
    uint32_t groups = 1;
    uint32_t out_features = 0;
    uint32_t in_features = 0;

    bool valid() const { return w.valid() && s.valid(); }
    // Address of group g's F8 weight matrix (for wo_a [2, 1024, 4096]).
    uint64_t group_w_addr(uint32_t g) const {
        return w.addr + uint64_t(g) * uint64_t(out_features) * uint64_t(in_features);
    }
};

struct Fp4BankView {
    TensorView pk13;  // U8 [E, 2*I, H/2]
    TensorView st13;  // U8 [E, (2*I)/32, S_st13, W_st13]
    TensorView rs13;  // F32 [E, 2*I]
    TensorView pk2;   // U8 [E, H, I/2]
    TensorView st2;   // U8 [E, H/32, S_st2, W_st2]
    TensorView rs2;   // F32 [E, H]
    TensorView map;   // I32 [384] (hot bank only: -1 cold, 0..R_hot-1 hot)

    uint32_t n_experts = 0;
    uint32_t inter_dim = 0;    // 2304 for EP4 local; 512 or 768 for Hot-Expert TP4
    uint32_t hidden_dim = 0;   // 5120
    uint32_t s13_splits = 0;
    uint32_t s13_width = 0;
    uint32_t s2_splits = 0;
    uint32_t s2_width = 0;
    int32_t start_idx = 0;

    bool valid() const {
        return pk13.valid() && st13.valid() && rs13.valid() && pk2.valid() && st2.valid() && rs2.valid();
    }
};

struct LayerWeights {
    uint32_t layer_id = 0;

    // RMSNorm & attention metadata
    TensorView attn_norm;
    TensorView ffn_norm;
    TensorView q_norm;
    TensorView kv_norm;
    TensorView attn_sink;  // F32 [16]

    // 4-stream Hyper-Connections
    TensorView hc_attn_base;   // F32 [24]
    TensorView hc_attn_fn;     // F32 [24, 20480]
    TensorView hc_attn_scale;  // F32 [3]
    TensorView hc_ffn_base;    // F32 [24]
    TensorView hc_ffn_fn;      // F32 [24, 20480]
    TensorView hc_ffn_scale;   // F32 [3]

    // Pre-folded TP4-sharded FP8 dense weights
    Fp8WeightView qa_kv;       // [1792, 5120] (1280 q_a + 512 kv_a)
    Fp8WeightView qb;          // [8192, 1280] or [12288, 1280] on index source layers
    Fp8WeightView wo_a;        // [2, 1024, 4096]
    Fp8WeightView wo_b;        // [5120, 2048]
    Fp8WeightView w13;         // [1152, 5120] (TP4 shared expert I=576 -> gate 576 + up 576)
    Fp8WeightView w2;          // [5120, 576]
    Fp8WeightView engram_wkv;  // optional (L1, L14)

    // Router
    TensorView gate_weight;  // BF16 [384, 5120]
    TensorView gate_bias;    // F32  [384]

    // Optional sparse indexer / KV compressor / Engram
    TensorView comp_norm;
    TensorView comp_wkv;
    TensorView comp_wgate;
    TensorView idx_weights_proj;
    TensorView idx_wk;
    TensorView idx_k_norm;
    TensorView engram_q;
    TensorView engram_k;

    // FP4 Routed Experts (EP4 local 96/card + optional Top-32 Hot-Expert TP4)
    Fp4BankView fp4;
    Fp4BankView hot_fp4;

    bool has_hot_fp4() const { return hot_fp4.valid() && hot_fp4.map.valid(); }
    bool has_indexer() const { return qb.valid() && qb.out_features > 8192; }
};

struct MtpWeights {
    uint32_t stage_id = 0;
    LayerWeights block;  // Same attn/ffn/fp4 structure (MTP attn unsharded, MTP shared TP4, 32 local FP4 experts)
    TensorView main_norm;
    TensorView main_proj;
    Fp8WeightView f8_main_proj;
    TensorView norm;
    TensorView confidence_proj;
    TensorView markov_embed;
    TensorView markov_head;
};

struct EmbedWeights {
    TensorView embed;       // BF16 [129280, 5120]
    TensorView final_norm;  // BF16 [5120]
};

struct LmHeadWeights {
    TensorView weight;  // BF16 [32320, 5120]
    uint32_t vocab_size = 129280;
    uint32_t part_vocab_size = 32320;
};

struct DraftHeadWeights {
    TensorView weight;         // BF16 [32768, 5120]
    TensorView vocab_ids;      // I32  [32768]
    TensorView markov_weight;  // BF16 [32768, 256]
    uint32_t draft_vocab_n = 32768;
};

struct Ep4wModelWeights {
    uint32_t rank = 0;
    uint32_t world_size = 4;
    EmbedWeights embed;
    LmHeadWeights lm_head;
    DraftHeadWeights draft_head;
    std::vector<LayerWeights> layers;  // L0 .. L39
    std::vector<MtpWeights> mtp;       // MTP0 .. MTP2
    std::unordered_map<std::string, TensorView> by_name;

    const TensorView* find(const std::string& name) const {
        auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &it->second;
    }
};

struct Ep4wLoadStats {
    std::string path;
    uint32_t rank = 0;
    uint32_t world_size = 4;
    uint64_t total_bytes = 0;
    double total_gib = 0.0;
    double elapsed_s = 0.0;
    double effective_gbps = 0.0;
    size_t tensors_loaded = 0;
    size_t layers_loaded = 0;
    size_t hot_layers_loaded = 0;
    size_t mtp_layers_loaded = 0;
};

struct Ep4wHbmResident {
    DeviceMem hbm_arena;
    Ep4wModelWeights weights;
    Ep4wLoadStats stats;
};

struct Ep4wVerifyReport {
    bool ok = false;
    uint64_t file_size = 0;
    uint64_t data_nbytes = 0;
    size_t tensor_count = 0;
    size_t backbone_layers = 0;
    size_t hot_layers = 0;
    size_t mtp_layers = 0;
    uint64_t dense_bytes = 0;
    uint64_t fp8_bytes = 0;
    uint64_t fp4_bytes = 0;
    uint64_t hot_bytes = 0;
    uint64_t sample_fnv1a = 0;
    std::string summary;
};

class Ep4wLoader {
public:
    explicit Ep4wLoader(const std::string& path, bool sequential_hint = true);
    ~Ep4wLoader();
    Ep4wLoader(const Ep4wLoader&) = delete;
    Ep4wLoader& operator=(const Ep4wLoader&) = delete;

    const std::string& path() const { return path_; }
    const Ep4wHeader& header() const { return header_; }
    const Ep4wManifest& manifest() const { return manifest_; }
    uint64_t file_size() const { return file_size_; }

    bool has(const std::string& name) const;
    const Ep4wTensorEntry* find_entry(const std::string& name) const;
    // Zero-copy pointer into mmap payload for `name` (valid while Ep4wLoader lives).
    const void* host_ptr(const std::string& name) const;

    // 100% CPU-only validation (no HPU calls): checks header, manifest, alignment, shapes, bounds, and optional spot FNV-1a.
    Ep4wVerifyReport verify_cpu(bool sample_payload_checksum = true) const;

    // Build typed model weight views using `base_addr + entry.offset` (or custom name->addr map).
    Ep4wModelWeights build_weight_views(uint64_t arena_base) const;
    Ep4wModelWeights build_weight_views_from_map(const std::unordered_map<std::string, uint64_t>& addrs) const;

    // Stream ENTIRE rank pack (or compact non-hot subset when `load_hot_fp4 == false`, saving ~5.63 GiB HBM!)
    // directly into a single contiguous HBM arena via 4-thread double-buffered pread() overlapped with async H2D DMA.
    Ep4wHbmResident load_to_hbm(synDeviceId dev_id,
                                size_t staging_chunk_mib = 64,
                                bool verbose = true,
                                bool load_hot_fp4 = true) const;

    // Stream only tensors whose names start with any prefix in `prefixes` (e.g. {"embed.", "layers.0."})
    // into a compact 4096-byte-aligned HBM arena for fast 1-layer silicon bring-up (< 0.5 s).
    Ep4wHbmResident load_subset_to_hbm(synDeviceId dev_id,
                                       const std::vector<std::string>& prefixes,
                                       size_t staging_chunk_mib = 64,
                                       bool verbose = true) const;

    // CPU-only helper: writes a spec-exact miniature `.ep4w` file for self-testing header/TOC/view parsing.
    static void write_synthetic_ep4w(const std::string& out_path,
                                     uint32_t rank = 0,
                                     uint32_t world_size = 4,
                                     uint32_t n_layers = 2,
                                     bool include_hot = true);

private:
    std::string path_;
    int fd_ = -1;
    void* mapped_ = nullptr;
    uint64_t file_size_ = 0;
    Ep4wHeader header_{};
    Ep4wManifest manifest_{};
    std::unordered_map<std::string, size_t> index_;

    void close_mmap() noexcept;
};

}  // namespace ep4_direct
