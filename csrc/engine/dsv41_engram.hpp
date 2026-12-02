// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 DeepSeek-V4.1-Flash Engram N-Gram Hasher & Host Table Store (Layers 1 & 14).
// Zero Python/PyTorch/tokenizer dependency: reads pre-packed `engram.{token_map,primes,offsets,multipliers}`
// directly from `.ep4w` and gathers 264-byte FP8+E8M0 rows via ::pread() from `/dev/shm/dsv41_engram_l1.tbl`
// or checkpoint safetensors files.
#pragma once

#include "ep4w_loader.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace ep4_direct {

struct EngramDims {
    static constexpr uint32_t kNumLayers = 2;  // 0 -> L1, 1 -> L14
    static constexpr uint32_t kMaxNgram = 4;
    static constexpr uint32_t kNumHeads = 8;
    static constexpr uint32_t kHashCols = (kMaxNgram - 1) * kNumHeads;  // 24
    static constexpr uint32_t kHeadDim = 256;
    static constexpr uint32_t kScaleBytes = 8;                           // 256 / 32
    static constexpr uint32_t kPackedRowBytes = kHeadDim + kScaleBytes;  // 264
    static constexpr uint32_t kConcatDim = kHashCols * kHeadDim;         // 6144
    static constexpr uint32_t kWkvOutDim = 5 * 5120;                     // 25600
    static constexpr int32_t kPadTokenId = 2;
    static constexpr int32_t kDeadToken = -1;
};

// Exact 256-entry HW LUT for `direct_engram_decode` (`small_vlm = 1`):
//   lo16 = bf16_bits(ieee_e4m3fn[b]) with NaN (0x7f, 0xff) -> 0
//   hi16 = bf16_bits(2^(b - 127))    for 1 <= b <= 254, else 0
std::array<int32_t, 256> build_engram_lut();

// Exact C++20 port of `engine_snap/engram.py:NgramHashState`.
class EngramHasher {
public:
    EngramHasher() = default;

    void init(std::span<const int32_t> token_map,
              std::span<const int64_t> primes,
              std::span<const int64_t> offsets,
              std::span<const int64_t> multipliers);

    void init_from_ep4w(const Ep4wLoader& loader);

    bool initialized() const { return !token_map_.empty(); }
    int32_t pad_id() const { return pad_id_; }
    uint32_t vocab_size() const { return static_cast<uint32_t>(token_map_.size()); }

    int32_t compress_token(int32_t token_id) const {
        if (token_id < 0 || static_cast<size_t>(token_id) >= token_map_.size()) {
            return EngramDims::kDeadToken;
        }
        return token_map_[static_cast<size_t>(token_id)];
    }

    // Compute exact 24 row indices for `(layer_hash_idx in {0, 1}, pos)` given a slot's compressed history.
    // `compressed_history[p]` must contain `compress_token(tok_at_p)` for `max(0, pos-3) .. pos`.
    void hash_position(uint32_t layer_hash_idx,
                       std::span<const int32_t> compressed_history,
                       int32_t pos,
                       std::array<int64_t, EngramDims::kHashCols>& out_ids) const;

    // Convenience batch helper: records `tokens[0..n)` at `[start_pos .. start_pos+n)` in `compressed_history`,
    // and fills `out_ids[i * 24 .. (i+1)*24)` for `layer_hash_idx in {0, 1}`.
    void update_and_hash(uint32_t layer_hash_idx,
                         std::vector<int32_t>& compressed_history,
                         int32_t start_pos,
                         std::span<const int32_t> tokens,
                         std::vector<int64_t>& out_ids) const;

private:
    std::vector<int32_t> token_map_;
    int32_t pad_id_ = 0;
    std::array<std::array<std::array<int64_t, EngramDims::kNumHeads>, EngramDims::kMaxNgram - 1>,
               EngramDims::kNumLayers>
        primes_{};
    std::array<std::array<int64_t, EngramDims::kHashCols>, EngramDims::kNumLayers> offsets_{};
    std::array<std::array<int64_t, EngramDims::kMaxNgram>, EngramDims::kNumLayers> multipliers_{};
};

// Host backing table reader: 4-thread persistent-pool `::pread()` + per-thread L2 cache
// (zero cold-PTE minor page faults & zero `mmap_lock` contention on 101 GB safetensors;
// set `EP4_DIRECT_ENGRAM_MMAP=1` to force legacy read-only mmap).
class EngramHostStore {
public:
    EngramHostStore();
    ~EngramHostStore();
    EngramHostStore(const EngramHostStore&) = delete;
    EngramHostStore& operator=(const EngramHostStore&) = delete;

    // Open L1 and L14 tables using optional `engram_l1_json` (prefers `/dev/shm/dsv41_engram_l1.tbl`)
    // and `.ep4w` manifest `engram_tables` fallback. Does not throw if backing files are absent
    // (marks that layer unavailable and fills zeros so CPU-only/synthetic tests work cleanly).
    void open_from_manifest(const Ep4wManifest& manifest, const std::string& engram_l1_json = "");

    // Check sampled OS page-cache residency and prewarm any cold Engram tables asynchronously
    // (called on rank 0 when EP4_DIRECT_ENGRAM_PREWARM != "0" so post-reboot decode never hits cold NVMe page faults).
    void ensure_page_cache_warm(bool blocking = false);

    bool layer_available(uint32_t layer_hash_idx) const {
        return layer_hash_idx < EngramDims::kNumLayers && tables_[layer_hash_idx].weight_fd >= 0;
    }

    const std::string& layer_path(uint32_t layer_hash_idx) const {
        return tables_[layer_hash_idx].weight_path;
    }

    // Gather `row_ids.size()` rows (each 256 u8 FP8 + 8 u8 E8M0 = 264 bytes) into `dst_packed`.
    // `dst_packed` must have size >= row_ids.size() * 264.
    void gather_packed(uint32_t layer_hash_idx,
                       std::span<const int64_t> row_ids,
                       uint8_t* dst_packed) const;

    void close() noexcept;

private:
    struct TableHandle {
        std::string weight_path;
        std::string scale_path;
        int weight_fd = -1;
        int scale_fd = -1;
        const uint8_t* weight_map = nullptr;
        const uint8_t* scale_map = nullptr;
        size_t weight_map_len = 0;
        size_t scale_map_len = 0;
        uint64_t rows = 0;
        uint64_t weight_offset = 0;
        uint64_t scale_offset = 0;
    };

    std::array<TableHandle, EngramDims::kNumLayers> tables_{};

    struct GatherPool;
    mutable std::once_flag gather_pool_once_{};
    mutable std::unique_ptr<GatherPool> gather_pool_;

    GatherPool& ensure_gather_pool() const;
    bool try_open_l1_shm_json(const std::string& json_path, TableHandle& dst);
    bool try_open_meta(const Ep4wEngramTableMeta& meta, TableHandle& dst);
};

}  // namespace ep4_direct
