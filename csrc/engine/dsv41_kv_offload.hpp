// SPDX-License-Identifier: Apache-2.0
// Dynamic Paged Virtual KV + Host-RAM K6-Selective `comp_kv`-in-RAM Offload + FP8 `idx_k` Codec
// (`csrc/engine/dsv41_kv_offload.hpp`) for High-Concurrency 256K-1M DeepSeek-V4.1-Flash Serving.
//
// Exploits DeepSeek-V4.1-Flash's K6 Top-512 sparse attention:
//   - `win_kv` (10.75 MiB/slot) + `idx_k` (640 B/tok BF16 or 330 B/tok FP8) stay HBM-resident.
//   - `comp_kv` (2,560 B/tok = 80% of KV!) lives in a dynamic 2-tier Paged Virtual Pool:
//       * Hot pages reside in HBM (zero PCIe overhead when active contexts fit in HBM!).
//       * Cold pages spill transparently to NUMA-local Host RAM (~950 GiB -> up to 370M tokens!).
//   - On K6 index-source layers (L2, L8, L14, L20, L24, L28, L32, L36), ONLY the Top-512 selected
//     rows per token are gathered from Host RAM — with per-slot deduplication across the 6 speculative
//     verify rows (~80-90% overlap -> ~3.5-4.5x fewer RAM/PCIe bytes!) and multi-threaded AVX2 copy!
//   - 100% CPU-unit-testable with ZERO HPU/Synapse device access.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace ep4_direct {

struct PagedKvOffloadConfig {
    uint32_t max_batch = 16;
    uint32_t max_seq_len = 1048576;          // Every slot can grow up to 1M dynamically!
    uint32_t page_tokens = 16384;            // 16K tokens/page (8192 rows for ratio-2, 16384 for ratio-1)
    uint32_t hbm_hot_pages = 64;             // HBM hot `comp_kv` pages (64 * 16K = 1M hot tokens in HBM)
    uint64_t ram_budget_bytes = 64ull << 30; // Per-rank Host-RAM budget for cold `comp_kv` pages
    uint32_t gather_threads = 8;             // Persistent worker threads for parallel K6-selective gather
    bool fp8_idx_k = false;                  // true -> 330 B/tok FP8 idx_k; false -> 640 B/tok BF16 idx_k
};

struct K6GatherStats {
    uint32_t total_valid_refs = 0;     // Valid (non -1) entries across [n_rows, 512]
    uint32_t unique_rows = 0;          // Distinct (slot, row_idx) after spec-row deduplication
    uint32_t ram_rows_fetched = 0;     // Unique rows sourced from Host RAM pages
    uint32_t hbm_rows_hit = 0;         // Unique rows found in HBM-resident hot pages
    double gather_ms = 0.0;
};

struct KvCapacityEstimate {
    uint64_t hbm_bytes_per_1m_slot = 0;
    uint32_t max_concurrent_256k_per_pod = 0;
    uint32_t max_concurrent_512k_per_pod = 0;
    uint32_t max_concurrent_1m_per_pod = 0;
    uint64_t ram_bytes_per_1m_slot = 0;
    uint32_t max_ram_1m_slots_per_pod = 0;
};

// Compute exact active-concurrency capacity under Host-RAM `comp_kv` offload (per 4-GPU pod).
KvCapacityEstimate estimate_kv_offload_capacity(uint64_t hbm_kv_budget_bytes,
                                                uint64_t host_ram_budget_bytes_per_pod,
                                                bool fp8_idx_k,
                                                uint32_t win_slot_bytes = 11272192u);

// Exact Gaudi2 E4M3-143 (bias=7, max=240.0) per-row quantization codec for K6 `idx_k` [128] BF16 -> [128] FP8 + F32 scale.
// Compresses `idx_k` from 256 B/row (640 B/tok) -> 132 B/row (330 B/tok), 1.94x HBM reduction!
struct IdxKFp8Row {
    uint8_t codes[128];
    float scale;
};

void quantize_idx_k_bf16_to_fp8(const uint16_t* src_bf16_128, IdxKFp8Row* dst);
void dequantize_idx_k_fp8_to_bf16(const IdxKFp8Row* src, uint16_t* dst_bf16_128);
float dot_idx_q_bf16_k_fp8(const uint16_t* q_bf16_128, const IdxKFp8Row* k_fp8);

// Dynamic 2-Tier Paged Virtual `comp_kv` Manager + Multi-Threaded Deduplicated K6 Gather Engine.
class PagedKvOffloadManager {
public:
    static constexpr uint32_t kNumPools = 4u;
    static constexpr uint32_t kKvDim = 512u;
    static constexpr uint32_t kCompTileW = 512u;
    static constexpr uint64_t kRowBytes = uint64_t(kKvDim) * sizeof(uint16_t);  // 1024 B

    explicit PagedKvOffloadManager(const PagedKvOffloadConfig& cfg);
    ~PagedKvOffloadManager();
    PagedKvOffloadManager(const PagedKvOffloadManager&) = delete;
    PagedKvOffloadManager& operator=(const PagedKvOffloadManager&) = delete;

    static constexpr uint32_t pool_ratio(uint32_t pool_idx) { return (pool_idx < 3u) ? 2u : 1u; }
    uint32_t page_rows(uint32_t pool_idx) const { return cfg_.page_tokens / pool_ratio(pool_idx); }
    const PagedKvOffloadConfig& config() const { return cfg_; }

    // Page placement state for one logical 16K-token page of a slot.
    struct PageEntry {
        int32_t hbm_page_id = -1;   // >= 0 iff currently resident in HBM hot page pool
        int32_t ram_page_id = -1;   // >= 0 iff backed in Host RAM page pool
        uint64_t last_touch = 0;    // Monotonic LRU clock
    };

    // Ensure slot has virtual page entries covering `n_tokens` (allocates HBM hot page if available, else RAM page!).
    // Returns false iff BOTH HBM and RAM page budgets are exhausted.
    bool ensure_capacity(int32_t slot_id, uint32_t n_tokens);

    // Demote a slot's cold HBM hot page to Host RAM (returns freed `hbm_page_id`, or -1 if none eligible).
    int32_t evict_lru_hbm_page(int32_t protected_slot = -1, int32_t* out_victim_slot = nullptr, uint32_t* out_victim_lp = nullptr);

    // Write compressed KV rows `[row_start .. row_start + n_rows)` into a slot's Host-RAM backing pages for `pool_idx`.
    // Automatically allocates RAM backing pages on demand if needed.
    void write_ram_rows(int32_t slot_id,
                        uint32_t pool_idx,
                        uint32_t row_start,
                        const uint16_t* src_bf16,
                        uint32_t n_rows);

    // Read a contiguous slice of compressed KV rows from a slot's Host-RAM backing pages (for KV41 export / tests).
    bool read_ram_rows(int32_t slot_id,
                       uint32_t pool_idx,
                       uint32_t row_start,
                       uint16_t* dst_bf16,
                       uint32_t n_rows) const;

    // Query page placement for `(slot_id, logical_page)`.
    PageEntry get_page_entry(int32_t slot_id, uint32_t logical_page) const;
    bool slot_has_ram_only_pages(int32_t slot_id) const;
    uint32_t slot_allocated_tokens(int32_t slot_id) const;

    // Release all HBM & Host-RAM pages owned by `slot_id` back to the free pools.
    void free_slot(int32_t slot_id);

    // Multi-threaded K6-selective gather from Host-RAM `comp_kv` pages into flat `[n_rows, 512, 512]` BF16 +
    // `[n_rows, 512]` BF16 mask (`0.0` valid, `-inf` for `-1`/OOB). Uses inline zero-wakeup path for small decode
    // batches (`n_rows <= 8`) and persistent worker pool for large batches.
    K6GatherStats gather_k6_selected_mt(uint32_t pool_idx,
                                        std::span<const int32_t> row_slot_ids,
                                        const int32_t* idx_topk,
                                        uint16_t* dst_sel_kv_bf16,
                                        uint16_t* dst_sel_mask_bf16);

    // Multi-threaded K6-selective gather + exact static 0.25x Gaudi2 E4M3-143 FP8 quantization directly into
    // `[n_rows, 512, 512]` uint8 FP8 + `[n_rows, 512]` BF16 mask (matches `direct_prefill_moe` Mode 7 `0.25f`
    // bit-for-bit via 64 KiB L1-resident LUT -> populates `pf.sel_kv_f8_hbm` on only 8/38 index-source layers!).
    K6GatherStats gather_k6_selected_fp8_mt(uint32_t pool_idx,
                                            std::span<const int32_t> row_slot_ids,
                                            const int32_t* idx_topk,
                                            uint8_t* dst_sel_kv_fp8,
                                            uint16_t* dst_sel_mask_bf16);

    // Compact deduplicated gather for PCIe-minimal transfers:
    // Gathers ONLY the unique `(slot, row_idx)` rows into `dst_unique_kv_bf16` (`[n_unique, 512]` BF16) and writes
    // `[n_rows, 512]` int32 remap indices (`-1` if masked, else `[0 .. n_unique-1]`) into `dst_remap`.
    // Cuts PCIe H2D volume ~3.5-4.5x on speculative decode (R=6 per slot)!
    K6GatherStats gather_k6_unique_mt(uint32_t pool_idx,
                                      std::span<const int32_t> row_slot_ids,
                                      const int32_t* idx_topk,
                                      uint16_t* dst_unique_kv_bf16,
                                      uint32_t max_unique_rows,
                                      int32_t* dst_remap);

    // Telemetry
    uint32_t used_hbm_pages() const;
    uint32_t total_hbm_pages() const { return cfg_.hbm_hot_pages; }
    uint32_t used_ram_pages() const;
    uint32_t max_ram_pages() const { return max_ram_pages_; }
    uint64_t ram_bytes_used() const;

private:
    struct RamPage {
        // 4 pools packed contiguously: pool 0..2 (page_tokens/2 rows each) + pool 3 (page_tokens rows)
        // Total rows = 2.5 * page_tokens -> for page_tokens=16384: 40,960 rows * 1024 B = 40.0 MiB/page!
        std::unique_ptr<uint16_t[]> data;
        std::array<size_t, kNumPools> pool_elem_off{};
    };

    int32_t alloc_ram_page_locked();
    void ensure_ram_backing_locked(PageEntry& pe);
    const uint16_t* ram_row_ptr_unlocked(int32_t ram_page_id, uint32_t pool_idx, uint32_t row_in_page) const;

    PagedKvOffloadConfig cfg_;
    uint32_t max_pages_per_slot_ = 0;
    uint32_t max_ram_pages_ = 0;
    uint64_t ram_page_bytes_ = 0;
    std::array<size_t, kNumPools> pool_elem_off_{};
    size_t total_page_elems_ = 0;

    mutable std::mutex mu_;
    uint64_t lru_clock_ = 1;
    std::vector<int32_t> free_hbm_pages_;
    std::vector<int32_t> free_ram_pages_;
    std::vector<RamPage> ram_pages_;
    std::vector<std::vector<PageEntry>> slot_tables_;  // [max_batch][n_pages]

    // Persistent worker pool for zero-spawn-latency parallel K6 gathers
    struct WorkerPool;
    std::unique_ptr<WorkerPool> workers_;
};

}  // namespace ep4_direct
