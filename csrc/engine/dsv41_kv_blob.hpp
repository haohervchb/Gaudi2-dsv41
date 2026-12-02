// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash KV Snapshot Binary Serialization (`KV41` format) for Host-RAM Prefix Cache.
// Serializes/restores:
//   1. 40 backbone + 3 MTP sliding-window KV rings (`BF16 [ring_depth, 512]` per layer)
//   2. 4 Global Compressed KV caches (`L2, L8, L14` ratio-2 `[end_pos/2, 512]`, `L20` ratio-1 `[end_pos, 512]`)
//   3. 4 Global Indexer K caches (`L2, L8, L14` `[end_pos/2, 128]`, `L20` `[end_pos, 128]`)
//   4. 3 Ratio-2 Compressor tail states (`L2, L8, L14`: `kv_state` + `score_state` `F32 [state_len, 512]`)
//   5. Engram compressed token history tail (`I32 [min(end_pos, 4)]` + optional full tail; bit 0 of flags!)
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ep4_direct {

static constexpr char kKv41Magic[8] = {'K', 'V', '4', '1', 'E', 'P', '4', '\0'};
static constexpr uint32_t kKv41Version = 1;
static constexpr uint32_t kKv41Align = 2;  // DeepSeek-V4.1-Flash ratio-2 alignment
static constexpr uint32_t kKv41FlagEngramTail = 1u << 0;
static constexpr uint32_t kKv41FlagNoChecksum = 1u << 1;  // Trusted Host-RAM swap (skip FNV/avalanche checksum)

struct KvBlobHeader {
    char magic[8];
    uint32_t version;
    uint32_t end_pos;
    uint32_t kv_align;
    uint32_t flags;
    uint32_t n_backbone_layers;  // 40
    uint32_t n_mtp_layers;       // 3
    uint32_t window_ring_depth;  // e.g. 144 (logical ring modulo)
    uint32_t comp_state_len;     // e.g. 17
    uint32_t engram_tail_len;    // <= 4 (or full history len <= end_pos)
    uint32_t reserved0;
    uint64_t payload_bytes;
    uint64_t payload_fnv1a;
};
static_assert(sizeof(KvBlobHeader) == 64, "KvBlobHeader must be exactly 64 bytes");

struct KvSlotHostSnapshot {
    uint32_t end_pos = 0;
    uint32_t n_backbone_layers = 40;
    uint32_t n_mtp_layers = 3;
    uint32_t window_ring_depth = 144;
    uint32_t comp_state_len = 17;

    // Flat host buffers matching exact HBM per-slot layouts:
    std::vector<uint16_t> backbone_win_kv;   // [n_backbone_layers * window_ring_depth * 512]
    std::vector<uint16_t> mtp_win_kv;        // [n_mtp_layers * window_ring_depth * 512]
    std::array<std::vector<uint16_t>, 4> global_comp_kv;  // [0..2]: [end_pos/2 * 512], [3]: [end_pos * 512]
    std::array<std::vector<uint16_t>, 4> global_idx_k;    // [0..2]: [end_pos/2 * 128], [3]: [end_pos * 128]
    std::array<std::vector<float>, 3> comp_kv_state;      // [comp_state_len * 512]
    std::array<std::vector<float>, 3> comp_score_state;   // [comp_state_len * 512]
    std::vector<int32_t> engram_tail;                     // last min(end_pos, 4) compressed token IDs
};

uint64_t calc_kv_blob_bytes(uint32_t end_pos,
                            uint32_t n_backbone_layers,
                            uint32_t n_mtp_layers,
                            uint32_t window_ring_depth,
                            uint32_t comp_state_len,
                            uint32_t engram_tail_len);

// Fast 64-bit 4-lane unrolled payload checksum (> 20 GB/s; detects 1-bit flips while avoiding byte-loop stalls).
uint64_t kv_blob_checksum(const void* payload, uint64_t nbytes);

// Direct-DMA zero-copy helpers: caller writes/reads payload bytes directly at `buf + sizeof(KvBlobHeader)`.
uint64_t finalize_kv_blob_inplace(void* buf,
                                  uint64_t buf_cap,
                                  uint32_t end_pos,
                                  uint32_t n_backbone_layers,
                                  uint32_t n_mtp_layers,
                                  uint32_t window_ring_depth,
                                  uint32_t comp_state_len,
                                  uint32_t engram_tail_len,
                                  bool skip_checksum = false);

bool verify_kv_blob_header(const void* src, uint64_t src_len, KvBlobHeader& out_hdr, std::string& err);

// Serialize `snap` into `dst[0..dst_cap)`. Returns exact total bytes written (or throws on error).
uint64_t serialize_kv_blob(const KvSlotHostSnapshot& snap, void* dst, uint64_t dst_cap);

// Deserialize & checksum-verify `src[0..src_len)` into `out_snap`. Returns true on valid blob, false + `err`.
bool deserialize_kv_blob(const void* src, uint64_t src_len, KvSlotHostSnapshot& out_snap, std::string& err);

}  // namespace ep4_direct
