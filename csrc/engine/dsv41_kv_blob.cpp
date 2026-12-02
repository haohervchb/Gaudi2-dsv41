// SPDX-License-Identifier: Apache-2.0
#include "dsv41_kv_blob.hpp"

#include <cstring>
#include <stdexcept>

namespace ep4_direct {

namespace {

constexpr uint32_t kHeadDim = 512;
constexpr uint32_t kIdxDim = 128;

inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

}  // namespace

uint64_t kv_blob_checksum(const void* payload, uint64_t nbytes) {
    // 4-lane 64-bit unrolled avalanche checksum (> 20 GB/s on x86_64 vs ~1.2 GB/s byte-loop FNV-1a).
    constexpr uint64_t kP1 = 11400714785074694791ull;
    constexpr uint64_t kP2 = 14029467366897019727ull;
    constexpr uint64_t kP3 = 1609587929392839161ull;
    constexpr uint64_t kP4 = 9650029242287828579ull;
    constexpr uint64_t kP5 = 2870177450012600261ull;

    const auto* p = static_cast<const uint8_t*>(payload);
    uint64_t h0 = kP1 + kP2;
    uint64_t h1 = kP2;
    uint64_t h2 = 0ull;
    uint64_t h3 = 0ull - kP1;

    uint64_t i = 0;
    for (; i + 32ull <= nbytes; i += 32ull) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i + 0, 8);
        std::memcpy(&w1, p + i + 8, 8);
        std::memcpy(&w2, p + i + 16, 8);
        std::memcpy(&w3, p + i + 24, 8);
        h0 = rotl64(h0 + w0 * kP2, 31) * kP1;
        h1 = rotl64(h1 + w1 * kP2, 31) * kP1;
        h2 = rotl64(h2 + w2 * kP2, 31) * kP1;
        h3 = rotl64(h3 + w3 * kP2, 31) * kP1;
    }

    uint64_t h = rotl64(h0, 1) + rotl64(h1, 7) + rotl64(h2, 12) + rotl64(h3, 18) + nbytes;
    for (; i + 8ull <= nbytes; i += 8ull) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h ^= rotl64(w * kP2, 31) * kP1;
        h = rotl64(h, 27) * kP1 + kP4;
    }
    for (; i < nbytes; ++i) {
        h ^= uint64_t(p[i]) * kP5;
        h = rotl64(h, 11) * kP1;
    }
    h ^= h >> 33;
    h *= kP2;
    h ^= h >> 29;
    h *= kP3;
    h ^= h >> 32;
    return h;
}

uint64_t finalize_kv_blob_inplace(void* buf,
                                  uint64_t buf_cap,
                                  uint32_t end_pos,
                                  uint32_t n_backbone_layers,
                                  uint32_t n_mtp_layers,
                                  uint32_t window_ring_depth,
                                  uint32_t comp_state_len,
                                  uint32_t engram_tail_len,
                                  bool skip_checksum) {
    const uint64_t total = calc_kv_blob_bytes(
        end_pos, n_backbone_layers, n_mtp_layers, window_ring_depth, comp_state_len, engram_tail_len);
    if (!buf || buf_cap < total) {
        throw std::runtime_error("finalize_kv_blob_inplace: destination buffer too small");
    }
    const uint64_t payload_bytes = total - sizeof(KvBlobHeader);
    auto* base = static_cast<uint8_t*>(buf);

    KvBlobHeader hdr{};
    std::memcpy(hdr.magic, kKv41Magic, sizeof(kKv41Magic));
    hdr.version = kKv41Version;
    hdr.end_pos = end_pos;
    hdr.kv_align = kKv41Align;
    hdr.flags = (engram_tail_len > 0 ? kKv41FlagEngramTail : 0u) | (skip_checksum ? kKv41FlagNoChecksum : 0u);
    hdr.n_backbone_layers = n_backbone_layers;
    hdr.n_mtp_layers = n_mtp_layers;
    hdr.window_ring_depth = window_ring_depth;
    hdr.comp_state_len = comp_state_len;
    hdr.engram_tail_len = engram_tail_len;
    hdr.reserved0 = 0;
    hdr.payload_bytes = payload_bytes;
    hdr.payload_fnv1a = skip_checksum ? 0ull : kv_blob_checksum(base + sizeof(KvBlobHeader), payload_bytes);
    std::memcpy(base, &hdr, sizeof(hdr));
    return total;
}

bool verify_kv_blob_header(const void* src, uint64_t src_len, KvBlobHeader& out_hdr, std::string& err) {
    if (!src || src_len < sizeof(KvBlobHeader)) {
        err = "kv_blob: buffer smaller than 64-byte header";
        return false;
    }
    std::memcpy(&out_hdr, src, sizeof(out_hdr));
    if (std::memcmp(out_hdr.magic, kKv41Magic, sizeof(kKv41Magic)) != 0) {
        err = "kv_blob: invalid magic (expected KV41EP4)";
        return false;
    }
    if (out_hdr.version != kKv41Version) {
        err = "kv_blob: unsupported version " + std::to_string(out_hdr.version);
        return false;
    }
    const uint64_t expected_total = calc_kv_blob_bytes(out_hdr.end_pos,
                                                       out_hdr.n_backbone_layers,
                                                       out_hdr.n_mtp_layers,
                                                       out_hdr.window_ring_depth,
                                                       out_hdr.comp_state_len,
                                                       out_hdr.engram_tail_len);
    if (expected_total != sizeof(KvBlobHeader) + out_hdr.payload_bytes || src_len < expected_total) {
        err = "kv_blob: truncated or inconsistent payload size";
        return false;
    }
    const bool no_ck = ((out_hdr.flags & kKv41FlagNoChecksum) != 0u) && (out_hdr.payload_fnv1a == 0ull);
    if (!no_ck) {
        const auto* payload = static_cast<const uint8_t*>(src) + sizeof(KvBlobHeader);
        const uint64_t actual_hash = kv_blob_checksum(payload, out_hdr.payload_bytes);
        if (actual_hash != out_hdr.payload_fnv1a) {
            err = "kv_blob: checksum mismatch (corrupted KV snapshot)";
            return false;
        }
    }
    return true;
}

uint64_t calc_kv_blob_bytes(uint32_t end_pos,
                            uint32_t n_backbone_layers,
                            uint32_t n_mtp_layers,
                            uint32_t window_ring_depth,
                            uint32_t comp_state_len,
                            uint32_t engram_tail_len) {
    const uint64_t r2_rows = end_pos / 2u;
    const uint64_t r1_rows = end_pos;
    uint64_t payload = 0;
    payload += uint64_t(n_backbone_layers) * window_ring_depth * kHeadDim * sizeof(uint16_t);
    payload += uint64_t(n_mtp_layers) * window_ring_depth * kHeadDim * sizeof(uint16_t);
    payload += (3ull * r2_rows + r1_rows) * kHeadDim * sizeof(uint16_t);
    payload += (3ull * r2_rows + r1_rows) * kIdxDim * sizeof(uint16_t);
    payload += 3ull * 2ull * uint64_t(comp_state_len) * kHeadDim * sizeof(float);
    payload += uint64_t(engram_tail_len) * sizeof(int32_t);
    return sizeof(KvBlobHeader) + payload;
}

uint64_t serialize_kv_blob(const KvSlotHostSnapshot& snap, void* dst, uint64_t dst_cap) {
    const uint32_t tail_len = static_cast<uint32_t>(snap.engram_tail.size());
    const uint64_t total = calc_kv_blob_bytes(snap.end_pos,
                                              snap.n_backbone_layers,
                                              snap.n_mtp_layers,
                                              snap.window_ring_depth,
                                              snap.comp_state_len,
                                              tail_len);
    if (dst_cap < total) {
        throw std::runtime_error("serialize_kv_blob: destination buffer too small");
    }

    auto* base = static_cast<uint8_t*>(dst);
    uint8_t* p = base + sizeof(KvBlobHeader);

    auto append = [&](const void* src, uint64_t nbytes) {
        if (nbytes > 0) {
            std::memcpy(p, src, static_cast<size_t>(nbytes));
            p += nbytes;
        }
    };

    const uint64_t exp_bw = uint64_t(snap.n_backbone_layers) * snap.window_ring_depth * kHeadDim;
    const uint64_t exp_mw = uint64_t(snap.n_mtp_layers) * snap.window_ring_depth * kHeadDim;
    if (snap.backbone_win_kv.size() != exp_bw || snap.mtp_win_kv.size() != exp_mw) {
        throw std::invalid_argument("serialize_kv_blob: window KV vector size mismatch");
    }
    append(snap.backbone_win_kv.data(), exp_bw * sizeof(uint16_t));
    append(snap.mtp_win_kv.data(), exp_mw * sizeof(uint16_t));

    for (uint32_t s = 0; s < 4; ++s) {
        const uint64_t rows = (s < 3) ? (snap.end_pos / 2u) : snap.end_pos;
        if (snap.global_comp_kv[s].size() != rows * kHeadDim) {
            throw std::invalid_argument("serialize_kv_blob: global_comp_kv size mismatch");
        }
        append(snap.global_comp_kv[s].data(), rows * kHeadDim * sizeof(uint16_t));
    }
    for (uint32_t s = 0; s < 4; ++s) {
        const uint64_t rows = (s < 3) ? (snap.end_pos / 2u) : snap.end_pos;
        if (snap.global_idx_k[s].size() != rows * kIdxDim) {
            throw std::invalid_argument("serialize_kv_blob: global_idx_k size mismatch");
        }
        append(snap.global_idx_k[s].data(), rows * kIdxDim * sizeof(uint16_t));
    }
    for (uint32_t s = 0; s < 3; ++s) {
        const uint64_t n = uint64_t(snap.comp_state_len) * kHeadDim;
        if (snap.comp_kv_state[s].size() != n || snap.comp_score_state[s].size() != n) {
            throw std::invalid_argument("serialize_kv_blob: compressor tail state size mismatch");
        }
        append(snap.comp_kv_state[s].data(), n * sizeof(float));
        append(snap.comp_score_state[s].data(), n * sizeof(float));
    }
    append(snap.engram_tail.data(), uint64_t(tail_len) * sizeof(int32_t));

    const uint64_t payload_bytes = static_cast<uint64_t>(p - (base + sizeof(KvBlobHeader)));
    if (sizeof(KvBlobHeader) + payload_bytes != total) {
        throw std::logic_error("serialize_kv_blob: internal payload byte count mismatch");
    }

    return finalize_kv_blob_inplace(dst,
                                    dst_cap,
                                    snap.end_pos,
                                    snap.n_backbone_layers,
                                    snap.n_mtp_layers,
                                    snap.window_ring_depth,
                                    snap.comp_state_len,
                                    tail_len);
}

bool deserialize_kv_blob(const void* src, uint64_t src_len, KvSlotHostSnapshot& out_snap, std::string& err) {
    KvBlobHeader hdr{};
    if (!verify_kv_blob_header(src, src_len, hdr, err)) {
        return false;
    }
    const auto* payload = static_cast<const uint8_t*>(src) + sizeof(KvBlobHeader);

    const uint8_t* p = payload;
    auto take = [&](void* dst, uint64_t nbytes) {
        if (nbytes > 0) {
            std::memcpy(dst, p, static_cast<size_t>(nbytes));
            p += nbytes;
        }
    };

    out_snap.end_pos = hdr.end_pos;
    out_snap.n_backbone_layers = hdr.n_backbone_layers;
    out_snap.n_mtp_layers = hdr.n_mtp_layers;
    out_snap.window_ring_depth = hdr.window_ring_depth;
    out_snap.comp_state_len = hdr.comp_state_len;

    const uint64_t bw_n = uint64_t(hdr.n_backbone_layers) * hdr.window_ring_depth * kHeadDim;
    const uint64_t mw_n = uint64_t(hdr.n_mtp_layers) * hdr.window_ring_depth * kHeadDim;
    out_snap.backbone_win_kv.resize(bw_n);
    out_snap.mtp_win_kv.resize(mw_n);
    take(out_snap.backbone_win_kv.data(), bw_n * sizeof(uint16_t));
    take(out_snap.mtp_win_kv.data(), mw_n * sizeof(uint16_t));

    for (uint32_t s = 0; s < 4; ++s) {
        const uint64_t rows = (s < 3) ? (hdr.end_pos / 2u) : hdr.end_pos;
        out_snap.global_comp_kv[s].resize(rows * kHeadDim);
        take(out_snap.global_comp_kv[s].data(), rows * kHeadDim * sizeof(uint16_t));
    }
    for (uint32_t s = 0; s < 4; ++s) {
        const uint64_t rows = (s < 3) ? (hdr.end_pos / 2u) : hdr.end_pos;
        out_snap.global_idx_k[s].resize(rows * kIdxDim);
        take(out_snap.global_idx_k[s].data(), rows * kIdxDim * sizeof(uint16_t));
    }
    for (uint32_t s = 0; s < 3; ++s) {
        const uint64_t n = uint64_t(hdr.comp_state_len) * kHeadDim;
        out_snap.comp_kv_state[s].resize(n);
        out_snap.comp_score_state[s].resize(n);
        take(out_snap.comp_kv_state[s].data(), n * sizeof(float));
        take(out_snap.comp_score_state[s].data(), n * sizeof(float));
    }
    out_snap.engram_tail.resize(hdr.engram_tail_len);
    take(out_snap.engram_tail.data(), uint64_t(hdr.engram_tail_len) * sizeof(int32_t));
    return true;
}

}  // namespace ep4_direct
