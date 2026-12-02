// SPDX-License-Identifier: Apache-2.0
#include "dsv41_engram.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace fs = std::filesystem;

namespace ep4_direct {

namespace {

inline uint16_t float_to_bf16_rne(float v) {
    if (std::isnan(v)) return 0x0000u;
    uint32_t u = std::bit_cast<uint32_t>(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float decode_ieee_e4m3fn(uint8_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xfu;
    const uint32_t mant = b & 0x7u;
    if (exp == 15u && mant == 7u) return 0.0f;  // NaN -> 0 (matches metal_engram_decode / direct_engram_decode)
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);  // (mant / 8) * 2^-6
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

bool pread_exact(int fd, void* dst, size_t len, uint64_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

bool try_mmap_readonly(int fd, const uint8_t*& out_ptr, size_t& out_len) {
    out_ptr = nullptr;
    out_len = 0;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) return false;
    const size_t len = static_cast<size_t>(st.st_size);
    void* p = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) return false;
    (void)::madvise(p, len, MADV_RANDOM);
    out_ptr = static_cast<const uint8_t*>(p);
    out_len = len;
    return true;
}

bool parse_json_u64_field(const std::string& text, const std::string& key, uint64_t& out) {
    const std::regex re("\"" + key + "\"\\s*:\\s*([0-9]+)");
    std::smatch m;
    if (!std::regex_search(text, m, re)) return false;
    out = std::stoull(m[1].str());
    return true;
}

}  // namespace

std::array<int32_t, 256> build_engram_lut() {
    std::array<int32_t, 256> lut{};
    for (uint32_t b = 0; b < 256; ++b) {
        const uint16_t lo16 = float_to_bf16_rne(decode_ieee_e4m3fn(static_cast<uint8_t>(b)));
        const uint16_t hi16 = (b >= 1u && b <= 254u) ? static_cast<uint16_t>(b << 7) : uint16_t(0);
        lut[b] = static_cast<int32_t>(static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16));
    }
    return lut;
}

void EngramHasher::init(std::span<const int32_t> token_map,
                        std::span<const int64_t> primes,
                        std::span<const int64_t> offsets,
                        std::span<const int64_t> multipliers) {
    if (token_map.size() <= static_cast<size_t>(EngramDims::kPadTokenId)) {
        throw std::invalid_argument("EngramHasher::init: token_map too small");
    }
    if (primes.size() != EngramDims::kNumLayers * (EngramDims::kMaxNgram - 1) * EngramDims::kNumHeads) {
        throw std::invalid_argument("EngramHasher::init: unexpected primes size");
    }
    if (offsets.size() != EngramDims::kNumLayers * EngramDims::kHashCols) {
        throw std::invalid_argument("EngramHasher::init: unexpected offsets size");
    }
    if (multipliers.size() != EngramDims::kNumLayers * EngramDims::kMaxNgram) {
        throw std::invalid_argument("EngramHasher::init: unexpected multipliers size");
    }

    token_map_.assign(token_map.begin(), token_map.end());
    pad_id_ = token_map_[static_cast<size_t>(EngramDims::kPadTokenId)];

    size_t pi = 0;
    for (uint32_t l = 0; l < EngramDims::kNumLayers; ++l) {
        for (uint32_t ng = 0; ng < EngramDims::kMaxNgram - 1; ++ng) {
            for (uint32_t h = 0; h < EngramDims::kNumHeads; ++h) {
                primes_[l][ng][h] = primes[pi++];
            }
        }
    }
    size_t oi = 0;
    for (uint32_t l = 0; l < EngramDims::kNumLayers; ++l) {
        for (uint32_t c = 0; c < EngramDims::kHashCols; ++c) {
            offsets_[l][c] = offsets[oi++];
        }
    }
    size_t mi = 0;
    for (uint32_t l = 0; l < EngramDims::kNumLayers; ++l) {
        for (uint32_t s = 0; s < EngramDims::kMaxNgram; ++s) {
            multipliers_[l][s] = multipliers[mi++];
        }
    }
}

void EngramHasher::init_from_ep4w(const Ep4wLoader& loader) {
    const auto* e_tm = loader.find_entry("engram.token_map");
    const auto* e_pr = loader.find_entry("engram.primes");
    const auto* e_of = loader.find_entry("engram.offsets");
    const auto* e_mu = loader.find_entry("engram.multipliers");
    if (!e_tm || !e_pr || !e_of || !e_mu) {
        throw std::runtime_error("EngramHasher::init_from_ep4w: missing engram.* hash tensors in .ep4w");
    }
    init(std::span<const int32_t>(static_cast<const int32_t*>(loader.host_ptr("engram.token_map")), e_tm->numel()),
         std::span<const int64_t>(static_cast<const int64_t*>(loader.host_ptr("engram.primes")), e_pr->numel()),
         std::span<const int64_t>(static_cast<const int64_t*>(loader.host_ptr("engram.offsets")), e_of->numel()),
         std::span<const int64_t>(static_cast<const int64_t*>(loader.host_ptr("engram.multipliers")), e_mu->numel()));
}

void EngramHasher::hash_position(uint32_t layer_hash_idx,
                                 std::span<const int32_t> compressed_history,
                                 int32_t pos,
                                 std::array<int64_t, EngramDims::kHashCols>& out_ids) const {
    if (layer_hash_idx >= EngramDims::kNumLayers) {
        throw std::out_of_range("EngramHasher::hash_position: layer_hash_idx out of range");
    }

    std::array<int64_t, EngramDims::kMaxNgram> toks{};
    bool blocked = false;
    for (uint32_t shift = 0; shift < EngramDims::kMaxNgram; ++shift) {
        const int32_t idx = pos - static_cast<int32_t>(shift);
        const int32_t src = (idx >= 0 && static_cast<size_t>(idx) < compressed_history.size())
                                ? compressed_history[static_cast<size_t>(idx)]
                                : EngramDims::kDeadToken;
        if (idx < 0 || src == EngramDims::kDeadToken) {
            blocked = true;
        }
        toks[shift] = blocked ? static_cast<int64_t>(pad_id_) : static_cast<int64_t>(src);
    }

    const auto& mult = multipliers_[layer_hash_idx];
    int64_t rolling = toks[0] * mult[0];
    for (uint32_t i = 1; i < EngramDims::kMaxNgram; ++i) {
        rolling ^= (toks[i] * mult[i]);
        for (uint32_t h = 0; h < EngramDims::kNumHeads; ++h) {
            const uint32_t col = (i - 1u) * EngramDims::kNumHeads + h;
            const int64_t p = primes_[layer_hash_idx][i - 1u][h];
            int64_t rem = rolling % p;
            if (rem < 0) rem += p;
            out_ids[col] = rem + offsets_[layer_hash_idx][col];
        }
    }
}

void EngramHasher::update_and_hash(uint32_t layer_hash_idx,
                                   std::vector<int32_t>& compressed_history,
                                   int32_t start_pos,
                                   std::span<const int32_t> tokens,
                                   std::vector<int64_t>& out_ids) const {
    if (start_pos < 0) throw std::invalid_argument("EngramHasher::update_and_hash: negative start_pos");
    const size_t need = static_cast<size_t>(start_pos) + tokens.size();
    if (compressed_history.size() < need) {
        compressed_history.resize(need, EngramDims::kDeadToken);
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        compressed_history[static_cast<size_t>(start_pos) + i] = compress_token(tokens[i]);
    }
    out_ids.resize(tokens.size() * EngramDims::kHashCols);
    std::array<int64_t, EngramDims::kHashCols> row{};
    for (size_t i = 0; i < tokens.size(); ++i) {
        hash_position(layer_hash_idx, compressed_history, start_pos + static_cast<int32_t>(i), row);
        std::memcpy(out_ids.data() + i * EngramDims::kHashCols, row.data(), row.size() * sizeof(int64_t));
    }
}

// ----------------------------------------------------------------------------- EngramHostStore

struct EngramHostStore::GatherPool {
    static constexpr size_t kNumThreads = 4u;
    static constexpr size_t kNumWorkers = kNumThreads - 1u;
    static constexpr size_t kMaxCacheSlots = 4096u;

    struct SlotCache {
        std::array<int64_t, kMaxCacheSlots> tags{};
        std::array<uint8_t, kMaxCacheSlots * EngramDims::kPackedRowBytes> data{};
    };

    static void gather_slice(const TableHandle& tb,
                             std::span<const int64_t> row_ids,
                             uint8_t* dst_packed,
                             size_t beg,
                             size_t end,
                             bool use_mmap,
                             SlotCache* cache) {
        if (use_mmap && tb.weight_map && tb.scale_map) {
            for (size_t i = beg; i < end; ++i) {
                uint8_t* row_dst = dst_packed + i * EngramDims::kPackedRowBytes;
                const int64_t rid = row_ids[i];
                if (rid < 0 || (tb.rows > 0 && static_cast<uint64_t>(rid) >= tb.rows)) {
                    std::memset(row_dst, 0, EngramDims::kPackedRowBytes);
                    continue;
                }
                const uint64_t u_rid = static_cast<uint64_t>(rid);
                const uint64_t w_off = tb.weight_offset + u_rid * EngramDims::kHeadDim;
                const uint64_t s_off = tb.scale_offset + u_rid * EngramDims::kScaleBytes;
                if (w_off + EngramDims::kHeadDim <= tb.weight_map_len &&
                    s_off + EngramDims::kScaleBytes <= tb.scale_map_len) {
                    std::memcpy(row_dst, tb.weight_map + w_off, EngramDims::kHeadDim);
                    std::memcpy(row_dst + EngramDims::kHeadDim, tb.scale_map + s_off, EngramDims::kScaleBytes);
                } else {
                    std::memset(row_dst, 0, EngramDims::kPackedRowBytes);
                }
            }
            return;
        }

        // Fast default path: direct Linux page-cache `::pread()` + per-thread L2 direct-mapped cache!
        // Avoids cold-PTE minor page faults & `mmap_lock` on 101.5 GB safetensors while matching
        // `mmap` speed on repeated n-grams (JSON/code/needle prompts).
        const size_t count = end - beg;
        size_t cache_slots = 0u;
        if (cache && count >= 1024u) {
            cache_slots = kMaxCacheSlots;
        } else if (cache && count >= 128u) {
            cache_slots = 1024u;
        } else if (cache && count >= 32u) {
            cache_slots = 256u;
        }
        const uint64_t cache_mask = cache_slots ? static_cast<uint64_t>(cache_slots - 1u) : 0u;
        if (cache_slots) {
            std::fill_n(cache->tags.data(), cache_slots, int64_t(-1));
        }

        for (size_t i = beg; i < end; ++i) {
            uint8_t* row_dst = dst_packed + i * EngramDims::kPackedRowBytes;
            const int64_t rid = row_ids[i];
            if (rid < 0 || (tb.rows > 0 && static_cast<uint64_t>(rid) >= tb.rows)) {
                std::memset(row_dst, 0, EngramDims::kPackedRowBytes);
                continue;
            }
            const uint64_t u_rid = static_cast<uint64_t>(rid);
            size_t slot = 0u;
            if (cache_slots) {
                slot = static_cast<size_t>((u_rid ^ (u_rid >> 10) ^ (u_rid >> 20)) & cache_mask);
                if (cache->tags[slot] == rid) {
                    std::memcpy(row_dst,
                                cache->data.data() + slot * EngramDims::kPackedRowBytes,
                                EngramDims::kPackedRowBytes);
                    continue;
                }
            }
            const bool ok_w = pread_exact(tb.weight_fd,
                                          row_dst,
                                          EngramDims::kHeadDim,
                                          tb.weight_offset + u_rid * EngramDims::kHeadDim);
            const bool ok_s = pread_exact(tb.scale_fd,
                                          row_dst + EngramDims::kHeadDim,
                                          EngramDims::kScaleBytes,
                                          tb.scale_offset + u_rid * EngramDims::kScaleBytes);
            if (!ok_w || !ok_s) {
                std::memset(row_dst, 0, EngramDims::kPackedRowBytes);
            } else if (cache_slots) {
                std::memcpy(cache->data.data() + slot * EngramDims::kPackedRowBytes,
                            row_dst,
                            EngramDims::kPackedRowBytes);
                cache->tags[slot] = rid;
            }
        }
    }

    GatherPool() : caches_(kNumThreads) {
        for (size_t w = 0; w < kNumWorkers; ++w) {
            workers_[w] = std::thread([this, w]() { worker_main(w + 1u); });
        }
    }

    ~GatherPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_start_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void run(const TableHandle& tb,
             std::span<const int64_t> row_ids,
             uint8_t* dst_packed,
             bool use_mmap) {
        std::lock_guard<std::mutex> run_lk(run_mu_);
        const size_t n = row_ids.size();
        const size_t step = (n + kNumThreads - 1u) / kNumThreads;
        for (size_t t = 0; t < kNumThreads; ++t) {
            const size_t b = std::min(n, t * step);
            const size_t e = std::min(n, (t + 1u) * step);
            slices_[t] = {b, e};
        }
        cur_tb_ = &tb;
        cur_rids_ = row_ids;
        cur_dst_ = dst_packed;
        cur_use_mmap_ = use_mmap;
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.store(kNumWorkers, std::memory_order_relaxed);
            ++gen_;
        }
        cv_start_.notify_all();

        if (slices_[0].first < slices_[0].second) {
            gather_slice(tb, row_ids, dst_packed, slices_[0].first, slices_[0].second, use_mmap, &caches_[0]);
        }

        if (pending_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return pending_.load(std::memory_order_acquire) == 0u; });
        }
    }

private:
    void worker_main(size_t tid) {
        uint64_t seen_gen = 0u;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
            }
            const auto [beg, end] = slices_[tid];
            if (beg < end) {
                gather_slice(*cur_tb_, cur_rids_, cur_dst_, beg, end, cur_use_mmap_, &caches_[tid]);
            }
            if (pending_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0u;
    std::atomic<size_t> pending_{0u};
    bool stop_ = false;

    const TableHandle* cur_tb_ = nullptr;
    std::span<const int64_t> cur_rids_{};
    uint8_t* cur_dst_ = nullptr;
    bool cur_use_mmap_ = false;
    std::array<std::pair<size_t, size_t>, kNumThreads> slices_{};
    std::vector<SlotCache> caches_;
    std::array<std::thread, kNumWorkers> workers_{};
};

EngramHostStore::EngramHostStore() = default;

EngramHostStore::~EngramHostStore() { close(); }

EngramHostStore::GatherPool& EngramHostStore::ensure_gather_pool() const {
    std::call_once(gather_pool_once_, [this]() {
        gather_pool_ = std::make_unique<GatherPool>();
    });
    return *gather_pool_;
}

void EngramHostStore::close() noexcept {
    for (auto& t : tables_) {
        if (t.scale_map && t.scale_map != t.weight_map) {
            (void)::munmap(const_cast<uint8_t*>(t.scale_map), t.scale_map_len);
        }
        if (t.weight_map) {
            (void)::munmap(const_cast<uint8_t*>(t.weight_map), t.weight_map_len);
        }
        if (t.scale_fd >= 0 && t.scale_fd != t.weight_fd) {
            (void)::close(t.scale_fd);
        }
        if (t.weight_fd >= 0) {
            (void)::close(t.weight_fd);
        }
        t = TableHandle{};
    }
}

bool EngramHostStore::try_open_l1_shm_json(const std::string& json_path, TableHandle& dst) {
    if (json_path.empty() || !fs::is_regular_file(json_path)) return false;
    // Derive backing `.tbl` path by stripping `.json` suffix (e.g. `/dev/shm/dsv41_engram_l1.tbl.json` -> `.tbl`)
    std::string tbl_path = json_path;
    const std::string suffix = ".json";
    if (tbl_path.size() > suffix.size() &&
        tbl_path.compare(tbl_path.size() - suffix.size(), suffix.size(), suffix) == 0) {
        tbl_path.erase(tbl_path.size() - suffix.size());
    }
    if (!fs::is_regular_file(tbl_path)) return false;

    std::ifstream ifs(json_path);
    if (!ifs) return false;
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    uint64_t rows = 0, w_off = 0, s_off = 0;
    if (!parse_json_u64_field(text, "rows", rows) ||
        !parse_json_u64_field(text, "weight_offset", w_off) ||
        !parse_json_u64_field(text, "scale_offset", s_off)) {
        return false;
    }
    const int fd = ::open(tbl_path.c_str(), O_RDONLY);
    if (fd < 0) return false;

    dst.weight_path = tbl_path;
    dst.scale_path = tbl_path;
    dst.weight_fd = fd;
    dst.scale_fd = fd;
    dst.rows = rows;
    dst.weight_offset = w_off;
    dst.scale_offset = s_off;
    if (try_mmap_readonly(fd, dst.weight_map, dst.weight_map_len)) {
        dst.scale_map = dst.weight_map;
        dst.scale_map_len = dst.weight_map_len;
    }
    return true;
}

bool EngramHostStore::try_open_meta(const Ep4wEngramTableMeta& meta, TableHandle& dst) {
    if (meta.file.empty() || !fs::is_regular_file(meta.file)) return false;
    const std::string sfile = meta.scale_file.empty() ? meta.file : meta.scale_file;
    if (!fs::is_regular_file(sfile)) return false;

    const int wfd = ::open(meta.file.c_str(), O_RDONLY);
    if (wfd < 0) return false;
    int sfd = wfd;
    if (sfile != meta.file) {
        sfd = ::open(sfile.c_str(), O_RDONLY);
        if (sfd < 0) {
            (void)::close(wfd);
            return false;
        }
    }
    dst.weight_path = meta.file;
    dst.scale_path = sfile;
    dst.weight_fd = wfd;
    dst.scale_fd = sfd;
    dst.rows = meta.rows;
    dst.weight_offset = meta.weight_offset;
    dst.scale_offset = meta.scale_offset;
    if (try_mmap_readonly(wfd, dst.weight_map, dst.weight_map_len)) {
        if (sfd == wfd) {
            dst.scale_map = dst.weight_map;
            dst.scale_map_len = dst.weight_map_len;
        } else {
            (void)try_mmap_readonly(sfd, dst.scale_map, dst.scale_map_len);
        }
    }
    return true;
}

void EngramHostStore::open_from_manifest(const Ep4wManifest& manifest, const std::string& engram_l1_json) {
    close();
    const Ep4wEngramTableMeta* m1 = nullptr;
    const Ep4wEngramTableMeta* m14 = nullptr;
    for (const auto& t : manifest.engram_tables) {
        if (t.layer_id == 1 || t.name.find("layers.1.") != std::string::npos) m1 = &t;
        if (t.layer_id == 14 || t.name.find("layers.14.") != std::string::npos) m14 = &t;
    }

    // L1: prefer explicit engram_l1_json -> manifest shm_json -> manifest safetensors
    bool l1_ok = false;
    if (!engram_l1_json.empty()) {
        l1_ok = try_open_l1_shm_json(engram_l1_json, tables_[0]);
    }
    if (!l1_ok && m1 && !m1->shm_json.empty()) {
        l1_ok = try_open_l1_shm_json(m1->shm_json, tables_[0]);
    }
    if (!l1_ok && m1) {
        (void)try_open_meta(*m1, tables_[0]);
    }

    // L14: open from manifest safetensors
    if (m14) {
        (void)try_open_meta(*m14, tables_[1]);
    }
}

void EngramHostStore::ensure_page_cache_warm(bool blocking) {
    const char* env = std::getenv("EP4_DIRECT_ENGRAM_PREWARM");
    if (env && *env && std::strcmp(env, "0") == 0) return;

    const long ps_l = ::sysconf(_SC_PAGESIZE);
    const size_t ps = (ps_l > 0) ? static_cast<size_t>(ps_l) : 4096u;

    std::vector<std::string> cold_paths;
    for (const auto& tb : tables_) {
        if (!tb.weight_map || tb.weight_map_len < ps || tb.weight_path.empty()) continue;
        // Sample 64 evenly-spaced 64 KiB windows (~4 MiB total) via mincore() in < 0.2 ms
        constexpr size_t kSamples = 64u;
        const size_t win = 16u * ps;
        const size_t npg = win / ps;
        std::vector<unsigned char> vec(npg, 0u);
        size_t incore = 0, total = 0;
        for (size_t i = 0; i < kSamples; ++i) {
            const size_t max_off = (tb.weight_map_len > win) ? (tb.weight_map_len - win) : 0u;
            const size_t off = ((max_off * i) / kSamples) & ~(ps - 1u);
            const size_t len = std::min(win, tb.weight_map_len - off);
            if (len < ps) continue;
            if (::mincore(const_cast<uint8_t*>(tb.weight_map + off), len, vec.data()) == 0) {
                const size_t cnt = (len + ps - 1u) / ps;
                for (size_t p = 0; p < cnt; ++p) incore += (vec[p] & 1u);
                total += cnt;
            }
        }
        if (total > 0 && (incore * 100u < total * 98u)) {
            cold_paths.push_back(tb.weight_path);
        }
    }
    if (cold_paths.empty()) return;

    auto warm_fn = [paths = std::move(cold_paths)]() {
        for (const auto& path : paths) {
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) continue;
            struct stat st{};
            if (::fstat(fd, &st) == 0 && st.st_size > 0) {
                const uint64_t sz = static_cast<uint64_t>(st.st_size);
                (void)::posix_fadvise(fd, 0, static_cast<off_t>(sz), POSIX_FADV_WILLNEED);
                constexpr uint64_t kNThr = 4u;
                const uint64_t stride = (sz + kNThr - 1u) / kNThr;
                std::array<std::thread, kNThr> thrs;
                for (uint64_t t = 0; t < kNThr; ++t) {
                    const uint64_t beg = t * stride;
                    const uint64_t end = std::min(sz, beg + stride);
                    thrs[t] = std::thread([fd, beg, end]() {
                        std::vector<uint8_t> buf(4u * 1024u * 1024u);
                        uint64_t pos = beg;
                        while (pos < end) {
                            const size_t want = static_cast<size_t>(std::min<uint64_t>(buf.size(), end - pos));
                            const ssize_t r = ::pread(fd, buf.data(), want, static_cast<off_t>(pos));
                            if (r <= 0) break;
                            pos += static_cast<uint64_t>(r);
                        }
                    });
                }
                for (auto& th : thrs) th.join();
            }
            (void)::close(fd);
        }
    };

    if (blocking) {
        warm_fn();
    } else {
        std::thread(std::move(warm_fn)).detach();
    }
}

void EngramHostStore::gather_packed(uint32_t layer_hash_idx,
                                    std::span<const int64_t> row_ids,
                                    uint8_t* dst_packed) const {
    const size_t n = row_ids.size();
    const size_t total_bytes = n * EngramDims::kPackedRowBytes;
    if (layer_hash_idx >= EngramDims::kNumLayers || tables_[layer_hash_idx].weight_fd < 0) {
        std::memset(dst_packed, 0, total_bytes);
        return;
    }
    const auto& tb = tables_[layer_hash_idx];

    static const bool kForceMmap = []() {
        const char* env = std::getenv("EP4_DIRECT_ENGRAM_MMAP");
        return env && *env && std::strcmp(env, "1") == 0;
    }();
    const bool use_mmap = kForceMmap && tb.weight_map && tb.scale_map;

    constexpr size_t kMinParallelRows = 96u;
    if (n >= kMinParallelRows) {
        ensure_gather_pool().run(tb, row_ids, dst_packed, use_mmap);
    } else {
        GatherPool::gather_slice(tb, row_ids, dst_packed, 0u, n, use_mmap, nullptr);
    }
}

}  // namespace ep4_direct
