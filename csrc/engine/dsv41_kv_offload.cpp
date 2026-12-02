// SPDX-License-Identifier: Apache-2.0
// Dynamic Paged Virtual KV + Host-RAM K6-Selective `comp_kv`-in-RAM Offload + FP8 `idx_k` Codec.
#include "dsv41_kv_offload.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <unordered_map>

namespace ep4_direct {

namespace {

constexpr uint16_t kBf16Zero = 0x0000u;
constexpr uint16_t kBf16NegInf = 0xff80u;

inline float bf16_to_f32(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;  // quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// IEEE E4M3-143 (bias=7, max finite = 240.0 on Gaudi2 fp8_143) scalar quant/dequant helpers.
inline uint8_t f32_to_fp8_143(float x) {
    if (!(x == x)) return 0x00u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax > 240.0f) ax = 240.0f;
    if (ax < 0.001953125f) return sign;  // < 2^-9 -> subnormal underflow to +/-0

    const uint32_t u = std::bit_cast<uint32_t>(ax);
    const int exp_unbiased = static_cast<int>((u >> 23) & 0xffu) - 127;
    const uint32_t frac23 = u & 0x7fffffu;

    int e4 = exp_unbiased + 7;
    if (e4 <= 0) {
        // Subnormal E4M3: value = m * 2^-9, m in [0..7]
        const float scaled = ax * 512.0f;
        uint32_t m = static_cast<uint32_t>(std::nearbyint(scaled));
        if (m >= 8u) {
            return static_cast<uint8_t>(sign | (1u << 3));  // rounds up to smallest normal 2^-6
        }
        return static_cast<uint8_t>(sign | (m & 7u));
    }
    // Normal E4M3: round-to-nearest-even on top 3 mantissa bits
    uint32_t m = frac23 >> 20;
    const uint32_t rem = frac23 & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
        ++m;
        if (m == 8u) {
            m = 0u;
            ++e4;
        }
    }
    if (e4 >= 15) {
        // Gaudi2 fp8_143 max finite is e=15, m=6 (240.0); avoid e=15, m=7 (NaN/inf sentinel)
        e4 = 15;
        if (m > 6u) m = 6u;
    }
    return static_cast<uint8_t>(sign | ((static_cast<uint32_t>(e4) & 0xfu) << 3) | (m & 7u));
}

inline float fp8_143_to_f32(uint8_t c) {
    const float sign = (c & 0x80u) ? -1.0f : 1.0f;
    const uint32_t e = (c >> 3) & 0xfu;
    const uint32_t m = c & 7u;
    if (e == 0u) {
        return sign * (static_cast<float>(m) * (1.0f / 512.0f));
    }
    if (e == 15u && m == 7u) {
        return 0.0f;
    }
    const float mant = 1.0f + static_cast<float>(m) * 0.125f;
    return sign * std::ldexp(mant, static_cast<int>(e) - 7);
}

}  // namespace

KvCapacityEstimate estimate_kv_offload_capacity(uint64_t hbm_kv_budget_bytes,
                                                uint64_t host_ram_budget_bytes_per_pod,
                                                bool fp8_idx_k,
                                                uint32_t win_slot_bytes) {
    // 4 K6 pools: 3 x ratio-2 + 1 x ratio-1 = 2.5 effective rows per token!
    //   - BF16 idx_k: 2.5 * 128 * 2 B = 640 B/tok
    //   - FP8  idx_k: 2.5 * 132 B     = 330 B/tok
    //   - BF16 comp_kv (offloaded to RAM): 2.5 * 512 * 2 B = 2,560 B/tok
    constexpr uint64_t kCompBytesPerTok = 2560ull;
    const uint64_t idx_bytes_per_tok = fp8_idx_k ? 330ull : 640ull;

    KvCapacityEstimate out{};
    const uint64_t win = static_cast<uint64_t>(win_slot_bytes);
    const uint64_t hbm_256k = win + 262144ull * idx_bytes_per_tok;
    const uint64_t hbm_512k = win + 524288ull * idx_bytes_per_tok;
    const uint64_t hbm_1m = win + 1048576ull * idx_bytes_per_tok;
    out.hbm_bytes_per_1m_slot = hbm_1m;
    out.max_concurrent_256k_per_pod = static_cast<uint32_t>(hbm_kv_budget_bytes / std::max<uint64_t>(1ull, hbm_256k));
    out.max_concurrent_512k_per_pod = static_cast<uint32_t>(hbm_kv_budget_bytes / std::max<uint64_t>(1ull, hbm_512k));
    out.max_concurrent_1m_per_pod = static_cast<uint32_t>(hbm_kv_budget_bytes / std::max<uint64_t>(1ull, hbm_1m));
    out.ram_bytes_per_1m_slot = 1048576ull * kCompBytesPerTok;  // 2.56 GiB
    out.max_ram_1m_slots_per_pod =
        static_cast<uint32_t>(host_ram_budget_bytes_per_pod / std::max<uint64_t>(1ull, out.ram_bytes_per_1m_slot));
    return out;
}

void quantize_idx_k_bf16_to_fp8(const uint16_t* src_bf16_128, IdxKFp8Row* dst) {
    float vals[128];
    float amax = 0.0f;
    for (uint32_t i = 0; i < 128u; ++i) {
        const float v = bf16_to_f32(src_bf16_128[i]);
        vals[i] = v;
        const float a = std::fabs(v);
        if (a > amax) amax = a;
    }
    const float sc = (amax > 1.0e-12f) ? (amax / 240.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    dst->scale = sc;
    for (uint32_t i = 0; i < 128u; ++i) {
        dst->codes[i] = f32_to_fp8_143(vals[i] * inv_sc);
    }
}

void dequantize_idx_k_fp8_to_bf16(const IdxKFp8Row* src, uint16_t* dst_bf16_128) {
    const float sc = src->scale;
    for (uint32_t i = 0; i < 128u; ++i) {
        dst_bf16_128[i] = f32_to_bf16(fp8_143_to_f32(src->codes[i]) * sc);
    }
}

float dot_idx_q_bf16_k_fp8(const uint16_t* q_bf16_128, const IdxKFp8Row* k_fp8) {
    float acc = 0.0f;
    for (uint32_t i = 0; i < 128u; ++i) {
        acc += bf16_to_f32(q_bf16_128[i]) * fp8_143_to_f32(k_fp8->codes[i]);
    }
    return acc * k_fp8->scale;
}

// ----------------------------------------------------------------------------- WorkerPool

struct PagedKvOffloadManager::WorkerPool {
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t gen = 0;
    uint32_t active_remaining = 0;
    std::function<void(uint32_t, uint32_t)> fn;

    explicit WorkerPool(uint32_t n_threads) {
        const uint32_t nw = std::max<uint32_t>(1u, std::min<uint32_t>(n_threads, 32u));
        if (nw <= 1u) return;
        threads.reserve(nw - 1u);
        for (uint32_t tid = 1u; tid < nw; ++tid) {
            threads.emplace_back([this, tid, nw]() {
                uint64_t my_gen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                    if (stop) return;
                    my_gen = gen;
                    auto task = fn;
                    lk.unlock();

                    task(tid, nw);

                    lk.lock();
                    if (--active_remaining == 0u) {
                        cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    void run(const std::function<void(uint32_t, uint32_t)>& task) {
        const uint32_t nw = static_cast<uint32_t>(threads.size()) + 1u;
        if (nw == 1u) {
            task(0u, 1u);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = task;
            active_remaining = nw - 1u;
            ++gen;
        }
        cv_work.notify_all();
        task(0u, nw);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return active_remaining == 0u; });
    }
};

// ----------------------------------------------------------------------------- PagedKvOffloadManager

PagedKvOffloadManager::PagedKvOffloadManager(const PagedKvOffloadConfig& cfg) : cfg_(cfg) {
    if (cfg_.max_batch == 0u || cfg_.page_tokens < 256u || (cfg_.page_tokens % 2u) != 0u) {
        throw std::invalid_argument("PagedKvOffloadManager: invalid max_batch or page_tokens");
    }
    max_pages_per_slot_ = (cfg_.max_seq_len + cfg_.page_tokens - 1u) / cfg_.page_tokens;

    size_t elem_off = 0;
    for (uint32_t p = 0; p < kNumPools; ++p) {
        pool_elem_off_[p] = elem_off;
        elem_off += size_t(page_rows(p)) * kKvDim;
    }
    total_page_elems_ = elem_off;
    ram_page_bytes_ = uint64_t(total_page_elems_) * sizeof(uint16_t);
    max_ram_pages_ = static_cast<uint32_t>(cfg_.ram_budget_bytes / std::max<uint64_t>(1ull, ram_page_bytes_));

    free_hbm_pages_.reserve(cfg_.hbm_hot_pages);
    for (int32_t id = static_cast<int32_t>(cfg_.hbm_hot_pages) - 1; id >= 0; --id) {
        free_hbm_pages_.push_back(id);
    }
    slot_tables_.resize(cfg_.max_batch);
    workers_ = std::make_unique<WorkerPool>(cfg_.gather_threads);
}

PagedKvOffloadManager::~PagedKvOffloadManager() = default;

int32_t PagedKvOffloadManager::alloc_ram_page_locked() {
    if (!free_ram_pages_.empty()) {
        const int32_t id = free_ram_pages_.back();
        free_ram_pages_.pop_back();
        return id;
    }
    if (ram_pages_.size() >= max_ram_pages_) {
        return -1;
    }
    RamPage rp;
    rp.data = std::make_unique<uint16_t[]>(total_page_elems_);
    std::memset(rp.data.get(), 0, ram_page_bytes_);
    rp.pool_elem_off = pool_elem_off_;
    const int32_t id = static_cast<int32_t>(ram_pages_.size());
    ram_pages_.push_back(std::move(rp));
    return id;
}

void PagedKvOffloadManager::ensure_ram_backing_locked(PageEntry& pe) {
    if (pe.ram_page_id >= 0) return;
    const int32_t rid = alloc_ram_page_locked();
    if (rid < 0) {
        throw std::runtime_error("PagedKvOffloadManager: Host-RAM comp_kv page budget exhausted");
    }
    pe.ram_page_id = rid;
}

bool PagedKvOffloadManager::ensure_capacity(int32_t slot_id, uint32_t n_tokens) {
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= cfg_.max_batch) {
        throw std::out_of_range("PagedKvOffloadManager::ensure_capacity: slot_id out of range");
    }
    if (n_tokens > cfg_.max_seq_len) return false;
    const uint32_t need_pages = (n_tokens + cfg_.page_tokens - 1u) / cfg_.page_tokens;

    std::lock_guard<std::mutex> lk(mu_);
    auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
    while (tbl.size() < need_pages) {
        PageEntry pe{};
        pe.last_touch = ++lru_clock_;
        if (!free_hbm_pages_.empty()) {
            pe.hbm_page_id = free_hbm_pages_.back();
            free_hbm_pages_.pop_back();
        } else {
            const int32_t rid = alloc_ram_page_locked();
            if (rid < 0) return false;
            pe.ram_page_id = rid;
        }
        tbl.push_back(pe);
    }
    return true;
}

int32_t PagedKvOffloadManager::evict_lru_hbm_page(int32_t protected_slot,
                                                  int32_t* out_victim_slot,
                                                  uint32_t* out_victim_lp) {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t oldest = UINT64_MAX;
    int32_t v_slot = -1;
    uint32_t v_lp = 0;
    for (uint32_t s = 0; s < cfg_.max_batch; ++s) {
        if (static_cast<int32_t>(s) == protected_slot) continue;
        const auto& tbl = slot_tables_[s];
        for (uint32_t lp = 0; lp < tbl.size(); ++lp) {
            if (tbl[lp].hbm_page_id >= 0 && tbl[lp].last_touch < oldest) {
                oldest = tbl[lp].last_touch;
                v_slot = static_cast<int32_t>(s);
                v_lp = lp;
            }
        }
    }
    if (v_slot < 0) return -1;
    auto& pe = slot_tables_[static_cast<size_t>(v_slot)][v_lp];
    ensure_ram_backing_locked(pe);
    const int32_t freed_hbm = pe.hbm_page_id;
    pe.hbm_page_id = -1;
    free_hbm_pages_.push_back(freed_hbm);
    if (out_victim_slot) *out_victim_slot = v_slot;
    if (out_victim_lp) *out_victim_lp = v_lp;
    return freed_hbm;
}

void PagedKvOffloadManager::write_ram_rows(int32_t slot_id,
                                           uint32_t pool_idx,
                                           uint32_t row_start,
                                           const uint16_t* src_bf16,
                                           uint32_t n_rows) {
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= cfg_.max_batch || pool_idx >= kNumPools) {
        throw std::out_of_range("PagedKvOffloadManager::write_ram_rows: invalid slot_id or pool_idx");
    }
    if (n_rows == 0u || !src_bf16) return;
    const uint32_t pr = page_rows(pool_idx);
    const uint32_t need_tokens = (row_start + n_rows) * pool_ratio(pool_idx);
    if (!ensure_capacity(slot_id, need_tokens)) {
        throw std::runtime_error("PagedKvOffloadManager::write_ram_rows: capacity exhausted");
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
    uint32_t done = 0u;
    while (done < n_rows) {
        const uint32_t cur_row = row_start + done;
        const uint32_t lp = cur_row / pr;
        const uint32_t off_in_page = cur_row % pr;
        const uint32_t take = std::min<uint32_t>(n_rows - done, pr - off_in_page);
        auto& pe = tbl.at(lp);
        ensure_ram_backing_locked(pe);
        pe.last_touch = ++lru_clock_;
        uint16_t* dst = ram_pages_[static_cast<size_t>(pe.ram_page_id)].data.get() +
                        pool_elem_off_[pool_idx] + size_t(off_in_page) * kKvDim;
        std::memcpy(dst, src_bf16 + size_t(done) * kKvDim, size_t(take) * kRowBytes);
        done += take;
    }
}

bool PagedKvOffloadManager::read_ram_rows(int32_t slot_id,
                                          uint32_t pool_idx,
                                          uint32_t row_start,
                                          uint16_t* dst_bf16,
                                          uint32_t n_rows) const {
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= cfg_.max_batch || pool_idx >= kNumPools || !dst_bf16) {
        return false;
    }
    if (n_rows == 0u) return true;
    const uint32_t pr = page_rows(pool_idx);

    std::lock_guard<std::mutex> lk(mu_);
    const auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
    uint32_t done = 0u;
    while (done < n_rows) {
        const uint32_t cur_row = row_start + done;
        const uint32_t lp = cur_row / pr;
        if (lp >= tbl.size() || tbl[lp].ram_page_id < 0) return false;
        const uint32_t off_in_page = cur_row % pr;
        const uint32_t take = std::min<uint32_t>(n_rows - done, pr - off_in_page);
        const uint16_t* src = ram_pages_[static_cast<size_t>(tbl[lp].ram_page_id)].data.get() +
                              pool_elem_off_[pool_idx] + size_t(off_in_page) * kKvDim;
        std::memcpy(dst_bf16 + size_t(done) * kKvDim, src, size_t(take) * kRowBytes);
        done += take;
    }
    return true;
}

PagedKvOffloadManager::PageEntry PagedKvOffloadManager::get_page_entry(int32_t slot_id, uint32_t logical_page) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= cfg_.max_batch) return {};
    const auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
    return (logical_page < tbl.size()) ? tbl[logical_page] : PageEntry{};
}

bool PagedKvOffloadManager::slot_has_ram_only_pages(int32_t slot_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= cfg_.max_batch) return false;
    for (const auto& pe : slot_tables_[static_cast<size_t>(slot_id)]) {
        if (pe.hbm_page_id < 0 && pe.ram_page_id >= 0) return true;
    }
    return false;
}

uint32_t PagedKvOffloadManager::slot_allocated_tokens(int32_t slot_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= cfg_.max_batch) return 0u;
    return static_cast<uint32_t>(slot_tables_[static_cast<size_t>(slot_id)].size()) * cfg_.page_tokens;
}

void PagedKvOffloadManager::free_slot(int32_t slot_id) {
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= cfg_.max_batch) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& tbl = slot_tables_[static_cast<size_t>(slot_id)];
    for (const auto& pe : tbl) {
        if (pe.hbm_page_id >= 0) free_hbm_pages_.push_back(pe.hbm_page_id);
        if (pe.ram_page_id >= 0) free_ram_pages_.push_back(pe.ram_page_id);
    }
    tbl.clear();
}

const uint16_t* PagedKvOffloadManager::ram_row_ptr_unlocked(int32_t ram_page_id,
                                                            uint32_t pool_idx,
                                                            uint32_t row_in_page) const {
    return ram_pages_[static_cast<size_t>(ram_page_id)].data.get() + pool_elem_off_[pool_idx] +
           size_t(row_in_page) * kKvDim;
}

K6GatherStats PagedKvOffloadManager::gather_k6_selected_mt(uint32_t pool_idx,
                                                           std::span<const int32_t> row_slot_ids,
                                                           const int32_t* idx_topk,
                                                           uint16_t* dst_sel_kv_bf16,
                                                           uint16_t* dst_sel_mask_bf16) {
    const auto t0 = std::chrono::steady_clock::now();
    K6GatherStats st{};
    const uint32_t n_rows = static_cast<uint32_t>(row_slot_ids.size());
    if (pool_idx >= kNumPools || n_rows == 0u || !idx_topk || !dst_sel_kv_bf16 || !dst_sel_mask_bf16) {
        return st;
    }
    const uint32_t pr = page_rows(pool_idx);

    std::lock_guard<std::mutex> lk(mu_);
    std::atomic<uint32_t> tot_valid{0};
    std::atomic<uint32_t> tot_ram{0};
    std::atomic<uint32_t> tot_hbm{0};

    // Fast parallel row gather directly into `[n_rows, 512, 512]` BF16.
    // For small decode batches (`n_rows <= 8`, <= 4 MiB), run inline on the calling thread to eliminate
    // cross-rank OS mutex/condvar wakeup latency (4 ranks x 8 threads = 32-thread contention!).
    auto body = [&](uint32_t tid, uint32_t nw) {
        const uint32_t r_beg = (n_rows * tid) / nw;
        const uint32_t r_end = (n_rows * (tid + 1u)) / nw;
        uint32_t lv = 0u, lr = 0u, lh = 0u;
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const int32_t sid = row_slot_ids[r];
            const int32_t* tk = idx_topk + size_t(r) * kCompTileW;
            uint16_t* dst_kv = dst_sel_kv_bf16 + size_t(r) * kCompTileW * kKvDim;
            uint16_t* dst_mk = dst_sel_mask_bf16 + size_t(r) * kCompTileW;

            if (sid < 0 || static_cast<uint32_t>(sid) >= cfg_.max_batch) {
                std::fill(dst_mk, dst_mk + kCompTileW, kBf16NegInf);
                std::memset(dst_kv, 0, size_t(kCompTileW) * kRowBytes);
                continue;
            }
            const auto& tbl = slot_tables_[static_cast<size_t>(sid)];
            const uint32_t max_rows_slot = static_cast<uint32_t>(tbl.size()) * pr;
            for (uint32_t j = 0u; j < kCompTileW; ++j) {
                const int32_t row_i = tk[j];
                if (row_i < 0 || static_cast<uint32_t>(row_i) >= max_rows_slot) {
                    dst_mk[j] = kBf16NegInf;
                    std::memset(dst_kv + size_t(j) * kKvDim, 0, kRowBytes);
                    continue;
                }
                const uint32_t lp = static_cast<uint32_t>(row_i) / pr;
                const uint32_t off = static_cast<uint32_t>(row_i) % pr;
                const auto& pe = tbl[lp];
                if (pe.ram_page_id >= 0) {
                    const uint16_t* src = ram_row_ptr_unlocked(pe.ram_page_id, pool_idx, off);
                    std::memcpy(dst_kv + size_t(j) * kKvDim, src, kRowBytes);
                    dst_mk[j] = kBf16Zero;
                    ++lv;
                    ++lr;
                    if (pe.hbm_page_id >= 0) ++lh;
                } else {
                    dst_mk[j] = kBf16NegInf;
                    std::memset(dst_kv + size_t(j) * kKvDim, 0, kRowBytes);
                }
            }
        }
        tot_valid.fetch_add(lv, std::memory_order_relaxed);
        tot_ram.fetch_add(lr, std::memory_order_relaxed);
        tot_hbm.fetch_add(lh, std::memory_order_relaxed);
    };
    if (n_rows <= 8u) {
        body(0u, 1u);
    } else {
        workers_->run(body);
    }

    st.total_valid_refs = tot_valid.load(std::memory_order_relaxed);
    st.ram_rows_fetched = tot_ram.load(std::memory_order_relaxed);
    st.hbm_rows_hit = tot_hbm.load(std::memory_order_relaxed);
    st.unique_rows = st.ram_rows_fetched;
    st.gather_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

K6GatherStats PagedKvOffloadManager::gather_k6_selected_fp8_mt(uint32_t pool_idx,
                                                               std::span<const int32_t> row_slot_ids,
                                                               const int32_t* idx_topk,
                                                               uint8_t* dst_sel_kv_fp8,
                                                               uint16_t* dst_sel_mask_bf16) {
    const auto t0 = std::chrono::steady_clock::now();
    K6GatherStats st{};
    const uint32_t n_rows = static_cast<uint32_t>(row_slot_ids.size());
    if (pool_idx >= kNumPools || n_rows == 0u || !idx_topk || !dst_sel_kv_fp8 || !dst_sel_mask_bf16) {
        return st;
    }
    // Precomputed 64 KiB L1/L2-resident LUT: BF16 u16 -> Gaudi2 E4M3-143(bf16 * 0.25f) (bias=7, clip +-240.0).
    // Matches `direct_prefill_moe` Mode 7 (`pfm_bf16_256_to_f8(v, 0.25f)`) with 1 single load per element!
    static const std::array<uint8_t, 65536> kBf16QuarterToFp8 = []() {
        std::array<uint8_t, 65536> lut{};
        for (uint32_t b = 0; b < 65536u; ++b) {
            lut[b] = f32_to_fp8_143(bf16_to_f32(static_cast<uint16_t>(b)) * 0.25f);
        }
        return lut;
    }();
    const uint8_t* __restrict lut = kBf16QuarterToFp8.data();
    const uint32_t pr = page_rows(pool_idx);

    std::lock_guard<std::mutex> lk(mu_);
    std::atomic<uint32_t> tot_valid{0};
    std::atomic<uint32_t> tot_ram{0};
    std::atomic<uint32_t> tot_hbm{0};

    auto body = [&](uint32_t tid, uint32_t nw) {
        const uint32_t r_beg = (n_rows * tid) / nw;
        const uint32_t r_end = (n_rows * (tid + 1u)) / nw;
        uint32_t lv = 0u, lr = 0u, lh = 0u;
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const int32_t sid = row_slot_ids[r];
            const int32_t* tk = idx_topk + size_t(r) * kCompTileW;
            uint8_t* dst_kv = dst_sel_kv_fp8 + size_t(r) * kCompTileW * kKvDim;
            uint16_t* dst_mk = dst_sel_mask_bf16 + size_t(r) * kCompTileW;

            if (sid < 0 || static_cast<uint32_t>(sid) >= cfg_.max_batch) {
                std::fill(dst_mk, dst_mk + kCompTileW, kBf16NegInf);
                std::memset(dst_kv, 0, size_t(kCompTileW) * kKvDim);
                continue;
            }
            const auto& tbl = slot_tables_[static_cast<size_t>(sid)];
            const uint32_t max_rows_slot = static_cast<uint32_t>(tbl.size()) * pr;
            for (uint32_t j = 0u; j < kCompTileW; ++j) {
                const int32_t row_i = tk[j];
                uint8_t* __restrict drow = dst_kv + size_t(j) * kKvDim;
                if (row_i < 0 || static_cast<uint32_t>(row_i) >= max_rows_slot) {
                    dst_mk[j] = kBf16NegInf;
                    std::memset(drow, 0, kKvDim);
                    continue;
                }
                const uint32_t lp = static_cast<uint32_t>(row_i) / pr;
                const uint32_t off = static_cast<uint32_t>(row_i) % pr;
                const auto& pe = tbl[lp];
                if (pe.ram_page_id >= 0) {
                    const uint16_t* __restrict srow = ram_row_ptr_unlocked(pe.ram_page_id, pool_idx, off);
                    for (uint32_t c = 0u; c < kKvDim; c += 8u) {
                        drow[c + 0u] = lut[srow[c + 0u]];
                        drow[c + 1u] = lut[srow[c + 1u]];
                        drow[c + 2u] = lut[srow[c + 2u]];
                        drow[c + 3u] = lut[srow[c + 3u]];
                        drow[c + 4u] = lut[srow[c + 4u]];
                        drow[c + 5u] = lut[srow[c + 5u]];
                        drow[c + 6u] = lut[srow[c + 6u]];
                        drow[c + 7u] = lut[srow[c + 7u]];
                    }
                    dst_mk[j] = kBf16Zero;
                    ++lv;
                    ++lr;
                    if (pe.hbm_page_id >= 0) ++lh;
                } else {
                    dst_mk[j] = kBf16NegInf;
                    std::memset(drow, 0, kKvDim);
                }
            }
        }
        tot_valid.fetch_add(lv, std::memory_order_relaxed);
        tot_ram.fetch_add(lr, std::memory_order_relaxed);
        tot_hbm.fetch_add(lh, std::memory_order_relaxed);
    };
    if (n_rows <= 8u) {
        body(0u, 1u);
    } else {
        workers_->run(body);
    }

    st.total_valid_refs = tot_valid.load(std::memory_order_relaxed);
    st.ram_rows_fetched = tot_ram.load(std::memory_order_relaxed);
    st.hbm_rows_hit = tot_hbm.load(std::memory_order_relaxed);
    st.unique_rows = st.ram_rows_fetched;
    st.gather_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

K6GatherStats PagedKvOffloadManager::gather_k6_unique_mt(uint32_t pool_idx,
                                                         std::span<const int32_t> row_slot_ids,
                                                         const int32_t* idx_topk,
                                                         uint16_t* dst_unique_kv_bf16,
                                                         uint32_t max_unique_rows,
                                                         int32_t* dst_remap) {
    const auto t0 = std::chrono::steady_clock::now();
    K6GatherStats st{};
    const uint32_t n_rows = static_cast<uint32_t>(row_slot_ids.size());
    if (pool_idx >= kNumPools || n_rows == 0u || !idx_topk || !dst_unique_kv_bf16 || !dst_remap) {
        return st;
    }
    const uint32_t pr = page_rows(pool_idx);

    std::lock_guard<std::mutex> lk(mu_);

    // Step 1: Deduplicate `(slot_id, row_i)` across all speculative rows of each slot!
    struct UniqueReq {
        int32_t sid;
        uint32_t row_i;
    };
    std::vector<UniqueReq> unique_list;
    unique_list.reserve(std::min<uint32_t>(max_unique_rows, n_rows * 128u));
    std::unordered_map<uint64_t, int32_t> seen;
    seen.reserve(std::min<size_t>(max_unique_rows, size_t(n_rows) * 192u));

    uint32_t tot_valid = 0u;
    uint32_t hbm_hits = 0u;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const int32_t sid = row_slot_ids[r];
        const int32_t* tk = idx_topk + size_t(r) * kCompTileW;
        int32_t* rm = dst_remap + size_t(r) * kCompTileW;
        if (sid < 0 || static_cast<uint32_t>(sid) >= cfg_.max_batch) {
            std::fill(rm, rm + kCompTileW, -1);
            continue;
        }
        const auto& tbl = slot_tables_[static_cast<size_t>(sid)];
        const uint32_t max_rows_slot = static_cast<uint32_t>(tbl.size()) * pr;
        for (uint32_t j = 0u; j < kCompTileW; ++j) {
            const int32_t row_i = tk[j];
            if (row_i < 0 || static_cast<uint32_t>(row_i) >= max_rows_slot) {
                rm[j] = -1;
                continue;
            }
            const uint32_t lp = static_cast<uint32_t>(row_i) / pr;
            const auto& pe = tbl[lp];
            if (pe.ram_page_id < 0) {
                rm[j] = -1;
                continue;
            }
            ++tot_valid;
            const uint64_t key = (uint64_t(static_cast<uint32_t>(sid)) << 32) | uint64_t(static_cast<uint32_t>(row_i));
            auto [it, inserted] = seen.emplace(key, static_cast<int32_t>(unique_list.size()));
            if (inserted) {
                if (unique_list.size() >= max_unique_rows) {
                    seen.erase(it);
                    rm[j] = -1;
                    continue;
                }
                if (pe.hbm_page_id >= 0) ++hbm_hits;
                unique_list.push_back({sid, static_cast<uint32_t>(row_i)});
            }
            rm[j] = it->second;
        }
    }

    // Step 2: Multi-threaded parallel copy of ONLY the unique rows into compact pinned `dst_unique_kv_bf16`!
    const uint32_t n_u = static_cast<uint32_t>(unique_list.size());
    workers_->run([&](uint32_t tid, uint32_t nw) {
        const uint32_t u_beg = (n_u * tid) / nw;
        const uint32_t u_end = (n_u * (tid + 1u)) / nw;
        for (uint32_t u = u_beg; u < u_end; ++u) {
            const auto& req = unique_list[u];
            const uint32_t lp = req.row_i / pr;
            const uint32_t off = req.row_i % pr;
            const auto& pe = slot_tables_[static_cast<size_t>(req.sid)][lp];
            const uint16_t* src = ram_row_ptr_unlocked(pe.ram_page_id, pool_idx, off);
            std::memcpy(dst_unique_kv_bf16 + size_t(u) * kKvDim, src, kRowBytes);
        }
    });

    st.total_valid_refs = tot_valid;
    st.unique_rows = n_u;
    st.ram_rows_fetched = n_u;
    st.hbm_rows_hit = hbm_hits;
    st.gather_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return st;
}

uint32_t PagedKvOffloadManager::used_hbm_pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_.hbm_hot_pages - static_cast<uint32_t>(free_hbm_pages_.size());
}

uint32_t PagedKvOffloadManager::used_ram_pages() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<uint32_t>(ram_pages_.size() - free_ram_pages_.size());
}

uint64_t PagedKvOffloadManager::ram_bytes_used() const {
    return uint64_t(used_ram_pages()) * ram_page_bytes_;
}

}  // namespace ep4_direct
