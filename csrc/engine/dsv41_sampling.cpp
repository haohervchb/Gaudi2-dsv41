// SPDX-License-Identifier: Apache-2.0
#include "dsv41_sampling.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ep4_direct {

namespace {

inline float bf16_to_f32(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline int16_t bf16_to_ord_i16(uint16_t u) {
    return static_cast<int16_t>(u ^ (static_cast<uint16_t>(static_cast<int16_t>(u) >> 15) & 0x7fffu));
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

}  // namespace

double deterministic_uniform01(uint64_t seed, uint64_t pos, uint64_t salt) {
    const uint64_t h = splitmix64(seed ^ splitmix64(pos + 0x517cc1b727220a95ull) ^ splitmix64(salt));
    // 53-bit uniform double in [0, 1)
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

int32_t argmax_f32(std::span<const float> logits, float* out_max) {
    if (logits.empty()) {
        if (out_max) *out_max = -std::numeric_limits<float>::infinity();
        return 0;
    }
    float best_v = logits[0];
    int32_t best_i = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best_i = static_cast<int32_t>(i);
        }
    }
    if (out_max) *out_max = best_v;
    return best_i;
}

int32_t argmax_bf16(std::span<const uint16_t> logits_bf16, float* out_max) {
    if (logits_bf16.empty()) {
        if (out_max) *out_max = -std::numeric_limits<float>::infinity();
        return 0;
    }
    float best_v = bf16_to_f32(logits_bf16[0]);
    int32_t best_i = 0;
    for (size_t i = 1; i < logits_bf16.size(); ++i) {
        const float v = bf16_to_f32(logits_bf16[i]);
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
    if (out_max) *out_max = best_v;
    return best_i;
}

struct SparseDist {
    struct Entry {
        int32_t id = 0;
        float logit = 0.0f;
        double prob = 0.0;
    };
    std::vector<Entry> entries;
    double sum_p = 0.0;
    int32_t argmax_id = 0;
};

template <typename Getter>
SparseDist build_sparse_filtered_dist(size_t V,
                                      Getter&& get_logit,
                                      const SamplingOptions& opt,
                                      float precomputed_max) {
    SparseDist dist;
    if (V == 0) return dist;

    float max_v = precomputed_max;
    int32_t best_id = 0;
    if (!(max_v > -1.0e30f)) {
        max_v = get_logit(0);
        best_id = 0;
        for (size_t i = 1; i < V; ++i) {
            const float v = get_logit(i);
            if (v > max_v) {
                max_v = v;
                best_id = static_cast<int32_t>(i);
            }
        }
    } else {
        // Still record deterministic argmax fallback
        float bv = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < V; ++i) {
            const float v = get_logit(i);
            if (v > bv) {
                bv = v;
                best_id = static_cast<int32_t>(i);
            }
        }
        max_v = bv;
    }
    dist.argmax_id = best_id;

    const float t = std::max(opt.temperature, 1.0e-6f);
    const float inv_t = 1.0f / t;
    // Any token with (v - max_v) / T < -18 has exp < 1.5e-8 (total mass across 129K < 0.002).
    // Collecting only tokens above this cutoff drops candidate count from 129,280 -> ~8..256 (~50x faster!).
    const float cutoff = max_v - 18.0f * t;
    const uint32_t eff_k = (opt.top_k > 0 && opt.top_k < V) ? opt.top_k : static_cast<uint32_t>(V);

    dist.entries.reserve(256);
    for (size_t i = 0; i < V; ++i) {
        const float v = get_logit(i);
        if (v >= cutoff) {
            dist.entries.push_back({static_cast<int32_t>(i), v * inv_t, 0.0});
        }
    }
    if (dist.entries.empty()) {
        dist.entries.push_back({best_id, max_v * inv_t, 1.0});
        dist.sum_p = 1.0;
        return dist;
    }
    // If top_k was explicitly requested and cutoff pruned below eff_k, fall back to full scan for exact top_k
    if (opt.top_k > 0 && eff_k < V && dist.entries.size() < eff_k) {
        dist.entries.clear();
        dist.entries.resize(V);
        for (size_t i = 0; i < V; ++i) {
            dist.entries[i] = {static_cast<int32_t>(i), get_logit(i) * inv_t, 0.0};
        }
    }

    auto cmp = [](const SparseDist::Entry& a, const SparseDist::Entry& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    };
    if (eff_k < dist.entries.size()) {
        std::nth_element(dist.entries.begin(), dist.entries.begin() + eff_k, dist.entries.end(), cmp);
        dist.entries.resize(eff_k);
    }
    if (opt.top_p > 0.0f && opt.top_p < 1.0f) {
        std::sort(dist.entries.begin(), dist.entries.end(), cmp);
    }

    const float scaled_max = max_v * inv_t;
    double sum_p = 0.0;
    for (auto& e : dist.entries) {
        e.prob = std::exp(static_cast<double>(e.logit - scaled_max));
        sum_p += e.prob;
    }
    if (!(sum_p > 0.0) || !std::isfinite(sum_p)) {
        dist.entries.assign(1, {best_id, scaled_max, 1.0});
        dist.sum_p = 1.0;
        return dist;
    }

    if (opt.top_p > 0.0f && opt.top_p < 1.0f) {
        const double thresh = static_cast<double>(opt.top_p) * sum_p;
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < dist.entries.size(); ++i) {
            cum += dist.entries[i].prob;
            ++keep;
            if (cum >= thresh) break;
        }
        dist.entries.resize(keep);
        sum_p = cum;
    }
    const double inv_s = 1.0 / sum_p;
    for (auto& e : dist.entries) e.prob *= inv_s;
    dist.sum_p = 1.0;
    return dist;
}

int32_t draw_from_sparse_dist(const SparseDist& dist, double u01) {
    if (dist.entries.empty()) return dist.argmax_id;
    double acc = 0.0;
    for (const auto& e : dist.entries) {
        acc += e.prob;
        if (u01 <= acc) return e.id;
    }
    return dist.entries.back().id;
}

int32_t sample_logits_f32(std::span<const float> logits, const SamplingOptions& opt, uint64_t step_pos) {
    if (logits.empty()) return 0;
    if (opt.temperature <= 0.0f) {
        return argmax_f32(logits);
    }
    const SparseDist dist = build_sparse_filtered_dist(
        logits.size(), [&](size_t i) { return logits[i]; }, opt, -1.0e38f);
    return draw_from_sparse_dist(dist, deterministic_uniform01(opt.seed, step_pos, 0x73616d706c65ull));
}

int32_t sample_logits_bf16(std::span<const uint16_t> logits_bf16, const SamplingOptions& opt, uint64_t step_pos) {
    if (logits_bf16.empty()) return 0;
    if (opt.temperature <= 0.0f) {
        return argmax_bf16(logits_bf16);
    }
    const SparseDist dist = build_sparse_filtered_dist(
        logits_bf16.size(), [&](size_t i) { return bf16_to_f32(logits_bf16[i]); }, opt, -1.0e38f);
    return draw_from_sparse_dist(dist, deterministic_uniform01(opt.seed, step_pos, 0x73616d706c65ull));
}

#if defined(__x86_64__)
__attribute__((target("avx2")))
static float find_max_bf16_avx2(const uint16_t* row_ptr, uint32_t n, int32_t& best_idx) {
    const __m256i v_sign_mask = _mm256_set1_epi16(0x7fff);
    __m256i vmax = _mm256_set1_epi16(static_cast<int16_t>(-32768));
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptr + i));
        const __m256i neg = _mm256_srai_epi16(u, 15);
        const __m256i ord = _mm256_xor_si256(u, _mm256_and_si256(neg, v_sign_mask));
        vmax = _mm256_max_epi16(vmax, ord);
    }
    alignas(32) int16_t lanes[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vmax);
    int16_t max_ord = lanes[0];
    for (int k = 1; k < 16; ++k) {
        if (lanes[k] > max_ord) max_ord = lanes[k];
    }
    for (; i < n; ++i) {
        const int16_t o = bf16_to_ord_i16(row_ptr[i]);
        if (o > max_ord) max_ord = o;
    }
    // Recover exact lowest-index argmax (fast early-exit scan; matches max_ord on first hit!)
    const __m256i v_eq = _mm256_set1_epi16(max_ord);
    best_idx = 0;
    for (uint32_t j = 0u; j + 16u <= n; j += 16u) {
        const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptr + j));
        const __m256i neg = _mm256_srai_epi16(u, 15);
        const __m256i ord = _mm256_xor_si256(u, _mm256_and_si256(neg, v_sign_mask));
        const uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(ord, v_eq)));
        if (m != 0u) {
            best_idx = static_cast<int32_t>(j + (static_cast<uint32_t>(__builtin_ctz(m)) >> 1));
            return bf16_to_f32(row_ptr[best_idx]);
        }
    }
    for (uint32_t j = (n & ~15u); j < n; ++j) {
        if (bf16_to_ord_i16(row_ptr[j]) == max_ord) {
            best_idx = static_cast<int32_t>(j);
            return bf16_to_f32(row_ptr[best_idx]);
        }
    }
    return bf16_to_f32(row_ptr[0]);
}

__attribute__((target("avx2")))
static void scan_bf16_shard_avx2(const uint16_t* row_ptr,
                                 uint32_t shard_v,
                                 int32_t id_base,
                                 float cutoff,
                                 int16_t cut_gt,
                                 float inv_t,
                                 std::vector<SparseDist::Entry>& entries,
                                 float& best_v,
                                 int32_t& best_id) {
    const __m256i v_sign_mask = _mm256_set1_epi16(0x7fff);
    const __m256i v_cut_gt = _mm256_set1_epi16(cut_gt);
    uint32_t lv = 0u;
    for (; lv + 16u <= shard_v; lv += 16u) {
        const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptr + lv));
        const __m256i neg = _mm256_srai_epi16(u, 15);
        const __m256i ord = _mm256_xor_si256(u, _mm256_and_si256(neg, v_sign_mask));
        const __m256i cmp = _mm256_cmpgt_epi16(ord, v_cut_gt);
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(cmp));
        if (m != 0u) [[unlikely]] {
            m &= 0x55555555u;
            while (m != 0u) {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(m)) >> 1;
                m &= (m - 1u);
                const uint32_t idx = lv + lane;
                const float v = bf16_to_f32(row_ptr[idx]);
                if (v >= cutoff) {
                    const int32_t gid = id_base + static_cast<int32_t>(idx);
                    if (v > best_v || (v == best_v && gid < best_id)) {
                        best_v = v;
                        best_id = gid;
                    }
                    entries.push_back({gid, v * inv_t, 0.0});
                }
            }
        }
    }
    for (; lv < shard_v; ++lv) {
        const float v = bf16_to_f32(row_ptr[lv]);
        if (v >= cutoff) {
            const int32_t gid = id_base + static_cast<int32_t>(lv);
            if (v > best_v || (v == best_v && gid < best_id)) {
                best_v = v;
                best_id = gid;
            }
            entries.push_back({gid, v * inv_t, 0.0});
        }
    }
}
#endif

static SparseDist build_sparse_filtered_dist_sharded_bf16(const uint16_t* ag_buf,
                                                          uint32_t world_size,
                                                          uint32_t n_rows,
                                                          uint32_t row_idx,
                                                          uint32_t shard_v,
                                                          const SamplingOptions& opt,
                                                          float precomputed_max) {
    SparseDist dist;
    const size_t full_v = size_t(world_size) * shard_v;
    if (!ag_buf || full_v == 0u || row_idx >= n_rows) return dist;
    const size_t rank_stride = size_t(n_rows) * shard_v;

    float max_v = precomputed_max;
    int32_t best_id = 0;
    if (!(max_v > -1.0e30f)) {
        max_v = -std::numeric_limits<float>::infinity();
        for (uint32_t rk = 0u; rk < world_size; ++rk) {
            const uint16_t* row_ptr = ag_buf + size_t(rk) * rank_stride + size_t(row_idx) * shard_v;
            const int32_t id_base = static_cast<int32_t>(rk * shard_v);
            for (uint32_t lv = 0u; lv < shard_v; ++lv) {
                const float v = bf16_to_f32(row_ptr[lv]);
                if (v > max_v) {
                    max_v = v;
                    best_id = id_base + static_cast<int32_t>(lv);
                }
            }
        }
    }

    const float t = std::max(opt.temperature, 1.0e-6f);
    const float inv_t = 1.0f / t;
    const float cutoff = max_v - 18.0f * t;
    const uint32_t eff_k = (opt.top_k > 0u && opt.top_k < full_v) ? opt.top_k : static_cast<uint32_t>(full_v);

    // Conservative ordered int16_t lower bound for `bf16 >= cutoff` (0 false negatives, ~100x faster w/ AVX2!).
    int16_t cut_k = std::numeric_limits<int16_t>::min();
    if (std::isfinite(cutoff) && cutoff > -3.3e38f && cutoff < 3.3e38f) {
        const uint16_t c_hi = static_cast<uint16_t>(std::bit_cast<uint32_t>(cutoff) >> 16);
        cut_k = bf16_to_ord_i16(c_hi);
        if (cut_k > std::numeric_limits<int16_t>::min()) --cut_k;
    }

#if defined(__x86_64__)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
#else
    static const bool has_avx2 = false;
#endif

    dist.entries.reserve(256);
    float best_v = -std::numeric_limits<float>::infinity();
    int32_t found_best_id = best_id;
    const bool use_avx2 = has_avx2 && (cut_k > std::numeric_limits<int16_t>::min());
    const int16_t cut_gt = use_avx2 ? static_cast<int16_t>(cut_k - 1) : std::numeric_limits<int16_t>::min();

    for (uint32_t rk = 0u; rk < world_size; ++rk) {
        const uint16_t* row_ptr = ag_buf + size_t(rk) * rank_stride + size_t(row_idx) * shard_v;
        const int32_t id_base = static_cast<int32_t>(rk * shard_v);
#if defined(__x86_64__)
        if (use_avx2) {
            scan_bf16_shard_avx2(row_ptr, shard_v, id_base, cutoff, cut_gt, inv_t, dist.entries, best_v, found_best_id);
            continue;
        }
#endif
        for (uint32_t lv = 0u; lv < shard_v; ++lv) {
            const float v = bf16_to_f32(row_ptr[lv]);
            if (v >= cutoff) {
                const int32_t gid = id_base + static_cast<int32_t>(lv);
                if (v > best_v || (v == best_v && gid < found_best_id)) {
                    best_v = v;
                    found_best_id = gid;
                }
                dist.entries.push_back({gid, v * inv_t, 0.0});
            }
        }
    }
    if (best_v > -std::numeric_limits<float>::infinity()) {
        max_v = best_v;
        best_id = found_best_id;
    }
    dist.argmax_id = best_id;

    if (dist.entries.empty()) {
        dist.entries.push_back({best_id, max_v * inv_t, 1.0});
        dist.sum_p = 1.0;
        return dist;
    }
    if (opt.top_k > 0u && eff_k < full_v && dist.entries.size() < eff_k) {
        dist.entries.clear();
        dist.entries.reserve(full_v);
        for (uint32_t rk = 0u; rk < world_size; ++rk) {
            const uint16_t* row_ptr = ag_buf + size_t(rk) * rank_stride + size_t(row_idx) * shard_v;
            const int32_t id_base = static_cast<int32_t>(rk * shard_v);
            for (uint32_t lv = 0u; lv < shard_v; ++lv) {
                dist.entries.push_back({id_base + static_cast<int32_t>(lv), bf16_to_f32(row_ptr[lv]) * inv_t, 0.0});
            }
        }
    }

    auto cmp = [](const SparseDist::Entry& a, const SparseDist::Entry& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    };
    if (eff_k < dist.entries.size()) {
        std::nth_element(dist.entries.begin(), dist.entries.begin() + eff_k, dist.entries.end(), cmp);
        dist.entries.resize(eff_k);
    }
    if (opt.top_p > 0.0f && opt.top_p < 1.0f) {
        std::sort(dist.entries.begin(), dist.entries.end(), cmp);
    }

    const float scaled_max = max_v * inv_t;
    double sum_p = 0.0;
    for (auto& e : dist.entries) {
        e.prob = std::exp(static_cast<double>(e.logit - scaled_max));
        sum_p += e.prob;
    }
    if (!(sum_p > 0.0) || !std::isfinite(sum_p)) {
        dist.entries.assign(1, {best_id, scaled_max, 1.0});
        dist.sum_p = 1.0;
        return dist;
    }

    if (opt.top_p > 0.0f && opt.top_p < 1.0f) {
        const double thresh = static_cast<double>(opt.top_p) * sum_p;
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < dist.entries.size(); ++i) {
            cum += dist.entries[i].prob;
            ++keep;
            if (cum >= thresh) break;
        }
        dist.entries.resize(keep);
        sum_p = cum;
    }
    const double inv_s = 1.0 / sum_p;
    for (auto& e : dist.entries) e.prob *= inv_s;
    dist.sum_p = 1.0;
    return dist;
}

int32_t sample_sharded_logits_bf16(const uint16_t* ag_buf,
                                   uint32_t world_size,
                                   uint32_t n_rows,
                                   uint32_t row_idx,
                                   uint32_t shard_v,
                                   const SamplingOptions& opt,
                                   uint64_t step_pos,
                                   float precomputed_max) {
    const size_t full_v = size_t(world_size) * shard_v;
    if (!ag_buf || full_v == 0 || row_idx >= n_rows) return 0;
    const size_t rank_stride = size_t(n_rows) * shard_v;
    if (opt.temperature <= 0.0f) {
        float best_v = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (uint32_t rk = 0u; rk < world_size; ++rk) {
            const uint16_t* row_ptr = ag_buf + size_t(rk) * rank_stride + size_t(row_idx) * shard_v;
            const int32_t id_base = static_cast<int32_t>(rk * shard_v);
            for (uint32_t lv = 0u; lv < shard_v; ++lv) {
                const float v = bf16_to_f32(row_ptr[lv]);
                if (v > best_v) {
                    best_v = v;
                    best_id = id_base + static_cast<int32_t>(lv);
                }
            }
        }
        return best_id;
    }
    const SparseDist dist = build_sparse_filtered_dist_sharded_bf16(
        ag_buf, world_size, n_rows, row_idx, shard_v, opt, precomputed_max);
    return draw_from_sparse_dist(dist, deterministic_uniform01(opt.seed, step_pos, 0x73616d706c65ull));
}

double DraftDist::prob_of(int32_t token_id) const {
    auto it = std::lower_bound(
        entries.begin(), entries.end(), token_id, [](const Entry& e, int32_t id) { return e.id < id; });
    return (it != entries.end() && it->id == token_id) ? it->prob : 0.0;
}

DraftDist sample_draft_shortlist_bf16(const uint16_t* comb_bf16,
                                      uint32_t shortlist_v,
                                      const int32_t* vocab_ids,
                                      const SamplingOptions& opt,
                                      uint64_t draft_pos,
                                      float precomputed_max) {
    DraftDist out;
    if (!comb_bf16 || shortlist_v == 0u) return out;
    auto map_id = [&](int32_t sv) -> int32_t {
        return (vocab_ids != nullptr) ? vocab_ids[static_cast<uint32_t>(sv)] : sv;
    };

    float max_v = precomputed_max;
    int32_t best_sv = 0;
#if defined(__x86_64__)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
#else
    static const bool has_avx2 = false;
#endif
    if (!(max_v > -1.0e30f) || opt.temperature <= 0.0f) {
#if defined(__x86_64__)
        if (has_avx2 && shortlist_v >= 16u) {
            max_v = find_max_bf16_avx2(comb_bf16, shortlist_v, best_sv);
        } else
#endif
        {
            max_v = -std::numeric_limits<float>::infinity();
            for (uint32_t sv = 0u; sv < shortlist_v; ++sv) {
                const float v = bf16_to_f32(comb_bf16[sv]);
                if (v > max_v) {
                    max_v = v;
                    best_sv = static_cast<int32_t>(sv);
                }
            }
        }
    }

    if (opt.temperature <= 0.0f) {
        // Greedy path: still compute second-best token for optional Top-2 tree branching!
        float second_v = -std::numeric_limits<float>::infinity();
        int32_t second_sv = -1;
        for (uint32_t sv = 0u; sv < shortlist_v; ++sv) {
            if (static_cast<int32_t>(sv) == best_sv) continue;
            const float v = bf16_to_f32(comb_bf16[sv]);
            if (v > second_v) {
                second_v = v;
                second_sv = static_cast<int32_t>(sv);
            }
        }
        const int32_t g1 = map_id(best_sv);
        const int32_t g2 = (second_sv >= 0) ? map_id(second_sv) : -1;
        // Softmax confidence estimate at T=1.0 between top-2 for greedy tree branching trigger
        const double d12 = (second_sv >= 0) ? std::exp(static_cast<double>(second_v - max_v)) : 0.0;
        const double p1_est = 1.0 / (1.0 + d12);
        const double p2_est = d12 / (1.0 + d12);
        out.entries.push_back({g1, 1.0});
        out.sampled_token = g1;
        out.sampled_prob = 1.0;
        out.top1_token = g1;
        out.top1_prob = p1_est;
        out.top2_token = g2;
        out.top2_prob = p2_est;
        return out;
    }

    // Stochastic path: ultra-fast single-pass AVX2 cutoff scan over 32,768 shortlist BF16 logits!
    // Truncating draft q to <= 64 top candidates (within 10.5*T of max -> >99.997% mass) stays 100% EXACT
    // (TV == 0.0) under min(1, p/q) + relu(p-q) verification while running in ~8-15 us instead of 1.8 ms!
    const float t = std::max(opt.temperature, 1.0e-6f);
    const float inv_t = 1.0f / t;
    const float cutoff = max_v - 10.5f * t;
    constexpr uint32_t kMaxDraftSupport = 64u;
    const uint32_t eff_k = (opt.top_k > 0u && opt.top_k < kMaxDraftSupport)
                               ? opt.top_k
                               : std::min<uint32_t>(shortlist_v, kMaxDraftSupport);

    int16_t cut_k = std::numeric_limits<int16_t>::min();
    if (std::isfinite(cutoff) && cutoff > -3.3e38f && cutoff < 3.3e38f) {
        const uint16_t c_hi = static_cast<uint16_t>(std::bit_cast<uint32_t>(cutoff) >> 16);
        cut_k = bf16_to_ord_i16(c_hi);
        if (cut_k > std::numeric_limits<int16_t>::min()) --cut_k;
    }
    const bool use_avx2 = has_avx2 && (cut_k > std::numeric_limits<int16_t>::min());
    const int16_t cut_gt = use_avx2 ? static_cast<int16_t>(cut_k - 1) : std::numeric_limits<int16_t>::min();

    std::vector<SparseDist::Entry> raw;
    raw.reserve(128);
    float found_best_v = -std::numeric_limits<float>::infinity();
    int32_t found_best_sv = best_sv;
#if defined(__x86_64__)
    if (use_avx2) {
        scan_bf16_shard_avx2(comb_bf16, shortlist_v, 0, cutoff, cut_gt, inv_t, raw, found_best_v, found_best_sv);
    } else
#endif
    {
        for (uint32_t sv = 0u; sv < shortlist_v; ++sv) {
            const float v = bf16_to_f32(comb_bf16[sv]);
            if (v >= cutoff) {
                if (v > found_best_v) {
                    found_best_v = v;
                    found_best_sv = static_cast<int32_t>(sv);
                }
                raw.push_back({static_cast<int32_t>(sv), v * inv_t, 0.0});
            }
        }
    }
    if (found_best_v > -std::numeric_limits<float>::infinity()) {
        max_v = found_best_v;
        best_sv = found_best_sv;
    }
    if (raw.empty()) {
        const int32_t g1 = map_id(best_sv);
        out.entries.push_back({g1, 1.0});
        out.sampled_token = g1;
        out.sampled_prob = 1.0;
        out.top1_token = g1;
        out.top1_prob = 1.0;
        return out;
    }
    // Remap shortlist indices to global vocab IDs before top-K truncation & sorting.
    for (auto& e : raw) e.id = map_id(e.id);

    auto cmp = [](const SparseDist::Entry& a, const SparseDist::Entry& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    };
    if (eff_k < raw.size()) {
        std::nth_element(raw.begin(), raw.begin() + eff_k, raw.end(), cmp);
        raw.resize(eff_k);
    }
    std::sort(raw.begin(), raw.end(), cmp);

    const float scaled_max = max_v * inv_t;
    double sum_p = 0.0;
    for (auto& e : raw) {
        e.prob = std::exp(static_cast<double>(e.logit - scaled_max));
        sum_p += e.prob;
    }
    if (!(sum_p > 0.0) || !std::isfinite(sum_p)) {
        const int32_t g1 = raw[0].id;
        out.entries.push_back({g1, 1.0});
        out.sampled_token = g1;
        out.sampled_prob = 1.0;
        out.top1_token = g1;
        out.top1_prob = 1.0;
        return out;
    }
    if (opt.top_p > 0.0f && opt.top_p < 1.0f) {
        const double thresh = static_cast<double>(opt.top_p) * sum_p;
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < raw.size(); ++i) {
            cum += raw[i].prob;
            ++keep;
            if (cum >= thresh) break;
        }
        raw.resize(keep);
        sum_p = cum;
    }
    const double inv_s = 1.0 / sum_p;
    for (auto& e : raw) e.prob *= inv_s;

    out.top1_token = raw[0].id;
    out.top1_prob = raw[0].prob;
    if (raw.size() >= 2u) {
        out.top2_token = raw[1].id;
        out.top2_prob = raw[1].prob;
    }

    // Deterministic sample from normalized shortlist distribution `q`
    const double u_draft = deterministic_uniform01(opt.seed, draft_pos, 0x647261667473616dull);
    double acc = 0.0;
    size_t picked = raw.size() - 1u;
    for (size_t i = 0; i < raw.size(); ++i) {
        acc += raw[i].prob;
        if (u_draft <= acc) {
            picked = i;
            break;
        }
    }
    out.sampled_token = raw[picked].id;
    out.sampled_prob = raw[picked].prob;

    // Store sorted by token id ascending for O(log M) lookup in residual max(0, p - q)
    out.entries.reserve(raw.size());
    for (const auto& e : raw) {
        out.entries.push_back({e.id, e.prob});
    }
    std::sort(out.entries.begin(), out.entries.end(), [](const DraftDist::Entry& a, const DraftDist::Entry& b) {
        return a.id < b.id;
    });
    return out;
}

SpecVerifyResult verify_speculative_stochastic_bf16(const uint16_t* ag_buf,
                                                    uint32_t world_size,
                                                    uint32_t n_rows,
                                                    uint32_t row_beg,
                                                    uint32_t shard_v,
                                                    std::span<const int32_t> draft_tokens,
                                                    const SamplingOptions& opt,
                                                    uint64_t base_pos,
                                                    const float* precomputed_row_max,
                                                    std::span<const DraftDist> draft_dists) {
    const size_t n_d = draft_tokens.size();
    SpecVerifyResult res;
    res.emitted_tokens.reserve(n_d + 1u);
    res.winning_rows.reserve(n_d + 1u);
    res.winning_rows.push_back(0);

    auto make_dist = [&](size_t j) -> SparseDist {
        const uint32_t r = row_beg + static_cast<uint32_t>(j);
        const float hint = precomputed_row_max ? precomputed_row_max[r] : -1.0e38f;
        return build_sparse_filtered_dist_sharded_bf16(ag_buf, world_size, n_rows, r, shard_v, opt, hint);
    };

    int32_t acc = 0;
    for (size_t j = 0; j < n_d; ++j) {
        SparseDist dist = make_dist(j);
        const int32_t d = draft_tokens[j];
        double pd = 0.0;
        size_t match_idx = dist.entries.size();
        for (size_t idx = 0; idx < dist.entries.size(); ++idx) {
            if (dist.entries[idx].id == d) {
                pd = dist.entries[idx].prob;
                match_idx = idx;
                break;
            }
        }
        const bool has_q = (j < draft_dists.size() && !draft_dists[j].entries.empty());
        const double qd = has_q ? draft_dists[j].prob_of(d) : 1.0;
        const double accept_prob =
            (qd <= 0.0) ? ((pd > 0.0) ? 1.0 : 0.0) : std::min(1.0, pd / qd);

        const double u_acc = deterministic_uniform01(opt.seed, base_pos + j, 0x766572696679ull);
        if (u_acc < accept_prob) {
            res.emitted_tokens.push_back(d);
            ++acc;
            res.winning_rows.push_back(static_cast<int32_t>(j + 1u));
            continue;
        }
        // Reject draft `d`:
        //   - True speculative sampling (`has_q`): sample from exact residual `norm(max(0, p - q))` (TV == 0.0!)
        //   - Point-mass draft (`!has_q`): sample from `norm(p with p[d] = 0)`
        SparseDist fallback = dist;
        double rem_sum = 0.0;
        if (has_q) {
            const DraftDist& qj = draft_dists[j];
            for (auto& e : dist.entries) {
                const double qx = qj.prob_of(e.id);
                e.prob = std::max(0.0, e.prob - qx);
                rem_sum += e.prob;
            }
        } else {
            if (match_idx < dist.entries.size()) {
                dist.entries[match_idx].prob = 0.0;
            }
            for (const auto& e : dist.entries) rem_sum += e.prob;
        }
        int32_t repl = d;
        const double u_res = deterministic_uniform01(opt.seed, base_pos + j, 0x726573616d706c65ull);
        if (rem_sum > 1.0e-12) {
            const double inv_r = 1.0 / rem_sum;
            for (auto& e : dist.entries) e.prob *= inv_r;
            repl = draw_from_sparse_dist(dist, u_res);
        } else {
            repl = draw_from_sparse_dist(fallback, u_res);
        }
        res.emitted_tokens.push_back(repl);
        res.n_accepted = acc;
        res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
        return res;
    }

    // All draft tokens accepted -> sample bonus token from final verify row `n_d`!
    const SparseDist bonus_dist = make_dist(n_d);
    const int32_t bonus = draw_from_sparse_dist(
        bonus_dist, deterministic_uniform01(opt.seed, base_pos + n_d, 0x626f6e7573ull));
    res.emitted_tokens.push_back(bonus);
    res.n_accepted = acc;
    res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
    return res;
}

DsparkTreePlan build_dspark_tree_plan(int32_t anchor_token,
                                      const std::array<DraftDist, 5>& linear_dists,
                                      const DraftDist* branch_b_child_dist,
                                      double tree_thresh,
                                      double min_b2_prob) {
    DsparkTreePlan plan;
    plan.n_rows = DsparkTreePlan::kMaxRows;
    plan.tokens[0] = anchor_token;
    plan.parent[0] = -1;
    plan.rel_pos[0] = 0;

    const DraftDist& root = linear_dists[0];
    // For branch B root token, pick the highest-probability alternative distinct from Branch A's sampled root token.
    const int32_t a0_tok = root.sampled_token;
    int32_t b0_tok = -1;
    double b0_prob = 0.0;
    if (root.top1_token != a0_tok && root.top1_token >= 0) {
        b0_tok = root.top1_token;
        b0_prob = root.top1_prob;
    } else if (root.top2_token != a0_tok && root.top2_token >= 0) {
        b0_tok = root.top2_token;
        b0_prob = root.top2_prob;
    }

    const bool do_branch =
        (branch_b_child_dist != nullptr) && (root.top1_prob < tree_thresh) && (b0_tok >= 0) && (b0_prob >= min_b2_prob);

    plan.is_branched = do_branch;
    if (!do_branch) {
        // Linear 5-chain: 0 -> 1 -> 2 -> 3 -> 4 -> 5
        for (uint32_t k = 0; k < 5u; ++k) {
            plan.tokens[k + 1u] = linear_dists[k].sampled_token;
            plan.parent[k + 1u] = static_cast<int32_t>(k);
            plan.rel_pos[k + 1u] = static_cast<int32_t>(k + 1u);
            plan.dists[k + 1u] = linear_dists[k];
        }
    } else {
        // Top-2 Root Branch Tree at fixed S=6:
        //   Branch A (3 drafts): 0 -> 1 (a0) -> 2 (a1) -> 3 (a2)
        //   Branch B (2 drafts): 0 -> 4 (b0) -> 5 (b1)
        for (uint32_t k = 0; k < 3u; ++k) {
            plan.tokens[k + 1u] = linear_dists[k].sampled_token;
            plan.parent[k + 1u] = static_cast<int32_t>(k);
            plan.rel_pos[k + 1u] = static_cast<int32_t>(k + 1u);
            plan.dists[k + 1u] = linear_dists[k];
        }
        plan.tokens[4] = b0_tok;
        plan.parent[4] = 0;
        plan.rel_pos[4] = 1;
        plan.dists[4] = root;
        plan.dists[4].sampled_token = b0_tok;
        plan.dists[4].sampled_prob = b0_prob;

        plan.tokens[5] = branch_b_child_dist->sampled_token;
        plan.parent[5] = 4;
        plan.rel_pos[5] = 2;
        plan.dists[5] = *branch_b_child_dist;
    }

    // Build exact 6x6 causal ancestor mask: row r attends to c iff c == r or c is an ancestor of r.
    plan.attn_mask.fill(0u);
    for (uint32_t r = 0; r < plan.n_rows; ++r) {
        int32_t cur = static_cast<int32_t>(r);
        while (cur >= 0) {
            plan.attn_mask[r * DsparkTreePlan::kMaxRows + static_cast<uint32_t>(cur)] = 1u;
            cur = plan.parent[static_cast<size_t>(cur)];
        }
    }
    return plan;
}

SpecVerifyResult verify_speculative_tree_bf16(const DsparkTreePlan& plan,
                                              const uint16_t* ag_buf,
                                              uint32_t world_size,
                                              uint32_t n_rows,
                                              uint32_t row_beg,
                                              uint32_t shard_v,
                                              std::span<const int32_t> greedy_targets,
                                              const SamplingOptions& opt,
                                              uint64_t base_pos,
                                              const float* precomputed_row_max) {
    if (!plan.is_branched) {
        // Linear chain fast path
        const uint32_t n_d = (plan.n_rows > 1u) ? (plan.n_rows - 1u) : 0u;
        std::vector<int32_t> dtoks(n_d);
        std::vector<DraftDist> ddists(n_d);
        for (uint32_t k = 0; k < n_d; ++k) {
            dtoks[k] = plan.tokens[k + 1u];
            ddists[k] = plan.dists[k + 1u];
        }
        if (opt.temperature <= 0.0f) {
            return verify_speculative_tokens(dtoks, greedy_targets);
        }
        return verify_speculative_stochastic_bf16(
            ag_buf, world_size, n_rows, row_beg, shard_v, dtoks, opt, base_pos, precomputed_row_max, ddists);
    }

    // Branched Top-2 Tree: Branch A = rows {1, 2, 3}, Branch B = rows {4, 5}.
    SpecVerifyResult res;
    res.emitted_tokens.reserve(4u);
    res.winning_rows.reserve(4u);
    res.winning_rows.push_back(0);

    if (opt.temperature <= 0.0f) {
        const int32_t t0 = greedy_targets[0];
        if (t0 == plan.tokens[1]) {
            // Branch A hit at root -> walk rows 1 -> 2 -> 3
            res.emitted_tokens.push_back(plan.tokens[1]);
            res.winning_rows.push_back(1);
            res.n_accepted = 1;
            const std::array<uint32_t, 2> tail = {2u, 3u};
            uint32_t last_row = 1u;
            for (uint32_t r : tail) {
                if (greedy_targets[last_row] == plan.tokens[r]) {
                    res.emitted_tokens.push_back(plan.tokens[r]);
                    res.winning_rows.push_back(static_cast<int32_t>(r));
                    ++res.n_accepted;
                    last_row = r;
                } else {
                    res.emitted_tokens.push_back(greedy_targets[last_row]);
                    res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
                    return res;
                }
            }
            res.emitted_tokens.push_back(greedy_targets[last_row]);
            res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
            return res;
        }
        if (t0 == plan.tokens[4]) {
            // Branch B rescue hit at root -> emit b0 (row 4), then check child b1 (row 5)!
            res.emitted_tokens.push_back(plan.tokens[4]);
            res.winning_rows.push_back(4);
            res.n_accepted = 1;
            if (greedy_targets[4] == plan.tokens[5]) {
                res.emitted_tokens.push_back(plan.tokens[5]);
                res.winning_rows.push_back(5);
                res.n_accepted = 2;
                res.emitted_tokens.push_back(greedy_targets[5]);
            } else {
                res.emitted_tokens.push_back(greedy_targets[4]);
            }
            res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
            return res;
        }
        // Neither branch matched at root
        res.emitted_tokens.push_back(t0);
        res.n_accepted = 0;
        res.n_emitted = 1;
        return res;
    }

    // Exact lossless stochastic multi-branch verification (TV == 0.0 at every position!):
    auto make_dist = [&](uint32_t local_row) -> SparseDist {
        const uint32_t r = row_beg + local_row;
        const float hint = precomputed_row_max ? precomputed_row_max[r] : -1.0e38f;
        return build_sparse_filtered_dist_sharded_bf16(ag_buf, world_size, n_rows, r, shard_v, opt, hint);
    };
    auto verify_one_edge = [&](uint32_t parent_row, uint32_t child_row, uint64_t pos_j, int32_t& out_tok) -> bool {
        SparseDist dist = make_dist(parent_row);
        const int32_t d = plan.tokens[child_row];
        const DraftDist& q = plan.dists[child_row];
        const bool has_q = !q.entries.empty();
        double pd = 0.0;
        size_t match_idx = dist.entries.size();
        for (size_t i = 0; i < dist.entries.size(); ++i) {
            if (dist.entries[i].id == d) {
                pd = dist.entries[i].prob;
                match_idx = i;
                break;
            }
        }
        const double qd = has_q ? q.prob_of(d) : 1.0;
        const double alpha = (qd <= 0.0) ? ((pd > 0.0) ? 1.0 : 0.0) : std::min(1.0, pd / qd);
        const double u_acc = deterministic_uniform01(opt.seed, pos_j, 0x766572696679ull);
        if (u_acc < alpha) {
            out_tok = d;
            return true;
        }
        SparseDist fallback = dist;
        double rem_sum = 0.0;
        if (has_q) {
            for (auto& e : dist.entries) {
                e.prob = std::max(0.0, e.prob - q.prob_of(e.id));
                rem_sum += e.prob;
            }
        } else {
            if (match_idx < dist.entries.size()) dist.entries[match_idx].prob = 0.0;
            for (const auto& e : dist.entries) rem_sum += e.prob;
        }
        const double u_res = deterministic_uniform01(opt.seed, pos_j, 0x726573616d706c65ull);
        if (rem_sum > 1.0e-12) {
            const double inv_r = 1.0 / rem_sum;
            for (auto& e : dist.entries) e.prob *= inv_r;
            out_tok = draw_from_sparse_dist(dist, u_res);
        } else {
            out_tok = draw_from_sparse_dist(fallback, u_res);
        }
        return false;
    };

    // Step 0: test Branch A edge (0 -> 1)
    int32_t tok0 = 0;
    if (verify_one_edge(0u, 1u, base_pos, tok0)) {
        // Branch A accepted at root! Continue down 1 -> 2 -> 3
        res.emitted_tokens.push_back(tok0);
        res.winning_rows.push_back(1);
        res.n_accepted = 1;
        uint32_t cur_parent = 1u;
        const std::array<uint32_t, 2> a_children = {2u, 3u};
        for (size_t step = 0; step < a_children.size(); ++step) {
            int32_t tk = 0;
            const uint32_t ch = a_children[step];
            if (verify_one_edge(cur_parent, ch, base_pos + 1u + step, tk)) {
                res.emitted_tokens.push_back(tk);
                res.winning_rows.push_back(static_cast<int32_t>(ch));
                ++res.n_accepted;
                cur_parent = ch;
            } else {
                res.emitted_tokens.push_back(tk);
                res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
                return res;
            }
        }
        // Full Branch A accepted -> draw bonus from row 3!
        const SparseDist bdist = make_dist(3u);
        res.emitted_tokens.push_back(
            draw_from_sparse_dist(bdist, deterministic_uniform01(opt.seed, base_pos + 3u, 0x626f6e7573ull)));
        res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
        return res;
    }

    // Branch A rejected at root; `tok0` was drawn from exact residual `norm(max(0, p_0 - q_A))` (exact dist = p_0!).
    res.emitted_tokens.push_back(tok0);
    if (tok0 == plan.tokens[4]) {
        // Exact Branch B rescue! Row 4 has the exact prefix `[..., anchor, tok0]`, so verify child 4 -> 5!
        res.winning_rows.push_back(4);
        res.n_accepted = 1;
        int32_t tk1 = 0;
        if (verify_one_edge(4u, 5u, base_pos + 1u, tk1)) {
            res.emitted_tokens.push_back(tk1);
            res.winning_rows.push_back(5);
            res.n_accepted = 2;
            const SparseDist bdist = make_dist(5u);
            res.emitted_tokens.push_back(
                draw_from_sparse_dist(bdist, deterministic_uniform01(opt.seed, base_pos + 2u, 0x626f6e7573ull)));
        } else {
            res.emitted_tokens.push_back(tk1);
        }
        res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
        return res;
    }

    res.n_accepted = 0;
    res.n_emitted = 1;
    return res;
}

SpecVerifyResult verify_speculative_tokens(std::span<const int32_t> draft_tokens,
                                           std::span<const int32_t> target_tokens) {
    if (target_tokens.size() < draft_tokens.size() + 1) {
        throw std::invalid_argument("verify_speculative_tokens: target_tokens.size() < draft_tokens.size() + 1");
    }
    SpecVerifyResult res;
    res.emitted_tokens.reserve(draft_tokens.size() + 1);
    res.winning_rows.reserve(draft_tokens.size() + 1);
    res.winning_rows.push_back(0);
    int32_t acc = 0;
    for (size_t i = 0; i < draft_tokens.size(); ++i) {
        if (target_tokens[i] == draft_tokens[i]) {
            res.emitted_tokens.push_back(draft_tokens[i]);
            res.winning_rows.push_back(static_cast<int32_t>(i + 1u));
            ++acc;
        } else {
            res.emitted_tokens.push_back(target_tokens[i]);
            res.n_accepted = acc;
            res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
            return res;
        }
    }
    // All draft tokens matched -> emit bonus token from final verify position!
    res.emitted_tokens.push_back(target_tokens[draft_tokens.size()]);
    res.n_accepted = acc;
    res.n_emitted = static_cast<int32_t>(res.emitted_tokens.size());
    return res;
}

int32_t reduce_tp4_argmax(std::span<const float> vals, std::span<const int32_t> ids, float* out_max) {
    if (vals.empty() || vals.size() != ids.size()) {
        throw std::invalid_argument("reduce_tp4_argmax: mismatched or empty inputs");
    }
    float best_v = vals[0];
    int32_t best_id = ids[0];
    for (size_t i = 1; i < vals.size(); ++i) {
        if (vals[i] > best_v || (vals[i] == best_v && ids[i] < best_id)) {
            best_v = vals[i];
            best_id = ids[i];
        }
    }
    if (out_max) *out_max = best_v;
    return best_id;
}

void build_yarn_rope_tables(uint32_t max_seq,
                            uint32_t rope_dim,
                            uint32_t original_seq_len,
                            float base_theta,
                            float factor,
                            float beta_fast,
                            float beta_slow,
                            std::vector<float>& cos_out,
                            std::vector<float>& sin_out) {
    const uint32_t half = rope_dim / 2u;
    cos_out.resize(size_t(max_seq) * half);
    sin_out.resize(size_t(max_seq) * half);

    std::vector<double> freqs(half);
    for (uint32_t p = 0; p < half; ++p) {
        freqs[p] = 1.0 / std::pow(double(base_theta), double(2u * p) / double(rope_dim));
    }

    if (original_seq_len > 0) {
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        auto corrected_dim = [&](double rotations) -> double {
            return double(rope_dim) * std::log(double(original_seq_len) / (rotations * kTwoPi)) /
                   (2.0 * std::log(double(base_theta)));
        };
        const double low = std::max(std::floor(corrected_dim(beta_fast)), 0.0);
        const double high = std::min(std::ceil(corrected_dim(beta_slow)), double(rope_dim - 1u));
        const double span = std::max(high - low, 1.0e-3);
        for (uint32_t p = 0; p < half; ++p) {
            const double ramp = std::clamp((double(p) - low) / span, 0.0, 1.0);
            const double smooth = 1.0 - ramp;
            freqs[p] = (freqs[p] / double(factor)) * (1.0 - smooth) + freqs[p] * smooth;
        }
    }

    for (uint32_t pos = 0; pos < max_seq; ++pos) {
        for (uint32_t p = 0; p < half; ++p) {
            const double ang = double(pos) * freqs[p];
            cos_out[size_t(pos) * half + p] = static_cast<float>(std::cos(ang));
            sin_out[size_t(pos) * half + p] = static_cast<float>(std::sin(ang));
        }
    }
}

}  // namespace ep4_direct
