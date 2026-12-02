// SPDX-License-Identifier: Apache-2.0
// Deterministic Sampling & Speculative Verification Helpers for DeepSeek-V4.1-Flash Direct-SCAL Engine.
// 100% deterministic across all 4 TP4 ranks given identical `(seed, step_pos)` + logits.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace ep4_direct {

struct SamplingOptions {
    float temperature = 0.0f;  // <= 0 -> greedy lowest-index argmax
    float top_p = 1.0f;        // (0, 1]
    uint32_t top_k = 0;        // 0 -> disabled
    uint64_t seed = 0;
};

struct SpecVerifyResult {
    int32_t n_accepted = 0;
    int32_t n_emitted = 0;
    std::vector<int32_t> emitted_tokens;
    // Indices into the verify block [0..S-1] whose KV rows belong to the accepted prefix
    // (always [0..n_accepted] for linear chains; e.g. [0, 4, 5] when Branch B of a tree wins!).
    std::vector<int32_t> winning_rows;
};

// Compact sparse probability distribution `q` emitted by one Markov draft step (for exact lossless p/q verify).
struct DraftDist {
    struct Entry {
        int32_t id = 0;
        double prob = 0.0;
    };
    std::vector<Entry> entries;        // sorted by id ascending for O(log M) lookup in residual relu(p - q)
    int32_t sampled_token = 0;
    double sampled_prob = 1.0;
    int32_t top1_token = 0;
    double top1_prob = 1.0;
    int32_t top2_token = -1;
    double top2_prob = 0.0;

    double prob_of(int32_t token_id) const;
};

// Fixed-budget (S <= 6) DSpark verification tree plan (either linear 5-chain or Top-2 root branch tree).
struct DsparkTreePlan {
    static constexpr uint32_t kMaxRows = 6u;
    uint32_t n_rows = 1u;              // 1..6 (row 0 = anchor)
    bool is_branched = false;          // false => linear [0->1->2->3->4->5]; true => [0->1->2->3] + [0->4->5]
    std::array<int32_t, kMaxRows> tokens{};     // row 0 = anchor, rows 1..n_rows-1 = draft tokens
    std::array<int32_t, kMaxRows> parent{};     // parent row index (-1 for anchor)
    std::array<int32_t, kMaxRows> rel_pos{};    // position offset from anchor pos (0 for anchor)
    std::array<DraftDist, kMaxRows> dists{};    // dists[r] is draft dist q that proposed tokens[r] (for r >= 1)
    std::array<uint8_t, kMaxRows * kMaxRows> attn_mask{};  // [r * kMaxRows + c] == 1 iff row r attends to row c
};

// Deterministic SplitMix64 uniform float in [0, 1) keyed by (seed, pos, salt).
double deterministic_uniform01(uint64_t seed, uint64_t pos, uint64_t salt = 0);

// Exact lowest-index argmax across BF16 or F32 logits (matches direct_tp4_local_argmax bit-for-bit).
int32_t argmax_f32(std::span<const float> logits, float* out_max = nullptr);
int32_t argmax_bf16(std::span<const uint16_t> logits_bf16, float* out_max = nullptr);

// Sample one token ID from F32 logits (or BF16 logits converted to F32) with temperature / top_k / top_p.
int32_t sample_logits_f32(std::span<const float> logits, const SamplingOptions& opt, uint64_t step_pos);
int32_t sample_logits_bf16(std::span<const uint16_t> logits_bf16, const SamplingOptions& opt, uint64_t step_pos);

// Sample one token ID directly from a batched TP4 AllGather BF16 buffer `[world_size, n_rows, shard_v]`
// at row `row_idx` (zero transpose copy; threshold-pruned softmax -> ~50x faster than full-vocab sort!).
int32_t sample_sharded_logits_bf16(const uint16_t* ag_buf,
                                   uint32_t world_size,
                                   uint32_t n_rows,
                                   uint32_t row_idx,
                                   uint32_t shard_v,
                                   const SamplingOptions& opt,
                                   uint64_t step_pos,
                                   float precomputed_max = -1.0e38f);

// Sample one draft token + full sparse probability distribution `q` from 32K shortlist BF16 combined logits
// (`draft_logits + markov_bias`, length `shortlist_v`) mapped to global vocab via `vocab_ids[shortlist_v]`.
// Uses AVX2 cutoff scan when available; 100% deterministic given `(opt.seed, draft_pos)`.
DraftDist sample_draft_shortlist_bf16(const uint16_t* comb_bf16,
                                      uint32_t shortlist_v,
                                      const int32_t* vocab_ids,
                                      const SamplingOptions& opt,
                                      uint64_t draft_pos,
                                      float precomputed_max = -1.0e38f);

// Exact lossless stochastic speculative verification directly over batched AllGather `[world, n_rows, shard_v]`:
//   - If `draft_dists` is non-empty (DSpark stochastic drafts `d_j ~ q_j`), applies exact `min(1, p_j(d_j)/q_j(d_j))`
//     acceptance and resamples on rejection from `renorm(max(0, p_j - q_j))` (TV distance == 0.0);
//   - If `draft_dists` is empty (point-mass draft `q(x) = 1_{x=d}`, e.g. PromptLookup), accepts with `p_j(d_j)` and
//     resamples from `renorm(p_j with p_j[d_j] = 0)`.
SpecVerifyResult verify_speculative_stochastic_bf16(const uint16_t* ag_buf,
                                                    uint32_t world_size,
                                                    uint32_t n_rows,
                                                    uint32_t row_beg,
                                                    uint32_t shard_v,
                                                    std::span<const int32_t> draft_tokens,
                                                    const SamplingOptions& opt,
                                                    uint64_t base_pos,
                                                    const float* precomputed_row_max = nullptr,
                                                    std::span<const DraftDist> draft_dists = {});

// Build a fixed S=6 DSpark verification plan: chooses linear chain `[a, d1..d5]` when `root_dist.top1_prob >= tree_thresh`,
// or Top-2 root branch tree `[a, a0, a1, a2, b0, b1]` when uncertain (`top1_prob < tree_thresh && top2_prob >= min_b2_prob`).
DsparkTreePlan build_dspark_tree_plan(int32_t anchor_token,
                                      const std::array<DraftDist, 5>& linear_dists,
                                      const DraftDist* branch_b_child_dist = nullptr,
                                      double tree_thresh = 0.65,
                                      double min_b2_prob = 0.12);

// Exact lossless tree verification (greedy when `opt.temperature <= 0`, exact multi-branch p/q stochastic when `T > 0`).
// Populates both `emitted_tokens` and `winning_rows` (indices in `[0..plan.n_rows-1]` to retain in KV cache).
SpecVerifyResult verify_speculative_tree_bf16(const DsparkTreePlan& plan,
                                              const uint16_t* ag_buf,
                                              uint32_t world_size,
                                              uint32_t n_rows,
                                              uint32_t row_beg,
                                              uint32_t shard_v,
                                              std::span<const int32_t> greedy_targets,
                                              const SamplingOptions& opt,
                                              uint64_t base_pos,
                                              const float* precomputed_row_max = nullptr);

// Speculative verification given pre-sampled target tokens `target_tokens[0..n_draft]` (length n_draft + 1)
// and proposed `draft_tokens[0..n_draft)`:
//   - Accepts prefix `i = 0..n_draft-1` while `target_tokens[i] == draft_tokens[i]`.
//   - Emits `[draft_0, ..., draft_{k-1}, target_tokens[k]]` (length `n_accepted + 1`),
//     where `k = n_accepted in [0..n_draft]`.
SpecVerifyResult verify_speculative_tokens(std::span<const int32_t> draft_tokens,
                                           std::span<const int32_t> target_tokens);

// Reduce TP4 rank-local (max_val, global_id) pairs with exact lowest-index tie-break.
int32_t reduce_tp4_argmax(std::span<const float> vals, std::span<const int32_t> ids, float* out_max = nullptr);

// Precompute exact YaRN RoPE cos/sin tables [max_seq, 32] matching `engine_snap/model.py:precompute_freqs_cis`.
void build_yarn_rope_tables(uint32_t max_seq,
                            uint32_t rope_dim,
                            uint32_t original_seq_len,
                            float base_theta,
                            float factor,
                            float beta_fast,
                            float beta_slow,
                            std::vector<float>& cos_out,
                            std::vector<float>& sin_out);

}  // namespace ep4_direct
