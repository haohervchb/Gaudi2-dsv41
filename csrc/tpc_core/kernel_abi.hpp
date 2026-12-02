// Single-include C++20 ABI header for the Direct-SCAL Standalone Gaudi2 TPC-C Kernel Suite
// (DeepSeek-V4.1-Flash-1017, TP4 + EP4 on Gaudi2).
//
// Compatible 1:1 with DirectPlan::add_tpc(...) / add_tpc_grid(...) (Direct-SCAL descriptor ABI):
//   - `tensor` parameters in each TPC-C `main(...)` bind 1:1 to `tensors[0 .. kSpec.num_tensors - 1]`
//     (dim 0 fastest, hardware DType codes matching Gaudi2TpcDesc).
//   - Scalar `int`/`float` parameters bind 1:1 to `srf[0 .. kSpec.num_srfs - 1]` (32-bit words;
//     floats encoded via `f32_bits(val)`). Verified against `tpc-clang -march=gaudi2 -O2 -S`!
//   - CRITICAL: For kernels with `kSpec.uses_hw_lut == true` (`direct_fp4_expand_sram`,
//     `direct_engram_decode`), the Gaudi2 TPC descriptor MUST set `d.kernel_config.small_vlm = 1`
//     (16 KiB VLM + 64 KiB HW LUT). All other 22 kernels (including the LUT-free Large-VLM
//     `direct_fp4_rgemv`!) are 100% LUT-free (`small_vlm = 0`, 80 KiB Large VLM).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ep4::direct_kernels {

// Exact DeepSeek-V4.1-Flash-1017 architecture constants (verified from config.json & engine_snap/model.py).
namespace dsv41 {
inline constexpr uint32_t kDim = 5120;
inline constexpr uint32_t kNumLayers = 40;
inline constexpr uint32_t kNumMtpLayers = 3;
inline constexpr float kRmsNormEps = 1.0e-20f;
inline constexpr uint32_t kHcMult = 4;
inline constexpr uint32_t kHcSinkhornIters = 20;
inline constexpr float kHcEps = 1.0e-6f;

// Latent / Sparse Attention (TP4: 16 heads/rank, 2 o_groups/rank)
inline constexpr uint32_t kNumHeads = 64;
inline constexpr uint32_t kHeadsPerTp4 = 16;
inline constexpr uint32_t kOGroups = 8;
inline constexpr uint32_t kOGroupsPerTp4 = 2;
inline constexpr uint32_t kHeadDim = 512;
inline constexpr uint32_t kRopeHeadDim = 64;
inline constexpr uint32_t kQLoraRank = 1280;
inline constexpr uint32_t kOLoraRank = 1024;
inline constexpr float kSoftmaxScale = 0.04419417382415922f;  // 1.0 / sqrt(512.0)
inline constexpr uint32_t kSlidingWindow = 128;
inline constexpr uint32_t kWindowRingDepth = 134;  // 128 + 6 DSpark spec tokens
inline constexpr uint32_t kMainPoolRecordBytes = 288;  // 256 FP4 bytes + 32 E4M3 g16 scales
inline constexpr uint32_t kKeyPoolRecordBytes = 68;    // 64 FP4 bytes + 4 UE8M0 g32 scales
inline constexpr uint32_t kIndexHeads = 32;
inline constexpr uint32_t kIndexHeadDim = 128;
inline constexpr uint32_t kIndexTopK = 512;
inline constexpr float kIndexWeightScale = 0.015625f;  // 128^-0.5 * 32^-0.5 = 1/64

// Vocab / LM Head (TP4 sharded)
inline constexpr uint32_t kVocabSize = 129280;
inline constexpr uint32_t kVocabShardTp4 = 32320;  // 505 * 64 = 252 * 128 + 64 (odd multiple of 64!)
inline constexpr uint32_t kDraftVocab = 32768;

// MoE & Shared Expert (EP4: 96 backbone / 32 MTP local experts/rank; Hot-TP4: 512/512/512/768)
inline constexpr uint32_t kNumRoutedExperts = 384;
inline constexpr uint32_t kLocalExpertsEp4 = 96;
inline constexpr uint32_t kTopK = 6;
inline constexpr uint32_t kMtpRoutedExperts = 128;
inline constexpr uint32_t kMtpLocalExpertsEp4 = 32;
inline constexpr uint32_t kMtpTopK = 3;
inline constexpr uint32_t kMoeInterDim = 2304;
inline constexpr uint32_t kSharedInterTp4 = 576;
inline constexpr uint32_t kHotTp4Small = 512;
inline constexpr uint32_t kHotTp4Big = 768;
inline constexpr float kSwigluLimit = 10.0f;
inline constexpr float kRouteScale = 1.5f;
inline constexpr float kGateTemp = 1.0f;
inline constexpr float kGaudiFp8Max = 240.0f;

// Engram (Layers 1 & 14) & DSpark MTP (Stages 0..2)
inline constexpr uint32_t kEngramHeadDim = 256;
inline constexpr uint32_t kEngramPackedCols = 264;
inline constexpr float kEngramClamp = 1.0e-6f;
inline constexpr float kEngramInvSqrtD = 0.013975424859373686f;  // 5120^-0.5
inline constexpr uint32_t kDsparkBlockSize = 5;
inline constexpr uint32_t kDsparkNoiseTokenId = 128799;
inline constexpr uint32_t kDsparkMarkovRank = 256;
inline constexpr uint32_t kDsparkTargetLayers = 3;  // L37, L38, L39
inline constexpr uint32_t kMaxTpcs = 24;
}  // namespace dsv41

// Gaudi2 TPC hardware tensor data_type encoding (verified from direct_mme.cpp / compiled recipes).
enum class TpcDType : uint32_t {
    I8 = 0,
    I16 = 1,
    I32 = 2,
    U8 = 3,
    BF16 = 6,
    F32 = 7,
    F16 = 8,
    F8 = 10,  // Gaudi2 E4M3-143 (bias 7, max finite 240.0)
};

constexpr uint32_t f32_bits(float v) noexcept { return std::bit_cast<uint32_t>(v); }

// Pre-interleave an F32 weight column scale vector [N] (N % 128 == 0) so each 128-element chunk holds
// [even 64, odd 64], matching Gaudi2 v_convert_bf16_to_f32_all_b lane order with zero TPC shuffle cost.
inline std::vector<float> interleave_f32_scales(std::span<const float> src) {
    if ((src.size() % 128u) != 0u)
        throw std::invalid_argument("interleave_f32_scales: size must be a multiple of 128");
    std::vector<float> out(src.size());
    for (size_t base = 0; base < src.size(); base += 128u) {
        for (size_t k = 0; k < 64u; ++k) {
            out[base + k] = src[base + 2u * k];
            out[base + 64u + k] = src[base + 2u * k + 1u];
        }
    }
    return out;
}

struct GridSpec {
    std::array<uint32_t, 5> grid_sizes{1, 1, 1, 1, 1};
    uint32_t split_dim = 1;
    uint32_t tpcs = dsv41::kMaxTpcs;
};

struct KernelSpec {
    std::string_view name;
    std::string_view obj_file;
    uint32_t num_tensors = 0;
    uint32_t num_srfs = 0;
    bool uses_hw_lut = false;  // true => Gaudi2 TPC desc MUST set kernel_config.small_vlm = 1
    uint32_t split_dim = 1;
};

// ============================================================================
// Group A: SRAM Norm / Hyper-Connection / FP8 Quant / Dequant
// ============================================================================

namespace hc_pre_rmsnorm_fp8 {
inline constexpr KernelSpec kSpec{
    "direct_hc_pre_rmsnorm_fp8", "direct_hc_pre_rmsnorm_fp8.o", 6, 3, false, 1};

enum TensorSlot : uint32_t {
    kX = 0,       // BF16 [D, 4, R]
    kPre = 1,     // F32  [4, R]
    kWeight = 2,  // BF16 [D]
    kNormed = 3,  // BF16 [D, R] (written iff kFlagWriteNormed)
    kXq = 4,      // F8   [D, R]
    kSx = 5,      // F32  [1, R]
    kCount = 6,
};

enum FlagBits : uint32_t {
    kFlagUsePow2 = 1u << 0,      // 1 = dense_fp8 pow2_scale; 0 = linear amax/240
    kFlagWriteNormed = 1u << 1,  // 1 = emit BF16 normed tensor alongside (xq, sx)
};

struct Srfs {
    float eps = dsv41::kRmsNormEps;
    float inv_d = 1.0f / float(dsv41::kDim);
    uint32_t flags = kFlagUsePow2 | kFlagWriteNormed;

    constexpr std::array<uint32_t, 3> words() const noexcept {
        return {f32_bits(eps), f32_bits(inv_d), flags};
    }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace hc_pre_rmsnorm_fp8

namespace hc_post_res {
inline constexpr KernelSpec kSpec{
    "direct_hc_post_res", "direct_hc_post_res.o", 7, 2, false, 1};

enum TensorSlot : uint32_t {
    kYIn = 0,       // BF16 [D, R] (or unscaled MME output if kFlagFoldDq)
    kSa = 1,        // F32  [1, R] (unread if !kFlagFoldDq)
    kSwb = 2,       // F32  [D]    pre-interleaved [even 64, odd 64] (unread if !kFlagFoldDq)
    kResidual = 3,  // BF16 [D, 4, R]
    kPost = 4,      // F32  [4, R]
    kComb = 5,      // F32  [4 (j=dst), 4 (i=src), R]
    kXNext = 6,     // BF16 [D, 4, R]
    kCount = 7,
};

enum FlagBits : uint32_t {
    kFlagFoldDq = 1u << 0,
};

struct Srfs {
    uint32_t flags = 0;
    uint32_t n_parts = 1;  // e.g. 4 for C1 R=6 (6*4=24 items across all 24 TPCs), 1 for R>=24

    constexpr std::array<uint32_t, 2> words() const noexcept { return {flags, n_parts}; }
};

constexpr GridSpec grid(uint32_t rows, uint32_t n_parts = 1, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t items = rows * (n_parts > 1u ? n_parts : 1u);
    return {{1, items, 1, 1, 1}, 1, std::min(tpcs, items ? items : 1u)};
}
}  // namespace hc_post_res

namespace fp8_dq_add_bf16 {
inline constexpr KernelSpec kSpec{
    "direct_fp8_dq_add_bf16", "direct_fp8_dq_add_bf16.o", 5, 3, false, 1};

enum TensorSlot : uint32_t {
    kRaw = 0,       // BF16 [N, R]
    kSa = 1,        // F32  [1, R]
    kSwb = 2,       // F32  [N] pre-interleaved [even 64, odd 64] per 128 cols
    kResidual = 3,  // BF16 [N, R] (unread if !kFlagAddRes)
    kOut = 4,       // BF16 [N, R]
    kCount = 5,
};

enum FlagBits : uint32_t {
    kFlagAddRes = 1u << 0,
    kFlagUseAlpha = 1u << 1,
};

struct Srfs {
    uint32_t flags = 0;
    float alpha = 1.0f;
    uint32_t n_parts = 1;

    constexpr std::array<uint32_t, 3> words() const noexcept {
        return {flags, f32_bits(alpha), n_parts};
    }
};

constexpr GridSpec grid(uint32_t rows, uint32_t n_parts = 1, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t items = rows * (n_parts > 1u ? n_parts : 1u);
    return {{1, items, 1, 1, 1}, 1, std::min(tpcs, items ? items : 1u)};
}
}  // namespace fp8_dq_add_bf16

namespace rmsnorm_fp8 {
inline constexpr KernelSpec kSpec{
    "direct_rmsnorm_fp8", "direct_rmsnorm_fp8.o", 5, 3, false, 1};

enum TensorSlot : uint32_t {
    kX = 0,       // BF16 [D, R] (D % 128 == 0, 128 <= D <= 8192)
    kWeight = 1,  // BF16 [D]
    kNormed = 2,  // BF16 [D, R] (written iff kFlagWriteNormed)
    kXq = 3,      // F8   [D, R] (written iff !kFlagSkipQuant)
    kSx = 4,      // F32  [1, R] (written iff !kFlagSkipQuant)
    kCount = 5,
};

enum FlagBits : uint32_t {
    kFlagUsePow2 = 1u << 0,
    kFlagWriteNormed = 1u << 1,
    kFlagSkipQuant = 1u << 2,
};

struct Srfs {
    float eps = dsv41::kRmsNormEps;
    float inv_d = 1.0f / float(dsv41::kQLoraRank);
    uint32_t flags = kFlagUsePow2;

    constexpr std::array<uint32_t, 3> words() const noexcept {
        return {f32_bits(eps), f32_bits(inv_d), flags};
    }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace rmsnorm_fp8

namespace swiglu_dq_fp8 {
inline constexpr KernelSpec kSpec{
    "direct_swiglu_dq_fp8", "direct_swiglu_dq_fp8.o", 5, 2, false, 1};

enum TensorSlot : uint32_t {
    kGu = 0,    // BF16 [2*I, R] (I % 64 == 0, <= 2560; covers I=576, 1152, 2048, 2304)
    kSx = 1,    // F32  [1, R]
    kSw13 = 2,  // F32  [2*I] (linear unless kFlagSw13Interleaved)
    kHq = 3,    // F8   [I, R]
    kHs = 4,    // F32  [1, R]
    kCount = 5,
};

enum FlagBits : uint32_t {
    kFlagUsePow2 = 1u << 0,          // 1 = Shared Expert pow2_scale; 0 = linear amax/240
    kFlagSw13Interleaved = 1u << 1,  // 1 = pre-interleaved [even 64, odd 64], requires I % 128 == 0
};

struct Srfs {
    float limit = dsv41::kSwigluLimit;
    uint32_t flags = kFlagUsePow2;

    constexpr std::array<uint32_t, 2> words() const noexcept {
        return {f32_bits(limit), flags};
    }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace swiglu_dq_fp8

// ============================================================================
// Group B: Direct-SCAL MLA / Sparse-Latent Attention Core (DirectMlaCore)
// ============================================================================

namespace mla_rope_kv_scatter {
inline constexpr KernelSpec kSpec{
    "direct_mla_rope_kv_scatter", "direct_mla_rope_kv_scatter.o", 9, 3, false, 1};

enum TensorSlot : uint32_t {
    kQIn = 0,      // BF16 [D_q, H, R] (D_q=512 or 64)
    kQOut = 1,     // BF16 [D_q, H, R] (may alias kQIn)
    kKvIn = 2,     // BF16 [D_kv, R]   (512 for DSv4.1-Flash; 576 for V3-MLA split)
    kKvNormW = 3,  // BF16 [512]
    kKvCache = 4,  // BF16 [D_kv, cap, B]
    kRopePos = 5,  // I32  [R]
    kKvSlots = 6,  // I32  [2, R] ([0,r]=slot <0 skips, [1,r]=batch)
    kCosTab = 7,   // F32  [32, max_seq]
    kSinTab = 8,   // F32  [32, max_seq]
    kCount = 9,
};

enum FlagBits : uint32_t {
    kFlagDoQRope = 1u << 0,
    kFlagDoKvScatter = 1u << 1,
    kFlagCopyQNope = 1u << 2,
    kFlagInverseRope = 1u << 3,
    kFlagV3Mla576Split = 1u << 4,
};

struct Srfs {
    float eps = dsv41::kRmsNormEps;
    float inv_d_norm = 1.0f / float(dsv41::kHeadDim);
    uint32_t flags = kFlagDoQRope | kFlagDoKvScatter;

    constexpr std::array<uint32_t, 3> words() const noexcept {
        return {f32_bits(eps), f32_bits(inv_d_norm), flags};
    }
};

constexpr GridSpec grid(uint32_t tokens, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, tokens, 1, 1, 1}, 1, std::min(tpcs, tokens ? tokens : 1u)};
}
}  // namespace mla_rope_kv_scatter

namespace mla_softmax_sram {
inline constexpr KernelSpec kSpec{
    "direct_mla_softmax_sram", "direct_mla_softmax_sram.o", 8, 5, false, 1};

enum TensorSlot : uint32_t {
    kSIn = 0,       // BF16 [Bc, Rows] (128 <= Bc <= 4096, Bc % 128 == 0)
    kMaskIn = 1,    // BF16 [Bc, Q_rows] (unread unless kFlagUseMaskTensor)
    kQPos = 2,      // I32  [Q_rows]     (unread if kFlagUseMaskTensor)
    kAttnSink = 3,  // F32  [H]          (unread unless kFlagUseSink)
    kPOut = 4,      // BF16 or F8 [Bc, Rows]
    kMState = 5,    // F32  [1, Rows]
    kLState = 6,    // F32  [1, Rows]
    kAlphaOut = 7,  // F32  [1, Rows]
    kCount = 8,
};

enum FlagBits : uint32_t {
    kFlagIsFirst = 1u << 0,
    kFlagIsLast = 1u << 1,
    kFlagUseSink = 1u << 2,
    kFlagUseMaskTensor = 1u << 3,
    kFlagOutFp8 = 1u << 4,
    kFlagHeadMajor = 1u << 5,
    kFlagKeepUnscaledL = 1u << 6,  // with kFlagOutFp8: keep l_state unscaled (1x) so mixed BF16+FP8 tiles match!
    kFlagBinaryMask = 1u << 7,     // mask_in is strictly 0.0 / -inf (fast BF16 masking, 0 mask reads in Pass 2!)
};

struct Srfs {
    float scale = dsv41::kSoftmaxScale;
    int32_t col_start = 0;
    uint32_t n_heads = dsv41::kHeadsPerTp4;
    uint32_t br = 6;
    uint32_t flags = kFlagIsFirst | kFlagIsLast | kFlagUseSink;

    constexpr std::array<uint32_t, 5> words() const noexcept {
        return {f32_bits(scale), static_cast<uint32_t>(col_start), n_heads, br, flags};
    }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace mla_softmax_sram

namespace mla_pv_accum_sram {
inline constexpr KernelSpec kSpec{
    "direct_mla_pv_accum_sram", "direct_mla_pv_accum_sram.o", 10, 3, false, 1};

enum TensorSlot : uint32_t {
    kPvIn = 0,      // F32 or BF16 [D_v, Rows]
    kOAcc = 1,      // F32  [D_v, Rows]
    kAlphaIn = 2,   // F32  [1, Rows]
    kLIn = 3,       // F32  [1, Rows]
    kOutBf16 = 4,   // BF16 [D_v, Rows] (written iff is_last && !emit_fp8)
    kOutFp8 = 5,    // F8   [D_v, Rows] (written iff is_last && emit_fp8)
    kOutScale = 6,  // F32  [1, Rows]   (written iff is_last && emit_fp8)
    kQPos = 7,      // I32  [Q_rows]    (unread unless kFlagDoInvRope)
    kCosTab = 8,    // F32  [32, max_seq]
    kSinTab = 9,    // F32  [32, max_seq]
    kCount = 10,
};

enum FlagBits : uint32_t {
    kFlagIsFirst = 1u << 0,
    kFlagIsLast = 1u << 1,
    kFlagDoInvRope = 1u << 2,
    kFlagEmitFp8 = 1u << 3,
    kFlagPvIsBf16 = 1u << 4,
    kFlagHeadMajor = 1u << 5,
    kFlagUsePow2Fp8 = 1u << 6,
    kFlagScalePvInv32 = 1u << 7,  // fold * (1/32 = 0.03125f) on pv_in (eliminates extra FP8-PV rescale TPC pass!)
};

struct Srfs {
    uint32_t n_heads = dsv41::kHeadsPerTp4;
    uint32_t br = 6;
    uint32_t flags = kFlagIsFirst | kFlagIsLast | kFlagDoInvRope;

    constexpr std::array<uint32_t, 3> words() const noexcept { return {n_heads, br, flags}; }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace mla_pv_accum_sram

// ============================================================================
// Group C: Direct-SCAL FP4 MoE & Hot-Expert TP4 (MME || 24-TPC Overlap)
// ============================================================================

namespace fp4_rgemv {
inline constexpr KernelSpec kSpec{
    "direct_fp4_rgemv", "direct_fp4_rgemv.o", 8, 3, /*uses_hw_lut=*/false, 1};

enum TensorSlot : uint32_t {
    kPacked = 0,       // U8  [K/2, R_out, E_bank]
    kStream = 1,       // U8  [NVS*256, S_st, R_out/32, E_bank]
    kRs = 2,           // F32 [R_out, E_bank]
    kLut = 3,          // U32 [256] (unread in LUT-free shuffle unpack; retained for 100% ABI compat)
    kX = 4,            // F8  [K, R_x]
    kPlan = 5,         // I32 [1 + 2*S_slots]
    kExpertTable = 6,  // I32 [E_max] (unread if use_expert_table == 0)
    kY = 7,            // F32 [R_out, S_slots]
    kCount = 8,
};

struct Srfs {
    uint32_t k_dim = 0;             // 0 = auto from packed dim0*2; else 512/768/2048/2304/5120
    uint32_t out_dim = 0;           // 0 = auto from packed dim1;   else R_out % 32 == 0
    uint32_t use_expert_table = 0;  // 0 = direct local expert id; 1 = remap via expert_table

    constexpr std::array<uint32_t, 3> words() const noexcept {
        return {k_dim, out_dim, use_expert_table};
    }
};

constexpr GridSpec grid(uint32_t out_dim, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t blocks32 = out_dim >> 5;
    return {{1, blocks32, 1, 1, 1}, 1, std::min(tpcs, blocks32 ? blocks32 : 1u)};
}
}  // namespace fp4_rgemv

namespace fp4_swiglu_quant {
inline constexpr KernelSpec kSpec{
    "direct_fp4_swiglu_quant", "direct_fp4_swiglu_quant.o", 7, 2, false, 1};

enum TensorSlot : uint32_t {
    kG = 0,            // F32 [2*I, S_slots]
    kXScale = 1,       // F32 [1, N_rows]
    kRs13 = 2,         // F32 [2*I, E_bank]
    kPlan1 = 3,        // I32 [1 + 2*S_slots]
    kExpertTable = 4,  // I32 [E_max] (unread if !kFlagUseExpertTable)
    kHq = 5,           // F8  [I, S_slots]
    kHs = 6,           // F32 [1, S_slots]
    kCount = 7,
};

enum FlagBits : uint32_t {
    kFlagUsePow2 = 1u << 0,
    kFlagUseExpertTable = 1u << 1,
};

struct Srfs {
    float limit = dsv41::kSwigluLimit;
    uint32_t flags = 0;

    constexpr std::array<uint32_t, 2> words() const noexcept { return {f32_bits(limit), flags}; }
};

constexpr GridSpec grid(uint32_t s_slots, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, s_slots, 1, 1, 1}, 1, std::min(tpcs, s_slots ? s_slots : 1u)};
}
}  // namespace fp4_swiglu_quant

namespace moe_route_topk {
inline constexpr KernelSpec kSpec{
    "direct_moe_route_topk", "direct_moe_route_topk.o", 7, 7, false, 1};

enum TensorSlot : uint32_t {
    kLogits = 0,   // F32 or BF16 [E, N] (E <= 512, E % 64 == 0)
    kBias = 1,     // F32 [E]
    kTopkIdx = 2,  // I32 [K, N]
    kTopkW = 3,    // F32 [K, N]
    kPlan1 = 4,    // I32 [1 + 2*S_slots] (unread in Mode 0)
    kPlan2 = 5,    // I32 [1 + 2*S_slots] (unread in Mode 0)
    kSlotW = 6,    // F32 [S_slots]       (unread in Mode 0)
    kCount = 7,
};

// Gaudi2 Hardware Coherence Note for `moe_route_topk`:
//   Gaudi2 TPC vector stores (`st_tnsr`, STU) bypass Scalar L1D and drain asynchronously to SRAM/HBM.
//   For production & arbitrary N, ALWAYS use the hardware-coherent 2-stage dispatch:
//     Stage 1: Mode 0 (parallel top-K, `grid_parallel_topk(N)`) -> SOB barrier (drains all STU writes)
//     Stage 2: Mode 2 (`kFlagPlanOnly`, `grid_single_tpc_plan()`, `tpc_cmd = 0xf` L1D/L0 invalidate).
//   Mode 1 (`kFlagFusedBuildPlan`) is also hardened via private VLM + pure-VRF plan building for decode
//   (`N <= 16, S_slots <= 64`) with ZERO intra-kernel STU->SLD readback on `topk_idx` / `topk_w`.
enum FlagBits : uint32_t {
    kFlagScoreSigmoid = 1u << 0,    // 0 = DSv4.1 sqrt(softplus), 1 = sigmoid
    kFlagNormTopkProb = 1u << 1,    // 1 = normalize selected weights by sum + 1e-20
    kFlagFusedBuildPlan = 1u << 2,  // Mode 1 (1 TPC): VLM+VRF hazard-free fused decode (N <= 16, S_slots <= 64)
    kFlagPlanOnly = 1u << 3,        // Mode 2 (1 TPC, tpc_cmd=0xf after Mode 0 + SOB): required 2-stage pattern
    kFlagLogitsBf16 = 1u << 4,      // 1 = logits tensor is BF16 instead of F32
};

struct Srfs {
    float inv_gate_temp = 1.0f / dsv41::kGateTemp;
    float route_scale = dsv41::kRouteScale;
    uint32_t e_start = 0;
    uint32_t e_local = dsv41::kLocalExpertsEp4;
    uint32_t n_groups = 1;     // 1 for DSv4.1 noaux_tc; 8 for DSv3
    uint32_t topk_groups = 1;  // 1 for DSv4.1; 4 for DSv3
    uint32_t flags = kFlagNormTopkProb;

    constexpr std::array<uint32_t, 7> words() const noexcept {
        return {f32_bits(inv_gate_temp), f32_bits(route_scale), e_start, e_local,
                n_groups, topk_groups, flags};
    }
};

constexpr GridSpec grid_parallel_topk(uint32_t n_tokens, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, n_tokens, 1, 1, 1}, 1, std::min(tpcs, n_tokens ? n_tokens : 1u)};
}

constexpr GridSpec grid_single_tpc_plan() noexcept {
    return {{1, 1, 1, 1, 1}, 1, 1};
}
}  // namespace moe_route_topk

namespace moe_combine_sram {
inline constexpr KernelSpec kSpec{
    "direct_moe_combine_sram", "direct_moe_combine_sram.o", 10, 1, false, 1};

enum TensorSlot : uint32_t {
    kO = 0,            // F32  [H, S_slots]
    kHs = 1,           // F32  [1, S_slots]
    kRs2 = 2,          // F32  [H, E_bank]
    kPlan1 = 3,        // I32  [1 + 2*S_slots]
    kSlotW = 4,        // F32  [S_slots]
    kExpertTable = 5,  // I32  [E_max] (unread if !kFlagUseExpertTable)
    kSeIn = 6,         // BF16 [H, N_rows] (unread if !kFlagAddSharedExpert)
    kSeSa = 7,         // F32  [1, N_rows] (unread if !kFlagFoldSeDq)
    kSeSw2 = 8,        // F32  [H]         pre-interleaved [even 64, odd 64] (unread if !kFlagFoldSeDq)
    kOut = 9,          // BF16 [H, N_rows]
    kCount = 10,
};

enum FlagBits : uint32_t {
    kFlagAddSharedExpert = 1u << 0,
    kFlagFoldSeDq = 1u << 1,
    kFlagAccumulateOut = 1u << 2,
    kFlagUseExpertTable = 1u << 3,
};

struct Srfs {
    uint32_t flags = kFlagAddSharedExpert | kFlagFoldSeDq;

    constexpr std::array<uint32_t, 1> words() const noexcept { return {flags}; }
};

constexpr GridSpec grid(uint32_t hidden_dim = dsv41::kDim, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t tiles128 = hidden_dim >> 7;
    return {{1, tiles128, 1, 1, 1}, 1, std::min(tpcs, tiles128 ? tiles128 : 1u)};
}
}  // namespace moe_combine_sram

// ============================================================================
// Group D: Direct-SCAL Sparse K6 & Engram
// ============================================================================

namespace engram_decode {
inline constexpr KernelSpec kSpec{
    "direct_engram_decode", "direct_engram_decode.o", 3, 0, /*uses_hw_lut=*/true, 1};

enum TensorSlot : uint32_t {
    kPacked = 0,  // U8   [264, R]
    kLut = 1,     // I32  [256]
    kOut = 2,     // BF16 [256, R]
    kCount = 3,
};

struct Srfs {
    constexpr std::array<uint32_t, 0> words() const noexcept { return {}; }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace engram_decode

namespace k6_threshold_emit {
inline constexpr KernelSpec kSpec{
    "direct_k6_threshold_emit", "direct_k6_threshold_emit.o", 4, 1, false, 1};

enum TensorSlot : uint32_t {
    kValidT = 0,    // I32      [R]
    kKeys = 1,      // BF16/U16 [L, R]
    kMetadata = 2,  // I32      [M, R]  (M = 64 + ceil(ceil(L/2048)/64)*64 + 2*(L/32))
    kIndices = 3,   // I32      [K, R]  (K = 512 for DSv4.1-Flash)
    kCount = 4,
};

enum FlagBits : uint32_t {
    kFlagRunThreshold = 1u << 0,
    kFlagRunEmit = 1u << 1,
    kFlagRawBf16Scores = 1u << 2,
};

struct Srfs {
    uint32_t flags = kFlagRunThreshold | kFlagRunEmit;

    constexpr std::array<uint32_t, 1> words() const noexcept { return {flags}; }
};

constexpr uint32_t metadata_cols(uint32_t seq_cols) noexcept {
    const uint32_t chunks = (seq_cols + 2047u) / 2048u;
    const uint32_t chunk_pad = ((chunks + 63u) / 64u) * 64u;
    return 64u + chunk_pad + 2u * (seq_cols / 32u);
}

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace k6_threshold_emit

namespace k6_block8 {
inline constexpr KernelSpec kSpec{
    "direct_k6_block8", "direct_k6_block8.o", 4, 1, false, 1};

enum TensorSlot : uint32_t {
    kValidT = 0,    // I32      [R]
    kKeys = 1,      // BF16/U16 [L, R]
    kMetadata = 2,  // I32      [2944, R] (on-chip SRAM: 11.5 KiB/row -> 736 KiB for R=64)
    kIndices = 3,   // I32      [K, R]
    kCount = 4,
};

enum FlagBits : uint32_t {
    kFlagStage1Filter = 1u << 0,
    kFlagStage2Load = 1u << 1,
    kFlagStage3Emit = 1u << 2,
    kFlagRawBf16Scores = 1u << 3,
};

inline constexpr uint32_t kMetaCols = 2944u;

struct Srfs {
    uint32_t flags = kFlagStage1Filter | kFlagRawBf16Scores;

    constexpr std::array<uint32_t, 1> words() const noexcept { return {flags}; }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace k6_block8

namespace k6_indexer_score {
inline constexpr KernelSpec kSpec{
    "direct_k6_indexer_score", "direct_k6_indexer_score.o", 4, 3, false, 1};

enum TensorSlot : uint32_t {
    kDots = 0,      // BF16     [L, H, R] (H = 32)
    kWts = 1,       // BF16     [H, R]
    kValidLen = 2,  // I32      [R]       (unread if !kFlagApplyReachMask)
    kOut = 3,       // BF16/U16 [L, R]
    kCount = 4,
};

enum FlagBits : uint32_t {
    kFlagApplyReachMask = 1u << 0,  // c >= valid_len[r] -> -inf (0xff80)
    kFlagEmitU16Keys = 1u << 1,     // order-preserving BF16->U16 key for k6_threshold_emit
    kFlagScaleWts = 1u << 2,        // multiply wts by SRF w_scale (1/64)
    kFlagUseFma = 1u << 3,          // v_bf16_mac_acc32_b FMA headsum (PF_HS_FMA=1, 3x faster!)
};

struct Srfs {
    float w_scale = dsv41::kIndexWeightScale;
    uint32_t flags = kFlagApplyReachMask | kFlagEmitU16Keys | kFlagScaleWts;
    uint32_t n_parts = 1;  // e.g. 4 for C1 R=6 -> 24 TPCs; 1 for prefill

    constexpr std::array<uint32_t, 3> words() const noexcept {
        return {f32_bits(w_scale), flags, n_parts};
    }
};

constexpr GridSpec grid(uint32_t rows, uint32_t n_parts = 1, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t items = rows * (n_parts ? n_parts : 1u);
    return {{1, items, 1, 1, 1}, 1, std::min(tpcs, items ? items : 1u)};
}
}  // namespace k6_indexer_score

// ============================================================================
// Group E: Embedding, 45 MiB SRAM FP4 Expand, Long-Context KV / CP4 Ring, TP4 Argmax
// ============================================================================

namespace embed_hc_init {
inline constexpr KernelSpec kSpec{
    "direct_embed_hc_init", "direct_embed_hc_init.o", 4, 2, false, 1};

enum TensorSlot : uint32_t {
    kEmbTable = 0,   // BF16 [D, vocab]
    kTokenIds = 1,   // I32  [R]
    kXOut = 2,       // BF16 [D, 4, R]
    kPreMixOut = 3,  // F32  [4, R] (unwritten if !kFlagWriteIdentityPreMix)
    kCount = 4,
};

enum FlagBits : uint32_t {
    kFlagWriteIdentityPreMix = 1u << 0,
    kFlagClampOobZero = 1u << 1,
};

struct Srfs {
    uint32_t flags = kFlagWriteIdentityPreMix;
    uint32_t n_parts = 1;

    constexpr std::array<uint32_t, 2> words() const noexcept { return {flags, n_parts}; }
};

constexpr GridSpec grid(uint32_t rows, uint32_t n_parts = 1, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t items = rows * (n_parts ? n_parts : 1u);
    return {{1, items, 1, 1, 1}, 1, std::min(tpcs, items ? items : 1u)};
}
}  // namespace embed_hc_init

namespace fp4_expand_sram {
inline constexpr KernelSpec kSpec{
    "direct_fp4_expand_sram", "direct_fp4_expand_sram.o", 6, 3, /*uses_hw_lut=*/true, 1};

enum TensorSlot : uint32_t {
    kPacked = 0,     // U8  [KB, NP, E_parts]
    kStream = 1,     // U8  [NVS*256, S_st, NP/32, E_parts]
    kRs = 2,         // F32 [NP, E_parts]
    kExpertSel = 3,  // I32 [1] (unread when direct_e >= 0)
    kLut = 4,        // U32 [256]
    kOut = 5,        // F8  [2*KB, NP, 1] (45 MiB SRAM weight slot)
    kCount = 6,
};

struct Srfs {
    int32_t stride_mul = 2;  // 2 for w13 (gate/up), 1 for w2
    int32_t part_off = 0;    // 0 for gate or w2, 1 for up
    int32_t direct_e = -1;   // <0: indirect via expert_sel[0]; >=0: direct local expert id

    constexpr std::array<uint32_t, 3> words() const noexcept {
        return {static_cast<uint32_t>(stride_mul), static_cast<uint32_t>(part_off),
                static_cast<uint32_t>(direct_e)};
    }
};

constexpr GridSpec grid(uint32_t np_rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t blocks32 = np_rows >> 5;
    return {{1, blocks32, 1, 1, 1}, 1, std::min(tpcs, blocks32 ? blocks32 : 1u)};
}
}  // namespace fp4_expand_sram

namespace mla_window_pack {
inline constexpr KernelSpec kSpec{
    "direct_mla_window_pack", "direct_mla_window_pack.o", 9, 1, false, 1};

enum TensorSlot : uint32_t {
    kKvIn = 0,           // BF16 [512, R]
    kWinSlots = 1,       // I32  [2, R]           ([0,r]=ring slot <0 skip, [1,r]=batch)
    kWinCache = 2,       // BF16 [512, ring, B]
    kLatentIn = 3,       // BF16 [512, R]
    kMainPoolSlots = 4,  // I32  [R]              (<0 skips)
    kMainPool = 5,       // U8   [288, pool_rows] (256 FP4 + 32 E4M3 g16 scales)
    kKeyIn = 6,          // BF16 [128, R]
    kKeyPoolSlots = 7,   // I32  [R]              (<0 skips)
    kKeyPool = 8,        // U8   [68, pool_rows]  (64 FP4 + 4 UE8M0 g32 scales)
    kCount = 9,
};

enum FlagBits : uint32_t {
    kFlagWindowRing = 1u << 0,
    kFlagFp4PackMain = 1u << 1,
    kFlagFp4PackKey = 1u << 2,
};

struct Srfs {
    uint32_t flags = kFlagWindowRing | kFlagFp4PackMain | kFlagFp4PackKey;

    constexpr std::array<uint32_t, 1> words() const noexcept { return {flags}; }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace mla_window_pack

// Zero-hazard Ratio-2 KV Compressor (decode Pass 1 read-only on kv_state/score_state, Pass 2 write-only;
// eliminates Gaudi2 HBM STU->LDU intra-kernel write-then-read races for all S < state_len).
namespace kv_compress_r2 {
inline constexpr KernelSpec kSpec{
    "direct_kv_compress_r2", "direct_kv_compress_r2.o", 8, 3, false, 1};

enum TensorSlot : uint32_t {
    kKvProj = 0,      // F32  [512, S, B]
    kScoreProj = 1,   // F32  [512, S, B]
    kKvState = 2,     // F32  [512, state_len, B]
    kScoreState = 3,  // F32  [512, state_len, B]
    kNormW = 4,       // BF16 [512]
    kPositions = 5,   // I32  [S, B]        (unread in prefill mode)
    kLatentOut = 6,   // BF16 [512, Out_S, B]
    kValidOut = 7,    // I32  [Out_S, B]    (written in decode mode)
    kCount = 8,
};

enum FlagBits : uint32_t {
    kFlagIsPrefill = 1u << 0,
};

struct Srfs {
    float eps = dsv41::kRmsNormEps;
    uint32_t state_len = 7;  // 2 for S=1 decode; 7 for DSpark verify S=6
    uint32_t flags = 0;      // 0 = decode/verify per-batch; 1 = prefill pair-parallel

    constexpr std::array<uint32_t, 3> words() const noexcept {
        return {f32_bits(eps), state_len, flags};
    }
};

constexpr GridSpec grid_decode(uint32_t batch_size, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, batch_size, 1, 1, 1}, 1, std::min(tpcs, batch_size ? batch_size : 1u)};
}

constexpr GridSpec grid_prefill(uint32_t batch_size, uint32_t seq_len, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t pairs = batch_size * (seq_len >> 1);
    return {{1, pairs, 1, 1, 1}, 1, std::min(tpcs, pairs ? pairs : 1u)};
}
}  // namespace kv_compress_r2

namespace cp4_lse_merge {
inline constexpr KernelSpec kSpec{
    "direct_cp4_lse_merge", "direct_cp4_lse_merge.o", 9, 1, false, 1};

enum TensorSlot : uint32_t {
    kOAcc = 0,  // F32 or BF16 [D, Rows]
    kMAcc = 1,  // F32         [1, Rows]
    kLAcc = 2,  // F32         [1, Rows]
    kONew = 3,  // F32 or BF16 [D, Rows]
    kMNew = 4,  // F32         [1, Rows]
    kLNew = 5,  // F32         [1, Rows]
    kOOut = 6,  // F32 or BF16 [D, Rows] (may alias kOAcc)
    kMOut = 7,  // F32         [1, Rows] (may alias kMAcc)
    kLOut = 8,  // F32         [1, Rows] (may alias kLAcc)
    kCount = 9,
};

enum FlagBits : uint32_t {
    kFlagUnnormalizedO = 1u << 0,
    kFlagAccIsBf16 = 1u << 1,
    kFlagNewIsBf16 = 1u << 2,
    kFlagOutIsBf16 = 1u << 3,
};

struct Srfs {
    uint32_t flags = 0;

    constexpr std::array<uint32_t, 1> words() const noexcept { return {flags}; }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace cp4_lse_merge

namespace tp4_local_argmax {
inline constexpr KernelSpec kSpec{
    "direct_tp4_local_argmax", "direct_tp4_local_argmax.o", 4, 3, false, 1};

enum TensorSlot : uint32_t {
    kLogitsOrVals = 0,  // BF16 or F32 [V_local, R] (or F32 [K, R] when kFlagReducePartials)
    kInIndices = 1,     // I32         [K, R]       (unread unless kFlagReducePartials)
    kMaxValOut = 2,     // F32         [n_parts, R] ([1, R] when n_parts == 1)
    kArgmaxOut = 3,     // I32         [n_parts, R] ([1, R] when n_parts == 1)
    kCount = 4,
};

enum FlagBits : uint32_t {
    kFlagLogitsIsF32 = 1u << 0,
    kFlagReducePartials = 1u << 1,
};

struct Srfs {
    uint32_t vocab_offset = 0;  // e.g. rank * dsv41::kVocabShardTp4
    uint32_t flags = 0;
    uint32_t n_parts = 1;       // >= 1; e.g. 4 for C1 R=6 -> 24 TPCs; must be 1 for reduce_partials

    constexpr std::array<uint32_t, 3> words() const noexcept {
        return {vocab_offset, flags, n_parts};
    }
};

constexpr GridSpec grid(uint32_t rows, uint32_t n_parts = 1, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t items = rows * (n_parts ? n_parts : 1u);
    return {{1, items, 1, 1, 1}, 1, std::min(tpcs, items ? items : 1u)};
}
}  // namespace tp4_local_argmax

// ============================================================================
// Group F: Dynamic mHC Sinkhorn-Knopp, Engram Gate (L1/L14), DSpark MTP-0..2
// ============================================================================

namespace hc_sinkhorn {
inline constexpr KernelSpec kSpec{
    "direct_hc_sinkhorn", "direct_hc_sinkhorn.o", 8, 4, false, 1};

enum TensorSlot : uint32_t {
    kXRes = 0,      // BF16 [D, 4, R] (unread iff (flags & 3) == 3)
    kHcFn = 1,      // F32  [4*D, 24] (unread if kFlagUsePrecompMixes)
    kRawMixes = 2,  // F32  [24, R]   (unread if !kFlagUsePrecompMixes)
    kHcScale = 3,   // F32  [3]
    kHcBase = 4,    // F32  [24]
    kHcPre = 5,     // F32  [4, R]
    kHcPost = 6,    // F32  [4, R]
    kHcComb = 7,    // F32  [4, 4, R] ([j=dst, i=src, r], matches direct_hc_post_res!)
    kCount = 8,
};

enum FlagBits : uint32_t {
    kFlagUsePrecompMixes = 1u << 0,      // 0 = fused xf @ hc_fn^T (decode); 1 = post-MME raw_mixes (prefill)
    kFlagMixesAlreadyScaled = 1u << 1,   // with bit 0: raw_mixes already multiplied by rrms
};

struct Srfs {
    float norm_eps = dsv41::kRmsNormEps;
    float hc_eps = dsv41::kHcEps;
    uint32_t sinkhorn_iters = dsv41::kHcSinkhornIters;
    uint32_t flags = 0;

    constexpr std::array<uint32_t, 4> words() const noexcept {
        return {f32_bits(norm_eps), f32_bits(hc_eps), sinkhorn_iters, flags};
    }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    return {{1, rows, 1, 1, 1}, 1, std::min(tpcs, rows ? rows : 1u)};
}
}  // namespace hc_sinkhorn

namespace engram_gate {
inline constexpr KernelSpec kSpec{
    "direct_engram_gate", "direct_engram_gate.o", 8, 4, false, 1};

enum TensorSlot : uint32_t {
    kXRes = 0,       // BF16 [D, 4, R]
    kKvIn = 1,       // BF16 [5*D, R]   ([key_0..3 (4*D), value (D)])
    kQWeight = 2,    // BF16 [D, 4]     (or pre-multiplied q*k if kFlagPremulQkWeight)
    kKWeight = 3,    // BF16 [D, 4]     (unread if kFlagPremulQkWeight)
    kWkvSa = 4,      // F32  [1, R]     (unread if !kFlagFoldWkvDq)
    kWkvSwIlv = 5,   // F32  [5*D]      (pre-interleaved [even 64, odd 64], unread if !kFlagFoldWkvDq)
    kTokenMask = 6,  // I32  [R]        (0 = shut gate, unread if !kFlagUseTokenMask)
    kXOut = 7,       // BF16 [D, 4, R]  (may alias kXRes)
    kCount = 8,
};

enum FlagBits : uint32_t {
    kFlagFoldWkvDq = 1u << 0,
    kFlagUseTokenMask = 1u << 1,
    kFlagPremulQkWeight = 1u << 2,
};

struct Srfs {
    float eps = dsv41::kRmsNormEps;
    float clamp_val = dsv41::kEngramClamp;
    float inv_sqrt_d = dsv41::kEngramInvSqrtD;
    uint32_t flags = kFlagFoldWkvDq;

    constexpr std::array<uint32_t, 4> words() const noexcept {
        return {f32_bits(eps), f32_bits(clamp_val), f32_bits(inv_sqrt_d), flags};
    }
};

constexpr GridSpec grid(uint32_t rows, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t items = rows * dsv41::kHcMult;  // 4 streams/token -> R=6 saturates 24/24 TPCs!
    return {{1, items, 1, 1, 1}, 1, std::min(tpcs, items ? items : 1u)};
}
}  // namespace engram_gate

namespace mtp_dspark_prep {
inline constexpr KernelSpec kSpec{
    "direct_mtp_dspark_prep", "direct_mtp_dspark_prep.o", 6, 3, false, 1};

enum TensorSlot : uint32_t {
    kTA = 0,       // M0: h37 | M1: markov_emb_tab [256,V] | M2: draft_logits [V,R] | M3: x_hidden [D,R]
    kTB = 1,       // M0: h38 | M1: tok_ids_in [R]         | M2: logits_bias [V,R]  | M3: markov_emb [256,R]
    kTC = 2,       // M0: h39 | M1: vocab_ids [32768]      | M2: unused             | M3: conf_proj [D+256]
    kOutMain = 3,  // M0: main_fp8 [3*D,R] | M1: markov_emb_out | M2: combined_out | M3: conf_out [1,R]
    kOutAux1 = 4,  // M0: main_scale [1,R] | M1: global_tok_out | M2: max_val_out  | M3: unused
    kOutAux2 = 5,  // M2: argmax_out [n_parts, R]
    kCount = 6,
};

enum Mode : uint32_t {
    kModeMtp0FuseQuant = 0,
    kModeMtp2MarkovGather = 1,
    kModeMtp2LogitsAddArgmax = 2,
    kModeMtp2Confidence = 3,
};

enum FlagBits : uint32_t {
    // Mode 0 flags
    kFlagM0UsePow2 = 1u << 0,
    kFlagM0PreAveraged = 1u << 4,
    // Mode 1 flags
    kFlagM1RemapShortlist = 1u << 3,
    kFlagM1RemapOnly = 1u << 4,
    // Mode 2 flags
    kFlagM2DraftIsF32 = 1u << 0,
    kFlagM2BiasIsF32 = 1u << 1,
    kFlagM2WriteCombined = 1u << 2,
};

struct Srfs {
    uint32_t mode = kModeMtp0FuseQuant;
    uint32_t flags = kFlagM0UsePow2;
    uint32_t n_parts = 1;  // used in Mode 2 only

    constexpr std::array<uint32_t, 3> words() const noexcept { return {mode, flags, n_parts}; }
};

constexpr GridSpec grid(uint32_t rows, uint32_t n_parts = 1, uint32_t tpcs = dsv41::kMaxTpcs) noexcept {
    const uint32_t items = rows * (n_parts ? n_parts : 1u);
    return {{1, items, 1, 1, 1}, 1, std::min(tpcs, items ? items : 1u)};
}
}  // namespace mtp_dspark_prep

// Master registry for one-loop ELF preloading in DirectRuntime::load_tpc_elf(...)
inline constexpr std::array<KernelSpec, 25> kAllKernels{{
    hc_pre_rmsnorm_fp8::kSpec,
    hc_post_res::kSpec,
    fp8_dq_add_bf16::kSpec,
    rmsnorm_fp8::kSpec,
    swiglu_dq_fp8::kSpec,
    mla_rope_kv_scatter::kSpec,
    mla_softmax_sram::kSpec,
    mla_pv_accum_sram::kSpec,
    fp4_rgemv::kSpec,
    fp4_swiglu_quant::kSpec,
    moe_route_topk::kSpec,
    moe_combine_sram::kSpec,
    engram_decode::kSpec,
    k6_threshold_emit::kSpec,
    k6_block8::kSpec,
    k6_indexer_score::kSpec,
    embed_hc_init::kSpec,
    fp4_expand_sram::kSpec,
    mla_window_pack::kSpec,
    kv_compress_r2::kSpec,
    cp4_lse_merge::kSpec,
    tp4_local_argmax::kSpec,
    hc_sinkhorn::kSpec,
    engram_gate::kSpec,
    mtp_dspark_prep::kSpec,
}};

}  // namespace ep4::direct_kernels
