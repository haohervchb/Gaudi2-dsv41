// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash-1017 Direct-SCAL C++20 Layer & 40-Layer Engine implementation.
// Directly binds `csrc/tpc_core/kernel_abi.hpp` specs, enums, SRFs, grids, and `small_vlm` HW-LUT bits!
#include "dsv41_layer.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
namespace dk = ep4::direct_kernels;

namespace ep4_direct {

namespace {

inline uint16_t float_to_bf16(float v) {
    uint32_t u = std::bit_cast<uint32_t>(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint32_t active_tpc_count(uint32_t work, uint32_t max_tpcs = 24) {
    return std::max(1u, std::min(work, max_tpcs));
}

inline DirectTpcTensor make_t1(uint64_t addr, DType dt, uint32_t d0) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 1;
    t.sizes[0] = d0;
    return t;
}

inline DirectTpcTensor make_t2(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t s1 = 0) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 2;
    t.sizes[0] = d0;
    t.sizes[1] = d1;
    if (s1) {
        t.strides[0] = 1;
        t.strides[1] = s1;
    }
    return t;
}

inline DirectTpcTensor make_t3(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 3;
    t.sizes[0] = d0;
    t.sizes[1] = d1;
    t.sizes[2] = d2;
    return t;
}

inline DirectTpcTensor make_t4(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = 4;
    t.sizes[0] = d0;
    t.sizes[1] = d1;
    t.sizes[2] = d2;
    t.sizes[3] = d3;
    return t;
}

// Helper to dispatch a KernelSpec cleanly using its exact GridSpec and `uses_hw_lut` -> `small_vlm` bit!
uint32_t add_spec_tpc(DirectPlan& plan,
                      uint64_t isa,
                      const dk::KernelSpec& spec,
                      std::span<const DirectTpcTensor> tensors,
                      std::span<const uint32_t> srfs,
                      const dk::GridSpec& g,
                      int wait_sob = -1,
                      uint32_t wait_target = 0,
                      int sig_sob = -1,
                      std::span<const int> tensor_patch_tags = {},
                      std::span<const int> srf_patch_tags = {}) {
    if (tensors.size() != spec.num_tensors || srfs.size() != spec.num_srfs) {
        throw std::logic_error("dsv41_layer: ABI mismatch dispatching " + std::string(spec.name));
    }
    plan.add_tpc_grid(isa,
                      tensors,
                      srfs,
                      g.grid_sizes,
                      g.split_dim,
                      g.tpcs,
                      wait_sob,
                      wait_target,
                      sig_sob,
                      0xf,
                      tensor_patch_tags,
                      0,
                      srf_patch_tags,
                      spec.uses_hw_lut ? 1 : 0);
    return active_tpc_count(g.grid_sizes[g.split_dim], g.tpcs);
}

// Track monotonic SOB credit totals so every wait_target is guaranteed exact (zero off-by-one SOB hangs!).
struct SobBook {
    int next_sob = 0;
    std::array<uint32_t, 128> expected{};

    int alloc() {
        if (next_sob >= 120) throw std::runtime_error("dsv41_layer: exceeded SM2 SOB budget (120)");
        expected[next_sob] = 0;
        return next_sob++;
    }

    uint32_t add(int sob, uint32_t credits) {
        if (sob >= 0) expected[sob] += credits;
        return sob >= 0 ? expected[sob] : 0;
    }

    uint32_t get(int sob) const { return sob >= 0 ? expected[sob] : 0; }
};

uint32_t mme_pair_signals(const MmeTemplate& tmpl) {
    return tmpl.signal_count * 2u;
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

}  // namespace

// ----------------------------------------------------------------------------- Utilities

std::array<uint32_t, 256> build_fp4_lut() {
    std::array<uint32_t, 256> out{};
    for (uint32_t b = 0; b < 256; ++b) {
        uint32_t entry = 0;
        for (int k = 0; k < 2; ++k) {
            const uint32_t shift = k == 0 ? 0u : 8u;
            const uint32_t nib = k == 0 ? (b & 15u) : (b >> 4);
            const uint32_t c = nib & 7u;
            const uint32_t L = ((nib & 8u) << 4) | (c > 1u ? (c << 2) : 0u);
            const uint32_t M01 = (c > 0u) ? 1u : 0u;
            entry |= (L << shift) | (M01 << (16u + shift));
        }
        out[b] = entry;
    }
    return out;
}

void build_rope_tables(uint32_t max_seq, float rope_theta, std::vector<float>& cos_out, std::vector<float>& sin_out) {
    constexpr uint32_t kPairs = dk::dsv41::kRopeHeadDim / 2;  // 32
    cos_out.resize(size_t(max_seq) * kPairs);
    sin_out.resize(size_t(max_seq) * kPairs);
    std::array<double, kPairs> inv_freq{};
    for (uint32_t p = 0; p < kPairs; ++p) {
        inv_freq[p] = 1.0 / std::pow(double(rope_theta), double(2 * p) / double(dk::dsv41::kRopeHeadDim));
    }
    for (uint32_t pos = 0; pos < max_seq; ++pos) {
        for (uint32_t p = 0; p < kPairs; ++p) {
            const double ang = double(pos) * inv_freq[p];
            cos_out[size_t(pos) * kPairs + p] = static_cast<float>(std::cos(ang));
            sin_out[size_t(pos) * kPairs + p] = static_cast<float>(std::sin(ang));
        }
    }
}

// ----------------------------------------------------------------------------- KernelRegistry

KernelRegistry::KernelRegistry(DirectRuntime& rt, std::vector<std::string> search_dirs)
    : rt_(rt), search_dirs_(std::move(search_dirs)) {
    if (const char* env = std::getenv("EP4_DIRECT_TPC_DIRS"); env && *env) {
        std::stringstream ss(env);
        std::string item;
        while (std::getline(ss, item, ':')) {
            if (!item.empty()) search_dirs_.push_back(item);
        }
    }
    // Search compiled direct_kernels/build FIRST, then build/tpc!
#ifdef DSV41_TPC_CORE_BUILD_DIR
    search_dirs_.push_back(DSV41_TPC_CORE_BUILD_DIR);
#endif
#ifdef EP4_DIRECT_DEFAULT_TPC_DIR
    search_dirs_.push_back(EP4_DIRECT_DEFAULT_TPC_DIR);
#endif
    search_dirs_.push_back("csrc/tpc_core/build");
    search_dirs_.push_back("build/tpc");
}

std::string KernelRegistry::resolve_path(const std::string& kernel_name) const {
    const std::vector<std::string> suffixes = {"", ".o", "_gaudi2.o"};
    for (const auto& dir : search_dirs_) {
        if (dir.empty()) continue;
        for (const auto& suf : suffixes) {
            fs::path cand = fs::path(dir) / (kernel_name + suf);
            if (fs::is_regular_file(cand)) return cand.string();
        }
    }
    return "";
}

uint64_t KernelRegistry::try_get(const std::string& kernel_name) {
    if (auto it = cache_.find(kernel_name); it != cache_.end()) return it->second;
    const std::string p = resolve_path(kernel_name);
    if (p.empty()) return 0;
    const uint64_t isa = rt_.load_tpc_elf(p);
    cache_.emplace(kernel_name, isa);
    return isa;
}

uint64_t KernelRegistry::get(const std::string& kernel_name) {
    const uint64_t isa = try_get(kernel_name);
    if (!isa) {
        std::ostringstream oss;
        oss << "KernelRegistry: TPC kernel '" << kernel_name << "' not found in search dirs:";
        for (const auto& d : search_dirs_) oss << " [" << d << "]";
        throw std::runtime_error(oss.str());
    }
    return isa;
}

uint64_t KernelRegistry::get(const dk::KernelSpec& spec) {
    uint64_t isa = try_get(std::string(spec.obj_file));
    if (!isa) isa = get(std::string(spec.name));
    if (rt_.isa_uses_small_vlm(isa) != spec.uses_hw_lut) {
        throw std::runtime_error("KernelRegistry: ELF .tpc_metadata small_vlm mismatch for '" +
                                 std::string(spec.name) + "' (expected uses_hw_lut=" +
                                 std::to_string(int(spec.uses_hw_lut)) + ")");
    }
    return isa;
}

// ----------------------------------------------------------------------------- Dsv41MmeTemplates

Dsv41MmeTemplates Dsv41MmeTemplates::load_decode(const std::string& desc_dir,
                                                 uint32_t R,
                                                 uint32_t mla_q_tile,
                                                 uint32_t kv_tile_w,
                                                 bool p_is_fp8) {
    Dsv41MmeTemplates t;
    t.R = R;
    t.mla_q_tile = mla_q_tile;
    t.kv_tile_w = kv_tile_w;
    t.p_is_fp8 = p_is_fp8;

    auto load = [&](const std::string& name) {
        return MmeTemplate::load_dir((fs::path(desc_dir) / name).string());
    };
    const std::string rs = "_R" + std::to_string(R);
    const std::string mla_tag = "_R" + std::to_string(mla_q_tile) + "_W" + std::to_string(kv_tile_w);

    t.wqa_kv = load("wqa_kv" + rs);
    t.wqb = load("wqb" + rs);
    t.woa_1g = load("woa_1g" + rs);
    t.wob = load("wob" + rs);
    t.mla_qk = load("mla_qk_bf16" + mla_tag);
    t.mla_pv = load((p_is_fp8 ? "mla_pv_f8" : "mla_pv_bf16") + mla_tag);
    t.router = load("router" + rs);
    t.shared_w13 = load("shared_w13" + rs);
    t.shared_w2 = load("shared_w2" + rs);
    return t;
}

Dsv41MmeTemplates Dsv41MmeTemplates::load_prefill(const std::string& desc_dir,
                                                  uint32_t proj_tile,
                                                  uint32_t q_tile,
                                                  uint32_t kv_tile,
                                                  uint32_t moe_cap,
                                                  bool p_is_fp8) {
    Dsv41MmeTemplates t;
    t.R = proj_tile;
    t.mla_q_tile = q_tile;
    t.kv_tile_w = kv_tile;
    t.moe_cap = moe_cap;
    t.p_is_fp8 = p_is_fp8;

    auto load = [&](const std::string& name) {
        return MmeTemplate::load_dir((fs::path(desc_dir) / name).string());
    };
    const std::string rs = "_R" + std::to_string(proj_tile);
    t.shared_w13 = load("shared_w13" + rs);
    t.shared_w2 = load("shared_w2" + rs);
    t.router = load("router" + rs);

    const std::string cs = "_cap" + std::to_string(moe_cap);
    if (fs::is_directory(fs::path(desc_dir) / ("moe_w13_half" + cs)) &&
        fs::is_directory(fs::path(desc_dir) / ("moe_w2" + cs))) {
        t.moe_w13_half = load("moe_w13_half" + cs);
        t.moe_w2 = load("moe_w2" + cs);
        t.has_prefill_moe = true;
    }
    return t;
}

// ----------------------------------------------------------------------------- Synthetic Weights Helper

Dsv41SyntheticModel create_synthetic_weights(DirectRuntime& rt,
                                             uint32_t n_layers,
                                             uint32_t rank,
                                             uint32_t world_size,
                                             bool include_hot_tp4,
                                             bool share_fp4_across_layers) {
    Dsv41SyntheticModel out;
    out.weights.rank = rank;
    out.weights.world_size = world_size;
    out.weights.layers.resize(n_layers);

    constexpr uint64_t kA = 4096;
    struct AllocPlan {
        uint64_t cur = 0;
        uint64_t reserve(uint64_t bytes) {
            const uint64_t off = cur;
            cur = align_up(cur + bytes, kA);
            return off;
        }
    };

    struct LayerOffs {
        uint64_t attn_norm, ffn_norm, q_norm, kv_norm, attn_sink;
        uint64_t gate_w, gate_b;
        uint64_t qa_kv_w, qa_kv_s, qa_kv_si;
        uint64_t qb_w, qb_s, qb_si;
        uint64_t woa_w, woa_s, woa_si;
        uint64_t wob_w, wob_s, wob_si;
        uint64_t w13_w, w13_s, w13_si;
        uint64_t w2_w, w2_s, w2_si;
    };
    AllocPlan dp;
    std::vector<LayerOffs> lo(n_layers);
    for (uint32_t li = 0; li < n_layers; ++li) {
        auto& o = lo[li];
        o.attn_norm = dp.reserve(Dsv41Dims::H * 2);
        o.ffn_norm = dp.reserve(Dsv41Dims::H * 2);
        o.q_norm = dp.reserve(Dsv41Dims::Q_LORA * 2);
        o.kv_norm = dp.reserve(Dsv41Dims::KV_DIM * 2);
        o.attn_sink = dp.reserve(Dsv41Dims::N_LOCAL_HEADS * 4);
        o.gate_w = dp.reserve(uint64_t(Dsv41Dims::N_ROUTED_EXPERTS) * Dsv41Dims::H * 2);
        o.gate_b = dp.reserve(Dsv41Dims::N_ROUTED_EXPERTS * 4);

        auto res_f8 = [&](uint64_t w_b, uint64_t s_n, uint64_t& w, uint64_t& s, uint64_t& si) {
            w = dp.reserve(w_b);
            s = dp.reserve(s_n * 4);
            si = dp.reserve(s_n * 4);
        };
        res_f8(uint64_t(Dsv41Dims::QA_KV_DIM) * Dsv41Dims::H, Dsv41Dims::QA_KV_DIM, o.qa_kv_w, o.qa_kv_s, o.qa_kv_si);
        res_f8(uint64_t(Dsv41Dims::QB_DIM) * Dsv41Dims::Q_LORA, Dsv41Dims::QB_DIM, o.qb_w, o.qb_s, o.qb_si);
        res_f8(uint64_t(Dsv41Dims::O_LOCAL_GROUPS) * Dsv41Dims::O_LORA * Dsv41Dims::O_GROUP_IN,
               Dsv41Dims::WOB_IN, o.woa_w, o.woa_s, o.woa_si);
        res_f8(uint64_t(Dsv41Dims::H) * Dsv41Dims::WOB_IN, Dsv41Dims::H, o.wob_w, o.wob_s, o.wob_si);
        res_f8(uint64_t(Dsv41Dims::SHARED_2I) * Dsv41Dims::H, Dsv41Dims::SHARED_2I, o.w13_w, o.w13_s, o.w13_si);
        res_f8(uint64_t(Dsv41Dims::H) * Dsv41Dims::SHARED_I, Dsv41Dims::H, o.w2_w, o.w2_s, o.w2_si);
    }

    const uint32_t n_fp4_banks = share_fp4_across_layers ? 1u : n_layers;
    struct Fp4Offs {
        uint64_t pk13, st13, rs13, pk2, st2, rs2;
        uint64_t h_pk13 = 0, h_st13 = 0, h_rs13 = 0, h_pk2 = 0, h_st2 = 0, h_rs2 = 0, h_map = 0;
        uint32_t hot_ic = 512;
    };
    AllocPlan fp;
    std::vector<Fp4Offs> fo(n_fp4_banks);
    constexpr uint32_t E = Dsv41Dims::N_LOCAL_EXPERTS;  // 96
    for (uint32_t bi = 0; bi < n_fp4_banks; ++bi) {
        auto& f = fo[bi];
        f.pk13 = fp.reserve(uint64_t(E) * Dsv41Dims::MOE_2I * (Dsv41Dims::H / 2));
        f.st13 = fp.reserve(uint64_t(E) * (Dsv41Dims::MOE_2I / 32) * 5 * 1024);
        f.rs13 = fp.reserve(uint64_t(E) * Dsv41Dims::MOE_2I * 4);
        f.pk2 = fp.reserve(uint64_t(E) * Dsv41Dims::H * (Dsv41Dims::MOE_I / 2));
        f.st2 = fp.reserve(uint64_t(E) * (Dsv41Dims::H / 32) * 3 * 768);
        f.rs2 = fp.reserve(uint64_t(E) * Dsv41Dims::H * 4);
        if (include_hot_tp4) {
            constexpr uint32_t E_hot = 32;
            f.hot_ic = ((bi % world_size) == rank) ? 768u : 512u;
            f.h_pk13 = fp.reserve(uint64_t(E_hot) * (2 * f.hot_ic) * (Dsv41Dims::H / 2));
            f.h_st13 = fp.reserve(uint64_t(E_hot) * ((2 * f.hot_ic) / 32) * 5 * 1024);
            f.h_rs13 = fp.reserve(uint64_t(E_hot) * (2 * f.hot_ic) * 4);
            f.h_pk2 = fp.reserve(uint64_t(E_hot) * Dsv41Dims::H * (f.hot_ic / 2));
            f.h_st2 = fp.reserve(uint64_t(E_hot) * (Dsv41Dims::H / 32) * 1 * ((f.hot_ic / 256) * 256));
            f.h_rs2 = fp.reserve(uint64_t(E_hot) * Dsv41Dims::H * 4);
            f.h_map = fp.reserve(uint64_t(Dsv41Dims::N_ROUTED_EXPERTS) * 4);
        }
    }

    out.dense_arena = DeviceMem(rt.device_id(), dp.cur);
    out.fp4_arena = DeviceMem(rt.device_id(), fp.cur);
    out.total_bytes = dp.cur + fp.cur;

    std::vector<uint16_t> bf16_ones(Dsv41Dims::H, float_to_bf16(1.0f));
    std::vector<uint16_t> bf16_small(uint64_t(Dsv41Dims::N_ROUTED_EXPERTS) * Dsv41Dims::H, float_to_bf16(0.01f));
    std::vector<float> f32_scale(Dsv41Dims::QB_DIM, 1.0f / 128.0f);
    std::vector<float> f32_zero(Dsv41Dims::N_ROUTED_EXPERTS, 0.0f);
    std::vector<uint8_t> f8_small(uint64_t(Dsv41Dims::QB_DIM) * Dsv41Dims::Q_LORA, 0x38u);

    const uint64_t db = out.dense_arena.addr();
    const uint64_t fb = out.fp4_arena.addr();

    for (uint32_t bi = 0; bi < n_fp4_banks; ++bi) {
        const auto& f = fo[bi];
        std::vector<float> rs13_host(uint64_t(E) * Dsv41Dims::MOE_2I, 1.0f);
        std::vector<float> rs2_host(uint64_t(E) * Dsv41Dims::H, 1.0f);
        rt.upload_sync(rs13_host.data(), fb + f.rs13, rs13_host.size() * 4);
        rt.upload_sync(rs2_host.data(), fb + f.rs2, rs2_host.size() * 4);
        std::vector<uint8_t> st_buf(16ull << 20, 125u);
        auto fill_u8 = [&](uint64_t dst, uint64_t total, uint8_t val) {
            std::fill(st_buf.begin(), st_buf.end(), val);
            for (uint64_t pos = 0; pos < total; pos += st_buf.size()) {
                const uint64_t len = std::min<uint64_t>(st_buf.size(), total - pos);
                rt.upload_sync(st_buf.data(), dst + pos, len);
            }
        };
        fill_u8(fb + f.pk13, uint64_t(E) * Dsv41Dims::MOE_2I * (Dsv41Dims::H / 2), 0x11u);
        fill_u8(fb + f.st13, uint64_t(E) * (Dsv41Dims::MOE_2I / 32) * 5 * 1024, 125u);
        fill_u8(fb + f.pk2, uint64_t(E) * Dsv41Dims::H * (Dsv41Dims::MOE_I / 2), 0x11u);
        fill_u8(fb + f.st2, uint64_t(E) * (Dsv41Dims::H / 32) * 3 * 768, 125u);
        if (include_hot_tp4) {
            constexpr uint32_t E_hot = 32;
            std::vector<float> hrs13(uint64_t(E_hot) * 2 * f.hot_ic, 1.0f);
            std::vector<float> hrs2(uint64_t(E_hot) * Dsv41Dims::H, 1.0f);
            rt.upload_sync(hrs13.data(), fb + f.h_rs13, hrs13.size() * 4);
            rt.upload_sync(hrs2.data(), fb + f.h_rs2, hrs2.size() * 4);
            fill_u8(fb + f.h_pk13, uint64_t(E_hot) * (2 * f.hot_ic) * (Dsv41Dims::H / 2), 0x11u);
            fill_u8(fb + f.h_st13, uint64_t(E_hot) * ((2 * f.hot_ic) / 32) * 5 * 1024, 125u);
            fill_u8(fb + f.h_pk2, uint64_t(E_hot) * Dsv41Dims::H * (f.hot_ic / 2), 0x11u);
            fill_u8(fb + f.h_st2, uint64_t(E_hot) * (Dsv41Dims::H / 32) * 1 * ((f.hot_ic / 256) * 256), 125u);
            std::vector<int32_t> hmap(Dsv41Dims::N_ROUTED_EXPERTS, -1);
            for (uint32_t i = 0; i < E_hot; ++i) hmap[i] = static_cast<int32_t>(i);
            rt.upload_sync(hmap.data(), fb + f.h_map, hmap.size() * 4);
        }
    }

    for (uint32_t li = 0; li < n_layers; ++li) {
        const auto& o = lo[li];
        auto& lw = out.weights.layers[li];
        lw.layer_id = li;

        rt.upload_sync(bf16_ones.data(), db + o.attn_norm, Dsv41Dims::H * 2);
        rt.upload_sync(bf16_ones.data(), db + o.ffn_norm, Dsv41Dims::H * 2);
        rt.upload_sync(bf16_ones.data(), db + o.q_norm, Dsv41Dims::Q_LORA * 2);
        rt.upload_sync(bf16_ones.data(), db + o.kv_norm, Dsv41Dims::KV_DIM * 2);
        rt.upload_sync(f32_zero.data(), db + o.attn_sink, Dsv41Dims::N_LOCAL_HEADS * 4);
        rt.upload_sync(f32_zero.data(), db + o.gate_b, Dsv41Dims::N_ROUTED_EXPERTS * 4);
        if (li == 0) {
            rt.upload_sync(bf16_small.data(), db + o.gate_w, bf16_small.size() * 2);
        }

        auto init_f8 = [&](Fp8WeightView& v, uint64_t w_off, uint64_t s_off, uint64_t si_off,
                           uint32_t g, uint32_t out_f, uint32_t in_f) {
            const uint64_t wb = uint64_t(g) * out_f * in_f;
            const uint64_t sn = uint64_t(g) * out_f;
            v.groups = g;
            v.out_features = out_f;
            v.in_features = in_f;
            v.w = {db + w_off, wb, DType::F8, g > 1 ? std::vector<int64_t>{g, out_f, in_f}
                                                   : std::vector<int64_t>{out_f, in_f}};
            v.s = {db + s_off, sn * 4, DType::F32, {int64_t(sn)}};
            v.s_interleaved = {db + si_off, sn * 4, DType::F32, {int64_t(sn)}};
            rt.upload_sync(f32_scale.data(), v.s.addr, sn * 4);
            rt.upload_sync(f32_scale.data(), v.s_interleaved.addr, sn * 4);
            if (li == 0) {
                for (uint64_t pos = 0; pos < wb; pos += f8_small.size()) {
                    const uint64_t len = std::min<uint64_t>(f8_small.size(), wb - pos);
                    rt.upload_sync(f8_small.data(), v.w.addr + pos, len);
                }
            }
        };

        lw.attn_norm = {db + o.attn_norm, Dsv41Dims::H * 2, DType::BF16, {Dsv41Dims::H}};
        lw.ffn_norm = {db + o.ffn_norm, Dsv41Dims::H * 2, DType::BF16, {Dsv41Dims::H}};
        lw.q_norm = {db + o.q_norm, Dsv41Dims::Q_LORA * 2, DType::BF16, {Dsv41Dims::Q_LORA}};
        lw.kv_norm = {db + o.kv_norm, Dsv41Dims::KV_DIM * 2, DType::BF16, {Dsv41Dims::KV_DIM}};
        lw.attn_sink = {db + o.attn_sink, Dsv41Dims::N_LOCAL_HEADS * 4, DType::F32, {Dsv41Dims::N_LOCAL_HEADS}};
        lw.gate_weight = {db + o.gate_w, uint64_t(Dsv41Dims::N_ROUTED_EXPERTS) * Dsv41Dims::H * 2, DType::BF16,
                          {Dsv41Dims::N_ROUTED_EXPERTS, Dsv41Dims::H}};
        lw.gate_bias = {db + o.gate_b, Dsv41Dims::N_ROUTED_EXPERTS * 4, DType::F32, {Dsv41Dims::N_ROUTED_EXPERTS}};

        init_f8(lw.qa_kv, o.qa_kv_w, o.qa_kv_s, o.qa_kv_si, 1, Dsv41Dims::QA_KV_DIM, Dsv41Dims::H);
        init_f8(lw.qb, o.qb_w, o.qb_s, o.qb_si, 1, Dsv41Dims::QB_DIM, Dsv41Dims::Q_LORA);
        init_f8(lw.wo_a, o.woa_w, o.woa_s, o.woa_si, Dsv41Dims::O_LOCAL_GROUPS, Dsv41Dims::O_LORA, Dsv41Dims::O_GROUP_IN);
        init_f8(lw.wo_b, o.wob_w, o.wob_s, o.wob_si, 1, Dsv41Dims::H, Dsv41Dims::WOB_IN);
        init_f8(lw.w13, o.w13_w, o.w13_s, o.w13_si, 1, Dsv41Dims::SHARED_2I, Dsv41Dims::H);
        init_f8(lw.w2, o.w2_w, o.w2_s, o.w2_si, 1, Dsv41Dims::H, Dsv41Dims::SHARED_I);

        const auto& f = fo[share_fp4_across_layers ? 0u : li];
        lw.fp4.n_experts = E;
        lw.fp4.inter_dim = Dsv41Dims::MOE_I;
        lw.fp4.hidden_dim = Dsv41Dims::H;
        lw.fp4.s13_splits = 1;
        lw.fp4.s13_width = 5120;
        lw.fp4.s2_splits = 1;
        lw.fp4.s2_width = 2304;
        lw.fp4.start_idx = static_cast<int32_t>(rank * E);
        lw.fp4.pk13 = {fb + f.pk13, uint64_t(E) * Dsv41Dims::MOE_2I * (Dsv41Dims::H / 2), DType::U8,
                       {E, Dsv41Dims::MOE_2I, Dsv41Dims::H / 2}};
        lw.fp4.st13 = {fb + f.st13, uint64_t(E) * (Dsv41Dims::MOE_2I / 32) * 1 * 5120, DType::U8,
                       {E, Dsv41Dims::MOE_2I / 32, 1, 5120}};
        lw.fp4.rs13 = {fb + f.rs13, uint64_t(E) * Dsv41Dims::MOE_2I * 4, DType::F32, {E, Dsv41Dims::MOE_2I}};
        lw.fp4.pk2 = {fb + f.pk2, uint64_t(E) * Dsv41Dims::H * (Dsv41Dims::MOE_I / 2), DType::U8,
                      {E, Dsv41Dims::H, Dsv41Dims::MOE_I / 2}};
        lw.fp4.st2 = {fb + f.st2, uint64_t(E) * (Dsv41Dims::H / 32) * 1 * 2304, DType::U8,
                      {E, Dsv41Dims::H / 32, 1, 2304}};
        lw.fp4.rs2 = {fb + f.rs2, uint64_t(E) * Dsv41Dims::H * 4, DType::F32, {E, Dsv41Dims::H}};

        if (include_hot_tp4) {
            constexpr uint32_t E_hot = 32;
            lw.hot_fp4.n_experts = E_hot;
            lw.hot_fp4.inter_dim = f.hot_ic;
            lw.hot_fp4.hidden_dim = Dsv41Dims::H;
            lw.hot_fp4.s13_splits = 1;
            lw.hot_fp4.s13_width = 5120;
            lw.hot_fp4.s2_splits = 1;
            lw.hot_fp4.s2_width = (f.hot_ic / 256) * 256;
            lw.hot_fp4.start_idx = 0;
            lw.hot_fp4.pk13 = {fb + f.h_pk13, uint64_t(E_hot) * (2 * f.hot_ic) * (Dsv41Dims::H / 2), DType::U8,
                               {E_hot, int64_t(2 * f.hot_ic), Dsv41Dims::H / 2}};
            lw.hot_fp4.st13 = {fb + f.h_st13, uint64_t(E_hot) * ((2 * f.hot_ic) / 32) * 1 * 5120, DType::U8,
                               {E_hot, int64_t((2 * f.hot_ic) / 32), 1, 5120}};
            lw.hot_fp4.rs13 = {fb + f.h_rs13, uint64_t(E_hot) * (2 * f.hot_ic) * 4, DType::F32,
                               {E_hot, int64_t(2 * f.hot_ic)}};
            lw.hot_fp4.pk2 = {fb + f.h_pk2, uint64_t(E_hot) * Dsv41Dims::H * (f.hot_ic / 2), DType::U8,
                              {E_hot, Dsv41Dims::H, int64_t(f.hot_ic / 2)}};
            lw.hot_fp4.st2 = {fb + f.h_st2, uint64_t(E_hot) * (Dsv41Dims::H / 32) * 1 * lw.hot_fp4.s2_width, DType::U8,
                              {E_hot, Dsv41Dims::H / 32, 1, int64_t(lw.hot_fp4.s2_width)}};
            lw.hot_fp4.rs2 = {fb + f.h_rs2, uint64_t(E_hot) * Dsv41Dims::H * 4, DType::F32, {E_hot, Dsv41Dims::H}};
            lw.hot_fp4.map = {fb + f.h_map, Dsv41Dims::N_ROUTED_EXPERTS * 4, DType::I32,
                              {Dsv41Dims::N_ROUTED_EXPERTS}};
        }
    }
    return out;
}

// ----------------------------------------------------------------------------- Dsv41DecodeEngine

Dsv41DecodeEngine::Dsv41DecodeEngine(DirectRuntime& rt,
                                     const Dsv41DecodeConfig& cfg,
                                     const Ep4wModelWeights& weights)
    : rt_(rt),
      cfg_(cfg),
      sram_(DecodeSramLayout::build(rt.sram_base(), rt.sram_size(), cfg.R, cfg.kv_tile_w, cfg.p_is_fp8)),
      kernels_(rt, cfg.tpc_dirs),
      mme_(Dsv41MmeTemplates::load_decode(cfg.desc_dir, cfg.R, sram_.mla_q_tile, cfg.kv_tile_w, cfg.p_is_fp8)),
      weights_(weights) {
    if (cfg_.n_layers == 0 || cfg_.n_layers > weights_.layers.size()) {
        throw std::invalid_argument("Dsv41DecodeEngine: n_layers out of range for loaded weights");
    }
    if (cfg_.n_kv_tiles == 0 || cfg_.n_kv_tiles > 12) {
        throw std::invalid_argument("Dsv41DecodeEngine: n_kv_tiles must be in 1..12 per DirectPlan");
    }

    // 1. Allocate persistent cross-HCCL state in HBM (100% immune to libhcl.so / SCAL SRAM scratchpad reuse!)
    const uint64_t x_res_bytes = align_up(uint64_t(cfg_.R) * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2, 4096);
    const uint64_t hc4_bytes = align_up(uint64_t(cfg_.R) * Dsv41Dims::HC_MULT * 4, 4096);
    const uint64_t hc16_bytes = align_up(uint64_t(cfg_.R) * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT * 4, 4096);
    x_res_hbm_ = DeviceMem(rt_.device_id(), x_res_bytes);
    attn_hc_pre_hbm_ = DeviceMem(rt_.device_id(), hc4_bytes);
    attn_hc_post_hbm_ = DeviceMem(rt_.device_id(), hc4_bytes);
    attn_hc_comb_hbm_ = DeviceMem(rt_.device_id(), hc16_bytes);
    ffn_hc_pre_hbm_ = DeviceMem(rt_.device_id(), hc4_bytes);
    ffn_hc_post_hbm_ = DeviceMem(rt_.device_id(), hc4_bytes);
    ffn_hc_comb_hbm_ = DeviceMem(rt_.device_id(), hc16_bytes);
    rope_pos_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(cfg_.R) * sizeof(int32_t), 4096));
    kv_slots_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(cfg_.R) * 2 * sizeof(int32_t), 4096));
    fp4_lut_hbm_ = DeviceMem(rt_.device_id(), 4096);

    const auto lut = build_fp4_lut();
    rt_.upload_sync(lut.data(), fp4_lut_hbm_.addr(), lut.size() * sizeof(uint32_t));

    // 2. Build & upload RoPE cos/sin tables [32, max_rope_seq] F32
    std::vector<float> cos_tab, sin_tab;
    build_rope_tables(cfg_.max_rope_seq, 10000.0f, cos_tab, sin_tab);
    rope_cos_ = DeviceMem(rt_.device_id(), cos_tab.size() * sizeof(float));
    rope_sin_ = DeviceMem(rt_.device_id(), sin_tab.size() * sizeof(float));
    rt_.upload_sync(cos_tab.data(), rope_cos_.addr(), cos_tab.size() * sizeof(float));
    rt_.upload_sync(sin_tab.data(), rope_sin_.addr(), sin_tab.size() * sizeof(float));

    // 3. Allocate HBM KV cache & HCCL collective staging buffers
    kv_layer_bytes_ = align_up(uint64_t(cfg_.kv_batch) * cfg_.kv_cache_cap * Dsv41Dims::KV_DIM * 2, 4096);
    kv_cache_ = DeviceMem(rt_.device_id(), kv_layer_bytes_ * cfg_.n_layers);

    const uint64_t comm_bytes = align_up(uint64_t(cfg_.R) * Dsv41Dims::H * 2, 4096);
    comm_attn_send_ = DeviceMem(rt_.device_id(), comm_bytes);
    comm_attn_recv_ = DeviceMem(rt_.device_id(), comm_bytes);
    comm_ffn_send_ = DeviceMem(rt_.device_id(), comm_bytes);
    comm_ffn_recv_ = DeviceMem(rt_.device_id(), comm_bytes);

    dummy_hot_map_ = DeviceMem(rt_.device_id(), Dsv41Dims::N_ROUTED_EXPERTS * sizeof(int32_t));
    std::vector<int32_t> neg1(Dsv41Dims::N_ROUTED_EXPERTS, -1);
    rt_.upload_sync(neg1.data(), dummy_hot_map_.addr(), neg1.size() * sizeof(int32_t));

    // 4. Compile reusable per-layer DirectPlans ONCE at startup (ZERO Synapse GC, ZERO runtime compiles!)
    layers_.resize(cfg_.n_layers);
    for (uint32_t li = 0; li < cfg_.n_layers; ++li) {
        const auto& lw = weights_.layers[li];
        auto& lp = layers_[li];
        lp.layer_id = li;
        lp.n_kv_tiles = cfg_.n_kv_tiles;
        lp.use_hot_tp4 = cfg_.use_hot_tp4 && lw.has_hot_fp4() && cfg_.R <= 48;
        lp.plan_attn = build_plan_attn(li, lw);
        lp.plan_ffn = build_plan_ffn_decode(li, lw, /*enable_shared=*/true, /*enable_routed=*/true,
                                            cfg_.include_attn_hc_post);
        lp.plan_post_ffn = build_plan_post_ffn(li);
    }
}

void Dsv41DecodeEngine::init_state(const std::vector<uint16_t>& x_res_bf16,
                                   const std::vector<int32_t>& rope_pos,
                                   const std::vector<int32_t>& kv_slots) {
    const uint32_t R = cfg_.R;
    if (x_res_bf16.size() != size_t(R) * Dsv41Dims::HC_MULT * Dsv41Dims::H) {
        throw std::invalid_argument("Dsv41DecodeEngine::init_state: x_res_bf16 size mismatch");
    }
    if (rope_pos.size() != R || kv_slots.size() != size_t(R) * 2) {
        throw std::invalid_argument("Dsv41DecodeEngine::init_state: rope_pos/kv_slots size mismatch");
    }
    rt_.upload_sync(x_res_bf16.data(), x_res_hbm_.addr(), x_res_bf16.size() * sizeof(uint16_t));
    rt_.upload_sync(rope_pos.data(), rope_pos_hbm_.addr(), rope_pos.size() * sizeof(int32_t));
    rt_.upload_sync(kv_slots.data(), kv_slots_hbm_.addr(), kv_slots.size() * sizeof(int32_t));

    std::vector<float> pre(size_t(R) * 4, 0.0f);
    std::vector<float> post(size_t(R) * 4, 0.25f);
    std::vector<float> comb(size_t(R) * 16, 0.0f);
    for (uint32_t r = 0; r < R; ++r) {
        pre[size_t(r) * 4 + 0] = 1.0f;
        for (uint32_t i = 0; i < 4; ++i) comb[size_t(r) * 16 + i * 4 + i] = 1.0f;
    }
    set_hc_mixes(pre, post, comb, pre, post, comb);

    // Zero comm staging buffers AND HBM KV cache (prevents 0.0 * NaN = NaN in MLA PV MME on uninitialized slots!).
    constexpr uint64_t kZeroChunk = 2ull << 20;
    std::vector<uint8_t> zeros(std::max<uint64_t>(comm_attn_recv_.size(), kZeroChunk), 0);
    rt_.upload_sync(zeros.data(), comm_attn_send_.addr(), comm_attn_send_.size());
    rt_.upload_sync(zeros.data(), comm_attn_recv_.addr(), comm_attn_recv_.size());
    rt_.upload_sync(zeros.data(), comm_ffn_send_.addr(), comm_ffn_send_.size());
    rt_.upload_sync(zeros.data(), comm_ffn_recv_.addr(), comm_ffn_recv_.size());

    const uint64_t kv_total = kv_layer_bytes_ * cfg_.n_layers;
    for (uint64_t off = 0; off < kv_total; off += zeros.size()) {
        const uint64_t len = std::min<uint64_t>(zeros.size(), kv_total - off);
        rt_.upload_sync(zeros.data(), kv_cache_.addr() + off, len);
    }
}

void Dsv41DecodeEngine::set_hc_mixes(const std::vector<float>& attn_pre,
                                     const std::vector<float>& attn_post,
                                     const std::vector<float>& attn_comb,
                                     const std::vector<float>& ffn_pre,
                                     const std::vector<float>& ffn_post,
                                     const std::vector<float>& ffn_comb) {
    const size_t n4 = size_t(cfg_.R) * Dsv41Dims::HC_MULT;
    const size_t n16 = size_t(cfg_.R) * Dsv41Dims::HC_MULT * Dsv41Dims::HC_MULT;
    if (attn_pre.size() != n4 || attn_post.size() != n4 || attn_comb.size() != n16 ||
        ffn_pre.size() != n4 || ffn_post.size() != n4 || ffn_comb.size() != n16) {
        throw std::invalid_argument("Dsv41DecodeEngine::set_hc_mixes: size mismatch");
    }
    rt_.upload_sync(attn_pre.data(), attn_hc_pre_hbm_.addr(), n4 * sizeof(float));
    rt_.upload_sync(attn_post.data(), attn_hc_post_hbm_.addr(), n4 * sizeof(float));
    rt_.upload_sync(attn_comb.data(), attn_hc_comb_hbm_.addr(), n16 * sizeof(float));
    rt_.upload_sync(ffn_pre.data(), ffn_hc_pre_hbm_.addr(), n4 * sizeof(float));
    rt_.upload_sync(ffn_post.data(), ffn_hc_post_hbm_.addr(), n4 * sizeof(float));
    rt_.upload_sync(ffn_comb.data(), ffn_hc_comb_hbm_.addr(), n16 * sizeof(float));
}

std::vector<uint16_t> Dsv41DecodeEngine::download_x_res() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::HC_MULT * Dsv41Dims::H);
    rt_.download_sync(x_res_hbm_.addr(), out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> Dsv41DecodeEngine::download_attn_out() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::H);
    rt_.download_sync(comm_attn_send_.addr(), out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> Dsv41DecodeEngine::download_ffn_out() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::H);
    rt_.download_sync(comm_ffn_send_.addr(), out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> Dsv41DecodeEngine::download_attn_reduced() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::H);
    rt_.download_sync(comm_attn_recv_.addr(), out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> Dsv41DecodeEngine::download_ffn_reduced() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::H);
    rt_.download_sync(comm_ffn_recv_.addr(), out.data(), out.size() * sizeof(uint16_t));
    return out;
}

void Dsv41DecodeEngine::upload_attn_reduced(const std::vector<uint16_t>& buf) {
    if (buf.size() != size_t(cfg_.R) * Dsv41Dims::H) {
        throw std::invalid_argument("Dsv41DecodeEngine::upload_attn_reduced: size mismatch");
    }
    rt_.upload_sync(buf.data(), comm_attn_recv_.addr(), buf.size() * sizeof(uint16_t));
}

void Dsv41DecodeEngine::upload_ffn_reduced(const std::vector<uint16_t>& buf) {
    if (buf.size() != size_t(cfg_.R) * Dsv41Dims::H) {
        throw std::invalid_argument("Dsv41DecodeEngine::upload_ffn_reduced: size mismatch");
    }
    rt_.upload_sync(buf.data(), comm_ffn_recv_.addr(), buf.size() * sizeof(uint16_t));
}

std::vector<uint16_t> Dsv41DecodeEngine::download_sram_x_norm() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::H);
    rt_.download_sync(sram_.x_norm, out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> Dsv41DecodeEngine::download_sram_qa_kv() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::QA_KV_DIM);
    rt_.download_sync(sram_.qa_kv_dq, out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> Dsv41DecodeEngine::download_sram_qb() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::QB_DIM);
    rt_.download_sync(sram_.q_all, out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> Dsv41DecodeEngine::download_sram_q_rope() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::QB_DIM);
    rt_.download_sync(sram_.q_raw, out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> Dsv41DecodeEngine::download_sram_mla_o() {
    std::vector<uint16_t> out(size_t(cfg_.R) * Dsv41Dims::QB_DIM);
    rt_.download_sync(sram_.o_bf16, out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<uint16_t> Dsv41DecodeEngine::download_kv_cache_prefix(uint32_t layer_idx, uint32_t n_rows) {
    if (n_rows > cfg_.kv_cache_cap) {
        throw std::invalid_argument("Dsv41DecodeEngine::download_kv_cache_prefix: n_rows > kv_cache_cap");
    }
    std::vector<uint16_t> out(size_t(n_rows) * Dsv41Dims::KV_DIM);
    rt_.download_sync(kv_cache_hbm(layer_idx), out.data(), out.size() * sizeof(uint16_t));
    return out;
}

std::vector<float> Dsv41DecodeEngine::download_sram_router_logits() {
    std::vector<float> out(size_t(cfg_.R) * Dsv41Dims::N_ROUTED_EXPERTS);
    rt_.download_sync(sram_.router_logits, out.data(), out.size() * sizeof(float));
    return out;
}

std::vector<int32_t> Dsv41DecodeEngine::download_sram_topk_idx() {
    std::vector<int32_t> out(size_t(cfg_.R) * Dsv41Dims::TOPK);
    rt_.download_sync(sram_.topk_idx, out.data(), out.size() * sizeof(int32_t));
    return out;
}

std::vector<float> Dsv41DecodeEngine::download_sram_topk_w() {
    std::vector<float> out(size_t(cfg_.R) * Dsv41Dims::TOPK);
    rt_.download_sync(sram_.topk_w, out.data(), out.size() * sizeof(float));
    return out;
}

double Dsv41DecodeEngine::run_plan_attn(uint32_t layer_idx) {
    return layers_.at(layer_idx).plan_attn->run();
}

double Dsv41DecodeEngine::run_plan_ffn(uint32_t layer_idx) {
    return layers_.at(layer_idx).plan_ffn->run();
}

double Dsv41DecodeEngine::run_plan_post_ffn(uint32_t layer_idx) {
    return layers_.at(layer_idx).plan_post_ffn->run();
}

std::vector<uint16_t> Dsv41DecodeEngine::run_isolated_shared_ffn(uint32_t layer_idx) {
    const auto& lw = weights_.layers.at(layer_idx);
    auto plan = build_plan_ffn_decode(layer_idx, lw, /*enable_shared=*/true, /*enable_routed=*/false,
                                      /*include_hc_post=*/false);
    (void)plan->run();
    return download_ffn_out();
}

std::vector<uint16_t> Dsv41DecodeEngine::run_isolated_routed_ffn(uint32_t layer_idx) {
    const auto& lw = weights_.layers.at(layer_idx);
    auto plan = build_plan_ffn_decode(layer_idx, lw, /*enable_shared=*/false, /*enable_routed=*/true,
                                      /*include_hc_post=*/false);
    (void)plan->run();
    return download_ffn_out();
}

// ----------------------------------------------------------------------------- PlanAttn Builder

std::unique_ptr<DirectPlan> Dsv41DecodeEngine::build_plan_attn(uint32_t layer_idx, const LayerWeights& lw) {
    auto plan = std::make_unique<DirectPlan>(rt_);
    SobBook sobs;
    const uint32_t R = cfg_.R;
    const uint32_t W = cfg_.kv_tile_w;
    const uint32_t n_tiles = cfg_.n_kv_tiles;
    const uint32_t q_tile = sram_.mla_q_tile;
    const uint32_t q_rows = q_tile * Dsv41Dims::N_LOCAL_HEADS;
    const uint32_t n_parts_dq = (R <= 6) ? 4u : ((R <= 12) ? 2u : 1u);

    const uint64_t isa_hc_pre = kernels_.get(dk::hc_pre_rmsnorm_fp8::kSpec);
    const uint64_t isa_dq_add = kernels_.get(dk::fp8_dq_add_bf16::kSpec);
    const uint64_t isa_rmsnorm = kernels_.get(dk::rmsnorm_fp8::kSpec);
    const uint64_t isa_rope_kv = kernels_.get(dk::mla_rope_kv_scatter::kSpec);
    const uint64_t isa_mla_sm = kernels_.get(dk::mla_softmax_sram::kSpec);
    const uint64_t isa_mla_pv = kernels_.get(dk::mla_pv_accum_sram::kSpec);
    const uint64_t isa_ogq = kernels_.get("direct_o_group_quant_fp8");
    const uint64_t isa_woa_dq = kernels_.get("direct_woa_dq_quant_fp8");

    const uint64_t kv_base = kv_cache_hbm(layer_idx);
    const uint64_t qa_kv_si = lw.qa_kv.s_interleaved.valid() ? lw.qa_kv.s_interleaved.addr : lw.qa_kv.s.addr;
    const uint64_t qb_si = lw.qb.s_interleaved.valid() ? lw.qb.s_interleaved.addr : lw.qb.s.addr;
    const uint64_t woa_si = lw.wo_a.s_interleaved.valid() ? lw.wo_a.s_interleaved.addr : lw.wo_a.s.addr;
    const uint64_t wob_si = lw.wo_b.s_interleaved.valid() ? lw.wo_b.s_interleaved.addr : lw.wo_b.s.addr;

    // ---- A1: direct_hc_pre_rmsnorm_fp8 ----
    const int sob_hc = sobs.alloc();
    {
        std::array<DirectTpcTensor, dk::hc_pre_rmsnorm_fp8::kCount> ts{};
        ts[dk::hc_pre_rmsnorm_fp8::kX] = make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R);
        ts[dk::hc_pre_rmsnorm_fp8::kPre] = make_t2(attn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R);
        ts[dk::hc_pre_rmsnorm_fp8::kWeight] = make_t1(lw.attn_norm.addr, DType::BF16, Dsv41Dims::H);
        ts[dk::hc_pre_rmsnorm_fp8::kNormed] = make_t2(sram_.x_norm, DType::BF16, Dsv41Dims::H, R);
        ts[dk::hc_pre_rmsnorm_fp8::kXq] = make_t2(sram_.x_fp8, DType::F8, Dsv41Dims::H, R);
        ts[dk::hc_pre_rmsnorm_fp8::kSx] = make_t2(sram_.x_scale, DType::F32, 1, R);
        const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps, 1.0f / float(Dsv41Dims::H),
            dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed};
        const auto w = srfs.words();
        sobs.add(sob_hc, add_spec_tpc(*plan, isa_hc_pre, dk::hc_pre_rmsnorm_fp8::kSpec, ts, w,
                                      dk::hc_pre_rmsnorm_fp8::grid(R), -1, 0, sob_hc));
    }

    // ---- A2: wqa_kv MME ([R, 5120] x [1792, 5120]^T -> qa_kv_raw [R, 1792]) ----
    const int sob_qakv = sobs.alloc();
    plan->add_mme(mme_.wqa_kv, sram_.x_fp8, lw.qa_kv.w.addr, sram_.qa_kv_raw, 0,
                  sob_hc, sobs.get(sob_hc), sob_qakv);
    sobs.add(sob_qakv, mme_.wqa_kv.signal_count);

    // ---- A3: dequant qa_kv_raw -> qa_kv_dq [1792, R] ----
    const int sob_qakv_dq = sobs.alloc();
    {
        std::array<DirectTpcTensor, dk::fp8_dq_add_bf16::kCount> ts{};
        ts[dk::fp8_dq_add_bf16::kRaw] = make_t2(sram_.qa_kv_raw, DType::BF16, Dsv41Dims::QA_KV_DIM, R);
        ts[dk::fp8_dq_add_bf16::kSa] = make_t2(sram_.x_scale, DType::F32, 1, R);
        ts[dk::fp8_dq_add_bf16::kSwb] = make_t1(qa_kv_si, DType::F32, Dsv41Dims::QA_KV_DIM);
        ts[dk::fp8_dq_add_bf16::kResidual] = make_t2(sram_.qa_kv_dq, DType::BF16, Dsv41Dims::QA_KV_DIM, R);
        ts[dk::fp8_dq_add_bf16::kOut] = make_t2(sram_.qa_kv_dq, DType::BF16, Dsv41Dims::QA_KV_DIM, R);
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, n_parts_dq};
        const auto w = srfs.words();
        sobs.add(sob_qakv_dq, add_spec_tpc(*plan, isa_dq_add, dk::fp8_dq_add_bf16::kSpec, ts, w,
                                           dk::fp8_dq_add_bf16::grid(R, n_parts_dq),
                                           sob_qakv, sobs.get(sob_qakv), sob_qakv_dq));
    }

    // ---- A4: q_a_norm + FP8 quant on slice [0..1279] of qa_kv_dq (stride[1]=1792) -> qr_fp8 [1280, R] ----
    const int sob_qnorm = sobs.alloc();
    {
        std::array<DirectTpcTensor, dk::rmsnorm_fp8::kCount> ts{};
        ts[dk::rmsnorm_fp8::kX] = make_t2(sram_.qa_kv_dq, DType::BF16, Dsv41Dims::Q_LORA, R, Dsv41Dims::QA_KV_DIM);
        ts[dk::rmsnorm_fp8::kWeight] = make_t1(lw.q_norm.addr, DType::BF16, Dsv41Dims::Q_LORA);
        ts[dk::rmsnorm_fp8::kNormed] = make_t2(sram_.qa_kv_raw, DType::BF16, Dsv41Dims::Q_LORA, R);
        ts[dk::rmsnorm_fp8::kXq] = make_t2(sram_.qr_fp8, DType::F8, Dsv41Dims::Q_LORA, R);
        ts[dk::rmsnorm_fp8::kSx] = make_t2(sram_.qr_s, DType::F32, 1, R);
        const dk::rmsnorm_fp8::Srfs srfs{dk::dsv41::kRmsNormEps, 1.0f / float(Dsv41Dims::Q_LORA),
                                         dk::rmsnorm_fp8::kFlagUsePow2};
        const auto w = srfs.words();
        sobs.add(sob_qnorm, add_spec_tpc(*plan, isa_rmsnorm, dk::rmsnorm_fp8::kSpec, ts, w,
                                         dk::rmsnorm_fp8::grid(R), sob_qakv_dq, sobs.get(sob_qakv_dq), sob_qnorm));
    }

    // ---- A5: wqb MME ([R, 1280] x [8192, 1280]^T -> q_raw [R, 8192]) ----
    const int sob_wqb = sobs.alloc();
    plan->add_mme(mme_.wqb, sram_.qr_fp8, lw.qb.w.addr, sram_.q_raw, 0,
                  sob_qnorm, sobs.get(sob_qnorm), sob_wqb);
    sobs.add(sob_wqb, mme_.wqb.signal_count);

    // ---- A6: dequant q_raw -> q_all [8192, R] ----
    const int sob_qdq = sobs.alloc();
    {
        std::array<DirectTpcTensor, dk::fp8_dq_add_bf16::kCount> ts{};
        ts[dk::fp8_dq_add_bf16::kRaw] = make_t2(sram_.q_raw, DType::BF16, Dsv41Dims::QB_DIM, R);
        ts[dk::fp8_dq_add_bf16::kSa] = make_t2(sram_.qr_s, DType::F32, 1, R);
        ts[dk::fp8_dq_add_bf16::kSwb] = make_t1(qb_si, DType::F32, Dsv41Dims::QB_DIM);
        ts[dk::fp8_dq_add_bf16::kResidual] = make_t2(sram_.q_all, DType::BF16, Dsv41Dims::QB_DIM, R);
        ts[dk::fp8_dq_add_bf16::kOut] = make_t2(sram_.q_all, DType::BF16, Dsv41Dims::QB_DIM, R);
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, n_parts_dq};
        const auto w = srfs.words();
        sobs.add(sob_qdq, add_spec_tpc(*plan, isa_dq_add, dk::fp8_dq_add_bf16::kSpec, ts, w,
                                       dk::fp8_dq_add_bf16::grid(R, n_parts_dq),
                                       sob_wqb, sobs.get(sob_wqb), sob_qdq));
    }

    // ---- A7: Fused Q RoPE (q_all -> q_raw, keeping pre-RoPE qb intact in q_all!) + KV RMSNorm + RoPE + Scatter ----
    const int sob_rope = sobs.alloc();
    {
        const uint64_t kv_slice_addr = sram_.qa_kv_dq + uint64_t(Dsv41Dims::Q_LORA) * 2;
        std::array<DirectTpcTensor, dk::mla_rope_kv_scatter::kCount> ts{};
        ts[dk::mla_rope_kv_scatter::kQIn] = make_t3(sram_.q_all, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R);
        ts[dk::mla_rope_kv_scatter::kQOut] = make_t3(sram_.q_raw, DType::BF16, Dsv41Dims::HEAD_DIM, Dsv41Dims::N_LOCAL_HEADS, R);
        ts[dk::mla_rope_kv_scatter::kKvIn] = make_t2(kv_slice_addr, DType::BF16, Dsv41Dims::KV_DIM, R, Dsv41Dims::QA_KV_DIM);
        ts[dk::mla_rope_kv_scatter::kKvNormW] = make_t1(lw.kv_norm.addr, DType::BF16, Dsv41Dims::KV_DIM);
        ts[dk::mla_rope_kv_scatter::kKvCache] = make_t3(kv_base, DType::BF16, Dsv41Dims::KV_DIM, cfg_.kv_cache_cap, cfg_.kv_batch);
        ts[dk::mla_rope_kv_scatter::kRopePos] = make_t1(rope_pos_hbm_.addr(), DType::I32, R);
        ts[dk::mla_rope_kv_scatter::kKvSlots] = make_t2(kv_slots_hbm_.addr(), DType::I32, 2, R);
        ts[dk::mla_rope_kv_scatter::kCosTab] = make_t2(rope_cos_.addr(), DType::F32, Dsv41Dims::ROPE_DIM / 2, cfg_.max_rope_seq);
        ts[dk::mla_rope_kv_scatter::kSinTab] = make_t2(rope_sin_.addr(), DType::F32, Dsv41Dims::ROPE_DIM / 2, cfg_.max_rope_seq);
        const std::array<int, dk::mla_rope_kv_scatter::kCount> t_tags = {
            -1, -1, -1, -1, Dsv41PatchTags::KV_CACHE_SCATTER,
            Dsv41PatchTags::ROPE_POS_PTR, Dsv41PatchTags::KV_SLOTS_PTR, -1, -1};
        const dk::mla_rope_kv_scatter::Srfs srfs{
            dk::dsv41::kRmsNormEps, 1.0f / float(Dsv41Dims::KV_DIM),
            dk::mla_rope_kv_scatter::kFlagDoQRope | dk::mla_rope_kv_scatter::kFlagDoKvScatter |
                dk::mla_rope_kv_scatter::kFlagCopyQNope};
        const auto w = srfs.words();
        sobs.add(sob_rope, add_spec_tpc(*plan, isa_rope_kv, dk::mla_rope_kv_scatter::kSpec, ts, w,
                                        dk::mla_rope_kv_scatter::grid(R), sob_qdq, sobs.get(sob_qdq), sob_rope, t_tags));
    }

    // ---- A8: DirectMlaCore — Double-Buffered SRAM FlashMLA (S[2]/P[2]/PV[2]/alpha[2]) ----
    int sob_mla_done = sob_rope;
    const uint32_t n_q_tiles = R / q_tile;
    const DType p_dtype = cfg_.p_is_fp8 ? DType::F8 : DType::BF16;

    for (uint32_t qt = 0; qt < n_q_tiles; ++qt) {
        const uint64_t q_tile_addr = sram_.q_raw + uint64_t(qt) * q_rows * Dsv41Dims::HEAD_DIM * 2;
        const uint64_t o_tile_addr = sram_.o_bf16 + uint64_t(qt) * q_rows * Dsv41Dims::HEAD_DIM * 2;
        const uint64_t q_pos_addr = rope_pos_hbm_.addr() + uint64_t(qt) * q_tile * 4;

        const int sob_qk[2] = {sobs.alloc(), sobs.alloc()};
        const int sob_sm[2] = {sobs.alloc(), sobs.alloc()};
        const int sob_pv[2] = {sobs.alloc(), sobs.alloc()};
        const int sob_acc[2] = {sobs.alloc(), sobs.alloc()};

        auto emit_qk = [&](uint32_t t) {
            const uint32_t p = t & 1u;
            const uint64_t k_addr = kv_base + uint64_t(t) * W * Dsv41Dims::KV_DIM * 2;
            const int w_sob = (t < 2) ? sob_mla_done : sob_acc[p];
            const std::array<int, 4> tags = {-1, Dsv41PatchTags::KV_TILE_BASE + int(t), -1, -1};
            plan->add_mme(mme_.mla_qk, q_tile_addr, k_addr, sram_.mla_S[p], 0,
                          w_sob, sobs.get(w_sob), sob_qk[p], tags);
            sobs.add(sob_qk[p], mme_.mla_qk.signal_count);
        };

        auto emit_sm = [&](uint32_t t) {
            const uint32_t p = t & 1u;
            std::array<DirectTpcTensor, dk::mla_softmax_sram::kCount> ts{};
            ts[dk::mla_softmax_sram::kSIn] = make_t2(sram_.mla_S[p], DType::BF16, W, q_rows);
            ts[dk::mla_softmax_sram::kMaskIn] = make_t2(sram_.mla_mask, DType::BF16, W, q_tile);
            ts[dk::mla_softmax_sram::kQPos] = make_t1(q_pos_addr, DType::I32, q_tile);
            ts[dk::mla_softmax_sram::kAttnSink] = make_t1(lw.attn_sink.addr, DType::F32, Dsv41Dims::N_LOCAL_HEADS);
            ts[dk::mla_softmax_sram::kPOut] = make_t2(sram_.mla_P[p], p_dtype, W, q_rows);
            ts[dk::mla_softmax_sram::kMState] = make_t2(sram_.mla_m, DType::F32, 1, q_rows);
            ts[dk::mla_softmax_sram::kLState] = make_t2(sram_.mla_l, DType::F32, 1, q_rows);
            ts[dk::mla_softmax_sram::kAlphaOut] = make_t2(sram_.mla_alpha[p], DType::F32, 1, q_rows);

            uint32_t flags = dk::mla_softmax_sram::kFlagUseSink;
            if (t == 0) flags |= dk::mla_softmax_sram::kFlagIsFirst;
            if (t + 1 == n_tiles) flags |= dk::mla_softmax_sram::kFlagIsLast;
            if (cfg_.p_is_fp8) flags |= dk::mla_softmax_sram::kFlagOutFp8;
            const dk::mla_softmax_sram::Srfs srfs{
                dk::dsv41::kSoftmaxScale, static_cast<int32_t>(t * W), Dsv41Dims::N_LOCAL_HEADS, q_tile, flags};
            const auto w = srfs.words();
            const std::array<int, 5> s_tags = {-1, Dsv41PatchTags::SM_COL_START_BASE + int(t), -1, -1,
                                               Dsv41PatchTags::SM_FLAGS_BASE + int(t)};
            sobs.add(sob_sm[p], add_spec_tpc(*plan, isa_mla_sm, dk::mla_softmax_sram::kSpec, ts, w,
                                             dk::mla_softmax_sram::grid(q_rows),
                                             sob_qk[p], sobs.get(sob_qk[p]), sob_sm[p], {}, s_tags));
        };

        auto emit_pv = [&](uint32_t t) {
            const uint32_t p = t & 1u;
            const uint64_t v_addr = kv_base + uint64_t(t) * W * Dsv41Dims::KV_DIM * 2;
            const std::array<int, 4> tags = {-1, Dsv41PatchTags::KV_TILE_BASE + int(t), -1, -1};
            plan->add_mme(mme_.mla_pv, sram_.mla_P[p], v_addr, sram_.mla_PV[p], 0,
                          sob_sm[p], sobs.get(sob_sm[p]), sob_pv[p], tags);
            sobs.add(sob_pv[p], mme_.mla_pv.signal_count);
        };

        auto emit_acc = [&](uint32_t t) {
            const uint32_t p = t & 1u;
            std::array<DirectTpcTensor, dk::mla_pv_accum_sram::kCount> ts{};
            ts[dk::mla_pv_accum_sram::kPvIn] = make_t2(sram_.mla_PV[p], DType::F32, Dsv41Dims::HEAD_DIM, q_rows);
            ts[dk::mla_pv_accum_sram::kOAcc] = make_t2(sram_.mla_O_acc, DType::F32, Dsv41Dims::HEAD_DIM, q_rows);
            ts[dk::mla_pv_accum_sram::kAlphaIn] = make_t2(sram_.mla_alpha[p], DType::F32, 1, q_rows);
            ts[dk::mla_pv_accum_sram::kLIn] = make_t2(sram_.mla_l, DType::F32, 1, q_rows);
            ts[dk::mla_pv_accum_sram::kOutBf16] = make_t2(o_tile_addr, DType::BF16, Dsv41Dims::HEAD_DIM, q_rows);
            ts[dk::mla_pv_accum_sram::kOutFp8] = make_t2(sram_.o_g_fp8[0], DType::F8, Dsv41Dims::HEAD_DIM, q_rows);
            ts[dk::mla_pv_accum_sram::kOutScale] = make_t2(sram_.o_g_s[0], DType::F32, 1, q_rows);
            ts[dk::mla_pv_accum_sram::kQPos] = make_t1(q_pos_addr, DType::I32, q_tile);
            ts[dk::mla_pv_accum_sram::kCosTab] = make_t2(rope_cos_.addr(), DType::F32, Dsv41Dims::ROPE_DIM / 2, cfg_.max_rope_seq);
            ts[dk::mla_pv_accum_sram::kSinTab] = make_t2(rope_sin_.addr(), DType::F32, Dsv41Dims::ROPE_DIM / 2, cfg_.max_rope_seq);

            uint32_t flags = 0u;
            if (t == 0) flags |= dk::mla_pv_accum_sram::kFlagIsFirst;
            if (t + 1 == n_tiles) {
                flags |= dk::mla_pv_accum_sram::kFlagIsLast | dk::mla_pv_accum_sram::kFlagDoInvRope;
            }
            const dk::mla_pv_accum_sram::Srfs srfs{Dsv41Dims::N_LOCAL_HEADS, q_tile, flags};
            const auto w = srfs.words();
            sobs.add(sob_acc[p], add_spec_tpc(*plan, isa_mla_pv, dk::mla_pv_accum_sram::kSpec, ts, w,
                                              dk::mla_pv_accum_sram::grid(q_rows),
                                              sob_pv[p], sobs.get(sob_pv[p]), sob_acc[p]));
        };

        if (n_tiles == 1) {
            emit_qk(0);
            emit_sm(0);
            emit_pv(0);
            emit_acc(0);
            sob_mla_done = sob_acc[0];
        } else {
            emit_qk(0);
            emit_sm(0);
            emit_qk(1);
            emit_pv(0);
            for (uint32_t t = 1; t < n_tiles; ++t) {
                emit_sm(t);
                emit_acc(t - 1);
                if (t + 1 < n_tiles) emit_qk(t + 1);
                emit_pv(t);
            }
            emit_acc(n_tiles - 1);
            sob_mla_done = sob_acc[(n_tiles - 1) & 1u];
        }
    }

    // ---- A9: Split O BF16 [4096, 2, R] -> Two Group FP8 inputs ----
    const int sob_ogq = sobs.alloc();
    {
        const DirectTpcTensor ts[5] = {
            make_t3(sram_.o_bf16, DType::BF16, Dsv41Dims::O_GROUP_IN, Dsv41Dims::O_LOCAL_GROUPS, R),
            make_t2(sram_.o_g_fp8[0], DType::F8, Dsv41Dims::O_GROUP_IN, R),
            make_t2(sram_.o_g_s[0], DType::F32, 1, R),
            make_t2(sram_.o_g_fp8[1], DType::F8, Dsv41Dims::O_GROUP_IN, R),
            make_t2(sram_.o_g_s[1], DType::F32, 1, R),
        };
        const uint32_t srfs[1] = {1u /*use_pow2*/};
        plan->add_tpc(isa_ogq, ts, srfs, 2 * R, 24, sob_mla_done, sobs.get(sob_mla_done), sob_ogq, 0xf, {}, {}, 0);
        sobs.add(sob_ogq, active_tpc_count(2 * R));
    }

    // ---- A10: wo_a via add_mme_pair (DCORE0_MME_0 = group 0, DCORE2_MME_0 = group 1 simultaneously!) ----
    const int sob_woa = sobs.alloc();
    plan->add_mme_pair(mme_.woa_1g,
                       sram_.o_g_fp8[0], lw.wo_a.group_w_addr(0), sram_.woa_raw[0],
                       sram_.o_g_fp8[1], lw.wo_a.group_w_addr(1), sram_.woa_raw[1],
                       sob_ogq, sobs.get(sob_ogq), sob_woa);
    sobs.add(sob_woa, mme_pair_signals(mme_.woa_1g));

    // ---- A11: Fused dequant(wo_a g0 & g1) + concat [2048, R] + FP8 quant ----
    const int sob_wob_q = sobs.alloc();
    {
        const DirectTpcTensor ts[7] = {
            make_t2(sram_.woa_raw[0], DType::BF16, Dsv41Dims::O_LORA, R),
            make_t2(sram_.woa_raw[1], DType::BF16, Dsv41Dims::O_LORA, R),
            make_t2(sram_.o_g_s[0], DType::F32, 1, R),
            make_t2(sram_.o_g_s[1], DType::F32, 1, R),
            make_t1(woa_si, DType::F32, Dsv41Dims::WOB_IN),
            make_t2(sram_.wob_fp8, DType::F8, Dsv41Dims::WOB_IN, R),
            make_t2(sram_.wob_s, DType::F32, 1, R),
        };
        const uint32_t srfs[1] = {1u /*use_pow2*/};
        plan->add_tpc(isa_woa_dq, ts, srfs, R, 24, sob_woa, sobs.get(sob_woa), sob_wob_q, 0xf, {}, {}, 0);
        sobs.add(sob_wob_q, active_tpc_count(R));
    }

    // ---- A12: wo_b MME ([R, 2048] x [5120, 2048]^T -> attn_raw [R, 5120]) ----
    const int sob_wob = sobs.alloc();
    plan->add_mme(mme_.wob, sram_.wob_fp8, lw.wo_b.w.addr, sram_.attn_raw, 0,
                  sob_wob_q, sobs.get(sob_wob_q), sob_wob);
    sobs.add(sob_wob, mme_.wob.signal_count);

    // ---- A13: dequant wo_b -> HBM comm_attn_send_ ready for DirectHcclBridge::all_reduce_bf16 ----
    {
        std::array<DirectTpcTensor, dk::fp8_dq_add_bf16::kCount> ts{};
        ts[dk::fp8_dq_add_bf16::kRaw] = make_t2(sram_.attn_raw, DType::BF16, Dsv41Dims::H, R);
        ts[dk::fp8_dq_add_bf16::kSa] = make_t2(sram_.wob_s, DType::F32, 1, R);
        ts[dk::fp8_dq_add_bf16::kSwb] = make_t1(wob_si, DType::F32, Dsv41Dims::H);
        ts[dk::fp8_dq_add_bf16::kResidual] = make_t2(comm_attn_send_.addr(), DType::BF16, Dsv41Dims::H, R);
        ts[dk::fp8_dq_add_bf16::kOut] = make_t2(comm_attn_send_.addr(), DType::BF16, Dsv41Dims::H, R);
        const std::array<int, dk::fp8_dq_add_bf16::kCount> t_tags = {-1, -1, -1, -1, Dsv41PatchTags::ATTN_OUT_HBM};
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, n_parts_dq};
        const auto w = srfs.words();
        (void)add_spec_tpc(*plan, isa_dq_add, dk::fp8_dq_add_bf16::kSpec, ts, w,
                           dk::fp8_dq_add_bf16::grid(R, n_parts_dq), sob_wob, sobs.get(sob_wob), -1, t_tags);
    }

    plan->prepare();
    return plan;
}

// ----------------------------------------------------------------------------- PlanFfnDecode Builder

std::unique_ptr<DirectPlan> Dsv41DecodeEngine::build_plan_ffn_decode(uint32_t /*layer_idx*/,
                                                                     const LayerWeights& lw,
                                                                     bool enable_shared,
                                                                     bool enable_routed,
                                                                     bool include_hc_post) {
    auto plan = std::make_unique<DirectPlan>(rt_);
    SobBook sobs;
    const uint32_t R = cfg_.R;
    const uint32_t S = sram_.S_slots;
    const uint32_t n_parts = (R <= 6) ? 4u : ((R <= 12) ? 2u : 1u);
    const bool use_hot = enable_routed && cfg_.use_hot_tp4 && lw.has_hot_fp4() && R <= 48;

    const uint64_t isa_hc_post = kernels_.get(dk::hc_post_res::kSpec);
    const uint64_t isa_hc_pre = kernels_.get(dk::hc_pre_rmsnorm_fp8::kSpec);
    const uint64_t isa_se_sw = kernels_.get(dk::swiglu_dq_fp8::kSpec);
    const uint64_t isa_dq_add = kernels_.get(dk::fp8_dq_add_bf16::kSpec);
    const uint64_t isa_route = enable_routed ? (use_hot ? kernels_.get("direct_moe_route_hot_plan")
                                                        : kernels_.get(dk::moe_route_topk::kSpec))
                                             : 0;
    const uint64_t isa_rg = enable_routed ? kernels_.get(dk::fp4_rgemv::kSpec) : 0;
    const uint64_t isa_fp4_sw = enable_routed ? kernels_.get(dk::fp4_swiglu_quant::kSpec) : 0;
    const uint64_t isa_combine = enable_routed ? kernels_.get(dk::moe_combine_sram::kSpec) : 0;

    const uint64_t w2_si = lw.w2.s_interleaved.valid() ? lw.w2.s_interleaved.addr : lw.w2.s.addr;

    // ---- B0: direct_hc_post_res(attn) updating SRAM-resident x_res in-place ----
    int sob_prev = -1;
    if (include_hc_post) {
        const int sob_hp = sobs.alloc();
        std::array<DirectTpcTensor, dk::hc_post_res::kCount> ts{};
        ts[dk::hc_post_res::kYIn] = make_t2(comm_attn_recv_.addr(), DType::BF16, Dsv41Dims::H, R);
        ts[dk::hc_post_res::kSa] = make_t2(sram_.x_scale, DType::F32, 1, R);
        ts[dk::hc_post_res::kSwb] = make_t1(w2_si, DType::F32, Dsv41Dims::H);
        ts[dk::hc_post_res::kResidual] = make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R);
        ts[dk::hc_post_res::kPost] = make_t2(attn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R);
        ts[dk::hc_post_res::kComb] = make_t3(attn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R);
        ts[dk::hc_post_res::kXNext] = make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R);
        const std::array<int, dk::hc_post_res::kCount> t_tags = {Dsv41PatchTags::ATTN_IN_HBM, -1, -1, -1, -1, -1, -1};
        const dk::hc_post_res::Srfs srfs{0u, n_parts};
        const auto w = srfs.words();
        sobs.add(sob_hp, add_spec_tpc(*plan, isa_hc_post, dk::hc_post_res::kSpec, ts, w,
                                      dk::hc_post_res::grid(R, n_parts), -1, 0, sob_hp, t_tags));
        sob_prev = sob_hp;
    }

    // ---- B1: direct_hc_pre_rmsnorm_fp8 (emits BOTH x_norm BF16 for router AND x_fp8/x_scale for FFN!) ----
    const int sob_norm = sobs.alloc();
    {
        std::array<DirectTpcTensor, dk::hc_pre_rmsnorm_fp8::kCount> ts{};
        ts[dk::hc_pre_rmsnorm_fp8::kX] = make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R);
        ts[dk::hc_pre_rmsnorm_fp8::kPre] = make_t2(ffn_hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R);
        ts[dk::hc_pre_rmsnorm_fp8::kWeight] = make_t1(lw.ffn_norm.addr, DType::BF16, Dsv41Dims::H);
        ts[dk::hc_pre_rmsnorm_fp8::kNormed] = make_t2(sram_.x_norm, DType::BF16, Dsv41Dims::H, R);
        ts[dk::hc_pre_rmsnorm_fp8::kXq] = make_t2(sram_.x_fp8, DType::F8, Dsv41Dims::H, R);
        ts[dk::hc_pre_rmsnorm_fp8::kSx] = make_t2(sram_.x_scale, DType::F32, 1, R);
        const dk::hc_pre_rmsnorm_fp8::Srfs srfs{
            dk::dsv41::kRmsNormEps, 1.0f / float(Dsv41Dims::H),
            dk::hc_pre_rmsnorm_fp8::kFlagUsePow2 | dk::hc_pre_rmsnorm_fp8::kFlagWriteNormed};
        const auto w = srfs.words();
        sobs.add(sob_norm, add_spec_tpc(*plan, isa_hc_pre, dk::hc_pre_rmsnorm_fp8::kSpec, ts, w,
                                        dk::hc_pre_rmsnorm_fp8::grid(R),
                                        sob_prev, sobs.get(sob_prev), sob_norm));
    }

    int sob_fork = sob_norm;
    if (enable_routed) {
        // ---- B2: Router MME ([R, 5120] BF16 x [384, 5120]^T -> router_logits [R, 384] F32) ----
        const int sob_router = sobs.alloc();
        plan->add_mme(mme_.router, sram_.x_norm, lw.gate_weight.addr, sram_.router_logits, 0,
                      sob_norm, sobs.get(sob_norm), sob_router);
        sobs.add(sob_router, mme_.router.signal_count);

        // ---- B3: DSv4.1-Flash sqrtsoftplus + bias + TopK=6 + EP4(/Hot-TP4) Plan Builder in SRAM ----
        const int sob_route = sobs.alloc();
        if (!use_hot) {
            std::array<DirectTpcTensor, dk::moe_route_topk::kCount> ts{};
            ts[dk::moe_route_topk::kLogits] = make_t2(sram_.router_logits, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS, R);
            ts[dk::moe_route_topk::kBias] = make_t1(lw.gate_bias.addr, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS);
            ts[dk::moe_route_topk::kTopkIdx] = make_t2(sram_.topk_idx, DType::I32, Dsv41Dims::TOPK, R);
            ts[dk::moe_route_topk::kTopkW] = make_t2(sram_.topk_w, DType::F32, Dsv41Dims::TOPK, R);
            ts[dk::moe_route_topk::kPlan1] = make_t1(sram_.plan1, DType::I32, 1 + 2 * S);
            ts[dk::moe_route_topk::kPlan2] = make_t1(sram_.plan2, DType::I32, 1 + 2 * S);
            ts[dk::moe_route_topk::kSlotW] = make_t1(sram_.slot_w, DType::F32, S);

            if (R <= 8) {
                // Mode 1: Single-TPC fused TopK + Plan in ONE launch for tiny C1 decode (R=6)!
                dk::moe_route_topk::Srfs srfs{};
                srfs.e_start = static_cast<uint32_t>(lw.fp4.start_idx);
                srfs.e_local = lw.fp4.n_experts;
                srfs.flags = dk::moe_route_topk::kFlagNormTopkProb | dk::moe_route_topk::kFlagFusedBuildPlan;
                const auto w = srfs.words();
                sobs.add(sob_route, add_spec_tpc(*plan, isa_route, dk::moe_route_topk::kSpec, ts, w,
                                                 dk::moe_route_topk::grid_single_tpc_plan(),
                                                 sob_router, sobs.get(sob_router), sob_route));
            } else {
                // Mode 0 (24-TPC parallel TopK) -> Mode 2 (1-TPC counting-sort plan) for R >= 48!
                const int sob_topk = sobs.alloc();
                dk::moe_route_topk::Srfs srfs0{};
                srfs0.e_start = static_cast<uint32_t>(lw.fp4.start_idx);
                srfs0.e_local = lw.fp4.n_experts;
                srfs0.flags = dk::moe_route_topk::kFlagNormTopkProb;
                const auto w0 = srfs0.words();
                sobs.add(sob_topk, add_spec_tpc(*plan, isa_route, dk::moe_route_topk::kSpec, ts, w0,
                                                dk::moe_route_topk::grid_parallel_topk(R),
                                                sob_router, sobs.get(sob_router), sob_topk));

                dk::moe_route_topk::Srfs srfs2 = srfs0;
                srfs2.flags = dk::moe_route_topk::kFlagNormTopkProb | dk::moe_route_topk::kFlagPlanOnly;
                const auto w2 = srfs2.words();
                sobs.add(sob_route, add_spec_tpc(*plan, isa_route, dk::moe_route_topk::kSpec, ts, w2,
                                                 dk::moe_route_topk::grid_single_tpc_plan(),
                                                 sob_topk, sobs.get(sob_topk), sob_route));
            }
        } else {
            // Hot-Expert TP4 split planner (partitions Top-6 into disjoint EP4 cold plan + Hot-TP4 hot plan!)
            const DirectTpcTensor rt_ts[11] = {
                make_t2(sram_.router_logits, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS, R),
                make_t1(lw.gate_bias.addr, DType::F32, Dsv41Dims::N_ROUTED_EXPERTS),
                make_t2(sram_.topk_idx, DType::I32, Dsv41Dims::TOPK, R),
                make_t2(sram_.topk_w, DType::F32, Dsv41Dims::TOPK, R),
                make_t1(lw.hot_fp4.map.addr, DType::I32, Dsv41Dims::N_ROUTED_EXPERTS),
                make_t1(sram_.plan1, DType::I32, 1 + 2 * S),
                make_t1(sram_.plan2, DType::I32, 1 + 2 * S),
                make_t1(sram_.slot_w, DType::F32, S),
                make_t1(sram_.hot_plan1, DType::I32, 1 + 2 * S),
                make_t1(sram_.hot_plan2, DType::I32, 1 + 2 * S),
                make_t1(sram_.hot_slot_w, DType::F32, S),
            };
            const int sob_topk = sobs.alloc();
            const uint32_t srfs0[6] = {
                dk::f32_bits(1.0f), dk::f32_bits(1.5f),
                uint32_t(lw.fp4.start_idx), lw.fp4.n_experts, lw.hot_fp4.n_experts, 2u /*stage=0, use_hot=1*/};
            plan->add_tpc(isa_route, rt_ts, srfs0, R, 24, sob_router, sobs.get(sob_router), sob_topk, 0xf, {}, {}, 0);
            sobs.add(sob_topk, active_tpc_count(R));

            const uint32_t srfs1[6] = {
                dk::f32_bits(1.0f), dk::f32_bits(1.5f),
                uint32_t(lw.fp4.start_idx), lw.fp4.n_experts, lw.hot_fp4.n_experts, 3u /*stage=1, use_hot=1*/};
            plan->add_tpc_grid(isa_route, rt_ts, srfs1, {1, 1, 1, 1, 1}, 0, 1,
                               sob_topk, sobs.get(sob_topk), sob_route, 0xf, {}, 0, {}, 0);
            sobs.add(sob_route, 1);
        }
        sob_fork = sob_route;
    }

    // ---- B4: TRUE HARDWARE OVERLAP IN ONE DirectPlan! ----
    //   MME track (DCORE0 + DCORE2 MME): shared_w13 -> (TPC direct_swiglu_dq_fp8) -> shared_w2
    //   24-TPC track (concurrent!):      direct_fp4_rgemv(w13, small_vlm=1) -> direct_fp4_swiglu_quant ->
    //                                    direct_fp4_rgemv(w2, small_vlm=1) [+ optional Hot-TP4 slices]
    const int sob_se13 = enable_shared ? sobs.alloc() : -1;
    const int sob_se_sw = enable_shared ? sobs.alloc() : -1;
    const int sob_join = sobs.alloc();

    if (enable_shared) {
        plan->add_mme(mme_.shared_w13, sram_.x_fp8, lw.w13.w.addr, sram_.se_gu_raw, 0,
                      sob_fork, sobs.get(sob_fork), sob_se13);
        sobs.add(sob_se13, mme_.shared_w13.signal_count);
    }

    int sob_rg13 = -1;
    if (enable_routed) {
        // 24-TPC direct_fp4_rgemv(w13, small_vlm=1!) launches AT THE EXACT SAME CYCLE as shared_w13 MME!
        const uint32_t npts13 = (2 * lw.fp4.inter_dim) >> 5;
        sob_rg13 = sobs.alloc();
        std::array<DirectTpcTensor, dk::fp4_rgemv::kCount> ts13{};
        ts13[dk::fp4_rgemv::kPacked] = make_t3(lw.fp4.pk13.addr, DType::U8, lw.fp4.hidden_dim / 2,
                                               2 * lw.fp4.inter_dim, lw.fp4.n_experts);
        ts13[dk::fp4_rgemv::kStream] = make_t4(lw.fp4.st13.addr, DType::U8, lw.fp4.s13_width,
                                               lw.fp4.s13_splits, npts13, lw.fp4.n_experts);
        ts13[dk::fp4_rgemv::kRs] = make_t2(lw.fp4.rs13.addr, DType::F32, 2 * lw.fp4.inter_dim, lw.fp4.n_experts);
        ts13[dk::fp4_rgemv::kLut] = make_t1(fp4_lut_hbm_.addr(), DType::I32, 256);
        ts13[dk::fp4_rgemv::kX] = make_t2(sram_.x_fp8, DType::F8, lw.fp4.hidden_dim, R);
        ts13[dk::fp4_rgemv::kPlan] = make_t1(sram_.plan1, DType::I32, 1 + 2 * S);
        ts13[dk::fp4_rgemv::kExpertTable] = make_t1(dummy_hot_map_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS);
        ts13[dk::fp4_rgemv::kY] = make_t2(sram_.rg_y13, DType::F32, 2 * lw.fp4.inter_dim, S);
        const dk::fp4_rgemv::Srfs srfs13{lw.fp4.hidden_dim, 2 * lw.fp4.inter_dim, 0u};
        const auto w13 = srfs13.words();
        sobs.add(sob_rg13, add_spec_tpc(*plan, isa_rg, dk::fp4_rgemv::kSpec, ts13, w13,
                                        dk::fp4_rgemv::grid(2 * lw.fp4.inter_dim),
                                        sob_fork, sobs.get(sob_fork), sob_rg13));
    }

    if (enable_shared) {
        // Shared Expert SwiGLU (I=576 -> linear w13.s, flags = use_pow2=1 | sw13_interleaved=0!)
        std::array<DirectTpcTensor, dk::swiglu_dq_fp8::kCount> ts_sw{};
        ts_sw[dk::swiglu_dq_fp8::kGu] = make_t2(sram_.se_gu_raw, DType::BF16, Dsv41Dims::SHARED_2I, R);
        ts_sw[dk::swiglu_dq_fp8::kSx] = make_t2(sram_.x_scale, DType::F32, 1, R);
        ts_sw[dk::swiglu_dq_fp8::kSw13] = make_t1(lw.w13.s.addr, DType::F32, Dsv41Dims::SHARED_2I);
        ts_sw[dk::swiglu_dq_fp8::kHq] = make_t2(sram_.se_hq, DType::F8, Dsv41Dims::SHARED_I, R);
        ts_sw[dk::swiglu_dq_fp8::kHs] = make_t2(sram_.se_hs, DType::F32, 1, R);
        const dk::swiglu_dq_fp8::Srfs srfs_sw{dk::dsv41::kSwigluLimit, dk::swiglu_dq_fp8::kFlagUsePow2};
        const auto w_sw = srfs_sw.words();
        sobs.add(sob_se_sw, add_spec_tpc(*plan, isa_se_sw, dk::swiglu_dq_fp8::kSpec, ts_sw, w_sw,
                                         dk::swiglu_dq_fp8::grid(R), sob_se13, sobs.get(sob_se13), sob_se_sw));

        // shared_w2 MME launches immediately on sob_se_sw -> overlaps 100% with direct_fp4_swiglu_quant + w2 rgemv!
        plan->add_mme(mme_.shared_w2, sram_.se_hq, lw.w2.w.addr, sram_.se_out_raw, 0,
                      sob_se_sw, sobs.get(sob_se_sw), sob_join);
        sobs.add(sob_join, mme_.shared_w2.signal_count);
    }

    if (enable_routed) {
        // 24-TPC direct_fp4_swiglu_quant -> strictly waits for ALL 24 TPCs of rgemv(w13), overlaps with shared_w2 MME!
        const int sob_rg_sw = sobs.alloc();
        {
            std::array<DirectTpcTensor, dk::fp4_swiglu_quant::kCount> ts{};
            ts[dk::fp4_swiglu_quant::kG] = make_t2(sram_.rg_y13, DType::F32, 2 * lw.fp4.inter_dim, S);
            ts[dk::fp4_swiglu_quant::kXScale] = make_t2(sram_.x_scale, DType::F32, 1, R);
            ts[dk::fp4_swiglu_quant::kRs13] = make_t2(lw.fp4.rs13.addr, DType::F32, 2 * lw.fp4.inter_dim, lw.fp4.n_experts);
            ts[dk::fp4_swiglu_quant::kPlan1] = make_t1(sram_.plan1, DType::I32, 1 + 2 * S);
            ts[dk::fp4_swiglu_quant::kExpertTable] = make_t1(dummy_hot_map_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS);
            ts[dk::fp4_swiglu_quant::kHq] = make_t2(sram_.rg_hq, DType::F8, lw.fp4.inter_dim, S);
            ts[dk::fp4_swiglu_quant::kHs] = make_t2(sram_.rg_hs, DType::F32, 1, S);
            const dk::fp4_swiglu_quant::Srfs srfs{dk::dsv41::kSwigluLimit, 0u};
            const auto w = srfs.words();
            sobs.add(sob_rg_sw, add_spec_tpc(*plan, isa_fp4_sw, dk::fp4_swiglu_quant::kSpec, ts, w,
                                             dk::fp4_swiglu_quant::grid(S),
                                             sob_rg13, sobs.get(sob_rg13), sob_rg_sw));
        }

        // 24-TPC direct_fp4_rgemv(w2, small_vlm=1!) -> writes rg_y2 (reusing rg_y13!) -> signals sob_join!
        const uint32_t npts2 = lw.fp4.hidden_dim >> 5;
        const int sig_rg2 = use_hot ? sobs.alloc() : sob_join;
        {
            std::array<DirectTpcTensor, dk::fp4_rgemv::kCount> ts2{};
            ts2[dk::fp4_rgemv::kPacked] = make_t3(lw.fp4.pk2.addr, DType::U8, lw.fp4.inter_dim / 2,
                                                  lw.fp4.hidden_dim, lw.fp4.n_experts);
            ts2[dk::fp4_rgemv::kStream] = make_t4(lw.fp4.st2.addr, DType::U8, lw.fp4.s2_width,
                                                  lw.fp4.s2_splits, npts2, lw.fp4.n_experts);
            ts2[dk::fp4_rgemv::kRs] = make_t2(lw.fp4.rs2.addr, DType::F32, lw.fp4.hidden_dim, lw.fp4.n_experts);
            ts2[dk::fp4_rgemv::kLut] = make_t1(fp4_lut_hbm_.addr(), DType::I32, 256);
            ts2[dk::fp4_rgemv::kX] = make_t2(sram_.rg_hq, DType::F8, lw.fp4.inter_dim, S);
            ts2[dk::fp4_rgemv::kPlan] = make_t1(sram_.plan2, DType::I32, 1 + 2 * S);
            ts2[dk::fp4_rgemv::kExpertTable] = make_t1(dummy_hot_map_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS);
            ts2[dk::fp4_rgemv::kY] = make_t2(sram_.rg_y2, DType::F32, lw.fp4.hidden_dim, S);
            const dk::fp4_rgemv::Srfs srfs2{lw.fp4.inter_dim, lw.fp4.hidden_dim, 0u};
            const auto w2 = srfs2.words();
            sobs.add(sig_rg2, add_spec_tpc(*plan, isa_rg, dk::fp4_rgemv::kSpec, ts2, w2,
                                           dk::fp4_rgemv::grid(lw.fp4.hidden_dim),
                                           sob_rg_sw, sobs.get(sob_rg_sw), sig_rg2));
        }

        // Optional Top-32 Hot-Expert TP4 slices (uses the exact same direct_fp4_rgemv + direct_fp4_swiglu_quant!)
        if (use_hot) {
            const auto& hf = lw.hot_fp4;
            const uint32_t h_npts13 = (2 * hf.inter_dim) >> 5;
            const int sob_h13 = sobs.alloc();
            {
                std::array<DirectTpcTensor, dk::fp4_rgemv::kCount> ts{};
                ts[dk::fp4_rgemv::kPacked] = make_t3(hf.pk13.addr, DType::U8, hf.hidden_dim / 2,
                                                     2 * hf.inter_dim, hf.n_experts);
                ts[dk::fp4_rgemv::kStream] = make_t4(hf.st13.addr, DType::U8, hf.s13_width,
                                                     hf.s13_splits, h_npts13, hf.n_experts);
                ts[dk::fp4_rgemv::kRs] = make_t2(hf.rs13.addr, DType::F32, 2 * hf.inter_dim, hf.n_experts);
                ts[dk::fp4_rgemv::kLut] = make_t1(fp4_lut_hbm_.addr(), DType::I32, 256);
                ts[dk::fp4_rgemv::kX] = make_t2(sram_.x_fp8, DType::F8, hf.hidden_dim, R);
                ts[dk::fp4_rgemv::kPlan] = make_t1(sram_.hot_plan1, DType::I32, 1 + 2 * S);
                ts[dk::fp4_rgemv::kExpertTable] = make_t1(dummy_hot_map_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS);
                ts[dk::fp4_rgemv::kY] = make_t2(sram_.hot_y13, DType::F32, 2 * hf.inter_dim, S);
                const dk::fp4_rgemv::Srfs srfs{hf.hidden_dim, 2 * hf.inter_dim, 0u};
                const auto w = srfs.words();
                sobs.add(sob_h13, add_spec_tpc(*plan, isa_rg, dk::fp4_rgemv::kSpec, ts, w,
                                               dk::fp4_rgemv::grid(2 * hf.inter_dim),
                                               sig_rg2, sobs.get(sig_rg2), sob_h13));
            }
            const int sob_hsw = sobs.alloc();
            {
                std::array<DirectTpcTensor, dk::fp4_swiglu_quant::kCount> ts{};
                ts[dk::fp4_swiglu_quant::kG] = make_t2(sram_.hot_y13, DType::F32, 2 * hf.inter_dim, S);
                ts[dk::fp4_swiglu_quant::kXScale] = make_t2(sram_.x_scale, DType::F32, 1, R);
                ts[dk::fp4_swiglu_quant::kRs13] = make_t2(hf.rs13.addr, DType::F32, 2 * hf.inter_dim, hf.n_experts);
                ts[dk::fp4_swiglu_quant::kPlan1] = make_t1(sram_.hot_plan1, DType::I32, 1 + 2 * S);
                ts[dk::fp4_swiglu_quant::kExpertTable] = make_t1(dummy_hot_map_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS);
                ts[dk::fp4_swiglu_quant::kHq] = make_t2(sram_.hot_hq, DType::F8, hf.inter_dim, S);
                ts[dk::fp4_swiglu_quant::kHs] = make_t2(sram_.hot_hs, DType::F32, 1, S);
                const dk::fp4_swiglu_quant::Srfs srfs{dk::dsv41::kSwigluLimit, 0u};
                const auto w = srfs.words();
                sobs.add(sob_hsw, add_spec_tpc(*plan, isa_fp4_sw, dk::fp4_swiglu_quant::kSpec, ts, w,
                                               dk::fp4_swiglu_quant::grid(S), sob_h13, sobs.get(sob_h13), sob_hsw));
            }
            {
                std::array<DirectTpcTensor, dk::fp4_rgemv::kCount> ts{};
                ts[dk::fp4_rgemv::kPacked] = make_t3(hf.pk2.addr, DType::U8, hf.inter_dim / 2,
                                                     hf.hidden_dim, hf.n_experts);
                ts[dk::fp4_rgemv::kStream] = make_t4(hf.st2.addr, DType::U8, hf.s2_width,
                                                     hf.s2_splits, npts2, hf.n_experts);
                ts[dk::fp4_rgemv::kRs] = make_t2(hf.rs2.addr, DType::F32, hf.hidden_dim, hf.n_experts);
                ts[dk::fp4_rgemv::kLut] = make_t1(fp4_lut_hbm_.addr(), DType::I32, 256);
                ts[dk::fp4_rgemv::kX] = make_t2(sram_.hot_hq, DType::F8, hf.inter_dim, S);
                ts[dk::fp4_rgemv::kPlan] = make_t1(sram_.hot_plan2, DType::I32, 1 + 2 * S);
                ts[dk::fp4_rgemv::kExpertTable] = make_t1(dummy_hot_map_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS);
                ts[dk::fp4_rgemv::kY] = make_t2(sram_.hot_y2, DType::F32, hf.hidden_dim, S);
                const dk::fp4_rgemv::Srfs srfs{hf.inter_dim, hf.hidden_dim, 0u};
                const auto w = srfs.words();
                sobs.add(sob_join, add_spec_tpc(*plan, isa_rg, dk::fp4_rgemv::kSpec, ts, w,
                                                dk::fp4_rgemv::grid(hf.hidden_dim),
                                                sob_hsw, sobs.get(sob_hsw), sob_join));
            }
        }
    }

    // ---- B5: POST-JOIN FUSED direct_moe_combine_sram (routed combine + shared w2 dq + shared add in ONE launch!) ----
    if (enable_routed) {
        const int sig_cb = use_hot ? sobs.alloc() : -1;
        {
            std::array<DirectTpcTensor, dk::moe_combine_sram::kCount> ts{};
            ts[dk::moe_combine_sram::kO] = make_t2(sram_.rg_y2, DType::F32, Dsv41Dims::H, S);
            ts[dk::moe_combine_sram::kHs] = make_t2(sram_.rg_hs, DType::F32, 1, S);
            ts[dk::moe_combine_sram::kRs2] = make_t2(lw.fp4.rs2.addr, DType::F32, Dsv41Dims::H, lw.fp4.n_experts);
            ts[dk::moe_combine_sram::kPlan1] = make_t1(sram_.plan1, DType::I32, 1 + 2 * S);
            ts[dk::moe_combine_sram::kSlotW] = make_t1(sram_.slot_w, DType::F32, S);
            ts[dk::moe_combine_sram::kExpertTable] = make_t1(dummy_hot_map_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS);
            ts[dk::moe_combine_sram::kSeIn] = make_t2(sram_.se_out_raw, DType::BF16, Dsv41Dims::H, R);
            ts[dk::moe_combine_sram::kSeSa] = make_t2(sram_.se_hs, DType::F32, 1, R);
            ts[dk::moe_combine_sram::kSeSw2] = make_t1(w2_si, DType::F32, Dsv41Dims::H);
            ts[dk::moe_combine_sram::kOut] = make_t2(comm_ffn_send_.addr(), DType::BF16, Dsv41Dims::H, R);
            const std::array<int, dk::moe_combine_sram::kCount> t_tags = {
                -1, -1, -1, -1, -1, -1, -1, -1, -1, Dsv41PatchTags::FFN_OUT_HBM};
            const uint32_t cb_flags =
                enable_shared ? (dk::moe_combine_sram::kFlagAddSharedExpert | dk::moe_combine_sram::kFlagFoldSeDq) : 0u;
            const dk::moe_combine_sram::Srfs srfs{cb_flags};
            const auto w = srfs.words();
            sobs.add(sig_cb, add_spec_tpc(*plan, isa_combine, dk::moe_combine_sram::kSpec, ts, w,
                                          dk::moe_combine_sram::grid(Dsv41Dims::H),
                                          sob_join, sobs.get(sob_join), sig_cb, t_tags));
        }
        if (use_hot) {
            // In-place accumulate Hot-Expert TP4 partial output onto comm_ffn_send_ via kFlagAccumulateOut!
            std::array<DirectTpcTensor, dk::moe_combine_sram::kCount> ts{};
            ts[dk::moe_combine_sram::kO] = make_t2(sram_.hot_y2, DType::F32, Dsv41Dims::H, S);
            ts[dk::moe_combine_sram::kHs] = make_t2(sram_.hot_hs, DType::F32, 1, S);
            ts[dk::moe_combine_sram::kRs2] = make_t2(lw.hot_fp4.rs2.addr, DType::F32, Dsv41Dims::H, lw.hot_fp4.n_experts);
            ts[dk::moe_combine_sram::kPlan1] = make_t1(sram_.hot_plan1, DType::I32, 1 + 2 * S);
            ts[dk::moe_combine_sram::kSlotW] = make_t1(sram_.hot_slot_w, DType::F32, S);
            ts[dk::moe_combine_sram::kExpertTable] = make_t1(dummy_hot_map_.addr(), DType::I32, Dsv41Dims::N_ROUTED_EXPERTS);
            ts[dk::moe_combine_sram::kSeIn] = make_t2(sram_.se_out_raw, DType::BF16, Dsv41Dims::H, R);
            ts[dk::moe_combine_sram::kSeSa] = make_t2(sram_.se_hs, DType::F32, 1, R);
            ts[dk::moe_combine_sram::kSeSw2] = make_t1(w2_si, DType::F32, Dsv41Dims::H);
            ts[dk::moe_combine_sram::kOut] = make_t2(comm_ffn_send_.addr(), DType::BF16, Dsv41Dims::H, R);
            const std::array<int, dk::moe_combine_sram::kCount> t_tags = {
                -1, -1, -1, -1, -1, -1, -1, -1, -1, Dsv41PatchTags::FFN_OUT_HBM};
            const dk::moe_combine_sram::Srfs srfs{dk::moe_combine_sram::kFlagAccumulateOut};
            const auto w = srfs.words();
            (void)add_spec_tpc(*plan, isa_combine, dk::moe_combine_sram::kSpec, ts, w,
                               dk::moe_combine_sram::grid(Dsv41Dims::H),
                               sig_cb, sobs.get(sig_cb), -1, t_tags);
        }
    } else if (enable_shared) {
        // Shared-only mode (for isolated MME vs TPC overlap benchmarking)
        std::array<DirectTpcTensor, dk::fp8_dq_add_bf16::kCount> ts{};
        ts[dk::fp8_dq_add_bf16::kRaw] = make_t2(sram_.se_out_raw, DType::BF16, Dsv41Dims::H, R);
        ts[dk::fp8_dq_add_bf16::kSa] = make_t2(sram_.se_hs, DType::F32, 1, R);
        ts[dk::fp8_dq_add_bf16::kSwb] = make_t1(w2_si, DType::F32, Dsv41Dims::H);
        ts[dk::fp8_dq_add_bf16::kResidual] = make_t2(comm_ffn_send_.addr(), DType::BF16, Dsv41Dims::H, R);
        ts[dk::fp8_dq_add_bf16::kOut] = make_t2(comm_ffn_send_.addr(), DType::BF16, Dsv41Dims::H, R);
        const std::array<int, dk::fp8_dq_add_bf16::kCount> t_tags = {-1, -1, -1, -1, Dsv41PatchTags::FFN_OUT_HBM};
        const dk::fp8_dq_add_bf16::Srfs srfs{0u, 1.0f, n_parts};
        const auto w = srfs.words();
        (void)add_spec_tpc(*plan, isa_dq_add, dk::fp8_dq_add_bf16::kSpec, ts, w,
                           dk::fp8_dq_add_bf16::grid(R, n_parts), sob_join, sobs.get(sob_join), -1, t_tags);
    }

    plan->prepare();
    return plan;
}

// ----------------------------------------------------------------------------- PlanPostFfn Builder

std::unique_ptr<DirectPlan> Dsv41DecodeEngine::build_plan_post_ffn(uint32_t /*layer_idx*/) {
    auto plan = std::make_unique<DirectPlan>(rt_);
    const uint32_t R = cfg_.R;
    const uint32_t n_parts = (R <= 6) ? 4u : ((R <= 12) ? 2u : 1u);
    const uint64_t isa_hc_post = kernels_.get(dk::hc_post_res::kSpec);

    std::array<DirectTpcTensor, dk::hc_post_res::kCount> ts{};
    ts[dk::hc_post_res::kYIn] = make_t2(comm_ffn_recv_.addr(), DType::BF16, Dsv41Dims::H, R);
    ts[dk::hc_post_res::kSa] = make_t2(sram_.x_scale, DType::F32, 1, R);
    ts[dk::hc_post_res::kSwb] = make_t1(sram_.x_scale, DType::F32, Dsv41Dims::H);
    ts[dk::hc_post_res::kResidual] = make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R);
    ts[dk::hc_post_res::kPost] = make_t2(ffn_hc_post_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, R);
    ts[dk::hc_post_res::kComb] = make_t3(ffn_hc_comb_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, Dsv41Dims::HC_MULT, R);
    ts[dk::hc_post_res::kXNext] = make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, R);
    const std::array<int, dk::hc_post_res::kCount> t_tags = {Dsv41PatchTags::FFN_IN_HBM, -1, -1, -1, -1, -1, -1};
    const dk::hc_post_res::Srfs srfs{0u, n_parts};
    const auto w = srfs.words();
    (void)add_spec_tpc(*plan, isa_hc_post, dk::hc_post_res::kSpec, ts, w,
                       dk::hc_post_res::grid(R, n_parts), -1, 0, -1, t_tags);
    plan->prepare();
    return plan;
}

// ----------------------------------------------------------------------------- Dynamic Per-Step Patching & Execution

void Dsv41DecodeEngine::patch_step(const Dsv41StepPatch& patch) {
    if (!patch.rope_pos.empty()) {
        rt_.upload_sync(patch.rope_pos.data(), rope_pos_hbm_.addr(), patch.rope_pos.size() * sizeof(int32_t));
    }
    if (!patch.kv_slots.empty()) {
        rt_.upload_sync(patch.kv_slots.data(), kv_slots_hbm_.addr(), patch.kv_slots.size() * sizeof(int32_t));
    }

    std::vector<DirectPlan*> dirty;
    dirty.reserve(layers_.size() * 3);

    for (uint32_t li = 0; li < layers_.size(); ++li) {
        auto& lp = layers_[li];
        bool attn_dirty = false;
        bool ffn_dirty = false;
        bool post_dirty = false;

        if (patch.kv_cache_base != 0) {
            const uint64_t lbase = patch.kv_cache_base + uint64_t(li) * kv_layer_bytes_;
            lp.plan_attn->patch_addr(Dsv41PatchTags::KV_CACHE_SCATTER, lbase);
            for (uint32_t t = 0; t < lp.n_kv_tiles; ++t) {
                lp.plan_attn->patch_addr(Dsv41PatchTags::KV_TILE_BASE + int(t),
                                         lbase + uint64_t(t) * cfg_.kv_tile_w * Dsv41Dims::KV_DIM * 2);
            }
            attn_dirty = true;
        }
        if (patch.kv_seq_len > 0) {
            const uint32_t active_tiles =
                std::min(lp.n_kv_tiles, (patch.kv_seq_len + cfg_.kv_tile_w - 1) / cfg_.kv_tile_w);
            for (uint32_t t = 0; t < lp.n_kv_tiles; ++t) {
                const uint32_t col_start = (t < active_tiles) ? (t * cfg_.kv_tile_w) : (patch.kv_seq_len + cfg_.kv_tile_w);
                lp.plan_attn->patch_srf(Dsv41PatchTags::SM_COL_START_BASE + int(t), col_start);
            }
            attn_dirty = true;
        }
        if (patch.attn_partial_hbm != 0) {
            lp.plan_attn->patch_addr(Dsv41PatchTags::ATTN_OUT_HBM, patch.attn_partial_hbm);
            attn_dirty = true;
        }
        if (patch.attn_reduced_hbm != 0 && cfg_.include_attn_hc_post) {
            lp.plan_ffn->patch_addr(Dsv41PatchTags::ATTN_IN_HBM, patch.attn_reduced_hbm);
            ffn_dirty = true;
        }
        if (patch.ffn_partial_hbm != 0) {
            lp.plan_ffn->patch_addr(Dsv41PatchTags::FFN_OUT_HBM, patch.ffn_partial_hbm);
            ffn_dirty = true;
        }
        if (patch.ffn_reduced_hbm != 0) {
            lp.plan_post_ffn->patch_addr(Dsv41PatchTags::FFN_IN_HBM, patch.ffn_reduced_hbm);
            post_dirty = true;
        }

        if (attn_dirty) dirty.push_back(lp.plan_attn.get());
        if (ffn_dirty) dirty.push_back(lp.plan_ffn.get());
        if (post_dirty) dirty.push_back(lp.plan_post_ffn.get());
    }

    if (!dirty.empty()) {
        rt_.flush_patches(dirty);
    }
}

Dsv41LayerTiming Dsv41DecodeEngine::run_layer(uint32_t layer_idx, DirectHcclBridge* hccl) {
    auto& lp = layers_.at(layer_idx);
    const size_t comm_elems = size_t(cfg_.R) * Dsv41Dims::H;
    Dsv41LayerTiming tm{};

    tm.attn_plan_us = lp.plan_attn->run();
    if (hccl && hccl->world_size() > 1) {
        const auto t0 = std::chrono::steady_clock::now();
        hccl->all_reduce_bf16(comm_attn_send_.addr(), comm_attn_recv_.addr(), comm_elems, true);
        tm.ar_attn_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    } else if (cfg_.include_attn_hc_post) {
        const auto t0 = std::chrono::steady_clock::now();
        rt_.copy_sync(comm_attn_send_.addr(), comm_attn_recv_.addr(), comm_elems * 2);
        tm.ar_attn_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }

    tm.ffn_plan_us = lp.plan_ffn->run();
    if (hccl && hccl->world_size() > 1) {
        const auto t0 = std::chrono::steady_clock::now();
        hccl->all_reduce_bf16(comm_ffn_send_.addr(), comm_ffn_recv_.addr(), comm_elems, true);
        tm.ar_ffn_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        rt_.copy_sync(comm_ffn_send_.addr(), comm_ffn_recv_.addr(), comm_elems * 2);
        tm.ar_ffn_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }

    tm.post_ffn_us = lp.plan_post_ffn->run();
    return tm;
}

Dsv41LayerTiming Dsv41DecodeEngine::run_all_layers(DirectHcclBridge* hccl) {
    const size_t comm_elems = size_t(cfg_.R) * Dsv41Dims::H;
    const bool use_hccl = (hccl != nullptr && hccl->world_size() > 1);
    Dsv41LayerTiming total{};

    if (!use_hccl) {
        Dsv41StepPatch zero_copy{};
        zero_copy.attn_reduced_hbm = comm_attn_send_.addr();
        zero_copy.ffn_reduced_hbm = comm_ffn_send_.addr();
        patch_step(zero_copy);
    }

    for (uint32_t li = 0; li < layers_.size(); ++li) {
        auto& lp = layers_[li];
        if (li == 0) {
            total.attn_plan_us += lp.plan_attn->run();
        } else {
            DirectPlan* chain[2] = {layers_[li - 1].plan_post_ffn.get(), lp.plan_attn.get()};
            total.attn_plan_us += rt_.run_chain(chain);
        }

        if (use_hccl) {
            const auto t0 = std::chrono::steady_clock::now();
            hccl->all_reduce_bf16(comm_attn_send_.addr(), comm_attn_recv_.addr(), comm_elems, true);
            total.ar_attn_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        }

        total.ffn_plan_us += lp.plan_ffn->run();

        if (use_hccl) {
            const auto t0 = std::chrono::steady_clock::now();
            hccl->all_reduce_bf16(comm_ffn_send_.addr(), comm_ffn_recv_.addr(), comm_elems, true);
            total.ar_ffn_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    total.post_ffn_us += layers_.back().plan_post_ffn->run();
    return total;
}

Dsv41OverlapTiming Dsv41DecodeEngine::measure_ffn_overlap(uint32_t layer_idx, int warmup, int iters) {
    const auto& lw = weights_.layers.at(layer_idx);
    auto plan_mme = build_plan_ffn_decode(layer_idx, lw, /*enable_shared=*/true, /*enable_routed=*/false, false);
    auto plan_tpc = build_plan_ffn_decode(layer_idx, lw, /*enable_shared=*/false, /*enable_routed=*/true, false);
    auto plan_both = build_plan_ffn_decode(layer_idx, lw, /*enable_shared=*/true, /*enable_routed=*/true, false);

    auto bench = [&](DirectPlan& p) {
        for (int i = 0; i < warmup; ++i) (void)p.run();
        std::vector<double> samples;
        samples.reserve(size_t(iters));
        for (int i = 0; i < iters; ++i) samples.push_back(p.run());
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    Dsv41OverlapTiming out{};
    out.mme_shared_only_us = bench(*plan_mme);
    out.tpc_fp4_moe_only_us = bench(*plan_tpc);
    out.overlapped_ffn_us = bench(*plan_both);
    return out;
}

// ----------------------------------------------------------------------------- Dsv41PrefillFfnRunner

Dsv41PrefillFfnRunner::Dsv41PrefillFfnRunner(DirectRuntime& rt,
                                             const Dsv41PrefillConfig& cfg,
                                             const LayerWeights& lw)
    : rt_(rt),
      cfg_(cfg),
      sram_(PrefillSramLayout::build(rt.sram_base(), rt.sram_size(), cfg.Tp, cfg.q_tile, cfg.kv_tile, cfg.p_is_fp8)),
      kernels_(rt, cfg.tpc_dirs),
      mme_(Dsv41MmeTemplates::load_prefill(cfg.desc_dir, sram_.proj_tile, sram_.q_tile, sram_.kv_tile, sram_.moe_cap,
                                           cfg.p_is_fp8)) {
    const uint32_t Tp = cfg_.Tp;
    const uint32_t pt = sram_.proj_tile;
    const uint32_t cap = sram_.moe_cap;

    x_res_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(Tp) * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2, 4096));
    hc_pre_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(Tp) * Dsv41Dims::HC_MULT * 4, 4096));
    ffn_out_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(Tp) * Dsv41Dims::H * 2, 4096));
    ffn_recv_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(Tp) * Dsv41Dims::H * 2, 4096));

    std::vector<uint16_t> x_init(size_t(pt) * Dsv41Dims::HC_MULT * Dsv41Dims::H, float_to_bf16(0.25f));
    for (uint32_t off = 0; off < Tp; off += pt) {
        rt_.upload_sync(x_init.data(), x_res_hbm_.addr() + uint64_t(off) * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2,
                        x_init.size() * 2);
    }
    std::vector<float> pre(size_t(Tp) * 4, 0.0f);
    for (uint32_t r = 0; r < Tp; ++r) pre[size_t(r) * 4] = 1.0f;
    rt_.upload_sync(pre.data(), hc_pre_hbm_.addr(), pre.size() * 4);

    const uint64_t isa_hc_pre = kernels_.get(dk::hc_pre_rmsnorm_fp8::kSpec);
    const uint64_t isa_se_sw = kernels_.get(dk::swiglu_dq_fp8::kSpec);
    const uint64_t isa_dq_add = kernels_.get(dk::fp8_dq_add_bf16::kSpec);
    const uint64_t w2_si = lw.w2.s_interleaved.valid() ? lw.w2.s_interleaved.addr : lw.w2.s.addr;

    // 1. Shared Expert FFN DirectPlan (SRAM proj_tile = 512)
    {
        plan_shared_ = std::make_unique<DirectPlan>(rt_);
        SobBook sobs;
        const int sob_norm = sobs.alloc();
        const int sob_se13 = sobs.alloc();
        const int sob_sw = sobs.alloc();
        const int sob_se2 = sobs.alloc();

        std::array<DirectTpcTensor, dk::hc_pre_rmsnorm_fp8::kCount> ts_pre{};
        ts_pre[dk::hc_pre_rmsnorm_fp8::kX] = make_t3(x_res_hbm_.addr(), DType::BF16, Dsv41Dims::H, Dsv41Dims::HC_MULT, pt);
        ts_pre[dk::hc_pre_rmsnorm_fp8::kPre] = make_t2(hc_pre_hbm_.addr(), DType::F32, Dsv41Dims::HC_MULT, pt);
        ts_pre[dk::hc_pre_rmsnorm_fp8::kWeight] = make_t1(lw.ffn_norm.addr, DType::BF16, Dsv41Dims::H);
        ts_pre[dk::hc_pre_rmsnorm_fp8::kNormed] = make_t2(sram_.pf_x_norm, DType::BF16, Dsv41Dims::H, pt);
        ts_pre[dk::hc_pre_rmsnorm_fp8::kXq] = make_t2(sram_.pf_x_fp8, DType::F8, Dsv41Dims::H, pt);
        ts_pre[dk::hc_pre_rmsnorm_fp8::kSx] = make_t2(sram_.pf_x_scale, DType::F32, 1, pt);
        const std::array<int, dk::hc_pre_rmsnorm_fp8::kCount> pre_tags = {1, 2, -1, -1, -1, -1};
        const dk::hc_pre_rmsnorm_fp8::Srfs srfs_pre{dk::dsv41::kRmsNormEps, 1.0f / float(Dsv41Dims::H),
                                                    dk::hc_pre_rmsnorm_fp8::kFlagUsePow2};
        const auto w_pre = srfs_pre.words();
        sobs.add(sob_norm, add_spec_tpc(*plan_shared_, isa_hc_pre, dk::hc_pre_rmsnorm_fp8::kSpec, ts_pre, w_pre,
                                        dk::hc_pre_rmsnorm_fp8::grid(pt), -1, 0, sob_norm, pre_tags));

        plan_shared_->add_mme(mme_.shared_w13, sram_.pf_x_fp8, lw.w13.w.addr, sram_.pf_se_gu_raw, 0,
                              sob_norm, sobs.get(sob_norm), sob_se13);
        sobs.add(sob_se13, mme_.shared_w13.signal_count);

        std::array<DirectTpcTensor, dk::swiglu_dq_fp8::kCount> ts_sw{};
        ts_sw[dk::swiglu_dq_fp8::kGu] = make_t2(sram_.pf_se_gu_raw, DType::BF16, Dsv41Dims::SHARED_2I, pt);
        ts_sw[dk::swiglu_dq_fp8::kSx] = make_t2(sram_.pf_x_scale, DType::F32, 1, pt);
        ts_sw[dk::swiglu_dq_fp8::kSw13] = make_t1(lw.w13.s.addr, DType::F32, Dsv41Dims::SHARED_2I);
        ts_sw[dk::swiglu_dq_fp8::kHq] = make_t2(sram_.pf_se_hq, DType::F8, Dsv41Dims::SHARED_I, pt);
        ts_sw[dk::swiglu_dq_fp8::kHs] = make_t2(sram_.pf_se_hs, DType::F32, 1, pt);
        const dk::swiglu_dq_fp8::Srfs srfs_sw{dk::dsv41::kSwigluLimit, dk::swiglu_dq_fp8::kFlagUsePow2};
        const auto w_sw = srfs_sw.words();
        sobs.add(sob_sw, add_spec_tpc(*plan_shared_, isa_se_sw, dk::swiglu_dq_fp8::kSpec, ts_sw, w_sw,
                                      dk::swiglu_dq_fp8::grid(pt), sob_se13, sobs.get(sob_se13), sob_sw));

        plan_shared_->add_mme(mme_.shared_w2, sram_.pf_se_hq, lw.w2.w.addr, sram_.pf_se_out_raw, 0,
                              sob_sw, sobs.get(sob_sw), sob_se2);
        sobs.add(sob_se2, mme_.shared_w2.signal_count);

        std::array<DirectTpcTensor, dk::fp8_dq_add_bf16::kCount> ts_dq{};
        ts_dq[dk::fp8_dq_add_bf16::kRaw] = make_t2(sram_.pf_se_out_raw, DType::BF16, Dsv41Dims::H, pt);
        ts_dq[dk::fp8_dq_add_bf16::kSa] = make_t2(sram_.pf_se_hs, DType::F32, 1, pt);
        ts_dq[dk::fp8_dq_add_bf16::kSwb] = make_t1(w2_si, DType::F32, Dsv41Dims::H);
        ts_dq[dk::fp8_dq_add_bf16::kResidual] = make_t2(ffn_out_hbm_.addr(), DType::BF16, Dsv41Dims::H, pt);
        ts_dq[dk::fp8_dq_add_bf16::kOut] = make_t2(ffn_out_hbm_.addr(), DType::BF16, Dsv41Dims::H, pt);
        const std::array<int, dk::fp8_dq_add_bf16::kCount> dq_tags = {-1, -1, -1, -1, 3};
        const dk::fp8_dq_add_bf16::Srfs srfs_dq{0u, 1.0f, 1u};
        const auto w_dq = srfs_dq.words();
        (void)add_spec_tpc(*plan_shared_, isa_dq_add, dk::fp8_dq_add_bf16::kSpec, ts_dq, w_dq,
                           dk::fp8_dq_add_bf16::grid(pt, 1u), sob_se2, sobs.get(sob_se2), -1, dq_tags);
        plan_shared_->prepare();
    }

    // 2. 45 MiB RMW-SRAM Prefill MoE Tile DirectPlan
    if (mme_.has_prefill_moe) {
        moe_gu_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(cap) * Dsv41Dims::MOE_2I * 2, 4096));
        moe_out_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(cap) * Dsv41Dims::H * 2, 4096));
        moe_xs_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(cap) * 4, 4096));
        moe_sw13_hbm_ = DeviceMem(rt_.device_id(), align_up(uint64_t(Dsv41Dims::MOE_2I) * 4, 4096));

        std::vector<float> ones_xs(cap, 1.0f / 64.0f);
        std::vector<float> ones_sw(Dsv41Dims::MOE_2I, 1.0f / 64.0f);
        rt_.upload_sync(ones_xs.data(), moe_xs_hbm_.addr(), ones_xs.size() * 4);
        rt_.upload_sync(ones_sw.data(), moe_sw13_hbm_.addr(), ones_sw.size() * 4);

        std::vector<uint8_t> f8_buf(4ull << 20, 0x38u);
        for (uint32_t s = 0; s < 3; ++s) {
            for (uint64_t pos = 0; pos < PrefillSramLayout::RMW_SLOT_BYTES; pos += f8_buf.size()) {
                const uint64_t len = std::min<uint64_t>(f8_buf.size(), PrefillSramLayout::RMW_SLOT_BYTES - pos);
                rt_.upload_sync(f8_buf.data(), sram_.rmw_slot[s] + pos, len);
            }
        }
        rt_.upload_sync(f8_buf.data(), sram_.moe_x_tile, uint64_t(cap) * Dsv41Dims::H);

        plan_moe_tile_ = std::make_unique<DirectPlan>(rt_);
        SobBook sobs;
        const int sob_w13 = sobs.alloc();
        const int sob_sw = sobs.alloc();

        plan_moe_tile_->add_mme(mme_.moe_w13_half, sram_.moe_x_tile, sram_.rmw_slot[0], moe_gu_hbm_.addr(), 0,
                                -1, 0, sob_w13);
        sobs.add(sob_w13, mme_.moe_w13_half.signal_count);
        plan_moe_tile_->add_mme(mme_.moe_w13_half, sram_.moe_x_tile, sram_.rmw_slot[1],
                                moe_gu_hbm_.addr() + uint64_t(cap) * Dsv41Dims::MOE_I * 2, 0,
                                -1, 0, sob_w13);
        sobs.add(sob_w13, mme_.moe_w13_half.signal_count);

        std::array<DirectTpcTensor, dk::swiglu_dq_fp8::kCount> ts_sw{};
        ts_sw[dk::swiglu_dq_fp8::kGu] = make_t2(moe_gu_hbm_.addr(), DType::BF16, Dsv41Dims::MOE_2I, cap);
        ts_sw[dk::swiglu_dq_fp8::kSx] = make_t2(moe_xs_hbm_.addr(), DType::F32, 1, cap);
        ts_sw[dk::swiglu_dq_fp8::kSw13] = make_t1(moe_sw13_hbm_.addr(), DType::F32, Dsv41Dims::MOE_2I);
        ts_sw[dk::swiglu_dq_fp8::kHq] = make_t2(sram_.moe_hq_tile, DType::F8, Dsv41Dims::MOE_I, cap);
        ts_sw[dk::swiglu_dq_fp8::kHs] = make_t2(sram_.moe_hs_tile, DType::F32, 1, cap);
        const dk::swiglu_dq_fp8::Srfs srfs_sw{dk::dsv41::kSwigluLimit, dk::swiglu_dq_fp8::kFlagUsePow2};
        const auto w_sw = srfs_sw.words();
        sobs.add(sob_sw, add_spec_tpc(*plan_moe_tile_, isa_se_sw, dk::swiglu_dq_fp8::kSpec, ts_sw, w_sw,
                                      dk::swiglu_dq_fp8::grid(cap), sob_w13, sobs.get(sob_w13), sob_sw));

        plan_moe_tile_->add_mme(mme_.moe_w2, sram_.moe_hq_tile, sram_.rmw_slot[2], moe_out_hbm_.addr(), 0,
                                sob_sw, sobs.get(sob_sw), -1);
        plan_moe_tile_->prepare();
    }
}

Dsv41PrefillTiming Dsv41PrefillFfnRunner::run_ffn_layer(uint32_t n_moe_tiles, DirectHcclBridge* hccl) {
    Dsv41PrefillTiming tm{};
    const uint32_t n_proj_tiles = (cfg_.Tp + sram_.proj_tile - 1) / sram_.proj_tile;

    for (uint32_t t = 0; t < n_proj_tiles; ++t) {
        const uint64_t row_off = uint64_t(t) * sram_.proj_tile;
        plan_shared_->patch_addr(1, x_res_hbm_.addr() + row_off * Dsv41Dims::HC_MULT * Dsv41Dims::H * 2);
        plan_shared_->patch_addr(2, hc_pre_hbm_.addr() + row_off * Dsv41Dims::HC_MULT * 4);
        plan_shared_->patch_addr(3, ffn_out_hbm_.addr() + row_off * Dsv41Dims::H * 2);
        DirectPlan* p[1] = {plan_shared_.get()};
        rt_.flush_patches(p);
        tm.shared_ffn_us += plan_shared_->run();
    }

    if (plan_moe_tile_ && n_moe_tiles > 0) {
        double tile_sum = 0.0;
        for (uint32_t m = 0; m < n_moe_tiles; ++m) {
            tile_sum += plan_moe_tile_->run();
        }
        tm.moe_tile_us = tile_sum / double(n_moe_tiles);
    }

    double ar_us = 0.0;
    if (hccl && hccl->world_size() > 1) {
        const auto t0 = std::chrono::steady_clock::now();
        hccl->all_reduce_bf16(ffn_out_hbm_.addr(), ffn_recv_hbm_.addr(), size_t(cfg_.Tp) * Dsv41Dims::H, true);
        ar_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }

    const double est_expert_tiles = std::max(1.0, double(cfg_.Tp) * 6.0 / (4.0 * double(sram_.moe_cap)));
    tm.total_layer_ffn_us = tm.shared_ffn_us + est_expert_tiles * tm.moe_tile_us + ar_us;
    tm.tokens_per_sec = tm.total_layer_ffn_us > 1e-6 ? (double(cfg_.Tp) * 1.0e6 / tm.total_layer_ffn_us) : 0.0;
    return tm;
}

}  // namespace ep4_direct
