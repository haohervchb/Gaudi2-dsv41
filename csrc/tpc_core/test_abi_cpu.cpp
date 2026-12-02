// CPU-only C++20 ABI self-test for csrc/tpc_core/kernel_abi.hpp against build/manifest.json.
#include "kernel_abi.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>

namespace dk = ep4::direct_kernels;

int main(int argc, char** argv) {
    // 1. Verify constexpr helpers & scale interleaving
    static_assert(dk::kAllKernels.size() == 25);
    static_assert(dk::f32_bits(1.0f) == 0x3f800000u);
    static_assert(dk::hc_pre_rmsnorm_fp8::kSpec.num_tensors == dk::hc_pre_rmsnorm_fp8::kCount);
    static_assert(dk::hc_post_res::kSpec.num_tensors == dk::hc_post_res::kCount);
    static_assert(dk::fp8_dq_add_bf16::kSpec.num_tensors == dk::fp8_dq_add_bf16::kCount);
    static_assert(dk::rmsnorm_fp8::kSpec.num_tensors == dk::rmsnorm_fp8::kCount);
    static_assert(dk::swiglu_dq_fp8::kSpec.num_tensors == dk::swiglu_dq_fp8::kCount);
    static_assert(dk::mla_rope_kv_scatter::kSpec.num_tensors == dk::mla_rope_kv_scatter::kCount);
    static_assert(dk::mla_softmax_sram::kSpec.num_tensors == dk::mla_softmax_sram::kCount);
    static_assert(dk::mla_pv_accum_sram::kSpec.num_tensors == dk::mla_pv_accum_sram::kCount);
    static_assert(dk::fp4_rgemv::kSpec.num_tensors == dk::fp4_rgemv::kCount);
    static_assert(dk::fp4_swiglu_quant::kSpec.num_tensors == dk::fp4_swiglu_quant::kCount);
    static_assert(dk::moe_route_topk::kSpec.num_tensors == dk::moe_route_topk::kCount);
    static_assert(dk::moe_combine_sram::kSpec.num_tensors == dk::moe_combine_sram::kCount);
    static_assert(dk::engram_decode::kSpec.num_tensors == dk::engram_decode::kCount);
    static_assert(dk::k6_threshold_emit::kSpec.num_tensors == dk::k6_threshold_emit::kCount);
    static_assert(dk::k6_block8::kSpec.num_tensors == dk::k6_block8::kCount);
    static_assert(dk::k6_indexer_score::kSpec.num_tensors == dk::k6_indexer_score::kCount);
    static_assert(dk::embed_hc_init::kSpec.num_tensors == dk::embed_hc_init::kCount);
    static_assert(dk::fp4_expand_sram::kSpec.num_tensors == dk::fp4_expand_sram::kCount);
    static_assert(dk::mla_window_pack::kSpec.num_tensors == dk::mla_window_pack::kCount);
    static_assert(dk::kv_compress_r2::kSpec.num_tensors == dk::kv_compress_r2::kCount);
    static_assert(dk::cp4_lse_merge::kSpec.num_tensors == dk::cp4_lse_merge::kCount);
    static_assert(dk::tp4_local_argmax::kSpec.num_tensors == dk::tp4_local_argmax::kCount);
    static_assert(dk::hc_sinkhorn::kSpec.num_tensors == dk::hc_sinkhorn::kCount);
    static_assert(dk::engram_gate::kSpec.num_tensors == dk::engram_gate::kCount);
    static_assert(dk::mtp_dspark_prep::kSpec.num_tensors == dk::mtp_dspark_prep::kCount);

    static_assert(dk::hc_pre_rmsnorm_fp8::Srfs{}.words().size() == dk::hc_pre_rmsnorm_fp8::kSpec.num_srfs);
    static_assert(dk::hc_post_res::Srfs{}.words().size() == dk::hc_post_res::kSpec.num_srfs);
    static_assert(dk::fp8_dq_add_bf16::Srfs{}.words().size() == dk::fp8_dq_add_bf16::kSpec.num_srfs);
    static_assert(dk::rmsnorm_fp8::Srfs{}.words().size() == dk::rmsnorm_fp8::kSpec.num_srfs);
    static_assert(dk::swiglu_dq_fp8::Srfs{}.words().size() == dk::swiglu_dq_fp8::kSpec.num_srfs);
    static_assert(dk::mla_rope_kv_scatter::Srfs{}.words().size() == dk::mla_rope_kv_scatter::kSpec.num_srfs);
    static_assert(dk::mla_softmax_sram::Srfs{}.words().size() == dk::mla_softmax_sram::kSpec.num_srfs);
    static_assert(dk::mla_pv_accum_sram::Srfs{}.words().size() == dk::mla_pv_accum_sram::kSpec.num_srfs);
    static_assert(dk::fp4_rgemv::Srfs{}.words().size() == dk::fp4_rgemv::kSpec.num_srfs);
    static_assert(dk::fp4_swiglu_quant::Srfs{}.words().size() == dk::fp4_swiglu_quant::kSpec.num_srfs);
    static_assert(dk::moe_route_topk::Srfs{}.words().size() == dk::moe_route_topk::kSpec.num_srfs);
    static_assert(dk::moe_combine_sram::Srfs{}.words().size() == dk::moe_combine_sram::kSpec.num_srfs);
    static_assert(dk::engram_decode::Srfs{}.words().size() == dk::engram_decode::kSpec.num_srfs);
    static_assert(dk::k6_threshold_emit::Srfs{}.words().size() == dk::k6_threshold_emit::kSpec.num_srfs);
    static_assert(dk::k6_block8::Srfs{}.words().size() == dk::k6_block8::kSpec.num_srfs);
    static_assert(dk::k6_indexer_score::Srfs{}.words().size() == dk::k6_indexer_score::kSpec.num_srfs);
    static_assert(dk::embed_hc_init::Srfs{}.words().size() == dk::embed_hc_init::kSpec.num_srfs);
    static_assert(dk::fp4_expand_sram::Srfs{}.words().size() == dk::fp4_expand_sram::kSpec.num_srfs);
    static_assert(dk::mla_window_pack::Srfs{}.words().size() == dk::mla_window_pack::kSpec.num_srfs);
    static_assert(dk::kv_compress_r2::Srfs{}.words().size() == dk::kv_compress_r2::kSpec.num_srfs);
    static_assert(dk::cp4_lse_merge::Srfs{}.words().size() == dk::cp4_lse_merge::kSpec.num_srfs);
    static_assert(dk::tp4_local_argmax::Srfs{}.words().size() == dk::tp4_local_argmax::kSpec.num_srfs);
    static_assert(dk::hc_sinkhorn::Srfs{}.words().size() == dk::hc_sinkhorn::kSpec.num_srfs);
    static_assert(dk::engram_gate::Srfs{}.words().size() == dk::engram_gate::kSpec.num_srfs);
    static_assert(dk::mtp_dspark_prep::Srfs{}.words().size() == dk::mtp_dspark_prep::kSpec.num_srfs);

    // 2. Verify interleave_f32_scales layout: [even 64, odd 64] per 128-element chunk
    std::vector<float> lin(256);
    for (size_t i = 0; i < lin.size(); ++i) lin[i] = float(i);
    const auto ilv = dk::interleave_f32_scales(lin);
    for (size_t chunk = 0; chunk < 2; ++chunk) {
        for (size_t k = 0; k < 64; ++k) {
            assert(ilv[chunk * 128 + k] == float(chunk * 128 + 2 * k));
            assert(ilv[chunk * 128 + 64 + k] == float(chunk * 128 + 2 * k + 1));
        }
    }

    // 3. Verify grid helpers
    assert(dk::hc_post_res::grid(6, 4).grid_sizes[1] == 24);
    assert(dk::hc_post_res::grid(6, 4).tpcs == 24);
    assert(dk::fp4_rgemv::grid(2 * dk::dsv41::kMoeInterDim).grid_sizes[1] == 144);
    assert(dk::fp4_rgemv::grid(2 * dk::dsv41::kHotTp4Small).grid_sizes[1] == 32);
    assert(dk::moe_combine_sram::grid(dk::dsv41::kDim).grid_sizes[1] == 40);
    assert(dk::k6_threshold_emit::metadata_cols(2048) == 64 + 64 + 128);
    assert(dk::embed_hc_init::grid(6, 4).grid_sizes[1] == 24);
    assert(dk::fp4_expand_sram::grid(dk::dsv41::kMoeInterDim).grid_sizes[1] == 72);
    assert(dk::fp4_expand_sram::grid(dk::dsv41::kDim).grid_sizes[1] == 160);
    assert(dk::mla_window_pack::grid(6).grid_sizes[1] == 6);
    assert(dk::kv_compress_r2::grid_decode(4).grid_sizes[1] == 4);
    assert(dk::kv_compress_r2::grid_prefill(2, 1024).grid_sizes[1] == 1024);
    assert(dk::cp4_lse_merge::grid(1024).tpcs == 24);
    assert(dk::tp4_local_argmax::grid(6, 4).grid_sizes[1] == 24);
    assert(dk::k6_indexer_score::grid(6, 4).grid_sizes[1] == 24);
    static_assert(dk::dsv41::kVocabShardTp4 * 4 == dk::dsv41::kVocabSize);
    static_assert(!dk::fp4_rgemv::kSpec.uses_hw_lut);
    static_assert(dk::fp4_expand_sram::kSpec.uses_hw_lut);
    static_assert(dk::engram_decode::kSpec.uses_hw_lut);
    static_assert(!dk::cp4_lse_merge::kSpec.uses_hw_lut);
    static_assert(!dk::tp4_local_argmax::kSpec.uses_hw_lut);
    // Verify DSpark MTP (E=128, K=3, E_local=32, I=2304, H=5120) grids & SRFs
    assert(dk::fp4_rgemv::grid(dk::dsv41::kDim).grid_sizes[1] == 160);
    assert(dk::fp4_swiglu_quant::grid(6 * dk::dsv41::kMtpTopK).grid_sizes[1] == 18);
    assert(dk::tp4_local_argmax::grid(1, 24).grid_sizes[1] == 24);
    assert(dk::tp4_local_argmax::grid(48, 1).grid_sizes[1] == 48);
    assert(dk::tp4_local_argmax::grid(48, 1).tpcs == 24);
    assert(dk::hc_sinkhorn::grid(6).grid_sizes[1] == 6);
    assert(dk::engram_gate::grid(6).grid_sizes[1] == 24);
    assert(dk::engram_gate::grid(6).tpcs == 24);
    assert(dk::mtp_dspark_prep::grid(1, 24).grid_sizes[1] == 24);
    static_assert(!dk::hc_sinkhorn::kSpec.uses_hw_lut);
    static_assert(!dk::engram_gate::kSpec.uses_hw_lut);
    static_assert(!dk::mtp_dspark_prep::kSpec.uses_hw_lut);

    // 4. Cross-check every KernelSpec against build/manifest.json
    const std::filesystem::path build_dir =
        (argc > 1 && argv[1] && *argv[1]) ? std::filesystem::path(argv[1]) : std::filesystem::path("build");
    std::ifstream mf(build_dir / "manifest.json");
    assert(mf.good());
    const std::string json((std::istreambuf_iterator<char>(mf)), {});

    for (const auto& sp : dk::kAllKernels) {
        const auto obj = build_dir / std::string(sp.obj_file);
        assert(std::filesystem::exists(obj));
        // Extract kernel block from manifest.json
        const std::string key = "\"" + std::string(sp.name) + "\": {";
        const auto pos = json.find(key);
        assert(pos != std::string::npos);
        const auto end = json.find("}", pos);
        assert(end != std::string::npos);
        const std::string blk = json.substr(pos, end - pos);

        std::smatch m;
        assert(std::regex_search(blk, m, std::regex(R"("num_srfs":\s*(\d+))")));
        const uint32_t manifest_srfs = uint32_t(std::stoul(m[1]));
        assert(manifest_srfs == sp.num_srfs);

        assert(std::regex_search(blk, m, std::regex(R"("uses_hw_lut":\s*(true|false))")));
        const bool manifest_lut = (m[1] == "true");
        assert(manifest_lut == sp.uses_hw_lut);

        assert(std::regex_search(blk, m, std::regex(R"("march_code":\s*(\d+))")));
        assert(std::stoul(m[1]) == 4u);  // Gaudi2!

        assert(std::regex_search(blk, m, std::regex(R"("undef_symbols":\s*(\d+))")));
        assert(std::stoul(m[1]) == 0u);
    }

    std::printf("[PASS] All %zu Direct-SCAL KernelSpecs match build/manifest.json (C++20 ABI verified)!\n",
                dk::kAllKernels.size());
    return 0;
}
