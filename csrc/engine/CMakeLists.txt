# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.24)
project(dsv41_gaudi2_tp4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_program(TPC_CLANG tpc-clang HINTS /opt/habanalabs/bin REQUIRED)

set(HABANA_INC_DIRS
    /usr/include/habanalabs
    /usr/include/drm
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs)

set(HABANA_LIB_DIR /usr/lib/habanalabs)
set(DSV41_TPC_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../tpc_core")

# ---- 1a. Core Standalone Gaudi2 TPC-C Kernels -> csrc/tpc_core/build/*.o
add_custom_target(dsv41_tpc_core_kernels ALL
    COMMAND "${Python3_EXECUTABLE}" "${DSV41_TPC_CORE_DIR}/build_direct_kernels.py"
    WORKING_DIRECTORY "${DSV41_TPC_CORE_DIR}"
    COMMENT "Compiling core Gaudi2 TPC-C kernels")

# ---- 1b. Engine Gaudi2 TPC-C Kernels -> build/tpc/*.o
set(EP4_TPC_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/tpc")
file(MAKE_DIRECTORY "${EP4_TPC_OUT_DIR}")

set(EP4_TPC_OBJECTS)
function(add_direct_tpc_kernel OUT_NAME SRC_REL)
  set(DEFS ${ARGN})
  set(SRC_ABS "${CMAKE_CURRENT_SOURCE_DIR}/${SRC_REL}")
  set(OBJ_ABS "${EP4_TPC_OUT_DIR}/${OUT_NAME}.o")
  add_custom_command(
      OUTPUT "${OBJ_ABS}"
      COMMAND "${TPC_CLANG}" -march=gaudi2 -O2 -Wall "-I${DSV41_TPC_CORE_DIR}" ${DEFS} "${SRC_ABS}" -c -o "${OBJ_ABS}"
      DEPENDS "${SRC_ABS}"
      COMMENT "Compiling Gaudi2 TPC kernel ${OUT_NAME}.o"
      VERBATIM)
  set(EP4_TPC_OBJECTS ${EP4_TPC_OBJECTS} "${OBJ_ABS}" PARENT_SCOPE)
endfunction()

add_direct_tpc_kernel(direct_dq_silu_mul_quant_bf16_gaudi2 kernels/direct_dq_silu_mul_quant_bf16_gaudi2.c)
add_direct_tpc_kernel(direct_chain_selftest_gaudi2         kernels/direct_chain_selftest_gaudi2.c)
add_direct_tpc_kernel(direct_o_group_quant_fp8_gaudi2      kernels/direct_o_group_quant_fp8_gaudi2.c)
add_direct_tpc_kernel(direct_woa_dq_quant_fp8_gaudi2       kernels/direct_woa_dq_quant_fp8_gaudi2.c)
add_direct_tpc_kernel(direct_moe_route_hot_plan_gaudi2     kernels/direct_moe_route_hot_plan_gaudi2.c)
add_direct_tpc_kernel(direct_bf16_add_gaudi2               kernels/direct_bf16_add_gaudi2.c)
add_direct_tpc_kernel(direct_aux_ops_gaudi2             kernels/direct_aux_ops_gaudi2.c)
add_direct_tpc_kernel(direct_kv_compress_r2_safe_gaudi2    kernels/direct_kv_compress_r2_safe_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_prefill_moe_gaudi2            kernels/direct_prefill_moe_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_mla_sel_fused_gaudi2          kernels/direct_mla_sel_fused_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_fsel_m0_gaudi2                kernels/direct_mla_sel_fused_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DFSEL_MODE_MASK=1 -DFSEL_MULT4_ONLY=1)
add_direct_tpc_kernel(direct_fsel_m1_gaudi2                kernels/direct_mla_sel_fused_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DFSEL_MODE_MASK=2)
add_direct_tpc_kernel(direct_fsel_m23_gaudi2               kernels/direct_mla_sel_fused_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DFSEL_MODE_MASK=12)
add_direct_tpc_kernel(direct_fsel_m4_gaudi2                kernels/direct_mla_sel_fused_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DFSEL_MODE_MASK=16 -DFSEL_MULT4_ONLY=1)
add_direct_tpc_kernel(direct_fsel_m5_gaudi2                kernels/direct_mla_sel_fused_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DFSEL_MODE_MASK=32 -DFSEL_MULT4_ONLY=1)
add_direct_tpc_kernel(direct_gather_kv_f8_pure_gaudi2      kernels/direct_gather_kv_f8_pure_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_k6_direct32k_s1_gaudi2        ../tpc_core/direct_k6_block8.c -I${DSV41_TPC_CORE_DIR} -DK6_B8_DIRECT_S1_ONLY=1)
add_direct_tpc_kernel(direct_k6_direct32k_s3_gaudi2        ../tpc_core/direct_k6_block8.c -I${DSV41_TPC_CORE_DIR} -DK6_B8_DIRECT_S3_ONLY=1)
add_direct_tpc_kernel(direct_mla_softmax_bin_bf16_gaudi2   kernels/direct_mla_softmax_bin_bf16_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_swiglu_se576_gaudi2           kernels/direct_swiglu_se576_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_moe_route_r1_gaudi2           kernels/direct_moe_route_r1_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_fp4_rgemv_c1_gaudi2           kernels/direct_fp4_rgemv_c1_gaudi2.c)
add_direct_tpc_kernel(direct_hc_proj_sinkhorn_gaudi2       kernels/direct_hc_proj_sinkhorn_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_hc_proj_m0_gaudi2             kernels/direct_hc_proj_sinkhorn_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DHCPS_MODE0_ONLY=1)
add_direct_tpc_kernel(direct_hc_proj_m0_small_gaudi2       kernels/direct_hc_proj_sinkhorn_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DHCPS_MODE0_ONLY=1 -DHCPS_R_SMALL_ONLY=1)
add_direct_tpc_kernel(direct_hc_sinkhorn_m1_gaudi2         kernels/direct_hc_proj_sinkhorn_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DHCPS_MODE1_ONLY=1)
add_direct_tpc_kernel(direct_hc_post_pre_rmsnorm_fp8_gaudi2 kernels/direct_hc_post_pre_rmsnorm_fp8_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_hc_post_pre_rmsnorm_fp8_rrms_gaudi2 kernels/direct_hc_post_pre_rmsnorm_fp8_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DHPP_WRITE_X_RRMS=1)
add_direct_tpc_kernel(direct_attn_glue_fused_gaudi2        kernels/direct_attn_glue_fused_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_ffn_swiglu_dual_gaudi2        kernels/direct_ffn_swiglu_dual_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_mla_pv_accum_oq_gaudi2        kernels/direct_mla_pv_accum_oq_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_dec_rmw_aux_gaudi2            kernels/direct_dec_rmw_aux_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_dec_rmw_se_fin_gaudi2         kernels/direct_dec_rmw_aux_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DDRM_SE_FIN_ONLY=1)
add_direct_tpc_kernel(direct_moe_route_topk_dsv41_gaudi2   ../tpc_core/direct_moe_route_topk.c -I${DSV41_TPC_CORE_DIR} -DRT_DSV41_MODE0_ONLY=1)
add_direct_tpc_kernel(direct_dec_rgemv_aux_gaudi2          kernels/direct_dec_rgemv_aux_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_bslot_kv_gather_gaudi2        kernels/direct_bslot_kv_gather_gaudi2.c)
add_direct_tpc_kernel(direct_k6_l20_cand_gaudi2            kernels/direct_k6_l20_cand_gaudi2.c)
add_direct_tpc_kernel(direct_fp4_rmw_2op_gaudi2            kernels/direct_fp4_rmw_2op_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_fp4_rmw_2op_g1p_gaudi2        kernels/direct_fp4_rmw_2op_gaudi2.c -I${DSV41_TPC_CORE_DIR} -DRMW_G1_ONLY=1 -DRMW_G1_PIPE=1)
add_direct_tpc_kernel(direct_flash_mla_dec_r1_gaudi2       kernels/direct_flash_mla_dec_r1_gaudi2.c -I${DSV41_TPC_CORE_DIR})
add_direct_tpc_kernel(direct_fp4_rgemv_dual_gaudi2         kernels/direct_fp4_rgemv_dual_gaudi2.c)
add_direct_tpc_kernel(direct_moe_route_rmw_gaudi2          kernels/direct_moe_route_rmw_gaudi2.c)
add_direct_tpc_kernel(direct_ag4_reduce_bf16_gaudi2        kernels/direct_ag4_reduce_bf16_gaudi2.c)

add_direct_tpc_kernel(metal_rmsnorm_quant_gaudi2           kernels/metal_hc_rmsnorm_quant.c -DNQ_KIND=0)
add_direct_tpc_kernel(metal_hc_pre_rmsnorm_quant_gaudi2    kernels/metal_hc_rmsnorm_quant.c -DNQ_KIND=1)
add_direct_tpc_kernel(metal_add_rmsnorm_quant_gaudi2       kernels/metal_hc_rmsnorm_quant.c -DNQ_KIND=2)

add_direct_tpc_kernel(fp4f_rgemv_w13_gaudi2                kernels/fp4f_rgemv.c -DRG_KV=20 -DRG_MAX_CNT=2)
add_direct_tpc_kernel(fp4f_rgemv_w2_gaudi2                 kernels/fp4f_rgemv.c -DRG_KV=9  -DRG_MAX_CNT=2)
add_direct_tpc_kernel(fp4f_rgemv_vlm4_w13_gaudi2           kernels/fp4f_rgemv_vlm4.c -DRG_KV=20 -DRG_MAX_CNT=4)
add_direct_tpc_kernel(fp4f_rgemv_vlm4_w2_gaudi2            kernels/fp4f_rgemv_vlm4.c -DRG_KV=9  -DRG_MAX_CNT=4)
add_direct_tpc_kernel(fp4f_swiglu_gaudi2                   kernels/fp4f_swiglu.c -DSW_IV=9)
add_direct_tpc_kernel(fp4f_combine_gaudi2                  kernels/fp4f_combine.c)

add_custom_target(ep4_direct_tpc_kernels ALL DEPENDS ${EP4_TPC_OBJECTS} dsv41_tpc_core_kernels)

# ---- 2. Direct-SCAL Runtime + 4-Card HCCL Static Library
add_library(ep4_direct_rt STATIC
    direct_runtime.cpp
    direct_hccl.cpp)
target_include_directories(ep4_direct_rt PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(ep4_direct_rt SYSTEM PUBLIC
    /usr/include/habanalabs)
target_include_directories(ep4_direct_rt SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
    ${HABANA_INC_DIRS})
target_link_directories(ep4_direct_rt PUBLIC "${HABANA_LIB_DIR}")
target_link_libraries(ep4_direct_rt PUBLIC
    Synapse
    scal
    hcl
    hl-thunk
    Threads::Threads)
target_link_options(ep4_direct_rt PUBLIC "-Wl,-rpath,${HABANA_LIB_DIR}")
target_compile_options(ep4_direct_rt PRIVATE -Wall -Wextra -O3)

# ---- 3. DeepSeek-V4.1-Flash 4-GPU TP4+EP4 Engine Static Library
add_library(ep4_dsv41_engine STATIC
    ep4w_loader.cpp
    dsv41_layer.cpp
    dsv41_engram.cpp
    dsv41_kv_blob.cpp
    dsv41_kv_offload.cpp
    dsv41_sampling.cpp
    dsv41_engine.cpp
    dsv41_prefill.cpp
    dsv41_cp4_prefill.cpp)
target_include_directories(ep4_dsv41_engine PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${DSV41_TPC_CORE_DIR}")
target_link_libraries(ep4_dsv41_engine PUBLIC ep4_direct_rt)
target_compile_definitions(ep4_dsv41_engine PRIVATE
    EP4_DIRECT_DEFAULT_SCAL_CFG="${CMAKE_CURRENT_SOURCE_DIR}/scal-ep4-direct.json"
    EP4_DIRECT_DEFAULT_DESC_DIR="${CMAKE_CURRENT_BINARY_DIR}/mme_descs"
    EP4_DIRECT_DEFAULT_TPC_DIR="${EP4_TPC_OUT_DIR}"
    DSV41_TPC_CORE_BUILD_DIR="${DSV41_TPC_CORE_DIR}/build")
target_compile_options(ep4_dsv41_engine PRIVATE -Wall -Wextra -O3)

# ---- 4. PyTorch-Free Shared Library (`libep4_direct_engine.so`)
add_library(ep4_direct_engine SHARED
    ep4_direct_c_api.cpp)
target_include_directories(ep4_direct_engine PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ep4_direct_engine PRIVATE ep4_dsv41_engine)
target_compile_options(ep4_direct_engine PRIVATE -Wall -Wextra -O3 -fvisibility=hidden)
target_link_options(ep4_direct_engine PRIVATE "-Wl,-rpath,${HABANA_LIB_DIR}")
add_dependencies(ep4_direct_engine ep4_direct_tpc_kernels)

# ---- 5. MME Hardware Descriptor Generator (CPU-only, SynapseAI Graph Compiler)
add_executable(dump_mme_descs dump_mme_descs.cpp)
target_link_libraries(dump_mme_descs PRIVATE ep4_direct_rt)
target_compile_options(dump_mme_descs PRIVATE -Wall -Wextra -O2)

# ---- 6. CPU Unit Test & Direct Engine CLI (`bench_direct_e2e`)
add_executable(bench_direct_e2e bench_direct_e2e.cpp)
target_link_libraries(bench_direct_e2e PRIVATE ep4_dsv41_engine ep4_direct_engine dl)
target_compile_options(bench_direct_e2e PRIVATE -Wall -Wextra -O3)
target_compile_definitions(bench_direct_e2e PRIVATE
    EP4_DIRECT_BUILD_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    EP4_DIRECT_DEFAULT_DESC_DIR="${CMAKE_CURRENT_BINARY_DIR}/mme_descs"
    EP4_DIRECT_DEFAULT_TPC_DIR="${EP4_TPC_OUT_DIR}"
    DSV41_TPC_CORE_BUILD_DIR="${DSV41_TPC_CORE_DIR}/build")
target_link_options(bench_direct_e2e PRIVATE "-Wl,-rpath,${CMAKE_CURRENT_BINARY_DIR}:${HABANA_LIB_DIR}")
add_dependencies(bench_direct_e2e ep4_direct_tpc_kernels ep4_direct_engine)
