// SPDX-License-Identifier: Apache-2.0
// Direct Gaudi2 MME + TPC + SRAM execution runtime via Synapse's SCAL instance (zero graph compiler overhead).
// Standalone Direct-SCAL MME/TPC runtime header for DeepSeek-V4.1-Flash TP4+EP4 execution.
// Requires SCAL_CONFIG_FILE_PATH (and SCAL_CFG_FILE_PATH) pointing to scal-ep4-direct.json BEFORE synInitialize().
#pragma once

#include <synapse_api.h>
#include <synapse_types.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ep4_direct {

// Throws std::runtime_error with the SDK's description when `status` is not synSuccess.
void syn_check(synStatus status, const char* operation);

enum class DType : uint8_t { F32, BF16, F16, F8, I32, I64, I16, I8, U8 };

uint64_t dtype_bytes(DType type);
synDataType sdk_type(DType type);
const char* dtype_name(DType type);

// Standalone RAII Synapse session for standalone binaries & benchmarks.
// DirectRuntime itself only requires a synDeviceId, so it also embeds cleanly inside PyTorch/custom processes.
class DeviceSession {
public:
    // If scal_cfg_path is non-empty, configures SCAL_CONFIG_FILE_PATH + SCAL_CFG_FILE_PATH before synInitialize().
    // If enable_hccl is true, sets INIT_HCCL_ON_ACQUIRE=true before synInitialize().
    // If module_id >= 0 (or HLS_MODULE_ID env var is set), acquires that exact module via synDeviceAcquireByModuleId.
    explicit DeviceSession(const std::string& scal_cfg_path = "",
                           int module_id = -1,
                           bool enable_hccl = false);
    ~DeviceSession();
    DeviceSession(const DeviceSession&) = delete;
    DeviceSession& operator=(const DeviceSession&) = delete;

    synDeviceId id() const { return dev_id_; }
    void synchronize() const;

private:
    synDeviceId dev_id_ = 0;
    bool acquired_ = false;
    bool initialized_ = false;
};

// RAII HBM device allocation (128-byte aligned by Synapse).
class DeviceMem {
public:
    DeviceMem() = default;
    DeviceMem(synDeviceId dev_id, uint64_t bytes);
    ~DeviceMem();
    DeviceMem(const DeviceMem&) = delete;
    DeviceMem& operator=(const DeviceMem&) = delete;
    DeviceMem(DeviceMem&& other) noexcept;
    DeviceMem& operator=(DeviceMem&& other) noexcept;

    uint64_t addr() const { return addr_; }
    uint64_t size() const { return bytes_; }
    void reset() noexcept;

private:
    synDeviceId dev_id_ = 0;
    uint64_t addr_ = 0;
    uint64_t bytes_ = 0;
};

// RAII pinned, device-mapped host buffer.
class HostMem {
public:
    HostMem() = default;
    HostMem(synDeviceId dev_id, uint64_t bytes);
    ~HostMem();
    HostMem(const HostMem&) = delete;
    HostMem& operator=(const HostMem&) = delete;
    HostMem(HostMem&& other) noexcept;
    HostMem& operator=(HostMem&& other) noexcept;

    void* data() const { return data_; }
    template <class T>
    T* as() const {
        return static_cast<T*>(data_);
    }
    uint64_t size() const { return bytes_; }
    void reset() noexcept;

private:
    synDeviceId dev_id_ = 0;
    void* data_ = nullptr;
    uint64_t bytes_ = 0;
};

struct MmeDesc {
    uint32_t act = 0;
    uint32_t engine = 0;  // 0: DCORE0_MME_0, 1: DCORE2_MME_0
    std::array<uint32_t, 182> words{};
    bool signals() const { return ((words[(0x148 - 8) / 4] >> 6) & 1u) != 0; }
};

struct MmeTemplate {
    std::vector<MmeDesc> descs;
    uint32_t signal_count = 0;  // number of descriptors with signalEn0 == 1
    uint32_t engine_mask = 0;   // bit 0: engine 0 used, bit 1: engine 1 used

    // Parse all act_*_mme_descriptor_dump_*.txt in `dir` (or `dir/mme_debug` if present).
    static MmeTemplate load_dir(const std::string& dir);
};

// Hardware TPC tensor descriptor parameters (dim 0 fastest, matching Gaudi2TpcDesc).
struct DirectTpcTensor {
    uint64_t addr = 0;
    DType dtype = DType::BF16;
    uint32_t dims = 2;  // 1..5
    uint32_t sizes[5] = {1, 1, 1, 1, 1};
    uint32_t strides[5] = {0, 0, 0, 0, 0};  // 0 => compact row-major from sizes[]
    uint32_t padding = 0;
};

class DirectPlan;

// Process-wide SCAL direct-dispatch context borrowing an already-acquired Synapse device.
class DirectRuntime {
public:
    // Helper to configure SCAL_CONFIG_FILE_PATH / SCAL_CFG_FILE_PATH / INIT_HCCL_ON_ACQUIRE before synInitialize().
    static void configure_scal_env(const std::string& scal_cfg_path, bool enable_hccl = false);

    explicit DirectRuntime(synDeviceId dev_id);
    ~DirectRuntime();
    DirectRuntime(const DirectRuntime&) = delete;
    DirectRuntime& operator=(const DirectRuntime&) = delete;

    synDeviceId device_id() const;
    int fd() const;
    uint64_t sram_base() const;
    uint64_t sram_size() const;
    uint32_t sob_base() const;
    uint32_t sob_count() const;
    uint32_t monitor_base() const;
    uint32_t monitor_count() const;
    uint32_t host_sob() const;
    bool chain_enabled() const;
    size_t hbm_pool_used_bytes() const;
    size_t hbm_pool_plans() const;

    // Extract .text from a tpc-clang ELF32/ELF64 .o file and upload into SCAL hbm_binary (cached).
    // Automatically inspects `.tpc_metadata[4]` to detect HW-LUT kernels requiring kernel_config.small_vlm = 1!
    uint64_t load_tpc_elf(const std::string& obj_path);
    bool isa_uses_small_vlm(uint64_t isa) const;
    static bool inspect_tpc_elf_small_vlm(const std::string& obj_path);

    // Synchronous HBM <-> SRAM / HBM <-> HBM copy (reuses persistent copy stream).
    struct CopySpan {
        uint64_t src = 0;
        uint64_t dst = 0;
        uint64_t bytes = 0;
    };
    void copy_sync(uint64_t src, uint64_t dst, uint64_t bytes) const;
    void copy_batch_sync(std::span<const CopySpan> ops) const;

    // Batched Host <-> Device staging span descriptors.
    struct UploadSpan {
        const void* host_src = nullptr;
        uint64_t dev_dst = 0;
        uint64_t bytes = 0;
    };
    struct DownloadSpan {
        uint64_t dev_src = 0;
        void* host_dst = nullptr;
        uint64_t bytes = 0;
    };

    // Synchronous Host -> Device (HBM or SRAM) and Device -> Host copies using reusable pinned staging buffer.
    void upload_sync(const void* host_src, uint64_t dev_dst, uint64_t bytes);
    void download_sync(uint64_t dev_src, void* host_dst, uint64_t bytes);
    // Zero-copy pinned HostMem <-> Device DMA (avoids bounce memcpy & host page faults on multi-MB transfers).
    void upload_pinned_sync(const HostMem& host_src, uint64_t dev_dst, uint64_t bytes);
    void upload_pinned_batch_sync(std::span<const UploadSpan> pinned_ops);
    void download_pinned_sync(uint64_t dev_src, HostMem& host_dst, uint64_t bytes);
    void upload_batch_sync(std::span<const UploadSpan> ops);
    void download_batch_sync(std::span<const DownloadSpan> ops);
    // Bounded-footprint streaming pinned ring DMA (<= 16 MiB ping-pong pinned buffer, ideal for 100-512 MiB KV41!).
    void upload_batch_stream_sync(std::span<const UploadSpan> ops);
    void download_batch_stream_sync(std::span<const DownloadSpan> ops);

    // Upload all dirty patched ECBs across multiple DirectPlans in ONE batched PDMA sync.
    void flush_patches(std::span<DirectPlan* const> plans);

    // Asynchronous ECB patch upload on a dedicated PDMA stream (overlaps compute/HCCL!) + sync barrier.
    void reserve_async_patch_stage(size_t bytes);
    // Pure-CPU shadow staging (zero Synapse calls — safe on a dedicated worker thread when stage is pre-reserved!).
    void stage_patches_async(std::span<DirectPlan* const> plans);
    // Main-thread non-blocking PDMA submission for plans previously staged by stage_patches_async().
    void submit_staged_patches_async();
    void flush_patches_async(std::span<DirectPlan* const> plans);
    void sync_patches();

    // Same as flush_patches, plus one extra HBM upload (e.g., control block) in the same PDMA sync.
    void flush_patches_and_upload(std::span<DirectPlan* const> plans,
                                  uint64_t dst_addr,
                                  const void* src,
                                  size_t bytes);

    // Execute prepared DirectPlans back-to-back on-device via SM2 SOB -> Scheduler ARC MON_EXP_FENCE_UPDATE ->
    // FENCE_WAIT(63) pipelined 64 KiB command ring. Returns total elapsed us.
    double run_chain(std::span<DirectPlan* const> plans);

    // Wait for an asynchronously submitted DirectPlan (credit count returned by DirectPlan::submit_async()).
    void wait_async(uint64_t credits);

    // Map/unmap a host virtual memory region directly into the Gaudi2 PCIe device virtual address space.
    uint64_t map_host_pcie(void* host_ptr, uint64_t bytes) const;
    void unmap_host_pcie(uint64_t dev_va) const noexcept;

    // Pre-interleave an F32 weight scale vector [N] (N multiple of 64):
    //   - Every full 128-element chunk holds [even 64, odd 64], matching v_convert_bf16_to_f32_all_b lane order.
    //   - Any trailing 64-element half-chunk (e.g. TP4 shared_w13 I=576 = 4*128 + 64) stays linear for SW_LINEAR tail.
    static std::vector<float> interleave_f32_scales(std::span<const float> src);

    struct Impl;
    Impl& impl() { return *impl_; }
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

// A prepared sequence of MME and 24-TPC stages synchronized entirely in hardware via SM2 SOBs + monitors.
class DirectPlan {
public:
    explicit DirectPlan(DirectRuntime& rt, uint32_t init_mon = 0);
    ~DirectPlan();
    DirectPlan(const DirectPlan&) = delete;
    DirectPlan& operator=(const DirectPlan&) = delete;

    // Append an MME stage. If wait_sob >= 0, active engines wait on fence3 until sob_base + wait_sob >= wait_target.
    // All signaling descriptors increment sob_base + sig_sob (or chain/host SOB if sig_sob < 0).
    // Optional patch_tags {a, b, c0, c1}: tag >= 0 records dynamic 64-bit address patch locations.
    void add_mme(const MmeTemplate& tmpl,
                 uint64_t a,
                 uint64_t b,
                 uint64_t c0,
                 uint64_t c1 = 0,
                 int wait_sob = -1,
                 uint32_t wait_target = 0,
                 int sig_sob = -1,
                 std::array<int, 4> patch_tags = {-1, -1, -1, -1});

    // Run two independent single-engine GEMMs in parallel (engine 0 uses (a0,b0,c0), engine 1 uses (a1,b1,c1)),
    // replicating tmpl's engine-0 descriptor(s) onto both MME engines. Signals sig_sob twice per engine-0 signal.
    void add_mme_pair(const MmeTemplate& tmpl,
                      uint64_t a0,
                      uint64_t b0,
                      uint64_t c0,
                      uint64_t a1,
                      uint64_t b1,
                      uint64_t c1,
                      int wait_sob = -1,
                      uint32_t wait_target = 0,
                      int sig_sob = -1,
                      std::array<int, 4> patch0 = {-1, -1, -1, -1},
                      std::array<int, 4> patch1 = {-1, -1, -1, -1});

    // Append a 24-TPC stage splitting `grid_sizes[split_dim]` (starting at `split_base`) across `tpcs` engines.
    // `small_vlm`: -1 = auto-detect from ELF `.tpc_metadata[4]` (1 for HW-LUT kernels like direct_fp4_rgemv /
    // direct_engram_decode, 0 for LUT-free kernels), 0 = force Large-VLM (80 KiB), 1 = force Small-VLM (16 KiB + LUT).
    void add_tpc_grid(uint64_t isa,
                      std::span<const DirectTpcTensor> tensors,
                      std::span<const uint32_t> srfs,
                      std::array<uint32_t, 5> grid_sizes,
                      uint32_t split_dim,
                      uint32_t tpcs = 24,
                      int wait_sob = -1,
                      uint32_t wait_target = 0,
                      int sig_sob = -1,
                      uint32_t tpc_cmd = 0xf,
                      std::span<const int> tensor_patch_tags = {},
                      uint32_t split_base = 0,
                      std::span<const int> srf_patch_tags = {},
                      int small_vlm = -1);

    // Convenience wrapper splitting `rows` across `tpcs` engines along tid_dim_1 (tid_dim_0 = 1).
    void add_tpc(uint64_t isa,
                 std::span<const DirectTpcTensor> tensors,
                 std::span<const uint32_t> srfs,
                 uint32_t rows,
                 uint32_t tpcs = 24,
                 int wait_sob = -1,
                 uint32_t wait_target = 0,
                 int sig_sob = -1,
                 uint32_t tpc_cmd = 0xf,
                 std::span<const int> tensor_patch_tags = {},
                 std::span<const int> srf_patch_tags = {},
                 int small_vlm = -1);

    // Place this plan's static ECBs in device-mapped host RAM so patch_addr()/patch_srf() write in-place
    // with ZERO PDMA upload & ZERO stream sync. Must be called before prepare().
    void set_host_code(bool en);
    bool is_host_code() const;

    // Validate every QMAN packet, upload ECBs to hbm_shared (with optional readback check), and pre-configure monitors.
    void prepare();

    // Migrate ECB shadow into contiguous synHostMalloc pinned DMA memory for zero-copy async patching (0 memcpy!).
    void pin_shadow();

    // Retarget all MME/TPC descriptor base addresses tagged with `tag` directly inside ECB shadows.
    void patch_addr(int tag, uint64_t addr);
    void patch_hbm_addr(int tag, uint64_t addr) { patch_addr(tag, addr); }

    // Retarget all 32-bit TPC SRF values tagged with `tag` directly inside ECB shadows.
    void patch_srf(int tag, uint32_t val);

    // Execute the full prepared plan in ONE SCAL submission and wait for completion. Returns elapsed us.
    double run();

    // Submit the prepared plan asynchronously on the SCAL stream (non-blocking; pair with rt.wait_async(credits)).
    // When chain_next=true, arms hardware chain fence so the next submitted plan executes back-to-back on-device.
    uint64_t submit_async(bool chain_next = false);

    uint32_t host_credits() const;
    size_t stage_count() const;

    struct Impl;
    Impl& impl() { return *impl_; }
    const Impl& impl() const { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace ep4_direct
