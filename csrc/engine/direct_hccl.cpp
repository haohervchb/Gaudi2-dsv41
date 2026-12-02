// SPDX-License-Identifier: Apache-2.0
#include "direct_hccl.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace ep4_direct {

namespace {
inline void hccl_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}
}  // namespace

void hccl_check(hcclResult_t rc, const char* operation) {
    if (rc == hcclSuccess) return;
    const char* err = hcclGetErrorString(rc);
    const char* detail = hcclGetLastErrorMessage();
    std::string msg = std::string(operation) + ": " + (err ? err : "unknown") +
                      " (hcclResult " + std::to_string(int(rc)) + ")";
    if (detail && *detail) {
        msg += " [";
        msg += detail;
        msg += "]";
    }
    throw std::runtime_error(msg);
}

namespace {

double now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

void write_unique_id_atomic(const std::string& path, const hcclUniqueId& uid) {
    namespace fs = std::filesystem;
    const fs::path p(path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    const std::string tmp = path + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("ep4_direct hccl: failed to open rendezvous tmp file " + tmp);
    }
    const auto* ptr = reinterpret_cast<const char*>(&uid);
    size_t written = 0;
    while (written < sizeof(uid)) {
        const ssize_t n = ::write(fd, ptr + written, sizeof(uid) - written);
        if (n <= 0) {
            ::close(fd);
            ::unlink(tmp.c_str());
            throw std::runtime_error("ep4_direct hccl: failed writing rendezvous file " + tmp);
        }
        written += size_t(n);
    }
    ::fsync(fd);
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        throw std::runtime_error("ep4_direct hccl: failed renaming rendezvous file " + tmp + " -> " + path);
    }
}

hcclUniqueId read_unique_id_wait(const std::string& path, double timeout_sec) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(int64_t(timeout_sec * 1000.0));
    while (true) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0) {
            hcclUniqueId uid{};
            auto* ptr = reinterpret_cast<char*>(&uid);
            size_t got = 0;
            while (got < sizeof(uid)) {
                const ssize_t n = ::read(fd, ptr + got, sizeof(uid) - got);
                if (n <= 0) break;
                got += size_t(n);
            }
            ::close(fd);
            if (got == sizeof(uid) && uid.length > 0 && uid.length <= HCCL_UNIQUE_ID_MAX_BYTES) {
                return uid;
            }
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("ep4_direct hccl: timed out waiting for rendezvous file " + path);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

}  // namespace

DirectHcclBridge::DirectHcclBridge(synDeviceId dev_id,
                                   int rank,
                                   int world_size,
                                   const std::string& rendezvous_path,
                                   double timeout_sec)
    : dev_id_(dev_id), rank_(rank), world_size_(world_size) {
    if (world_size <= 0 || rank < 0 || rank >= world_size) {
        throw std::invalid_argument("ep4_direct hccl: invalid rank/world_size");
    }
    syn_check(synStreamCreateGeneric(&coll_stream_, dev_id_, 0), "ep4_direct hccl synStreamCreateGeneric");

    if (world_size_ == 1) {
        return;
    }

    if (rendezvous_path.empty()) {
        (void)synStreamDestroy(coll_stream_);
        coll_stream_ = nullptr;
        throw std::invalid_argument("ep4_direct hccl: rendezvous_path required when world_size > 1");
    }

    try {
        // Flush Gaudi2 HCL collective doorbell immediately on each hcclAllReduce call (faster small decode AND prefill).
        setenv("HCL_SUBMIT_THRESHOLD", "0", 0);
        hcclUniqueId uid{};
        if (rank_ == 0) {
            if (!std::getenv("HCCL_COMM_ID")) {
                setenv("HCCL_COMM_ID", "127.0.0.1:29600", 0);
            }
            hccl_check(hcclGetUniqueId(&uid), "hcclGetUniqueId");
            write_unique_id_atomic(rendezvous_path, uid);
        } else {
            uid = read_unique_id_wait(rendezvous_path, timeout_sec);
        }
        hccl_check(hcclCommInitRank(&comm_, world_size_, uid, rank_), "hcclCommInitRank");
        syn_check(synDeviceMalloc(dev_id_, 64, 0, 0, &barrier_buf_), "ep4_direct hccl barrier scratch malloc");
        syn_check(synMemsetD32Async(barrier_buf_, 0u, 1, coll_stream_), "ep4_direct hccl barrier scratch zero");
        sync();
    } catch (...) {
        if (barrier_buf_) {
            (void)synDeviceFree(dev_id_, barrier_buf_, 0);
            barrier_buf_ = 0;
        }
        if (comm_) {
            (void)hcclCommFinalize(comm_);
            (void)hcclCommDestroy(comm_);
            comm_ = nullptr;
        }
        if (coll_stream_) {
            (void)synStreamDestroy(coll_stream_);
            coll_stream_ = nullptr;
        }
        throw;
    }
}

DirectHcclBridge::~DirectHcclBridge() {
    if (coll_stream_) {
        (void)synStreamSynchronize(coll_stream_);
    }
    if (comm_) {
        (void)hcclCommFinalize(comm_);
        (void)hcclCommDestroy(comm_);
        comm_ = nullptr;
    }
    if (barrier_buf_) {
        (void)synDeviceFree(dev_id_, barrier_buf_, 0);
        barrier_buf_ = 0;
    }
    if (coll_stream_) {
        (void)synStreamDestroy(coll_stream_);
        coll_stream_ = nullptr;
    }
}

void DirectHcclBridge::sync() {
    if (!coll_stream_) return;
    static const uint64_t kSpinUs = []() -> uint64_t {
        const char* env = std::getenv("EP4_DIRECT_HCCL_SPIN_US");
        if (!env || !*env) return 5000u;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(env, &end, 10);
        return (end && end != env) ? static_cast<uint64_t>(v) : 5000u;
    }();
    if (kSpinUs > 0u) {
        synStatus st = synStreamQuery(coll_stream_);
        if (st == synSuccess) return;
        if (st != synBusy) {
            syn_check(st, "ep4_direct hccl synStreamQuery");
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(kSpinUs);
        uint32_t iters = 0u;
        while (true) {
            hccl_cpu_relax();
            st = synStreamQuery(coll_stream_);
            if (st == synSuccess) return;
            if (st != synBusy) {
                syn_check(st, "ep4_direct hccl synStreamQuery");
            }
            if ((++iters & 63u) == 0u && std::chrono::steady_clock::now() >= deadline) {
                break;
            }
        }
    }
    syn_check(synStreamSynchronize(coll_stream_), "ep4_direct hccl synStreamSynchronize");
}

void DirectHcclBridge::barrier() {
    if (world_size_ <= 1) return;
    // Gaudi2 HCL does not implement hcclBarrier (returns hcclInvalidUsage / 2);
    // synchronize all ranks via a 4-byte F32 AllReduce on a persistent scratch buffer.
    hccl_check(hcclAllReduce(reinterpret_cast<const void*>(barrier_buf_),
                             reinterpret_cast<void*>(barrier_buf_),
                             1,
                             hcclFloat32,
                             hcclSum,
                             comm_,
                             static_cast<void*>(coll_stream_)),
               "hcclAllReduce(barrier)");
    sync();
}

void DirectHcclBridge::all_reduce_bf16(uint64_t send_addr,
                                       uint64_t recv_addr,
                                       size_t count,
                                       bool sync_after,
                                       hcclRedOp_t op) {
    if (!count) return;
    if (world_size_ <= 1) {
        if (send_addr != recv_addr) {
            syn_check(synMemCopyAsync(coll_stream_, send_addr, count * 2, recv_addr, DRAM_TO_DRAM),
                      "ep4_direct hccl single-rank copy");
            if (sync_after) sync();
        }
        return;
    }
    hccl_check(hcclAllReduce(reinterpret_cast<const void*>(send_addr),
                             reinterpret_cast<void*>(recv_addr),
                             count,
                             hcclBfloat16,
                             op,
                             comm_,
                             static_cast<void*>(coll_stream_)),
               "hcclAllReduce(bf16)");
    if (sync_after) sync();
}

void DirectHcclBridge::all_reduce_f32(uint64_t send_addr,
                                      uint64_t recv_addr,
                                      size_t count,
                                      bool sync_after,
                                      hcclRedOp_t op) {
    if (!count) return;
    if (world_size_ <= 1) {
        if (send_addr != recv_addr) {
            syn_check(synMemCopyAsync(coll_stream_, send_addr, count * 4, recv_addr, DRAM_TO_DRAM),
                      "ep4_direct hccl single-rank copy f32");
            if (sync_after) sync();
        }
        return;
    }
    hccl_check(hcclAllReduce(reinterpret_cast<const void*>(send_addr),
                             reinterpret_cast<void*>(recv_addr),
                             count,
                             hcclFloat32,
                             op,
                             comm_,
                             static_cast<void*>(coll_stream_)),
               "hcclAllReduce(f32)");
    if (sync_after) sync();
}

void DirectHcclBridge::all_gather_bf16(uint64_t send_addr,
                                       uint64_t recv_addr,
                                       size_t send_count,
                                       bool sync_after) {
    if (!send_count) return;
    if (world_size_ <= 1) {
        if (send_addr != recv_addr) {
            syn_check(synMemCopyAsync(coll_stream_, send_addr, send_count * 2, recv_addr, DRAM_TO_DRAM),
                      "ep4_direct hccl single-rank all_gather copy");
            if (sync_after) sync();
        }
        return;
    }
    hccl_check(hcclAllGather(reinterpret_cast<const void*>(send_addr),
                             reinterpret_cast<void*>(recv_addr),
                             send_count,
                             hcclBfloat16,
                             comm_,
                             static_cast<void*>(coll_stream_)),
               "hcclAllGather(bf16)");
    if (sync_after) sync();
}

void DirectHcclBridge::all_gather_f32(uint64_t send_addr,
                                      uint64_t recv_addr,
                                      size_t send_count,
                                      bool sync_after) {
    if (!send_count) return;
    if (world_size_ <= 1) {
        if (send_addr != recv_addr) {
            syn_check(synMemCopyAsync(coll_stream_, send_addr, send_count * 4, recv_addr, DRAM_TO_DRAM),
                      "ep4_direct hccl single-rank all_gather f32 copy");
            if (sync_after) sync();
        }
        return;
    }
    hccl_check(hcclAllGather(reinterpret_cast<const void*>(send_addr),
                             reinterpret_cast<void*>(recv_addr),
                             send_count,
                             hcclFloat32,
                             comm_,
                             static_cast<void*>(coll_stream_)),
               "hcclAllGather(f32)");
    if (sync_after) sync();
}

void DirectHcclBridge::all_gather_i32(uint64_t send_addr,
                                      uint64_t recv_addr,
                                      size_t send_count,
                                      bool sync_after) {
    if (!send_count) return;
    if (world_size_ <= 1) {
        if (send_addr != recv_addr) {
            syn_check(synMemCopyAsync(coll_stream_, send_addr, send_count * 4, recv_addr, DRAM_TO_DRAM),
                      "ep4_direct hccl single-rank all_gather i32 copy");
            if (sync_after) sync();
        }
        return;
    }
    hccl_check(hcclAllGather(reinterpret_cast<const void*>(send_addr),
                             reinterpret_cast<void*>(recv_addr),
                             send_count,
                             hcclInt32,
                             comm_,
                             static_cast<void*>(coll_stream_)),
               "hcclAllGather(i32)");
    if (sync_after) sync();
}

void DirectHcclBridge::all_gather_u8(uint64_t send_addr,
                                     uint64_t recv_addr,
                                     size_t send_bytes,
                                     bool sync_after) {
    if (!send_bytes) return;
    if (world_size_ <= 1) {
        if (send_addr != recv_addr) {
            syn_check(synMemCopyAsync(coll_stream_, send_addr, send_bytes, recv_addr, DRAM_TO_DRAM),
                      "ep4_direct hccl single-rank all_gather u8 copy");
            if (sync_after) sync();
        }
        return;
    }
    if ((send_bytes & 1u) == 0u) {
        hccl_check(hcclAllGather(reinterpret_cast<const void*>(send_addr),
                                 reinterpret_cast<void*>(recv_addr),
                                 send_bytes / 2u,
                                 hcclBfloat16,
                                 comm_,
                                 static_cast<void*>(coll_stream_)),
                   "hcclAllGather(u8/bf16)");
    } else {
        hccl_check(hcclAllGather(reinterpret_cast<const void*>(send_addr),
                                 reinterpret_cast<void*>(recv_addr),
                                 send_bytes,
                                 hcclUint8,
                                 comm_,
                                 static_cast<void*>(coll_stream_)),
                   "hcclAllGather(u8)");
    }
    if (sync_after) sync();
}

void DirectHcclBridge::reduce_scatter_bf16(uint64_t send_addr,
                                           uint64_t recv_addr,
                                           size_t recv_count,
                                           bool sync_after,
                                           hcclRedOp_t op) {
    if (!recv_count) return;
    if (world_size_ <= 1) {
        if (send_addr != recv_addr) {
            syn_check(synMemCopyAsync(coll_stream_, send_addr, recv_count * 2, recv_addr, DRAM_TO_DRAM),
                      "ep4_direct hccl single-rank reduce_scatter copy");
            if (sync_after) sync();
        }
        return;
    }
    hccl_check(hcclReduceScatter(reinterpret_cast<const void*>(send_addr),
                                 reinterpret_cast<void*>(recv_addr),
                                 recv_count,
                                 hcclBfloat16,
                                 op,
                                 comm_,
                                 static_cast<void*>(coll_stream_)),
               "hcclReduceScatter(bf16)");
    if (sync_after) sync();
}

void DirectHcclBridge::broadcast_bf16(uint64_t send_addr,
                                      uint64_t recv_addr,
                                      size_t count,
                                      int root,
                                      bool sync_after) {
    if (!count) return;
    if (world_size_ <= 1) {
        if (send_addr != recv_addr) {
            syn_check(synMemCopyAsync(coll_stream_, send_addr, count * 2, recv_addr, DRAM_TO_DRAM),
                      "ep4_direct hccl single-rank broadcast copy");
            if (sync_after) sync();
        }
        return;
    }
    if (rank_ == root && send_addr != recv_addr) {
        syn_check(synMemCopyAsync(coll_stream_, send_addr, count * 2, recv_addr, DRAM_TO_DRAM),
                  "ep4_direct hccl root broadcast stage copy");
    }
    hccl_check(hcclBroadcast(reinterpret_cast<const void*>(recv_addr),
                             reinterpret_cast<void*>(recv_addr),
                             count,
                             hcclBfloat16,
                             root,
                             comm_,
                             static_cast<void*>(coll_stream_)),
               "hcclBroadcast(bf16)");
    if (sync_after) sync();
}

void DirectHcclBridge::broadcast_f32(uint64_t send_addr,
                                     uint64_t recv_addr,
                                     size_t count,
                                     int root,
                                     bool sync_after) {
    if (!count) return;
    if (world_size_ <= 1) {
        if (send_addr != recv_addr) {
            syn_check(synMemCopyAsync(coll_stream_, send_addr, count * 4, recv_addr, DRAM_TO_DRAM),
                      "ep4_direct hccl single-rank broadcast f32 copy");
            if (sync_after) sync();
        }
        return;
    }
    if (rank_ == root && send_addr != recv_addr) {
        syn_check(synMemCopyAsync(coll_stream_, send_addr, count * 4, recv_addr, DRAM_TO_DRAM),
                  "ep4_direct hccl root broadcast f32 stage copy");
    }
    hccl_check(hcclBroadcast(reinterpret_cast<const void*>(recv_addr),
                             reinterpret_cast<void*>(recv_addr),
                             count,
                             hcclFloat32,
                             root,
                             comm_,
                             static_cast<void*>(coll_stream_)),
               "hcclBroadcast(f32)");
    if (sync_after) sync();
}

void DirectHcclBridge::copy_d2d(uint64_t src_addr,
                                uint64_t dst_addr,
                                size_t nbytes,
                                bool sync_after) {
    if (!nbytes || src_addr == dst_addr) return;
    syn_check(synMemCopyAsync(coll_stream_, src_addr, nbytes, dst_addr, DRAM_TO_DRAM),
              "ep4_direct hccl copy_d2d");
    if (sync_after) sync();
}

double DirectHcclBridge::run_plan_and_all_reduce_bf16(DirectPlan& plan,
                                                      uint64_t send_addr,
                                                      uint64_t recv_addr,
                                                      size_t count,
                                                      hcclRedOp_t op) {
    const double t0 = now_us();
    (void)plan.run();
    all_reduce_bf16(send_addr, recv_addr, count, /*sync_after=*/true, op);
    return now_us() - t0;
}

double DirectHcclBridge::run_chain_and_all_reduce_bf16(DirectRuntime& rt,
                                                       std::span<DirectPlan* const> plans,
                                                       uint64_t send_addr,
                                                       uint64_t recv_addr,
                                                       size_t count,
                                                       hcclRedOp_t op) {
    const double t0 = now_us();
    (void)rt.run_chain(plans);
    all_reduce_bf16(send_addr, recv_addr, count, /*sync_after=*/true, op);
    return now_us() - t0;
}

}  // namespace ep4_direct
