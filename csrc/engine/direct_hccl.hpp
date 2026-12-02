// SPDX-License-Identifier: Apache-2.0
// 4-Card HCCL Collective Bridge for Direct-SCAL Execution on Gaudi2 (`csrc/engine/`).
// Uses file-based unique-ID rendezvous (hcclGetUniqueId + hcclCommInitRank) and executes collectives
// on a dedicated Synapse collective stream synchronized tightly with DirectPlan completion.
#pragma once

#include "direct_runtime.hpp"

#include <hccl.h>
#include <synapse_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace ep4_direct {

void hccl_check(hcclResult_t rc, const char* operation);

class DirectHcclBridge {
public:
    // Note: Caller MUST set INIT_HCCL_ON_ACQUIRE=true before synInitialize() and HCCL_COMM_ID=<ip:port> on rank 0
    // (or pass comm_id_hint) before constructing DirectHcclBridge.
    // File-based rendezvous: rank 0 generates hcclUniqueId and atomically writes `rendezvous_path`;
    // ranks 1..world-1 wait up to `timeout_sec` for `rendezvous_path` to appear.
    DirectHcclBridge(synDeviceId dev_id,
                     int rank,
                     int world_size,
                     const std::string& rendezvous_path,
                     double timeout_sec = 60.0);
    ~DirectHcclBridge();

    DirectHcclBridge(const DirectHcclBridge&) = delete;
    DirectHcclBridge& operator=(const DirectHcclBridge&) = delete;

    int rank() const { return rank_; }
    int world_size() const { return world_size_; }
    hcclComm_t comm() const { return comm_; }
    synStreamHandle stream() const { return coll_stream_; }

    void all_reduce_bf16(uint64_t send_addr,
                         uint64_t recv_addr,
                         size_t count,
                         bool sync_after = true,
                         hcclRedOp_t op = hcclSum);

    void all_reduce_f32(uint64_t send_addr,
                        uint64_t recv_addr,
                        size_t count,
                        bool sync_after = true,
                        hcclRedOp_t op = hcclSum);

    void all_gather_bf16(uint64_t send_addr,
                         uint64_t recv_addr,
                         size_t send_count,
                         bool sync_after = true);

    void all_gather_f32(uint64_t send_addr,
                        uint64_t recv_addr,
                        size_t send_count,
                        bool sync_after = true);

    void all_gather_i32(uint64_t send_addr,
                        uint64_t recv_addr,
                        size_t send_count,
                        bool sync_after = true);

    void all_gather_u8(uint64_t send_addr,
                       uint64_t recv_addr,
                       size_t send_bytes,
                       bool sync_after = true);

    void reduce_scatter_bf16(uint64_t send_addr,
                             uint64_t recv_addr,
                             size_t recv_count,
                             bool sync_after = true,
                             hcclRedOp_t op = hcclSum);

    void broadcast_bf16(uint64_t send_addr,
                        uint64_t recv_addr,
                        size_t count,
                        int root,
                        bool sync_after = true);

    void broadcast_f32(uint64_t send_addr,
                       uint64_t recv_addr,
                       size_t count,
                       int root,
                       bool sync_after = true);

    void copy_d2d(uint64_t src_addr,
                  uint64_t dst_addr,
                  size_t nbytes,
                  bool sync_after = true);

    void barrier();
    void sync();

    // Tight compute -> collective handoff:
    // Executes `plan.run()` (waits on SM2 host fence so HBM writes are globally coherent),
    // immediately dispatches `hcclAllReduce(bf16)` on `coll_stream_`, and syncs `coll_stream_`.
    // Returns total end-to-end elapsed microseconds.
    double run_plan_and_all_reduce_bf16(DirectPlan& plan,
                                        uint64_t send_addr,
                                        uint64_t recv_addr,
                                        size_t count,
                                        hcclRedOp_t op = hcclSum);

    double run_chain_and_all_reduce_bf16(DirectRuntime& rt,
                                         std::span<DirectPlan* const> plans,
                                         uint64_t send_addr,
                                         uint64_t recv_addr,
                                         size_t count,
                                         hcclRedOp_t op = hcclSum);

private:
    synDeviceId dev_id_ = 0;
    int rank_ = 0;
    int world_size_ = 1;
    synStreamHandle coll_stream_ = nullptr;
    hcclComm_t comm_ = nullptr;
    uint64_t barrier_buf_ = 0;
};

}  // namespace ep4_direct
