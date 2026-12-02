/* SPDX-License-Identifier: Apache-2.0 */
/*
 * DeepSeek-V4.1-Flash Direct-SCAL C++20 Engine — Stable C ABI (`ep4_direct_c_api.h`)
 *
 * Bridges pure-C++20 Gaudi2 Direct-SCAL engine (`libep4_direct_engine.so`)
 * with `direct_pod_server.py` (Unix-socket `server/core/protocol.py` + Host-RAM LRU
 * Prefix Cache + CPU `PromptLookupDrafter` wide speculation).
 *
 * Strictly valid C11 and C++20; zero PyTorch/Python headers.
 */
#ifndef EP4_DIRECT_C_API_H
#define EP4_DIRECT_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EP4_DIRECT_ABI_VERSION 1u
#define EP4_DIRECT_MAX_SPEC_OUT 16u

typedef struct Ep4DirectEngine Ep4DirectEngine;

typedef enum Ep4DirectStatus {
    EP4_DIRECT_OK              =  0,
    EP4_DIRECT_ERR_INVALID_ARG = -1,
    EP4_DIRECT_ERR_OOM         = -2,
    EP4_DIRECT_ERR_SLOT_RANGE  = -3,
    EP4_DIRECT_ERR_IO          = -4,
    EP4_DIRECT_ERR_RUNTIME     = -5,
    EP4_DIRECT_ERR_HCCL        = -6,
    EP4_DIRECT_ERR_NOT_READY   = -7,
    EP4_DIRECT_ERR_BUF_SMALL   = -8
} Ep4DirectStatus;

typedef struct Ep4DirectConfig {
    uint32_t    struct_size;          /* Must equal sizeof(Ep4DirectConfig) */
    uint32_t    abi_version;          /* Must equal EP4_DIRECT_ABI_VERSION */
    uint32_t    rank;                 /* 0 .. world_size - 1 */
    uint32_t    world_size;           /* 4 for TP4 + EP4 */
    uint32_t    device_module_id;     /* Gaudi2 HLS module ID */
    uint32_t    max_batch;            /* Max concurrent decode slots (e.g. 32) */
    uint32_t    max_seq_len;          /* Max context tokens (e.g. 1048576) */
    uint32_t    max_draft_tokens;     /* Max speculative drafts per step (e.g. 15 -> S=16) */
    uint32_t    enable_hot_tp4;       /* 1 = enable pre-sliced Top-R Hot-Expert TP4 banks */
    uint32_t    enable_cp4_prefill;   /* 1 = enable CP4 long-context prefill (>= 16K) */
    uint32_t    flags;                /* Reserved (0) */
    uint32_t    reserved;             /* Reserved (0) */
    const char* pack_path;            /* Path to rank's `.ep4w` pack file */
    const char* desc_dir;             /* MME hardware descriptor template directory */
    const char* tpc_dirs;             /* Colon-separated TPC ELF `.o` search dirs */
    const char* engram_l1_json;       /* Optional `/dev/shm/dsv41_engram_l1.tbl.json` */
    const char* hccl_rendezvous;      /* Optional HCCL master `host:port` or unique-id file */
} Ep4DirectConfig;

#define EP4_DIRECT_SAMP_SKIP_DSPARK_NEXT (1u << 0)

typedef struct Ep4DirectSamplingParams {
    float    temperature;             /* 0.0f = greedy */
    float    top_p;                   /* (0.0f, 1.0f] */
    uint32_t top_k;                   /* 0 = disabled */
    uint32_t flags;                   /* Bitmask: EP4_DIRECT_SAMP_SKIP_DSPARK_NEXT */
    uint64_t seed;                    /* Per-request deterministic PRNG seed */
} Ep4DirectSamplingParams;

typedef struct Ep4DirectDecodeSlot {
    int32_t                 slot_id;        /* Active KV slot [0 .. max_batch - 1] */
    int32_t                 pos;            /* Absolute position of `anchor_token` */
    int32_t                 anchor_token;   /* Last accepted/prefilled token ID */
    int32_t                 n_draft;        /* 0..max_draft_tokens; 0 with draft_tokens==NULL => use DSpark */
    const int32_t*          draft_tokens;   /* Optional external drafts (e.g. PromptLookupDrafter); NULL => DSpark */
    Ep4DirectSamplingParams sampling;
} Ep4DirectDecodeSlot;

typedef struct Ep4DirectDecodeOut {
    int32_t slot_id;
    int32_t n_emitted;                                /* 1 .. n_draft + 1 (accepted drafts + bonus token) */
    int32_t n_accepted;                               /* 0 .. n_draft accepted draft tokens */
    int32_t next_n_draft;                             /* 0 .. EP4_DIRECT_MAX_SPEC_OUT next DSpark draft count */
    int32_t emitted_tokens[EP4_DIRECT_MAX_SPEC_OUT];
    int32_t next_draft_tokens[EP4_DIRECT_MAX_SPEC_OUT];
} Ep4DirectDecodeOut;

typedef struct Ep4DirectKvBlobMeta {
    uint64_t kv_nbytes;               /* Total serialized KV + K6 indexer + local window/compressor/MTP bytes */
    uint32_t end_pos;                 /* Token length represented by this KV snapshot (aligned to kv_align) */
    uint32_t kv_align;                /* Required position alignment (2 for DeepSeek-V4.1-Flash) */
    uint32_t flags;                   /* Bitmask: bit 0 = includes_engram_tail */
    uint32_t reserved;
} Ep4DirectKvBlobMeta;

typedef struct Ep4DirectStats {
    uint32_t vocab_size;
    uint32_t max_batch;
    uint32_t max_seq_len;
    uint32_t free_kv_blocks;
    uint32_t total_kv_blocks;
    uint32_t active_slots;
    uint64_t hbm_allocated_bytes;
    double   last_step_ms;
} Ep4DirectStats;

/*
 * Initialize one Direct-SCAL Gaudi2 rank engine from an `.ep4w` pack, build reusable
 * MME+TPC DirectPlans, and establish HCCL TP4+EP4 communicators.
 */
int ep4_direct_init(const Ep4DirectConfig* cfg, Ep4DirectEngine** out_engine);

/*
 * Prefill `token_ids[0 .. n_tokens)` into `slot_id` starting at `start_pos` (0 for cold
 * prefill, or `matched_tokens` immediately after `ep4_direct_kv_import` on a Prefix Cache hit!).
 * Writes the sampled first output token to `*out_first_token`. If `out_next_draft` and
 * `io_n_draft` are non-NULL, populates up to `*io_n_draft` initial DSpark draft tokens and
 * writes the actual count back into `*io_n_draft`.
 */
int ep4_direct_prefill(
    Ep4DirectEngine*               engine,
    int32_t                        slot_id,
    const int32_t*                 token_ids,
    uint32_t                       n_tokens,
    uint32_t                       start_pos,
    const Ep4DirectSamplingParams* sampling,
    int32_t*                       out_first_token,
    int32_t*                       out_next_draft,
    uint32_t*                      io_n_draft
);

/*
 * Run ONE lockstep speculative verify (+ optional on-device DSpark draft) step across
 * `n_slots` active decode slots. When `slots[i].draft_tokens != NULL`, verifies the caller's
 * external drafts (e.g. CPU `PromptLookupDrafter` wide chain S=12..16) and skips GPU DSpark draft.
 */
int ep4_direct_decode_step(
    Ep4DirectEngine*           engine,
    const Ep4DirectDecodeSlot* slots,
    uint32_t                   n_slots,
    Ep4DirectDecodeOut*        out_results
);

/*
 * Export packed KV + K6 indexer + sliding-window/compressor/MTP local state of `slot_id`
 * at `end_pos` into caller-owned host buffer `dst_buf` (capacity `dst_cap`) for Host-RAM Prefix Cache.
 * Calling with `dst_buf == NULL` queries required size in `out_meta->kv_nbytes` and returns EP4_DIRECT_OK.
 */
int ep4_direct_kv_export(
    Ep4DirectEngine*     engine,
    int32_t              slot_id,
    uint32_t             end_pos,
    void*                dst_buf,
    uint64_t             dst_cap,
    Ep4DirectKvBlobMeta* out_meta
);

/*
 * Restore a previously exported KV snapshot into `slot_id` so the immediately following
 * `ep4_direct_prefill(..., start_pos = meta->end_pos)` skips all cached prefix tokens!
 */
int ep4_direct_kv_import(
    Ep4DirectEngine*           engine,
    int32_t                    slot_id,
    const void*                src_buf,
    const Ep4DirectKvBlobMeta* meta
);

/* Release KV blocks and slot resources held by `slot_id`. */
int ep4_direct_free_slot(Ep4DirectEngine* engine, int32_t slot_id);

/* Query live engine/HBM/KV-block telemetry without blocking device execution. */
int ep4_direct_get_stats(Ep4DirectEngine* engine, Ep4DirectStats* out_stats);

/* Query per-slot KV token capacities (fills up to `max_slots` entries; writes actual count to `*out_n_slots`). */
int ep4_direct_get_slot_caps(
    const Ep4DirectEngine* engine,
    uint32_t*              out_caps,
    uint32_t               max_slots,
    uint32_t*              out_n_slots
);

/* Return last human-readable error message for this handle (empty string if none). */
const char* ep4_direct_last_error(const Ep4DirectEngine* engine);

/* Destroy engine, synchronize/release Direct-SCAL + HCCL resources, and free handle. */
int ep4_direct_destroy(Ep4DirectEngine* engine);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* EP4_DIRECT_C_API_H */
