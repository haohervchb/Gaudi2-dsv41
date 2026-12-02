// SPDX-License-Identifier: Apache-2.0
// Stable C11/C++20 ABI implementation (`libep4_direct_engine.so`) matching `csrc/engine/ep4_direct_c_api.h`.
#include "ep4_direct_c_api.h"
#include "dsv41_engine.hpp"

#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>

#define EP4_API __attribute__((visibility("default")))

struct Ep4DirectEngine {
    std::unique_ptr<ep4_direct::Dsv41FullEngine> impl;
    std::string last_error;
};

namespace {

thread_local std::string g_tls_last_error;

int translate_exception(Ep4DirectEngine* handle, const std::exception& e) {
    const std::string msg = e.what() ? std::string(e.what()) : std::string("unknown exception");
    g_tls_last_error = msg;
    if (handle) handle->last_error = msg;

    if (dynamic_cast<const std::bad_alloc*>(&e)) return EP4_DIRECT_ERR_OOM;
    if (dynamic_cast<const std::out_of_range*>(&e)) return EP4_DIRECT_ERR_SLOT_RANGE;
    if (dynamic_cast<const std::invalid_argument*>(&e)) return EP4_DIRECT_ERR_INVALID_ARG;
    if (msg.find("hccl") != std::string::npos || msg.find("HCCL") != std::string::npos) {
        return EP4_DIRECT_ERR_HCCL;
    }
    if (msg.find("open") != std::string::npos || msg.find("pread") != std::string::npos ||
        msg.find("mmap") != std::string::npos) {
        return EP4_DIRECT_ERR_IO;
    }
    return EP4_DIRECT_ERR_RUNTIME;
}

int set_err(Ep4DirectEngine* handle, int code, const char* msg) {
    g_tls_last_error = msg ? msg : "";
    if (handle) handle->last_error = g_tls_last_error;
    return code;
}

}  // namespace

extern "C" {

EP4_API int ep4_direct_init(const Ep4DirectConfig* cfg, Ep4DirectEngine** out_engine) {
    g_tls_last_error.clear();
    if (!cfg || !out_engine) {
        return set_err(nullptr, EP4_DIRECT_ERR_INVALID_ARG, "ep4_direct_init: cfg or out_engine is NULL");
    }
    *out_engine = nullptr;
    if (cfg->struct_size != sizeof(Ep4DirectConfig)) {
        return set_err(nullptr,
                       EP4_DIRECT_ERR_INVALID_ARG,
                       "ep4_direct_init: cfg->struct_size mismatch (ABI struct size mismatch)");
    }
    if (cfg->abi_version != EP4_DIRECT_ABI_VERSION) {
        return set_err(nullptr,
                       EP4_DIRECT_ERR_INVALID_ARG,
                       "ep4_direct_init: unsupported cfg->abi_version");
    }
    if (!cfg->pack_path || !*cfg->pack_path) {
        return set_err(nullptr, EP4_DIRECT_ERR_INVALID_ARG, "ep4_direct_init: pack_path is empty");
    }

    auto handle = std::make_unique<Ep4DirectEngine>();
    try {
        handle->impl = std::make_unique<ep4_direct::Dsv41FullEngine>(*cfg);
        *out_engine = handle.release();
        return EP4_DIRECT_OK;
    } catch (const std::exception& e) {
        return translate_exception(handle.get(), e);
    } catch (...) {
        return set_err(handle.get(), EP4_DIRECT_ERR_RUNTIME, "ep4_direct_init: unknown non-std exception");
    }
}

EP4_API int ep4_direct_prefill(Ep4DirectEngine* engine,
                               int32_t slot_id,
                               const int32_t* token_ids,
                               uint32_t n_tokens,
                               uint32_t start_pos,
                               const Ep4DirectSamplingParams* sampling,
                               int32_t* out_first_token,
                               int32_t* out_next_draft,
                               uint32_t* io_n_draft) {
    if (!engine || !engine->impl) {
        return set_err(engine, EP4_DIRECT_ERR_NOT_READY, "ep4_direct_prefill: engine not initialized");
    }
    engine->last_error.clear();
    try {
        engine->impl->prefill(
            slot_id, token_ids, n_tokens, start_pos, sampling, out_first_token, out_next_draft, io_n_draft);
        return EP4_DIRECT_OK;
    } catch (const std::exception& e) {
        return translate_exception(engine, e);
    } catch (...) {
        return set_err(engine, EP4_DIRECT_ERR_RUNTIME, "ep4_direct_prefill: unknown exception");
    }
}

EP4_API int ep4_direct_decode_step(Ep4DirectEngine* engine,
                                   const Ep4DirectDecodeSlot* slots,
                                   uint32_t n_slots,
                                   Ep4DirectDecodeOut* out_results) {
    if (!engine || !engine->impl) {
        return set_err(engine, EP4_DIRECT_ERR_NOT_READY, "ep4_direct_decode_step: engine not initialized");
    }
    engine->last_error.clear();
    try {
        engine->impl->decode_step(slots, n_slots, out_results);
        return EP4_DIRECT_OK;
    } catch (const std::exception& e) {
        return translate_exception(engine, e);
    } catch (...) {
        return set_err(engine, EP4_DIRECT_ERR_RUNTIME, "ep4_direct_decode_step: unknown exception");
    }
}

EP4_API int ep4_direct_kv_export(Ep4DirectEngine* engine,
                                 int32_t slot_id,
                                 uint32_t end_pos,
                                 void* dst_buf,
                                 uint64_t dst_cap,
                                 Ep4DirectKvBlobMeta* out_meta) {
    if (!engine || !engine->impl) {
        return set_err(engine, EP4_DIRECT_ERR_NOT_READY, "ep4_direct_kv_export: engine not initialized");
    }
    engine->last_error.clear();
    try {
        const uint64_t written = engine->impl->kv_export(slot_id, end_pos, dst_buf, dst_cap, out_meta);
        if (dst_buf != nullptr && written == 0 && out_meta && dst_cap < out_meta->kv_nbytes) {
            return set_err(engine, EP4_DIRECT_ERR_BUF_SMALL, "ep4_direct_kv_export: dst_cap < required kv_nbytes");
        }
        return EP4_DIRECT_OK;
    } catch (const std::exception& e) {
        return translate_exception(engine, e);
    } catch (...) {
        return set_err(engine, EP4_DIRECT_ERR_RUNTIME, "ep4_direct_kv_export: unknown exception");
    }
}

EP4_API int ep4_direct_kv_import(Ep4DirectEngine* engine,
                                 int32_t slot_id,
                                 const void* src_buf,
                                 const Ep4DirectKvBlobMeta* meta) {
    if (!engine || !engine->impl) {
        return set_err(engine, EP4_DIRECT_ERR_NOT_READY, "ep4_direct_kv_import: engine not initialized");
    }
    engine->last_error.clear();
    try {
        engine->impl->kv_import(slot_id, src_buf, meta);
        return EP4_DIRECT_OK;
    } catch (const std::exception& e) {
        return translate_exception(engine, e);
    } catch (...) {
        return set_err(engine, EP4_DIRECT_ERR_RUNTIME, "ep4_direct_kv_import: unknown exception");
    }
}

EP4_API int ep4_direct_free_slot(Ep4DirectEngine* engine, int32_t slot_id) {
    if (!engine || !engine->impl) {
        return set_err(engine, EP4_DIRECT_ERR_NOT_READY, "ep4_direct_free_slot: engine not initialized");
    }
    engine->last_error.clear();
    try {
        engine->impl->free_slot(slot_id);
        return EP4_DIRECT_OK;
    } catch (const std::exception& e) {
        return translate_exception(engine, e);
    } catch (...) {
        return set_err(engine, EP4_DIRECT_ERR_RUNTIME, "ep4_direct_free_slot: unknown exception");
    }
}

EP4_API int ep4_direct_get_stats(Ep4DirectEngine* engine, Ep4DirectStats* out_stats) {
    if (!engine || !engine->impl) {
        return set_err(engine, EP4_DIRECT_ERR_NOT_READY, "ep4_direct_get_stats: engine not initialized");
    }
    if (!out_stats) {
        return set_err(engine, EP4_DIRECT_ERR_INVALID_ARG, "ep4_direct_get_stats: out_stats is NULL");
    }
    engine->last_error.clear();
    try {
        *out_stats = engine->impl->get_stats();
        return EP4_DIRECT_OK;
    } catch (const std::exception& e) {
        return translate_exception(engine, e);
    } catch (...) {
        return set_err(engine, EP4_DIRECT_ERR_RUNTIME, "ep4_direct_get_stats: unknown exception");
    }
}

EP4_API int ep4_direct_get_slot_caps(const Ep4DirectEngine* engine,
                                     uint32_t* out_caps,
                                     uint32_t max_slots,
                                     uint32_t* out_n_slots) {
    if (!engine || !engine->impl) {
        return EP4_DIRECT_ERR_NOT_READY;
    }
    const uint32_t n = engine->impl->max_batch();
    if (out_n_slots) *out_n_slots = n;
    if (out_caps && max_slots > 0) {
        const uint32_t copy_n = n < max_slots ? n : max_slots;
        for (uint32_t s = 0; s < copy_n; ++s) {
            out_caps[s] = engine->impl->slot_kv_cap(static_cast<int32_t>(s));
        }
    }
    return EP4_DIRECT_OK;
}

EP4_API const char* ep4_direct_last_error(const Ep4DirectEngine* engine) {
    if (engine) return engine->last_error.c_str();
    return g_tls_last_error.c_str();
}

EP4_API void ep4_direct_print_profile(const Ep4DirectEngine* engine) {
    if (engine && engine->impl) {
        engine->impl->print_profile(stdout);
    }
}

EP4_API void ep4_direct_reset_profile(Ep4DirectEngine* engine) {
    if (engine && engine->impl) {
        engine->impl->reset_profile();
    }
}

EP4_API int ep4_direct_prefill_l0_diag(Ep4DirectEngine* engine, const int32_t* token_ids, uint32_t n_tokens) {
    if (engine && engine->impl && token_ids && n_tokens > 0) {
        return engine->impl->run_prefill_l0_diag(token_ids, n_tokens) ? 1 : 0;
    }
    return 0;
}

EP4_API int ep4_direct_destroy(Ep4DirectEngine* engine) {
    if (!engine) return EP4_DIRECT_OK;
    try {
        delete engine;
        return EP4_DIRECT_OK;
    } catch (const std::exception& e) {
        g_tls_last_error = e.what() ? e.what() : "ep4_direct_destroy exception";
        return EP4_DIRECT_ERR_RUNTIME;
    } catch (...) {
        g_tls_last_error = "ep4_direct_destroy unknown exception";
        return EP4_DIRECT_ERR_RUNTIME;
    }
}

}  // extern "C"
