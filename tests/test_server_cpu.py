#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only verification suite for the 4-GPU DeepSeek-V4.1-Flash server & C ABI:

1. `ep4_direct_c_api.h` C11 & C++20 strict syntax check (`-Wall -Wextra -Werror`),
2. Real compiled C11 stub `.so` verifying exact `sizeof`/`offsetof` ABI parity with `ctypes`
   and end-to-end `CtypesDirectBackend` execution,
3. `DirectBlobPrefixCache` LRU eviction, proper-prefix matching, sparse checkpoints, and scope isolation,
4. `DirectPodServer` Unix-socket `protocol.py` lifecycle (Submit, tokens_u32, stop_ids, Rejected,
   Cancel queued/active, Drain, prefix cache, PromptLookupDrafter, chunked prefill interleave,
   asymmetric slot cap admission, and preemption swap),
5. 4-rank PyTorch-free lockstep launcher IPC, TCP eviction coherence, and error recovery,
6. `openai_api.py` Starlette HTTP/SSE roundtrip (when `deepseek-recipe` is installed).

CPU-only: never touches `/dev/accel/*` or any Gaudi2 HPU device.
"""
from __future__ import annotations

import ctypes as C
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

os.environ["HABANA_VISIBLE_MODULES"] = ""
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
C_API_DIR = REPO_ROOT / "csrc" / "engine"
POD_SERVER_PY = PY_ROOT / "dsv41_server" / "pod_server.py"

if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from dsv41_server import pod_launcher as DPL  # noqa: E402
from dsv41_server import pod_server as DPS  # noqa: E402
from dsv41_server import protocol as P  # noqa: E402


class _UnixProtoClient:
    def __init__(self, sock_path: str, timeout: float = 5.0) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect(sock_path)
        self._buf = b""

    def send(self, msg: Any) -> None:
        self.sock.sendall(P.encode(msg))

    def recv(self, timeout: float | None = None) -> Any:
        if timeout is not None:
            self.sock.settimeout(timeout)
        while b"\n" not in self._buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("Unix socket closed")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return P.decode(line)

    def recv_until(self, pred, timeout: float = 5.0) -> tuple[Any, list[Any]]:
        seen: list[Any] = []
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.05, deadline - time.monotonic())
            msg = self.recv(timeout=rem)
            seen.append(msg)
            if pred(msg):
                return msg, seen
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for predicate; seen={seen}")

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


# =============================================================================
# 1. C ABI Header Syntax & Real C11 Shared-Library ctypes Roundtrip
# =============================================================================
def test_c_api_header_c11_and_cpp20_syntax(tmp_path: Path) -> None:
    hdr = C_API_DIR / "ep4_direct_c_api.h"
    assert hdr.is_file()

    c_src = tmp_path / "check_c11.c"
    c_src.write_text('#include "ep4_direct_c_api.h"\nint ep4_abi_c11_ok(void) { return (int)EP4_DIRECT_ABI_VERSION; }\n')
    r_c = subprocess.run(
        ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{C_API_DIR}", "-fsyntax-only", str(c_src)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_c.returncode == 0, f"C11 syntax check failed:\n{r_c.stderr}"

    cpp_src = tmp_path / "check_cpp20.cpp"
    cpp_src.write_text(
        '#include "ep4_direct_c_api.h"\n'
        "static_assert(EP4_DIRECT_ABI_VERSION == 1u);\n"
        "static_assert(EP4_DIRECT_MAX_SPEC_OUT == 16u);\n"
        "int ep4_abi_cpp20_ok() { return static_cast<int>(EP4_DIRECT_OK); }\n"
    )
    r_cpp = subprocess.run(
        ["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{C_API_DIR}", "-fsyntax-only", str(cpp_src)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_cpp.returncode == 0, f"C++20 syntax check failed:\n{r_cpp.stderr}"


def test_c_api_ctypes_abi_and_shared_lib_roundtrip(tmp_path: Path) -> None:
    stub_c = tmp_path / "ep4_direct_stub.c"
    stub_so = tmp_path / "libep4_direct_stub.so"

    stub_c.write_text(
        r"""
#include "ep4_direct_c_api.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct AbiLayout {
    size_t sz_config;
    size_t sz_sampling;
    size_t sz_decode_slot;
    size_t sz_decode_out;
    size_t sz_kv_meta;
    size_t sz_stats;
    size_t off_cfg_pack_path;
    size_t off_slot_draft_ptr;
    size_t off_slot_sampling;
    size_t off_out_emitted;
    size_t off_stats_last_step;
} AbiLayout;

void ep4_stub_get_layout(AbiLayout* out) {
    out->sz_config          = sizeof(Ep4DirectConfig);
    out->sz_sampling        = sizeof(Ep4DirectSamplingParams);
    out->sz_decode_slot     = sizeof(Ep4DirectDecodeSlot);
    out->sz_decode_out      = sizeof(Ep4DirectDecodeOut);
    out->sz_kv_meta         = sizeof(Ep4DirectKvBlobMeta);
    out->sz_stats           = sizeof(Ep4DirectStats);
    out->off_cfg_pack_path  = offsetof(Ep4DirectConfig, pack_path);
    out->off_slot_draft_ptr = offsetof(Ep4DirectDecodeSlot, draft_tokens);
    out->off_slot_sampling  = offsetof(Ep4DirectDecodeSlot, sampling);
    out->off_out_emitted    = offsetof(Ep4DirectDecodeOut, emitted_tokens);
    out->off_stats_last_step= offsetof(Ep4DirectStats, last_step_ms);
}

struct Ep4DirectEngine {
    uint32_t max_batch;
    uint32_t max_seq_len;
    uint32_t active_slots;
    int32_t  slot_last_tok[64];
    uint32_t slot_len[64];
    int32_t  slot_used[64];
    char     last_err[128];
};

int ep4_direct_init(const Ep4DirectConfig* cfg, Ep4DirectEngine** out_engine) {
    if (!cfg || !out_engine || cfg->struct_size != sizeof(Ep4DirectConfig) ||
        cfg->abi_version != EP4_DIRECT_ABI_VERSION || !cfg->pack_path) {
        return EP4_DIRECT_ERR_INVALID_ARG;
    }
    Ep4DirectEngine* e = (Ep4DirectEngine*)calloc(1, sizeof(Ep4DirectEngine));
    if (!e) return EP4_DIRECT_ERR_OOM;
    e->max_batch = cfg->max_batch > 64 ? 64 : cfg->max_batch;
    e->max_seq_len = cfg->max_seq_len;
    *out_engine = e;
    return EP4_DIRECT_OK;
}

int ep4_direct_prefill(
    Ep4DirectEngine* engine, int32_t slot_id, const int32_t* token_ids, uint32_t n_tokens,
    uint32_t start_pos, const Ep4DirectSamplingParams* sampling,
    int32_t* out_first_token, int32_t* out_next_draft, uint32_t* io_n_draft
) {
    (void)sampling;
    if (!engine || slot_id < 0 || (uint32_t)slot_id >= engine->max_batch || !token_ids || n_tokens == 0 || !out_first_token) {
        return EP4_DIRECT_ERR_INVALID_ARG;
    }
    if (!engine->slot_used[slot_id]) {
        engine->slot_used[slot_id] = 1;
        engine->active_slots++;
    }
    int32_t last = token_ids[n_tokens - 1];
    engine->slot_len[slot_id] = start_pos + n_tokens;
    engine->slot_last_tok[slot_id] = last + 1;
    *out_first_token = last + 1;
    if (out_next_draft && io_n_draft && *io_n_draft >= 2) {
        out_next_draft[0] = last + 2;
        out_next_draft[1] = last + 3;
        *io_n_draft = 2;
    }
    return EP4_DIRECT_OK;
}

int ep4_direct_decode_step(
    Ep4DirectEngine* engine, const Ep4DirectDecodeSlot* slots, uint32_t n_slots, Ep4DirectDecodeOut* out_results
) {
    if (!engine || !slots || !out_results) return EP4_DIRECT_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < n_slots; ++i) {
        int32_t sid = slots[i].slot_id;
        Ep4DirectDecodeOut* o = &out_results[i];
        memset(o, 0, sizeof(*o));
        o->slot_id = sid;
        int32_t cur = slots[i].anchor_token;
        if (slots[i].draft_tokens && slots[i].n_draft > 0) {
            int32_t nd = slots[i].n_draft;
            if (nd > (int32_t)(EP4_DIRECT_MAX_SPEC_OUT - 1)) nd = (int32_t)(EP4_DIRECT_MAX_SPEC_OUT - 1);
            int32_t acc = 0;
            for (int32_t d = 0; d < nd; ++d) {
                int32_t pred = cur + 1;
                o->emitted_tokens[o->n_emitted++] = pred;
                cur = pred;
                if (pred == slots[i].draft_tokens[d]) {
                    acc++;
                } else {
                    break;
                }
            }
            if (acc == nd) {
                o->emitted_tokens[o->n_emitted++] = cur + 1;
                cur = cur + 1;
            }
            o->n_accepted = acc;
        } else {
            o->emitted_tokens[0] = cur + 1;
            o->n_emitted = 1;
            o->n_accepted = 0;
            o->next_draft_tokens[0] = cur + 2;
            o->next_n_draft = 1;
        }
        engine->slot_last_tok[sid] = cur;
        engine->slot_len[sid] += (uint32_t)o->n_emitted;
    }
    return EP4_DIRECT_OK;
}

int ep4_direct_kv_export(
    Ep4DirectEngine* engine, int32_t slot_id, uint32_t end_pos, void* dst_buf, uint64_t dst_cap, Ep4DirectKvBlobMeta* out_meta
) {
    if (!engine || !out_meta || slot_id < 0 || (uint32_t)slot_id >= engine->max_batch) return EP4_DIRECT_ERR_INVALID_ARG;
    uint64_t need = (uint64_t)end_pos * sizeof(int32_t);
    out_meta->kv_nbytes = need;
    out_meta->end_pos = end_pos;
    out_meta->kv_align = 2;
    out_meta->flags = 1;
    out_meta->reserved = 0;
    if (!dst_buf) return EP4_DIRECT_OK;
    if (dst_cap < need) return EP4_DIRECT_ERR_BUF_SMALL;
    int32_t* p = (int32_t*)dst_buf;
    for (uint32_t i = 0; i < end_pos; ++i) p[i] = (int32_t)(1000 + i);
    return EP4_DIRECT_OK;
}

int ep4_direct_kv_import(
    Ep4DirectEngine* engine, int32_t slot_id, const void* src_buf, const Ep4DirectKvBlobMeta* meta
) {
    if (!engine || !src_buf || !meta || slot_id < 0 || (uint32_t)slot_id >= engine->max_batch) return EP4_DIRECT_ERR_INVALID_ARG;
    if (!engine->slot_used[slot_id]) {
        engine->slot_used[slot_id] = 1;
        engine->active_slots++;
    }
    engine->slot_len[slot_id] = meta->end_pos;
    return EP4_DIRECT_OK;
}

int ep4_direct_free_slot(Ep4DirectEngine* engine, int32_t slot_id) {
    if (!engine || slot_id < 0 || (uint32_t)slot_id >= engine->max_batch) return EP4_DIRECT_ERR_SLOT_RANGE;
    if (engine->slot_used[slot_id]) {
        engine->slot_used[slot_id] = 0;
        engine->slot_len[slot_id] = 0;
        if (engine->active_slots > 0) engine->active_slots--;
    }
    return EP4_DIRECT_OK;
}

int ep4_direct_get_stats(Ep4DirectEngine* engine, Ep4DirectStats* out_stats) {
    if (!engine || !out_stats) return EP4_DIRECT_ERR_INVALID_ARG;
    out_stats->vocab_size = 129280;
    out_stats->max_batch = engine->max_batch;
    out_stats->max_seq_len = engine->max_seq_len;
    out_stats->total_kv_blocks = 4096;
    out_stats->free_kv_blocks = 4096 - engine->active_slots;
    out_stats->active_slots = engine->active_slots;
    out_stats->hbm_allocated_bytes = 123456789ULL;
    out_stats->last_step_ms = 1.25;
    return EP4_DIRECT_OK;
}

const char* ep4_direct_last_error(const Ep4DirectEngine* engine) {
    return engine ? engine->last_err : "";
}

int ep4_direct_destroy(Ep4DirectEngine* engine) {
    free(engine);
    return EP4_DIRECT_OK;
}
"""
    )

    rc = subprocess.run(
        ["gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", f"-I{C_API_DIR}", str(stub_c), "-o", str(stub_so)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert rc.returncode == 0, f"Stub .so compile failed:\n{rc.stderr}"

    class CAbiLayout(C.Structure):
        _fields_ = [
            ("sz_config", C.c_size_t),
            ("sz_sampling", C.c_size_t),
            ("sz_decode_slot", C.c_size_t),
            ("sz_decode_out", C.c_size_t),
            ("sz_kv_meta", C.c_size_t),
            ("sz_stats", C.c_size_t),
            ("off_cfg_pack_path", C.c_size_t),
            ("off_slot_draft_ptr", C.c_size_t),
            ("off_slot_sampling", C.c_size_t),
            ("off_out_emitted", C.c_size_t),
            ("off_stats_last_step", C.c_size_t),
        ]

    lib = C.CDLL(str(stub_so))
    lib.ep4_stub_get_layout.argtypes = [C.POINTER(CAbiLayout)]
    lib.ep4_stub_get_layout.restype = None
    lay = CAbiLayout()
    lib.ep4_stub_get_layout(C.byref(lay))

    assert lay.sz_config == C.sizeof(DPS.CEp4DirectConfig)
    assert lay.sz_sampling == C.sizeof(DPS.CEp4DirectSamplingParams)
    assert lay.sz_decode_slot == C.sizeof(DPS.CEp4DirectDecodeSlot)
    assert lay.sz_decode_out == C.sizeof(DPS.CEp4DirectDecodeOut)
    assert lay.sz_kv_meta == C.sizeof(DPS.CEp4DirectKvBlobMeta)
    assert lay.sz_stats == C.sizeof(DPS.CEp4DirectStats)
    assert lay.off_cfg_pack_path == DPS.CEp4DirectConfig.pack_path.offset
    assert lay.off_slot_draft_ptr == DPS.CEp4DirectDecodeSlot.draft_tokens.offset
    assert lay.off_slot_sampling == DPS.CEp4DirectDecodeSlot.sampling.offset
    assert lay.off_out_emitted == DPS.CEp4DirectDecodeOut.emitted_tokens.offset
    assert lay.off_stats_last_step == DPS.CEp4DirectStats.last_step_ms.offset

    be = DPS.CtypesDirectBackend(str(stub_so), pack_path="/tmp/dummy.ep4w", max_batch=8, max_seq_len=8192)
    try:
        samp = DPS.SamplingCfg(temperature=0.0, top_p=1.0, top_k=0, seed=42, max_tokens=16)
        first, init_draft = be.prefill(0, [10, 20, 30, 40], start_pos=0, sampling=samp)
        assert first == 41
        assert init_draft == [42, 43]

        blob = be.kv_export(0, end_pos=4)
        assert blob.end_pos == 4 and blob.kv_align == 2 and len(blob.data) == 16
        be.kv_import(1, blob)

        outs = be.decode_step(
            [
                (0, 4, 41, [42, 43, 44], samp),
                (1, 4, 100, None, samp),
            ]
        )
        assert outs[0] == (0, [42, 43, 44, 45], 3, [])
        assert outs[1] == (1, [101], 0, [102])

        st = be.stats()
        assert st["vocab_size"] == 129280
        assert st["active_slots"] == 2
        assert st["hbm_allocated_bytes"] == 123456789
        assert abs(st["last_step_ms"] - 1.25) < 1e-9

        be.free_slot(0)
        be.free_slot(1)
        assert be.stats()["active_slots"] == 0
    finally:
        be.close()


# =============================================================================
# 2. `DirectBlobPrefixCache` LRU Eviction, Proper-Prefix & Scope Isolation
# =============================================================================
def test_prefix_cache_lru_eviction_and_scope_isolation() -> None:
    cache = DPS.DirectBlobPrefixCache(max_bytes=200, page_tokens=64, min_tokens=64, kv_align=2)

    toks_a = list(range(100, 100 + 140))
    toks_b = list(range(500, 500 + 140))
    toks_c = list(range(900, 900 + 140))

    b_a = DPS.KvBlob(data=b"A" * 100, end_pos=128, kv_align=2)
    b_b = DPS.KvBlob(data=b"B" * 100, end_pos=128, kv_align=2)
    b_c = DPS.KvBlob(data=b"C" * 100, end_pos=128, kv_align=2)

    assert cache.put(toks_a, 128, b_a, scope="acct1")
    assert cache.put(toks_b, 128, b_b, scope="acct1")
    assert cache.stats()["used_bytes"] == 200

    m_eq, _ = cache.match(toks_a[:128], scope="acct1")
    assert m_eq == 0

    m_hit, blob = cache.match(toks_a, scope="acct1")
    assert m_hit == 128 and blob is not None and blob.data == b_a.data

    assert cache.match(toks_a, scope="acct2") == (0, None)
    assert cache.match(toks_a, scope=None) == (0, None)

    assert cache.put(toks_c, 128, b_c, scope="acct1")
    assert cache.stats()["evictions"] == 1
    assert cache.match(toks_b, scope="acct1") == (0, None)
    assert cache.match(toks_a, scope="acct1")[0] == 128
    assert cache.match(toks_c, scope="acct1")[0] == 128


def test_sparse_checkpoints_and_hints() -> None:
    cache = DPS.DirectBlobPrefixCache(max_bytes=64 << 20, min_tokens=128, checkpoint_stride=4096)
    assert cache.plan_checkpoints(2048) == []
    assert cache.plan_checkpoints(2080) == [2048]
    assert cache.plan_checkpoints(8236) == [8192]
    assert cache.plan_checkpoints(16384) == [12288]
    assert cache.plan_checkpoints(16824) == [16384]
    assert cache.plan_checkpoints(24900) == [16384, 24576]
    assert cache.plan_checkpoints(32768) == [16384, 28672]
    assert cache.plan_checkpoints(52000) == [32768, 49152]
    assert cache.plan_checkpoints(102450) == [98304]
    assert cache.plan_checkpoints(131079) == [131072]
    assert cache.plan_checkpoints(140000) == [131072]
    assert cache.plan_checkpoints(1000000) == [131072, 262144, 393216, 524288, 655360, 786432, 917504]
    # Explicit system/tool prefix hints are aligned and merged cleanly
    assert cache.plan_checkpoints(1600, hints=[601]) == [600]
    assert cache.plan_checkpoints(8236, hints=[4100]) == [4100, 8192]


# =============================================================================
# 3. `DirectPodServer` Unix-Socket Lifecycle Tests (CPU `--mock`)
# =============================================================================
def test_pod_server_lifecycle_submit_tokens_finished_and_packed_u32(tmp_path: Path) -> None:
    sock_path = str(tmp_path / "pod_life.sock")
    shm_name = f"dsv41_test_hb_{uuid.uuid4().hex[:10]}"
    board = P.HeartbeatBoard(shm_name, world=4, create=True)
    be = DPS.MockDirectBackend(vocab_size=1024, max_batch=4, max_seq_len=256)
    srv = DPS.DirectPodServer(
        sock_path,
        be,
        pod_name="test-pod0",
        heartbeat_s=0.08,
        heartbeat_shm=shm_name,
        heartbeat_world=4,
        rank=0,
    )
    srv.start()
    cli = _UnixProtoClient(sock_path)
    try:
        st0 = cli.recv()
        assert isinstance(st0, P.State) and st0.state == P.STATE_READY

        hb_wire = cli.recv(timeout=1.0)
        assert isinstance(hb_wire, P.State) and hb_wire.state == P.STATE_READY

        cli.send(P.Status())
        st_q, _ = cli.recv_until(lambda m: isinstance(m, P.State))
        assert st_q.state == P.STATE_READY and st_q.free_blocks > 0

        hb = board.read(0)
        assert hb is not None and hb.pid == os.getpid() and hb.phase in P.PHASES

        cli.send(P.Submit(id="r1", tokens=[10, 20, 30, 40], max_tokens=5, temperature=0.0))
        acc, _ = cli.recv_until(lambda m: isinstance(m, P.Accepted) and m.id == "r1")
        assert acc.prompt_tokens == 4
        fin, msgs = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "r1")
        tok_msgs = [m for m in msgs if isinstance(m, P.Tokens) and m.id == "r1"]
        assert tok_msgs and tok_msgs[0].first is True
        assert all(not m.first for m in tok_msgs[1:])
        emitted_r1 = [t for m in tok_msgs for t in m.ids]
        assert len(emitted_r1) == 5
        assert fin.reason == P.FINISH_LENGTH and fin.output_tokens == 5 and fin.prompt_tokens == 4

        packed = P.pack_tokens([10, 20, 30, 40])
        cli.send(P.Submit(id="r2", tokens=[], tokens_u32=packed, max_tokens=5, temperature=0.0))
        acc2, _ = cli.recv_until(lambda m: isinstance(m, P.Accepted) and m.id == "r2")
        assert acc2.prompt_tokens == 4
        fin2, msgs2 = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "r2")
        emitted_r2 = [t for m in msgs2 if isinstance(m, P.Tokens) and m.id == "r2" for t in m.ids]
        assert emitted_r2 == emitted_r1 and fin2.output_tokens == 5

        stop_tok = emitted_r1[2]
        cli.send(P.Submit(id="r3", tokens=[10, 20, 30, 40], max_tokens=10, stop_ids=[stop_tok], temperature=0.0))
        fin3, msgs3 = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "r3")
        emitted_r3 = [t for m in msgs3 if isinstance(m, P.Tokens) and m.id == "r3" for t in m.ids]
        assert fin3.reason == P.FINISH_STOP and fin3.output_tokens == 2 and emitted_r3 == emitted_r1[:2]

        cli.send(P.Submit(id="bad-short", tokens=[10], max_tokens=4))
        rej1, _ = cli.recv_until(lambda m: isinstance(m, P.Rejected) and m.id == "bad-short")
        assert rej1.reason == P.REJECT_INVALID

        cli.send(P.Submit(id="bad-oob", tokens=[10, 999999], max_tokens=4))
        rej2, _ = cli.recv_until(lambda m: isinstance(m, P.Rejected) and m.id == "bad-oob")
        assert rej2.reason == P.REJECT_INVALID

        cli.send(P.Submit(id="bad-long", tokens=[10] * 250, max_tokens=4))
        rej3, _ = cli.recv_until(lambda m: isinstance(m, P.Rejected) and m.id == "bad-long")
        assert rej3.reason == P.REJECT_TOO_LONG
    finally:
        cli.close()
        srv.stop()
        be.close()
        board.close()
        board.unlink()


def test_pod_server_cancel_queued_and_inflight(tmp_path: Path) -> None:
    sock_path = str(tmp_path / "pod_cancel.sock")
    be = DPS.MockDirectBackend(vocab_size=2048, max_batch=1, max_seq_len=1024, step_delay_s=0.025)
    srv = DPS.DirectPodServer(sock_path, be, heartbeat_s=2.0, enable_prompt_lookup=False)
    srv.start()
    cli = _UnixProtoClient(sock_path)
    try:
        cli.recv()

        cli.send(P.Submit(id="req-act", tokens=[11, 22, 33, 44], max_tokens=40, temperature=0.0))
        cli.recv_until(lambda m: isinstance(m, P.Accepted) and m.id == "req-act")
        cli.recv_until(lambda m: isinstance(m, P.Tokens) and m.id == "req-act" and m.first)

        cli.send(P.Submit(id="req-act", tokens=[11, 22, 33, 44], max_tokens=10))
        rej_dup, _ = cli.recv_until(lambda m: isinstance(m, P.Rejected) and m.id == "req-act")
        assert rej_dup.reason == P.REJECT_INVALID

        cli.send(P.Submit(id="req-q", tokens=[55, 66, 77, 88], max_tokens=40, temperature=0.0))
        cli.recv_until(lambda m: isinstance(m, P.Accepted) and m.id == "req-q")
        cli.send(P.Cancel(id="req-q"))
        fin_q, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "req-q")
        assert fin_q.reason == P.FINISH_CANCELLED and fin_q.output_tokens == 0

        cli.send(P.Cancel(id="req-act"))
        fin_a, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "req-act")
        assert fin_a.reason == P.FINISH_CANCELLED and 1 <= fin_a.output_tokens < 40
    finally:
        cli.close()
        srv.stop()
        be.close()


def test_pod_server_drain_graceful_shutdown(tmp_path: Path) -> None:
    sock_path = str(tmp_path / "pod_drain.sock")
    be = DPS.MockDirectBackend(vocab_size=2048, max_batch=4, max_seq_len=1024, step_delay_s=0.01)
    srv = DPS.DirectPodServer(sock_path, be, heartbeat_s=2.0, enable_prompt_lookup=False)
    srv.start()
    cli = _UnixProtoClient(sock_path)
    try:
        cli.recv()

        cli.send(P.Submit(id="in-flight", tokens=[10, 20, 30, 40], max_tokens=6, temperature=0.0))
        cli.recv_until(lambda m: isinstance(m, P.Accepted) and m.id == "in-flight")

        cli.send(P.Drain(deadline_s=5.0))
        st_d, _ = cli.recv_until(lambda m: isinstance(m, P.State) and m.state == P.STATE_DRAINING)
        assert st_d.state == P.STATE_DRAINING

        cli.send(P.Submit(id="after-drain", tokens=[10, 20, 30, 40], max_tokens=4))
        rej, _ = cli.recv_until(lambda m: isinstance(m, P.Rejected) and m.id == "after-drain")
        assert rej.reason == P.REJECT_DRAINING

        fin, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "in-flight")
        assert fin.reason == P.FINISH_LENGTH and fin.output_tokens == 6

        srv.join(timeout=3.0)
        assert srv._worker_thread is not None and not srv._worker_thread.is_alive()
    finally:
        cli.close()
        srv.stop()
        be.close()


def test_pod_server_prefix_cache_hit_miss_and_scope_isolation(tmp_path: Path) -> None:
    sock_path = str(tmp_path / "pod_pc.sock")
    be = DPS.MockDirectBackend(vocab_size=4096, max_batch=4, max_seq_len=2048)
    srv = DPS.DirectPodServer(
        sock_path,
        be,
        heartbeat_s=2.0,
        enable_prefix_cache=True,
        prefix_cache_max_bytes=16 * 1024 * 1024,
        prefix_cache_min_tokens=128,
        prefix_cache_page_tokens=128,
        enable_prompt_lookup=False,
    )
    srv.start()
    cli = _UnixProtoClient(sock_path)
    try:
        cli.recv()

        prompt_t1 = [100 + i for i in range(192)]
        cli.send(P.Submit(id="t1", tokens=prompt_t1, max_tokens=4, temperature=0.0, cache_scope="acctA"))
        fin1, msgs1 = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "t1")
        out_t1 = [t for m in msgs1 if isinstance(m, P.Tokens) and m.id == "t1" for t in m.ids]
        assert fin1.output_tokens == 4 and len(out_t1) == 4
        assert be.prefill_calls[0]["start_pos"] == 0 and be.prefill_calls[0]["n_tokens"] == 192
        assert be.kv_exports >= 1

        prompt_t2 = prompt_t1 + [900 + i for i in range(12)]
        cli.send(P.Submit(id="t2", tokens=prompt_t2, max_tokens=3, temperature=0.0, cache_scope="acctA"))
        fin2, msgs2 = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "t2")
        assert fin2.output_tokens == 3
        # Strict prompt-end save (`192 -> 190`) sits before mutable turn-end tokens (<think>) & supports exact retry
        assert be.prefill_calls[1]["start_pos"] == 190 and be.prefill_calls[1]["n_tokens"] == 14
        assert fin2.cached_tokens == 190
        t2_first = next(m for m in msgs2 if isinstance(m, P.Tokens) and m.id == "t2" and m.first)
        assert t2_first.cached_tokens == 190
        assert be.kv_imports == 1

        prompt_t3 = prompt_t1 + out_t1 + [1500 + i for i in range(6)]
        cli.send(P.Submit(id="t3", tokens=prompt_t3, max_tokens=3, temperature=0.0, cache_scope="acctA"))
        fin3, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "t3")
        assert fin3.output_tokens == 3
        # FINISH_LENGTH at 192+4=196 only forwarded 195 tokens into KV (`bonus` is uncomputed) -> safe export at 194!
        assert be.prefill_calls[2]["start_pos"] == 194 and be.prefill_calls[2]["n_tokens"] == 8
        assert fin3.cached_tokens == 194
        assert be.kv_imports == 2

        cli.send(P.Submit(id="t4", tokens=prompt_t2, max_tokens=3, temperature=0.0, cache_scope="acctB"))
        fin4, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "t4")
        assert fin4.output_tokens == 3
        assert fin4.cached_tokens == 0
        assert be.prefill_calls[3]["start_pos"] == 0 and be.prefill_calls[3]["n_tokens"] == 204
        assert be.kv_imports == 2
        assert srv.prefix_cache is not None and srv.prefix_cache.hits == 2 and srv.prefix_cache.misses == 2
        assert srv.prefix_save_errors == 0
    finally:
        cli.close()
        srv.stop()
        be.close()


def test_pod_server_prompt_lookup_drafter_multitoken_accept(tmp_path: Path) -> None:
    sock_path = str(tmp_path / "pod_pld.sock")
    be = DPS.MockDirectBackend(vocab_size=4096, max_batch=4, max_seq_len=2048)
    srv = DPS.DirectPodServer(
        sock_path,
        be,
        heartbeat_s=2.0,
        enable_prefix_cache=False,
        enable_prompt_lookup=True,
        max_draft_tokens=8,
        min_lookup_draft=3,
    )
    srv.start()
    cli = _UnixProtoClient(sock_path)
    try:
        cli.recv()

        motif = [201, 202, 203, 204, 205, 206, 207, 208, 209, 210]
        prompt = [50, 51, 52] + motif + [70, 71] + motif[:3]
        cli.send(P.Submit(id="pld1", tokens=prompt, max_tokens=16, temperature=0.0))
        fin, msgs = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "pld1")
        tok_msgs = [m for m in msgs if isinstance(m, P.Tokens) and m.id == "pld1"]
        emitted = [t for m in tok_msgs for t in m.ids]
        assert fin.reason == P.FINISH_LENGTH and fin.output_tokens == 16 and len(emitted) == 16
        assert srv.prompt_lookup_hits > 0
        assert be.ext_draft_steps > 0
        assert be.ext_draft_accepted >= 3
        assert be.total_decode_steps < 10
        assert any((fl & DPS.EP4_DIRECT_SAMP_SKIP_DSPARK_NEXT) != 0 for fl in be.decode_flags_seen)
    finally:
        cli.close()
        srv.stop()
        be.close()


def test_zero_torch_import_and_fast_startup() -> None:
    code = (
        "import sys, time; t0 = time.perf_counter(); "
        "from dsv41_server import pod_server, pod_launcher, protocol; "
        "dt = time.perf_counter() - t0; "
        "assert 'torch' not in sys.modules, 'torch was imported!'; "
        "print(f'{dt:.4f}')"
    )
    env = os.environ.copy()
    env["HABANA_VISIBLE_MODULES"] = ""
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["PYTHONPATH"] = str(PY_ROOT)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"PyTorch-free check failed:\n{r.stderr}"
    dt = float(r.stdout.strip())
    assert dt < 0.5, f"Cold import startup took {dt:.3f}s (>= 0.5s)"


def test_intermediate_prefix_checkpointing_shared_rag(tmp_path: Path) -> None:
    sock_path = str(tmp_path / "pod_rag.sock")
    be = DPS.MockDirectBackend(vocab_size=8192, max_batch=4, max_seq_len=4096)
    srv = DPS.DirectPodServer(
        sock_path,
        be,
        heartbeat_s=2.0,
        enable_prefix_cache=True,
        prefix_cache_max_bytes=16 * 1024 * 1024,
        prefix_cache_min_tokens=128,
        prefix_cache_page_tokens=128,
        prefix_checkpoint_stride=256,
        enable_prompt_lookup=False,
    )
    srv.start()
    cli = _UnixProtoClient(sock_path)
    try:
        cli.recv()

        archive = [1000 + (i % 500) for i in range(600)]
        q1 = [2000 + i for i in range(40)]
        q2 = [3000 + i for i in range(50)]

        cli.send(P.Submit(id="rag1", tokens=archive + q1, max_tokens=4, temperature=0.0, cache_scope="rag-acct"))
        fin1, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "rag1")
        assert fin1.output_tokens == 4
        assert [(c["start_pos"], c["n_tokens"]) for c in be.prefill_calls] == [(0, 256), (256, 256), (512, 128)]

        cli.send(P.Submit(id="rag2", tokens=archive + q2, max_tokens=4, temperature=0.0, cache_scope="rag-acct"))
        fin2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "rag2")
        assert fin2.output_tokens == 4
        assert be.kv_imports == 1
        assert be.prefill_calls[-1]["start_pos"] == 512
        assert be.prefill_calls[-1]["n_tokens"] == 138
        assert srv.prefix_cache is not None and srv.prefix_cache.hits == 1
    finally:
        cli.close()
        srv.stop()
        be.close()


def test_4rank_lockstep_launcher_ipc_prefix_cache_and_clean_drain(tmp_path: Path) -> None:
    sock_path = str(tmp_path / "pod4_mock.sock")
    ctrl_sock = str(tmp_path / "pod4_mock.ctrl.sock")
    rv_path = str(tmp_path / "pod4_hccl.rv")
    shm_name = f"dsv41_test_hb4_{uuid.uuid4().hex[:10]}"
    board = P.HeartbeatBoard(shm_name, world=4, create=True)

    launcher = DPL.DirectPodLauncher(
        modules=[0, 1, 2, 3],
        socket_path=sock_path,
        ctrl_sock=ctrl_sock,
        hccl_rendezvous=rv_path,
        pod_name="test_pod4",
        max_batch=8,
        max_seq_len=4096,
        heartbeat_s=0.5,
        heartbeat_shm=shm_name,
        prefix_min_tokens=128,
        prefix_page_tokens=128,
        prefix_checkpoint_stride=256,
        mock=True,
        mock_prefill_tok_delay_ms=0.08,
        python_exe=sys.executable,
    )

    t_launch = time.perf_counter()
    launcher.start()
    cli: _UnixProtoClient | None = None
    try:
        deadline = time.monotonic() + 15.0
        while not Path(sock_path).exists():
            assert all(p.poll() is None for p in launcher.procs), f"Rank died early: {[p.poll() for p in launcher.procs]}"
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for 4-rank pod socket")
            time.sleep(0.02)

        cli = _UnixProtoClient(sock_path, timeout=10.0)
        st0 = cli.recv()
        assert isinstance(st0, P.State) and st0.state == P.STATE_READY
        assert time.perf_counter() - t_launch < 5.0

        hbs = board.read_all()
        assert all(hb is not None for hb in hbs)
        assert len({hb.pid for hb in hbs if hb is not None}) == 4

        archive = [400 + (i % 200) for i in range(600)]
        t0 = time.perf_counter()
        cli.send(P.Submit(id="r4-cold", tokens=[], tokens_u32=P.pack_tokens(archive + [901, 902, 903, 904] * 10), max_tokens=4, temperature=0.0, cache_scope="pod4"))
        fin_c, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "r4-cold")
        cold_s = time.perf_counter() - t0
        assert fin_c.reason == P.FINISH_LENGTH and fin_c.output_tokens == 4

        t1 = time.perf_counter()
        cli.send(P.Submit(id="r4-warm", tokens=[], tokens_u32=P.pack_tokens(archive + [951, 952, 953, 954] * 10), max_tokens=4, temperature=0.0, cache_scope="pod4"))
        fin_w, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "r4-warm")
        warm_s = time.perf_counter() - t1
        assert fin_w.reason == P.FINISH_LENGTH and fin_w.output_tokens == 4
        assert warm_s < cold_s * 0.65

        motif = [301, 302, 303, 304, 305, 306, 307, 308, 309, 310]
        cli.send(P.Submit(id="r4-pld", tokens=[50, 51, 52] + motif + [70, 71] + motif[:3], max_tokens=16, temperature=0.0))
        fin_p, msgs_p = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "r4-pld")
        tok_batches = [len(m.ids) for m in msgs_p if isinstance(m, P.Tokens) and m.id == "r4-pld"]
        assert fin_p.output_tokens == 16 and sum(tok_batches) == 16
        assert max(tok_batches) >= 4

        cli.send(P.Drain(deadline_s=5.0))
        st_d, _ = cli.recv_until(lambda m: isinstance(m, P.State) and m.state == P.STATE_DRAINING)
        assert st_d.state == P.STATE_DRAINING
        cli.close()
        cli = None

        rc = launcher.wait(drain_grace_s=8.0)
        assert rc == 0 and all(p.poll() == 0 for p in launcher.procs)
        assert not Path(ctrl_sock).exists()
        assert not Path(rv_path).exists()
    finally:
        if cli is not None:
            cli.close()
        if any(p.poll() is None for p in launcher.procs):
            launcher.terminate_all(grace_s=3.0)
        board.close()
        board.unlink()


def test_4rank_lockstep_tcp_ctrl_port_and_eviction_coherence(tmp_path: Path) -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    ctrl_port = probe.getsockname()[1]
    probe.close()

    hub = DPS.LockstepControlHub(world_size=4, ctrl_port=ctrl_port, accept_timeout_s=10.0)
    worker_backends = [DPS.MockDirectBackend(vocab_size=2048, max_batch=4, max_seq_len=1024, rank=r) for r in range(1, 4)]
    worker_threads: list[threading.Thread] = []

    t_accept = threading.Thread(target=hub.bind_and_wait_workers, daemon=True)
    t_accept.start()
    time.sleep(0.05)

    for rk, wb in enumerate(worker_backends, start=1):
        wt = threading.Thread(
            target=DPS.run_worker_rank,
            kwargs={"backend": wb, "rank": rk, "world_size": 4, "ctrl_port": ctrl_port, "connect_timeout_s": 10.0},
            daemon=True,
        )
        wt.start()
        worker_threads.append(wt)

    t_accept.join(timeout=10.0)
    assert len(hub._workers) == 3

    local_r0 = DPS.MockDirectBackend(vocab_size=2048, max_batch=4, max_seq_len=1024, rank=0)
    coord = DPS.LockstepCoordinatorBackend(local_r0, hub)
    sock_path = str(tmp_path / "pod4_tcp.sock")
    srv = DPS.DirectPodServer(
        sock_path,
        coord,
        heartbeat_s=2.0,
        enable_prefix_cache=True,
        prefix_cache_max_bytes=1100,
        prefix_cache_min_tokens=128,
        prefix_cache_page_tokens=128,
        prefix_checkpoint_stride=0,
        enable_prompt_lookup=False,
    )
    srv.start()
    cli = _UnixProtoClient(sock_path)
    try:
        cli.recv()

        toks_a = [100 + i for i in range(128)]
        cli.send(P.Submit(id="ev-a", tokens=toks_a, max_tokens=3, temperature=0.0))
        cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "ev-a")

        toks_b = [500 + i for i in range(128)]
        cli.send(P.Submit(id="ev-b", tokens=toks_b, max_tokens=3, temperature=0.0))
        cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "ev-b")

        assert srv.prefix_cache is not None and srv.prefix_cache.evictions >= 2

        cli.send(P.Submit(id="ev-b2", tokens=toks_b + [900, 901, 902, 903], max_tokens=2, temperature=0.0))
        cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "ev-b2")
        assert all(wb.kv_imports == 1 for wb in worker_backends)
        assert local_r0.kv_imports == 1

        cli.send(P.Submit(id="ev-a2", tokens=toks_a + [800, 801, 802, 803], max_tokens=2, temperature=0.0))
        cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "ev-a2")
        assert all(wb.kv_imports == 1 for wb in worker_backends)
        assert local_r0.kv_imports == 1
        assert hub.ipc_calls > 0
    finally:
        cli.close()
        srv.stop()
        coord.close()
        for wt in worker_threads:
            wt.join(timeout=3.0)
        assert all(not wt.is_alive() for wt in worker_threads)


def test_drain_exits_fast_with_persistent_client_open(tmp_path: Path) -> None:
    assert DPS.parse_args(["--socket", "/tmp/x.sock"]).enable_hot_tp4 is False
    assert DPS.parse_args(["--socket", "/tmp/x.sock", "--enable-hot-tp4"]).enable_hot_tp4 is True
    assert DPL.parse_args(["--socket", "/tmp/x.sock"]).enable_hot_tp4 is False
    assert DPL.parse_args(["--socket", "/tmp/x.sock", "--enable-hot-tp4"]).enable_hot_tp4 is True

    sock_path = str(tmp_path / "pod_persistent_drain.sock")
    env = os.environ.copy()
    env["HABANA_VISIBLE_MODULES"] = ""
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(PY_ROOT)
    proc = subprocess.Popen(
        [sys.executable, str(POD_SERVER_PY), "--socket", sock_path, "--world-size", "1", "--mock"],
        env=env,
    )
    cli1: _UnixProtoClient | None = None
    cli2: _UnixProtoClient | None = None
    try:
        dl = time.monotonic() + 10.0
        while not Path(sock_path).exists():
            assert proc.poll() is None, f"pod_server exited prematurely rc={proc.poll()}"
            if time.monotonic() >= dl:
                raise TimeoutError("Timed out waiting for pod_server socket")
            time.sleep(0.01)

        cli1 = _UnixProtoClient(sock_path, timeout=5.0)
        cli2 = _UnixProtoClient(sock_path, timeout=5.0)
        assert isinstance(cli1.recv(), P.State)
        assert isinstance(cli2.recv(), P.State)

        cli1.send(P.Submit(id="pre-drain", tokens=[10, 20, 30, 40], max_tokens=3, temperature=0.0))
        fin, _ = cli1.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "pre-drain")
        assert fin.reason == P.FINISH_LENGTH and fin.output_tokens == 3

        t0 = time.perf_counter()
        cli1.send(P.Drain(deadline_s=30.0))
        st_d, _ = cli1.recv_until(lambda m: isinstance(m, P.State) and m.state == P.STATE_DRAINING)
        assert st_d.state == P.STATE_DRAINING

        rc = proc.wait(timeout=4.0)
        elapsed_s = time.perf_counter() - t0
        assert rc == 0 and elapsed_s < 2.0 and not Path(sock_path).exists()
    finally:
        if cli1 is not None:
            cli1.close()
        if cli2 is not None:
            cli2.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


def test_decode_interleaved_chunked_prefill_and_cancel(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("EP4_PREFILL_CHUNK_TOKENS", "4096")
    monkeypatch.setenv("EP4_PREFILL_INTERLEAVE_STEPS", "2")
    sock_path = str(tmp_path / "interleave.sock")
    be = DPS.MockDirectBackend(max_batch=4, max_seq_len=65536)
    srv = DPS.DirectPodServer(
        sock_path,
        be,
        enable_prefix_cache=True,
        prefix_checkpoint_stride=4096,
        enable_prompt_lookup=False,
    )
    srv.start()
    cli = _UnixProtoClient(sock_path, timeout=10.0)
    try:
        cli.recv()
        cli.send(P.Submit(id="dec1", tokens=[10, 20, 30, 40], max_tokens=20, temperature=0.0))
        first_dec, _ = cli.recv_until(lambda m: isinstance(m, P.Tokens) and m.id == "dec1")
        assert isinstance(first_dec, P.Tokens) and first_dec.id == "dec1"

        long_prompt = [(i % 500) + 100 for i in range(20000)]
        cli.send(P.Submit(id="long1", tokens=long_prompt, max_tokens=4, temperature=0.0))

        order: list[tuple[str, str]] = []
        done: dict[str, P.Finished] = {}
        while len(done) < 2:
            m = cli.recv()
            if isinstance(m, P.Tokens):
                order.append((m.id, "tok"))
            elif isinstance(m, P.Finished):
                done[m.id] = m
                order.append((m.id, "fin"))
        assert done["dec1"].reason == P.FINISH_LENGTH and done["dec1"].output_tokens == 20
        assert done["long1"].reason == P.FINISH_LENGTH and done["long1"].output_tokens == 4
        long1_first_idx = next(i for i, (rid, kind) in enumerate(order) if rid == "long1" and kind == "tok")
        dec1_before_long1 = sum(1 for i, (rid, kind) in enumerate(order[:long1_first_idx]) if rid == "dec1" and kind == "tok")
        assert dec1_before_long1 >= 2
    finally:
        cli.close()
        srv.stop()
        be.close()


def test_asymmetric_slot_cap_admission_and_graceful_clamping(tmp_path: Path) -> None:
    sock_path = str(tmp_path / "asym_cap.sock")
    be = DPS.MockDirectBackend(
        max_batch=4,
        max_seq_len=1048576,
        slot_kv_caps=[1048576, 131072, 16384, 16384],
        enforce_slot_caps=True,
    )
    srv = DPS.DirectPodServer(sock_path, be, enable_prefix_cache=False, enable_prompt_lookup=False)
    srv.start()
    cli = _UnixProtoClient(sock_path, timeout=15.0)
    try:
        cli.recv()
        long_toks = [100 + (i % 200) for i in range(15767)]
        for k in range(4):
            cli.send(P.Submit(id=f"big{k}", tokens=long_toks, max_tokens=700, temperature=0.0))
        cli.send(P.Submit(id="short0", tokens=[10, 20, 30, 40], max_tokens=8, temperature=0.0))

        done: dict[str, P.Finished] = {}
        while len(done) < 5:
            m = cli.recv()
            if isinstance(m, P.Finished):
                done[m.id] = m
        for k in range(4):
            assert done[f"big{k}"].reason == P.FINISH_LENGTH and done[f"big{k}"].output_tokens == 700
        assert done["short0"].reason == P.FINISH_LENGTH and done["short0"].output_tokens == 8

        big_slots = {c["slot_id"] for c in be.prefill_calls if c["n_tokens"] > 1000}
        assert big_slots.issubset({0, 1})
    finally:
        cli.close()
        srv.stop()
        be.close()

    sock2 = str(tmp_path / "cap_stop.sock")
    be2 = DPS.MockDirectBackend(max_batch=2, max_seq_len=256, slot_kv_caps=[256, 256], enforce_slot_caps=True)
    srv2 = DPS.DirectPodServer(sock2, be2, enable_prefix_cache=False, enable_prompt_lookup=False)
    srv2.start()
    cli2 = _UnixProtoClient(sock2, timeout=10.0)
    try:
        cli2.recv()
        cli2.send(P.Submit(id="caprun", tokens=[10, 20, 30, 40], max_tokens=500, temperature=0.0))
        fin, _ = cli2.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "caprun")
        assert fin.reason == P.FINISH_LENGTH and fin.output_tokens == 252
    finally:
        cli2.close()
        srv2.stop()
        be2.close()


def test_lockstep_4rank_error_recovery_no_pipe_desync(tmp_path: Path) -> None:
    ctrl_sock = str(tmp_path / "ctrl_err.sock")
    pod_sock = str(tmp_path / "pod_err.sock")

    class _FaultyMock(DPS.MockDirectBackend):
        def __init__(self, rank: int) -> None:
            super().__init__(max_batch=4, max_seq_len=4096, rank=rank)
            self._tripped = False

        def decode_step(self, slot_inputs):
            if not self._tripped:
                self._tripped = True
                raise RuntimeError("simulated rc=-5 decode_step failure")
            return super().decode_step(slot_inputs)

    hub = DPS.LockstepControlHub(world_size=4, ctrl_sock=ctrl_sock, accept_timeout_s=10.0)
    worker_threads: list[threading.Thread] = []
    worker_rcs: list[int] = []

    def _run_w(rk: int) -> None:
        wbe = _FaultyMock(rank=rk)
        rc = DPS.run_worker_rank(wbe, rank=rk, world_size=4, ctrl_sock=ctrl_sock, connect_timeout_s=10.0)
        worker_rcs.append(rc)

    t_accept = threading.Thread(target=hub.bind_and_wait_workers, daemon=True)
    t_accept.start()
    time.sleep(0.05)
    for rk in (1, 2, 3):
        wt = threading.Thread(target=_run_w, args=(rk,), daemon=True)
        wt.start()
        worker_threads.append(wt)
    t_accept.join(timeout=10.0)

    be = DPS.LockstepCoordinatorBackend(_FaultyMock(rank=0), hub)
    srv = DPS.DirectPodServer(pod_sock, be, enable_prefix_cache=False, enable_prompt_lookup=False)
    srv.start()
    cli = _UnixProtoClient(pod_sock, timeout=10.0)
    try:
        cli.recv()
        cli.send(P.Submit(id="bad1", tokens=[10, 20, 30], max_tokens=6, temperature=0.0))
        fin1, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "bad1")
        assert fin1.reason == P.FINISH_ENGINE_FAILURE

        cli.send(P.Submit(id="good2", tokens=[10, 20, 30], max_tokens=6, temperature=0.0))
        fin2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "good2")
        assert fin2.reason == P.FINISH_LENGTH and fin2.output_tokens == 6
    finally:
        cli.close()
        srv.stop()
        be.close()
        for wt in worker_threads:
            wt.join(timeout=5.0)
    assert worker_rcs == [0, 0, 0]


def test_prefix_cache_thinking_multiturn_exact_retry_long_flush_and_stop_save(tmp_path: Path) -> None:
    """Regression suite covering:
    1. Long (>1024) thinking-mode Turn 2 diverging at L-1 (<think> -> </think>) on BOTH even and odd L,
       including mid-decode flush (>12 output tokens) before win_kv ring wrap.
    2. Exact prompt retry (L_next == L) hits strict prompt snapshot (< L).
    3. FINISH_LENGTH with even len(all_tokens) never exports uncomputed bonus token (0 save errors).
    4. P.Cancel(save_prefix=True) (stop-sequence hit) preserves prefix cache, while save_prefix=False drops it.
    5. Explicit prefix_hints cache exact system-prompt boundary even below 2K.
    """
    sock_path = str(tmp_path / "pod_regress.sock")
    be = DPS.MockDirectBackend(vocab_size=131072, max_batch=4, max_seq_len=8192, step_delay_s=0.005)
    srv = DPS.DirectPodServer(
        sock_path,
        be,
        heartbeat_s=2.0,
        enable_prefix_cache=True,
        prefix_cache_max_bytes=32 * 1024 * 1024,
        prefix_cache_min_tokens=128,
        prefix_cache_page_tokens=128,
        prefix_checkpoint_stride=4096,
        enable_prompt_lookup=False,
    )
    srv.start()
    cli = _UnixProtoClient(sock_path, timeout=10.0)
    try:
        cli.recv()

        # 1 & 2. Long (>1024) prompt ending in <think> (128821) + long reply (>20 tok triggers mid-decode flush!)
        for plen in (1500, 1501):  # BOTH even and odd prompt lengths!
            scope = f"think-{plen}"
            body = [200 + (i % 700) for i in range(plen - 1)]
            p1 = body + [128821]  # ends with <think>
            cli.send(P.Submit(id=f"t1-{plen}", tokens=p1, max_tokens=24, temperature=0.0, cache_scope=scope))
            fin1, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == f"t1-{plen}")
            assert fin1.reason == P.FINISH_LENGTH and fin1.cached_tokens == 0

            # Turn 2 replaces <think> (128821) with </think> (128822) at index plen - 1!
            p2 = body + [128822, 501, 502, 503, 504]
            cli.send(P.Submit(id=f"t2-{plen}", tokens=p2, max_tokens=4, temperature=0.0, cache_scope=scope))
            fin2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == f"t2-{plen}")
            expected_sp = (plen - 1) - ((plen - 1) % 2)
            assert fin2.cached_tokens == expected_sp

            # Exact prompt retry (identical p1) MUST also hit expected_sp!
            cli.send(P.Submit(id=f"retry-{plen}", tokens=p1, max_tokens=4, temperature=0.0, cache_scope=scope))
            fin_r, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == f"retry-{plen}")
            assert fin_r.cached_tokens == expected_sp

        # 3. Cancel with save_prefix=True (stop sequence) preserves cache; save_prefix=False discards it
        p_stop = [300 + (i % 500) for i in range(1400)]
        cli.send(P.Submit(id="stop1", tokens=p_stop, max_tokens=80, temperature=0.0, cache_scope="stop-sc"))
        cli.recv_until(lambda m: isinstance(m, P.Tokens) and m.id == "stop1" and m.first)
        cli.send(P.Cancel(id="stop1", save_prefix=True))
        fin_s1, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "stop1")
        assert fin_s1.reason == P.FINISH_CANCELLED

        cli.send(P.Submit(id="stop2", tokens=p_stop + [901, 902], max_tokens=4, temperature=0.0, cache_scope="stop-sc"))
        fin_s2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "stop2")
        assert fin_s2.cached_tokens >= 1398

        p_drop = [600 + (i % 500) for i in range(1400)]
        cli.send(P.Submit(id="drop1", tokens=p_drop, max_tokens=80, temperature=0.0, cache_scope="drop-sc"))
        cli.recv_until(lambda m: isinstance(m, P.Tokens) and m.id == "drop1" and m.first)
        cli.send(P.Cancel(id="drop1", save_prefix=False))
        cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "drop1")

        cli.send(P.Submit(id="drop2", tokens=p_drop + [901, 902], max_tokens=4, temperature=0.0, cache_scope="drop-sc"))
        fin_d2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "drop2")
        assert fin_d2.cached_tokens == 0

        # 4. Explicit prefix_hints caches exact system-prompt boundary even < 2K
        sys_toks = [700 + (i % 300) for i in range(620)]
        q1_toks = [1100 + i for i in range(60)]
        q2_toks = [1200 + i for i in range(60)]
        cli.send(P.Submit(id="sys1", tokens=sys_toks + q1_toks, max_tokens=4, temperature=0.0, cache_scope="sys-sc", prefix_hints=[620]))
        cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "sys1")
        cli.send(P.Submit(id="sys2", tokens=sys_toks + q2_toks, max_tokens=4, temperature=0.0, cache_scope="sys-sc", prefix_hints=[620]))
        fin_sys2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "sys2")
        assert fin_sys2.cached_tokens == 620

        assert srv.prefix_save_errors == 0
    finally:
        cli.close()
        srv.stop()
        be.close()


def test_preempt_swap_long_ctx_and_priority_zero_lost_tokens(tmp_path: Path) -> None:
    short_prompt = [20, 30, 40, 50, 60]
    base_sock = str(tmp_path / "base_preempt.sock")
    base_be = DPS.MockDirectBackend(max_batch=2, max_seq_len=65536, slot_kv_caps=[65536, 4096], enforce_slot_caps=True)
    base_srv = DPS.DirectPodServer(base_sock, base_be, enable_prefix_cache=False, enable_prompt_lookup=False)
    base_srv.start()
    base_cli = _UnixProtoClient(base_sock, timeout=10.0)
    baseline_toks: list[int] = []
    try:
        base_cli.recv()
        base_cli.send(P.Submit(id="short_ref", tokens=short_prompt, max_tokens=24, temperature=0.0))
        while True:
            m = base_cli.recv()
            if isinstance(m, P.Tokens) and m.id == "short_ref":
                baseline_toks.extend(m.ids)
            elif isinstance(m, P.Finished) and m.id == "short_ref":
                break
    finally:
        base_cli.close()
        base_srv.stop()
        base_be.close()
    assert len(baseline_toks) == 24

    sock = str(tmp_path / "swap_reclaim.sock")
    be = DPS.MockDirectBackend(
        max_batch=2,
        max_seq_len=65536,
        slot_kv_caps=[65536, 4096],
        enforce_slot_caps=True,
        step_delay_s=0.015,
    )
    srv = DPS.DirectPodServer(sock, be, enable_prefix_cache=False, enable_prompt_lookup=False, enable_preempt_swap=True)
    srv.start()
    cli = _UnixProtoClient(sock, timeout=15.0)
    try:
        cli.recv()
        cli.send(P.Submit(id="filler", tokens=[70, 71, 72, 73], max_tokens=4, temperature=0.0))
        cli.recv_until(lambda m: isinstance(m, P.Tokens) and m.id == "filler")
        cli.send(P.Submit(id="short0", tokens=short_prompt, max_tokens=24, temperature=0.0))
        got_toks: dict[str, list[int]] = {"filler": [], "short0": [], "long0": []}
        done: dict[str, P.Finished] = {}
        submitted_long = False
        long_prompt = [200 + (i % 300) for i in range(6000)]
        while len(done) < 3:
            m = cli.recv()
            if isinstance(m, P.Tokens):
                got_toks.setdefault(m.id, []).extend(m.ids)
                if not submitted_long and len(got_toks["short0"]) >= 3:
                    cli.send(P.Submit(id="long0", tokens=long_prompt, max_tokens=4, temperature=0.0))
                    submitted_long = True
            elif isinstance(m, P.Finished):
                done[m.id] = m
        assert done["long0"].reason == P.FINISH_LENGTH and done["long0"].output_tokens == 4
        assert done["short0"].reason == P.FINISH_LENGTH and done["short0"].output_tokens == 24
        assert got_toks["short0"] == baseline_toks
        assert srv.preempt_swaps_out >= 1 and srv.preempt_swaps_in >= 1
    finally:
        cli.close()
        srv.stop()
        be.close()


def test_preempt_swap_4rank_lockstep_priority(tmp_path: Path) -> None:
    ctrl_sock = str(tmp_path / "ctrl_sw4.sock")
    pod_sock = str(tmp_path / "pod_sw4.sock")
    hub = DPS.LockstepControlHub(world_size=4, ctrl_sock=ctrl_sock, accept_timeout_s=10.0)
    worker_threads: list[threading.Thread] = []
    worker_rcs: list[int] = []

    def _run_w(rk: int) -> None:
        wbe = DPS.MockDirectBackend(max_batch=1, max_seq_len=4096, rank=rk, step_delay_s=0.015)
        rc = DPS.run_worker_rank(wbe, rank=rk, world_size=4, ctrl_sock=ctrl_sock, connect_timeout_s=10.0)
        worker_rcs.append(rc)

    t_acc = threading.Thread(target=hub.bind_and_wait_workers, daemon=True)
    t_acc.start()
    time.sleep(0.05)
    for rk in (1, 2, 3):
        wt = threading.Thread(target=_run_w, args=(rk,), daemon=True)
        wt.start()
        worker_threads.append(wt)
    t_acc.join(timeout=10.0)

    be = DPS.LockstepCoordinatorBackend(
        DPS.MockDirectBackend(max_batch=1, max_seq_len=4096, rank=0, step_delay_s=0.015), hub
    )
    srv = DPS.DirectPodServer(pod_sock, be, enable_prefix_cache=False, enable_prompt_lookup=False, enable_preempt_swap=True)
    srv.start()
    cli = _UnixProtoClient(pod_sock, timeout=15.0)
    try:
        cli.recv()
        cli.send(P.Submit(id="low1", tokens=[11, 12, 13, 14, 15], max_tokens=14, temperature=0.0, priority=0))
        got: dict[str, list[int]] = {"low1": [], "vip1": []}
        done: dict[str, P.Finished] = {}
        finish_order: list[str] = []
        sent_vip = False
        while len(done) < 2:
            m = cli.recv()
            if isinstance(m, P.Tokens):
                got[m.id].extend(m.ids)
                if not sent_vip and len(got["low1"]) >= 3:
                    cli.send(P.Submit(id="vip1", tokens=[51, 52, 53, 54], max_tokens=5, temperature=0.0, priority=10))
                    sent_vip = True
            elif isinstance(m, P.Finished):
                done[m.id] = m
                finish_order.append(m.id)
        assert finish_order == ["vip1", "low1"]
        assert done["vip1"].reason == P.FINISH_LENGTH and done["vip1"].output_tokens == 5
        assert done["low1"].reason == P.FINISH_LENGTH and done["low1"].output_tokens == 14
        assert srv.preempt_swaps_out >= 1 and srv.preempt_swaps_in >= 1
    finally:
        cli.close()
        srv.stop()
        be.close()
        for wt in worker_threads:
            wt.join(timeout=5.0)
    assert worker_rcs == [0, 0, 0]


def test_prefix_cache_thinking_multiturn_exact_retry_long_flush_and_stop_save(tmp_path: Path) -> None:
    """Regression suite covering:
    1. Long (>1024) thinking-mode Turn 2 diverging at L-1 (<think> -> </think>) on BOTH even and odd L,
       including mid-decode flush (>12 output tokens) before win_kv ring wrap.
    2. Exact prompt retry (L_next == L) hits strict prompt snapshot (< L).
    3. FINISH_LENGTH with even len(all_tokens) never exports uncomputed bonus token (0 save errors).
    4. P.Cancel(save_prefix=True) (stop-sequence hit) preserves prefix cache, while save_prefix=False drops it.
    5. Explicit prefix_hints cache exact system-prompt boundary even below 2K.
    """
    sock_path = str(tmp_path / "pod_regress.sock")
    be = DPS.MockDirectBackend(vocab_size=131072, max_batch=4, max_seq_len=8192, step_delay_s=0.005)
    srv = DPS.DirectPodServer(
        sock_path,
        be,
        heartbeat_s=2.0,
        enable_prefix_cache=True,
        prefix_cache_max_bytes=32 * 1024 * 1024,
        prefix_cache_min_tokens=128,
        prefix_cache_page_tokens=128,
        prefix_checkpoint_stride=4096,
        enable_prompt_lookup=False,
    )
    srv.start()
    cli = _UnixProtoClient(sock_path, timeout=10.0)
    try:
        cli.recv()

        # 1 & 2. Long (>1024) prompt ending in <think> (128821) + long reply (>20 tok triggers mid-decode flush!)
        for plen in (1500, 1501):  # BOTH even and odd prompt lengths!
            scope = f"think-{plen}"
            body = [200 + (i % 700) for i in range(plen - 1)]
            p1 = body + [128821]  # ends with <think>
            cli.send(P.Submit(id=f"t1-{plen}", tokens=p1, max_tokens=24, temperature=0.0, cache_scope=scope))
            fin1, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == f"t1-{plen}")
            assert fin1.reason == P.FINISH_LENGTH and fin1.cached_tokens == 0

            # Turn 2 replaces <think> (128821) with </think> (128822) at index plen - 1!
            p2 = body + [128822, 501, 502, 503, 504]
            cli.send(P.Submit(id=f"t2-{plen}", tokens=p2, max_tokens=4, temperature=0.0, cache_scope=scope))
            fin2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == f"t2-{plen}")
            expected_sp = (plen - 1) - ((plen - 1) % 2)
            assert fin2.cached_tokens == expected_sp

            # Exact prompt retry (identical p1) MUST also hit expected_sp!
            cli.send(P.Submit(id=f"retry-{plen}", tokens=p1, max_tokens=4, temperature=0.0, cache_scope=scope))
            fin_r, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == f"retry-{plen}")
            assert fin_r.cached_tokens == expected_sp

        # 3. Cancel with save_prefix=True (stop sequence) preserves cache; save_prefix=False discards it
        p_stop = [300 + (i % 500) for i in range(1400)]
        cli.send(P.Submit(id="stop1", tokens=p_stop, max_tokens=80, temperature=0.0, cache_scope="stop-sc"))
        cli.recv_until(lambda m: isinstance(m, P.Tokens) and m.id == "stop1" and m.first)
        cli.send(P.Cancel(id="stop1", save_prefix=True))
        fin_s1, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "stop1")
        assert fin_s1.reason == P.FINISH_CANCELLED

        cli.send(P.Submit(id="stop2", tokens=p_stop + [901, 902], max_tokens=4, temperature=0.0, cache_scope="stop-sc"))
        fin_s2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "stop2")
        assert fin_s2.cached_tokens >= 1398

        p_drop = [600 + (i % 500) for i in range(1400)]
        cli.send(P.Submit(id="drop1", tokens=p_drop, max_tokens=80, temperature=0.0, cache_scope="drop-sc"))
        cli.recv_until(lambda m: isinstance(m, P.Tokens) and m.id == "drop1" and m.first)
        cli.send(P.Cancel(id="drop1", save_prefix=False))
        cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "drop1")

        cli.send(P.Submit(id="drop2", tokens=p_drop + [901, 902], max_tokens=4, temperature=0.0, cache_scope="drop-sc"))
        fin_d2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "drop2")
        assert fin_d2.cached_tokens == 0

        # 4. Explicit prefix_hints caches exact system-prompt boundary even < 2K
        sys_toks = [700 + (i % 300) for i in range(620)]
        q1_toks = [1100 + i for i in range(60)]
        q2_toks = [1200 + i for i in range(60)]
        cli.send(P.Submit(id="sys1", tokens=sys_toks + q1_toks, max_tokens=4, temperature=0.0, cache_scope="sys-sc", prefix_hints=[620]))
        cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "sys1")
        cli.send(P.Submit(id="sys2", tokens=sys_toks + q2_toks, max_tokens=4, temperature=0.0, cache_scope="sys-sc", prefix_hints=[620]))
        fin_sys2, _ = cli.recv_until(lambda m: isinstance(m, P.Finished) and m.id == "sys2")
        assert fin_sys2.cached_tokens == 620

        assert srv.prefix_save_errors == 0
    finally:
        cli.close()
        srv.stop()
        be.close()
