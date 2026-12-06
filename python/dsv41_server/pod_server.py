#!/usr/bin/env python3
"""PyTorch-Free 4-Rank Lockstep Direct-SCAL Unix-Socket Pod Server (`python/dsv41_server/pod_server.py`).

Zero `torch` / `torchrun` imports (`< 0.15 s` Python startup!).
Speaks `server/core/protocol.py` (`Submit`, `Cancel`, `Drain`, `Status` <-> `Accepted`, `Rejected`,
`Tokens`, `Finished`, `State`, plus optional `HeartbeatBoard` shared-memory beats) so it plugs
straight into `openai_api.py` + `./run.sh`.

Architecture:
  - **Single-Rank (`--world-size 1`)** OR **4-Rank Lockstep Pod (`--world-size 4 --rank 0..3`)**:
    - **Rank 0 (Coordinator + Engine Rank 0):** Binds the client-facing Unix `--socket`, owns the
      continuous-batching scheduler, `DirectBlobPrefixCache` (with intermediate `checkpoint_stride`
      prefix checkpointing for shared-document RAG!), and zero-torch `FastPromptLookupDrafter`.
      Broadcasts compact binary control packets (`< 20 us` over persistent local Unix `--ctrl-sock`
      or TCP loopback `--ctrl-port` with `TCP_NODELAY`) before executing each C ABI call in lockstep
      with Worker Ranks `1..world_size-1`.
    - **Worker Ranks `1..world_size-1`:** Initialize their own `libep4_direct_engine.so` (`rank=r`,
      `device_module_id=mods[r]`, `pack_path=...r{r}.ep4w`), connect to Rank 0's control channel,
      maintain their own rank-local Host-RAM KV shard store keyed by Rank 0's 16-byte `snap_key`
      (ZERO cross-rank IPC of KV bytes!), and execute `PREFILL / DECODE_STEP / KV_SAVE / KV_RESTORE /
      KV_EVICT / FREE_SLOT / DRAIN_STOP` in lockstep.
  - **C ABI (`CtypesDirectBackend`):** Drives `libep4_direct_engine.so` via `ep4_direct_c_api.h`
    (plus `--mock` deterministic CPU backend for unit tests without HPU hardware).

Usage:
  # Single-rank mock:
  python3 python/dsv41_server/pod_server.py --socket /tmp/pod0.sock --world-size 1 --mock

  # 4-rank pod (recommended via direct_pod_launcher.py):
  python3 -m dsv41_server.pod_launcher --modules 0,1,2,3 --socket /tmp/ep4_direct_pod0.sock \\
      --pack-dir ./packs --lib build/libep4_direct_engine.so
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes as C
import hashlib
import os
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsv41_server import protocol as P  # noqa: E402  (stdlib-only, zero torch!)

EP4_DIRECT_ABI_VERSION = 1
EP4_DIRECT_MAX_SPEC_OUT = 16
EP4_DIRECT_OK = 0
EP4_DIRECT_SAMP_SKIP_DSPARK_NEXT = 1 << 0

# Prefix Cache defaults (mirroring prefix_cache without importing torch!)
BLOCK_TOKENS = 128
DEFAULT_MAX_BYTES = 64 * 1024**3  # 64 GiB Host-RAM LRU budget per rank
DEFAULT_PAGE_TOKENS = 128
DEFAULT_MIN_TOKENS = 128
DEFAULT_CHECKPOINT_STRIDE = 4096

# FastPromptLookupDrafter constants (pure Python, zero torch import)
_PACK_LIMIT = 1 << 18  # 262,144 > vocab_size (129,280)
_MASK64 = (1 << 64) - 1
_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211


def _tokens_to_i32(tokens: Sequence[int] | np.ndarray) -> np.ndarray:
    """Normalize token sequence to contiguous 1-D little-endian `np.int32` without importing torch."""
    if isinstance(tokens, np.ndarray):
        return np.ascontiguousarray(tokens.reshape(-1), dtype="<i4")
    if isinstance(tokens, array) and tokens.typecode == "I":
        return np.ascontiguousarray(np.frombuffer(tokens, dtype=np.uint32), dtype="<i4")
    return np.asarray(tokens, dtype="<i4").reshape(-1)


# =============================================================================
# 0. PyTorch-Free O(1) Dual-Anchor Suffix Drafter (`FastPromptLookupDrafter`)
# =============================================================================
@dataclass(frozen=True)
class LookupProposal:
    tokens: list[int]
    match_len: int
    match_end_pos: int
    elapsed_us: float


class FastPromptLookupDrafter:
    """Zero-torch O(1) dual-anchor (`3-gram` 54-bit packed + `5-gram` FNV-1a) suffix drafter."""

    def __init__(
        self,
        min_ngram: int = 3,
        max_ngram: int = 16,
        max_draft: int = 15,
        max_candidates: int = 16,
    ) -> None:
        if min_ngram < 2:
            raise ValueError(f"min_ngram must be >= 2, got {min_ngram}")
        if max_ngram < min_ngram:
            raise ValueError(f"max_ngram ({max_ngram}) < min_ngram ({min_ngram})")
        self.min_ngram = int(min_ngram)
        self.max_ngram = int(max_ngram)
        self.max_draft = int(max_draft)
        self.max_candidates = max(2, int(max_candidates))

        self.tokens: list[int] = []
        self._idx3: dict[Any, list[int]] = {}
        self._idx5: dict[int, list[int]] = {}
        self._idx2: dict[Any, list[int]] = {}

    def reset(self, prompt_tokens: Sequence[int] | None = None) -> None:
        self.tokens.clear()
        self._idx3.clear()
        self._idx5.clear()
        self._idx2.clear()
        if prompt_tokens:
            self.append(prompt_tokens)

    @staticmethod
    def _key3(a: int, b: int, c: int) -> Any:
        if 0 <= a < _PACK_LIMIT and 0 <= b < _PACK_LIMIT and 0 <= c < _PACK_LIMIT:
            return (a << 36) | (b << 18) | c
        return (a, b, c)

    @staticmethod
    def _key2(a: int, b: int) -> Any:
        if 0 <= a < _PACK_LIMIT and 0 <= b < _PACK_LIMIT:
            return (a << 18) | b
        return (a, b)

    @staticmethod
    def _hash5(a: int, b: int, c: int, d: int, e: int) -> int:
        h = _FNV_OFFSET
        h = ((h ^ (a + 1)) * _FNV_PRIME) & _MASK64
        h = ((h ^ (b + 1)) * _FNV_PRIME) & _MASK64
        h = ((h ^ (c + 1)) * _FNV_PRIME) & _MASK64
        h = ((h ^ (d + 1)) * _FNV_PRIME) & _MASK64
        h = ((h ^ (e + 1)) * _FNV_PRIME) & _MASK64
        return h

    def append(self, new_tokens: Sequence[int]) -> None:
        toks = self.tokens
        start = len(toks)
        toks.extend(int(t) for t in new_tokens)
        end = len(toks)
        use2 = self.min_ngram <= 2
        idx2, idx3, idx5 = self._idx2, self._idx3, self._idx5
        k2, k3, h5 = self._key2, self._key3, self._hash5
        mc = self.max_candidates

        for pos in range(start, end):
            if use2 and pos >= 1:
                key = k2(toks[pos - 1], toks[pos])
                lst = idx2.get(key)
                if lst is None:
                    idx2[key] = [pos]
                else:
                    lst.append(pos)
                    if len(lst) > mc:
                        del lst[0]
            if pos >= 2:
                key = k3(toks[pos - 2], toks[pos - 1], toks[pos])
                lst = idx3.get(key)
                if lst is None:
                    idx3[key] = [pos]
                else:
                    lst.append(pos)
                    if len(lst) > mc:
                        del lst[0]
            if pos >= 4:
                key5 = h5(toks[pos - 4], toks[pos - 3], toks[pos - 2], toks[pos - 1], toks[pos])
                lst5 = idx5.get(key5)
                if lst5 is None:
                    idx5[key5] = [pos]
                else:
                    lst5.append(pos)
                    if len(lst5) > mc:
                        del lst5[0]

    def propose(
        self,
        max_draft: int | None = None,
        min_ngram: int | None = None,
    ) -> LookupProposal | None:
        t0 = time.perf_counter()
        toks = self.tokens
        n_tok = len(toks)
        req_min = self.min_ngram if min_ngram is None else int(min_ngram)
        k_want = self.max_draft if max_draft is None else int(max_draft)
        if n_tok < req_min + 1 or k_want <= 0:
            return None

        cur_end = n_tok - 1
        cands: list[int] = []
        seen: set[int] = set()

        if n_tok >= 5:
            h5 = self._hash5(toks[cur_end - 4], toks[cur_end - 3], toks[cur_end - 2], toks[cur_end - 1], toks[cur_end])
            lst5 = self._idx5.get(h5)
            if lst5:
                for p in reversed(lst5):
                    if p < cur_end and p not in seen:
                        seen.add(p)
                        cands.append(p)

        if n_tok >= 3 and req_min <= 3:
            k3 = self._key3(toks[cur_end - 2], toks[cur_end - 1], toks[cur_end])
            lst3 = self._idx3.get(k3)
            if lst3:
                for p in reversed(lst3):
                    if p < cur_end and p not in seen:
                        seen.add(p)
                        cands.append(p)

        if req_min <= 2 and n_tok >= 2:
            k2 = self._key2(toks[cur_end - 1], toks[cur_end])
            lst2 = self._idx2.get(k2)
            if lst2:
                for p in reversed(lst2):
                    if p < cur_end and p not in seen:
                        seen.add(p)
                        cands.append(p)

        if not cands:
            return None

        best_mlen = 0
        best_end = -1
        max_ng = self.max_ngram

        for p in cands:
            if p + 1 >= n_tok:
                continue
            lim = min(max_ng, p + 1, n_tok)
            mlen = 0
            while mlen < lim and toks[p - mlen] == toks[cur_end - mlen]:
                mlen += 1
            if mlen < req_min:
                continue
            if mlen > best_mlen or (mlen == best_mlen and p > best_end):
                best_mlen = mlen
                best_end = p
                if best_mlen == max_ng:
                    break

        if best_end < 0:
            return None

        cont_start = best_end + 1
        cont_end = min(n_tok, cont_start + k_want)
        cont = toks[cont_start:cont_end]
        if not cont:
            return None

        return LookupProposal(
            tokens=cont,
            match_len=best_mlen,
            match_end_pos=best_end,
            elapsed_us=(time.perf_counter() - t0) * 1e6,
        )


PromptLookupDrafter = FastPromptLookupDrafter


# =============================================================================
# 1. Exact `ctypes` C ABI Bindings matching `ep4_direct_c_api.h`
# =============================================================================
class CEp4DirectConfig(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("abi_version", C.c_uint32),
        ("rank", C.c_uint32),
        ("world_size", C.c_uint32),
        ("device_module_id", C.c_uint32),
        ("max_batch", C.c_uint32),
        ("max_seq_len", C.c_uint32),
        ("max_draft_tokens", C.c_uint32),
        ("enable_hot_tp4", C.c_uint32),
        ("enable_cp4_prefill", C.c_uint32),
        ("flags", C.c_uint32),
        ("reserved", C.c_uint32),
        ("pack_path", C.c_char_p),
        ("desc_dir", C.c_char_p),
        ("tpc_dirs", C.c_char_p),
        ("engram_l1_json", C.c_char_p),
        ("hccl_rendezvous", C.c_char_p),
    ]


class CEp4DirectSamplingParams(C.Structure):
    _fields_ = [
        ("temperature", C.c_float),
        ("top_p", C.c_float),
        ("top_k", C.c_uint32),
        ("flags", C.c_uint32),
        ("seed", C.c_uint64),
    ]


class CEp4DirectDecodeSlot(C.Structure):
    _fields_ = [
        ("slot_id", C.c_int32),
        ("pos", C.c_int32),
        ("anchor_token", C.c_int32),
        ("n_draft", C.c_int32),
        ("draft_tokens", C.POINTER(C.c_int32)),
        ("sampling", CEp4DirectSamplingParams),
    ]


class CEp4DirectDecodeOut(C.Structure):
    _fields_ = [
        ("slot_id", C.c_int32),
        ("n_emitted", C.c_int32),
        ("n_accepted", C.c_int32),
        ("next_n_draft", C.c_int32),
        ("emitted_tokens", C.c_int32 * EP4_DIRECT_MAX_SPEC_OUT),
        ("next_draft_tokens", C.c_int32 * EP4_DIRECT_MAX_SPEC_OUT),
    ]


class CEp4DirectKvBlobMeta(C.Structure):
    _fields_ = [
        ("kv_nbytes", C.c_uint64),
        ("end_pos", C.c_uint32),
        ("kv_align", C.c_uint32),
        ("flags", C.c_uint32),
        ("reserved", C.c_uint32),
    ]


class CEp4DirectStats(C.Structure):
    _fields_ = [
        ("vocab_size", C.c_uint32),
        ("max_batch", C.c_uint32),
        ("max_seq_len", C.c_uint32),
        ("free_kv_blocks", C.c_uint32),
        ("total_kv_blocks", C.c_uint32),
        ("active_slots", C.c_uint32),
        ("hbm_allocated_bytes", C.c_uint64),
        ("last_step_ms", C.c_double),
    ]


@dataclass(frozen=True)
class SamplingCfg:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int = 0
    stop_ids: tuple[int, ...] = ()
    max_tokens: int = 64
    flags: int = 0


@dataclass(frozen=True)
class KvBlob:
    data: bytes
    end_pos: int
    kv_align: int = 2
    flags: int = 0


def derive_seed(req_id: str, seed: int | None) -> int:
    if seed is not None:
        return int(seed) & ((1 << 64) - 1)
    h = hashlib.blake2b(req_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little")


# =============================================================================
# 2. Engine Backends (`CtypesDirectBackend` & CPU `MockDirectBackend`)
# =============================================================================
class DirectEngineBackend:
    """Common interface implemented by `CtypesDirectBackend`, `MockDirectBackend`, and `LockstepCoordinatorBackend`."""

    vocab_size: int = 129280
    eos_token_ids: frozenset[int] = frozenset({1})
    max_batch: int = 32
    max_seq_len: int = 1048576

    def prefill(
        self,
        slot_id: int,
        tokens: Sequence[int] | np.ndarray,
        start_pos: int,
        sampling: SamplingCfg,
    ) -> tuple[int, list[int]]:
        raise NotImplementedError

    def decode_step(
        self,
        slot_inputs: list[tuple[int, int, int, list[int] | None, SamplingCfg]],
    ) -> list[tuple[int, list[int], int, list[int]]]:
        """Each input: `(slot_id, pos, anchor_token, ext_draft_or_None, sampling)`.
        Returns per-slot: `(slot_id, emitted_tokens, n_accepted, next_draft_tokens)`."""
        raise NotImplementedError

    def kv_export(self, slot_id: int, end_pos: int) -> KvBlob:
        raise NotImplementedError

    def kv_import(self, slot_id: int, blob: KvBlob) -> None:
        raise NotImplementedError

    def kv_save_lockstep(self, slot_id: int, end_pos: int, snap_key: bytes, evicted_keys: Sequence[bytes] = ()) -> KvBlob:
        """Export KV at `end_pos` (coordinated across all ranks if distributed) and return local rank-0 blob."""
        return self.kv_export(slot_id, end_pos)

    def kv_restore_lockstep(self, slot_id: int, snap_key: bytes, local_blob: KvBlob) -> bool:
        """Import KV snapshot on all ranks using each rank's local shard keyed by `snap_key`."""
        self.kv_import(slot_id, local_blob)
        return True

    def kv_evict_lockstep(self, evicted_keys: Sequence[bytes]) -> None:
        """Drop evicted snapshot keys from remote worker rank stores."""
        return None

    def free_slot(self, slot_id: int) -> None:
        raise NotImplementedError

    def slot_kv_caps_list(self) -> list[int]:
        return [int(self.max_seq_len)] * int(self.max_batch)

    def slot_kv_cap(self, slot_id: int) -> int:
        caps = self.slot_kv_caps_list()
        if 0 <= int(slot_id) < len(caps):
            return int(caps[int(slot_id)])
        return int(self.max_seq_len)

    def stats(self) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class CtypesDirectBackend(DirectEngineBackend):
    """Drives native C++20 `libep4_direct_engine.so` via `ep4_direct_c_api.h`."""

    def __init__(
        self,
        lib_path: str,
        pack_path: str,
        *,
        rank: int = 0,
        world_size: int = 4,
        device_module_id: int = 0,
        max_batch: int = 32,
        max_seq_len: int = 1048576,
        max_draft_tokens: int = 15,
        enable_hot_tp4: bool = False,
        enable_cp4_prefill: bool = True,
        desc_dir: str = "",
        tpc_dirs: str = "",
        engram_l1_json: str = "",
        hccl_rendezvous: str = "",
        eos_token_ids: Sequence[int] = (1,),
    ) -> None:
        self.lib = C.CDLL(str(lib_path))
        self._bind_signatures()
        self.handle = C.c_void_p()
        self.max_batch = int(max_batch)
        self.max_seq_len = int(max_seq_len)
        self.max_draft_tokens = int(max_draft_tokens)
        self.eos_token_ids = frozenset(int(x) for x in eos_token_ids)

        cfg = CEp4DirectConfig(
            struct_size=C.sizeof(CEp4DirectConfig),
            abi_version=EP4_DIRECT_ABI_VERSION,
            rank=int(rank),
            world_size=int(world_size),
            device_module_id=int(device_module_id),
            max_batch=self.max_batch,
            max_seq_len=self.max_seq_len,
            max_draft_tokens=self.max_draft_tokens,
            enable_hot_tp4=1 if enable_hot_tp4 else 0,
            enable_cp4_prefill=1 if enable_cp4_prefill else 0,
            flags=0,
            reserved=0,
            pack_path=str(pack_path).encode("utf-8"),
            desc_dir=str(desc_dir).encode("utf-8") if desc_dir else None,
            tpc_dirs=str(tpc_dirs).encode("utf-8") if tpc_dirs else None,
            engram_l1_json=str(engram_l1_json).encode("utf-8") if engram_l1_json else None,
            hccl_rendezvous=str(hccl_rendezvous).encode("utf-8") if hccl_rendezvous else None,
        )
        rc = self.lib.ep4_direct_init(C.byref(cfg), C.byref(self.handle))
        if rc != EP4_DIRECT_OK:
            raise RuntimeError(f"ep4_direct_init failed rc={rc}: {self._err()}")

        st = self.stats()
        self.vocab_size = int(st.get("vocab_size") or 129280)
        self._slot_kv_caps: tuple[int, ...] = self._query_slot_kv_caps()

    def _query_slot_kv_caps(self) -> tuple[int, ...]:
        fn = getattr(self.lib, "ep4_direct_get_slot_caps", None)
        if fn is None:
            return tuple([int(self.max_seq_len)] * int(self.max_batch))
        arr = (C.c_uint32 * self.max_batch)()
        n_out = C.c_uint32(0)
        rc = fn(self.handle, arr, int(self.max_batch), C.byref(n_out))
        if rc != EP4_DIRECT_OK or int(n_out.value) <= 0:
            return tuple([int(self.max_seq_len)] * int(self.max_batch))
        cnt = min(int(n_out.value), int(self.max_batch))
        caps = [int(arr[i]) if int(arr[i]) > 0 else int(self.max_seq_len) for i in range(cnt)]
        while len(caps) < self.max_batch:
            caps.append(int(self.max_seq_len))
        return tuple(caps)

    def slot_kv_caps_list(self) -> list[int]:
        return list(self._slot_kv_caps)

    def slot_kv_cap(self, slot_id: int) -> int:
        if 0 <= int(slot_id) < len(self._slot_kv_caps):
            return int(self._slot_kv_caps[int(slot_id)])
        return int(self.max_seq_len)

    def _bind_signatures(self) -> None:
        L = self.lib
        L.ep4_direct_init.argtypes = [C.POINTER(CEp4DirectConfig), C.POINTER(C.c_void_p)]
        L.ep4_direct_init.restype = C.c_int
        L.ep4_direct_prefill.argtypes = [
            C.c_void_p,
            C.c_int32,
            C.POINTER(C.c_int32),
            C.c_uint32,
            C.c_uint32,
            C.POINTER(CEp4DirectSamplingParams),
            C.POINTER(C.c_int32),
            C.POINTER(C.c_int32),
            C.POINTER(C.c_uint32),
        ]
        L.ep4_direct_prefill.restype = C.c_int
        L.ep4_direct_decode_step.argtypes = [
            C.c_void_p,
            C.POINTER(CEp4DirectDecodeSlot),
            C.c_uint32,
            C.POINTER(CEp4DirectDecodeOut),
        ]
        L.ep4_direct_decode_step.restype = C.c_int
        L.ep4_direct_kv_export.argtypes = [
            C.c_void_p,
            C.c_int32,
            C.c_uint32,
            C.c_void_p,
            C.c_uint64,
            C.POINTER(CEp4DirectKvBlobMeta),
        ]
        L.ep4_direct_kv_export.restype = C.c_int
        L.ep4_direct_kv_import.argtypes = [
            C.c_void_p,
            C.c_int32,
            C.c_void_p,
            C.POINTER(CEp4DirectKvBlobMeta),
        ]
        L.ep4_direct_kv_import.restype = C.c_int
        L.ep4_direct_free_slot.argtypes = [C.c_void_p, C.c_int32]
        L.ep4_direct_free_slot.restype = C.c_int
        L.ep4_direct_get_stats.argtypes = [C.c_void_p, C.POINTER(CEp4DirectStats)]
        L.ep4_direct_get_stats.restype = C.c_int
        if hasattr(L, "ep4_direct_get_slot_caps"):
            L.ep4_direct_get_slot_caps.argtypes = [
                C.c_void_p,
                C.POINTER(C.c_uint32),
                C.c_uint32,
                C.POINTER(C.c_uint32),
            ]
            L.ep4_direct_get_slot_caps.restype = C.c_int
        L.ep4_direct_last_error.argtypes = [C.c_void_p]
        L.ep4_direct_last_error.restype = C.c_char_p
        L.ep4_direct_destroy.argtypes = [C.c_void_p]
        L.ep4_direct_destroy.restype = C.c_int

    def _err(self) -> str:
        raw = self.lib.ep4_direct_last_error(self.handle)
        return raw.decode("utf-8", errors="replace") if raw else ""

    @staticmethod
    def _to_csamp(s: SamplingCfg) -> CEp4DirectSamplingParams:
        return CEp4DirectSamplingParams(
            temperature=float(s.temperature),
            top_p=float(s.top_p),
            top_k=int(s.top_k),
            flags=int(s.flags),
            seed=int(s.seed),
        )

    def prefill(
        self,
        slot_id: int,
        tokens: Sequence[int] | np.ndarray,
        start_pos: int,
        sampling: SamplingCfg,
    ) -> tuple[int, list[int]]:
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        tok_ptr = arr.ctypes.data_as(C.POINTER(C.c_int32))
        csamp = self._to_csamp(sampling)
        first_tok = C.c_int32()
        draft_buf = (C.c_int32 * EP4_DIRECT_MAX_SPEC_OUT)()
        io_n = C.c_uint32(EP4_DIRECT_MAX_SPEC_OUT)
        rc = self.lib.ep4_direct_prefill(
            self.handle,
            int(slot_id),
            tok_ptr,
            int(arr.size),
            int(start_pos),
            C.byref(csamp),
            C.byref(first_tok),
            draft_buf,
            C.byref(io_n),
        )
        if rc != EP4_DIRECT_OK:
            raise RuntimeError(f"ep4_direct_prefill(slot={slot_id}) rc={rc}: {self._err()}")
        n_d = min(int(io_n.value), EP4_DIRECT_MAX_SPEC_OUT)
        return int(first_tok.value), [int(draft_buf[i]) for i in range(n_d)]

    def decode_step(
        self,
        slot_inputs: list[tuple[int, int, int, list[int] | None, SamplingCfg]],
    ) -> list[tuple[int, list[int], int, list[int]]]:
        n = len(slot_inputs)
        in_arr = (CEp4DirectDecodeSlot * n)()
        out_arr = (CEp4DirectDecodeOut * n)()
        keepalive: list[Any] = []

        dummy_draft = (C.c_int32 * 1)(0)
        dummy_ptr = C.cast(dummy_draft, C.POINTER(C.c_int32))
        for i, (sid, pos, anchor, ext_draft, samp) in enumerate(slot_inputs):
            if ext_draft is None:
                # NULL draft_tokens + n_draft=0 => use on-device 3-layer DSpark drafting!
                d_ptr = C.POINTER(C.c_int32)()
                n_d = 0
            elif len(ext_draft) == 0:
                # Non-NULL draft_tokens + n_draft=0 => explicit 0 drafts (1 row/slot, bypasses DSpark for high-C batches!)
                d_ptr = dummy_ptr
                n_d = 0
            else:
                d_np = np.ascontiguousarray(ext_draft[: self.max_draft_tokens], dtype=np.int32)
                keepalive.append(d_np)
                d_ptr = d_np.ctypes.data_as(C.POINTER(C.c_int32))
                n_d = int(d_np.size)
            in_arr[i] = CEp4DirectDecodeSlot(
                slot_id=int(sid),
                pos=int(pos),
                anchor_token=int(anchor),
                n_draft=n_d,
                draft_tokens=d_ptr,
                sampling=self._to_csamp(samp),
            )

        rc = self.lib.ep4_direct_decode_step(self.handle, in_arr, n, out_arr)
        if rc != EP4_DIRECT_OK:
            raise RuntimeError(f"ep4_direct_decode_step(n={n}) rc={rc}: {self._err()}")

        res: list[tuple[int, list[int], int, list[int]]] = []
        for i in range(n):
            o = out_arr[i]
            ne = min(max(0, int(o.n_emitted)), EP4_DIRECT_MAX_SPEC_OUT)
            nd = min(max(0, int(o.next_n_draft)), EP4_DIRECT_MAX_SPEC_OUT)
            res.append(
                (
                    int(o.slot_id),
                    [int(o.emitted_tokens[j]) for j in range(ne)],
                    int(o.n_accepted),
                    [int(o.next_draft_tokens[j]) for j in range(nd)],
                )
            )
        return res

    def kv_export(self, slot_id: int, end_pos: int) -> KvBlob:
        meta = CEp4DirectKvBlobMeta()
        rc = self.lib.ep4_direct_kv_export(self.handle, int(slot_id), int(end_pos), None, 0, C.byref(meta))
        if rc != EP4_DIRECT_OK:
            raise RuntimeError(f"ep4_direct_kv_export(query, slot={slot_id}) rc={rc}: {self._err()}")
        nb = int(meta.kv_nbytes)
        if nb <= 0:
            data_bytes = b""
        else:
            # Zero-copy direct DMA into a freshly allocated Python bytes object (eliminates 408 MiB arr.tobytes() copy!)
            _alloc = getattr(C.pythonapi, "PyBytes_FromStringAndSize", None)
            _as_str = getattr(C.pythonapi, "PyBytes_AsString", None)
            if _alloc is not None and _as_str is not None:
                _alloc.argtypes = [C.c_char_p, C.c_ssize_t]
                _alloc.restype = C.py_object
                _as_str.argtypes = [C.py_object]
                _as_str.restype = C.c_void_p
                data_bytes = _alloc(None, nb)
                dst_ptr = C.c_void_p(_as_str(data_bytes))
                rc = self.lib.ep4_direct_kv_export(
                    self.handle, int(slot_id), int(end_pos), dst_ptr, nb, C.byref(meta)
                )
                if rc != EP4_DIRECT_OK:
                    raise RuntimeError(f"ep4_direct_kv_export(copy, slot={slot_id}) rc={rc}: {self._err()}")
            else:
                arr = np.empty(nb, dtype=np.uint8)
                rc = self.lib.ep4_direct_kv_export(
                    self.handle, int(slot_id), int(end_pos), C.c_void_p(int(arr.ctypes.data)), nb, C.byref(meta)
                )
                if rc != EP4_DIRECT_OK:
                    raise RuntimeError(f"ep4_direct_kv_export(copy, slot={slot_id}) rc={rc}: {self._err()}")
                data_bytes = arr.tobytes()
        return KvBlob(
            data=data_bytes,
            end_pos=int(meta.end_pos),
            kv_align=max(1, int(meta.kv_align)),
            flags=int(meta.flags),
        )

    def kv_import(self, slot_id: int, blob: KvBlob) -> None:
        meta = CEp4DirectKvBlobMeta(
            kv_nbytes=len(blob.data),
            end_pos=int(blob.end_pos),
            kv_align=int(blob.kv_align),
            flags=int(blob.flags),
            reserved=0,
        )
        arr = np.frombuffer(blob.data, dtype=np.uint8)
        rc = self.lib.ep4_direct_kv_import(
            self.handle, int(slot_id), C.c_void_p(int(arr.ctypes.data)), C.byref(meta)
        )
        if rc != EP4_DIRECT_OK:
            raise RuntimeError(f"ep4_direct_kv_import(slot={slot_id}) rc={rc}: {self._err()}")

    def free_slot(self, slot_id: int) -> None:
        rc = self.lib.ep4_direct_free_slot(self.handle, int(slot_id))
        if rc != EP4_DIRECT_OK:
            raise RuntimeError(f"ep4_direct_free_slot({slot_id}) rc={rc}: {self._err()}")

    def stats(self) -> dict[str, Any]:
        st = CEp4DirectStats()
        rc = self.lib.ep4_direct_get_stats(self.handle, C.byref(st))
        if rc != EP4_DIRECT_OK:
            return {"free_kv_blocks": 0, "total_kv_blocks": 0}
        return {
            "vocab_size": int(st.vocab_size),
            "max_batch": int(st.max_batch),
            "max_seq_len": int(st.max_seq_len),
            "free_kv_blocks": int(st.free_kv_blocks),
            "total_kv_blocks": int(st.total_kv_blocks),
            "active_slots": int(st.active_slots),
            "hbm_allocated_bytes": int(st.hbm_allocated_bytes),
            "last_step_ms": float(st.last_step_ms),
        }

    def close(self) -> None:
        if getattr(self, "handle", None):
            try:
                self.lib.ep4_direct_destroy(self.handle)
            finally:
                self.handle = C.c_void_p()


class MockDirectBackend(DirectEngineBackend):
    """Deterministic pure-CPU backend implementing the exact `DirectEngineBackend` contract for unit tests.

    Simulates:
      - Exact per-slot KV token history + `kv_export` / `kv_import` serialization for Prefix Cache testing
        (including chunked prefill & intermediate checkpointing!),
      - Deterministic next-token rule that echoes repeated suffix patterns (so `FastPromptLookupDrafter` hits
        get multi-token speculative acceptance!), optional scripted golden replies for E2E mock testing,
        and fallback `(last_tok * 31 + pos * 17 + 13) % (vocab - 32) + 16`,
      - Configurable `prefill_tok_delay_s` and `step_delay_s` for testing Prefix Cache TTFT speedups,
        async cancellation, and draining!
    """

    def __init__(
        self,
        *,
        vocab_size: int = 129280,
        max_batch: int = 32,
        max_seq_len: int = 1048576,
        total_kv_blocks: int = 8192,
        eos_token_ids: Sequence[int] = (1,),
        step_delay_s: float = 0.0,
        prefill_tok_delay_s: float = 0.0,
        rank: int = 0,
        scripted_prefixes: dict[tuple[int, ...], list[int]] | None = None,
        needle_marker_seq: tuple[int, ...] | None = None,
        needle_reply_seq: list[int] | None = None,
        slot_kv_caps: Sequence[int] | None = None,
        enforce_slot_caps: bool = False,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.max_batch = int(max_batch)
        self.max_seq_len = int(max_seq_len)
        self.total_kv_blocks = int(total_kv_blocks)
        self.eos_token_ids = frozenset(int(x) for x in eos_token_ids)
        self.step_delay_s = float(step_delay_s)
        self.prefill_tok_delay_s = float(prefill_tok_delay_s)
        self.rank = int(rank)
        self._scripted: dict[tuple[int, ...], list[int]] = dict(scripted_prefixes or {})
        self._needle_marker = tuple(needle_marker_seq) if needle_marker_seq else None
        self._needle_reply = list(needle_reply_seq) if needle_reply_seq else None
        if slot_kv_caps is not None:
            caps = [int(c) for c in slot_kv_caps]
            while len(caps) < self.max_batch:
                caps.append(self.max_seq_len)
            self._slot_kv_caps: tuple[int, ...] = tuple(caps[: self.max_batch])
        else:
            self._slot_kv_caps = tuple([self.max_seq_len] * self.max_batch)
        self._enforce_slot_caps = bool(enforce_slot_caps)

        self._slots: dict[int, list[int]] = {}
        self._slot_script: dict[int, tuple[int, list[int]]] = {}
        self.prefill_calls: list[dict[str, Any]] = []
        self.kv_exports: int = 0
        self.kv_imports: int = 0
        self.ext_draft_steps: int = 0
        self.ext_draft_accepted: int = 0
        self.total_decode_steps: int = 0
        self.decode_flags_seen: list[int] = []

    def slot_kv_caps_list(self) -> list[int]:
        return list(self._slot_kv_caps)

    def slot_kv_cap(self, slot_id: int) -> int:
        if 0 <= int(slot_id) < len(self._slot_kv_caps):
            return int(self._slot_kv_caps[int(slot_id)])
        return int(self.max_seq_len)

    @staticmethod
    def _contains_subseq(hay: list[int], needle: tuple[int, ...]) -> bool:
        m = len(needle)
        if m == 0 or len(hay) < m:
            return False
        first = needle[0]
        lim = len(hay) - m + 1
        for i in range(lim):
            if hay[i] == first and tuple(hay[i : i + m]) == needle:
                return True
        return False

    def _match_script(self, slot_id: int, hist: list[int]) -> None:
        key = tuple(hist)
        if key in self._scripted:
            self._slot_script[slot_id] = (len(hist), list(self._scripted[key]))
            return
        if self._needle_marker and self._needle_reply and self._contains_subseq(hist, self._needle_marker):
            self._slot_script[slot_id] = (len(hist), list(self._needle_reply))
            return
        self._slot_script.pop(slot_id, None)

    def _predict_next(self, slot_id: int, history: list[int], sampling: SamplingCfg) -> int:
        sc = self._slot_script.get(slot_id)
        if sc is not None:
            base_len, seq = sc
            off = len(history) - base_len
            if 0 <= off < len(seq):
                return int(seq[off])
        # If the last 3 tokens occurred earlier in history, deterministically repeat the following token!
        n = len(history)
        if n >= 4:
            a, b, c = history[-3], history[-2], history[-1]
            for i in range(n - 4, -1, -1):
                if history[i] == a and history[i + 1] == b and history[i + 2] == c:
                    return int(history[i + 3])
        base = (int(history[-1]) * 31 + n * 17 + 13) % max(32, self.vocab_size - 32) + 16
        if sampling.temperature > 0.0:
            base = (base + int(sampling.seed & 0xFF)) % max(32, self.vocab_size - 32) + 16
        return int(base)

    def prefill(
        self,
        slot_id: int,
        tokens: Sequence[int] | np.ndarray,
        start_pos: int,
        sampling: SamplingCfg,
    ) -> tuple[int, list[int]]:
        if slot_id < 0 or slot_id >= self.max_batch:
            raise ValueError(f"slot_id {slot_id} out of range")
        tok_list = [int(t) for t in tokens]
        if self._enforce_slot_caps:
            cap_s = self.slot_kv_cap(slot_id)
            if int(start_pos) + len(tok_list) > cap_s:
                raise RuntimeError(
                    f"MockDirectBackend::prefill: sequence length {int(start_pos) + len(tok_list)} exceeds slot[{slot_id}] cap {cap_s}"
                )
        if self.prefill_tok_delay_s > 0.0 and tok_list:
            time.sleep(self.prefill_tok_delay_s * len(tok_list))
        if start_pos == 0:
            hist = list(tok_list)
        else:
            prev = self._slots.get(slot_id, [])
            if len(prev) < start_pos:
                raise RuntimeError(f"MockDirectBackend: slot {slot_id} KV length {len(prev)} < start_pos {start_pos}")
            hist = list(prev[:start_pos]) + tok_list
        self._slots[slot_id] = hist
        self._match_script(slot_id, hist)
        self.prefill_calls.append({"slot_id": slot_id, "start_pos": start_pos, "n_tokens": len(tok_list), "total_len": len(hist)})
        first_tok = self._predict_next(slot_id, hist, sampling)
        # Match C++ Dsv41FullEngine::prefill: `first_tok` is sampled from the last prompt token
        # and has NOT yet been forwarded into KV (`st.seq_len == start_pos + n_tokens`).
        return first_tok, []

    def decode_step(
        self,
        slot_inputs: list[tuple[int, int, int, list[int] | None, SamplingCfg]],
    ) -> list[tuple[int, list[int], int, list[int]]]:
        if self.step_delay_s > 0.0:
            time.sleep(self.step_delay_s)
        self.total_decode_steps += 1
        outs: list[tuple[int, list[int], int, list[int]]] = []
        for sid, pos, anchor, ext_draft, samp in slot_inputs:
            self.decode_flags_seen.append(int(samp.flags))
            if self._enforce_slot_caps:
                cap_s = self.slot_kv_cap(sid)
                n_d = len(ext_draft) if ext_draft is not None else 5
                if int(pos) + 1 + n_d > cap_s:
                    raise RuntimeError(
                        f"MockDirectBackend::decode_step: sequence exceeds slot[{sid}] cap {cap_s}"
                    )
            hist = self._slots[sid]
            # Exact C++ engine parity: KV holds 0..pos-1; this step forwards `anchor` at `pos`
            # plus any accepted drafts (`st.seq_len == pos + 1 + accepted`), while the final
            # bonus token is sampled but NOT yet forwarded into KV!
            if len(hist) == int(pos):
                hist.append(int(anchor))
            emitted: list[int] = []
            accepted = 0
            if ext_draft:
                self.ext_draft_steps += 1
                for d in ext_draft:
                    tgt = self._predict_next(sid, hist, samp)
                    emitted.append(tgt)
                    if tgt == int(d):
                        accepted += 1
                        hist.append(tgt)
                    else:
                        break
                else:
                    bonus = self._predict_next(sid, hist, samp)
                    emitted.append(bonus)
                self.ext_draft_accepted += accepted
            else:
                nxt = self._predict_next(sid, hist, samp)
                emitted.append(nxt)
            outs.append((sid, emitted, accepted, []))
        return outs

    def kv_export(self, slot_id: int, end_pos: int) -> KvBlob:
        hist = self._slots.get(slot_id, [])
        if end_pos > len(hist):
            raise RuntimeError(f"kv_export: end_pos {end_pos} > slot len {len(hist)}")
        self.kv_exports += 1
        arr = np.asarray(hist[:end_pos], dtype="<i4")
        # Include rank tag in flags so tests can verify rank-local shard ownership!
        return KvBlob(data=arr.tobytes(), end_pos=int(end_pos), kv_align=2, flags=1 | ((self.rank & 0xFF) << 8))

    def kv_import(self, slot_id: int, blob: KvBlob) -> None:
        self.kv_imports += 1
        arr = np.frombuffer(blob.data, dtype="<i4")
        if int(arr.size) != int(blob.end_pos):
            raise ValueError(f"kv_import corrupt blob: {arr.size} != {blob.end_pos}")
        self._slots[slot_id] = [int(x) for x in arr.tolist()]
        self._slot_script.pop(slot_id, None)

    def free_slot(self, slot_id: int) -> None:
        self._slots.pop(slot_id, None)
        self._slot_script.pop(slot_id, None)

    def stats(self) -> dict[str, Any]:
        used_blocks = sum((len(h) + BLOCK_TOKENS - 1) // BLOCK_TOKENS for h in self._slots.values())
        return {
            "vocab_size": self.vocab_size,
            "max_batch": self.max_batch,
            "max_seq_len": self.max_seq_len,
            "free_kv_blocks": max(0, self.total_kv_blocks - used_blocks),
            "total_kv_blocks": self.total_kv_blocks,
            "active_slots": len(self._slots),
            "hbm_allocated_bytes": 0,
            "last_step_ms": 0.1,
        }

    def close(self) -> None:
        self._slots.clear()
        self._slot_script.clear()


# =============================================================================
# 2B. Ultra-Low-Latency Binary Lockstep Control Channel (Rank 0 <-> Workers 1..W-1)
# =============================================================================
_HDR_STRUCT = struct.Struct("<BBI")        # opcode (u8), flags (u8), payload_len (u32)
_ACK_STRUCT = struct.Struct("<Bi")         # opcode (u8), rc (i32)
_HELLO_STRUCT = struct.Struct("<III")      # rank (u32), world_size (u32), pid (u32)
_PREFILL_STRUCT = struct.Struct("<iIIIffIIQ")  # slot, n_tok, start_pos, flags, temp, top_p, top_k, rsv, seed
_DECODE_HDR = struct.Struct("<I")          # n_slots
_DECODE_SLOT = struct.Struct("<iiiiffIIQ") # slot, pos, anchor, n_draft (-1=None), temp, top_p, top_k, flags, seed
_KV_SAVE_HDR = struct.Struct("<iIH")       # slot, end_pos, n_evict (followed by 16B key + n_evict*16B)
_KV_RESTORE_HDR = struct.Struct("<i")      # slot (followed by 16B key)
_KV_EVICT_HDR = struct.Struct("<H")        # n_evict (followed by n_evict*16B)
_FREE_SLOT_STRUCT = struct.Struct("<i")    # slot

OP_HELLO = 1
OP_PREFILL = 2
OP_DECODE_STEP = 3
OP_KV_SAVE = 4
OP_KV_RESTORE = 5
OP_KV_EVICT = 6
OP_FREE_SLOT = 7
OP_DRAIN_STOP = 8
OP_ACK = 9


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r == 0:
            raise EOFError("Lockstep control socket closed")
        got += r
    return bytes(buf)


def _send_frame(sock: socket.socket, opcode: int, payload: bytes = b"", flags: int = 0) -> None:
    hdr = _HDR_STRUCT.pack(opcode, flags, len(payload))
    if payload:
        sock.sendall(hdr + payload)
    else:
        sock.sendall(hdr)


def _recv_frame(sock: socket.socket) -> tuple[int, int, bytes]:
    op, flags, plen = _HDR_STRUCT.unpack(_recv_exact(sock, _HDR_STRUCT.size))
    payload = _recv_exact(sock, plen) if plen else b""
    return op, flags, payload


def _send_ack(sock: socket.socket, rc: int) -> None:
    sock.sendall(_ACK_STRUCT.pack(OP_ACK, int(rc)))


def _recv_ack(sock: socket.socket) -> int:
    op, rc = _ACK_STRUCT.unpack(_recv_exact(sock, _ACK_STRUCT.size))
    if op != OP_ACK:
        raise RuntimeError(f"Expected OP_ACK ({OP_ACK}), got opcode={op}")
    return int(rc)


def _configure_ctrl_sock(sock: socket.socket, is_tcp: bool) -> None:
    if is_tcp:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class LockstepControlHub:
    """Rank-0 persistent binary control server driving Worker Ranks `1..world_size-1` in lockstep."""

    def __init__(
        self,
        world_size: int,
        *,
        ctrl_sock: str | None = None,
        ctrl_port: int | None = None,
        accept_timeout_s: float = 60.0,
    ) -> None:
        if world_size < 2:
            raise ValueError(f"LockstepControlHub requires world_size >= 2, got {world_size}")
        self.world_size = int(world_size)
        self.ctrl_sock = ctrl_sock
        self.ctrl_port = ctrl_port
        self.accept_timeout_s = float(accept_timeout_s)
        self._is_tcp = bool(ctrl_port and not ctrl_sock)
        self._srv: socket.socket | None = None
        self._workers: dict[int, socket.socket] = {}
        self.worker_pids: dict[int, int] = {}
        self.ipc_calls: int = 0
        self.last_ipc_us: float = 0.0

    def bind_and_wait_workers(self) -> None:
        """Bind control listener and wait for all workers `1..world_size-1` to complete OP_HELLO."""
        if self._is_tcp:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", int(self.ctrl_port or 0)))
        else:
            if not self.ctrl_sock:
                raise ValueError("LockstepControlHub requires ctrl_sock or ctrl_port")
            sp = Path(self.ctrl_sock)
            sp.parent.mkdir(parents=True, exist_ok=True)
            if sp.exists():
                sp.unlink()
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(sp))
            try:
                os.chmod(str(sp), 0o660)
            except OSError:
                pass
        srv.listen(self.world_size * 2)
        srv.settimeout(self.accept_timeout_s)
        self._srv = srv

        deadline = time.monotonic() + self.accept_timeout_s
        while len(self._workers) < self.world_size - 1:
            rem = deadline - time.monotonic()
            if rem <= 0:
                missing = sorted(set(range(1, self.world_size)) - set(self._workers.keys()))
                raise TimeoutError(f"Timed out waiting for worker ranks {missing} on control channel")
            srv.settimeout(min(1.0, rem))
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            _configure_ctrl_sock(conn, self._is_tcp)
            conn.settimeout(30.0)
            op, _flags, payload = _recv_frame(conn)
            if op != OP_HELLO or len(payload) != _HELLO_STRUCT.size:
                conn.close()
                raise RuntimeError(f"Bad worker handshake op={op} len={len(payload)}")
            rk, ws, pid = _HELLO_STRUCT.unpack(payload)
            if ws != self.world_size or rk < 1 or rk >= self.world_size or rk in self._workers:
                _send_ack(conn, -1)
                conn.close()
                raise RuntimeError(f"Invalid worker hello rank={rk} world={ws}")
            conn.settimeout(None)
            self._workers[rk] = conn
            self.worker_pids[rk] = pid
            _send_ack(conn, 0)

    def broadcast(self, opcode: int, payload: bytes = b"") -> None:
        hdr = _HDR_STRUCT.pack(opcode, 0, len(payload))
        msg = hdr + payload if payload else hdr
        for rk in range(1, self.world_size):
            self._workers[rk].sendall(msg)

    def gather_acks(self, *, allow_nonzero: bool = False) -> list[int]:
        rcs: list[int] = []
        for rk in range(1, self.world_size):
            rc = _recv_ack(self._workers[rk])
            rcs.append(rc)
        if not allow_nonzero and any(rc != 0 for rc in rcs):
            raise RuntimeError(f"Lockstep worker failure: ack_rcs={rcs}")
        return rcs

    def stop_workers(self) -> None:
        if self._workers:
            for rk, conn in list(self._workers.items()):
                try:
                    conn.settimeout(2.0)
                    _send_frame(conn, OP_DRAIN_STOP)
                except OSError:
                    pass
            for rk, conn in list(self._workers.items()):
                try:
                    _recv_ack(conn)
                except Exception:
                    pass
                try:
                    conn.close()
                except OSError:
                    pass
            self._workers.clear()
        if self._srv is not None:
            try:
                self._srv.close()
            except OSError:
                pass
            self._srv = None
        if self.ctrl_sock and not self._is_tcp:
            try:
                if os.path.exists(self.ctrl_sock):
                    os.unlink(self.ctrl_sock)
            except OSError:
                pass


class LockstepCoordinatorBackend(DirectEngineBackend):
    """Wraps Rank 0's local `DirectEngineBackend` + `LockstepControlHub` so every device op
    broadcasts compact binary control frames to Ranks `1..W-1` and executes in lockstep."""

    def __init__(self, local: DirectEngineBackend, hub: LockstepControlHub) -> None:
        self.local = local
        self.hub = hub
        self.vocab_size = local.vocab_size
        self.eos_token_ids = local.eos_token_ids
        self.max_batch = local.max_batch
        self.max_seq_len = local.max_seq_len

    def prefill(
        self,
        slot_id: int,
        tokens: Sequence[int] | np.ndarray,
        start_pos: int,
        sampling: SamplingCfg,
    ) -> tuple[int, list[int]]:
        arr = _tokens_to_i32(tokens)
        payload = (
            _PREFILL_STRUCT.pack(
                int(slot_id),
                int(arr.size),
                int(start_pos),
                0,
                float(sampling.temperature),
                float(sampling.top_p),
                int(sampling.top_k),
                0,
                int(sampling.seed),
            )
            + arr.tobytes()
        )
        t0 = time.perf_counter()
        self.hub.broadcast(OP_PREFILL, payload)
        local_exc: BaseException | None = None
        res: tuple[int, list[int]] | None = None
        try:
            res = self.local.prefill(slot_id, arr, start_pos, sampling)
        except BaseException as exc:
            local_exc = exc
        # ALWAYS drain worker ACKs before raising so Rank-0 <-> Worker pipes NEVER desync!
        worker_rcs = self.hub.gather_acks(allow_nonzero=True)
        self.hub.ipc_calls += 1
        self.hub.last_ipc_us = (time.perf_counter() - t0) * 1e6
        if local_exc is not None:
            raise local_exc
        if any(rc != 0 for rc in worker_rcs):
            raise RuntimeError(f"Lockstep worker failure in prefill: ack_rcs={worker_rcs}")
        assert res is not None
        return res

    def decode_step(
        self,
        slot_inputs: list[tuple[int, int, int, list[int] | None, SamplingCfg]],
    ) -> list[tuple[int, list[int], int, list[int]]]:
        parts: list[bytes] = [_DECODE_HDR.pack(len(slot_inputs))]
        for sid, pos, anchor, ext_draft, samp in slot_inputs:
            if ext_draft is None:
                parts.append(
                    _DECODE_SLOT.pack(
                        int(sid), int(pos), int(anchor), -1,
                        float(samp.temperature), float(samp.top_p), int(samp.top_k), int(samp.flags), int(samp.seed),
                    )
                )
            else:
                d_arr = _tokens_to_i32(ext_draft)
                parts.append(
                    _DECODE_SLOT.pack(
                        int(sid), int(pos), int(anchor), int(d_arr.size),
                        float(samp.temperature), float(samp.top_p), int(samp.top_k), int(samp.flags), int(samp.seed),
                    )
                )
                if d_arr.size:
                    parts.append(d_arr.tobytes())
        payload = b"".join(parts)
        t0 = time.perf_counter()
        self.hub.broadcast(OP_DECODE_STEP, payload)
        local_exc: BaseException | None = None
        res: list[tuple[int, list[int], int, list[int]]] | None = None
        try:
            res = self.local.decode_step(slot_inputs)
        except BaseException as exc:
            local_exc = exc
        # ALWAYS drain worker ACKs before raising so Rank-0 <-> Worker pipes NEVER desync!
        worker_rcs = self.hub.gather_acks(allow_nonzero=True)
        self.hub.ipc_calls += 1
        self.hub.last_ipc_us = (time.perf_counter() - t0) * 1e6
        if local_exc is not None:
            raise local_exc
        if any(rc != 0 for rc in worker_rcs):
            raise RuntimeError(f"Lockstep worker failure in decode_step: ack_rcs={worker_rcs}")
        assert res is not None
        return res

    def kv_export(self, slot_id: int, end_pos: int) -> KvBlob:
        return self.local.kv_export(slot_id, end_pos)

    def kv_import(self, slot_id: int, blob: KvBlob) -> None:
        self.local.kv_import(slot_id, blob)

    def kv_save_lockstep(self, slot_id: int, end_pos: int, snap_key: bytes, evicted_keys: Sequence[bytes] = ()) -> KvBlob:
        ev = [bytes(k) for k in evicted_keys if len(k) == 16]
        payload = _KV_SAVE_HDR.pack(int(slot_id), int(end_pos), len(ev)) + snap_key + b"".join(ev)
        self.hub.broadcast(OP_KV_SAVE, payload)
        local_exc: BaseException | None = None
        blob: KvBlob | None = None
        try:
            blob = self.local.kv_export(slot_id, end_pos)
        except BaseException as exc:
            local_exc = exc
        worker_rcs = self.hub.gather_acks(allow_nonzero=True)
        if local_exc is not None:
            raise local_exc
        if any(rc != 0 for rc in worker_rcs):
            raise RuntimeError(f"Lockstep worker failure in kv_save: ack_rcs={worker_rcs}")
        assert blob is not None
        return blob

    def kv_restore_lockstep(self, slot_id: int, snap_key: bytes, local_blob: KvBlob) -> bool:
        payload = _KV_RESTORE_HDR.pack(int(slot_id)) + snap_key
        self.hub.broadcast(OP_KV_RESTORE, payload)
        local_ok = True
        try:
            self.local.kv_import(slot_id, local_blob)
        except Exception:
            local_ok = False
        rcs = self.hub.gather_acks(allow_nonzero=True)
        return local_ok and all(rc == 0 for rc in rcs)

    def kv_evict_lockstep(self, evicted_keys: Sequence[bytes]) -> None:
        ev = [bytes(k) for k in evicted_keys if len(k) == 16]
        if not ev:
            return
        payload = _KV_EVICT_HDR.pack(len(ev)) + b"".join(ev)
        self.hub.broadcast(OP_KV_EVICT, payload)
        self.hub.gather_acks()

    def free_slot(self, slot_id: int) -> None:
        self.hub.broadcast(OP_FREE_SLOT, _FREE_SLOT_STRUCT.pack(int(slot_id)))
        local_exc: BaseException | None = None
        try:
            self.local.free_slot(slot_id)
        except BaseException as exc:
            local_exc = exc
        worker_rcs = self.hub.gather_acks(allow_nonzero=True)
        if local_exc is not None:
            raise local_exc
        if any(rc != 0 for rc in worker_rcs):
            raise RuntimeError(f"Lockstep worker failure in free_slot: ack_rcs={worker_rcs}")

    def slot_kv_caps_list(self) -> list[int]:
        return self.local.slot_kv_caps_list()

    def slot_kv_cap(self, slot_id: int) -> int:
        return self.local.slot_kv_cap(slot_id)

    def stats(self) -> dict[str, Any]:
        st = self.local.stats()
        st["world_size"] = self.hub.world_size
        st["ipc_calls"] = self.hub.ipc_calls
        st["last_ipc_us"] = round(self.hub.last_ipc_us, 2)
        return st

    def close(self) -> None:
        try:
            self.hub.stop_workers()
        finally:
            self.local.close()


def run_worker_rank(
    backend: DirectEngineBackend,
    *,
    rank: int,
    world_size: int,
    ctrl_sock: str | None = None,
    ctrl_port: int | None = None,
    connect_timeout_s: float = 60.0,
    heartbeat_shm: str | None = None,
) -> int:
    """Worker rank (`1..world_size-1`) lockstep execution loop + rank-local Host-RAM KV shard store."""
    hb_board: P.HeartbeatBoard | None = None
    hb_seq = 0
    if heartbeat_shm:
        try:
            hb_board = P.HeartbeatBoard(heartbeat_shm, world=world_size, create=False)
        except FileNotFoundError:
            hb_board = None

    def _beat(phase: str) -> None:
        nonlocal hb_seq
        if hb_board is not None:
            hb_seq += 1
            hb_board.write(rank, hb_seq, phase, os.getpid())

    _beat(P.PHASE_STARTING)
    is_tcp = bool(ctrl_port and not ctrl_sock)
    deadline = time.monotonic() + float(connect_timeout_s)
    conn: socket.socket | None = None

    while conn is None:
        try:
            if is_tcp:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect(("127.0.0.1", int(ctrl_port or 0)))
            else:
                if not ctrl_sock:
                    raise ValueError("Worker requires --ctrl-sock or --ctrl-port")
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(ctrl_sock)
            _configure_ctrl_sock(s, is_tcp)
            conn = s
        except OSError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Worker rank {rank}: timed out connecting to control channel")
            time.sleep(0.01)

    local_kv: dict[bytes, KvBlob] = {}
    try:
        _send_frame(conn, OP_HELLO, _HELLO_STRUCT.pack(int(rank), int(world_size), os.getpid()))
        rc0 = _recv_ack(conn)
        if rc0 != 0:
            raise RuntimeError(f"Worker rank {rank}: handshake rejected rc={rc0}")

        _beat(P.PHASE_IDLE)
        while True:
            try:
                op, _flags, payload = _recv_frame(conn)
            except EOFError:
                break

            if op == OP_DRAIN_STOP:
                _send_ack(conn, 0)
                break

            _beat(P.PHASE_STEP)
            rc = 0
            try:
                if op == OP_PREFILL:
                    slot_id, n_tok, start_pos, _fl, temp, top_p, top_k, _rsv, seed = _PREFILL_STRUCT.unpack_from(payload, 0)
                    toks = np.frombuffer(payload, dtype="<i4", count=n_tok, offset=_PREFILL_STRUCT.size)
                    samp = SamplingCfg(temperature=temp, top_p=top_p, top_k=top_k, seed=seed)
                    backend.prefill(slot_id, toks, start_pos, samp)

                elif op == OP_DECODE_STEP:
                    (n_slots,) = _DECODE_HDR.unpack_from(payload, 0)
                    off = _DECODE_HDR.size
                    slot_inputs: list[tuple[int, int, int, list[int] | None, SamplingCfg]] = []
                    for _ in range(n_slots):
                        sid, pos, anchor, n_d, temp, top_p, top_k, s_flags, seed = _DECODE_SLOT.unpack_from(payload, off)
                        off += _DECODE_SLOT.size
                        ext_draft: list[int] | None = None
                        if n_d >= 0:
                            ext_draft = np.frombuffer(payload, dtype="<i4", count=n_d, offset=off).tolist()
                            off += n_d * 4
                        slot_inputs.append(
                            (sid, pos, anchor, ext_draft, SamplingCfg(temperature=temp, top_p=top_p, top_k=top_k, seed=seed, flags=int(s_flags)))
                        )
                    backend.decode_step(slot_inputs)

                elif op == OP_KV_SAVE:
                    slot_id, end_pos, n_ev = _KV_SAVE_HDR.unpack_from(payload, 0)
                    off = _KV_SAVE_HDR.size
                    snap_key = payload[off : off + 16]
                    off += 16
                    for _ in range(n_ev):
                        ek = payload[off : off + 16]
                        off += 16
                        local_kv.pop(ek, None)
                    blob = backend.kv_export(slot_id, end_pos)
                    local_kv[snap_key] = blob

                elif op == OP_KV_RESTORE:
                    (slot_id,) = _KV_RESTORE_HDR.unpack_from(payload, 0)
                    snap_key = payload[_KV_RESTORE_HDR.size : _KV_RESTORE_HDR.size + 16]
                    blob = local_kv.get(snap_key)
                    if blob is None:
                        rc = -2
                    else:
                        backend.kv_import(slot_id, blob)

                elif op == OP_KV_EVICT:
                    (n_ev,) = _KV_EVICT_HDR.unpack_from(payload, 0)
                    off = _KV_EVICT_HDR.size
                    for _ in range(n_ev):
                        local_kv.pop(payload[off : off + 16], None)
                        off += 16

                elif op == OP_FREE_SLOT:
                    (slot_id,) = _FREE_SLOT_STRUCT.unpack_from(payload, 0)
                    backend.free_slot(slot_id)

                else:
                    rc = -99
            except Exception:
                rc = -1
            _send_ack(conn, rc)
            _beat(P.PHASE_IDLE)
    finally:
        local_kv.clear()
        try:
            conn.close()
        except OSError:
            pass
        _beat(P.PHASE_STOPPED)
        if hb_board is not None:
            hb_board.close()
        backend.close()
    return 0


# =============================================================================
# 3. Host-RAM LRU Prefix Cache with Intermediate Checkpointing (`checkpoint_stride`)
# =============================================================================
@dataclass
class _BlobSnap:
    key: bytes
    scope: str
    end_pos: int
    blob: KvBlob
    nbytes: int


class DirectBlobPrefixCache:
    """Thread-safe Host-RAM LRU Prefix Cache matching `prefix_cache` semantics (zero torch!).

    - Keyed by `(cache_scope, chained BLAKE2b prefix hash)` with `page_tokens` granularity + exact tail hash,
    - Strict proper-prefix matching (`matched < len(tokens)`),
    - Optional `checkpoint_stride` (default `4096` tokens) so long RAG/document prompts save intermediate
      aligned KV checkpoints (`4096, 8192, ...`) BEFORE the question tail (`archive + q1` -> `archive + q2` HIT!),
    - Strict `max_bytes` `OrderedDict` LRU eviction protected by `threading.RLock`, returning evicted
      16-byte keys so 4-rank worker stores stay 100% cache-coherent with zero cross-rank KV-byte IPC!
    """

    def __init__(
        self,
        max_bytes: int = DEFAULT_MAX_BYTES,
        page_tokens: int = DEFAULT_PAGE_TOKENS,
        min_tokens: int = DEFAULT_MIN_TOKENS,
        kv_align: int = 2,
        checkpoint_stride: int = DEFAULT_CHECKPOINT_STRIDE,
        namespace: str = "dsv41-direct-v1",
    ) -> None:
        self.max_bytes = max(1, int(max_bytes))
        self.page_tokens = max(1, int(page_tokens))
        self.min_tokens = max(1, int(min_tokens))
        self.kv_align = max(1, int(kv_align))
        cs = max(0, int(checkpoint_stride))
        if cs > 0:
            cs = max(self.min_tokens, cs - (cs % self.kv_align))
        self.checkpoint_stride = cs
        self._seed = hashlib.blake2b(f"{namespace}|P={self.page_tokens}".encode("utf-8"), digest_size=16).digest()

        self._lock = threading.RLock()
        self._snaps: OrderedDict[bytes, _BlobSnap] = OrderedDict()
        self._by_base: dict[tuple[str, bytes], list[bytes]] = {}
        self._used_bytes = 0

        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.restored_tokens = 0
        self.saved_tokens = 0

    def _chain(self, prev: bytes, chunk_i32: np.ndarray) -> bytes:
        h = hashlib.blake2b(prev, digest_size=16)
        h.update(memoryview(chunk_i32).cast("B"))
        return h.digest()

    def _snap_key(self, scope: str, base_hash: bytes, end_pos: int, tail_i32: np.ndarray) -> bytes:
        h = hashlib.blake2b(b"DSNAP", digest_size=16)
        h.update(scope.encode("utf-8"))
        h.update(b"\x00")
        h.update(base_hash)
        h.update(struct.pack("<Q", int(end_pos)))
        if tail_i32.size:
            h.update(memoryview(tail_i32).cast("B"))
        return h.digest()

    def compute_key(self, tokens: Sequence[int] | np.ndarray, end_pos: int, scope: str | None = None) -> tuple[bytes, bytes, int]:
        """Compute `(snap_key_16B, base_hash_16B, aligned_pos)` deterministically for prefix `tokens[:end_pos]`."""
        toks = _tokens_to_i32(tokens)
        sc = "" if scope is None else str(scope)
        pos = int(end_pos) - (int(end_pos) % self.kv_align)
        P_tok = self.page_tokens
        whole = pos // P_tok
        h = self._seed
        for c in range(whole):
            h = self._chain(h, toks[c * P_tok : (c + 1) * P_tok])
        sk = self._snap_key(sc, h, pos, toks[whole * P_tok : pos])
        return sk, h, pos

    def has_key(self, snap_key: bytes) -> bool:
        with self._lock:
            return snap_key in self._snaps

    def prompt_save_pos(self, total_tokens: int) -> int:
        """Return the aligned prompt-end snapshot position strictly `< total_tokens` when possible.

        Stopping strictly before `total_tokens - 1` (i.e. `L - 2` for even `L`, `L - 1` for odd `L`)
        ensures snapshots sit BEFORE mutable turn-end tokens like `<think>` (so default thinking-mode
        Turn 2 hits ~100%) and remain matchable by exact prompt retries (`pos < L`).
        """
        if total_tokens < self.min_tokens:
            return 0
        strict_sp = (total_tokens - 1) - ((total_tokens - 1) % self.kv_align)
        if strict_sp >= self.min_tokens:
            return strict_sp
        final_sp = total_tokens - (total_tokens % self.kv_align)
        return final_sp if final_sp >= self.min_tokens else 0

    def plan_checkpoints(
        self,
        total_tokens: int,
        start_pos: int = 0,
        hints: Sequence[int] = (),
    ) -> list[int]:
        """Return aligned intermediate prefix checkpoint positions strictly between `start_pos` and `prompt_save_pos`.

        - For small test/RAG strides (`stride < 4096`), preserves exact `stride` spacing (`256, 512, ...`).
        - For production CP4 strides (`stride >= 4096`, default `4096`):
            * `(2K, 4K]` (`min_cp = stride // 2`): single `2K` checkpoint (1 full CP4 round).
            * `(4K, 32K]`: up to 2 CP4-aligned checkpoints (`16K` anchor if below prompt + deepest `4K` multiple),
              so shared 2K-32K system/RAG prefixes achieve >95% hit with minimal export overhead.
            * `(32K, 160K]`: deepest `32K` checkpoint (plus `+16K` when tail >= 16K).
            * `> 160K` (256K-1M): sparse `128K` checkpoints.
        - Optional explicit `hints` (e.g. exact system-prompt/tool-schema boundary from the OpenAI codec)
          are merged and deduplicated cleanly.
        """
        prompt_sp = self.prompt_save_pos(total_tokens)
        if prompt_sp <= start_pos:
            return []

        auto_pts: list[int] = []
        stride = self.checkpoint_stride
        if stride > 0 and total_tokens > min(stride, max(self.min_tokens, stride // 2)):
            if stride < 4096:
                pos = stride
                while pos < total_tokens:
                    if pos > start_pos and pos >= self.min_tokens:
                        auto_pts.append(pos)
                    pos += stride
            else:
                min_cp = max(self.min_tokens, (stride // 2) - ((stride // 2) % self.kv_align))  # 2K
                mid_stride = stride * 4         # 16K at stride=4096
                coarse_stride = stride * 8      # 32K at stride=4096
                ultra_cap = stride * 40         # 160K at stride=4096
                ultra_stride = stride * 32      # 128K at stride=4096

                def _add(p: int) -> None:
                    if p > start_pos and p >= self.min_tokens and p < prompt_sp and p not in auto_pts:
                        auto_pts.append(p)

                if total_tokens <= stride:
                    if prompt_sp > min_cp:
                        _add(min_cp)
                elif total_tokens <= coarse_stride:
                    if prompt_sp > mid_stride:
                        _add(mid_stride)
                    deepest = ((prompt_sp - 1) // stride) * stride
                    _add(deepest)
                elif total_tokens <= ultra_cap:
                    deepest_c = ((prompt_sp - 1) // coarse_stride) * coarse_stride
                    _add(deepest_c)
                    if deepest_c + mid_stride < prompt_sp:
                        _add(deepest_c + mid_stride)
                else:
                    pos = ultra_stride
                    while pos < prompt_sp:
                        _add(pos)
                        pos += ultra_stride

        # Merge explicit boundary hints (e.g. exact system+tools prefix end), keeping hints over
        # nearby auto checkpoints within 256 tokens to avoid redundant exports.
        hint_pts: list[int] = []
        for raw_h in hints:
            hp = int(raw_h) - (int(raw_h) % self.kv_align)
            if hp > start_pos and hp >= self.min_tokens and hp < prompt_sp and (prompt_sp - hp) >= 2:
                if hp not in hint_pts:
                    hint_pts.append(hp)
        if not hint_pts:
            auto_pts.sort()
            return auto_pts

        merged = list(hint_pts)
        for ap in auto_pts:
            if all(abs(ap - hp) > 256 for hp in hint_pts):
                merged.append(ap)
        merged.sort()
        return merged

    def _drop_locked(self, key: bytes, count_evict: bool = True) -> None:
        snap = self._snaps.pop(key, None)
        if snap is None:
            return
        self._used_bytes = max(0, self._used_bytes - snap.nbytes)
        for bk, lst in list(self._by_base.items()):
            if key in lst:
                lst.remove(key)
                if not lst:
                    del self._by_base[bk]
                break
        if count_evict:
            self.evictions += 1

    def put_with_key(
        self,
        tokens: Sequence[int] | np.ndarray,
        end_pos: int,
        blob: KvBlob,
        scope: str | None = None,
    ) -> tuple[bytes | None, list[bytes]]:
        """Insert snapshot and return `(snap_key_or_None, list_of_evicted_keys)`."""
        toks = _tokens_to_i32(tokens)
        sc = "" if scope is None else str(scope)
        sk, h, pos = self.compute_key(toks, end_pos, scope=sc)
        if pos < self.min_tokens or pos > int(toks.size) or pos != int(blob.end_pos):
            return None, []
        nb = len(blob.data)
        if nb > self.max_bytes:
            return None, []

        evicted: list[bytes] = []
        with self._lock:
            if sk in self._snaps:
                self._snaps.move_to_end(sk, last=True)
                return sk, []
            while self._used_bytes + nb > self.max_bytes and self._snaps:
                old_k = next(iter(self._snaps))
                self._drop_locked(old_k, count_evict=True)
                evicted.append(old_k)
            if self._used_bytes + nb > self.max_bytes:
                return None, evicted
            self._snaps[sk] = _BlobSnap(key=sk, scope=sc, end_pos=pos, blob=blob, nbytes=nb)
            self._by_base.setdefault((sc, h), []).append(sk)
            self._used_bytes += nb
            self.saved_tokens += pos
            return sk, evicted

    def put(self, tokens: Sequence[int] | np.ndarray, end_pos: int, blob: KvBlob, scope: str | None = None) -> bool:
        sk, _ev = self.put_with_key(tokens, end_pos, blob, scope=scope)
        return sk is not None

    def match_with_key(self, tokens: Sequence[int] | np.ndarray, scope: str | None = None) -> tuple[int, bytes | None, KvBlob | None]:
        """Return `(matched_tokens, snap_key, KvBlob)` with strict `matched_tokens < len(tokens)`."""
        toks = _tokens_to_i32(tokens)
        L = int(toks.size)
        sc = "" if scope is None else str(scope)
        if L <= 1:
            with self._lock:
                self.misses += 1
            return 0, None, None

        P_tok = self.page_tokens
        max_whole = L // P_tok
        best_pos = 0
        best_snap: _BlobSnap | None = None

        with self._lock:
            def _scan(base_h: bytes, whole_idx: int) -> None:
                nonlocal best_pos, best_snap
                cand = self._by_base.get((sc, base_h))
                if not cand:
                    return
                base_tok = whole_idx * P_tok
                for sk in cand:
                    snap = self._snaps.get(sk)
                    if snap is None:
                        continue
                    pos = snap.end_pos
                    if pos >= L or pos <= best_pos:
                        continue
                    if self._snap_key(sc, base_h, pos, toks[base_tok:pos]) == sk:
                        best_pos = pos
                        best_snap = snap

            _scan(self._seed, 0)
            h = self._seed
            for c in range(max_whole):
                h = self._chain(h, toks[c * P_tok : (c + 1) * P_tok])
                _scan(h, c + 1)

            if best_snap is None:
                self.misses += 1
                return 0, None, None

            self._snaps.move_to_end(best_snap.key, last=True)
            self.hits += 1
            self.restored_tokens += best_pos
            return best_pos, best_snap.key, best_snap.blob

    def match(self, tokens: Sequence[int] | np.ndarray, scope: str | None = None) -> tuple[int, KvBlob | None]:
        pos, _sk, blob = self.match_with_key(tokens, scope=scope)
        return pos, blob

    def stats(self) -> dict[str, Any]:
        with self._lock:
            tot = self.hits + self.misses
            return {
                "used_bytes": self._used_bytes,
                "max_bytes": self.max_bytes,
                "snapshots": len(self._snaps),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / tot, 4) if tot else 0.0,
                "evictions": self.evictions,
                "restored_tokens": self.restored_tokens,
                "saved_tokens": self.saved_tokens,
                "checkpoint_stride": self.checkpoint_stride,
            }


# =============================================================================
# 4. Async Unix-Socket Listener + Continuous-Batching Pod Server (Rank 0)
# =============================================================================
@dataclass
class _PendingReq:
    id: str
    conn_id: int
    tokens: list[int] | array
    prompt_tokens: int
    sampling: SamplingCfg
    cache_scope: str | None = None
    priority: int = 0
    prefix_hints: tuple[int, ...] = ()


@dataclass
class _ActiveReq:
    id: str
    conn_id: int
    slot_id: int
    prompt_tokens: int
    sampling: SamplingCfg
    cache_scope: str | None
    all_tokens: list[int]
    drafter: FastPromptLookupDrafter
    anchor_token: int
    sent: int = 1
    pos: int = 0
    kv_seq_len: int = 0
    cached_tokens: int = 0
    pending_prompt_sp: int = 0
    slot_cap: int = 1048576
    priority: int = 0


@dataclass
class _SwappedReq:
    req: _ActiveReq
    snap_key: bytes
    snap_pos: int
    blob: KvBlob


@dataclass
class _InflightPrefill:
    pr: _PendingReq
    slot_id: int
    toks_list: list[int]
    cur_pos: int
    ckpts: deque[int]
    chunk_tokens: int = 16384
    cached_tokens: int = 0


class DirectPodServer:
    """Drop-in Direct-SCAL pod server speaking `server/core/protocol.py` over a Unix domain socket."""

    def __init__(
        self,
        socket_path: str | Path,
        backend: DirectEngineBackend,
        *,
        pod_name: str = "direct-pod0",
        heartbeat_s: float = 1.0,
        heartbeat_shm: str | None = None,
        heartbeat_world: int = 4,
        rank: int = 0,
        max_queue: int = 256,
        enable_prefix_cache: bool = True,
        prefix_cache_max_bytes: int = DEFAULT_MAX_BYTES,
        prefix_cache_min_tokens: int = DEFAULT_MIN_TOKENS,
        prefix_cache_page_tokens: int = DEFAULT_PAGE_TOKENS,
        prefix_checkpoint_stride: int = DEFAULT_CHECKPOINT_STRIDE,
        enable_prompt_lookup: bool = True,
        max_draft_tokens: int = 15,
        min_lookup_draft: int = 3,
        enable_preempt_swap: bool | None = None,
    ) -> None:
        self.socket_path = str(socket_path)
        self.backend = backend
        self.pod_name = str(pod_name)
        self.heartbeat_s = max(0.05, float(heartbeat_s))
        self.max_queue = int(max_queue)
        self.rank = int(rank)
        self.enable_prompt_lookup = bool(enable_prompt_lookup)
        self.max_draft_tokens = min(EP4_DIRECT_MAX_SPEC_OUT - 1, max(0, int(max_draft_tokens)))
        self.min_lookup_draft = max(1, int(min_lookup_draft))
        if enable_preempt_swap is None:
            self.enable_preempt_swap = os.environ.get("EP4_PREEMPT_SWAP", "1") != "0"
        else:
            self.enable_preempt_swap = bool(enable_preempt_swap)

        self.prefix_cache: DirectBlobPrefixCache | None = (
            DirectBlobPrefixCache(
                max_bytes=prefix_cache_max_bytes,
                page_tokens=prefix_cache_page_tokens,
                min_tokens=prefix_cache_min_tokens,
                checkpoint_stride=prefix_checkpoint_stride,
            )
            if enable_prefix_cache
            else None
        )

        self._hb_board: P.HeartbeatBoard | None = None
        if heartbeat_shm:
            try:
                self._hb_board = P.HeartbeatBoard(heartbeat_shm, world=heartbeat_world, create=False)
            except FileNotFoundError:
                self._hb_board = P.HeartbeatBoard(heartbeat_shm, world=heartbeat_world, create=True)
        self._hb_seq = 0

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._state = P.STATE_STARTING
        self._detail = f"{pod_name}: starting"
        self._running = 0
        self._free_blocks = int(backend.stats().get("free_kv_blocks", 0))
        self._pending: deque[_PendingReq] = deque()
        self._known_ids: set[str] = set()
        self._cancel_ids: dict[str, bool] = {}
        self._conn_reqs: dict[int, set[str]] = {}
        self._drain_deadline: float | None = None
        self.prefix_save_errors: int = 0

        self._loop: asyncio.AbstractEventLoop | None = None
        self._sock_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._sock_ready = threading.Event()
        self._sock_stop: asyncio.Event | None = None
        self._worker_stop = threading.Event()
        self._conns: dict[int, asyncio.Transport] = {}
        self._next_conn_id = 1
        self._bind_error: BaseException | None = None

        self.requests_completed = 0
        self.prompt_lookup_hits = 0
        self.preempt_swaps_out = 0
        self.preempt_swaps_in = 0

    def _beat(self, phase: str) -> None:
        if self._hb_board is not None:
            self._hb_seq += 1
            self._hb_board.write(self.rank, self._hb_seq, phase, os.getpid())

    def start(self) -> None:
        """Bind Unix socket, transition to READY, and start background serving loop."""
        self._beat(P.PHASE_STARTING)
        self._sock_thread = threading.Thread(target=self._run_sock_thread, name="direct-pod-sock", daemon=True)
        self._sock_thread.start()
        self._sock_ready.wait(timeout=10.0)
        if self._bind_error is not None:
            raise RuntimeError(f"Failed to bind {self.socket_path}: {self._bind_error}") from self._bind_error

        self._set_state(
            state=P.STATE_READY,
            detail=f"{self.pod_name}: ready",
            running=0,
            free_blocks=int(self.backend.stats().get("free_kv_blocks", 0)),
            broadcast=True,
        )
        self._beat(P.PHASE_IDLE)

        self._worker_thread = threading.Thread(target=self._worker_loop, name="direct-pod-worker", daemon=True)
        self._worker_thread.start()

    def join(self, timeout: float | None = None) -> None:
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout)

    def stop(self) -> None:
        self._worker_stop.set()
        self._wake.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)
        loop = self._loop
        if loop is not None and not loop.is_closed() and self._sock_stop is not None:
            try:
                loop.call_soon_threadsafe(self._sock_stop.set)
            except RuntimeError:
                pass
        if self._sock_thread is not None and self._sock_thread.is_alive():
            self._sock_thread.join(timeout=2.0)
        self._beat(P.PHASE_STOPPED)
        if self._hb_board is not None:
            self._hb_board.close()
            self._hb_board = None
        try:
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
        except OSError:
            pass

    # ------------------------------------------------------------------ Socket thread
    def _run_sock_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve_unix())
        except BaseException as exc:
            self._bind_error = exc
            self._sock_ready.set()
        finally:
            try:
                loop.close()
            except Exception:
                pass

    async def _serve_unix(self) -> None:
        self._sock_stop = asyncio.Event()
        sp = Path(self.socket_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        if sp.exists():
            try:
                sp.unlink()
            except OSError:
                pass

        owner = self

        class _Proto(asyncio.Protocol):
            def __init__(self) -> None:
                self.conn_id = 0
                self.transport: asyncio.Transport | None = None
                self.buf = b""

            def connection_made(self, transport: asyncio.BaseTransport) -> None:
                self.transport = transport  # type: ignore[assignment]
                self.conn_id = owner._next_conn_id
                owner._next_conn_id += 1
                owner._conns[self.conn_id] = self.transport
                with owner._lock:
                    owner._conn_reqs[self.conn_id] = set()
                self.transport.write(P.encode(owner._snapshot_state()))

            def data_received(self, data: bytes) -> None:
                if self.buf:
                    data = self.buf + data
                start = 0
                while True:
                    end = data.find(b"\n", start)
                    if end < 0:
                        break
                    line = data[start:end]
                    start = end + 1
                    if line:
                        owner._on_line(self.conn_id, self.transport, line)
                self.buf = data[start:] if start else data
                if len(self.buf) > P.MAX_LINE:
                    self.buf = b""
                    if self.transport is not None:
                        self.transport.close()

            def connection_lost(self, exc: Exception | None) -> None:
                owner._conns.pop(self.conn_id, None)
                owner._on_disconnect(self.conn_id)

        server = await self._loop.create_unix_server(_Proto, path=self.socket_path)
        try:
            os.chmod(self.socket_path, 0o660)
        except OSError:
            pass
        self._sock_ready.set()

        hb_task = self._loop.create_task(self._heartbeat_task())
        try:
            await self._sock_stop.wait()
        finally:
            hb_task.cancel()
            await asyncio.gather(hb_task, return_exceptions=True)
            # Briefly yield so any just-queued final `Finished`/`State(draining)` bytes flush into kernel buffers
            await asyncio.sleep(0.02)
            server.close()
            for tr in list(self._conns.values()):
                try:
                    tr.abort()
                except Exception:
                    pass
            self._conns.clear()
            abort_clients = getattr(server, "abort_clients", None)
            if callable(abort_clients):
                try:
                    abort_clients()
                except Exception:
                    pass
            try:
                await asyncio.wait_for(server.wait_closed(), timeout=1.0)
            except (asyncio.TimeoutError, Exception):
                pass

    async def _heartbeat_task(self) -> None:
        while True:
            await asyncio.sleep(self.heartbeat_s)
            payload = P.encode(self._snapshot_state())
            for tr in list(self._conns.values()):
                if not tr.is_closing():
                    tr.write(payload)

    def _snapshot_state(self) -> P.State:
        with self._lock:
            return P.State(
                state=self._state,
                detail=self._detail,
                running=self._running,
                queued=len(self._pending),
                free_blocks=self._free_blocks,
                compiles=0,
            )

    def _set_state(
        self,
        state: str | None = None,
        detail: str | None = None,
        running: int | None = None,
        free_blocks: int | None = None,
        broadcast: bool = True,
    ) -> None:
        with self._lock:
            if state is not None:
                self._state = state
            if detail is not None:
                self._detail = detail
            if running is not None:
                self._running = int(running)
            if free_blocks is not None:
                self._free_blocks = int(free_blocks)
            snap = P.State(
                state=self._state,
                detail=self._detail,
                running=self._running,
                queued=len(self._pending),
                free_blocks=self._free_blocks,
                compiles=0,
            )
        if broadcast:
            self._broadcast(P.encode(snap))

    def _broadcast(self, payload: bytes) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _do():
            for tr in list(self._conns.values()):
                if not tr.is_closing():
                    tr.write(payload)

        try:
            loop.call_soon_threadsafe(_do)
        except RuntimeError:
            pass

    def _send(self, conn_id: int, msg: Any) -> None:
        payload = P.encode(msg)
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _do():
            tr = self._conns.get(conn_id)
            if tr is not None and not tr.is_closing():
                tr.write(payload)

        try:
            loop.call_soon_threadsafe(_do)
        except RuntimeError:
            pass

    def _valid_tokens(self, tokens: list[int] | array) -> bool:
        if len(tokens) < 2:
            return False
        v = int(self.backend.vocab_size)
        if isinstance(tokens, array):
            arr = np.frombuffer(tokens, dtype=np.uint32)
            return int(arr.max()) < v
        return all(0 <= int(t) < v for t in tokens)

    def _on_line(self, conn_id: int, transport: asyncio.Transport | None, line: bytes) -> None:
        try:
            msg = P.decode(line)
        except P.ProtocolError:
            return

        if isinstance(msg, P.Status):
            if transport is not None and not transport.is_closing():
                transport.write(P.encode(self._snapshot_state()))
            return

        if isinstance(msg, P.Drain):
            with self._lock:
                self._state = P.STATE_DRAINING
                self._detail = f"{self.pod_name}: draining (deadline={msg.deadline_s}s)"
                dl = time.monotonic() + float(msg.deadline_s)
                if self._drain_deadline is None or dl < self._drain_deadline:
                    self._drain_deadline = dl
                snap = P.State(
                    state=self._state,
                    detail=self._detail,
                    running=self._running,
                    queued=len(self._pending),
                    free_blocks=self._free_blocks,
                    compiles=0,
                )
            self._broadcast(P.encode(snap))
            self._wake.set()
            return

        if isinstance(msg, P.Cancel):
            cancelled_pr: _PendingReq | None = None
            with self._lock:
                for i, pr in enumerate(self._pending):
                    if pr.id == msg.id:
                        cancelled_pr = pr
                        del self._pending[i]
                        self._known_ids.discard(msg.id)
                        self._conn_reqs.get(pr.conn_id, set()).discard(msg.id)
                        break
                if cancelled_pr is None and msg.id in self._known_ids:
                    self._cancel_ids[msg.id] = self._cancel_ids.get(msg.id, False) or bool(msg.save_prefix)
            if cancelled_pr is not None:
                self._send(
                    cancelled_pr.conn_id,
                    P.Finished(
                        id=cancelled_pr.id,
                        reason=P.FINISH_CANCELLED,
                        prompt_tokens=cancelled_pr.prompt_tokens,
                        output_tokens=0,
                    ),
                )
            else:
                self._wake.set()
            return

        if isinstance(msg, P.Submit):
            with self._lock:
                n_tok = len(msg.tokens)
                if self._state == P.STATE_DRAINING:
                    reply: Any = P.Rejected(id=msg.id, reason=P.REJECT_DRAINING)
                elif self._state != P.STATE_READY:
                    reply = P.Rejected(id=msg.id, reason=P.REJECT_NOT_READY, retry_after_s=2.0)
                elif msg.id in self._known_ids or not self._valid_tokens(msg.tokens):
                    reply = P.Rejected(id=msg.id, reason=P.REJECT_INVALID)
                elif n_tok >= max(self.backend.slot_kv_caps_list(), default=self.backend.max_seq_len) - 16:
                    reply = P.Rejected(id=msg.id, reason=P.REJECT_TOO_LONG)
                elif len(self._pending) >= self.max_queue:
                    reply = P.Rejected(id=msg.id, reason=P.REJECT_OVER_CAPACITY, retry_after_s=1.0)
                else:
                    samp = SamplingCfg(
                        temperature=float(msg.temperature),
                        top_p=float(msg.top_p),
                        top_k=int(msg.top_k),
                        seed=derive_seed(msg.id, msg.seed),
                        stop_ids=tuple(int(s) for s in msg.stop_ids),
                        max_tokens=int(msg.max_tokens),
                    )
                    pr = _PendingReq(
                        id=msg.id,
                        conn_id=conn_id,
                        tokens=msg.tokens,
                        prompt_tokens=n_tok,
                        sampling=samp,
                        cache_scope=msg.cache_scope,
                        priority=int(msg.priority),
                        prefix_hints=tuple(int(h) for h in msg.prefix_hints),
                    )
                    self._pending.append(pr)
                    self._known_ids.add(msg.id)
                    self._conn_reqs.setdefault(conn_id, set()).add(msg.id)
                    reply = P.Accepted(id=msg.id, prompt_tokens=n_tok)
                    self._wake.set()
            if transport is not None and not transport.is_closing():
                transport.write(P.encode(reply))

    def _on_disconnect(self, conn_id: int) -> None:
        with self._lock:
            ids = self._conn_reqs.pop(conn_id, set())
            if not ids:
                return
            keep = deque()
            for pr in self._pending:
                if pr.id in ids:
                    self._known_ids.discard(pr.id)
                else:
                    keep.append(pr)
            self._pending = keep
            for rid in ids:
                if rid in self._known_ids:
                    self._cancel_ids.setdefault(rid, False)
        self._wake.set()

    def _mark_done(self, req_id: str, conn_id: int) -> None:
        with self._lock:
            self._known_ids.discard(req_id)
            self._cancel_ids.pop(req_id, None)
            self._conn_reqs.get(conn_id, set()).discard(req_id)

    # ------------------------------------------------------------------ Serving Loop
    def _worker_loop(self) -> None:
        active: dict[int, _ActiveReq] = {}
        swapped: deque[_SwappedReq] = deque()
        inflight_pf: _InflightPrefill | None = None
        free_slots: deque[int] = deque(range(self.backend.max_batch))
        eos_set = set(self.backend.eos_token_ids)
        steps_since_admit = 0
        steps_since_pf_chunk = 0
        pf_interleave_steps = max(1, int(os.environ.get("EP4_PREFILL_INTERLEAVE_STEPS", "4")))
        pf_chunk_tokens = max(4096, int(os.environ.get("EP4_PREFILL_CHUNK_TOKENS", "16384")))
        skip_dspark_on_lookup = os.environ.get("EP4_SKIP_DSPARK_ON_LOOKUP", "1") != "0"
        c1_lookup_min_match = max(3, int(os.environ.get("EP4_LOOKUP_C1_MIN_MATCH", "6")))

        def _abort_inflight_pf(reason: str) -> None:
            nonlocal inflight_pf
            if inflight_pf is None:
                return
            pf = inflight_pf
            inflight_pf = None
            try:
                self.backend.free_slot(pf.slot_id)
            except Exception:
                pass
            free_slots.append(pf.slot_id)
            self._send(
                pf.pr.conn_id,
                P.Finished(
                    id=pf.pr.id,
                    reason=reason,
                    prompt_tokens=pf.pr.prompt_tokens,
                    output_tokens=0,
                    cached_tokens=pf.cached_tokens,
                ),
            )
            self._mark_done(pf.pr.id, pf.pr.conn_id)

        def _save_prefix_at(slot_id: int, tokens: Sequence[int], end_pos: int, scope: str | None) -> None:
            if self.prefix_cache is None:
                return
            al = self.prefix_cache.kv_align
            snap_pos = int(end_pos) - (int(end_pos) % al)
            if snap_pos < self.prefix_cache.min_tokens or snap_pos > len(tokens):
                return
            sk, _bh, _pos = self.prefix_cache.compute_key(tokens, snap_pos, scope=scope)
            if self.prefix_cache.has_key(sk):
                return
            try:
                blob = self.backend.kv_save_lockstep(slot_id, snap_pos, sk)
                saved_sk, evicted = self.prefix_cache.put_with_key(tokens, snap_pos, blob, scope=scope)
                if saved_sk is None:
                    evicted = list(evicted) + [sk]
                if evicted:
                    self.backend.kv_evict_lockstep(evicted)
            except Exception:
                self.prefix_save_errors += 1
                traceback.print_exc()

        def _finish_active(req: _ActiveReq, reason: str, save_prefix: bool = True) -> None:
            want_save = bool(save_prefix and reason != P.FINISH_ENGINE_FAILURE)
            # NEVER export past `req.kv_seq_len` (the real computed KV length in the engine):
            # on `FINISH_LENGTH` hitting the bonus token, `req.all_tokens[-1]` has never been
            # forwarded through the backbone so HBM holds a rejected draft / stale row!
            safe_end = min(len(req.all_tokens), req.kv_seq_len)
            can_save_prompt = bool(
                req.pending_prompt_sp > 0
                and req.pending_prompt_sp <= req.kv_seq_len
                and (req.kv_seq_len - req.pending_prompt_sp) <= 32
            )
            defer_save = bool(want_save and max(safe_end, req.pending_prompt_sp) > 1024)

            def _do_saves() -> None:
                if can_save_prompt:
                    _save_prefix_at(req.slot_id, req.all_tokens, req.pending_prompt_sp, req.cache_scope)
                    req.pending_prompt_sp = 0
                _save_prefix_at(req.slot_id, req.all_tokens, safe_end, req.cache_scope)

            if want_save and not defer_save:
                _do_saves()
            if defer_save:
                # Stream P.Finished immediately so long-context decode ([DONE] latency) pays ZERO
                # KV41 PCIe export overhead, then snapshot before freeing the slot & admitting Turn 2!
                self._send(
                    req.conn_id,
                    P.Finished(
                        id=req.id,
                        reason=reason,
                        prompt_tokens=req.prompt_tokens,
                        output_tokens=req.sent,
                        cached_tokens=req.cached_tokens,
                    ),
                )
                _do_saves()
            try:
                self.backend.free_slot(req.slot_id)
            except Exception:
                traceback.print_exc()
            active.pop(req.slot_id, None)
            free_slots.append(req.slot_id)
            self.requests_completed += 1
            if not defer_save:
                self._send(
                    req.conn_id,
                    P.Finished(
                        id=req.id,
                        reason=reason,
                        prompt_tokens=req.prompt_tokens,
                        output_tokens=req.sent,
                        cached_tokens=req.cached_tokens,
                    ),
                )
            self._mark_done(req.id, req.conn_id)

        while not self._worker_stop.is_set():
            st = self.backend.stats()
            self._set_state(
                running=len(active) + len(swapped) + (1 if inflight_pf is not None else 0),
                free_blocks=int(st.get("free_kv_blocks", 0)),
                broadcast=False,
            )

            # 1. Process active, swapped, & mid-prefill cancellations
            with self._lock:
                cancels = dict(self._cancel_ids)
                draining = self._state == P.STATE_DRAINING
                drain_dl = self._drain_deadline
            if cancels:
                if inflight_pf is not None and inflight_pf.pr.id in cancels:
                    _abort_inflight_pf(P.FINISH_CANCELLED)
                if swapped:
                    keep_sw: deque[_SwappedReq] = deque()
                    ev_keys: list[bytes] = []
                    for sw in swapped:
                        if sw.req.id in cancels:
                            ev_keys.append(sw.snap_key)
                            self._send(
                                sw.req.conn_id,
                                P.Finished(
                                    id=sw.req.id,
                                    reason=P.FINISH_CANCELLED,
                                    prompt_tokens=sw.req.prompt_tokens,
                                    output_tokens=sw.req.sent,
                                    cached_tokens=sw.req.cached_tokens,
                                ),
                            )
                            self._mark_done(sw.req.id, sw.req.conn_id)
                        else:
                            keep_sw.append(sw)
                    swapped = keep_sw
                    if ev_keys:
                        try:
                            self.backend.kv_evict_lockstep(ev_keys)
                        except Exception:
                            pass
                if active:
                    for req in list(active.values()):
                        if req.id in cancels:
                            _finish_active(req, P.FINISH_CANCELLED, save_prefix=bool(cancels[req.id]))

            # 2. Drain handling
            if draining:
                now = time.monotonic()
                if drain_dl is not None and now >= drain_dl:
                    _abort_inflight_pf(P.FINISH_CANCELLED)
                    with self._lock:
                        rem = list(self._pending)
                        self._pending.clear()
                    for pr in rem:
                        self._send(
                            pr.conn_id,
                            P.Finished(id=pr.id, reason=P.FINISH_CANCELLED, prompt_tokens=pr.prompt_tokens, output_tokens=0),
                        )
                        self._mark_done(pr.id, pr.conn_id)
                    if swapped:
                        ev_keys = [sw.snap_key for sw in swapped]
                        for sw in swapped:
                            self._send(
                                sw.req.conn_id,
                                P.Finished(
                                    id=sw.req.id,
                                    reason=P.FINISH_CANCELLED,
                                    prompt_tokens=sw.req.prompt_tokens,
                                    output_tokens=sw.req.sent,
                                ),
                            )
                            self._mark_done(sw.req.id, sw.req.conn_id)
                        swapped.clear()
                        try:
                            self.backend.kv_evict_lockstep(ev_keys)
                        except Exception:
                            pass
                    for req in list(active.values()):
                        _finish_active(req, P.FINISH_CANCELLED, save_prefix=False)
                    break
                if not active and not swapped and inflight_pf is None:
                    with self._lock:
                        has_q = len(self._pending) > 0
                    if not has_q:
                        break

            # 3. Admit new request (or step in-flight chunked long prefill interleaved with active decode!)
            #    - Capacity-aware best-fit slot admission: NEVER assign a request to an undersized KV slot!
            #      If all large slots (e.g. 128K/1M) are busy, a >64K request waits cleanly in `_pending`
            #      while smaller requests behind it can still use smaller free slots without HoL blocking
            #      (and without stealing a larger slot from an older waiting request).
            #    - Short prompts (<= 2048 tok): admitted immediately without pacing so C=8/16 bursts
            #      enter batched decode upfront.
            #    - Long prompts (> 16K remaining tok) while other slots decode: stepped in 16K CP4 chunks
            #      with `pf_interleave_steps` decode steps yielded between chunks (prevents ITL starvation
            #      and enables instant mid-prefill cancellation!).
            if inflight_pf is None:
                admit_pr: _PendingReq | None = None
                slot_id: int = -1
                slot_caps = self.backend.slot_kv_caps_list()
                max_slot_cap = max(slot_caps) if slot_caps else int(self.backend.max_seq_len)
                min_slot_cap = min(slot_caps) if slot_caps else int(self.backend.max_seq_len)
                default_out_reserve = max(4096, min_slot_cap // 2)

                # Decode: Resume swapped-out requests first as soon as a suitable free slot is available!
                if swapped and free_slots:
                    with self._lock:
                        top_pending_prio = max((p.priority for p in self._pending), default=-10**9)
                    resumed_idx: int | None = None
                    resumed_sid: int | None = None
                    for sw_i, sw in enumerate(swapped):
                        if sw.req.priority < top_pending_prio:
                            continue
                        rem_out = max(0, sw.req.sampling.max_tokens - sw.req.sent)
                        need_cap = min(max_slot_cap, sw.req.pos + min(rem_out, default_out_reserve) + 64)
                        best_s: int | None = None
                        best_c = 1 << 62
                        for cand_s in free_slots:
                            cap = slot_caps[cand_s] if 0 <= cand_s < len(slot_caps) else max_slot_cap
                            if cap < need_cap:
                                continue
                            if cap < best_c or (cap == best_c and (best_s is None or cand_s > best_s)):
                                best_c = cap
                                best_s = cand_s
                        if best_s is not None:
                            resumed_idx = sw_i
                            resumed_sid = best_s
                            break
                    if resumed_idx is not None and resumed_sid is not None:
                        sw = swapped[resumed_idx]
                        del swapped[resumed_idx]
                        free_slots.remove(resumed_sid)
                        try:
                            ok = self.backend.kv_restore_lockstep(resumed_sid, sw.snap_key, sw.blob)
                            try:
                                self.backend.kv_evict_lockstep([sw.snap_key])
                            except Exception:
                                pass
                            if not ok:
                                raise RuntimeError("Preemption KV restore failed on worker rank")
                            if sw.snap_pos < sw.req.pos:
                                # Re-cache the 1 odd trailing token (pos - 1) so KV covers 0..pos-1 cleanly!
                                catchup = sw.req.all_tokens[sw.snap_pos : sw.req.pos]
                                if catchup:
                                    self.backend.prefill(resumed_sid, catchup, sw.snap_pos, sw.req.sampling)
                            sw.req.slot_id = resumed_sid
                            sw.req.slot_cap = slot_caps[resumed_sid] if 0 <= resumed_sid < len(slot_caps) else max_slot_cap
                            sw.req.kv_seq_len = sw.req.pos
                            active[resumed_sid] = sw.req
                            self.preempt_swaps_in += 1
                            continue
                        except Exception:
                            traceback.print_exc()
                            try:
                                self.backend.free_slot(resumed_sid)
                            except Exception:
                                pass
                            free_slots.append(resumed_sid)
                            self._send(
                                sw.req.conn_id,
                                P.Finished(
                                    id=sw.req.id,
                                    reason=P.FINISH_ENGINE_FAILURE,
                                    prompt_tokens=sw.req.prompt_tokens,
                                    output_tokens=sw.req.sent,
                                ),
                            )
                            self._mark_done(sw.req.id, sw.req.conn_id)
                            continue

                with self._lock:
                    if self._pending and free_slots:
                        reserved_min_cap = 0
                        for idx, pr in enumerate(self._pending):
                            want_len = min(
                                max_slot_cap,
                                pr.prompt_tokens + min(pr.sampling.max_tokens, default_out_reserve) + 64,
                            )
                            is_short = pr.prompt_tokens <= 2048
                            if active and (not is_short) and (steps_since_admit < 2):
                                # Pacing hold on this long prompt; keep scanning only if nothing blocks it
                                if reserved_min_cap == 0 or want_len < reserved_min_cap:
                                    reserved_min_cap = want_len
                                continue
                            best_sid: int | None = None
                            best_cap = 1 << 62
                            for cand_s in free_slots:
                                cap = slot_caps[cand_s] if 0 <= cand_s < len(slot_caps) else max_slot_cap
                                if cap < want_len:
                                    continue
                                if reserved_min_cap > 0 and cap >= reserved_min_cap:
                                    continue
                                if cap < best_cap or (cap == best_cap and (best_sid is None or cand_s > best_sid)):
                                    best_cap = cap
                                    best_sid = cand_s
                            if best_sid is not None:
                                del self._pending[idx]
                                free_slots.remove(best_sid)
                                admit_pr = pr
                                slot_id = best_sid
                                break
                            # No free slot large enough for this request right now: reserve any slot >= want_len
                            # so a newer request behind it never steals a large slot when one frees up.
                            if reserved_min_cap == 0 or want_len < reserved_min_cap:
                                reserved_min_cap = want_len

                # Active-Slot Host-RAM Preemption Swap:
                # If a waiting request could not be admitted because either (a) a short active request is sitting
                # on a large 128K/1M slot while a long-context request is blocked, OR (b) all slots are busy and
                # a strictly higher-priority request is waiting, cleanly swap the victim's KV41 snapshot to Host RAM!
                if admit_pr is None and self.enable_preempt_swap and active:
                    preempt_pr_idx: int | None = None
                    victim_req: _ActiveReq | None = None
                    with self._lock:
                        for idx, pr in enumerate(self._pending):
                            want_len = min(
                                max_slot_cap,
                                pr.prompt_tokens + min(pr.sampling.max_tokens, default_out_reserve) + 64,
                            )
                            cands: list[_ActiveReq] = []
                            for v in active.values():
                                if v.slot_cap < want_len or v.pos < 2:
                                    continue
                                is_prio_preempt = pr.priority > v.priority
                                is_big_slot_reclaim = (
                                    want_len > min_slot_cap
                                    and v.slot_cap > min_slot_cap
                                    and (v.pos + 64) <= min_slot_cap
                                    and pr.priority >= v.priority
                                )
                                if is_prio_preempt or is_big_slot_reclaim:
                                    cands.append(v)
                            if cands:
                                cands.sort(key=lambda r: (r.priority, r.sent, -r.slot_id))
                                victim_req = cands[0]
                                preempt_pr_idx = idx
                                break
                        if preempt_pr_idx is not None and victim_req is not None:
                            admit_pr = self._pending[preempt_pr_idx]
                            del self._pending[preempt_pr_idx]
                    if admit_pr is not None and victim_req is not None:
                        try:
                            if (
                                victim_req.pending_prompt_sp > 0
                                and victim_req.pending_prompt_sp <= victim_req.kv_seq_len
                                and (victim_req.kv_seq_len - victim_req.pending_prompt_sp) <= 32
                            ):
                                _save_prefix_at(
                                    victim_req.slot_id,
                                    victim_req.all_tokens,
                                    victim_req.pending_prompt_sp,
                                    victim_req.cache_scope,
                                )
                                victim_req.pending_prompt_sp = 0
                            swap_lim = min(int(victim_req.pos), int(victim_req.kv_seq_len))
                            snap_pos = swap_lim - (swap_lim % 2)
                            swap_key = hashlib.blake2b(
                                f"preempt:{victim_req.id}:{snap_pos}:{self.preempt_swaps_out}".encode("utf-8"),
                                digest_size=16,
                            ).digest()
                            blob = self.backend.kv_save_lockstep(victim_req.slot_id, snap_pos, swap_key)
                            self.backend.free_slot(victim_req.slot_id)
                            active.pop(victim_req.slot_id, None)
                            swapped.append(
                                _SwappedReq(req=victim_req, snap_key=swap_key, snap_pos=snap_pos, blob=blob)
                            )
                            slot_id = victim_req.slot_id
                            self.preempt_swaps_out += 1
                        except Exception:
                            traceback.print_exc()
                            with self._lock:
                                self._pending.appendleft(admit_pr)
                            admit_pr = None
                            slot_id = -1

                if admit_pr is not None:
                    steps_since_admit = 0
                    self._beat(P.PHASE_STEP)
                    try:
                        toks_list = [int(t) for t in admit_pr.tokens]
                        start_pos = 0
                        if self.prefix_cache is not None:
                            matched, sk, blob = self.prefix_cache.match_with_key(toks_list, scope=admit_pr.cache_scope)
                            if matched > 0 and sk is not None and blob is not None:
                                if self.backend.kv_restore_lockstep(slot_id, sk, blob):
                                    start_pos = matched
                        ckpts = deque(
                            self.prefix_cache.plan_checkpoints(len(toks_list), start_pos, hints=admit_pr.prefix_hints)
                            if self.prefix_cache is not None
                            else []
                        )
                        inflight_pf = _InflightPrefill(
                            pr=admit_pr,
                            slot_id=slot_id,
                            toks_list=toks_list,
                            cur_pos=start_pos,
                            ckpts=ckpts,
                            chunk_tokens=pf_chunk_tokens,
                            cached_tokens=start_pos,
                        )
                        steps_since_pf_chunk = pf_interleave_steps  # run first chunk immediately
                    except Exception:
                        try:
                            self.backend.free_slot(slot_id)
                        except Exception:
                            pass
                        free_slots.append(slot_id)
                        self._send(
                            admit_pr.conn_id,
                            P.Finished(
                                id=admit_pr.id,
                                reason=P.FINISH_ENGINE_FAILURE,
                                prompt_tokens=admit_pr.prompt_tokens,
                                output_tokens=0,
                            ),
                        )
                        self._mark_done(admit_pr.id, admit_pr.conn_id)
                        continue

            if inflight_pf is not None and ((not active) or (steps_since_pf_chunk >= pf_interleave_steps)):
                pf = inflight_pf
                self._beat(P.PHASE_STEP)
                try:
                    total_len = len(pf.toks_list)
                    rem_toks = total_len - pf.cur_pos
                    next_cp = pf.ckpts[0] if pf.ckpts else None
                    # Choose next chunk end:
                    # - If active decode slots exist, cap chunk to `pf.chunk_tokens` (16K CP4 round) so we yield!
                    # - Always stop cleanly at intermediate prefix checkpoint boundaries to snapshot KV41.
                    if next_cp is not None and (not active or (next_cp - pf.cur_pos) <= pf.chunk_tokens):
                        target_end = next_cp
                        is_ckpt = True
                    elif active and rem_toks > pf.chunk_tokens:
                        # Align intermediate yield chunk to 16K (or even) boundary strictly before total_len
                        target_end = pf.cur_pos + pf.chunk_tokens
                        if next_cp is not None and target_end > next_cp:
                            target_end = next_cp
                            is_ckpt = True
                        else:
                            is_ckpt = False
                    else:
                        target_end = total_len
                        is_ckpt = False

                    if target_end < total_len:
                        chunk = pf.toks_list[pf.cur_pos:target_end]
                        self.backend.prefill(pf.slot_id, chunk, pf.cur_pos, pf.pr.sampling)
                        pf.cur_pos = target_end
                        if is_ckpt and pf.ckpts and pf.ckpts[0] == target_end:
                            pf.ckpts.popleft()
                            _save_prefix_at(pf.slot_id, pf.toks_list, target_end, pf.pr.cache_scope)
                        steps_since_pf_chunk = 0
                        if not active:
                            continue  # idle pod: run next prefill chunk immediately with zero overhead!
                    else:
                        # Final suffix chunk -> produce first token & emit immediately BEFORE prefix save!
                        suffix = pf.toks_list[pf.cur_pos:]
                        first_tok, _ = self.backend.prefill(pf.slot_id, suffix, pf.cur_pos, pf.pr.sampling)
                        inflight_pf = None
                        steps_since_pf_chunk = 0

                        prompt_sp = (
                            self.prefix_cache.prompt_save_pos(total_len)
                            if self.prefix_cache is not None
                            else 0
                        )
                        do_final_save = bool(
                            self.prefix_cache is not None
                            and prompt_sp >= self.prefix_cache.min_tokens
                            and prompt_sp > pf.cur_pos
                        )

                        if first_tok in eos_set:
                            if do_final_save:
                                _save_prefix_at(pf.slot_id, pf.toks_list, prompt_sp, pf.pr.cache_scope)
                            self.backend.free_slot(pf.slot_id)
                            free_slots.append(pf.slot_id)
                            self._send(
                                pf.pr.conn_id,
                                P.Finished(
                                    id=pf.pr.id,
                                    reason=P.FINISH_EOS,
                                    prompt_tokens=pf.pr.prompt_tokens,
                                    output_tokens=0,
                                    cached_tokens=pf.cached_tokens,
                                ),
                            )
                            self._mark_done(pf.pr.id, pf.pr.conn_id)
                        elif first_tok in pf.pr.sampling.stop_ids:
                            if do_final_save:
                                _save_prefix_at(pf.slot_id, pf.toks_list, prompt_sp, pf.pr.cache_scope)
                            self.backend.free_slot(pf.slot_id)
                            free_slots.append(pf.slot_id)
                            self._send(
                                pf.pr.conn_id,
                                P.Finished(
                                    id=pf.pr.id,
                                    reason=P.FINISH_STOP,
                                    prompt_tokens=pf.pr.prompt_tokens,
                                    output_tokens=0,
                                    cached_tokens=pf.cached_tokens,
                                ),
                            )
                            self._mark_done(pf.pr.id, pf.pr.conn_id)
                        else:
                            # Emit first token IMMEDIATELY so TTFT pays ZERO prefix-cache DMA latency!
                            self._send(
                                pf.pr.conn_id,
                                P.Tokens(
                                    id=pf.pr.id,
                                    ids=[first_tok],
                                    first=True,
                                    cached_tokens=pf.cached_tokens,
                                ),
                            )
                            # Short prompts (<=1024 tok): snapshot prompt_sp immediately (<1 ms).
                            # Long prompts (>1024 tok): defer prompt_sp save to post-P.Finished for short replies
                            # (zero Token1->Token2 stall!) or flush mid-decode before the 176-row win_kv ring wraps.
                            pending_sp = 0
                            if do_final_save and total_len <= 1024:
                                _save_prefix_at(pf.slot_id, pf.toks_list, prompt_sp, pf.pr.cache_scope)
                            elif do_final_save:
                                pending_sp = prompt_sp
                            all_toks = pf.toks_list + [first_tok]
                            slot_cap = self.backend.slot_kv_cap(pf.slot_id)
                            if pf.pr.sampling.max_tokens <= 1 or len(all_toks) >= slot_cap - 1:
                                self._send(
                                    pf.pr.conn_id,
                                    P.Finished(
                                        id=pf.pr.id,
                                        reason=P.FINISH_LENGTH,
                                        prompt_tokens=pf.pr.prompt_tokens,
                                        output_tokens=1,
                                        cached_tokens=pf.cached_tokens,
                                    ),
                                )
                                if pending_sp > 0:
                                    _save_prefix_at(pf.slot_id, pf.toks_list, pending_sp, pf.pr.cache_scope)
                                self.backend.free_slot(pf.slot_id)
                                free_slots.append(pf.slot_id)
                                self.requests_completed += 1
                                self._mark_done(pf.pr.id, pf.pr.conn_id)
                            else:
                                drafter = FastPromptLookupDrafter(
                                    min_ngram=3,
                                    max_ngram=16,
                                    max_draft=max(1, self.max_draft_tokens),
                                )
                                if self.enable_prompt_lookup:
                                    is_mock_be = isinstance(self.backend, MockDirectBackend) or (
                                        isinstance(self.backend, LockstepCoordinatorBackend)
                                        and isinstance(self.backend.local, MockDirectBackend)
                                    )
                                    # Indexing 131K tokens in pure Python right after Token 1 stalls Token 2 by
                                    # ~237 ms (halving short-reply 128K decode tok/s). On real 3-layer DSpark HPU,
                                    # cap lookup indexing to the recent 4K window (~5 ms); keep full indexing on mock.
                                    if is_mock_be or len(all_toks) <= 4096:
                                        drafter.reset(all_toks)
                                    else:
                                        drafter.reset(all_toks[-4096:])
                                active[pf.slot_id] = _ActiveReq(
                                    id=pf.pr.id,
                                    conn_id=pf.pr.conn_id,
                                    slot_id=pf.slot_id,
                                    prompt_tokens=pf.pr.prompt_tokens,
                                    sampling=pf.pr.sampling,
                                    cache_scope=pf.pr.cache_scope,
                                    all_tokens=all_toks,
                                    drafter=drafter,
                                    anchor_token=first_tok,
                                    sent=1,
                                    pos=len(all_toks) - 1,
                                    kv_seq_len=total_len,
                                    cached_tokens=pf.cached_tokens,
                                    pending_prompt_sp=pending_sp,
                                    slot_cap=slot_cap,
                                    priority=pf.pr.priority,
                                )
                        continue
                except Exception:
                    traceback.print_exc()
                    _abort_inflight_pf(P.FINISH_ENGINE_FAILURE)
                    continue

            # 4. Run one batched speculative decode step across all active slots
            if active:
                # Finish any slot that already reached its physical KV cap cleanly BEFORE calling decode_step!
                for req in list(active.values()):
                    if req.pos >= req.slot_cap - 1:
                        _finish_active(req, P.FINISH_LENGTH, save_prefix=True)
                if not active:
                    continue
                # Flush any deferred prompt-prefix snapshot BEFORE a long decode can wrap the 176-row win_kv ring!
                # At `kv_seq_len - pending_prompt_sp >= 12` (worst-case 27 <= 48 headroom with 15 drafts),
                # all 128 sliding-window rows for `pending_prompt_sp` are guaranteed intact.
                for req in list(active.values()):
                    if req.pending_prompt_sp > 0 and (req.kv_seq_len - req.pending_prompt_sp) >= 12:
                        _save_prefix_at(req.slot_id, req.all_tokens, req.pending_prompt_sp, req.cache_scope)
                        req.pending_prompt_sp = 0
                steps_since_admit += 1
                steps_since_pf_chunk += 1
                self._beat(P.PHASE_STEP)
                ordered_reqs = [active[sid] for sid in sorted(active.keys())]
                # Enforce the engine's compiled max decode bucket (Batched-MTP: default R=96 -> 16 slots x 6 rows!)
                #   - <= 16 active slots/pod (C=16 on 4-GPU): full 3-layer DSpark + PromptLookup!
                #   - >  16 active slots/pod: explicit 0-draft (`[]`) so 17..32 slots stay inside R=48/R=96.
                max_decode_rows = int(os.environ.get("EP4_DIRECT_MAX_DECODE_ROWS", "96"))
                n_act = len(ordered_reqs)
                high_batch_nodraft = (n_act * 6 > max_decode_rows)
                spare_rows = max(0, max_decode_rows - n_act * 6) if not high_batch_nodraft else 0
                slot_inputs: list[tuple[int, int, int, list[int] | None, SamplingCfg]] = []
                for req in ordered_reqs:
                    rem = req.sampling.max_tokens - req.sent
                    room_to_cap = max(0, req.slot_cap - 1 - req.pos)
                    if high_batch_nodraft or room_to_cap == 0:
                        ext_draft: list[int] | None = []
                    else:
                        ext_draft = None
                        if self.enable_prompt_lookup and rem > 1 and self.max_draft_tokens > 0:
                            cap = min(self.max_draft_tokens, rem - 1, 5 + spare_rows, room_to_cap)
                            if cap >= self.min_lookup_draft:
                                prop = req.drafter.propose(max_draft=cap)
                                if prop is not None and len(prop.tokens) >= min(self.min_lookup_draft, cap):
                                    # When real 3-layer DSpark MTP is active (avg 3.4-4.6 tok/step!), only override
                                    # it on high-confidence verbatim suffix matches (match_len >= 8) so noisy 4-gram
                                    # hits in <think>/code never degrade acceptance or break uniform 6-row bslot MLA!
                                    is_mock_be = isinstance(self.backend, MockDirectBackend) or (
                                        isinstance(self.backend, LockstepCoordinatorBackend)
                                        and isinstance(self.backend.local, MockDirectBackend)
                                    )
                                    if n_act == 1:
                                        if is_mock_be:
                                            if prop.match_len >= 6 and len(prop.tokens) >= 8:
                                                ext_draft = prop.tokens[:cap]
                                            elif prop.match_len >= 4:
                                                ext_draft = prop.tokens[: min(5, cap)]
                                        else:
                                            if prop.match_len >= c1_lookup_min_match and len(prop.tokens) >= 5:
                                                ext_draft = prop.tokens[:cap]
                                    else:
                                        # Multi-slot: ALWAYS emit exactly 5 draft tokens (row_cnt==6) so
                                        # batched-slot MLA (`uniform_rps==6`) never falls back to per-slot MLA!
                                        min_ml = 4 if is_mock_be else 8
                                        if prop.match_len >= min_ml and len(prop.tokens) >= 5 and cap >= 5:
                                            ext_draft = prop.tokens[:5]
                                    if ext_draft is not None:
                                        self.prompt_lookup_hits += 1
                                        extra = len(ext_draft) - 5
                                        if extra > 0:
                                            spare_rows = max(0, spare_rows - extra)
                        if ext_draft is None and room_to_cap < 5:
                            # Within 5 tokens of this slot's KV cap: switch to 0-draft 1-row step cleanly!
                            ext_draft = []
                    step_samp = req.sampling
                    if ext_draft and skip_dspark_on_lookup:
                        step_samp = SamplingCfg(
                            temperature=req.sampling.temperature,
                            top_p=req.sampling.top_p,
                            top_k=req.sampling.top_k,
                            seed=req.sampling.seed,
                            stop_ids=req.sampling.stop_ids,
                            max_tokens=req.sampling.max_tokens,
                            flags=req.sampling.flags | EP4_DIRECT_SAMP_SKIP_DSPARK_NEXT,
                        )
                    slot_inputs.append((req.slot_id, req.pos, req.anchor_token, ext_draft, step_samp))

                try:
                    results = self.backend.decode_step(slot_inputs)
                except Exception:
                    traceback.print_exc()
                    for req in ordered_reqs:
                        _finish_active(req, P.FINISH_ENGINE_FAILURE, save_prefix=False)
                    continue

                for req, (sid, emitted, n_acc, _next_draft) in zip(ordered_reqs, results):
                    assert sid == req.slot_id
                    req.kv_seq_len = req.pos + 1 + int(n_acc)
                    to_send: list[int] = []
                    finish_reason: str | None = None
                    for tid in emitted:
                        if tid in eos_set:
                            finish_reason = P.FINISH_EOS
                            break
                        if tid in req.sampling.stop_ids:
                            finish_reason = P.FINISH_STOP
                            break
                        to_send.append(int(tid))
                        req.sent += 1
                        req.pos += 1
                        req.all_tokens.append(int(tid))
                        if req.sent >= req.sampling.max_tokens or req.pos >= req.slot_cap - 1:
                            finish_reason = P.FINISH_LENGTH
                            break
                    if to_send:
                        req.anchor_token = to_send[-1]
                        if self.enable_prompt_lookup:
                            req.drafter.append(to_send)
                        self._send(req.conn_id, P.Tokens(id=req.id, ids=to_send, first=False))
                    if finish_reason is not None:
                        _finish_active(req, finish_reason, save_prefix=True)
                continue

            # 5. Idle wait
            self._beat(P.PHASE_IDLE)
            self._wake.wait(timeout=0.02)
            self._wake.clear()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="PyTorch-free 4-Rank Lockstep Direct-SCAL Unix-socket pod server.")
    ap.add_argument("--socket", default=os.environ.get(P.SOCKET_ENV, ""), required=False, help="Client-facing Unix socket (Rank 0)")
    ap.add_argument("--ctrl-sock", default="", help="Local Unix control socket for Rank 0 <-> Workers 1..W-1")
    ap.add_argument("--ctrl-port", type=int, default=0, help="Optional loopback TCP control port (with TCP_NODELAY) if --ctrl-sock omitted")
    ap.add_argument("--ctrl-timeout-s", type=float, default=60.0, help="Seconds to wait for worker ranks to connect")
    ap.add_argument("--lib", default="build/libep4_direct_engine.so")
    ap.add_argument("--pack-path", default="packs/dsv41_tp4ep4_r0.ep4w")
    ap.add_argument("--desc-dir", default="build/mme_descs")
    ap.add_argument("--tpc-dirs", default="csrc/tpc_core/build:build/tpc")
    ap.add_argument("--engram-l1-json", "--engram-l1", dest="engram_l1", default="")
    ap.add_argument("--hccl-rendezvous", default="", help="Shared HCCL unique-ID rendezvous file path")
    ap.add_argument("--rank", type=int, default=int(os.environ.get("RANK", "0")))
    ap.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", "1")))
    ap.add_argument("--module-id", type=int, default=int(os.environ.get("HLS_MODULE_ID", "0")))
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=1048576)
    ap.add_argument("--max-draft", type=int, default=15)
    ap.add_argument("--pod-name", default="direct-pod0")
    ap.add_argument("--heartbeat-s", type=float, default=2.0)
    ap.add_argument("--heartbeat-shm", default=os.environ.get(P.HEARTBEAT_ENV, ""))
    ap.add_argument("--prefix-cache-gib", type=float, default=64.0)
    ap.add_argument("--prefix-min-tokens", type=int, default=DEFAULT_MIN_TOKENS)
    ap.add_argument("--prefix-page-tokens", type=int, default=DEFAULT_PAGE_TOKENS)
    ap.add_argument("--prefix-checkpoint-stride", type=int, default=DEFAULT_CHECKPOINT_STRIDE)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--no-prompt-lookup", action="store_true")
    ap.add_argument("--enable-hot-tp4", action="store_true", default=False, help="Enable pre-sliced Top-R Hot-Expert TP4 banks (default: off)")
    ap.add_argument("--mock", action="store_true", help="Run pure-CPU deterministic mock backend (no HPU / .so)")
    ap.add_argument("--mock-prefill-tok-delay-ms", type=float, default=0.0, help="Optional mock per-token prefill delay (ms) for TTFT testing")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.rank == 0 and not args.socket:
        raise SystemExit(f"Rank 0 missing --socket (or {P.SOCKET_ENV})")
    if args.world_size > 1 and not args.ctrl_sock and not args.ctrl_port:
        if args.socket:
            args.ctrl_sock = f"{args.socket}.ctrl.sock"
        else:
            raise SystemExit("world_size > 1 requires --ctrl-sock or --ctrl-port")

    if args.mock:
        local_backend: DirectEngineBackend = MockDirectBackend(
            max_batch=args.max_batch,
            max_seq_len=args.max_seq_len,
            rank=args.rank,
            prefill_tok_delay_s=max(0.0, args.mock_prefill_tok_delay_ms) * 1e-3,
        )
    else:
        local_backend = CtypesDirectBackend(
            lib_path=args.lib,
            pack_path=args.pack_path,
            rank=args.rank,
            world_size=args.world_size,
            device_module_id=args.module_id,
            max_batch=args.max_batch,
            max_seq_len=args.max_seq_len,
            max_draft_tokens=args.max_draft,
            enable_hot_tp4=args.enable_hot_tp4,
            desc_dir=args.desc_dir,
            tpc_dirs=args.tpc_dirs,
            engram_l1_json=args.engram_l1,
            hccl_rendezvous=args.hccl_rendezvous,
        )

    # Worker Ranks 1..world_size-1: connect to Rank 0 and run lockstep loop!
    if args.rank > 0:
        return run_worker_rank(
            local_backend,
            rank=args.rank,
            world_size=args.world_size,
            ctrl_sock=args.ctrl_sock or None,
            ctrl_port=args.ctrl_port or None,
            connect_timeout_s=args.ctrl_timeout_s,
            heartbeat_shm=args.heartbeat_shm or None,
        )

    # Rank 0: bind control hub (if world_size > 1) and wait for workers before advertising READY!
    backend: DirectEngineBackend = local_backend
    if args.world_size > 1:
        hub = LockstepControlHub(
            args.world_size,
            ctrl_sock=args.ctrl_sock or None,
            ctrl_port=args.ctrl_port or None,
            accept_timeout_s=args.ctrl_timeout_s,
        )
        hub.bind_and_wait_workers()
        backend = LockstepCoordinatorBackend(local_backend, hub)

    srv = DirectPodServer(
        socket_path=args.socket,
        backend=backend,
        pod_name=args.pod_name,
        heartbeat_s=args.heartbeat_s,
        heartbeat_shm=args.heartbeat_shm or None,
        heartbeat_world=args.world_size,
        rank=0,
        enable_prefix_cache=not args.no_prefix_cache,
        prefix_cache_max_bytes=int(args.prefix_cache_gib * (1024**3)),
        prefix_cache_min_tokens=args.prefix_min_tokens,
        prefix_cache_page_tokens=args.prefix_page_tokens,
        prefix_checkpoint_stride=args.prefix_checkpoint_stride,
        enable_prompt_lookup=not args.no_prompt_lookup,
        max_draft_tokens=args.max_draft,
    )

    def _handle_sig(_signum: int, _frame: Any) -> None:
        srv._worker_stop.set()
        srv._wake.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        srv.start()
        srv.join()
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
