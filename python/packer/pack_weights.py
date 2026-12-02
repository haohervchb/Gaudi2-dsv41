#!/usr/bin/env python3
"""Offline CPU streaming packer for DeepSeek-V4.1-Flash `TP4 + EP4` `.ep4w` binary weight packs.

Produces per-rank 4096-byte aligned binary packs (`dsv41_tp4ep4_r{0,1,2,3}.ep4w`) containing:
  1. Global weights: `embed.weight`, `norm.weight`, TP4-sharded BF16 `head.weight` (`32320 x 5120`),
     pre-sliced `draft_head_32k` (`32768 x 5120` BF16), `draft_markov_32k` (`32768 x 256` BF16),
     and Engram hash lookup tables (`engram.{token_map, primes, offsets, multipliers}`).
  2. All 40 backbone + 3 MTP layers' non-FP8 weights (norms, TP4-sharded `attn_sink`, router gates/biases,
     mHC weights, compressor/indexer weights, Engram L1/L14 `q_weight`/`k_weight`, `mtp.0.main_proj`,
     `mtp.2.markov_head` BF16) + manifest memmap descriptors for the 2x 94.4 GiB Host Engram tables.
  3. All 40 backbone + 3 MTP layers' pre-folded TP4-sharded FP8 dense projections (`w`, `s`, PLUS
     `s_interleaved` using `[even 64, odd 64]` per 128-element chunk for zero-shuffle Direct-SCAL TPC dequant!).
  4. All 40 backbone + 3 MTP layers' pre-sanitized EP4 FP4 routed experts (`pk13, st13, rs13, pk2, st2, rs2`)
     — 100% bit-identical to `ep4/fast_loader.py`!
  5. Pre-sliced Top-R Hot-Expert TP4 banks (`I = 512/512/512/768` per `tp4_channel_slice`) per backbone layer
     so hot-expert loading takes 0 ms!

Memory-efficient streaming:
  - Processes ONE layer at a time across all requested ranks (reads every expert from safetensors ONCE!),
  - Parallelizes per-expert FP4 sanitization + scale-stream permutation across `--workers` CPU threads with
    `torch.set_num_threads(1)` -> keeps peak host RSS < 12 GiB (well below 40 GiB budget!).

Usage:
  HABANA_VISIBLE_MODULES="" TORCH_DEVICE_BACKEND_AUTOLOAD="0" \\
    python3 ep4/pack_weights.py \\
      --model-dir /path/to/DeepSeek-V4.1-Flash \\
      --out-dir ./packs \\
      --ranks 0,1,2,3 --hot-r 32 --workers 16 --verify-layer 0
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import functools
import gc
import json
import os
import resource
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# Strictly CPU-only! Never touch Gaudi2 hardware from the offline packer.
os.environ.setdefault("HABANA_VISIBLE_MODULES", "")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "engine"), str(ROOT / "loader"), str(ROOT / "densefp8")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from packer import dense_fp8 as DF  # noqa: E402
from packer import fold_device as FOLD  # noqa: E402
from packer import load_hf as LH  # noqa: E402
from packer import fp4_layout as LY  # noqa: E402
from packer import routed_sram as RS_FP4  # noqa: E402
from packer import fast_loader as FL  # noqa: E402
from packer.direct_pack_loader import (  # noqa: E402
    ALIGN,
    DEFAULT_DATA_OFFSET,
    EP4PackReader,
    EP4PackWriter,
    interleave_f32_scales,
)
from packer.hot_experts import slice_expert_fp4, tp4_channel_slice  # noqa: E402


# ---------------------------------------------------------------------------
# Thread-safe pread safetensors checkpoint reader (zero persistent mmap bloat)
# ---------------------------------------------------------------------------
class SafetensorsPreadReader:
    """Thread-safe sharded safetensors reader using `os.preadv` (never holds 48 giant mmaps)."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        else:
            # Support single-shard synthetic checkpoints too
            self.weight_map = {}
            for fn in sorted(os.listdir(self.model_dir)):
                if not fn.endswith(".safetensors"):
                    continue
                _, hdr = self._read_header_file(self.model_dir / fn)
                for k in hdr:
                    self.weight_map[k] = fn
        self._hdr_lock = threading.Lock()
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._fd_lock = threading.Lock()
        self._fds: dict[str, int] = {}

    @staticmethod
    def _read_header_file(path: Path) -> tuple[int, dict[str, Any]]:
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        hdr.pop("__metadata__", None)
        return 8 + n, hdr

    def header(self, fn: str) -> tuple[int, dict[str, Any]]:
        with self._hdr_lock:
            h = self._headers.get(fn)
            if h is None:
                h = self._headers[fn] = self._read_header_file(self.model_dir / fn)
            return h

    def _fd(self, fn: str) -> int:
        with self._fd_lock:
            fd = self._fds.get(fn)
            if fd is None:
                fd = self._fds[fn] = os.open(str(self.model_dir / fn), os.O_RDONLY)
            return fd

    def close(self) -> None:
        with self._fd_lock:
            for fd in self._fds.values():
                os.close(fd)
            self._fds.clear()

    def __enter__(self) -> "SafetensorsPreadReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def meta(self, name: str) -> tuple[str, int, dict[str, Any]]:
        """Return `(shard_filename, abs_file_offset, tensor_meta_dict)`."""
        fn = self.weight_map[name]
        data_start, hdr = self.header(fn)
        info = hdr[name]
        a, _ = info["data_offsets"]
        return fn, data_start + int(a), info

    def pread_into(self, name: str, dst_mv: memoryview) -> dict[str, Any]:
        fn = self.weight_map[name]
        data_start, hdr = self.header(fn)
        info = hdr[name]
        a, b = info["data_offsets"]
        nb = int(b) - int(a)
        if len(dst_mv) != nb:
            raise ValueError(f"{name}: destination buffer size {len(dst_mv)} != tensor nbytes {nb}")
        fd = self._fd(fn)
        off = data_start + int(a)
        got = 0
        while got < nb:
            r = os.preadv(fd, [dst_mv[got:]], off + got)
            if r <= 0:
                raise EOFError(f"Short read for {name} in {fn} at {off + got}")
            got += r
        return info

    def read_tensor(self, name: str) -> torch.Tensor:
        fn = self.weight_map[name]
        data_start, hdr = self.header(fn)
        info = hdr[name]
        a, b = info["data_offsets"]
        nb = int(b) - int(a)
        shape = tuple(int(x) for x in info["shape"])
        dt = info["dtype"]
        buf = np.empty(nb, dtype=np.uint8)
        self.pread_into(name, memoryview(buf))
        if dt == "BF16":
            return torch.from_numpy(buf.view(np.int16)).view(torch.bfloat16).reshape(shape)
        if dt == "F32":
            return torch.from_numpy(buf.view(np.float32)).reshape(shape)
        if dt == "F16":
            return torch.from_numpy(buf.view(np.float16)).reshape(shape)
        if dt == "F8_E4M3":
            return torch.from_numpy(buf).view(torch.float8_e4m3fn).reshape(shape)
        if dt == "F8_E8M0":
            return torch.from_numpy(buf).view(torch.float8_e8m0fnu).reshape(shape)
        if dt in ("I8", "U8"):
            return torch.from_numpy(buf).reshape(shape)
        if dt == "I32":
            return torch.from_numpy(buf.view(np.int32)).reshape(shape)
        if dt == "I64":
            return torch.from_numpy(buf.view(np.int64)).reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype {dt!r} for {name}")


# ---------------------------------------------------------------------------
# Fast cached scale-stream permutation (100% bit-identical to pack_stream_view)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=16)
def _cached_stream_spec(R: int, G: int) -> tuple[np.ndarray, int, int]:
    kb = G * (LY.GROUP // 2)
    S = RS_FP4.splits_for(R, kb)
    nv = G // 8
    idx = LY.stream_index(R, G)
    return idx, S, (nv // S) * 256


def pack_stream_single_np(sc_2d: np.ndarray) -> np.ndarray:
    """Bit-identical single-expert version of `RS_FP4.pack_stream_view` using cached `stream_index`."""
    R, G = sc_2d.shape
    idx, S, width = _cached_stream_spec(R, G)
    return np.ascontiguousarray(sc_2d.reshape(R * G)[idx].reshape(R // 32, S, width), dtype=np.uint8)


def fast_rs_and_sanitize_np(pk_2d: np.ndarray, sc_2d: np.ndarray) -> tuple[np.ndarray, int]:
    """AVX-512 uint8 fast path bit-identical to `ep4.fast_loader.compute_rs_and_sanitize_packed` for 1 expert.

    Mutates `pk_2d` in place ONLY when sub-FP8-window nibbles (`Gg + (c >> 1) < 1`, e.g. `mtp.2`) are flushed to 0.
    Returns `(rs_f32 [R], n_flushed_nibbles)`.
    """
    R, KB = pk_2d.shape
    G = sc_2d.shape[1]
    assert KB == G * (LY.GROUP // 2), (pk_2d.shape, sc_2d.shape)

    pk3 = pk_2d.reshape(R, G, LY.GROUP // 2)
    lo_c = pk3 & np.uint8(7)
    hi_c = pk3 >> np.uint8(4)
    hi_c &= np.uint8(7)
    np.maximum(lo_c, hi_c, out=lo_c)
    cmax = lo_c.max(axis=-1).astype(np.int32)  # [R, G]
    del lo_c, hi_c

    e = sc_2d.astype(np.int32) - 127
    gnz = cmax > 0
    top = np.where(gnz, e + (cmax >> 1), -100000)
    M_top = top.max(axis=-1)
    rowz = M_top < -50000
    s = np.where(rowz, 0, M_top - 8)
    Gg = e - s[:, None] + 6

    over = int(np.count_nonzero(gnz & ((Gg + (cmax >> 1)) > 14)))
    nan_sc = int(np.count_nonzero(sc_2d == 255))
    if over > 0 or nan_sc > 0:
        raise FOLD.FoldWindowError(f"FP4 overflow/NaN scale: over={over}, nan_sc={nan_sc}")

    # Mathematical exactness: for any nonzero nibble c >= 1, (c >> 1) >= 0, so Gg + (c >> 1) < 1
    # can ONLY happen in groups where gnz & (Gg <= 0)!
    flushed = 0
    cand = gnz & (Gg <= 0)
    if np.any(cand):
        rr, gg = np.nonzero(cand)
        sub = pk3[rr, gg]  # [M, 16] uint8
        lo = sub & np.uint8(15)
        hi = (sub >> np.uint8(4)) & np.uint8(15)
        clo = (lo & np.uint8(7)).astype(np.int32)
        chi = (hi & np.uint8(7)).astype(np.int32)
        g_sub = Gg[rr, gg][:, None]
        under_lo = (clo > 0) & ((g_sub + (clo >> 1)) < 1)
        under_hi = (chi > 0) & ((g_sub + (chi >> 1)) < 1)
        flushed = int(np.count_nonzero(under_lo) + np.count_nonzero(under_hi))
        if flushed > 0:
            lo_out = np.where(under_lo, np.uint8(0), lo)
            hi_out = np.where(under_hi, np.uint8(0), hi)
            pk3[rr, gg] = (lo_out | (hi_out << np.uint8(4))).astype(np.uint8)

    exp_bits = (np.clip(s, -126, 127) + 127).astype(np.int32) << 23
    rs = np.ascontiguousarray(exp_bits.view(np.float32))
    return rs, flushed


def load_and_sanitize_experts_parallel(
    ckpt: SafetensorsPreadReader,
    prefix: str,
    expert_ids: list[int],
    H: int = 5120,
    I: int = 2304,
    workers: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Read, sanitize, and stream-pack `expert_ids` in parallel across CPU threads (peak transient RAM ~2-3 GiB).

    Produces tensors 100% bit-identical to `ep4.fast_loader.load_fast_resident_direct(..., device="cpu")`.
    """
    n = len(expert_ids)
    w13_rows, w13_kb = 2 * I, H // 2
    w2_rows, w2_kb = H, I // 2
    s13_g, s2_g = H // LY.GROUP, I // LY.GROUP

    _, s13_splits, s13_w = _cached_stream_spec(w13_rows, s13_g)
    _, s2_splits, s2_w = _cached_stream_spec(w2_rows, s2_g)

    pk13_out = torch.empty((n, w13_rows, w13_kb), dtype=torch.uint8)
    st13_out = torch.empty((n, w13_rows // 32, s13_splits, s13_w), dtype=torch.uint8)
    rs13_out = torch.empty((n, w13_rows), dtype=torch.float32)
    pk2_out = torch.empty((n, w2_rows, w2_kb), dtype=torch.uint8)
    st2_out = torch.empty((n, w2_rows // 32, s2_splits, s2_w), dtype=torch.uint8)
    rs2_out = torch.empty((n, w2_rows), dtype=torch.float32)

    pk13_np = pk13_out.numpy()
    st13_np = st13_out.numpy()
    rs13_np = rs13_out.numpy()
    pk2_np = pk2_out.numpy()
    st2_np = st2_out.numpy()
    rs2_np = rs2_out.numpy()

    def _work(slot_i: int) -> int:
        ge = expert_ids[slot_i]
        # Read directly into final pk13_out[slot_i] / pk2_out[slot_i] (zero extra copy!)
        pk13_view = pk13_np[slot_i]
        pk2_view = pk2_np[slot_i]
        sc13_buf = np.empty((w13_rows, s13_g), dtype=np.uint8)
        sc2_buf = np.empty((w2_rows, s2_g), dtype=np.uint8)

        ckpt.pread_into(f"{prefix}{ge}.w1.weight", memoryview(pk13_view[:I]).cast("B"))
        ckpt.pread_into(f"{prefix}{ge}.w3.weight", memoryview(pk13_view[I:]).cast("B"))
        ckpt.pread_into(f"{prefix}{ge}.w2.weight", memoryview(pk2_view).cast("B"))
        ckpt.pread_into(f"{prefix}{ge}.w1.scale", memoryview(sc13_buf[:I]).cast("B"))
        ckpt.pread_into(f"{prefix}{ge}.w3.scale", memoryview(sc13_buf[I:]).cast("B"))
        ckpt.pread_into(f"{prefix}{ge}.w2.scale", memoryview(sc2_buf).cast("B"))

        rs13_c, fl13 = fast_rs_and_sanitize_np(pk13_view, sc13_buf)
        rs13_np[slot_i] = rs13_c
        st13_np[slot_i] = pack_stream_single_np(sc13_buf)

        rs2_c, fl2 = fast_rs_and_sanitize_np(pk2_view, sc2_buf)
        rs2_np[slot_i] = rs2_c
        st2_np[slot_i] = pack_stream_single_np(sc2_buf)
        return fl13 + fl2

    n_workers = max(1, min(int(workers), n))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            flushed_total = sum(pool.map(_work, range(n)))
    else:
        flushed_total = sum(_work(i) for i in range(n))

    return pk13_out, st13_out, rs13_out, pk2_out, st2_out, rs2_out, flushed_total


# ---------------------------------------------------------------------------
# FP8 dense folding & TP4 sharding helpers (bit-identical to dense_fp8 + SingleLayoutTP)
# ---------------------------------------------------------------------------
def _assert_gaudi_fp8_safe(w: torch.Tensor, tag: str) -> None:
    max_mag = int(w.view(torch.uint8).bitwise_and(0x7F).max().item()) if w.numel() else 0
    if max_mag >= 0x78:
        raise ValueError(f"{tag}: E4M3 magnitude code {max_mag:#x} >= 0x78 would be inf/NaN on Gaudi2!")


def _fold_fp8_part(ckpt: SafetensorsPreadReader, base_name: str) -> DF.FP8Weight:
    w = ckpt.read_tensor(base_name + ".weight")
    s = ckpt.read_tensor(base_name + ".scale")
    fw = DF.fold_weight(w, s, stats=False)
    _assert_gaudi_fp8_safe(fw.w, base_name)
    return fw


def _write_fp8_bundle(writer: EP4PackWriter, prefix_key: str, w: torch.Tensor, s: torch.Tensor) -> None:
    """Write `{prefix_key}.{w, s, s_interleaved}` with Gaudi2 FP8 safety check."""
    _assert_gaudi_fp8_safe(w, prefix_key)
    s_f32 = s.to(torch.float32).contiguous()
    s_int = interleave_f32_scales(s_f32)
    writer.write_tensor(prefix_key + ".w", w.contiguous(), dtype="f8_e4m3")
    writer.write_tensor(prefix_key + ".s", s_f32, dtype="f32")
    writer.write_tensor(prefix_key + ".s_interleaved", s_int, dtype="f32")


def _shard_se_fp8(fw_w1: DF.FP8Weight, fw_w3: DF.FP8Weight, fw_w2: DF.FP8Weight, rank: int, tp_size: int) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Exact match to `SingleLayoutTP._shard_se_inplace` for FP8 shared experts (`I=2304 -> 576/card`)."""
    I = int(fw_w1.w.size(0))
    align = 32
    Ir = (
        max(align, -(-(-(-I // tp_size)) // align) * align)
        if (I % tp_size or (I // tp_size) % align)
        else (I // tp_size)
    )
    lo = min(I, rank * Ir)
    hi = min(I, lo + Ir)
    pad = Ir - (hi - lo)
    dim = int(fw_w1.w.size(1))
    w1_w, w3_w = fw_w1.w[lo:hi], fw_w3.w[lo:hi]
    w1_s, w3_s = fw_w1.s[lo:hi], fw_w3.s[lo:hi]
    w2_w = fw_w2.w[:, lo:hi]
    if pad:
        zw = fw_w1.w.new_zeros(pad, dim)
        zs = fw_w1.s.new_ones(pad)
        w1_w, w3_w = torch.cat([w1_w, zw], 0), torch.cat([w3_w, zw], 0)
        w1_s, w3_s = torch.cat([w1_s, zs], 0), torch.cat([w3_s, zs], 0)
        w2_w = torch.cat([w2_w, fw_w2.w.new_zeros(fw_w2.w.size(0), pad)], 1)
    w13_w = torch.cat([w1_w, w3_w], 0).contiguous()
    w13_s = torch.cat([w1_s, w3_s], 0).contiguous()
    return (w13_w, w13_s), (w2_w.contiguous(), fw_w2.s.contiguous())


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _select_hot_experts_from_ckpt(
    ckpt: SafetensorsPreadReader,
    layer_ids: list[int],
    hot_r: int,
    hot_profile_path: str | None = None,
) -> dict[int, list[int]]:
    if hot_r <= 0:
        return {}
    if hot_profile_path:
        raw = json.loads(Path(hot_profile_path).read_text())
        return {int(li): [int(e) for e in raw[str(li)][:hot_r]] for li in layer_ids if str(li) in raw}
    hot: dict[int, list[int]] = {}
    for li in layer_ids:
        bname = f"layers.{li}.ffn.gate.bias"
        if not ckpt.has(bname):
            continue
        b = ckpt.read_tensor(bname).float()
        _, idx = torch.topk(b, k=min(hot_r, b.numel()), largest=True, sorted=True)
        hot[li] = [int(x) for x in idx.tolist()]
    return hot


def _build_engram_table_metadata(ckpt: SafetensorsPreadReader, engram_layer_ids: list[int]) -> dict[str, Any]:
    tables: dict[str, Any] = {}
    for lid in engram_layer_ids:
        base = f"layers.{lid}.engram.embed"
        wname = base + ".weight"
        sname = base + ".scale"
        if not (ckpt.has(wname) and ckpt.has(sname)):
            continue
        wfn, w_off, w_info = ckpt.meta(wname)
        sfn, s_off, s_info = ckpt.meta(sname)
        entry: dict[str, Any] = {
            "layer_id": int(lid),
            "file": str((ckpt.model_dir / wfn).resolve()),
            "rows": int(w_info["shape"][0]),
            "weight_offset": int(w_off),
            "weight_shape": [int(x) for x in w_info["shape"]],
            "weight_dtype": "u8",
            "scale_file": str((ckpt.model_dir / sfn).resolve()),
            "scale_offset": int(s_off),
            "scale_shape": [int(x) for x in s_info["shape"]],
            "scale_dtype": "u8",
        }
        if lid == 1:
            entry["shm_json"] = ""
        tables[base] = entry
    return tables


def _build_engram_hash_tensors(model_dir: Path, cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Compute Engram N-gram hash lookup tensors (~0.5 MiB) so the C++20 engine needs zero Python tokenizer."""
    if not cfg.get("engram_layer_ids"):
        return {}
    try:
        from transformers import AutoTokenizer
        from packer import engram_hash as ENG

        layout = ENG.EngramLayout.from_config(cfg)
        if layout is None:
            return {}
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        token_map, vocab_size = ENG.build_compressed_token_map(tok)
        expected_v = int(cfg["engram_compressed_vocab_size"])
        assert vocab_size == expected_v, (vocab_size, expected_v)
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat], dtype=np.int64)
        multipliers = ENG.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size).to(torch.int64)
        return {
            "engram.token_map": torch.tensor(token_map, dtype=torch.int32),
            "engram.primes": torch.tensor(layout.primes, dtype=torch.int64),
            "engram.offsets": torch.from_numpy(offsets),
            "engram.multipliers": multipliers,
        }
    except Exception as exc:
        print(f"[pack_weights] Note: skipping engram hash tables ({exc})", flush=True)
        return {}


def _parse_layer_spec(spec: str | None, n_layers: int) -> list[int]:
    if not spec:
        return list(range(n_layers))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


# ---------------------------------------------------------------------------
# Main streaming packer
# ---------------------------------------------------------------------------
def pack_checkpoint(
    model_dir: str | Path,
    out_dir: str | Path,
    ranks: list[int],
    world_size: int = 4,
    prefix: str = "dsv41_tp4ep4",
    hot_r: int = 32,
    hot_profile: str | None = None,
    vocab_rank_path: str | None = None,
    draft_vocab_n: int = 32768,
    workers: int = 16,
    layer_ids: list[int] | None = None,
    include_mtp: bool = True,
    include_engram_hash: bool = True,
    data_offset: int = DEFAULT_DATA_OFFSET,
    verbose: bool = True,
) -> dict[int, dict[str, Any]]:
    """Stream-pack `model_dir` into `{out_dir}/{prefix}_r{rank}.ep4w` for every rank in `ranks`."""
    t_all = time.perf_counter()
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((model_dir / "inference" / "config.json").read_text())
    n_layers_total = int(cfg["n_layers"])
    n_mtp_total = int(cfg.get("n_mtp_layers", 0)) if include_mtp else 0
    H = int(cfg["dim"])
    I_full = int(cfg["moe_inter_dim"])
    E_global = int(cfg["n_routed_experts"])
    E_local = E_global // world_size
    E_mtp_global = int(cfg.get("dspark_n_routed_experts", 128))
    E_mtp_local = E_mtp_global // world_size
    n_heads = int(cfg["n_heads"])
    head_dim = int(cfg["head_dim"])
    o_groups = int(cfg["o_groups"])
    o_lora_rank = int(cfg["o_lora_rank"])
    vocab_size = int(cfg["vocab_size"])
    compress_ratios = list(cfg.get("compress_ratios", [0] * n_layers_total))
    engram_layer_ids = list(cfg.get("engram_layer_ids", []))

    active_layers = list(range(n_layers_total)) if layer_ids is None else list(layer_ids)
    assert E_global % world_size == 0, (E_global, world_size)
    assert o_groups % world_size == 0, (o_groups, world_size)
    Gr = o_groups // world_size
    hpg = n_heads // o_groups
    nq_full = n_heads * head_dim

    with SafetensorsPreadReader(model_dir) as ckpt:
        hot_by_layer = _select_hot_experts_from_ckpt(ckpt, active_layers, hot_r=hot_r, hot_profile_path=hot_profile)
        engram_tables = _build_engram_table_metadata(ckpt, engram_layer_ids)
        engram_hash_tensors = _build_engram_hash_tensors(model_dir, cfg) if include_engram_hash else {}

        Vr = -(-vocab_size // world_size)
        writers: dict[int, EP4PackWriter] = {}
        try:
            for r in ranks:
                hot_slices_r = {
                    str(li): list(tp4_channel_slice(li, r, world_size=world_size, inter_dim=I_full))
                    for li in active_layers
                    if hot_r > 0 and li in hot_by_layer
                }
                meta_r = {
                    "model_dir": str(model_dir),
                    "tp_size": world_size,
                    "ep_size": world_size,
                    "n_layers": n_layers_total,
                    "packed_layers": active_layers,
                    "n_mtp_layers": n_mtp_total,
                    "n_routed_experts": E_global,
                    "n_local_experts": E_local,
                    "experts_start_idx": r * E_local,
                    "mtp_n_routed_experts": E_mtp_global,
                    "mtp_n_local_experts": E_mtp_local,
                    "mtp_experts_start_idx": r * E_mtp_local,
                    "hot_top_r": int(hot_r),
                    "hot_expert_ids_by_layer": {str(li): hot_by_layer[li] for li in active_layers if li in hot_by_layer},
                    "hot_channel_slices_by_layer": hot_slices_r,
                    "draft_vocab_n": int(min(draft_vocab_n, vocab_size)) if draft_vocab_n > 0 else 0,
                    "vocab_size": vocab_size,
                    "head_vocab_slice": [r * Vr, min(vocab_size, (r + 1) * Vr)],
                    "engram_tables": engram_tables,
                    "model_config": cfg,
                }
                out_path = out_dir / f"{prefix}_r{r}.ep4w"
                writers[r] = EP4PackWriter(out_path, rank=r, world_size=world_size, metadata=meta_r, data_offset=data_offset)

            # ------------------------------------------------------------------
            # 1. Global weights (embed, norm, TP4-sharded head, draft_head_32k, engram hash)
            # ------------------------------------------------------------------
            t0 = time.perf_counter()
            if ckpt.has("embed.weight"):
                emb = ckpt.read_tensor("embed.weight").to(torch.bfloat16)
                for r in ranks:
                    writers[r].write_tensor("embed.weight", emb, dtype="bf16")
                del emb
            if ckpt.has("norm.weight"):
                nw = ckpt.read_tensor("norm.weight").to(torch.bfloat16)
                for r in ranks:
                    writers[r].write_tensor("norm.weight", nw, dtype="bf16")
                del nw

            draft_ids_np: np.ndarray | None = None
            if draft_vocab_n > 0:
                n_draft_v = int(min(draft_vocab_n, vocab_size))
                if vocab_rank_path and os.path.isfile(vocab_rank_path):
                    rank_np = np.load(vocab_rank_path)
                    draft_ids_np = np.sort(rank_np[:n_draft_v]).astype(np.int32)
                else:
                    draft_ids_np = np.arange(n_draft_v, dtype=np.int32)

            if ckpt.has("head.weight"):
                head_full = ckpt.read_tensor("head.weight").to(torch.bfloat16)
                V = int(head_full.size(0))
                for r in ranks:
                    lo, hi = r * Vr, min(V, (r + 1) * Vr)
                    sh = head_full[lo:hi].contiguous()
                    if sh.size(0) < Vr:
                        sh = torch.cat([sh, sh.new_zeros(Vr - sh.size(0), sh.size(1))], dim=0).contiguous()
                    writers[r].write_tensor("head.weight", sh, dtype="bf16")
                if draft_ids_np is not None:
                    ids_t = torch.from_numpy(draft_ids_np.astype(np.int64))
                    w_sub = head_full.index_select(0, ids_t).contiguous()
                    for r in ranks:
                        writers[r].write_tensor("draft_head_32k.vocab_ids", draft_ids_np, dtype="i32")
                        writers[r].write_tensor("draft_head_32k.weight", w_sub, dtype="bf16")
                    del w_sub
                del head_full

            if draft_ids_np is not None and include_mtp and n_mtp_total > 0:
                mk_name = f"mtp.{n_mtp_total - 1}.markov_head.head.weight"
                if ckpt.has(mk_name):
                    mk_full = ckpt.read_tensor(mk_name).to(torch.bfloat16)
                    mk_sub = mk_full.index_select(0, torch.from_numpy(draft_ids_np.astype(np.int64))).contiguous()
                    for r in ranks:
                        writers[r].write_tensor("draft_markov_32k.weight", mk_sub, dtype="bf16")
                    del mk_full, mk_sub

            for ename, etensor in engram_hash_tensors.items():
                for r in ranks:
                    writers[r].write_tensor(ename, etensor)
            engram_hash_tensors.clear()
            gc.collect()
            if verbose:
                print(
                    f"[pack_weights] global weights written in {time.perf_counter() - t0:.1f}s "
                    f"(max_rss={_rss_gib():.2f} GiB)",
                    flush=True,
                )

            # ------------------------------------------------------------------
            # 2. Backbone L0..39 dense (non-FP8 + TP4-sharded FP8 projections)
            # ------------------------------------------------------------------
            t_dense0 = time.perf_counter()
            for li in active_layers:
                p = f"layers.{li}"
                ratio = compress_ratios[li] if li < len(compress_ratios) else 0

                # Non-FP8 replicated params
                rep_specs: list[tuple[str, torch.dtype]] = [
                    (f"{p}.attn_norm.weight", torch.bfloat16),
                    (f"{p}.ffn_norm.weight", torch.bfloat16),
                    (f"{p}.attn.q_norm.weight", torch.bfloat16),
                    (f"{p}.attn.kv_norm.weight", torch.bfloat16),
                    (f"{p}.ffn.gate.weight", torch.bfloat16),
                    (f"{p}.ffn.gate.bias", torch.float32),
                    (f"{p}.hc_attn_base", torch.float32),
                    (f"{p}.hc_attn_fn", torch.float32),
                    (f"{p}.hc_attn_scale", torch.float32),
                    (f"{p}.hc_ffn_base", torch.float32),
                    (f"{p}.hc_ffn_fn", torch.float32),
                    (f"{p}.hc_ffn_scale", torch.float32),
                    (f"{p}.attn.compressor.norm.weight", torch.bfloat16),
                    (f"{p}.attn.compressor.wkv.weight", torch.float32 if ratio > 1 else torch.bfloat16),
                    (f"{p}.attn.compressor.wgate.weight", torch.float32),
                    (f"{p}.attn.indexer.weights_proj.weight", torch.bfloat16),
                    (f"{p}.attn.indexer.wk.weight", torch.bfloat16),
                    (f"{p}.attn.indexer.k_norm.weight", torch.bfloat16),
                    (f"{p}.engram.q_weight", torch.bfloat16),
                    (f"{p}.engram.k_weight", torch.bfloat16),
                ]
                for tname, target_dt in rep_specs:
                    if ckpt.has(tname):
                        t = ckpt.read_tensor(tname).to(target_dt)
                        for r in ranks:
                            writers[r].write_tensor(tname, t)
                        del t

                # TP4-sharded attn_sink
                sink_name = f"{p}.attn.attn_sink"
                if ckpt.has(sink_name):
                    sink_full = ckpt.read_tensor(sink_name).to(torch.float32)
                    for r in ranks:
                        g0 = (r * Gr) % o_groups
                        h0, h1 = g0 * hpg, (g0 + Gr) * hpg
                        writers[r].write_tensor(sink_name, sink_full[h0:h1].contiguous(), dtype="f32")
                    del sink_full

                # FP8 dense projections (fold full ONCE, then TP4-slice matching SingleLayoutTP!)
                fw_qa = _fold_fp8_part(ckpt, f"{p}.attn.wq_a")
                fw_kv = _fold_fp8_part(ckpt, f"{p}.attn.wkv")
                fw_qa_kv = DF.cat_rows([fw_qa, fw_kv])
                for r in ranks:
                    _write_fp8_bundle(writers[r], f"{p}.f8.qa_kv", fw_qa_kv.w, fw_qa_kv.s)
                del fw_qa, fw_kv, fw_qa_kv

                fw_qb_parts = [_fold_fp8_part(ckpt, f"{p}.attn.wq_b")]
                if ckpt.has(f"{p}.attn.indexer.wq_b.weight"):
                    fw_qb_parts.append(_fold_fp8_part(ckpt, f"{p}.attn.indexer.wq_b"))
                fw_qb_full = fw_qb_parts[0] if len(fw_qb_parts) == 1 else DF.cat_rows(fw_qb_parts)
                for r in ranks:
                    g0 = (r * Gr) % o_groups
                    h0, h1 = g0 * hpg, (g0 + Gr) * hpg
                    qb_w = torch.cat([fw_qb_full.w[h0 * head_dim : h1 * head_dim], fw_qb_full.w[nq_full:]], dim=0).contiguous()
                    qb_s = torch.cat([fw_qb_full.s[h0 * head_dim : h1 * head_dim], fw_qb_full.s[nq_full:]], dim=0).contiguous()
                    _write_fp8_bundle(writers[r], f"{p}.f8.qb", qb_w, qb_s)
                del fw_qb_parts, fw_qb_full

                fw_wa = DF.grouped(_fold_fp8_part(ckpt, f"{p}.attn.wo_a"), o_groups)
                for r in ranks:
                    g0 = (r * Gr) % o_groups
                    g1 = g0 + Gr
                    _write_fp8_bundle(writers[r], f"{p}.f8.wo_a", fw_wa.w[g0:g1].contiguous(), fw_wa.s[g0:g1].contiguous())
                del fw_wa

                fw_wb = _fold_fp8_part(ckpt, f"{p}.attn.wo_b")
                for r in ranks:
                    g0 = (r * Gr) % o_groups
                    g1 = g0 + Gr
                    wb_w = fw_wb.w[:, g0 * o_lora_rank : g1 * o_lora_rank].contiguous()
                    _write_fp8_bundle(writers[r], f"{p}.f8.wo_b", wb_w, fw_wb.s.contiguous())
                del fw_wb

                fw_w1 = _fold_fp8_part(ckpt, f"{p}.ffn.shared_experts.w1")
                fw_w3 = _fold_fp8_part(ckpt, f"{p}.ffn.shared_experts.w3")
                fw_w2 = _fold_fp8_part(ckpt, f"{p}.ffn.shared_experts.w2")
                for r in ranks:
                    (w13_w, w13_s), (w2_w, w2_s) = _shard_se_fp8(fw_w1, fw_w3, fw_w2, rank=r, tp_size=world_size)
                    _write_fp8_bundle(writers[r], f"{p}.f8.w13", w13_w, w13_s)
                    _write_fp8_bundle(writers[r], f"{p}.f8.w2", w2_w, w2_s)
                del fw_w1, fw_w3, fw_w2

                if ckpt.has(f"{p}.engram.wkv.weight"):
                    fw_eng = _fold_fp8_part(ckpt, f"{p}.engram.wkv")
                    for r in ranks:
                        _write_fp8_bundle(writers[r], f"{p}.f8.engram_wkv", fw_eng.w, fw_eng.s)
                    del fw_eng

            if verbose:
                print(
                    f"[pack_weights] backbone dense ({len(active_layers)} layers) written in "
                    f"{time.perf_counter() - t_dense0:.1f}s (max_rss={_rss_gib():.2f} GiB)",
                    flush=True,
                )

            # ------------------------------------------------------------------
            # 3. MTP 0..2 dense (attn unsharded, shared_experts TP4-sharded)
            # ------------------------------------------------------------------
            if include_mtp and n_mtp_total > 0:
                t_mtp0 = time.perf_counter()
                for mi in range(n_mtp_total):
                    p = f"mtp.{mi}"
                    mtp_specs: list[tuple[str, torch.dtype]] = [
                        (f"{p}.attn_norm.weight", torch.bfloat16),
                        (f"{p}.ffn_norm.weight", torch.bfloat16),
                        (f"{p}.attn.q_norm.weight", torch.bfloat16),
                        (f"{p}.attn.kv_norm.weight", torch.bfloat16),
                        (f"{p}.attn.attn_sink", torch.float32),
                        (f"{p}.ffn.gate.weight", torch.bfloat16),
                        (f"{p}.ffn.gate.bias", torch.float32),
                        (f"{p}.hc_attn_base", torch.float32),
                        (f"{p}.hc_attn_fn", torch.float32),
                        (f"{p}.hc_attn_scale", torch.float32),
                        (f"{p}.hc_ffn_base", torch.float32),
                        (f"{p}.hc_ffn_fn", torch.float32),
                        (f"{p}.hc_ffn_scale", torch.float32),
                        (f"{p}.main_norm.weight", torch.bfloat16),
                        (f"{p}.norm.weight", torch.bfloat16),
                        (f"{p}.confidence_head.proj.weight", torch.float32),
                        (f"{p}.markov_head.embed.weight", torch.bfloat16),
                        (f"{p}.markov_head.head.weight", torch.bfloat16),
                    ]
                    for tname, target_dt in mtp_specs:
                        if ckpt.has(tname):
                            t = ckpt.read_tensor(tname).to(target_dt)
                            for r in ranks:
                                writers[r].write_tensor(tname, t)
                            del t

                    # mtp.0.main_proj: exact dequantized BF16 (for model.py) + folded FP8 (for Direct-SCAL C++)
                    mp_name = f"{p}.main_proj.weight"
                    if ckpt.has(mp_name):
                        mp_w = ckpt.read_tensor(mp_name)
                        mp_s = ckpt.read_tensor(f"{p}.main_proj.scale")
                        mp_bf16 = LH.dequant_fp8_block(mp_w, mp_s).to(torch.bfloat16).contiguous()
                        fw_mp = DF.fold_weight(mp_w, mp_s, stats=False)
                        for r in ranks:
                            writers[r].write_tensor(mp_name, mp_bf16, dtype="bf16")
                            _write_fp8_bundle(writers[r], f"{p}.f8.main_proj", fw_mp.w, fw_mp.s)
                        del mp_w, mp_s, mp_bf16, fw_mp

                    # MTP attention FP8 (unsharded, exact match to SingleLayoutTP)
                    fw_qa = _fold_fp8_part(ckpt, f"{p}.attn.wq_a")
                    fw_kv = _fold_fp8_part(ckpt, f"{p}.attn.wkv")
                    fw_qa_kv = DF.cat_rows([fw_qa, fw_kv])
                    fw_qb = _fold_fp8_part(ckpt, f"{p}.attn.wq_b")
                    fw_wa = DF.grouped(_fold_fp8_part(ckpt, f"{p}.attn.wo_a"), o_groups)
                    fw_wb = _fold_fp8_part(ckpt, f"{p}.attn.wo_b")
                    for r in ranks:
                        _write_fp8_bundle(writers[r], f"{p}.f8.qa_kv", fw_qa_kv.w, fw_qa_kv.s)
                        _write_fp8_bundle(writers[r], f"{p}.f8.qb", fw_qb.w, fw_qb.s)
                        _write_fp8_bundle(writers[r], f"{p}.f8.wo_a", fw_wa.w, fw_wa.s)
                        _write_fp8_bundle(writers[r], f"{p}.f8.wo_b", fw_wb.w, fw_wb.s)
                    del fw_qa, fw_kv, fw_qa_kv, fw_qb, fw_wa, fw_wb

                    # MTP shared_experts FP8 (TP4-sharded!)
                    fw_w1 = _fold_fp8_part(ckpt, f"{p}.ffn.shared_experts.w1")
                    fw_w3 = _fold_fp8_part(ckpt, f"{p}.ffn.shared_experts.w3")
                    fw_w2 = _fold_fp8_part(ckpt, f"{p}.ffn.shared_experts.w2")
                    for r in ranks:
                        (w13_w, w13_s), (w2_w, w2_s) = _shard_se_fp8(fw_w1, fw_w3, fw_w2, rank=r, tp_size=world_size)
                        _write_fp8_bundle(writers[r], f"{p}.f8.w13", w13_w, w13_s)
                        _write_fp8_bundle(writers[r], f"{p}.f8.w2", w2_w, w2_s)
                    del fw_w1, fw_w3, fw_w2
                if verbose:
                    print(
                        f"[pack_weights] MTP dense ({n_mtp_total} layers) written in "
                        f"{time.perf_counter() - t_mtp0:.1f}s (max_rss={_rss_gib():.2f} GiB)",
                        flush=True,
                    )

            # ------------------------------------------------------------------
            # 4. Backbone L0..39 pre-sanitized EP4 FP4 experts + pre-sliced Top-R Hot Experts
            # ------------------------------------------------------------------
            t_exp0 = time.perf_counter()
            flushed_backbone = 0
            for idx_l, li in enumerate(active_layers):
                tl = time.perf_counter()
                ep_prefix = f"layers.{li}.ffn.experts."
                hot_ids = hot_by_layer.get(li, []) if hot_r > 0 else []
                R_hot = len(hot_ids)

                # Pre-allocate per-dst-rank hot buffers for this layer (~140 MiB/rank)
                hot_bufs: dict[int, tuple[torch.Tensor, ...]] = {}
                hot_by_owner: dict[int, list[tuple[int, int]]] = {o: [] for o in range(world_size)}
                if R_hot > 0:
                    for hi, ge in enumerate(hot_ids):
                        owner = ge // E_local
                        local_e = ge - owner * E_local
                        hot_by_owner[owner].append((hi, local_e))
                    for r in ranks:
                        c0, c1 = tp4_channel_slice(li, r, world_size=world_size, inter_dim=I_full)
                        Ic = c1 - c0
                        hot_bufs[r] = (
                            torch.empty((R_hot, 2 * Ic, H // 2), dtype=torch.uint8),
                            torch.empty((R_hot, (2 * Ic) // 32, 1, (H // 256) * 256), dtype=torch.uint8),
                            torch.empty((R_hot, 2 * Ic), dtype=torch.float32),
                            torch.empty((R_hot, H, Ic // 2), dtype=torch.uint8),
                            torch.empty((R_hot, H // 32, 1, (Ic // 256) * 256), dtype=torch.uint8),
                            torch.empty((R_hot, H), dtype=torch.float32),
                        )

                for owner in range(world_size):
                    e0 = owner * E_local
                    if owner in writers:
                        eids = list(range(e0, e0 + E_local))
                        pk13, st13, rs13, pk2, st2, rs2, fl = load_and_sanitize_experts_parallel(
                            ckpt, ep_prefix, eids, H=H, I=I_full, workers=workers
                        )
                        flushed_backbone += fl
                        w = writers[owner]
                        fp4_pre = f"layers.{li}.ffn.fp4"
                        w.write_tensor(fp4_pre + ".pk13", pk13, dtype="u8")
                        w.write_tensor(fp4_pre + ".st13", st13, dtype="u8")
                        w.write_tensor(fp4_pre + ".rs13", rs13, dtype="f32")
                        w.write_tensor(fp4_pre + ".pk2", pk2, dtype="u8")
                        w.write_tensor(fp4_pre + ".st2", st2, dtype="u8")
                        w.write_tensor(fp4_pre + ".rs2", rs2, dtype="f32")

                        if R_hot > 0 and hot_by_owner[owner]:
                            fp4_obj = RS_FP4.FastResident(pk13, st13, rs13, pk2, st2, rs2, start=e0)
                            for hi, local_e in hot_by_owner[owner]:
                                for dst_r in ranks:
                                    c0, c1 = tp4_channel_slice(li, dst_r, world_size=world_size, inter_dim=I_full)
                                    sl = slice_expert_fp4(fp4_obj, local_e, c0, c1)
                                    for k_i in range(6):
                                        hot_bufs[dst_r][k_i][hi].copy_(sl[k_i])
                            del fp4_obj
                        del pk13, st13, rs13, pk2, st2, rs2
                    elif R_hot > 0 and hot_by_owner[owner]:
                        # Single-rank pack mode: read ONLY the hot experts owned by this non-target rank!
                        hot_eids = [e0 + local_e for _, local_e in hot_by_owner[owner]]
                        pk13, st13, rs13, pk2, st2, rs2, fl = load_and_sanitize_experts_parallel(
                            ckpt, ep_prefix, hot_eids, H=H, I=I_full, workers=workers
                        )
                        flushed_backbone += fl
                        fp4_sub = RS_FP4.FastResident(pk13, st13, rs13, pk2, st2, rs2, start=0)
                        for slot_i, (hi, _) in enumerate(hot_by_owner[owner]):
                            for dst_r in ranks:
                                c0, c1 = tp4_channel_slice(li, dst_r, world_size=world_size, inter_dim=I_full)
                                sl = slice_expert_fp4(fp4_sub, slot_i, c0, c1)
                                for k_i in range(6):
                                    hot_bufs[dst_r][k_i][hi].copy_(sl[k_i])
                        del fp4_sub, pk13, st13, rs13, pk2, st2, rs2

                if R_hot > 0:
                    hmap = torch.full((E_global,), -1, dtype=torch.int32)
                    for hi, ge in enumerate(hot_ids):
                        hmap[ge] = hi
                    hpre = f"layers.{li}.ffn.hot_fp4"
                    for r in ranks:
                        hb = hot_bufs[r]
                        w = writers[r]
                        w.write_tensor(hpre + ".pk13", hb[0], dtype="u8")
                        w.write_tensor(hpre + ".st13", hb[1], dtype="u8")
                        w.write_tensor(hpre + ".rs13", hb[2], dtype="f32")
                        w.write_tensor(hpre + ".pk2", hb[3], dtype="u8")
                        w.write_tensor(hpre + ".st2", hb[4], dtype="u8")
                        w.write_tensor(hpre + ".rs2", hb[5], dtype="f32")
                        w.write_tensor(hpre + ".map", hmap, dtype="i32")
                    del hot_bufs, hmap

                if verbose and (idx_l % 4 == 0 or idx_l == len(active_layers) - 1):
                    r0_gib = writers[ranks[0]].data_bytes_written / 2**30
                    print(
                        f"[pack_weights] backbone L{li:02d} ({idx_l + 1}/{len(active_layers)}) "
                        f"layer={time.perf_counter() - tl:.2f}s elapsed={time.perf_counter() - t_exp0:.1f}s "
                        f"r{ranks[0]}={r0_gib:.2f} GiB max_rss={_rss_gib():.2f} GiB",
                        flush=True,
                    )

            # ------------------------------------------------------------------
            # 5. MTP 0..2 pre-sanitized EP4 FP4 routed experts (includes mtp.2 nibble flush!)
            # ------------------------------------------------------------------
            flushed_mtp = 0
            if include_mtp and n_mtp_total > 0:
                t_mexp0 = time.perf_counter()
                for mi in range(n_mtp_total):
                    ep_prefix = f"mtp.{mi}.ffn.experts."
                    for r in ranks:
                        e0 = r * E_mtp_local
                        eids = list(range(e0, e0 + E_mtp_local))
                        pk13, st13, rs13, pk2, st2, rs2, fl = load_and_sanitize_experts_parallel(
                            ckpt, ep_prefix, eids, H=H, I=I_full, workers=workers
                        )
                        flushed_mtp += fl
                        w = writers[r]
                        fp4_pre = f"mtp.{mi}.ffn.fp4"
                        w.write_tensor(fp4_pre + ".pk13", pk13, dtype="u8")
                        w.write_tensor(fp4_pre + ".st13", st13, dtype="u8")
                        w.write_tensor(fp4_pre + ".rs13", rs13, dtype="f32")
                        w.write_tensor(fp4_pre + ".pk2", pk2, dtype="u8")
                        w.write_tensor(fp4_pre + ".st2", st2, dtype="u8")
                        w.write_tensor(fp4_pre + ".rs2", rs2, dtype="f32")
                        del pk13, st13, rs13, pk2, st2, rs2
                if verbose:
                    print(
                        f"[pack_weights] MTP FP4 experts ({n_mtp_total} layers, flushed_nibbles={flushed_mtp}) "
                        f"written in {time.perf_counter() - t_mexp0:.1f}s (max_rss={_rss_gib():.2f} GiB)",
                        flush=True,
                    )

            # ------------------------------------------------------------------
            # 6. Finalize headers & JSON manifests
            # ------------------------------------------------------------------
            results: dict[int, dict[str, Any]] = {}
            for r in ranks:
                info = writers[r].finalize(
                    extra_metadata={
                        "flushed_backbone_nibbles": flushed_backbone,
                        "flushed_mtp_nibbles": flushed_mtp,
                    }
                )
                results[r] = info
                if verbose:
                    print(
                        f"[pack_weights] finalized r{r}: {info['path']} "
                        f"({info['total_file_bytes'] / 2**30:.3f} GiB, {info['num_tensors']} tensors, "
                        f"manifest={info['manifest_len']} B)",
                        flush=True,
                    )
            if verbose:
                print(
                    f"[pack_weights] ALL DONE in {time.perf_counter() - t_all:.1f}s "
                    f"(max_rss={_rss_gib():.2f} GiB)",
                    flush=True,
                )
            return results
        finally:
            for w in writers.values():
                if not w._finalized:
                    w._fh.close()


# ---------------------------------------------------------------------------
# Bit-exact verification against `ep4/fast_loader.py` + `dense_fp8.py` + `hot_experts.py`
# ---------------------------------------------------------------------------
def _tensor_bit_diffs(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f"Shape/dtype mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
    if a.dtype == torch.float32:
        return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum().item())
    if a.dtype == torch.bfloat16:
        return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum().item())
    if a.dtype == torch.float8_e4m3fn:
        return int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum().item())
    return int((a.contiguous() != b.contiguous()).sum().item())


def verify_packed_layer(
    pack_paths: dict[int, str | Path],
    model_dir: str | Path,
    layer_id: int,
    world_size: int = 4,
    workers: int = 16,
    verbose: bool = True,
) -> dict[str, Any]:
    """Bit-exact spot-check of `layer_id` in `.ep4w` against `ep4/fast_loader.py`, `dense_fp8.py`, and `hot_experts.py`."""
    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "inference" / "config.json").read_text())
    E_global = int(cfg["n_routed_experts"])
    E_local = E_global // world_size
    I_full = int(cfg["moe_inter_dim"])
    o_groups = int(cfg["o_groups"])
    o_lora_rank = int(cfg["o_lora_rank"])
    n_heads = int(cfg["n_heads"])
    head_dim = int(cfg["head_dim"])
    Gr = o_groups // world_size
    hpg = n_heads // o_groups
    nq_full = n_heads * head_dim

    # Point fold_device at model_dir cleanly for ground-truth FL.load_fast_resident_direct call
    orig_ckpt, orig_idx = FOLD.CKPT, FOLD._index
    FOLD.CKPT = str(model_dir)
    if orig_ckpt != str(model_dir):
        FOLD._index = None

    hf_reader = LH.HFReader(str(model_dir))
    total_diffs = 0
    checked_tensors = 0
    ref_fp4_by_owner: dict[int, RS_FP4.FastResident] = {}

    try:
        # Reference dense FP8 for this layer directly via dense_fp8.load_layer
        p = f"layers.{layer_id}"
        ref_f8 = DF.load_layer(hf_reader, p + ".", "cpu", o_groups=o_groups, stats=False)
        ref_sink = hf_reader.tensor(f"{p}.attn.attn_sink").to(torch.float32)
        ref_bias = hf_reader.tensor(f"{p}.ffn.gate.bias").to(torch.float32)

        for rank, pack_path in sorted(pack_paths.items()):
            with EP4PackReader(pack_path) as pr:
                assert pr.rank == rank and pr.world_size == world_size
                assert pr.data_offset % ALIGN == 0

                # 1. Verify FP4 routed experts against ep4.fast_loader.load_fast_resident_direct!
                e0 = rank * E_local
                ref_res, _ = FL.load_fast_resident_direct(f"{p}.ffn.experts.", e0, E_local, "cpu", threads=workers)
                ref_fp4_by_owner[rank] = ref_res
                for fname, ref_t in (
                    ("pk13", ref_res.pk13),
                    ("st13", ref_res.st13),
                    ("rs13", ref_res.rs13),
                    ("pk2", ref_res.pk2),
                    ("st2", ref_res.st2),
                    ("rs2", ref_res.rs2),
                ):
                    got = pr.tensor(f"{p}.ffn.fp4.{fname}")
                    d = _tensor_bit_diffs(got, ref_t)
                    total_diffs += d
                    checked_tensors += 1
                    assert d == 0, f"r{rank} L{layer_id} fp4.{fname} has {d} bit diffs!"

                # 2. Verify TP4-sharded FP8 dense projections (.w, .s, .s_interleaved)
                g0 = (rank * Gr) % o_groups
                g1 = g0 + Gr
                h0, h1 = g0 * hpg, g1 * hpg
                Ir = I_full // world_size
                lo, hi = rank * Ir, (rank + 1) * Ir

                expected_f8 = {
                    "qa_kv": (ref_f8["qa_kv"].w, ref_f8["qa_kv"].s),
                    "qb": (
                        torch.cat([ref_f8["qb"].w[h0 * head_dim : h1 * head_dim], ref_f8["qb"].w[nq_full:]], 0),
                        torch.cat([ref_f8["qb"].s[h0 * head_dim : h1 * head_dim], ref_f8["qb"].s[nq_full:]], 0),
                    ),
                    "wo_a": (ref_f8["wo_a"].w[g0:g1], ref_f8["wo_a"].s[g0:g1]),
                    "wo_b": (ref_f8["wo_b"].w[:, g0 * o_lora_rank : g1 * o_lora_rank], ref_f8["wo_b"].s),
                    "w13": (
                        torch.cat([ref_f8["w13"].w[lo:hi], ref_f8["w13"].w[I_full + lo : I_full + hi]], 0),
                        torch.cat([ref_f8["w13"].s[lo:hi], ref_f8["w13"].s[I_full + lo : I_full + hi]], 0),
                    ),
                    "w2": (ref_f8["w2"].w[:, lo:hi], ref_f8["w2"].s),
                }
                if "engram_wkv" in ref_f8:
                    expected_f8["engram_wkv"] = (ref_f8["engram_wkv"].w, ref_f8["engram_wkv"].s)

                for k, (rw, rs) in expected_f8.items():
                    dw = _tensor_bit_diffs(pr.tensor(f"{p}.f8.{k}.w"), rw)
                    ds = _tensor_bit_diffs(pr.tensor(f"{p}.f8.{k}.s"), rs)
                    di = _tensor_bit_diffs(pr.tensor(f"{p}.f8.{k}.s_interleaved"), interleave_f32_scales(rs))
                    total_diffs += dw + ds + di
                    checked_tensors += 3
                    assert dw == 0 and ds == 0 and di == 0, f"r{rank} L{layer_id} f8.{k} diffs: w={dw} s={ds} si={di}"

                # 3. Verify TP4-sharded attn_sink & gate.bias
                d_sink = _tensor_bit_diffs(pr.tensor(f"{p}.attn.attn_sink"), ref_sink[h0:h1])
                d_bias = _tensor_bit_diffs(pr.tensor(f"{p}.ffn.gate.bias"), ref_bias)
                total_diffs += d_sink + d_bias
                checked_tensors += 2
                assert d_sink == 0 and d_bias == 0

                # 4. Verify Hot Experts owned by already-loaded ranks (all 4 ranks if all 4 verified!)
                hot_ids = pr.meta.get("hot_expert_ids_by_layer", {}).get(str(layer_id), [])
                if hot_ids and pr.has(f"{p}.ffn.hot_fp4.pk13"):
                    _, exp_top = torch.topk(ref_bias, k=len(hot_ids), largest=True, sorted=True)
                    assert hot_ids == [int(x) for x in exp_top.tolist()], "hot_ids mismatch vs gate.bias topk"
                    c0, c1 = tp4_channel_slice(layer_id, rank, world_size=world_size, inter_dim=I_full)
                    h_pk13 = pr.tensor(f"{p}.ffn.hot_fp4.pk13")
                    h_st13 = pr.tensor(f"{p}.ffn.hot_fp4.st13")
                    h_rs13 = pr.tensor(f"{p}.ffn.hot_fp4.rs13")
                    h_pk2 = pr.tensor(f"{p}.ffn.hot_fp4.pk2")
                    h_st2 = pr.tensor(f"{p}.ffn.hot_fp4.st2")
                    h_rs2 = pr.tensor(f"{p}.ffn.hot_fp4.rs2")
                    h_map = pr.tensor(f"{p}.ffn.hot_fp4.map")
                    for hi_idx, ge in enumerate(hot_ids):
                        assert int(h_map[ge].item()) == hi_idx
                        owner = ge // E_local
                        local_e = ge - owner * E_local
                        if owner not in ref_fp4_by_owner:
                            ref_fp4_by_owner[owner], _ = FL.load_fast_resident_direct(
                                f"{p}.ffn.experts.", owner * E_local, E_local, "cpu", threads=workers
                            )
                        sl = slice_expert_fp4(ref_fp4_by_owner[owner], local_e, c0, c1)
                        for got_t, ref_t, nm in zip(
                            (h_pk13[hi_idx], h_st13[hi_idx], h_rs13[hi_idx], h_pk2[hi_idx], h_st2[hi_idx], h_rs2[hi_idx]),
                            sl,
                            ("pk13", "st13", "rs13", "pk2", "st2", "rs2"),
                        ):
                            dh = _tensor_bit_diffs(got_t, ref_t)
                            total_diffs += dh
                            checked_tensors += 1
                            assert dh == 0, f"r{rank} L{layer_id} hot[{hi_idx}] (ge={ge}) {nm} has {dh} bit diffs!"
    finally:
        hf_reader.close()
        FOLD.CKPT = orig_ckpt
        FOLD._index = orig_idx
        ref_fp4_by_owner.clear()

    rep = {
        "layer_id": layer_id,
        "ranks_verified": sorted(pack_paths.keys()),
        "checked_tensors": checked_tensors,
        "total_bit_diffs": total_diffs,
        "bit_exact": total_diffs == 0,
        "verify_s": round(time.perf_counter() - t0, 2),
    }
    if verbose:
        print(f"[pack_weights] VERIFY L{layer_id}: {json.dumps(rep)}", flush=True)
    return rep


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack DeepSeek-V4.1-Flash checkpoint into TP4+EP4 .ep4w binary files.")
    ap.add_argument("--model-dir", default="/path/to/DeepSeek-V4.1-Flash")
    ap.add_argument("--out-dir", default="./packs")
    ap.add_argument("--prefix", default="dsv41_tp4ep4")
    ap.add_argument("--ranks", default="0,1,2,3")
    ap.add_argument("--world-size", type=int, default=4)
    ap.add_argument("--hot-r", type=int, default=32)
    ap.add_argument("--hot-profile", default=None)
    ap.add_argument("--vocab-rank-path", default=None, help="Optional .npy token frequency ranking for 32K draft head")
    ap.add_argument("--draft-vocab-n", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--layers", default=None, help="Optional layer subset/range (e.g. '0' or '0-3'); default all 40.")
    ap.add_argument("--skip-mtp", action="store_true")
    ap.add_argument("--verify-layer", default=None, help="Layer id (or comma-separated ids) to spot-check bit-exactness.")
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Do not write full production packs; verify existing packs in --out-dir or temp-pack the --verify-layer(s).",
    )
    args = ap.parse_args(argv)

    ranks = [int(x.strip()) for x in args.ranks.split(",") if x.strip()]
    verify_layers = (
        [int(x.strip()) for x in str(args.verify_layer).split(",") if x.strip()]
        if args.verify_layer is not None
        else []
    )
    cfg = json.loads((Path(args.model_dir) / "inference" / "config.json").read_text())
    layer_ids = _parse_layer_spec(args.layers, int(cfg["n_layers"]))

    if args.verify_only:
        if not verify_layers:
            verify_layers = [0]
        existing = {r: Path(args.out_dir) / f"{args.prefix}_r{r}.ep4w" for r in ranks}
        if all(p.is_file() for p in existing.values()):
            for vl in verify_layers:
                verify_packed_layer(existing, args.model_dir, vl, world_size=args.world_size, workers=args.workers)
            return 0
        # Pack only the requested verify layer(s) into a temp directory and verify bit-exactness!
        with tempfile.TemporaryDirectory(prefix="ep4w_verify_") as td:
            res = pack_checkpoint(
                model_dir=args.model_dir,
                out_dir=td,
                ranks=ranks,
                world_size=args.world_size,
                prefix=args.prefix,
                hot_r=args.hot_r,
                hot_profile=args.hot_profile,
                vocab_rank_path=args.vocab_rank_path,
                draft_vocab_n=args.draft_vocab_n,
                workers=args.workers,
                layer_ids=verify_layers,
                include_mtp=False,
                include_engram_hash=False,
            )
            paths = {r: info["path"] for r, info in res.items()}
            for vl in verify_layers:
                verify_packed_layer(paths, args.model_dir, vl, world_size=args.world_size, workers=args.workers)
        return 0

    res = pack_checkpoint(
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        ranks=ranks,
        world_size=args.world_size,
        prefix=args.prefix,
        hot_r=args.hot_r,
        hot_profile=args.hot_profile,
        vocab_rank_path=args.vocab_rank_path,
        draft_vocab_n=args.draft_vocab_n,
        workers=args.workers,
        layer_ids=layer_ids,
        include_mtp=not args.skip_mtp,
    )
    if verify_layers:
        paths = {r: info["path"] for r, info in res.items()}
        for vl in verify_layers:
            verify_packed_layer(paths, args.model_dir, vl, world_size=args.world_size, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
