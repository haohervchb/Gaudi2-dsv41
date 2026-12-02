"""Pre-packed binary weight format (`.ep4w`) & zero-copy mmap loader (`python/packer/direct_pack_loader.py`).

Readable by BOTH Python (`EP4PackReader` via `numpy.memmap` / `torch.from_numpy`) and C++20
(`csrc/engine/`, 64-byte fixed little-endian header + UTF-8 JSON manifest at offset 64, followed by
4096-byte aligned raw tensor payloads starting at `data_offset`).

Binary Layout (little-endian):
  [0..7]    char[8]  magic           = b"EP4W0001"
  [8..15]   uint64   manifest_offset = 64
  [16..23]  uint64   manifest_len    = exact UTF-8 byte length of JSON manifest
  [24..31]  uint64   data_offset     = 4096-aligned start of raw tensor payload region
  [32..39]  uint64   data_nbytes     = 4096-aligned total byte length of payload region
  [40..43]  uint32   version         = 1
  [44..47]  uint32   flags           = 0 (reserved)
  [48..51]  uint32   rank            = 0 .. world_size - 1
  [52..55]  uint32   world_size      = 4
  [56..63]  uint64   reserved        = 0
  [64 .. 64+manifest_len)            UTF-8 JSON manifest
  [64+manifest_len .. data_offset)   zero padding
  [data_offset .. data_offset+data_nbytes)
                                     4096-byte aligned raw tensor payloads; every entry's
                                     `offset` in the JSON manifest is relative to `data_offset`
                                     (so `file_offset = data_offset + offset` and in a single HBM
                                     arena `hbm_addr = arena_base + offset`).
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "engine"), str(ROOT / "loader"), str(ROOT / "densefp8")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MAGIC = b"EP4W0001"
FORMAT_NAME = "ep4w-1"
VERSION = 1
HEADER_SIZE = 64
MANIFEST_OFFSET = 64
ALIGN = 4096
DEFAULT_DATA_OFFSET = 4 << 20  # 4 MiB (1024 * 4096); ample room for JSON manifest
HEADER_FMT = "<8sQQQQIIIIQ"
assert struct.calcsize(HEADER_FMT) == HEADER_SIZE

# Canonical dtype registry:
#   name -> (itemsize, numpy_storage_dtype, torch_dtype)
DTYPE_INFO: dict[str, tuple[int, Any, torch.dtype]] = {
    "u8": (1, np.uint8, torch.uint8),
    "f8_e4m3": (1, np.uint8, torch.float8_e4m3fn),
    "bf16": (2, np.uint16, torch.bfloat16),
    "f16": (2, np.float16, torch.float16),
    "f32": (4, np.float32, torch.float32),
    "i32": (4, np.int32, torch.int32),
    "i64": (8, np.int64, torch.int64),
}

TORCH_TO_EP4W_DTYPE: dict[torch.dtype, str] = {
    torch.uint8: "u8",
    torch.float8_e4m3fn: "f8_e4m3",
    torch.bfloat16: "bf16",
    torch.float16: "f16",
    torch.float32: "f32",
    torch.int32: "i32",
    torch.int64: "i64",
}

NP_TO_EP4W_DTYPE: dict[np.dtype, str] = {
    np.dtype(np.uint8): "u8",
    np.dtype(np.float16): "f16",
    np.dtype(np.float32): "f32",
    np.dtype(np.int32): "i32",
    np.dtype(np.int64): "i64",
}

_ZERO_PAGE = b"\x00" * ALIGN


def align_up(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) // align * align


def interleave_f32_scales(s: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Reorder F32 scales into `[even 64, odd 64]` per 128-element chunk.

    Exact bit-for-bit match to `DirectRuntime::interleave_f32_scales`
    (`src/direct_mme.cpp`):
        for base in range(0, N, 128):
            for k in range(64):
                out[base + k]      = src[base + 2 * k]
                out[base + 64 + k] = src[base + 2 * k + 1]
    """
    is_torch = isinstance(s, torch.Tensor)
    if is_torch:
        orig_dev = s.device
        arr = np.ascontiguousarray(s.detach().to("cpu", dtype=torch.float32).numpy(), dtype=np.float32)
    else:
        arr = np.ascontiguousarray(s, dtype=np.float32)

    flat = arr.reshape(-1)
    if flat.size % 128 != 0:
        raise ValueError(f"interleave_f32_scales: element count {flat.size} (shape={arr.shape}) must be a multiple of 128")
    chunks = flat.reshape(-1, 64, 2)
    out = np.ascontiguousarray(np.concatenate([chunks[:, :, 0], chunks[:, :, 1]], axis=1).reshape(arr.shape), dtype=np.float32)
    if is_torch:
        return torch.from_numpy(out).to(orig_dev)
    return out


def deinterleave_f32_scales(s: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Exact inverse of `interleave_f32_scales`."""
    is_torch = isinstance(s, torch.Tensor)
    if is_torch:
        orig_dev = s.device
        arr = np.ascontiguousarray(s.detach().to("cpu", dtype=torch.float32).numpy(), dtype=np.float32)
    else:
        arr = np.ascontiguousarray(s, dtype=np.float32)

    flat = arr.reshape(-1)
    if flat.size % 128 != 0:
        raise ValueError(f"deinterleave_f32_scales: element count {flat.size} (shape={arr.shape}) must be a multiple of 128")
    chunks = flat.reshape(-1, 2, 64)
    out = np.empty((chunks.shape[0], 128), dtype=np.float32)
    out[:, 0::2] = chunks[:, 0, :]
    out[:, 1::2] = chunks[:, 1, :]
    out = np.ascontiguousarray(out.reshape(arr.shape), dtype=np.float32)
    if is_torch:
        return torch.from_numpy(out).to(orig_dev)
    return out


def _as_raw_bytes_view(tensor: torch.Tensor | np.ndarray, dtype: str | None) -> tuple[memoryview, str, list[int]]:
    """Return `(byte_memoryview, canonical_dtype_str, shape)` with zero extra copy whenever already contiguous on CPU."""
    if isinstance(tensor, torch.Tensor):
        t = tensor.detach()
        if t.device.type != "cpu":
            t = t.to("cpu")
        if not t.is_contiguous():
            t = t.contiguous()
        dt = dtype or TORCH_TO_EP4W_DTYPE.get(t.dtype)
        if dt is None:
            raise TypeError(f"Unsupported torch dtype for .ep4w: {t.dtype}")
        itemsize, _, expected_tdt = DTYPE_INFO[dt]
        if t.dtype != expected_tdt:
            raise TypeError(f"Tensor dtype {t.dtype} does not match requested .ep4w dtype {dt!r} ({expected_tdt})")
        shape = [int(d) for d in t.shape]
        if t.numel() == 0:
            return memoryview(b""), dt, shape
        # View as raw bytes via numpy without copying (works for bf16 & float8_e4m3fn too!)
        if t.dtype == torch.bfloat16:
            arr = t.view(torch.int16).numpy()
        elif t.dtype == torch.float8_e4m3fn:
            arr = t.view(torch.uint8).numpy()
        else:
            arr = t.numpy()
        mv = memoryview(arr).cast("B")
        expected_nbytes = int(t.numel()) * itemsize
        assert len(mv) == expected_nbytes, (len(mv), expected_nbytes)
        return mv, dt, shape

    if isinstance(tensor, np.ndarray):
        arr = np.ascontiguousarray(tensor)
        if dtype is None:
            dt = NP_TO_EP4W_DTYPE.get(arr.dtype)
            if dt is None:
                raise TypeError(f"Unsupported numpy dtype for .ep4w without explicit dtype=: {arr.dtype}")
        else:
            dt = dtype
            itemsize, np_st, _ = DTYPE_INFO[dt]
            if arr.dtype != np.dtype(np_st) and arr.itemsize != itemsize:
                raise TypeError(f"Array dtype {arr.dtype} incompatible with .ep4w dtype {dt!r}")
        shape = [int(d) for d in arr.shape]
        mv = memoryview(arr).cast("B")
        return mv, dt, shape

    raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(tensor)}")


class EP4PackWriter:
    """Streaming, 4096-byte aligned `.ep4w` binary weight pack writer.

    Writes tensor payloads sequentially starting at `data_offset` (zero-copy `memoryview` writes),
    then seeks back to offset 0 at `finalize()` to emit the 64-byte header + JSON manifest.
    """

    def __init__(
        self,
        path: str | Path,
        rank: int,
        world_size: int = 4,
        metadata: dict[str, Any] | None = None,
        data_offset: int = DEFAULT_DATA_OFFSET,
    ):
        if data_offset < ALIGN or (data_offset % ALIGN) != 0:
            raise ValueError(f"data_offset must be a positive multiple of {ALIGN}, got {data_offset}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.data_offset = int(data_offset)
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._entries: list[dict[str, Any]] = []
        self._seen: set[str] = set()
        self._rel_offset: int = 0
        self._finalized: bool = False

        self._fh = open(self.path, "wb")
        # Leave header + manifest region zeroed; magic is only written upon clean finalize().
        self._fh.seek(self.data_offset)

    def __enter__(self) -> "EP4PackWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._finalized:
            self._fh.close()

    @property
    def data_bytes_written(self) -> int:
        return self._rel_offset

    @property
    def num_tensors(self) -> int:
        return len(self._entries)

    def _write_pad(self, n: int) -> None:
        while n > 0:
            chunk = min(n, ALIGN)
            self._fh.write(_ZERO_PAGE[:chunk])
            n -= chunk

    def write_tensor(
        self,
        name: str,
        tensor: torch.Tensor | np.ndarray,
        dtype: str | None = None,
    ) -> dict[str, Any]:
        """Append one 4096-byte aligned tensor payload and record its manifest entry."""
        if self._finalized:
            raise RuntimeError("EP4PackWriter already finalized")
        if name in self._seen:
            raise ValueError(f"Duplicate tensor name in .ep4w pack: {name!r}")

        mv, dt, shape = _as_raw_bytes_view(tensor, dtype)
        nbytes = len(mv)
        pad = (-self._rel_offset) % ALIGN
        if pad:
            self._write_pad(pad)
            self._rel_offset += pad

        offset = self._rel_offset
        if nbytes:
            self._fh.write(mv)
            self._rel_offset += nbytes

        entry = {
            "name": name,
            "dtype": dt,
            "shape": shape,
            "offset": offset,
            "nbytes": nbytes,
        }
        self._entries.append(entry)
        self._seen.add(name)
        return entry

    def finalize(self, extra_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Pad payload section to 4096 bytes, write JSON manifest at offset 64, and write header."""
        if self._finalized:
            raise RuntimeError("EP4PackWriter already finalized")

        tail_pad = (-self._rel_offset) % ALIGN
        if tail_pad:
            self._write_pad(tail_pad)
            self._rel_offset += tail_pad
        data_nbytes = self._rel_offset

        meta = dict(self.metadata)
        if extra_metadata:
            meta.update(extra_metadata)

        manifest: dict[str, Any] = {
            "format": FORMAT_NAME,
            "version": VERSION,
            "rank": self.rank,
            "world_size": self.world_size,
            "align": ALIGN,
            "offset_base": "data_offset",
            "data_offset": self.data_offset,
            "data_nbytes": data_nbytes,
        }
        for k, v in meta.items():
            if k not in ("format", "version", "rank", "world_size", "align", "offset_base", "data_offset", "data_nbytes", "tensors"):
                manifest[k] = v
        manifest["tensors"] = self._entries

        manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        manifest_len = len(manifest_bytes)
        if MANIFEST_OFFSET + manifest_len > self.data_offset:
            raise ValueError(
                f"JSON manifest ({manifest_len} B) exceeds reserved data_offset={self.data_offset} B "
                f"(increase data_offset to >= {align_up(MANIFEST_OFFSET + manifest_len)})"
            )

        header = struct.pack(
            HEADER_FMT,
            MAGIC,
            MANIFEST_OFFSET,
            manifest_len,
            self.data_offset,
            data_nbytes,
            VERSION,
            0,  # flags
            self.rank,
            self.world_size,
            0,  # reserved
        )
        self._fh.seek(0)
        self._fh.write(header)
        self._fh.write(manifest_bytes)
        rem_pad = self.data_offset - (MANIFEST_OFFSET + manifest_len)
        if rem_pad:
            self._write_pad(rem_pad)
        self._fh.flush()
        self._fh.close()
        self._finalized = True

        return {
            "path": str(self.path),
            "rank": self.rank,
            "world_size": self.world_size,
            "num_tensors": len(self._entries),
            "manifest_len": manifest_len,
            "data_offset": self.data_offset,
            "data_nbytes": data_nbytes,
            "total_file_bytes": self.data_offset + data_nbytes,
        }


class EP4PackReader:
    """Zero-copy read-only `mmap` reader for `.ep4w` pre-packed binary weight files."""

    def __init__(self, path: str | Path, sequential_hint: bool = True):
        self.path = Path(path)
        self._file_size = self.path.stat().st_size
        if self._file_size < HEADER_SIZE:
            raise ValueError(f"{self.path}: file too small ({self._file_size} B < {HEADER_SIZE} B)")

        self._fd = os.open(str(self.path), os.O_RDONLY)
        try:
            raw_hdr = os.pread(self._fd, HEADER_SIZE, 0)
            if len(raw_hdr) != HEADER_SIZE:
                raise ValueError(f"{self.path}: short header read")
            (
                magic,
                manifest_offset,
                manifest_len,
                data_offset,
                data_nbytes,
                version,
                flags,
                rank,
                world_size,
                reserved,
            ) = struct.unpack(HEADER_FMT, raw_hdr)

            if magic != MAGIC:
                raise ValueError(f"{self.path}: invalid magic {magic!r} (expected {MAGIC!r})")
            if version != VERSION:
                raise ValueError(f"{self.path}: unsupported version {version} (expected {VERSION})")
            if manifest_offset != MANIFEST_OFFSET:
                raise ValueError(f"{self.path}: unexpected manifest_offset={manifest_offset} (expected {MANIFEST_OFFSET})")
            if data_offset < ALIGN or (data_offset % ALIGN) != 0:
                raise ValueError(f"{self.path}: unaligned data_offset={data_offset}")
            if manifest_offset + manifest_len > data_offset:
                raise ValueError(f"{self.path}: manifest [{manifest_offset}, {manifest_offset + manifest_len}) overlaps data_offset={data_offset}")
            if data_offset + data_nbytes > self._file_size:
                raise ValueError(f"{self.path}: truncated data section ({data_offset + data_nbytes} > {self._file_size})")

            raw_manifest = self._pread_exact(manifest_len, manifest_offset)
            manifest = json.loads(raw_manifest.decode("utf-8"))
            if manifest.get("format") != FORMAT_NAME:
                raise ValueError(f"{self.path}: unsupported format {manifest.get('format')!r}")

            self.header = {
                "magic": magic.decode("ascii"),
                "manifest_offset": manifest_offset,
                "manifest_len": manifest_len,
                "data_offset": data_offset,
                "data_nbytes": data_nbytes,
                "version": version,
                "flags": flags,
                "rank": rank,
                "world_size": world_size,
                "reserved": reserved,
            }
            self.rank: int = int(rank)
            self.world_size: int = int(world_size)
            self.data_offset: int = int(data_offset)
            self.data_nbytes: int = int(data_nbytes)

            tensors = manifest.get("tensors", [])
            if not isinstance(tensors, list):
                raise ValueError(f"{self.path}: manifest 'tensors' must be a list")

            self.tensor_list: list[dict[str, Any]] = tensors
            self.entries: dict[str, dict[str, Any]] = {}
            for e in tensors:
                name = e["name"]
                dt = e["dtype"]
                if dt not in DTYPE_INFO:
                    raise ValueError(f"{self.path}: unknown dtype {dt!r} for {name!r}")
                itemsize = DTYPE_INFO[dt][0]
                shape = e["shape"]
                offset = int(e["offset"])
                nbytes = int(e["nbytes"])
                elems = 1
                for dim in shape:
                    elems *= int(dim)
                if elems * itemsize != nbytes:
                    raise ValueError(f"{self.path}: nbytes mismatch for {name!r}: {nbytes} != {elems}*{itemsize}")
                if (offset % ALIGN) != 0:
                    raise ValueError(f"{self.path}: unaligned tensor {name!r} offset={offset}")
                if offset + nbytes > self.data_nbytes:
                    raise ValueError(f"{self.path}: tensor {name!r} out of bounds ({offset}+{nbytes} > {self.data_nbytes})")
                self.entries[name] = e

            self.meta: dict[str, Any] = {k: v for k, v in manifest.items() if k != "tensors"}

            if sequential_hint and hasattr(os, "posix_fadvise") and self.data_nbytes > 0:
                try:
                    os.posix_fadvise(self._fd, self.data_offset, self.data_nbytes, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass

            if self.data_nbytes > 0:
                self._mm: np.memmap | None = np.memmap(
                    self.path,
                    dtype=np.uint8,
                    mode="r",
                    offset=self.data_offset,
                    shape=(self.data_nbytes,),
                )
                if sequential_hint and hasattr(self._mm, "_mmap") and hasattr(self._mm._mmap, "madvise"):
                    try:
                        self._mm._mmap.madvise(mmap.MADV_SEQUENTIAL)
                    except OSError:
                        pass
            else:
                self._mm = None
        except Exception:
            os.close(self._fd)
            self._fd = -1
            raise

    def _pread_exact(self, n: int, off: int) -> bytes:
        chunks = []
        rem = n
        pos = off
        while rem > 0:
            b = os.pread(self._fd, rem, pos)
            if not b:
                raise EOFError(f"{self.path}: unexpected EOF at {pos}")
            chunks.append(b)
            rem -= len(b)
            pos += len(b)
        return b"".join(chunks)

    def __enter__(self) -> "EP4PackReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm._mmap.close()
            except Exception:
                pass
            self._mm = None
        if getattr(self, "_fd", -1) >= 0:
            os.close(self._fd)
            self._fd = -1

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, name: str) -> bool:
        return name in self.entries

    def has(self, name: str) -> bool:
        return name in self.entries

    def names(self) -> list[str]:
        return [e["name"] for e in self.tensor_list]

    def entry(self, name: str) -> dict[str, Any]:
        return self.entries[name]

    def file_offset(self, name: str) -> int:
        return self.data_offset + int(self.entries[name]["offset"])

    def _raw_u8_view(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        if self._mm is None and self.entries[name]["nbytes"] > 0:
            raise RuntimeError("EP4PackReader is closed")
        e = self.entries[name]
        off = int(e["offset"])
        nb = int(e["nbytes"])
        if nb == 0:
            return np.empty(0, dtype=np.uint8), e
        return self._mm[off : off + nb], e

    def numpy(self, name: str) -> np.ndarray:
        """Return a zero-copy read-only NumPy view of tensor `name` (in its raw storage dtype)."""
        raw, e = self._raw_u8_view(name)
        _, np_dt, _ = DTYPE_INFO[e["dtype"]]
        return raw.view(np_dt).reshape(e["shape"])

    def tensor(self, name: str, clone: bool = False) -> torch.Tensor:
        """Return a zero-copy PyTorch CPU tensor view (or an owned copy if `clone=True`)."""
        raw, e = self._raw_u8_view(name)
        dt = e["dtype"]
        shape = tuple(e["shape"])
        _, _, torch_dt = DTYPE_INFO[dt]
        if e["nbytes"] == 0:
            return torch.empty(shape, dtype=torch_dt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if dt == "u8":
                t = torch.from_numpy(raw).reshape(shape)
            elif dt == "f8_e4m3":
                t = torch.from_numpy(raw).view(torch.float8_e4m3fn).reshape(shape)
            elif dt == "bf16":
                t = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).reshape(shape)
            elif dt == "f16":
                t = torch.from_numpy(raw.view(np.float16)).reshape(shape)
            elif dt == "f32":
                t = torch.from_numpy(raw.view(np.float32)).reshape(shape)
            elif dt == "i32":
                t = torch.from_numpy(raw.view(np.int32)).reshape(shape)
            elif dt == "i64":
                t = torch.from_numpy(raw.view(np.int64)).reshape(shape)
            else:
                raise ValueError(f"Unsupported dtype {dt!r}")
        return t.clone() if clone else t

    def to_device(
        self,
        name: str,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        """Load tensor `name` onto `device` (returns owned contiguous CPU clone if `device=='cpu'`)."""
        dev = torch.device(device)
        t = self.tensor(name, clone=False)
        if dev.type == "cpu":
            out = t.to(dtype) if (dtype is not None and t.dtype != dtype) else t.clone()
            return out.contiguous()
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t.to(dev, non_blocking=non_blocking).contiguous()

    def read_fp8_weight(
        self,
        prefix_key: str,
        device: torch.device | str,
        tp_shard: bool = False,
        include_interleaved: bool = False,
        tp_shard_cls: type | None = None,
    ):
        """Load `{prefix_key}.{w, s[, s_interleaved]}` as a `dense_fp8.FP8Weight` (or `TPShard`)."""
        from packer import dense_fp8 as DF

        w = self.to_device(prefix_key + ".w", device)
        s = self.to_device(prefix_key + ".s", device)
        stats: dict[str, Any] = {}
        if include_interleaved and self.has(prefix_key + ".s_interleaved"):
            stats["s_interleaved"] = self.to_device(prefix_key + ".s_interleaved", device)
        cls = tp_shard_cls if (tp_shard and tp_shard_cls is not None) else (
            type("TPShard", (DF.FP8Weight,), {"tp_shard": True}) if tp_shard else DF.FP8Weight
        )
        return cls(w, s, stats)

    def read_fast_resident(
        self,
        prefix: str,
        device: torch.device | str,
        start: int = 0,
    ):
        """Load `{prefix}.{pk13, st13, rs13, pk2, st2, rs2}` directly into `FastResident`."""
        from experts_fp4.fast.routed_sram import FastResident

        pk13 = self.to_device(prefix + ".pk13", device)
        st13 = self.to_device(prefix + ".st13", device)
        rs13 = self.to_device(prefix + ".rs13", device)
        pk2 = self.to_device(prefix + ".pk2", device)
        st2 = self.to_device(prefix + ".st2", device)
        rs2 = self.to_device(prefix + ".rs2", device)
        return FastResident(pk13, st13, rs13, pk2, st2, rs2, start=int(start))


def _free_linear_bf16(lin) -> None:
    if lin is not None and hasattr(lin, "weight") and lin.weight is not None:
        lin.weight.data = torch.empty(0, dtype=lin.weight.dtype, device=lin.weight.device)


def _fp8_rows(DF, fw, lo: int, hi: int):
    return DF.FP8Weight(fw.w[lo:hi].contiguous(), fw.s[lo:hi].contiguous(), {})


def _copy_param_from_pack(reader: EP4PackReader, name: str, param: torch.nn.Parameter, dev: torch.device) -> int:
    t = reader.to_device(name, dev, dtype=param.dtype)
    if tuple(t.shape) != tuple(param.shape):
        param.data = t.contiguous()
    else:
        param.data.copy_(t)
    return int(param.numel()) * int(param.element_size())


def _attach_engram_from_manifest(
    model,
    meta: dict[str, Any],
    engram_l1_shm_json: str = "",
) -> dict[str, str]:
    """Attach HostEngramEmbedding memmaps using manifest `engram_tables` (zero safetensors header reads!)."""
    import model as M

    tables = meta.get("engram_tables") or {}
    attached: dict[str, str] = {}
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, M.HostEngramEmbedding):
            continue
        # Prefer coordinator-staged /dev/shm L1 table when valid
        if mod_name == "layers.1.engram.embed" and engram_l1_shm_json and os.path.isfile(engram_l1_shm_json):
            try:
                shm_meta = json.loads(Path(engram_l1_shm_json).read_text())
                tbl_path = engram_l1_shm_json[:-5] if engram_l1_shm_json.endswith(".json") else engram_l1_shm_json
                rows = int(shm_meta.get("rows", 0))
                w_off = int(shm_meta.get("weight_offset", 0))
                s_off = int(shm_meta.get("scale_offset", 0))
                size = int(shm_meta.get("size", 0))
                if os.path.isfile(tbl_path) and rows == mod.num_embeddings and s_off > w_off:
                    dim = (s_off - w_off) // rows
                    n_sc = (size - s_off) // rows
                    if dim == mod.dim and n_sc == mod.dim // mod.block_size:
                        w_mm = np.memmap(tbl_path, dtype=np.uint8, mode="r", offset=w_off, shape=(rows, dim))
                        s_mm = np.memmap(tbl_path, dtype=np.uint8, mode="r", offset=s_off, shape=(rows, n_sc))
                        mod.attach(w_mm, s_mm)
                        attached[mod_name] = f"shm:{tbl_path}"
                        continue
            except Exception:
                pass

        info = tables.get(mod_name)
        if not info:
            continue
        fpath = info["file"]
        if not os.path.isfile(fpath):
            continue
        w_mm = np.memmap(
            fpath,
            dtype=np.uint8,
            mode="r",
            offset=int(info["weight_offset"]),
            shape=tuple(int(x) for x in info["weight_shape"]),
        )
        s_mm = np.memmap(
            fpath,
            dtype=np.uint8,
            mode="r",
            offset=int(info["scale_offset"]),
            shape=tuple(int(x) for x in info["scale_shape"]),
        )
        mod.attach(w_mm, s_mm)
        attached[mod_name] = f"mmap:{fpath}"
    return attached


def load_model_from_ep4w(
    model,
    pack_path: str | Path,
    device: torch.device | str | None = None,
    load_hot_experts: bool = True,
    hot_max_rows: int = 48,
    load_draft_32k: bool = True,
    markov_bf16: bool = True,
    attach_engram: bool = True,
    engram_l1_shm_json: str = "",
    load_interleaved_scales: bool = False,
    sync=None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Populate `model` directly from a pre-packed `.ep4w` file without reading any safetensors.

    Populates:
      1. Global weights (`embed`, `norm`, TP4-sharded BF16 `head`),
      2. All backbone (`L0..N-1`) & MTP (`0..M-1`) non-FP8 dense weights,
      3. Pre-folded TP4-sharded `dense_fp8` projections (`blk._fd["f8"]` + `Linear._f8` / `_f8g`),
         freeing unused BF16 Linear placeholders so load peak == steady resident HBM,
      4. Pre-sanitized EP4 `FastResident` FP4 routed experts on all backbone + MTP layers,
      5. Pre-sliced Top-R Hot-Expert TP4 banks (`_ep4_hot_fp4`, `_ep4_hot_map`),
      6. Pre-sliced `draft_head_32k` + `draft_markov_32k` on `model.mtp[-1]`,
      7. Host Engram L1/L14 memmaps directly from manifest metadata.
    """
    from packer import dense_fp8 as DF
    import fast_decode as FD
    import model as M

    t_start = time.perf_counter()
    dev = torch.device(device if device is not None else model.device)
    TPShard = type("TPShard", (DF.FP8Weight,), {"tp_shard": True})

    dense_params = 0
    dense_bytes = 0
    fp8_count = 0
    fp8_bytes = 0
    fp4_bytes = 0
    fp4_layers = 0
    hot_bytes = 0
    hot_layers = 0
    draft_bytes = 0

    with EP4PackReader(pack_path, sequential_hint=True) as reader:
        tp_size = int(reader.meta.get("tp_size", reader.world_size))
        use_tp = tp_size > 1

        # 0. Pre-shrink MoE FP8 banks so lazy HPU allocations never materialize them
        for _, mod in model.named_modules():
            if isinstance(mod, M.MoE):
                mod._buffers["w13_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=dev)
                mod._buffers["w2_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=dev)

        # 1. Global weights (embed, norm, TP4-sharded LM head)
        for gname, mod_attr in (("embed.weight", ("embed", "weight")), ("norm.weight", ("norm", "weight"))):
            if reader.has(gname):
                sub = getattr(model, mod_attr[0], None)
                if sub is not None and hasattr(sub, mod_attr[1]):
                    dense_bytes += _copy_param_from_pack(reader, gname, getattr(sub, mod_attr[1]), dev)
                    dense_params += 1
        if reader.has("head.weight") and hasattr(model, "head"):
            hw = reader.to_device("head.weight", dev, dtype=torch.bfloat16)
            model.head.weight = torch.nn.Parameter(hw, requires_grad=False)
            model._ep4_head_V = int(reader.meta.get("vocab_size", hw.size(0) * tp_size))
            model._ep4_head_Vr = int(hw.size(0))
            dense_bytes += int(hw.numel()) * int(hw.element_size())
            dense_params += 1

        # 2. Backbone layers: non-FP8 params + pre-folded TP4-sharded FP8 dense projections
        for li, blk in enumerate(model.layers):
            p = f"layers.{li}"
            a = blk.attn
            ind = getattr(a, "indexer", None)
            cmp = getattr(a, "compressor", None)
            se = getattr(blk.ffn, "shared_experts", None)
            eng = getattr(blk, "engram", None)

            # Copy all non-FP8 parameters for this block
            block_param_names = [
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn.q_norm.weight",
                "attn.kv_norm.weight",
                "attn.attn_sink",
                "ffn.gate.weight",
                "ffn.gate.bias",
                "hc_attn_base",
                "hc_attn_fn",
                "hc_attn_scale",
                "hc_ffn_base",
                "hc_ffn_fn",
                "hc_ffn_scale",
                "attn.compressor.norm.weight",
                "attn.compressor.wkv.weight",
                "attn.compressor.wgate.weight",
                "attn.indexer.weights_proj.weight",
                "attn.indexer.wk.weight",
                "attn.indexer.k_norm.weight",
                "engram.q_weight",
                "engram.k_weight",
            ]
            params_dict = dict(blk.named_parameters())
            for rel in block_param_names:
                full = f"{p}.{rel}"
                if rel in params_dict and reader.has(full):
                    dense_bytes += _copy_param_from_pack(reader, full, params_dict[rel], dev)
                    dense_params += 1

            # Load pre-folded TP4-sharded FP8 dense weights
            f8: dict[str, Any] = {}
            for key, is_tp_shard in (
                ("qa_kv", False),
                ("qb", False),
                ("wo_a", False),
                ("wo_b", use_tp),
                ("w13", False),
                ("w2", use_tp),
                ("engram_wkv", False),
            ):
                fkey = f"{p}.f8.{key}"
                if not reader.has(fkey + ".w"):
                    continue
                fw = reader.read_fp8_weight(
                    fkey,
                    dev,
                    tp_shard=is_tp_shard,
                    include_interleaved=load_interleaved_scales,
                    tp_shard_cls=TPShard,
                )
                f8[key] = fw
                fp8_count += 1
                fp8_bytes += fw.w.numel() * fw.w.element_size() + fw.s.numel() * fw.s.element_size()

            # Update sharded attention geometry idempotently from loaded tensors
            if "wo_a" in f8:
                a.n_groups = int(f8["wo_a"].w.size(0))
            if hasattr(a, "attn_sink") and a.attn_sink.numel() > 0:
                a.n_heads = int(a.attn_sink.numel())

            # Populate blk._fd (matching fast_decode.prepare + dense_fp8_engine.prepare + SingleLayoutTP)
            d: dict[str, Any] = {"f8": f8, "w_qa_kv": None, "w_qb": None, "w13": None}
            ql = int(getattr(a, "q_lora_rank", 1280))
            d["ql"] = ql
            x16 = []
            if cmp is not None and cmp.compress_ratio == 1:
                x16.append(cmp.wkv)
            if ind is not None:
                x16.append(ind.weights_proj)
            d["w_x16"] = FD._fuse(x16) if x16 else None
            d["n_x16_cmp"] = int(cmp.wkv.weight.size(0)) if (cmp is not None and cmp.compress_ratio == 1) else 0
            if cmp is not None and cmp.compress_ratio > 1:
                d["cmp_w32"] = FD._fuse([cmp.wkv, cmp.wgate])
            d["hc_attn_fk"] = FD._ksplit(blk.hc_attn_fn.data, FD.HC_KSPLIT)
            d["hc_ffn_fk"] = FD._ksplit(blk.hc_ffn_fn.data, FD.HC_KSPLIT)
            d["gate_k"] = FD._ksplit(blk.ffn.gate.weight.data, FD.GATE_KSPLIT)

            if "qa_kv" in f8:
                a.wq_a._f8 = _fp8_rows(DF, f8["qa_kv"], 0, ql)
                a.wkv._f8 = _fp8_rows(DF, f8["qa_kv"], ql, f8["qa_kv"].w.size(0))
                _free_linear_bf16(a.wq_a)
                _free_linear_bf16(a.wkv)
            if "qb" in f8:
                nq_new = int(a.n_heads) * int(a.head_dim)
                a.wq_b._f8 = _fp8_rows(DF, f8["qb"], 0, nq_new)
                _free_linear_bf16(a.wq_b)
                if ind is not None and f8["qb"].w.size(0) > nq_new:
                    ind.wq_b._f8 = _fp8_rows(DF, f8["qb"], nq_new, f8["qb"].w.size(0))
                    _free_linear_bf16(ind.wq_b)
            if "wo_a" in f8:
                a.wo_a._f8g = f8["wo_a"]
                _free_linear_bf16(a.wo_a)
            if "wo_b" in f8:
                a.wo_b._f8 = f8["wo_b"]
                _free_linear_bf16(a.wo_b)
            if se is not None and "w13" in f8:
                Ir = int(f8["w13"].w.size(0)) // 2
                d["I"] = Ir
                se.w1._f8 = _fp8_rows(DF, f8["w13"], 0, Ir)
                se.w3._f8 = _fp8_rows(DF, f8["w13"], Ir, 2 * Ir)
                se.w2._f8 = f8["w2"]
                _free_linear_bf16(se.w1)
                _free_linear_bf16(se.w3)
                _free_linear_bf16(se.w2)
            if eng is not None and "engram_wkv" in f8:
                eng.wkv._f8 = f8["engram_wkv"]
                _free_linear_bf16(eng.wkv)

            blk._fd = d
            if sync is not None:
                sync()

        # 3. MTP layers: non-FP8 params + FP8 dense (attn unsharded, shared_experts TP4-sharded)
        for mi, blk in enumerate(getattr(model, "mtp", ())):
            p = f"mtp.{mi}"
            a = blk.attn
            se = getattr(blk.ffn, "shared_experts", None)

            mtp_param_names = [
                "attn_norm.weight",
                "ffn_norm.weight",
                "attn.q_norm.weight",
                "attn.kv_norm.weight",
                "attn.attn_sink",
                "ffn.gate.weight",
                "ffn.gate.bias",
                "hc_attn_base",
                "hc_attn_fn",
                "hc_attn_scale",
                "hc_ffn_base",
                "hc_ffn_fn",
                "hc_ffn_scale",
                "main_norm.weight",
                "main_proj.weight",
                "norm.weight",
                "confidence_head.proj.weight",
                "markov_head.embed.weight",
                "markov_head.head.weight",
            ]
            params_dict = dict(blk.named_parameters())
            for rel in mtp_param_names:
                full = f"{p}.{rel}"
                if rel in params_dict and reader.has(full):
                    if rel == "markov_head.head.weight" and markov_bf16:
                        mk_t = reader.to_device(full, dev, dtype=torch.bfloat16)
                        blk.markov_head.head.weight = torch.nn.Parameter(mk_t, requires_grad=False)
                        dense_bytes += int(mk_t.numel()) * int(mk_t.element_size())
                        dense_params += 1
                    else:
                        dense_bytes += _copy_param_from_pack(reader, full, params_dict[rel], dev)
                        dense_params += 1

            f8 = {}
            for key, is_tp_shard in (
                ("qa_kv", False),
                ("qb", False),
                ("wo_a", False),
                ("wo_b", False),
                ("w13", False),
                ("w2", use_tp),
            ):
                fkey = f"{p}.f8.{key}"
                if not reader.has(fkey + ".w"):
                    continue
                fw = reader.read_fp8_weight(
                    fkey,
                    dev,
                    tp_shard=is_tp_shard,
                    include_interleaved=load_interleaved_scales,
                    tp_shard_cls=TPShard,
                )
                f8[key] = fw
                fp8_count += 1
                fp8_bytes += fw.w.numel() * fw.w.element_size() + fw.s.numel() * fw.s.element_size()

            ql = int(getattr(a, "q_lora_rank", 1280))
            d = {
                "f8": f8,
                "ql": ql,
                "w_qa_kv": None,
                "w_qb": None,
                "w13": None,
                "hc_attn_fk": FD._ksplit(blk.hc_attn_fn.data, FD.HC_KSPLIT),
                "hc_ffn_fk": FD._ksplit(blk.hc_ffn_fn.data, FD.HC_KSPLIT),
                "gate_k": FD._ksplit(blk.ffn.gate.weight.data, FD.GATE_KSPLIT),
            }
            if "qa_kv" in f8:
                a.wq_a._f8 = _fp8_rows(DF, f8["qa_kv"], 0, ql)
                a.wkv._f8 = _fp8_rows(DF, f8["qa_kv"], ql, f8["qa_kv"].w.size(0))
                _free_linear_bf16(a.wq_a)
                _free_linear_bf16(a.wkv)
            if "qb" in f8:
                a.wq_b._f8 = _fp8_rows(DF, f8["qb"], 0, f8["qb"].w.size(0))
                _free_linear_bf16(a.wq_b)
            if "wo_a" in f8:
                a.wo_a._f8g = f8["wo_a"]
                _free_linear_bf16(a.wo_a)
            if "wo_b" in f8:
                a.wo_b._f8 = f8["wo_b"]
                _free_linear_bf16(a.wo_b)
            if se is not None and "w13" in f8:
                Ir = int(f8["w13"].w.size(0)) // 2
                d["I"] = Ir
                se.w1._f8 = _fp8_rows(DF, f8["w13"], 0, Ir)
                se.w3._f8 = _fp8_rows(DF, f8["w13"], Ir, 2 * Ir)
                se.w2._f8 = f8["w2"]
                _free_linear_bf16(se.w1)
                _free_linear_bf16(se.w3)
                _free_linear_bf16(se.w2)
            blk._fd = d
            if sync is not None:
                sync()

        # RoPE pswap matrix & readiness flags (matches fast_decode.prepare)
        rd = int(model.layers[0].attn.rope_head_dim)
        P = torch.zeros(rd, rd, dtype=torch.float32)
        idx = torch.arange(rd)
        P[idx, idx ^ 1] = 1.0
        model._fd_pswap = P.to(dev)
        model._fd_ready = True
        model._ep4_fd_prepared = True
        model._ep4_tp_sharded = use_tp

        # 3b. Pre-sliced draft_head_32k + draft_markov_32k (0 ms all_gather!)
        draft_loaded = False
        if load_draft_32k and getattr(model, "mtp", None) and reader.has("draft_head_32k.weight"):
            blk_last = model.mtp[-1]
            w_sub = reader.to_device("draft_head_32k.weight", dev, dtype=torch.bfloat16)
            ids_d = reader.to_device("draft_head_32k.vocab_ids", dev, dtype=torch.int64)
            blk_last._ep4_lean_head_w = w_sub
            blk_last._ep4_lean_head_u = w_sub.unsqueeze(0).contiguous()
            blk_last._ep4_lean_ids = ids_d
            draft_bytes += w_sub.numel() * w_sub.element_size() + ids_d.numel() * ids_d.element_size()
            if reader.has("draft_markov_32k.weight"):
                mk_w = reader.to_device("draft_markov_32k.weight", dev, dtype=torch.bfloat16)
                blk_last._ep4_lean_mk_w = mk_w
                blk_last._ep4_lean_mk_u = mk_w.unsqueeze(0).contiguous()
                draft_bytes += mk_w.numel() * mk_w.element_size()
            draft_loaded = True

        t_dense = time.perf_counter()

        # 4. Pre-sanitized EP4 FP4 routed experts on all backbone + MTP MoE modules
        for li, blk in enumerate(model.layers):
            ffn = getattr(blk, "ffn", None)
            prefix = f"layers.{li}.ffn.fp4"
            if ffn is not None and isinstance(ffn, M.MoE) and reader.has(prefix + ".pk13"):
                res = reader.read_fast_resident(prefix, dev, start=ffn.experts_start_idx)
                ffn.fp4 = res
                ffn._buffers["w13_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=dev)
                ffn._buffers["w2_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=dev)
                ffn._buffers["s13"] = res.rs13
                ffn._buffers["s2"] = res.rs2
                ffn._lists = None
                fp4_bytes += res.nbytes()
                fp4_layers += 1
                if sync is not None:
                    sync()

        for mi, blk in enumerate(getattr(model, "mtp", ())):
            ffn = getattr(blk, "ffn", None)
            prefix = f"mtp.{mi}.ffn.fp4"
            if ffn is not None and isinstance(ffn, M.MoE) and reader.has(prefix + ".pk13"):
                res = reader.read_fast_resident(prefix, dev, start=ffn.experts_start_idx)
                ffn.fp4 = res
                ffn._buffers["w13_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=dev)
                ffn._buffers["w2_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=dev)
                ffn._buffers["s13"] = res.rs13
                ffn._buffers["s2"] = res.rs2
                ffn._lists = None
                fp4_bytes += res.nbytes()
                fp4_layers += 1
                if sync is not None:
                    sync()

        t_fp4 = time.perf_counter()

        # 5. Pre-sliced Top-R Hot-Expert TP4 banks (0 ms comm / 0 ms slicing!)
        if load_hot_experts:
            for li, blk in enumerate(model.layers):
                ffn = getattr(blk, "ffn", None)
                hpre = f"layers.{li}.ffn.hot_fp4"
                if ffn is not None and reader.has(hpre + ".pk13"):
                    hfp4 = reader.read_fast_resident(hpre, dev, start=0)
                    hmap = reader.to_device(hpre + ".map", dev, dtype=torch.int32)
                    ffn._ep4_hot_fp4 = hfp4
                    ffn._ep4_hot_map = hmap
                    ffn._ep4_hot_max_rows = int(hot_max_rows)
                    hot_bytes += hfp4.nbytes() + hmap.numel() * hmap.element_size()
                    hot_layers += 1
                    if sync is not None:
                        sync()

        t_hot = time.perf_counter()

        # 6. Host Engram memmaps directly from manifest metadata
        engram_attached = (
            _attach_engram_from_manifest(model, reader.meta, engram_l1_shm_json=engram_l1_shm_json)
            if attach_engram
            else {}
        )

        if dev.type == "hpu":
            torch.hpu.synchronize()

        t_end = time.perf_counter()
        total_bytes = dense_bytes + fp8_bytes + fp4_bytes + hot_bytes + draft_bytes
        total_s = max(1e-6, t_end - t_start)
        stats = {
            "pack_path": str(pack_path),
            "rank": reader.rank,
            "world_size": reader.world_size,
            "dense_params": dense_params,
            "dense_gib": round(dense_bytes / 2**30, 3),
            "fp8_projections": fp8_count,
            "fp8_gib": round(fp8_bytes / 2**30, 3),
            "fp4_moe_layers": fp4_layers,
            "fp4_resident_gib": round(fp4_bytes / 2**30, 3),
            "hot_layers": hot_layers,
            "hot_gib": round(hot_bytes / 2**30, 3),
            "draft_32k_loaded": draft_loaded,
            "draft_32k_mib": round(draft_bytes / 2**20, 2),
            "engram_tables": engram_attached,
            "dense_s": round(t_dense - t_start, 3),
            "fp4_s": round(t_fp4 - t_dense, 3),
            "hot_s": round(t_hot - t_fp4, 3),
            "total_s": round(total_s, 3),
            "total_gib": round(total_bytes / 2**30, 3),
            "effective_gbps": round((total_bytes / 1e9) / total_s, 2),
        }
        if verbose:
            print(f"[ep4.direct_pack_loader] loaded r{reader.rank}: {stats}", flush=True)
        return stats
