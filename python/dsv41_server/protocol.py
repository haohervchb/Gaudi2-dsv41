# SPDX-License-Identifier: Apache-2.0
"""Compact Unix-socket JSONL wire protocol between the HTTP API server and the 4-GPU pod server."""
from __future__ import annotations

import base64
import json
import mmap
import os
import struct
import time
from array import array
from dataclasses import asdict, dataclass, field
from typing import Any

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

SOCKET_ENV = "DSV41_POD_SOCKET"
HEARTBEAT_ENV = "DSV41_HEARTBEAT_SHM"
MAX_LINE = 16 * 1024 * 1024  # 16 MiB (supports up to 1M-token prompts)

MAX_PROMPT_TOKENS = 1_048_576
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 0

FINISH_EOS = "eos"
FINISH_LENGTH = "length"
FINISH_STOP = "stop"
FINISH_CANCELLED = "cancelled"
FINISH_ENGINE_FAILURE = "engine_failure"

REJECT_NOT_READY = "not_ready"
REJECT_DRAINING = "draining"
REJECT_OVER_CAPACITY = "over_capacity"
REJECT_TOO_LONG = "too_long"
REJECT_INVALID = "invalid"

STATE_STARTING = "starting"
STATE_READY = "ready"
STATE_DRAINING = "draining"

PHASE_STARTING = "starting"
PHASE_IDLE = "idle"
PHASE_STEP = "step"
PHASE_STOPPED = "stopped"
PHASES = (PHASE_STARTING, PHASE_IDLE, PHASE_STEP, PHASE_STOPPED)
_PHASE_TO_INT = {p: i for i, p in enumerate(PHASES)}
_INT_TO_PHASE = {i: p for i, p in enumerate(PHASES)}


class ProtocolError(ValueError):
    """Raised on malformed wire frames."""


def pack_tokens(tokens: list[int] | array) -> str:
    arr = tokens if isinstance(tokens, array) and tokens.typecode == "I" else array("I", tokens)
    if arr.itemsize != 4:
        raw = struct.pack(f"<{len(arr)}I", *arr)
    else:
        raw = arr.tobytes()
    return base64.b64encode(raw).decode("ascii")


def unpack_tokens(b64: str) -> list[int]:
    if not b64:
        return []
    raw = base64.b64decode(b64)
    if len(raw) % 4 != 0:
        raise ProtocolError("tokens_u32 length is not a multiple of 4")
    arr = array("I")
    arr.frombytes(raw)
    return arr.tolist()


@dataclass
class Submit:
    id: str
    tokens: list[int] = field(default_factory=list)
    tokens_u32: str = ""
    max_tokens: int = 256
    stop_ids: list[int] = field(default_factory=list)
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = DEFAULT_TOP_K
    seed: int = 0
    priority: int = 0
    cache_scope: str | None = None
    images: list[dict[str, Any]] | None = None
    prefix_hints: list[int] = field(default_factory=list)

    def resolved_tokens(self) -> list[int]:
        if self.tokens_u32:
            return unpack_tokens(self.tokens_u32)
        return list(self.tokens)

    def validate(self) -> None:
        if not self.id:
            raise ProtocolError("empty request id")
        if self.max_tokens < 1:
            raise ProtocolError("max_tokens must be >= 1")
        if not (0.0 <= self.temperature <= 2.0):
            raise ProtocolError("temperature out of range")
        if not (0.0 < self.top_p <= 1.0):
            raise ProtocolError("top_p out of range")
        if self.top_k < 0:
            raise ProtocolError("top_k must be >= 0")


@dataclass
class Cancel:
    id: str
    save_prefix: bool = False


@dataclass
class Drain:
    deadline_s: float = 120.0


@dataclass
class Status:
    pass


@dataclass
class Accepted:
    id: str
    prompt_tokens: int = 0


@dataclass
class Rejected:
    id: str
    reason: str
    retry_after_s: float = 0.0
    detail: str = ""


@dataclass
class Tokens:
    id: str
    ids: list[int]
    first: bool = False
    cached_tokens: int = 0


@dataclass
class Finished:
    id: str
    reason: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    detail: str = ""


@dataclass
class State:
    state: str
    running: int = 0
    queued: int = 0
    free_blocks: int = 0
    compiles: int = 0
    detail: str = ""


_TYPE_TO_CLS: dict[str, type] = {
    "submit": Submit,
    "cancel": Cancel,
    "drain": Drain,
    "status": Status,
    "accepted": Accepted,
    "rejected": Rejected,
    "tokens": Tokens,
    "finished": Finished,
    "state": State,
}
_CLS_TO_TYPE: dict[type, str] = {v: k for k, v in _TYPE_TO_CLS.items()}


def encode(msg: Any) -> bytes:
    tag = _CLS_TO_TYPE.get(type(msg))
    if tag is None:
        raise ProtocolError(f"unsupported message type: {type(msg).__name__}")
    d = asdict(msg)
    d["type"] = tag
    if _orjson is not None:
        return _orjson.dumps(d) + b"\n"
    return (json.dumps(d, separators=(",", ":")) + "\n").encode("utf-8")


def decode(line: bytes | str) -> Any:
    try:
        obj = _orjson.loads(line) if _orjson is not None else json.loads(line)
    except Exception as exc:
        raise ProtocolError(f"invalid json frame: {exc}") from exc
    if not isinstance(obj, dict):
        raise ProtocolError("frame must be a JSON object")
    tag = obj.pop("type", None)
    cls = _TYPE_TO_CLS.get(tag)
    if cls is None:
        raise ProtocolError(f"unknown message type: {tag!r}")
    if cls is Submit and obj.get("tokens_u32") and not obj.get("tokens"):
        obj["tokens"] = unpack_tokens(obj["tokens_u32"])
    allowed = {f for f in cls.__dataclass_fields__}
    filtered = {k: v for k, v in obj.items() if k in allowed}
    try:
        return cls(**filtered)
    except TypeError as exc:
        raise ProtocolError(f"invalid fields for {tag}: {exc}") from exc


# Lightweight shared-memory rank heartbeat board (1 slot = 64 bytes per rank)
_SLOT_STRUCT = struct.Struct("<QQIIIQQ20x")
_SLOT_SIZE = _SLOT_STRUCT.size  # 64 bytes


@dataclass
class HeartbeatEntry:
    rank: int
    pid: int
    phase: str
    seq: int
    monotonic_s: float
    wall_s: float


def _shm_path(name: str) -> str:
    s = str(name)
    if s.startswith("/"):
        return s
    return os.path.join("/dev/shm", s)


class HeartbeatBoard:
    """Lock-free fixed-size shared-memory heartbeat board across pod ranks."""

    def __init__(self, name: str, world: int = 4, create: bool = False) -> None:
        self.name = str(name)
        self.path = _shm_path(name)
        self.world = max(1, int(world))
        self.size = self.world * _SLOT_SIZE
        flags = os.O_RDWR | (os.O_CREAT if create else 0)
        self._fd = os.open(self.path, flags, 0o600)
        if create:
            os.ftruncate(self._fd, self.size)
        self._mm = mmap.mmap(self._fd, self.size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

    def write(self, rank: int, seq: int, phase: str, pid: int | None = None) -> None:
        if not (0 <= rank < self.world):
            return
        off = rank * _SLOT_SIZE
        mono_ns = time.monotonic_ns()
        wall_ns = time.time_ns()
        phase_id = _PHASE_TO_INT.get(phase, 0)
        p = os.getpid() if pid is None else int(pid)
        data = _SLOT_STRUCT.pack(mono_ns, wall_ns, p, phase_id, int(seq) & 0xFFFFFFFF, int(seq), 0)
        self._mm[off : off + _SLOT_SIZE] = data

    def read(self, rank: int) -> HeartbeatEntry | None:
        if not (0 <= rank < self.world):
            return None
        off = rank * _SLOT_SIZE
        raw = self._mm[off : off + _SLOT_SIZE]
        mono_ns, wall_ns, pid, phase_id, _seq32, seq, _ = _SLOT_STRUCT.unpack(raw)
        if pid == 0:
            return None
        return HeartbeatEntry(
            rank=rank,
            pid=pid,
            phase=_INT_TO_PHASE.get(phase_id, PHASE_STARTING),
            seq=seq,
            monotonic_s=mono_ns * 1e-9,
            wall_s=wall_ns * 1e-9,
        )

    def read_all(self) -> list[HeartbeatEntry | None]:
        return [self.read(r) for r in range(self.world)]

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            os.close(self._fd)

    def unlink(self) -> None:
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
