#!/usr/bin/env python3
"""Device-side FP4 -> FP8 fold of the routed experts (DeepSeek-V4.1-Flash on Gaudi2).

Output is bit-identical to convert/fp4_to_fp8.load_rank_experts (fold_int, one power-of-two dequant scale per output
row, Gaudi2 range, stored values <= 192) but produced on the HPU:

  host:   pread the rank's packed FP4 bytes + ue8m0 scales of one layer straight into a 2 MiB-padded pinned buffer
          (reader threads, page cache after the first run), one whole-buffer H2D copy per layer;
  device: integer-only fold on int32 tensors (bitwise unpack of the nibbles, E2M1 code + group exponent -> E4M3FN
          sign / exponent field / mantissa), result stored as uint8 and *viewed* as float8_e4m3fn. No value ever goes
          through a native HPU fp8 cast (Gaudi2 reads E4M3FN codes >= 0x78 as inf/NaN and its float->fp8 cast
          saturates differently from OCP). Every group is checked on the device to lie inside the exact window
          (all nonzero elements normal, largest stored value <= 192); a violation raises FoldWindowError.

Fold arithmetic (identical to fold_int): for output row r with groups g of 32 K-elements, exponent e_g = code - 127,
magnitude codes c in 0..7 (E2M1 0, .5, 1, 1.5, 2, 3, 4, 6 = (1 + m/8) * 2^x with x = (c >> 1) - 1 for c >= 1 and
m = 4 for c in {3, 5, 7}), the row scale is S = 2^s with s = max_g(e_g + x(cmax_g)) - 7 (cmax_g = largest magnitude
code in the group; all-zero row: s = 0), so the row's largest element lands on 2^7 * {1, 1.5} <= 192. An element's
E4M3 exponent field is x(c) + e_g - s + 7 = (c >> 1) + G_g with G_g = e_g - s + 6, and its 7-bit magnitude byte is
    8 * field + m = 8 * G_g + 4 * c   (c >= 2)        8 * G_g   (c == 1)        0   (c == 0)
plus the sign bit (bit 3 of the nibble, so -0 is 0x80 exactly as the CPU fold writes it).
Exact window: every nonzero element needs field >= 1 (magnitude byte >= 8) and the top group field <= 14.

API
  fold_rank_experts_on_device(layer, rank, device, world=8)  -> dict like load_rank_experts (tensors on `device`)
  load_all_rank_experts_on_device(rank, device, world=8, layers=range(40), ...) -> list of those dicts, host reads
      overlapped with H2D copies and device folds (reader thread pool + pinned slot ring).
"""
from __future__ import annotations

import json
import os
import queue
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

CKPT = "/path/to/DeepSeek-V4.1-Flash"
H, I, E_GLOBAL, GROUP = 5120, 2304, 384, 32
N_LAYERS = 40
_PAD = 2 << 20          # pinned host buffers padded to 2 MiB multiples (fast H2D path, see notes)

# packed layout per expert (bytes)
_W13_ROWS, _W13_KB = 2 * I, H // 2            # 4608 x 2560
_W2_ROWS, _W2_KB = H, I // 2                  # 5120 x 1152
_S13_G, _S2_G = H // GROUP, I // GROUP        # 160, 72
_W13_B = _W13_ROWS * _W13_KB
_W2_B = _W2_ROWS * _W2_KB
_S13_B = _W13_ROWS * _S13_G
_S2_B = _W2_ROWS * _S2_G
_PER_EXPERT = _W13_B + _W2_B + _S13_B + _S2_B  # 18,800,640


class FoldWindowError(RuntimeError):
    """A group of the packed FP4 weights does not fit the exact FP8 window (fold would be lossy)."""


# ----------------------------------------------------------------------------------------------------------------
# safetensors index / headers
# ----------------------------------------------------------------------------------------------------------------
_index: dict | None = None
_headers: dict[str, tuple[int, dict]] = {}
_hdr_lock = threading.Lock()


def _weight_map() -> dict:
    global _index
    if _index is None:
        with open(os.path.join(CKPT, "model.safetensors.index.json")) as f:
            _index = json.load(f)["weight_map"]
    return _index


def _header(path: str) -> tuple[int, dict]:
    with _hdr_lock:
        if path not in _headers:
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            hdr.pop("__metadata__", None)
            _headers[path] = (8 + n, hdr)
        return _headers[path]


def _layout(prefix: str, e0: int, n: int) -> tuple[list[tuple[str, int, int, int]], int, dict]:
    """Read plan for experts prefix{e0..e0+n-1}: [(path, file_offset, nbytes, buffer_offset)], padded buffer size,
    region offsets. Buffer regions: w13 packed [n, 4608, 2560] (w1 rows then w3 rows per expert), w2 packed
    [n, 5120, 1152], s13 [n, 4608, 160], s2 [n, 5120, 72]."""
    reg = {"w13": 0}
    reg["w2"] = reg["w13"] + n * _W13_B
    reg["s13"] = reg["w2"] + n * _W2_B
    reg["s2"] = reg["s13"] + n * _S13_B
    total = reg["s2"] + n * _S2_B
    padded = (total + _PAD - 1) // _PAD * _PAD
    wm = _weight_map()
    plan = []
    for i in range(n):
        e = e0 + i
        dst = {
            ("w1", "weight"): reg["w13"] + i * _W13_B,
            ("w3", "weight"): reg["w13"] + i * _W13_B + I * _W13_KB,
            ("w2", "weight"): reg["w2"] + i * _W2_B,
            ("w1", "scale"): reg["s13"] + i * _S13_B,
            ("w3", "scale"): reg["s13"] + i * _S13_B + I * _S13_G,
            ("w2", "scale"): reg["s2"] + i * _S2_B,
        }
        want = {("w1", "weight"): (I, _W13_KB), ("w3", "weight"): (I, _W13_KB), ("w2", "weight"): (H, _W2_KB),
                ("w1", "scale"): (I, _S13_G), ("w3", "scale"): (I, _S13_G), ("w2", "scale"): (H, _S2_G)}
        for (w, kind), off in dst.items():
            name = f"{prefix}{e}.{w}.{kind}"
            path = os.path.join(CKPT, wm[name])
            base, hdr = _header(path)
            meta = hdr[name]
            assert meta["dtype"] == ("I8" if kind == "weight" else "F8_E8M0"), (name, meta["dtype"])
            assert tuple(meta["shape"]) == want[(w, kind)], (name, meta["shape"])
            a, b = meta["data_offsets"]
            plan.append((path, base + a, b - a, off))
    plan.sort(key=lambda t: (t[0], t[1]))          # file order: sequential-ish reads
    return plan, padded, reg


# ----------------------------------------------------------------------------------------------------------------
# host side: pinned buffers + parallel pread
# ----------------------------------------------------------------------------------------------------------------
class _FdCache:
    def __init__(self):
        self.fds: dict[str, int] = {}
        self.lock = threading.Lock()

    def get(self, path: str) -> int:
        with self.lock:
            fd = self.fds.get(path)
            if fd is None:
                fd = self.fds[path] = os.open(path, os.O_RDONLY)
            return fd

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


def _pread_into(fd: int, mv: memoryview, off: int):
    got = 0
    n = len(mv)
    while got < n:
        r = os.preadv(fd, [mv[got:]], off + got)
        if r <= 0:
            raise IOError(f"short read at {off + got}")
        got += r


def _alloc_host(nbytes: int, pin: bool) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin)


def _fill(buf: torch.Tensor, plan, pool: ThreadPoolExecutor, fds: _FdCache) -> float:
    """pread every tensor of `plan` into `buf` (host uint8) using `pool`; returns summed thread-seconds."""
    mv = memoryview(buf.numpy())

    def job(item):
        path, off, nb, dst = item
        t0 = time.perf_counter()
        _pread_into(fds.get(path), mv[dst:dst + nb], off)
        return time.perf_counter() - t0

    return sum(pool.map(job, plan))


# ----------------------------------------------------------------------------------------------------------------
# device fold (integer only)
# ----------------------------------------------------------------------------------------------------------------
def _fold_block(pk: torch.Tensor, sc: torch.Tensor):
    """pk uint8 [n, R, KB] packed E2M1 pairs, sc uint8 [n, R, G] ue8m0 (G = KB / 16), on the device ->
    (bytes uint8 [n, R, 2 KB] E4M3FN codes, s int32 [n, R] row exponents, bad int32 scalar = window violations)."""
    n, R, KB = pk.shape
    G = sc.shape[-1]
    u = pk.to(torch.int32).reshape(n, R, G, GROUP // 2)
    lo = u & 15
    hi = u >> 4
    clo = lo & 7
    chi = hi & 7
    cmax = torch.maximum(clo, chi).amax(dim=-1)                          # [n, R, G] largest magnitude code
    e = sc.to(torch.int32) - 127                                          # [n, R, G]
    gnz = cmax > 0
    top = torch.where(gnz, e + (cmax >> 1), torch.full_like(e, -100000))  # e_g + x(cmax) + 1
    M = top.amax(dim=-1)                                                  # [n, R]
    rowz = M < -50000
    s = torch.where(rowz, torch.zeros_like(M), M - 8)                     # s = max(e + x(cmax)) - 7
    Gg = e - s.unsqueeze(-1) + 6                                          # [n, R, G] field = (c >> 1) + Gg
    G8 = (Gg << 3).unsqueeze(-1)                                          # [n, R, G, 1]

    def enc(nib, c):
        mag = torch.where(c > 1, c << 2, torch.zeros_like(c)) + torch.where(c > 0, G8, torch.zeros_like(c))
        return ((nib & 8) << 4) + mag, mag

    blo, mlo = enc(lo, clo)
    bhi, mhi = enc(hi, chi)
    # window: nonzero element must be normal (magnitude byte >= 8); the top field of each nonzero group <= 14
    under = ((mlo < 8) & (clo > 0)).to(torch.int32).sum() + ((mhi < 8) & (chi > 0)).to(torch.int32).sum()
    over = (gnz & ((Gg + (cmax >> 1)) > 14)).to(torch.int32).sum()
    nanscale = (sc == 255).to(torch.int32).sum()
    srange = ((s + 127) < 1).to(torch.int32).sum() + ((s + 127) > 254).to(torch.int32).sum()
    bad = under + over + nanscale + srange
    out = torch.stack([blo, bhi], dim=-1).reshape(n, R, 2 * KB).to(torch.uint8)
    return out, s, bad


def _scale_from_exp(s: torch.Tensor) -> torch.Tensor:
    """int32 exponents -> float32 2^s by building the IEEE bits (no float math)."""
    return ((s + 127) << 23).view(torch.float32)


class _DeviceFolder:
    """Folds one layer-rank whose packed bytes sit in a host buffer laid out by _layout().

    Device memory: every launched lazy graph holds its intermediates (~0.3 GiB for a 3-expert w13 chunk) until it
    completes, and the host launches much faster than the device folds, so without a bound ~10 GiB per layer would be
    in flight. The folder therefore waits (by reading the chunk's window-violation count) until at most `depth` chunk
    pairs (w13 + w2 graphs) are outstanding; this also checks the window chunk by chunk and fails at the first bad one."""

    def __init__(self, device, n: int, chunk: int, depth: int = 2):
        self.device = device
        self.n = n
        self.chunk = chunk
        self.depth = depth
        self.pending: list[tuple[str, torch.Tensor]] = []
        self.throttle_s = 0.0
        self.idx = None
        self.htcore = None
        if str(device).startswith("hpu"):
            import habana_frameworks.torch.core as htcore
            self.htcore = htcore

    def mark(self):
        if self.htcore is not None:
            self.htcore.mark_step()

    def _retire(self, keep: int):
        while len(self.pending) > keep:
            tag, b = self.pending.pop(0)
            t0 = time.perf_counter()
            v = int(b.item())
            self.throttle_s += time.perf_counter() - t0
            if v:
                raise FoldWindowError(f"{tag}: {v} window violations (fold would be lossy)")

    def drain(self):
        self._retire(0)

    def fold(self, host_buf: torch.Tensor, reg: dict, tag: str = "") -> dict:
        n, dev = self.n, self.device
        dflat = host_buf.to(dev)                                         # whole padded buffer, one H2D copy
        p13 = dflat[reg["w13"]: reg["w13"] + n * _W13_B].view(n, _W13_ROWS, _W13_KB)
        p2 = dflat[reg["w2"]: reg["w2"] + n * _W2_B].view(n, _W2_ROWS, _W2_KB)
        q13 = dflat[reg["s13"]: reg["s13"] + n * _S13_B].view(n, _W13_ROWS, _S13_G)
        q2 = dflat[reg["s2"]: reg["s2"] + n * _S2_B].view(n, _W2_ROWS, _S2_G)
        if self.idx is None:                                             # chunk selectors (int32, made once)
            self.idx = [torch.arange(i, min(n, i + self.chunk), dtype=torch.int32).to(dev) for i in range(0, n, self.chunk)]
        # Chunks are picked with index_select on views at fixed offsets and the outputs are concatenated once, so
        # every chunk (and every layer) runs the same two recipes; slicing [i:j] would bake each chunk's storage
        # offset into its graph (one compile per chunk on the first layer, ~8 s for 16 chunks).
        parts = {k: [] for k in ("w13", "s13", "w2", "s2")}
        for k, idx in enumerate(self.idx):
            o, s, b1 = _fold_block(p13.index_select(0, idx), q13.index_select(0, idx))
            parts["w13"].append(o); parts["s13"].append(s)
            o, s, b2 = _fold_block(p2.index_select(0, idx), q2.index_select(0, idx))
            parts["w2"].append(o); parts["s2"].append(s)
            b = b1 + b2
            self.mark()
            i = k * self.chunk
            self.pending.append((f"{tag} experts [{i}, {min(n, i + self.chunk)}) of {n}", b))
            self._retire(self.depth)
        del dflat, p13, p2, q13, q2
        w13, s13, w2, s2 = (v[0] if len(v) == 1 else torch.cat(v, 0) for v in parts.values())
        del parts
        out = dict(w13=w13.view(torch.float8_e4m3fn), w13_scale=_scale_from_exp(s13),
                   w2=w2.view(torch.float8_e4m3fn), w2_scale=_scale_from_exp(s2))
        self.mark()
        return out


def _result(d: dict, layer, e0: int, n: int, timing: dict) -> dict:
    d.update(experts_min=e0, experts_max=e0 + n - 1, layer=layer, inexact_experts=[], timing=timing)
    return d


# ----------------------------------------------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------------------------------------------
def fold_rank_experts_on_device(layer: int, rank: int, device, world: int = 8, prefix: str | None = None,
                                threads: int = 16, chunk: int = 3, depth: int = 2, pin: bool = True,
                                n_global: int = E_GLOBAL) -> dict:
    """One layer's experts for `rank`, folded on `device`. Returns the load_rank_experts dict with tensors on the
    device: w13 [48, 4608, 5120] float8_e4m3fn (gate rows then up rows), w13_scale [48, 4608] f32, w2 [48, 5120, 2304]
    float8_e4m3fn, w2_scale [48, 5120] f32, experts_min/max, layer, inexact_experts=[] (a lossy group raises
    FoldWindowError instead), timing. Returns after the fold has completed on the device. `chunk` experts per lazy
    graph, at most `depth` chunk pairs in flight (bounds the transient device memory). `prefix` + `n_global` select
    another expert set with the same shapes, e.g. prefix="mtp.0.ffn.experts.", n_global=128 for a DSpark stage."""
    n = n_global // world
    e0 = rank * n
    pre = prefix if prefix is not None else f"layers.{layer}.ffn.experts."
    t0 = time.perf_counter()
    plan, padded, reg = _layout(pre, e0, n)
    buf = _alloc_host(padded, pin)
    t1 = time.perf_counter()
    fds = _FdCache()
    with ThreadPoolExecutor(threads) as pool:
        read_ts = _fill(buf, plan, pool, fds)
    fds.close()
    t2 = time.perf_counter()
    folder = _DeviceFolder(device, n, chunk, depth)
    out = folder.fold(buf, reg, tag=f"{pre} rank {rank}")
    t3 = time.perf_counter()
    folder.drain()                                                       # waits for the fold, raises if lossy
    t4 = time.perf_counter()
    return _result(out, layer, e0, n, dict(alloc_s=t1 - t0, read_s=t2 - t1, read_thread_s=read_ts,
                                           fold_launch_s=t3 - t2, fold_sync_s=t4 - t3, wall_s=t4 - t0))


def load_all_rank_experts_on_device(rank: int, device, world: int = 8, layers=None, threads: int = 16,
                                    slots: int = 3, chunk: int = 3, depth: int = 2, pin: bool = True,
                                    on_layer=None, verbose: bool = False) -> list[dict]:
    """All MoE layers (default 0..39) of `rank` folded on `device`, host reads overlapped with the device work:
    a reader thread fills a ring of `slots` 2 MiB-padded pinned buffers (each layer's 288 tensors pread in parallel by
    `threads` workers) while the calling thread copies a filled buffer to the device and queues its fold. Window
    violations are counted on the device per chunk of `chunk` experts and read back `depth` chunk pairs behind the
    host, which also bounds the queued device work and with it the transient device memory (inputs of at most two
    layers + `depth` chunk graphs); a violation raises FoldWindowError naming the layer and experts.
    `on_layer(layer, dict)` is called as each layer's fold is queued (e.g. to bind the tensors into the model).
    Returns one load_rank_experts-style dict per layer, tensors on `device`."""
    layers = list(range(N_LAYERS)) if layers is None else list(layers)
    n = E_GLOBAL // world
    e0 = rank * n
    t0 = time.perf_counter()
    plans = [_layout(f"layers.{L}.ffn.experts.", e0, n) for L in layers]
    padded = plans[0][1]
    assert all(p[1] == padded for p in plans)
    nslot = max(1, min(slots, len(layers)))
    bufs = [_alloc_host(padded, pin) for _ in range(nslot)]
    t_alloc = time.perf_counter() - t0
    free_q: queue.Queue = queue.Queue()
    for k in range(nslot):
        free_q.put(k)
    ready_q: queue.Queue = queue.Queue()
    fds = _FdCache()
    stats = dict(read_wall_s=0.0, read_thread_s=0.0, wait_s=0.0, throttle_s=0.0)

    def reader():
        try:
            with ThreadPoolExecutor(threads) as pool:
                for li, (plan, _, reg) in enumerate(plans):
                    k = free_q.get()
                    if k is None:
                        return
                    tr = time.perf_counter()
                    stats["read_thread_s"] += _fill(bufs[k], plan, pool, fds)
                    stats["read_wall_s"] += time.perf_counter() - tr
                    ready_q.put((li, k, reg))
        except BaseException as exc:                                    # surface reader errors in the main thread
            ready_q.put((None, None, exc))

    th = threading.Thread(target=reader, name="fold-reader", daemon=True)
    th.start()
    folder = _DeviceFolder(device, n, chunk, depth)
    results: list[dict | None] = [None] * len(layers)
    per_layer = []
    try:
        for _ in range(len(layers)):
            tw = time.perf_counter()
            li, k, reg = ready_q.get()
            if li is None:
                raise reg
            tq = time.perf_counter()
            stats["wait_s"] += tq - tw
            L = layers[li]
            out = folder.fold(bufs[k], reg, tag=f"rank {rank} layer {L}")  # H2D copy returns when the DMA is done
            free_q.put(k)
            results[li] = _result(out, L, e0, n, {})
            per_layer.append(dict(layer=L, wait_s=tq - tw, copy_fold_launch_s=time.perf_counter() - tq))
            if on_layer is not None:
                on_layer(L, results[li])
            if verbose:
                print(f"  layer {L}: wait {tq - tw:.3f}s copy+launch {time.perf_counter() - tq:.3f}s "
                      f"t={time.perf_counter() - t0:.1f}s", flush=True)
    finally:
        free_q.put(None)
        th.join()
        fds.close()
    t_q = time.perf_counter()
    folder.drain()
    t_end = time.perf_counter()
    stats["throttle_s"] = folder.throttle_s
    timing = dict(wall_s=t_end - t0, alloc_s=t_alloc, queue_s=t_q - t0, final_sync_s=t_end - t_q, slots=nslot,
                  threads=threads, chunk=chunk, depth=depth, bytes_read=len(layers) * n * _PER_EXPERT, per_layer=per_layer, **stats)
    for r in results:
        r["timing"] = timing
    return results
