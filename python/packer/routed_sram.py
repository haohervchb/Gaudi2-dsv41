"""FP4-resident routed MoE wrapper (fast VPU+LUT format, layers 0..39): ~29.66 GiB (31.85 GB) / card saved vs folded FP8 banks.

Supports BOTH execution modes on Gaudi2 without plugin symbol collisions or FP8 custom-op dtype rejection:
  - Lazy / K5 (`PT_HPU_LAZY_MODE=1`): loads `build/wrapper/fp4f_ops.so` (`libhabana_pytorch_plugin.so`), invokes `torch.ops.fp4f.expand`
    (`uint8`), issues `htcore.mark_step()`, then views as `torch.float8_e4m3fn` before slicing `[w[e] for e in range(E)]`.
  - Compiled / PT2 (`PT_HPU_LAZY_MODE=0`): loads `build/wrapper/fp4f_pt2_ops.so` (`libhabana_pytorch2_plugin.so`), invokes
    `torch.ops.custom_op.fp4f_expand` (`uint8`, static-registered with `Meta` FakeTensor kernel so `hpu_backend` clusters it into the
    surrounding recipe with 0 graph breaks), and views as `torch.float8_e4m3fn`.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from packer import fp4_layout as LY

FP8 = torch.float8_e4m3fn
GAUDI_FP8_MAX = 240.0
HERE = Path(__file__).resolve().parent
_OPS = {"lazy": False, "pt2": False}
_LUT_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_HOST: dict = {}
_RGEMV_MAX_ROWS: int = 0
_RGEMV_FUSED: bool = True
_RGEMV_ALLOW_CPU: bool = False
_RGEMV_OWNER: type | None = None


def _is_pt2() -> bool:
    return os.environ.get("PT_HPU_LAZY_MODE", "1") == "0"


def _lazy_mark() -> bool:
    """In Lazy mode (`PT_HPU_LAZY_MODE!=0`), emit `htcore.mark_step()` before `.view(FP8)` by default (`DSV41_FP4F_LAZY_MARK=0` disables)."""
    return not _is_pt2() and os.environ.get("DSV41_FP4F_LAZY_MARK", "1").strip() != "0"


def rgemv_max_rows(env: dict | os._Environ = os.environ) -> int:
    """Parse `DSV41_FP4F_RGEMV_MAX_ROWS` (default `0` = off; `> 0` dispatches `N <= max_rows` to `FastResident.routed_moe_fp4`)."""
    raw = str(env.get("DSV41_FP4F_RGEMV_MAX_ROWS", "0") or "0").strip()
    if raw.lower() in ("", "0", "off", "none", "false"):
        return 0
    val = int(raw)
    if val < 0:
        raise ValueError(f"DSV41_FP4F_RGEMV_MAX_ROWS={raw!r}: must be >= 0")
    return val


def rgemv_fused_enabled(env: dict | os._Environ = os.environ) -> bool:
    """Parse `DSV41_FP4F_RGEMV_FUSED` (default `1` = 5-kernel fused TPC chain; `0` = PyTorch glue fallback for A/B)."""
    raw = str(env.get("DSV41_FP4F_RGEMV_FUSED", "1") or "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def enable_rgemv_dispatch(
    max_rows: int | None = None,
    allow_cpu: bool = False,
    owner: type | None = None,
    fused: bool | None = None,
) -> int:
    """Enable elision of `FastResident.lists` HBM bank expansion when `N <= max_rows` and `_routed_fp8` dispatches to `routed_moe_fp4`."""
    global _RGEMV_MAX_ROWS, _RGEMV_FUSED, _RGEMV_ALLOW_CPU, _RGEMV_OWNER
    mr = rgemv_max_rows() if max_rows is None else int(max_rows)
    _RGEMV_MAX_ROWS = max(0, mr)
    _RGEMV_FUSED = rgemv_fused_enabled() if fused is None else bool(fused)
    _RGEMV_ALLOW_CPU = bool(allow_cpu)
    if owner is not None:
        _RGEMV_OWNER = owner
    return _RGEMV_MAX_ROWS


def disable_rgemv_dispatch() -> None:
    global _RGEMV_MAX_ROWS, _RGEMV_FUSED, _RGEMV_ALLOW_CPU, _RGEMV_OWNER
    _RGEMV_MAX_ROWS = 0
    _RGEMV_FUSED = True
    _RGEMV_ALLOW_CPU = False
    _RGEMV_OWNER = None


def _rgemv_hook_active() -> bool:
    if _RGEMV_OWNER is None:
        return True
    fn = getattr(_RGEMV_OWNER, "_routed_fp8", None)
    seen: set[int] = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        if getattr(fn, "_fp4_rgemv_on", False):
            return True
        nxt = getattr(fn, "__wrapped__", None) or getattr(fn, "_fp4_prev", None)
        if nxt is None and getattr(fn, "__defaults__", None):
            for d in fn.__defaults__:
                if callable(d):
                    nxt = d
                    break
        fn = nxt
    return False


def load_ops() -> None:
    """Load the mode-matched wrapper (`fp4f_pt2_ops.so` when `PT_HPU_LAZY_MODE=0`, else `fp4f_ops.so`)."""
    bdir = HERE / os.environ.get("FP4F_BUILD", "build") / "wrapper"
    if _is_pt2():
        if not _OPS["pt2"]:
            req = ("fp4f_expand", "fp4f_rgemv", "fp4f_route_plan", "fp4f_swiglu_quant", "fp4f_combine")
            if not all(hasattr(torch.ops.custom_op, k) for k in req):
                lib = os.environ.get("DSV41_FP4F_PT2_OPS") or str(bdir / "fp4f_pt2_ops.so")
                torch.ops.load_library(lib)
            _OPS["pt2"] = True
    else:
        if not _OPS["lazy"]:
            req = ("expand", "rgemv", "route_plan", "swiglu_quant", "combine")
            if not all(hasattr(torch.ops.fp4f, k) for k in req):
                lib = os.environ.get("DSV41_FP4F_OPS") or str(bdir / "fp4f_ops.so")
                torch.ops.load_library(lib)
            _OPS["lazy"] = True


def _plain_input(t: torch.Tensor, pt2: bool) -> torch.Tensor:
    if pt2 or torch.compiler.is_compiling():
        return t if t.is_contiguous() else t.contiguous()
    return t if (t.is_contiguous() and not t._is_view() and t.storage_offset() == 0) else t.clone()


def shared_lut(device: torch.device | str) -> torch.Tensor:
    """Return the shared 1 KiB `lut` (`int32 [256]`) cached once per device across all 40 layers."""
    dev = torch.device(device)
    key = (dev.type, dev.index)
    t = _LUT_CACHE.get(key)
    if t is None:
        arr = LY.lut().view(np.int32).copy()
        t = torch.from_numpy(arr).to(dev).contiguous()
        _LUT_CACHE[key] = t
    return t


def splits_for(rows: int, kb: int) -> int:
    """Match `pipeline.cpp`: `S = 3` when tail wave `(rows / 32) % 24` in `1..12` and `NV = kb / 128` divides by 3, else `1`."""
    assert rows % 32 == 0 and kb % 128 == 0
    nv = kb // 128
    rem = (rows // 32) % 24
    return 3 if (0 < rem <= 12 and nv % 3 == 0) else 1


def pack_stream_view(sc: torch.Tensor) -> torch.Tensor:
    """Convert `ue8m0` scales `uint8 [E, R, G]` -> contiguous `uint8 [E, R // 32, S, (NV // S) * 256]`."""
    E, R, G = sc.shape
    kb = G * (LY.GROUP // 2)
    S = splits_for(R, kb)
    nv = G // 8
    st_np = LY.make_stream(sc.detach().cpu().numpy())
    return torch.from_numpy(st_np).reshape(E, R // 32, S, (nv // S) * 256).to(sc.device).contiguous()


def expand_cpu_u8(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """CPU reference matching `custom_fp4f_expand_gaudi2` (`uint8 [E, R, 2 * KB]`); inactive experts zero-filled on CPU."""
    E, R, KB = packed.shape
    NV = KB // 128
    pk_np = packed.detach().cpu().numpy()
    st_np = stream.detach().cpu().numpy().reshape(E, R // 32, NV, 256)
    rs_np = rs.detach().cpu().numpy()
    on_np = active.detach().cpu().numpy()
    out = np.zeros((E, R, 2 * KB), dtype=np.uint8)
    for e in range(E):
        if on_np[e] != 0:
            sc_e = LY.unstream(st_np[e], R, NV * 8)
            out[e] = LY.reference(pk_np[e], sc_e, rs_np[e])
    return torch.from_numpy(out).to(packed.device)


def expand_cpu(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    return expand_cpu_u8(packed, stream, rs, active).view(FP8)


@torch.library.custom_op("fp4f_cpu::expand", mutates_args=())
def _expand_cpu_op(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    return expand_cpu_u8(packed, stream, rs, active)


@_expand_cpu_op.register_fake
def _expand_cpu_fake(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    return packed.new_empty((packed.size(0), packed.size(1), 2 * packed.size(2)), dtype=torch.uint8)


def expand_u8(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor,
              active: torch.Tensor, lut: torch.Tensor | None = None) -> torch.Tensor:
    """Dispatch `custom_fp4f_expand_gaudi2` returning `uint8 [E, R, 2 * KB]` on HPU/Meta, or exact reference on CPU."""
    if packed.device.type in ("hpu", "meta"):
        pt2 = _is_pt2()
        load_ops()
        lut_t = lut if lut is not None else (
            torch.empty(256, dtype=torch.int32, device="meta") if packed.device.type == "meta" else shared_lut(packed.device)
        )
        op = torch.ops.custom_op.fp4f_expand if pt2 else torch.ops.fp4f.expand
        return op(
            _plain_input(packed, pt2),
            _plain_input(stream, pt2),
            _plain_input(rs, pt2),
            _plain_input(active, pt2),
            _plain_input(lut_t, pt2),
        )
    if torch.compiler.is_compiling():
        return torch.ops.fp4f_cpu.expand(packed, stream, rs, active)
    return expand_cpu_u8(packed, stream, rs, active)


def expand_f8(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor,
              active: torch.Tensor, lut: torch.Tensor | None = None) -> torch.Tensor:
    """Expand via `uint8` custom op + Python `.view(torch.float8_e4m3fn)` (with Lazy `mark_step` boundary when needed)."""
    w = expand_u8(packed, stream, rs, active, lut)
    if packed.device.type == "hpu" and _lazy_mark():
        import habana_frameworks.torch.core as htcore
        htcore.mark_step()
    return w.view(FP8)


def rgemv_cpu(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor,
              x: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
    """CPU reference matching `custom_fp4f_rgemv_gaudi2` (`float32 [S_slots, R]`); expands only routed experts in `plan[:used]`."""
    E, R, KB = packed.shape
    NV = KB // 128
    S_slots = (plan.numel() - 1) // 2
    pl = plan.detach().cpu().numpy().astype(np.int64)
    used = int(np.clip(pl[0], 0, S_slots))
    out = torch.zeros(S_slots, R, dtype=torch.float32, device=packed.device)
    if used <= 0:
        return out
    x_f8 = x.view(FP8) if x.dtype == torch.uint8 else x
    x_f32 = x_f8.to(torch.float32)
    pk_np = packed.detach().cpu().numpy()
    st_np = stream.detach().cpu().numpy().reshape(E, R // 32, NV, 256)
    rs_np = rs.detach().cpu().numpy()
    w_cache: dict[int, torch.Tensor] = {}
    s = 0
    while s < used:
        e = int(pl[1 + s])
        s_end = s + 1
        while s_end < used and int(pl[1 + s_end]) == e:
            s_end += 1
        if 0 <= e < E:
            we = w_cache.get(e)
            if we is None:
                sc_e = LY.unstream(st_np[e], R, NV * 8)
                we_u8 = LY.reference(pk_np[e], sc_e, rs_np[e])
                we = torch.from_numpy(we_u8).view(FP8).to(device=packed.device, dtype=torch.float32)
                w_cache[e] = we
            for s_i in range(s, s_end):
                out[s_i] = x_f32[int(pl[1 + S_slots + s_i])] @ we.t()
        s = s_end
    return out


@torch.library.custom_op("fp4f_cpu::rgemv", mutates_args=())
def _rgemv_cpu_op(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor,
                  x: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
    return rgemv_cpu(packed, stream, rs, x, plan)


@_rgemv_cpu_op.register_fake
def _rgemv_cpu_fake(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor,
                    x: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
    return packed.new_empty(((plan.size(0) - 1) // 2, packed.size(1)), dtype=torch.float32)


def rgemv(packed: torch.Tensor, stream: torch.Tensor, rs: torch.Tensor,
          x: torch.Tensor, plan: torch.Tensor, lut: torch.Tensor | None = None) -> torch.Tensor:
    """Dispatch `custom_fp4f_rgemv_gaudi2` (`float32 [S_slots, R]`) on HPU/Meta, or Dynamo-clean CPU custom op / reference."""
    if packed.device.type in ("hpu", "meta"):
        pt2 = _is_pt2()
        load_ops()
        lut_t = lut if lut is not None else (
            torch.empty(256, dtype=torch.int32, device="meta") if packed.device.type == "meta" else shared_lut(packed.device)
        )
        op = torch.ops.custom_op.fp4f_rgemv if pt2 else torch.ops.fp4f.rgemv
        return op(
            _plain_input(packed, pt2),
            _plain_input(stream, pt2),
            _plain_input(rs, pt2),
            _plain_input(lut_t, pt2),
            _plain_input(x, pt2),
            _plain_input(plan, pt2),
        )
    if torch.compiler.is_compiling():
        return torch.ops.fp4f_cpu.rgemv(packed, stream, rs, x, plan)
    return rgemv_cpu(packed, stream, rs, x, plan)


def route_plan(idx: torch.Tensor, start: int, E: int, slots: int):
    """Sort this rank's `(row, pick)` pairs `[N, K]` by local expert into `slots` static slots (matches `routed_block.route_plan`)."""
    N, K = idx.shape
    loc = (idx - start).reshape(N * K)
    local = (loc >= 0) & (loc < E)
    key = torch.where(local, loc, torch.full_like(loc, E)).to(torch.float32)
    skey, order = torch.sort(key, stable=True)
    skey, order = skey[:slots], order[:slots]
    count = local.to(torch.float32).sum()
    used = torch.clamp(count, max=float(slots))
    in_use = torch.arange(slots, device=idx.device, dtype=torch.float32) < used
    expert = skey.clamp(max=E - 1).to(torch.int64)
    row = torch.div(order, K, rounding_mode="floor")
    head = torch.cat([used.reshape(1), skey.clamp(max=E - 1)])
    plan = torch.cat([head, row.to(torch.float32)]).to(torch.int32)
    plan2 = torch.cat([head, torch.arange(slots, device=idx.device, dtype=torch.float32)]).to(torch.int32)
    return plan, plan2, expert, row, order, in_use, count > slots


def route_plan_cpu(
    idx: torch.Tensor, w_router: torch.Tensor, start: int, E: int, slots: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CPU reference matching `custom_fp4f_route_plan_gaudi2` -> `(plan1, plan2, slot_w)`."""
    N, K = idx.shape
    total = N * K
    loc = (idx.to(torch.int64) - start).reshape(total)
    local = (loc >= 0) & (loc < E)
    key = torch.where(local, loc, torch.full_like(loc, E))
    skey, order = torch.sort(key, stable=True)
    used = min(int(local.sum().item()), int(slots))
    take = min(total, int(slots))
    clamp_e = max(0, E - 1)

    exp_s = torch.full((slots,), clamp_e, dtype=torch.int32, device=idx.device)
    row_s = torch.zeros((slots,), dtype=torch.int32, device=idx.device)
    slot_w = torch.zeros((slots,), dtype=torch.float32, device=w_router.device)
    if take > 0:
        exp_s[:take] = skey[:take].clamp(max=clamp_e).to(torch.int32)
        row_s[:take] = torch.div(order[:take], K, rounding_mode="floor").to(torch.int32)
    if used > 0:
        slot_w[:used] = w_router.reshape(total).index_select(0, order[:used]).to(torch.float32)

    used_t = torch.tensor([used], dtype=torch.int32, device=idx.device)
    ar_s = torch.arange(slots, dtype=torch.int32, device=idx.device)
    plan1 = torch.cat([used_t, exp_s, row_s])
    plan2 = torch.cat([used_t, exp_s, ar_s])
    return plan1, plan2, slot_w


@torch.library.custom_op("fp4f_cpu::route_plan", mutates_args=())
def _route_plan_cpu_op(
    idx: torch.Tensor, w_router: torch.Tensor, start: int, E: int, slots: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return route_plan_cpu(idx, w_router, start, E, slots)


@_route_plan_cpu_op.register_fake
def _route_plan_cpu_fake(
    idx: torch.Tensor, w_router: torch.Tensor, start: int, E: int, slots: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        idx.new_empty((1 + 2 * slots,), dtype=torch.int32),
        idx.new_empty((1 + 2 * slots,), dtype=torch.int32),
        w_router.new_empty((slots,), dtype=torch.float32),
    )


def route_plan_fused(
    idx: torch.Tensor, w_router: torch.Tensor, start: int, E: int, slots: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch `custom_fp4f_route_plan_gaudi2` on HPU/Meta, or Dynamo-clean CPU custom op / reference."""
    idx_i32 = idx if idx.dtype == torch.int32 else idx.to(torch.int32)
    wr_f32 = w_router if w_router.dtype == torch.float32 else w_router.to(torch.float32)
    if idx_i32.device.type in ("hpu", "meta"):
        pt2 = _is_pt2()
        load_ops()
        op = torch.ops.custom_op.fp4f_route_plan if pt2 else torch.ops.fp4f.route_plan
        return op(_plain_input(idx_i32, pt2), _plain_input(wr_f32, pt2), int(start), int(E), int(slots))
    if torch.compiler.is_compiling():
        return torch.ops.fp4f_cpu.route_plan(idx_i32, wr_f32, int(start), int(E), int(slots))
    return route_plan_cpu(idx_i32, wr_f32, int(start), int(E), int(slots))


def swiglu_quant_cpu(
    g: torch.Tensor, x_scale: torch.Tensor, rs13: torch.Tensor, plan1: torch.Tensor, limit: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU reference matching `custom_fp4f_swiglu_quant_gaudi2` -> `(hq_u8 [S, I], hs [S, 1])`."""
    S, I2 = g.shape
    I = I2 // 2
    pl = plan1.detach().cpu().numpy().astype(np.int64)
    used = int(np.clip(pl[0], 0, S))
    hq = torch.zeros(S, I, dtype=torch.uint8, device=g.device)
    hs = torch.zeros(S, 1, dtype=torch.float32, device=g.device)
    if used > 0:
        exp_u = torch.from_numpy(pl[1 : 1 + used]).to(device=g.device, dtype=torch.long)
        row_u = torch.from_numpy(pl[1 + S : 1 + S + used]).to(device=g.device, dtype=torch.long)
        xs_u = x_scale.reshape(-1, 1).index_select(0, row_u).to(torch.float32)
        rs_u = rs13.index_select(0, exp_u).to(torch.float32)
        a = ((g[:used] * xs_u) * rs_u).to(torch.bfloat16)
        gate = a[:, :I].float()
        up = a[:, I:].float()
        if limit > 0.0:
            gate = torch.clamp(gate, max=float(limit))
            up = torch.clamp(up, min=-float(limit), max=float(limit))
        h = F.silu(gate) * up
        hs_u = h.abs().amax(-1, keepdim=True).clamp_min(1e-30) / GAUDI_FP8_MAX
        hq_u = torch.clamp(h / hs_u, -GAUDI_FP8_MAX, GAUDI_FP8_MAX).to(FP8).view(torch.uint8)
        hq[:used] = hq_u
        hs[:used] = hs_u
    return hq, hs


@torch.library.custom_op("fp4f_cpu::swiglu_quant", mutates_args=())
def _swiglu_quant_cpu_op(
    g: torch.Tensor, x_scale: torch.Tensor, rs13: torch.Tensor, plan1: torch.Tensor, limit: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    return swiglu_quant_cpu(g, x_scale, rs13, plan1, limit)


@_swiglu_quant_cpu_op.register_fake
def _swiglu_quant_cpu_fake(
    g: torch.Tensor, x_scale: torch.Tensor, rs13: torch.Tensor, plan1: torch.Tensor, limit: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    S = g.size(0)
    return g.new_empty((S, g.size(1) // 2), dtype=torch.uint8), g.new_empty((S, 1), dtype=torch.float32)


def swiglu_quant_fused(
    g: torch.Tensor, x_scale: torch.Tensor, rs13: torch.Tensor, plan1: torch.Tensor, limit: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch `custom_fp4f_swiglu_quant_gaudi2` on HPU/Meta, or Dynamo-clean CPU custom op / reference."""
    xs_2d = x_scale if (x_scale.dim() == 2 and x_scale.size(1) == 1) else x_scale.reshape(-1, 1)
    lim = float(limit)
    if g.device.type in ("hpu", "meta"):
        pt2 = _is_pt2()
        load_ops()
        op = torch.ops.custom_op.fp4f_swiglu_quant if pt2 else torch.ops.fp4f.swiglu_quant
        return op(
            _plain_input(g, pt2),
            _plain_input(xs_2d, pt2),
            _plain_input(rs13, pt2),
            _plain_input(plan1, pt2),
            lim,
        )
    if torch.compiler.is_compiling():
        return torch.ops.fp4f_cpu.swiglu_quant(g, xs_2d, rs13, plan1, lim)
    return swiglu_quant_cpu(g, xs_2d, rs13, plan1, lim)


def combine_cpu(
    o: torch.Tensor, hs: torch.Tensor, rs2: torch.Tensor, plan1: torch.Tensor, slot_w: torch.Tensor, n_rows: int
) -> torch.Tensor:
    """CPU reference matching `custom_fp4f_combine_gaudi2` -> `out_bf16 [n_rows, H]`."""
    S, H = o.shape
    pl = plan1.detach().cpu().numpy().astype(np.int64)
    used = int(np.clip(pl[0], 0, S))
    acc = torch.zeros(n_rows, H, dtype=torch.float32, device=o.device)
    if used > 0:
        exp_u = torch.from_numpy(pl[1 : 1 + used]).to(device=o.device, dtype=torch.long)
        y_bf = ((o[:used] * hs[:used]) * rs2.index_select(0, exp_u).to(torch.float32)).to(torch.bfloat16).to(torch.float32)
        w_bf = slot_w[:used].to(torch.bfloat16).to(torch.float32)
        for s in range(used):
            r = int(pl[1 + S + s])
            if 0 <= r < n_rows:
                acc[r] = torch.addcmul(acc[r], y_bf[s], w_bf[s])
    return acc.to(torch.bfloat16)


@torch.library.custom_op("fp4f_cpu::combine", mutates_args=())
def _combine_cpu_op(
    o: torch.Tensor, hs: torch.Tensor, rs2: torch.Tensor, plan1: torch.Tensor, slot_w: torch.Tensor, n_rows: int
) -> torch.Tensor:
    return combine_cpu(o, hs, rs2, plan1, slot_w, n_rows)


@_combine_cpu_op.register_fake
def _combine_cpu_fake(
    o: torch.Tensor, hs: torch.Tensor, rs2: torch.Tensor, plan1: torch.Tensor, slot_w: torch.Tensor, n_rows: int
) -> torch.Tensor:
    return o.new_empty((n_rows, o.size(1)), dtype=torch.bfloat16)


def combine_fused(
    o: torch.Tensor, hs: torch.Tensor, rs2: torch.Tensor, plan1: torch.Tensor, slot_w: torch.Tensor, n_rows: int
) -> torch.Tensor:
    """Dispatch `custom_fp4f_combine_gaudi2` on HPU/Meta, or Dynamo-clean CPU custom op / reference."""
    if o.device.type in ("hpu", "meta"):
        pt2 = _is_pt2()
        load_ops()
        op = torch.ops.custom_op.fp4f_combine if pt2 else torch.ops.fp4f.combine
        return op(
            _plain_input(o, pt2),
            _plain_input(hs, pt2),
            _plain_input(rs2, pt2),
            _plain_input(plan1, pt2),
            _plain_input(slot_w, pt2),
            int(n_rows),
        )
    if torch.compiler.is_compiling():
        return torch.ops.fp4f_cpu.combine(o, hs, rs2, plan1, slot_w, int(n_rows))
    return combine_cpu(o, hs, rs2, plan1, slot_w, int(n_rows))


class FastResident:
    """One MoE layer's local routed experts in native FP4 fast format (layers 0..39)."""

    def __init__(self, pk13: torch.Tensor, st13: torch.Tensor, rs13: torch.Tensor,
                 pk2: torch.Tensor, st2: torch.Tensor, rs2: torch.Tensor,
                 start: int = 0, lut: torch.Tensor | None = None):
        if pk13.device.type == "hpu":
            load_ops()  # load outside any compiled region or HPU-graph capture
        self.pk13 = pk13.contiguous()
        self.st13 = st13.contiguous()
        self.rs13 = rs13.contiguous()
        self.pk2 = pk2.contiguous()
        self.st2 = st2.contiguous()
        self.rs2 = rs2.contiguous()
        self.n = pk13.size(0)
        self.start = start
        self.ids = torch.arange(start, start + self.n, dtype=torch.int32, device=pk13.device)
        self.all_on = torch.ones(self.n, dtype=torch.int32, device=pk13.device)
        self.lut = lut if lut is not None else (
            torch.empty(256, dtype=torch.int32, device="meta") if pk13.device.type == "meta" else shared_lut(pk13.device)
        )

    @classmethod
    def from_tensors(cls, pk13: torch.Tensor, sc13: torch.Tensor, rs13: torch.Tensor,
                     pk2: torch.Tensor, sc2: torch.Tensor, rs2: torch.Tensor, start: int = 0) -> FastResident:
        dev = pk13.device
        st13 = pack_stream_view(sc13).to(dev)
        st2 = pack_stream_view(sc2).to(dev)
        return cls(pk13, st13, rs13.to(torch.float32), pk2, st2, rs2.to(torch.float32), start=start)

    @classmethod
    def from_fold(cls, layer: int, rank: int, device: torch.device | str, folded: dict, world: int = 8) -> FastResident:
        """Load layer `0..39` experts for `rank` in fast FP4 format; `folded`'s FP8 weight banks can then be freed."""
        import sys
        from concurrent.futures import ThreadPoolExecutor
        root = HERE.parents[1]
        if str(root / "loader") not in sys.path:
            sys.path.insert(0, str(root / "loader"))
        import fold_device as FD  # noqa: E402

        dev = torch.device(device)
        pin = dev.type == "hpu"
        n = FD.E_GLOBAL // world
        plan, padded, reg = FD._layout(f"layers.{layer}.ffn.experts.", rank * n, n)
        if _HOST.get("size") != padded or _HOST.get("pin") != pin:
            _HOST.update(size=padded, pin=pin, buf=FD._alloc_host(padded, pin))
        buf = _HOST["buf"]
        fds = FD._FdCache()
        with ThreadPoolExecutor(16) as pool:
            FD._fill(buf, plan, pool, fds)
        fds.close()

        def host_part(key: str, rows: int, width: int) -> torch.Tensor:
            nb = n * rows * width
            return buf[reg[key]: reg[key] + nb].view(n, rows, width)

        def to_dev_owned(t: torch.Tensor) -> torch.Tensor:
            return t.clone() if dev.type == "cpu" else t.to(dev).contiguous()

        pk13 = to_dev_owned(host_part("w13", FD._W13_ROWS, FD._W13_KB))
        pk2 = to_dev_owned(host_part("w2", FD._W2_ROWS, FD._W2_KB))
        st13 = pack_stream_view(host_part("s13", FD._W13_ROWS, FD._S13_G)).to(dev).contiguous()
        st2 = pack_stream_view(host_part("s2", FD._W2_ROWS, FD._S2_G)).to(dev).contiguous()
        rs13 = folded["w13_scale"].to(device=dev, dtype=torch.float32).contiguous()
        rs2 = folded["w2_scale"].to(device=dev, dtype=torch.float32).contiguous()
        return cls(pk13, st13, rs13, pk2, st2, rs2, start=rank * n)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.pk13, self.st13, self.rs13, self.pk2, self.st2, self.rs2))

    def saved_bytes_vs_fp8(self) -> int:
        fp8_bytes = (self.pk13.numel() * 2 + self.rs13.numel() * 4) + (self.pk2.numel() * 2 + self.rs2.numel() * 4)
        return fp8_bytes - self.nbytes()

    def active(self, ip: torch.Tensor) -> torch.Tensor:
        return (ip.reshape(-1, 1).to(torch.int32) == self.ids.view(1, -1)).any(dim=0).to(torch.int32)

    def lists(self, ip: torch.Tensor, s13: torch.Tensor | None = None, s2: torch.Tensor | None = None):
        """Signature-compatible with `experts_fp4.resident.Resident.lists(ip, s13, s2)` for `model.py` / `fast_decode`."""
        if _RGEMV_MAX_ROWS > 0 and ip.size(0) <= _RGEMV_MAX_ROWS:
            if self.pk13.device.type in ("hpu", "meta") or _RGEMV_ALLOW_CPU:
                if torch.compiler.is_compiling() or _rgemv_hook_active():
                    return None, None, None, None
        s13_t = self.rs13 if s13 is None else s13
        s2_t = self.rs2 if s2 is None else s2
        on = self.active(ip)
        w13 = expand_u8(self.pk13, self.st13, self.rs13, on, self.lut)
        w2 = expand_u8(self.pk2, self.st2, self.rs2, on, self.lut)
        if self.pk13.device.type == "hpu" and _lazy_mark():
            import habana_frameworks.torch.core as htcore
            htcore.mark_step()
        w13 = w13.view(FP8)
        w2 = w2.view(FP8)
        E = range(self.n)
        return [w13[e] for e in E], [w2[e] for e in E], [s13_t[e] for e in E], [s2_t[e] for e in E]

    def rgemv(self, which: str, x: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """In-register fused FP4 GEMV (`which` in `("w13", "w2")`): zero expanded FP8 HBM workspace write/re-read."""
        pk, st, rs = (self.pk13, self.st13, self.rs13) if which == "w13" else (self.pk2, self.st2, self.rs2)
        return rgemv(pk, st, rs, x, plan, self.lut)

    def routed_moe_fp4(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        idx: torch.Tensor,
        w_router: torch.Tensor,
        s13: torch.Tensor | None = None,
        s2: torch.Tensor | None = None,
        slots: int | None = None,
        return_overflow: bool = False,
        fused: bool | None = None,
        swiglu_limit: float = 0.0,
    ):
        """In-register fused FP4 routed MoE matching `routed_block.routed_moe` (lines 60-79):
        - Default (`DSV41_FP4F_RGEMV_FUSED=1`): 5 static TPC ops (`route_plan -> rgemv(w13) -> swiglu_quant -> rgemv(w2) -> combine`),
          with 0 expanded FP8 HBM buffers, 0 scale `index_select` copies, and 0 unused-slot SwiGLU/combine compute.
        - Fallback (`DSV41_FP4F_RGEMV_FUSED=0` or `return_overflow=True`): PyTorch glue around `rgemv` for clean A/B comparison."""
        assert idx.dtype in (torch.int32, torch.int64), f"routed_moe_fp4: idx must be int32/int64, got {idx.dtype}"
        s13_t = self.rs13 if s13 is None else s13
        s2_t = self.rs2 if s2 is None else s2
        E = self.n
        I2 = self.pk13.size(1)
        I = I2 // 2
        N, K = idx.shape
        S = slots or N * K
        lim = float(swiglu_limit)
        use_fused = (_RGEMV_FUSED if torch.compiler.is_compiling() else rgemv_fused_enabled()) if fused is None else bool(fused)
        if use_fused and not return_overflow and E <= 256 and I <= 3072 and I % 256 == 0 and x_fp8.size(1) % 128 == 0:
            plan1, plan2, slot_w = route_plan_fused(idx, w_router, self.start, E, S)
            g = self.rgemv("w13", x_fp8, plan1)
            hq_u8, hs = swiglu_quant_fused(g, x_scale, s13_t, plan1, lim)
            o = self.rgemv("w2", hq_u8, plan2)
            return combine_fused(o, hs, s2_t, plan1, slot_w, N)

        plan, plan2, expert, row, pair, in_use, overflow = route_plan(idx, self.start, E, S)
        ok = in_use.unsqueeze(1)
        xs_s = x_scale.reshape(N, 1).index_select(0, row)
        g = self.rgemv("w13", x_fp8, plan)
        a = torch.where(ok, g * xs_s * s13_t.index_select(0, expert), 0.0).to(torch.bfloat16)
        gate = a[:, :I].float()
        up = a[:, I:].float()
        if lim > 0.0:
            gate = torch.clamp(gate, max=lim)
            up = torch.clamp(up, min=-lim, max=lim)
        h = F.silu(gate) * up
        hs = h.abs().amax(-1, keepdim=True).clamp_min(1e-30) / GAUDI_FP8_MAX
        if x_fp8.device.type == "hpu":
            hq = torch.ops.hpu.cast_to_fp8_v2(h, hs.reciprocal(), False, False, FP8)[0]
        else:
            hq = torch.clamp(h / hs, -GAUDI_FP8_MAX, GAUDI_FP8_MAX).to(FP8)
        o = self.rgemv("w2", hq, plan2)
        y = torch.where(ok, o * hs * s2_t.index_select(0, expert), 0.0).to(torch.bfloat16)
        ws = w_router.reshape(N * K).index_select(0, pair).float() * in_use.float()
        comb = ((row.unsqueeze(0) == torch.arange(N, device=idx.device).unsqueeze(1)).float() * ws.unsqueeze(0)).to(torch.bfloat16)
        out = torch.matmul(comb, y)
        return (out, overflow) if return_overflow else out

    def banks(self, active_mask: torch.Tensor | None = None, zero_inactive: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand `(w13, w2)` FP8 `[E, R, K]` banks (zeroing inactive slots when `zero_inactive` for padded exact-MoE `bmm`s)."""
        on = self.all_on if active_mask is None else active_mask.to(torch.int32)
        w13 = expand_u8(self.pk13, self.st13, self.rs13, on, self.lut)
        w2 = expand_u8(self.pk2, self.st2, self.rs2, on, self.lut)
        if zero_inactive and active_mask is not None and self.pk13.device.type in ("hpu", "meta"):
            keep = (on != 0).view(self.n, 1, 1)
            w13 = torch.where(keep, w13, 0)
            w2 = torch.where(keep, w2, 0)
        if self.pk13.device.type == "hpu" and _lazy_mark():
            import habana_frameworks.torch.core as htcore
            htcore.mark_step()
        return w13.view(FP8), w2.view(FP8)

    def expand_part_f8(self, which: str, expert: int, part: int = 0, parts: int = 1,
                       active_one: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand slice `part` of `parts` for a single expert `[NP, K]` (fits 3-4 RMW SRAM slots <= 47.5 MiB)."""
        pk, st, rs = (self.pk13, self.st13, self.rs13) if which == "w13" else (self.pk2, self.st2, self.rs2)
        R, KB = pk.size(1), pk.size(2)
        assert R % parts == 0 and (R // parts) % 32 == 0
        np_rows = R // parts
        r0, r1 = part * np_rows, (part + 1) * np_rows
        S = splits_for(np_rows, KB)
        nv = KB // 128
        pk_p = pk[expert:expert + 1, r0:r1].contiguous()
        st_p = st[expert:expert + 1, r0 // 32:r1 // 32].reshape(1, np_rows // 32, S, (nv // S) * 256).contiguous()
        rs_p = rs[expert:expert + 1, r0:r1].contiguous()
        on_1 = active_one if active_one is not None else torch.ones(1, dtype=torch.int32, device=pk.device)
        w_p = expand_f8(pk_p, st_p, rs_p, on_1, self.lut)[0]
        return w_p, rs_p[0]

    def routed_sram_moe(self, x_fp8: torch.Tensor, x_scale: torch.Tensor, idx: torch.Tensor,
                        w_router: torch.Tensor, parts13: int = 2, parts2: int = 2) -> torch.Tensor:
        """Part-sliced routed MoE (layers 0..37 dynamic FP8 rule): expands only active experts in SRAM-sized parts."""
        N, _ = idx.shape
        H = x_fp8.size(1)
        I2 = self.pk13.size(1)
        I = I2 // 2
        x_deq = x_fp8.to(torch.float32) * x_scale.reshape(N, 1).to(torch.float32)
        out = torch.zeros(N, H, dtype=torch.float32, device=x_fp8.device)
        loc = idx.to(torch.int64) - self.start
        for e in range(self.n):
            mask = loc == e
            if not bool(mask.any()):
                continue
            tok_idx, pick_idx = mask.nonzero(as_tuple=True)
            xe = x_deq.index_select(0, tok_idx)
            a_parts = []
            for q in range(parts13):
                wq, rsq = self.expand_part_f8("w13", e, q, parts13)
                gq = xe @ wq.to(torch.float32).t()
                a_parts.append((gq * rsq.unsqueeze(0)).to(torch.bfloat16))
            a = torch.cat(a_parts, dim=-1)
            h = F.silu(a[:, :I].float()) * a[:, I:].float()
            hs = h.abs().amax(-1, keepdim=True).clamp_min(1e-30) / GAUDI_FP8_MAX
            if x_fp8.device.type == "hpu":
                hq = torch.ops.hpu.cast_to_fp8_v2(h, hs.reciprocal(), False, False, FP8)[0]
                hq_deq = hq.to(torch.float32) * hs
            else:
                hq = torch.clamp(h / hs, -GAUDI_FP8_MAX, GAUDI_FP8_MAX).to(FP8)
                hq_deq = hq.to(torch.float32) * hs
            y_parts = []
            for q in range(parts2):
                wq, rsq = self.expand_part_f8("w2", e, q, parts2)
                oq = hq_deq @ wq.to(torch.float32).t()
                y_parts.append((oq * rsq.unsqueeze(0)).to(torch.bfloat16))
            ye = torch.cat(y_parts, dim=-1).to(torch.float32)
            we = w_router[tok_idx, pick_idx].to(torch.float32).unsqueeze(-1)
            out.index_add_(0, tok_idx, ye * we)
        return out.to(torch.bfloat16)
