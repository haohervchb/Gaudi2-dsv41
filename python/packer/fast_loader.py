"""Single-pass streaming FP4 + sharded/FP8 dense checkpoint loader for 4-GPU topologies (`EP4` & `EP2` / `PP2`).

Solves two fatal 4-card startup OOMs in `engine/load_hf.py`:
  1. `load_hf` loads all 40+3 layers of dense weights in BF16 (`17.01 GiB`) BEFORE loading `69.06 GiB` of experts and only
     frees BF16 (`-6.80 GiB`) later inside `FD.prepare`. On 4 cards (`94.62 GiB`), `17.01 + 69.06 + 3.32 = 89.4+ GiB` OOMs.
  2. `load_hf` + `FastResident.from_fold` read safetensors TWICE and unfolded every layer into `3.32 GiB` (`EP4`) or
     `6.64 GiB` (`EP2`) of temporary FP8 banks on HPU just to compute `rs13` / `rs2`, AND left `L38/39` + `mtp.0..2` in FP8
     (`+4.45 GiB/card` on `EP4`, `+8.90 GiB/card` on `EP2`).

Here:
  - Routed experts for ALL active MoE layers (`L0..39` AND `mtp.0..2`) are read ONCE from safetensors, `rs` (`2^s`) is
    computed directly from `(pk, sc)` with zero unfolded FP8 allocation, any sub-FP8-window nibble (`Gg + (c >> 1) < 1`,
    such as `mtp.2`'s 1 underflowing element) is flushed to nibble `0` (matching `CV.fold_int` bit-for-bit without `0xFF`
    `uint8` wraparound!), and `FastResident` is constructed directly (`69.06 GiB` total across `40 + 3` layers on `EP4`).
  - Dense parameters can be loaded layer-by-layer (restricting to `layer_ids` for `PP2` stages so inactive layers keep
    0-byte placeholders!), with optional immediate FP8 fold (`dense_fp8`) so load peak == steady resident HBM.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "engine"), str(ROOT / "loader"), str(ROOT / "densefp8")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from packer import fold_device as FOLD  # noqa: E402
from packer import fp4_layout as LY  # noqa: E402
from packer.routed_sram import FastResident, pack_stream_view  # noqa: E402


def compute_rs_and_sanitize_packed(pk: torch.Tensor, sc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute exact `fold_device` row scales `rs = 2^s` (`float32 [n, R]`) directly from `(pk, sc)` on CPU/HPU
    WITHOUT unfolding `[n, R, 2*KB]` FP8 bytes, and flush any subnormal-underflow nibbles (`Gg + (c >> 1) < 1`) to `0`
    so `FastResident`'s `uint8` LUT+MSAC path matches `CV.fold_int` bit-for-bit even on `mtp.2`.

    Returns `(pk_clean [n, R, KB] uint8, rs [n, R] float32, n_flushed_nibbles)`.
    """
    assert pk.dtype == torch.uint8 and sc.dtype == torch.uint8
    n, R, KB = pk.shape
    G = sc.shape[-1]
    assert KB == G * (LY.GROUP // 2), (pk.shape, sc.shape)

    u = pk.to(torch.int16).view(n, R, G, LY.GROUP // 2)
    lo = u & 15
    hi = (u >> 4) & 15
    clo = lo & 7
    chi = hi & 7
    cmax = torch.maximum(clo, chi).amax(dim=-1).to(torch.int32)  # [n, R, G]
    e = sc.to(torch.int32) - 127                                 # [n, R, G]
    gnz = cmax > 0
    top = torch.where(gnz, e + (cmax >> 1), torch.full_like(e, -100000))
    M_top = top.amax(dim=-1)                                     # [n, R]
    rowz = M_top < -50000
    s = torch.where(rowz, torch.zeros_like(M_top), M_top - 8)    # [n, R]

    # Check for nibbles whose E4M3 exponent field `Gg + (c >> 1)` falls below 1 (`< 2^-6` of row scale -> rounds to 0 in fold_int).
    Gg = (e - s.unsqueeze(-1) + 6).to(torch.int16).unsqueeze(-1)  # [n, R, G, 1]
    under_lo = (clo > 0) & ((Gg + (clo >> 1)) < 1)
    under_hi = (chi > 0) & ((Gg + (chi >> 1)) < 1)
    flushed = int(under_lo.sum().item() + under_hi.sum().item())
    if flushed > 0:
        lo_c = torch.where(under_lo, torch.zeros_like(lo), lo)
        hi_c = torch.where(under_hi, torch.zeros_like(hi), hi)
        pk_clean = (lo_c | (hi_c << 4)).to(torch.uint8).reshape(n, R, KB).contiguous()
    else:
        pk_clean = pk

    # Over-window / NaN scale sanity check (should always be 0 on valid checkpoints)
    over = int((gnz & ((e - s.unsqueeze(-1) + 6 + (cmax >> 1)) > 14)).sum().item())
    nan_sc = int((sc == 255).sum().item())
    if over > 0 or nan_sc > 0:
        raise FOLD.FoldWindowError(f"FP4 overflow/NaN scale: over={over}, nan_sc={nan_sc}")

    exp_bits = (s.clamp(-126, 127) + 127) << 23
    rs = exp_bits.to(torch.int32).view(torch.float32).contiguous()
    return pk_clean, rs, flushed


def _sanitize_chunk_on_device(pk: torch.Tensor, sc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute exact `s` (`int32 [c, R]`) and sanitize underflowing nibbles on `pk.device` (fast on HPU TPC!)."""
    c, R, KB = pk.shape
    G = sc.shape[-1]
    u = pk.to(torch.int32).view(c, R, G, LY.GROUP // 2)
    lo = u & 15
    hi = (u >> 4) & 15
    clo = lo & 7
    chi = hi & 7
    cmax = torch.maximum(clo, chi).amax(dim=-1)          # [c, R, G] int32
    e = sc.to(torch.int32) - 127                         # [c, R, G] int32
    gnz = cmax > 0
    top = torch.where(gnz, e + (cmax >> 1), torch.full_like(e, -100000))
    M_top = top.amax(dim=-1)                             # [c, R] int32
    rowz = M_top < -50000
    s = torch.where(rowz, torch.zeros_like(M_top), M_top - 8)
    Gg = (e - s.unsqueeze(-1) + 6).unsqueeze(-1)
    under_lo = (clo > 0) & ((Gg + (clo >> 1)) < 1)
    under_hi = (chi > 0) & ((Gg + (chi >> 1)) < 1)
    counts = torch.stack([
        under_lo.sum(dtype=torch.int64) + under_hi.sum(dtype=torch.int64),
        (gnz & ((e - s.unsqueeze(-1) + 6 + (cmax >> 1)) > 14)).sum(dtype=torch.int64),
        (sc == 255).sum(dtype=torch.int64),
    ]).cpu()
    flushed, over, nan_sc = int(counts[0].item()), int(counts[1].item()), int(counts[2].item())
    if over > 0 or nan_sc > 0:
        raise FOLD.FoldWindowError(f"FP4 overflow/NaN scale: over={over}, nan_sc={nan_sc}")
    if flushed > 0:
        lo_c = torch.where(under_lo, torch.zeros_like(lo), lo)
        hi_c = torch.where(under_hi, torch.zeros_like(hi), hi)
        pk_clean = (lo_c | (hi_c << 4)).to(torch.uint8).reshape(c, R, KB).contiguous()
    else:
        pk_clean = pk
    exp_bits = (s.cpu().clamp(-126, 127) + 127) << 23
    rs = exp_bits.to(torch.int32).view(torch.float32).to(pk.device).contiguous()
    return pk_clean, rs, flushed


def load_fast_resident_direct(
    prefix: str,
    e0: int,
    n: int,
    device: torch.device | str,
    threads: int = 16,
    host_slot: dict | None = None,
) -> tuple[FastResident, dict]:
    """Read `n` routed experts `[e0 .. e0 + n)` from safetensors ONCE and build `FastResident` directly on `device`."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    pin = dev.type == "hpu"
    plan, padded, reg = FOLD._layout(prefix, e0, n)
    slot = host_slot if host_slot is not None else {}
    if slot.get("size") != padded or slot.get("pin") != pin:
        slot.update(size=padded, pin=pin, buf=FOLD._alloc_host(padded, pin))
    buf = slot["buf"]

    fds = FOLD._FdCache()
    try:
        with ThreadPoolExecutor(threads) as pool:
            FOLD._fill(buf, plan, pool, fds)
    finally:
        fds.close()
    t_read = time.perf_counter()

    pk13_h = buf[reg["w13"] : reg["w13"] + n * FOLD._W13_B].view(n, FOLD._W13_ROWS, FOLD._W13_KB)
    pk2_h = buf[reg["w2"] : reg["w2"] + n * FOLD._W2_B].view(n, FOLD._W2_ROWS, FOLD._W2_KB)
    sc13_h = buf[reg["s13"] : reg["s13"] + n * FOLD._S13_B].view(n, FOLD._W13_ROWS, FOLD._S13_G)
    sc2_h = buf[reg["s2"] : reg["s2"] + n * FOLD._S2_B].view(n, FOLD._W2_ROWS, FOLD._S2_G)

    if dev.type == "hpu":
        is_lazy = os.environ.get("PT_HPU_LAZY_MODE", "1") != "0"
        htcore = None
        if is_lazy:
            import habana_frameworks.torch.core as htcore

        def _sanitize_hpu(pk_h: torch.Tensor, sc_h: torch.Tensor, chunk_e: int = 8) -> tuple[torch.Tensor, torch.Tensor, int]:
            pk_d = pk_h.to(dev, non_blocking=False).contiguous()
            rs_d = torch.empty((pk_h.size(0), pk_h.size(1)), dtype=torch.float32, device=dev)
            fl_tot = 0
            for c0 in range(0, pk_h.size(0), chunk_e):
                c1 = min(pk_h.size(0), c0 + chunk_e)
                sc_c = sc_h[c0:c1].to(dev, non_blocking=False).contiguous()
                pk_c, rs_c, fl_c = _sanitize_chunk_on_device(pk_d[c0:c1], sc_c)
                if fl_c > 0:
                    pk_d[c0:c1].copy_(pk_c)
                    fl_tot += fl_c
                rs_d[c0:c1].copy_(rs_c)
                if htcore is not None:
                    htcore.mark_step()
            return pk_d, rs_d, fl_tot

        pk13_d, rs13_d, fl13 = _sanitize_hpu(pk13_h, sc13_h, chunk_e=8)
        pk2_d, rs2_d, fl2 = _sanitize_hpu(pk2_h, sc2_h, chunk_e=8)
        st13_d = pack_stream_view(sc13_h).to(dev, non_blocking=False).contiguous()
        st2_d = pack_stream_view(sc2_h).to(dev, non_blocking=False).contiguous()
        res = FastResident(pk13_d, st13_d, rs13_d, pk2_d, st2_d, rs2_d, start=e0)
    else:
        pk13_c, rs13_h, fl13 = compute_rs_and_sanitize_packed(pk13_h, sc13_h)
        pk2_c, rs2_h, fl2 = compute_rs_and_sanitize_packed(pk2_h, sc2_h)
        st13_h = pack_stream_view(sc13_h)
        st2_h = pack_stream_view(sc2_h)
        res = FastResident(
            pk13_c.clone(),
            st13_h.clone(),
            rs13_h.clone(),
            pk2_c.clone(),
            st2_h.clone(),
            rs2_h.clone(),
            start=e0,
        )
    info = {
        "n_experts": n,
        "start": e0,
        "nbytes": res.nbytes(),
        "flushed_nibbles": fl13 + fl2,
        "read_s": round(t_read - t0, 3),
        "total_s": round(time.perf_counter() - t0, 3),
    }
    return res, info


def bind_fast_fp4_to_moe(mod, res: FastResident) -> None:
    """Attach `FastResident` `res` to `model.MoE` module `mod` and shrink its unused FP8 bank buffers to 0 bytes."""
    dev = res.pk13.device
    mod.fp4 = res
    mod._buffers["w13_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=dev)
    mod._buffers["w2_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=dev)
    mod._buffers["s13"] = res.rs13
    mod._buffers["s2"] = res.rs2
    mod._lists = None


@contextlib.contextmanager
def slim_moe_bank_init():
    """Intercept `register_buffer` for `w13_bank` and `w2_bank` during `M.Transformer(args)` build so 139+ GiB of
    unused FP8 expert banks are NEVER allocated on HPU before `streaming_load_model` populates `FastResident` FP4."""
    orig = torch.nn.Module.register_buffer

    def _slim_reg(self, name, tensor, persistent=True):
        if tensor is not None and name in ("w13_bank", "w2_bank"):
            tensor = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
        return orig(self, name, tensor, persistent)

    torch.nn.Module.register_buffer = _slim_reg
    try:
        yield
    finally:
        torch.nn.Module.register_buffer = orig


def shrink_unused_layer_params(model, active_layers: set[int], keep_embed: bool = True, keep_head: bool = True, keep_mtp: bool = True) -> None:
    """For `PP2` stages: zero-size all parameters/buffers of non-resident layers BEFORE `model.to(device)` or checkpoint copy."""
    if not keep_embed and hasattr(model, "embed"):
        model.embed.weight.data = torch.empty(0, dtype=model.embed.weight.dtype, device=model.embed.weight.device)
    if not keep_head:
        if hasattr(model, "norm"):
            model.norm.weight.data = torch.empty(0, dtype=model.norm.weight.dtype, device=model.norm.weight.device)
        if hasattr(model, "head"):
            model.head.weight.data = torch.empty(0, dtype=model.head.weight.dtype, device=model.head.weight.device)
    for lid, blk in enumerate(model.layers):
        if lid in active_layers:
            continue
        for p in blk.parameters():
            p.data = torch.empty(0, dtype=p.dtype, device=p.device)
        for bname, buf in list(blk._buffers.items()):
            if buf is not None:
                blk._buffers[bname] = torch.empty(0, dtype=buf.dtype, device=buf.device)
        ffn = getattr(blk, "ffn", None)
        if ffn is not None:
            for bname, buf in list(ffn._buffers.items()):
                if buf is not None:
                    ffn._buffers[bname] = torch.empty(0, dtype=buf.dtype, device=buf.device)
    if not keep_mtp:
        for blk in getattr(model, "mtp", ()):
            for p in blk.parameters():
                p.data = torch.empty(0, dtype=p.dtype, device=p.device)
            ffn = getattr(blk, "ffn", None)
            if ffn is not None:
                for bname, buf in list(ffn._buffers.items()):
                    if buf is not None:
                        ffn._buffers[bname] = torch.empty(0, dtype=buf.dtype, device=buf.device)


def streaming_load_model(
    model,
    ckpt_dir: str = FOLD.CKPT,
    active_layers: set[int] | None = None,
    keep_embed: bool = True,
    keep_head: bool = True,
    keep_mtp: bool = True,
    fp4_mtp: bool = True,
    expert_threads: int = 16,
    sync=None,
    verbose: bool = True,
    after_dense_fn=None,
) -> dict:
    """Load `model` from `ckpt_dir` without ever holding unfolded FP8 expert banks (`-3.32..-6.64 GiB` spike)
    and supporting `EP4` (`E=96`), `EP2` (`E=192`), `L38/39` FP4, `mtp.0..2` FP4, and `PP2` layer subsets."""
    from packer import load_hf as LH
    import model as M

    t_start = time.perf_counter()
    reader = LH.HFReader(ckpt_dir)
    device = model.device
    all_lids = set(range(len(model.layers))) if active_layers is None else set(active_layers)
    if active_layers is not None or not keep_embed or not keep_head or not keep_mtp:
        shrink_unused_layer_params(model, all_lids, keep_embed=keep_embed, keep_head=keep_head, keep_mtp=keep_mtp)

    # Pre-shrink every MoE FP8 bank buffer BEFORE any HPU lazy allocation materializes it!
    moes = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, M.MoE):
            is_mtp = mod_name.startswith("mtp.")
            if (not is_mtp and mod.layer_id in all_lids) or (is_mtp and keep_mtp):
                if not is_mtp or fp4_mtp:
                    mod._buffers["w13_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=device)
                    mod._buffers["w2_bank"] = torch.empty(0, dtype=torch.float8_e4m3fn, device=device)
                moes.append((mod_name, mod))

    # 1. Copy active dense parameters
    dense_count = 0
    dense_bytes = 0
    pending = 0
    for name, param in model.named_parameters():
        if param.numel() == 0 or not reader.has(name):
            continue
        t = reader.tensor(name)
        if t.dtype == torch.float8_e4m3fn:
            t = LH.dequant_fp8_block(t, reader.tensor(name[: -len("weight")] + "scale"))
        t = t.to(param.dtype)
        assert t.shape == param.shape, (name, t.shape, param.shape)
        param.data.copy_(t)
        nb = param.numel() * param.element_size()
        dense_count += 1
        dense_bytes += nb
        pending += nb
        if sync is not None and pending > (1 << 30):
            sync()
            pending = 0
    if sync is not None:
        sync()
    t_dense = time.perf_counter()

    # IMPORTANT: Convert dense weights to FP8 (`FD.prepare` + `DFE.prepare`) BEFORE loading 69 GiB of experts
    # when `DSV41_STREAM_DENSE_FP8=1`, freeing ~10.2 GiB of BF16 dense weights upfront!
    dense_fp8_early = False
    if os.environ.get("DSV41_STREAM_DENSE_FP8", "1") == "1" and os.environ.get("DSV41_DENSE_FP8", "1") == "1":
        if active_layers is None and keep_embed and keep_head and keep_mtp:
            import fast_decode as FD
            import dense_fp8_engine as DFE

            FD.prepare(model)
            if getattr(FD, "DFE", None) is None:
                DFE.prepare(model, free_bf16=True)
            model._ep4_fd_prepared = True
            dense_fp8_early = True
            if sync is not None:
                sync()
    if after_dense_fn is not None:
        after_dense_fn(model)
        if sync is not None:
            sync()
        if dev_type == "hpu" if (dev_type := device.type) == "hpu" else False:
            torch.hpu.synchronize()

    # 2. Stream all active MoE layers (`L0..39` + `mtp.0..2`) directly into `FastResident` FP4
    host_slot_main: dict = {}
    host_slot_mtp: dict = {}
    fp4_bytes = 0
    flushed_total = 0
    loaded_experts = 0
    for idx_m, (mod_name, mod) in enumerate(moes):
        is_mtp = mod_name.startswith("mtp.")
        prefix = f"{mod_name}.experts." if is_mtp else f"layers.{mod.layer_id}.ffn.experts."
        if is_mtp and not fp4_mtp:
            d = LH.load_prefixed_experts(prefix, mod.experts_start_idx, mod.n_local_experts, threads=expert_threads)
            mod._buffers["w13_bank"] = d["w13"].to(device).contiguous()
            mod._buffers["w2_bank"] = d["w2"].to(device).contiguous()
            mod._buffers["s13"] = d["w13_scale"].to(device).contiguous()
            mod._buffers["s2"] = d["w2_scale"].to(device).contiguous()
            mod._lists = None
        else:
            slot = host_slot_mtp if is_mtp else host_slot_main
            res, info = load_fast_resident_direct(
                prefix=prefix,
                e0=mod.experts_start_idx,
                n=mod.n_local_experts,
                device=device,
                threads=expert_threads,
                host_slot=slot,
            )
            bind_fast_fp4_to_moe(mod, res)
            fp4_bytes += info["nbytes"]
            flushed_total += info["flushed_nibbles"]
        loaded_experts += mod.n_local_experts
        if sync is not None:
            sync()
        if verbose and (idx_m % 10 == 0 or idx_m == len(moes) - 1):
            print(
                f"[ep4.fast_loader] {mod_name} ([{mod.experts_start_idx}, {mod.experts_end_idx})) "
                f"fp4={fp4_bytes / 2**30:.2f} GiB {LH._device_mem(device)}",
                flush=True,
            )

    # 3. Attach host Engram memmaps on active layers
    engram_count = 0
    for mod_name, mod in model.named_modules():
        if isinstance(mod, M.HostEngramEmbedding):
            lid = int(mod_name.split(".")[1]) if mod_name.startswith("layers.") else -1
            if lid in all_lids:
                mod.attach(reader.memmap(mod_name + ".weight"), reader.memmap(mod_name + ".scale"))
                engram_count += 1
    reader.close()

    stats = {
        "dense_params": dense_count,
        "dense_bf16_bytes_copied": dense_bytes,
        "dense_fp8_early": dense_fp8_early,
        "experts_loaded": loaded_experts,
        "moe_layers": len(moes),
        "fp4_resident_gib": round(fp4_bytes / 2**30, 3),
        "flushed_underflow_nibbles": flushed_total,
        "engram_tables": engram_count,
        "dense_s": round(t_dense - t_start, 2),
        "total_s": round(time.perf_counter() - t_start, 2),
    }
    if verbose:
        print(f"[ep4.fast_loader] complete: {stats} {LH._device_mem(device)}", flush=True)
    return stats
