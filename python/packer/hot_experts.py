"""Hot-Expert TP4 Channel-Split Replication (`ep4/hot_experts.py`) for `C1/C4` EP4 Skew Relief.

In `TP4+EP4`, each card holds 96 full routed experts (`I = 2304`) and `~9-15 GiB` of free HBM.
At `C1 (N=6, K=6 -> 36 routes)`, EP4 routing skew causes the straggler card to execute `~1.52x`
the mean number of unique experts while the other 3 cards stall at `world_reduce`.

This module replicates the top-`R` (`R = 16, 24, 32`) hottest routed experts per layer 4-way
channel-split across all 4 cards along `I = 2304 = 512 + 512 + 512 + 768` (every slice is an
exact multiple of `256` -> natively supported by `libfp4f.so`'s dynamic `rgemv`/`swiglu` kernels
with ZERO padding and ZERO weight requantization!):
  - Layer `l`: rank `l % 4` holds `I_card = 768` (`3 * 256`); the other 3 ranks hold `I_card = 512` (`2 * 256`).
  - HBM cost: `R=16 -> 2.817 GiB`, `R=24 -> 4.225 GiB`, `R=32 -> 5.633 GiB` per card (exact symmetry across ranks).
  - Zero extra collectives: `y_cold + y_hot` sums into the layer's existing `world_reduce` (including overlapped
    `SingleLayoutTP` `tp._pending_shared` single-collective fusion!).
  - Default `max_hot_rows = 24` (matches `EP4_RGEMV_MAX_ROWS=24`, i.e., `C1` & `C4`), leaving `C8/C16/C32`
    on `47.2 MiB RMW-SRAM MoE` (`SramMoeEngine`) and prefill on `FullSramMoeEngine` / tiled FP8 untouched.
  - Safe `(E_global + 1,)` `hmap` with in-range guard so `SENTINEL_EXPERT = 1 << 20` and `-1` never read OOB
    or falsely alias expert `0`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from packer import routed_sram as RS_FP4

DEFAULT_HOT_MAX_ROWS = 24
DEFAULT_BROADCAST_BATCH = 8


def tp4_channel_slice(layer_idx: int, rank: int, world_size: int = 4, inter_dim: int = 2304) -> tuple[int, int]:
    """Return `(c0, c1)` exact 256-aligned channel slice for `(layer_idx, rank)` partitioning `inter_dim=2304`."""
    assert world_size == 4 and inter_dim == 2304, f"Expected world_size=4, inter_dim=2304 (got {world_size}, {inter_dim})"
    big_rank = layer_idx % 4
    widths = [768 if r == big_rank else 512 for r in range(4)]
    c0 = sum(widths[:rank])
    return c0, c0 + widths[rank]


def slice_expert_fp4(fp4: RS_FP4.FastResident, local_e: int, c0: int, c1: int) -> tuple[torch.Tensor, ...]:
    """Zero-requantization exact slice of one local expert's FP4 tensors along intermediate channels `[c0:c1]`."""
    I = fp4.pk13.size(1) // 2
    I_c = c1 - c0
    assert c0 % 256 == 0 and c1 % 256 == 0 and I % 256 == 0

    pk13_e = fp4.pk13[local_e]  # [2*I, H/2]
    st13_e = fp4.st13[local_e]  # [2*I//32, 1, NV_H*256]
    rs13_e = fp4.rs13[local_e]  # [2*I]

    pk13_s = torch.cat([pk13_e[c0:c1], pk13_e[I + c0 : I + c1]], dim=0).contiguous()
    st13_s = torch.cat([st13_e[c0 // 32 : c1 // 32], st13_e[(I + c0) // 32 : (I + c1) // 32]], dim=0).contiguous()
    rs13_s = torch.cat([rs13_e[c0:c1], rs13_e[I + c0 : I + c1]], dim=0).contiguous()

    pk2_e = fp4.pk2[local_e]  # [H, I/2]
    st2_e = fp4.st2[local_e]  # [H//32, 1, (I//256)*256]
    rs2_e = fp4.rs2[local_e]  # [H]

    H_blocks = st2_e.size(0)
    nv_full = I // 256
    nv_c = I_c // 256
    pk2_s = pk2_e[:, c0 // 2 : c1 // 2].contiguous()
    st2_s = st2_e.view(H_blocks, 1, nv_full, 256)[:, :, c0 // 256 : c1 // 256, :].reshape(H_blocks, 1, nv_c * 256).contiguous()
    rs2_s = rs2_e.contiguous()
    return pk13_s, st13_s, rs13_s, pk2_s, st2_s, rs2_s


def _slice_batch_fp4(
    b_pk13: torch.Tensor,
    b_st13: torch.Tensor,
    b_rs13: torch.Tensor,
    b_pk2: torch.Tensor,
    b_st2: torch.Tensor,
    b_rs2: torch.Tensor,
    c0: int,
    c1: int,
) -> tuple[torch.Tensor, ...]:
    """Vectorized zero-requantization slice of a batch of `M` experts along `[c0:c1]`."""
    M = b_pk13.size(0)
    I = b_pk13.size(1) // 2
    I_c = c1 - c0
    assert c0 % 256 == 0 and c1 % 256 == 0 and I % 256 == 0

    pk13_s = torch.cat([b_pk13[:, c0:c1], b_pk13[:, I + c0 : I + c1]], dim=1).contiguous()
    st13_s = torch.cat(
        [b_st13[:, c0 // 32 : c1 // 32], b_st13[:, (I + c0) // 32 : (I + c1) // 32]], dim=1
    ).contiguous()
    rs13_s = torch.cat([b_rs13[:, c0:c1], b_rs13[:, I + c0 : I + c1]], dim=1).contiguous()

    H_blocks = b_st2.size(1)
    nv_full = I // 256
    nv_c = I_c // 256
    pk2_s = b_pk2[:, :, c0 // 2 : c1 // 2].contiguous()
    st2_s = (
        b_st2.view(M, H_blocks, 1, nv_full, 256)[:, :, :, c0 // 256 : c1 // 256, :]
        .reshape(M, H_blocks, 1, nv_c * 256)
        .contiguous()
    )
    rs2_s = b_rs2.contiguous()
    return pk13_s, st13_s, rs13_s, pk2_s, st2_s, rs2_s


def hot_tp4_route_indices(
    idx_all: torch.Tensor,
    hmap: torch.Tensor,
    e_global: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamo-clean OOB-safe & negative-safe split of `idx_all` into `(idx_hot, idx_cold)`.

    `hmap` must have shape `(e_global + 1,)` with `hmap[e_global] == -1`.
    Any out-of-range index (including `SENTINEL_EXPERT = 1 << 20` or `-1`) maps strictly to
    `hmap[e_global] == -1` without out-of-bounds memory access or falsely aliasing expert `0`.
    """
    flat = idx_all.reshape(-1)
    in_range = (flat >= 0) & (flat < e_global)
    safe_idx = torch.where(in_range, flat, torch.full_like(flat, e_global)).to(torch.int32)
    idx_hot = hmap.index_select(0, safe_idx).view_as(idx_all)
    is_hot = idx_hot >= 0
    idx_cold = torch.where(is_hot, torch.full_like(idx_all, -1), idx_all)
    return idx_hot, idx_cold


def select_hot_experts_from_gate_bias(model, top_r: int) -> dict[int, list[int]]:
    """Fallback selector: top-`R` experts per backbone layer from router `gate.bias`."""
    hot: dict[int, list[int]] = {}
    for li, blk in enumerate(model.layers):
        g = getattr(getattr(blk, "ffn", None), "gate", None)
        if g is None or getattr(g, "bias", None) is None:
            continue
        b = g.bias.detach().float().cpu()
        _, idx = torch.topk(b, k=min(int(top_r), b.numel()), largest=True, sorted=True)
        hot[li] = [int(x) for x in idx.tolist()]
    return hot


def load_hot_experts_profile(
    profile_path: str | Path,
    top_r: int,
    n_layers: int | None = None,
    e_global: int | None = None,
) -> dict[int, list[int]]:
    """Load empirical per-layer hot-expert rankings from JSON.

    Supported JSON schemas:
      - `{"0": [e0, e1, ...], "1": [...], ...}` (layer index -> ordered expert IDs)
      - `{"hot_ids": {"0": [...], ...}}` or `{"layers": {"0": [...], ...}}`
      - `{"expert_hits": [[c0, c1, ...], ...]}` (raw `[n_layers, E_global]` count matrix from `HotExpertMonitor`)
    """
    data = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "expert_hits" in data:
        hits = torch.as_tensor(data["expert_hits"], dtype=torch.int64)
        hot: dict[int, list[int]] = {}
        L = hits.size(0) if n_layers is None else min(int(n_layers), hits.size(0))
        E = hits.size(1) if e_global is None else min(int(e_global), hits.size(1))
        for li in range(L):
            _, idx = torch.topk(hits[li, :E], k=min(int(top_r), E), largest=True, sorted=True)
            hot[li] = [int(x) for x in idx.tolist()]
        return hot

    raw_map = data
    if isinstance(data, dict):
        if isinstance(data.get("hot_ids"), dict):
            raw_map = data["hot_ids"]
        elif isinstance(data.get("layers"), dict):
            raw_map = data["layers"]

    if not isinstance(raw_map, dict):
        raise ValueError(f"Unsupported hot-expert profile JSON schema in {profile_path}")

    hot = {}
    for k, v in raw_map.items():
        if not str(k).isdigit():
            continue
        li = int(k)
        if n_layers is not None and not (0 <= li < n_layers):
            continue
        seen: set[int] = set()
        picked: list[int] = []
        for x in v:
            ex = int(x)
            if e_global is not None and not (0 <= ex < e_global):
                continue
            if ex not in seen:
                seen.add(ex)
                picked.append(ex)
                if len(picked) >= int(top_r):
                    break
        if picked:
            hot[li] = picked
    return hot


def resolve_hot_experts(
    model,
    top_r: int,
    profile_path: str | Path | None = None,
) -> tuple[dict[int, list[int]], str]:
    """Resolve per-layer hot experts deterministically across ranks: JSON profile (`EP4_HOT_TP4_PROFILE`) -> `gate.bias`."""
    prof = str(profile_path).strip() if profile_path is not None else os.environ.get("EP4_HOT_TP4_PROFILE", "").strip()
    n_layers = len(getattr(model, "layers", ()))
    e_global = int(getattr(getattr(model, "args", None), "n_routed_experts", 384))
    if prof and Path(prof).is_file():
        return load_hot_experts_profile(prof, top_r=top_r, n_layers=n_layers, e_global=e_global), f"profile:{prof}"
    return select_hot_experts_from_gate_bias(model, top_r=top_r), "gate_bias"


def profile_hot_experts_empirical(
    model, M, OP, pool_ctx, tokenizer, prompts: list[str], top_r: int, steps_per_prompt: int = 16
) -> dict[int, list[int]]:
    """Empirically profile routed expert hit counts across real prompts (code + prose) to pick true top-`R` hot experts."""
    E_global = model.args.n_routed_experts
    counts = {li: torch.zeros(E_global, dtype=torch.int64) for li in range(len(model.layers))}

    orig_routed = M.MoE._routed_fp8

    def _counting_routed(self, x_fp8, x_scale, w_all, idx_all):
        lid = getattr(self, "_ep4_layer_id", -1)
        if lid in counts:
            flat = idx_all.detach().cpu().reshape(-1).to(torch.long)
            valid = flat[(flat >= 0) & (flat < E_global)]
            if valid.numel() > 0:
                counts[lid].scatter_add_(0, valid, torch.ones_like(valid))
        return orig_routed(self, x_fp8, x_scale, w_all, idx_all)

    for li, blk in enumerate(model.layers):
        if getattr(blk, "ffn", None) is not None:
            blk.ffn._ep4_layer_id = li

    M.MoE._routed_fp8 = _counting_routed
    try:
        with torch.no_grad():
            for text in prompts:
                toks = tokenizer.encode(text)[:256]
                for blk in model.layers:
                    a = blk.attn
                    a.window_kv_cache[:1].zero_()
                    cmp = getattr(a, "compressor", None)
                    if cmp is not None and cmp.compress_ratio > 1:
                        cmp.kv_state[:1].zero_()
                        cmp.score_state[:1].zero_()
                if model.engram_hash is not None:
                    model.engram_hash.cache[:1].zero_()
                pool_ctx.begin_forward()
                _, lg, _ = OP.forward_at(model, torch.tensor([toks], dtype=torch.long), 0, fresh=True, full_logits=False, tier=17408)
                tok = int(lg[0].argmax(-1).item())
                pos = len(toks)
                for _ in range(steps_per_prompt):
                    pool_ctx.begin_forward()
                    _, lg, _ = model(torch.tensor([[tok]], dtype=torch.long), torch.tensor([pos], dtype=torch.long))
                    tok = int(lg[0, -1].argmax(-1).item())
                    pos += 1
                if model.device.type == "hpu":
                    torch.hpu.synchronize()
    finally:
        M.MoE._routed_fp8 = orig_routed

    hot: dict[int, list[int]] = {}
    for li, c in counts.items():
        _, idx = torch.topk(c, k=min(top_r, E_global), largest=True, sorted=True)
        hot[li] = [int(x) for x in idx.tolist()]
    return hot


def install_hot_tp4_banks_only(
    model,
    hot_ids_per_layer: dict[int, list[int]],
    rank: int,
    world_size: int = 4,
    max_hot_rows: int = DEFAULT_HOT_MAX_ROWS,
    batch_m: int = DEFAULT_BROADCAST_BATCH,
) -> dict:
    """Broadcast & attach 4-way channel-split (`512/512/512/768`) FP4 hot-expert banks WITHOUT mutating `M.MoE._routed_fp8`.

    Uses batched per-layer `dist.broadcast` (chunked by `batch_m` experts to bound temp HBM `<= 144 MiB` and
    cut 40-layer install from 23,040 sequential P2P ops to `< 1 s`) and installs an `(E_global + 1,)` OOB-safe `hmap`.
    Designed for the TP4+EP4 engine so prefill graphs compiled before hot-bank install are NEVER invalidated by Dynamo!
    """
    dev = model.device
    is_hpu = dev.type == "hpu"
    use_dist = world_size > 1 and dist.is_initialized()
    E_global = int(model.args.n_routed_experts)
    H = int(model.args.dim)
    I_full = int(model.args.moe_inter_dim)
    e_per_rank = E_global // world_size
    total_bytes = 0
    layers_installed = 0
    bcast_calls = 0

    with torch.no_grad():
        for li, blk in enumerate(model.layers):
            ffn = getattr(blk, "ffn", None)
            fp4 = getattr(ffn, "fp4", None) if ffn is not None else None
            if fp4 is None or li not in hot_ids_per_layer or not hot_ids_per_layer[li]:
                continue
            hot_ids = [int(x) for x in hot_ids_per_layer[li]]
            R = len(hot_ids)
            c0, c1 = tp4_channel_slice(li, rank, world_size=world_size, inter_dim=I_full)
            I_c = c1 - c0

            pk13_buf = torch.empty((R, 2 * I_c, H // 2), dtype=torch.uint8, device=dev)
            st13_buf = torch.empty((R, (2 * I_c) // 32, 1, (H // 256) * 256), dtype=torch.uint8, device=dev)
            rs13_buf = torch.empty((R, 2 * I_c), dtype=torch.float32, device=dev)
            pk2_buf = torch.empty((R, H, I_c // 2), dtype=torch.uint8, device=dev)
            st2_buf = torch.empty((R, H // 32, 1, (I_c // 256) * 256), dtype=torch.uint8, device=dev)
            rs2_buf = torch.empty((R, H), dtype=torch.float32, device=dev)

            # Group hot experts by owning EP4 rank and broadcast in contiguous `batch_m` batches!
            for owner in range(world_size):
                owner_pairs = [
                    (hi, ge - owner * e_per_rank)
                    for hi, ge in enumerate(hot_ids)
                    if (ge // e_per_rank) == owner
                ]
                if not owner_pairs:
                    continue
                for b0 in range(0, len(owner_pairs), max(1, int(batch_m))):
                    chunk = owner_pairs[b0 : b0 + max(1, int(batch_m))]
                    M_c = len(chunk)
                    his = [p[0] for p in chunk]
                    les = [p[1] for p in chunk]

                    if not use_dist:
                        for hi, le in chunk:
                            s = slice_expert_fp4(fp4, le, c0, c1)
                            pk13_buf[hi].copy_(s[0])
                            st13_buf[hi].copy_(s[1])
                            rs13_buf[hi].copy_(s[2])
                            pk2_buf[hi].copy_(s[3])
                            st2_buf[hi].copy_(s[4])
                            rs2_buf[hi].copy_(s[5])
                        continue

                    if rank == owner:
                        le_idx = torch.tensor(les, dtype=torch.long, device=dev)
                        b_pk13 = fp4.pk13.index_select(0, le_idx).contiguous()
                        b_st13 = fp4.st13.index_select(0, le_idx).contiguous()
                        b_rs13 = fp4.rs13.index_select(0, le_idx).contiguous()
                        b_pk2 = fp4.pk2.index_select(0, le_idx).contiguous()
                        b_st2 = fp4.st2.index_select(0, le_idx).contiguous()
                        b_rs2 = fp4.rs2.index_select(0, le_idx).contiguous()
                    else:
                        b_pk13 = torch.empty((M_c, 2 * I_full, H // 2), dtype=torch.uint8, device=dev)
                        b_st13 = torch.empty((M_c, (2 * I_full) // 32, 1, (H // 256) * 256), dtype=torch.uint8, device=dev)
                        b_rs13 = torch.empty((M_c, 2 * I_full), dtype=torch.float32, device=dev)
                        b_pk2 = torch.empty((M_c, H, I_full // 2), dtype=torch.uint8, device=dev)
                        b_st2 = torch.empty((M_c, H // 32, 1, (I_full // 256) * 256), dtype=torch.uint8, device=dev)
                        b_rs2 = torch.empty((M_c, H), dtype=torch.float32, device=dev)

                    for t_b in (b_pk13, b_st13, b_rs13, b_pk2, b_st2, b_rs2):
                        dist.broadcast(t_b, src=owner)
                        bcast_calls += 1

                    s_batch = _slice_batch_fp4(b_pk13, b_st13, b_rs13, b_pk2, b_st2, b_rs2, c0, c1)
                    hi_idx = torch.tensor(his, dtype=torch.long, device=dev)
                    pk13_buf.index_copy_(0, hi_idx, s_batch[0])
                    st13_buf.index_copy_(0, hi_idx, s_batch[1])
                    rs13_buf.index_copy_(0, hi_idx, s_batch[2])
                    pk2_buf.index_copy_(0, hi_idx, s_batch[3])
                    st2_buf.index_copy_(0, hi_idx, s_batch[4])
                    rs2_buf.index_copy_(0, hi_idx, s_batch[5])
                    del b_pk13, b_st13, b_rs13, b_pk2, b_st2, b_rs2, s_batch

            hot_fp4 = RS_FP4.FastResident(
                pk13_buf.contiguous(), st13_buf.contiguous(), rs13_buf.contiguous(),
                pk2_buf.contiguous(), st2_buf.contiguous(), rs2_buf.contiguous(),
                start=0,
            )
            # `(E_global + 1,)` map with sentinel slot `hmap[E_global] = -1` (eliminates SENTINEL_EXPERT OOB!)
            hmap = torch.full((E_global + 1,), -1, dtype=torch.int32, device=dev)
            for hi, ge in enumerate(hot_ids):
                hmap[ge] = hi

            ffn._ep4_hot_fp4 = hot_fp4
            ffn._ep4_hot_map = hmap
            ffn._ep4_hot_max_rows = int(max_hot_rows)
            ffn._ep4_hot_e_global = E_global
            total_bytes += sum(
                t.numel() * t.element_size()
                for t in (pk13_buf, st13_buf, rs13_buf, pk2_buf, st2_buf, rs2_buf, hmap)
            )
            layers_installed += 1
            if is_hpu:
                torch.hpu.synchronize()

    if use_dist:
        dist.barrier()

    return {
        "layers_installed": layers_installed,
        "top_r": len(next(iter(hot_ids_per_layer.values()))) if hot_ids_per_layer else 0,
        "max_hot_rows": int(max_hot_rows),
        "hbm_gib_per_card": round(total_bytes / 2**30, 3),
        "broadcast_calls": bcast_calls,
    }


def install_hot_tp4_experts(
    model,
    M,
    hot_ids_per_layer: dict[int, list[int]],
    rank: int,
    world_size: int = 4,
    max_hot_rows: int = DEFAULT_HOT_MAX_ROWS,
) -> dict:
    """Broadcast & install 4-way channel-split (`512/512/512/768`) FP4 hot-expert banks + `_routed_fp8` wrapper."""
    info = install_hot_tp4_banks_only(
        model,
        hot_ids_per_layer=hot_ids_per_layer,
        rank=rank,
        world_size=world_size,
        max_hot_rows=max_hot_rows,
    )

    # Wrap M.MoE._routed_fp8 to dispatch hot experts to hot_fp4 (TP4 0-skew) and cold experts to fp4 (EP4)!
    prev_routed = M.MoE._routed_fp8
    if not getattr(prev_routed, "_ep4_hot_tp4", False):
        def _hot_tp4_routed(self, x_fp8, x_scale, w_all, idx_all):
            hfp4 = getattr(self, "_ep4_hot_fp4", None)
            if hfp4 is not None and x_fp8.size(0) <= self._ep4_hot_max_rows and x_fp8.device.type in ("hpu", "meta"):
                hmap = self._ep4_hot_map
                e_lim = int(getattr(self, "_ep4_hot_e_global", self.n_routed_experts))
                idx_hot, idx_cold = hot_tp4_route_indices(idx_all, hmap, e_lim)
                lim = float(getattr(self, "swiglu_limit", 0.0) or 0.0)
                y_cold = self.fp4.routed_moe_fp4(x_fp8, x_scale, idx_cold, w_all, self.s13, self.s2, swiglu_limit=lim)
                y_hot = hfp4.routed_moe_fp4(x_fp8, x_scale, idx_hot.to(idx_all.dtype), w_all, None, None, swiglu_limit=lim)
                return y_cold + y_hot
            return prev_routed(self, x_fp8, x_scale, w_all, idx_all)

        _hot_tp4_routed._ep4_hot_tp4 = True
        _hot_tp4_routed._fp4_rgemv_on = True
        _hot_tp4_routed._fp4_prev = prev_routed
        M.MoE._routed_fp8 = _hot_tp4_routed

    return info
