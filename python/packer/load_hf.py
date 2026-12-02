"""Load DeepSeek-V4.1-Flash HF safetensors for offline weight packing.

Per rank: every dense tensor (dequantized to bf16 from the 32x32 ue8m0 block scales, exact), the embedding (bf16),
the head (fp32), and this rank's routed experts folded from FP4 into the FP8 banks by the convert/ workstream's
load_rank_experts (exact, one power-of-two scale per output row, stored values <= 192). The two Engram tables are not read at all: numpy memmaps over the safetensors files are attached
to the HostEngramEmbedding modules and rows are gathered on demand (page cache shared by the 8 processes).

Reading uses safe_open + get_tensor per tensor (one projection at a time; mmap, so the 8 ranks share the page cache)
and one pread per expert tensor, so host RAM stays at a few GiB per rank.
"""

import json
import os
import struct
import time

import numpy as np
import torch
from safetensors import safe_open

import sys


INDEX_FILE = "model.safetensors.index.json"


class HFReader:
    """name -> tensor over the sharded safetensors directory, with cached file handles and memmap access."""

    def __init__(self, ckpt_dir: str):
        self.dir = ckpt_dir
        with open(os.path.join(ckpt_dir, INDEX_FILE)) as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._handles: dict[str, object] = {}
        self._headers: dict[str, tuple[int, dict]] = {}

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def _handle(self, name: str):
        fn = self.weight_map[name]
        if fn not in self._handles:
            self._handles[fn] = safe_open(os.path.join(self.dir, fn), framework="pt", device="cpu")
        return self._handles[fn]

    def tensor(self, name: str) -> torch.Tensor:
        return self._handle(name).get_tensor(name)

    def shape(self, name: str):
        return tuple(self._handle(name).get_slice(name).get_shape())

    def header(self, fn: str) -> tuple[int, dict]:
        if fn not in self._headers:
            with open(os.path.join(self.dir, fn), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self._headers[fn] = (8 + n, json.loads(f.read(n)))
        return self._headers[fn]

    def memmap(self, name: str) -> np.memmap:
        """Read-only byte memmap of one tensor, shaped [rows, bytes_per_row]."""
        fn = self.weight_map[name]
        data_start, hdr = self.header(fn)
        meta = hdr[name]
        start, end = meta["data_offsets"]
        shape = meta["shape"]
        bytes_per_row = (end - start) // shape[0]
        return np.memmap(os.path.join(self.dir, fn), dtype=np.uint8, mode="r", offset=data_start + start, shape=(shape[0], bytes_per_row))

    def close(self):
        self._handles.clear()


def dequant_fp8_block(w: torch.Tensor, s: torch.Tensor, block: int = 32) -> torch.Tensor:
    """fp8 e4m3 [N, K] with ue8m0 scales [ceil(N/b), ceil(K/b)] -> bf16 (exact: 4-bit mantissas times powers of two)."""
    N, K = w.shape
    nb, kb = s.shape
    assert nb * block >= N and kb * block >= K, (w.shape, s.shape)
    sf = s.float() if s.dtype == torch.float8_e8m0fnu else torch.exp2(s.view(torch.uint8).float() - 127)
    out = w.float().view(nb, block, kb, block) * sf[:, None, :, None]
    return out.view(N, K).to(torch.bfloat16)


def _log(msg, verbose):
    if verbose:
        print(f"[load_hf] {msg}", flush=True)


def _device_mem(device) -> str:
    if device.type == "hpu":
        import habana_frameworks.torch as ht

        return f"hpu allocated {ht.hpu.memory_allocated() / 2**30:.2f} GiB, max {ht.hpu.max_memory_allocated() / 2**30:.2f} GiB"
    return ""


def load_model(model, ckpt_dir: str, verbose: bool = True, sync=None, expert_threads: int = 12, layers=None) -> dict:
    """Fill `model` (engine model.Transformer, already built on its device) from the HF checkpoint.

    Dense: every parameter by name; fp8 tensors (with a 32x32 ue8m0 `.scale`) are dequantized to bf16 on the CPU
    (exact) -- the HPU reads E4M3 codes above 240 as inf/NaN, so fp8 checkpoint bytes never go to the device as fp8.
    Experts: this rank's 48 per layer via convert/fp4_to_fp8.load_rank_experts (exact FP4 -> FP8 row fold, values
    <= 192), copied into the banks. Engram tables: memmaps attached on the host.
    `sync` (e.g. htcore.mark_step) runs after each layer's experts and every ~2 GiB of dense copies; `layers`
    restricts the expert load to those MoE layer ids (single-card checks)."""
    import model as M  # the engine's model module (rank / world_size globals)
    import fp4_to_fp8 as CV

    t_start = time.perf_counter()
    reader = HFReader(ckpt_dir)
    device = model.device
    stats = {"dense": 0, "dense_bytes": 0, "experts": 0, "missing": [], "expert_layers": []}
    sd_names = set()

    # ---- dense parameters, by name ----
    pending = 0
    for name, param in model.named_parameters():
        sd_names.add(name)
        if not reader.has(name):
            stats["missing"].append(name)
            continue
        t = reader.tensor(name)
        if t.dtype == torch.float8_e4m3fn:  # quant slot (dequant mode) or wo_a (bf16 in the reference)
            t = dequant_fp8_block(t, reader.tensor(name[: -len("weight")] + "scale"))
        t = t.to(param.dtype)
        assert t.shape == param.shape, (name, t.shape, param.shape)
        param.data.copy_(t)
        stats["dense"] += 1
        stats["dense_bytes"] += param.numel() * param.element_size()
        pending += param.numel() * param.element_size()
        if sync is not None and pending > 2 << 30:
            sync()
            pending = 0
    if sync is not None:
        sync()
    t_dense = time.perf_counter()
    stats["dense_s"] = t_dense - t_start
    _log(f"dense params: {stats['dense']} ({stats['dense_bytes'] / 2**30:.2f} GiB on device) in {stats['dense_s']:.1f}s, "
         f"{len(stats['missing'])} missing {_device_mem(device)}", verbose)
    if stats["missing"]:
        _log(f"missing (first 10): {stats['missing'][:10]}", verbose)

    # ---- routed experts: this rank's slice per MoE layer ----
    read_s = conv_s = 0.0
    moes = [(n_, m_) for n_, m_ in model.named_modules() if isinstance(m_, M.MoE) and (layers is None or m_.layer_id in layers)]
    done = set()
    if device.type == "hpu" and os.environ.get("DSV41_DEVICE_FOLD", "1") == "1" and moes:
        done = _load_experts_device_fold(moes, device, stats, verbose)
    for mod_name, mod in moes:
        if mod_name in done:
            continue
        t0 = time.perf_counter()
        assert mod.w13_bank.dtype == torch.float8_e4m3fn, "expert banks must be fp8 (expert_dtype fp4)"
        world = mod.n_routed_experts // mod.n_local_experts
        if mod_name.startswith("mtp."):  # DSpark stages: mtp.<i>.ffn.experts.<e>, 128 experts (not in load_rank_experts)
            d = load_prefixed_experts(mod_name + ".experts.", mod.experts_start_idx, mod.n_local_experts, expert_threads)
        else:
            d = CV.load_rank_experts(mod.layer_id, mod.experts_start_idx // mod.n_local_experts, world, threads=expert_threads)
        assert d["experts_min"] == mod.experts_start_idx and d["experts_max"] == mod.experts_end_idx - 1, (mod_name, d["experts_min"])
        if mod_name.startswith("mtp."):
            # drafter experts: an inexact fold changes draft quality only (verification keeps the output exact)
            if d["inexact_experts"]:
                stats.setdefault("mtp_inexact", {})[mod_name] = d["inexact_detail"]
                _log(f"{mod_name}: inexact FP8 fold for experts {d['inexact_detail']}", verbose)
        else:
            assert not d["inexact_experts"], (mod_name, d["inexact_experts"])  # the fold must be lossless
        mod.w13_bank.copy_(d["w13"])
        mod.w2_bank.copy_(d["w2"])
        mod.s13.copy_(d["w13_scale"])
        mod.s2.copy_(d["w2_scale"])
        del d["w13"], d["w2"]
        if sync is not None:
            sync()
        read_s += d["timing"]["read_thread_s"]
        conv_s += d["timing"]["convert_thread_s"]
        stats["experts"] += mod.n_local_experts
        stats["expert_layers"].append(mod.layer_id)
        _log(f"{mod_name}: experts [{mod.experts_start_idx}, {mod.experts_end_idx}) in {time.perf_counter() - t0:.1f}s "
             f"(fold {d['timing']['wall_s']:.1f}s)", verbose and (mod.layer_id % 10 == 0))
    t_exp = time.perf_counter()
    stats["experts_s"] = t_exp - t_dense
    stats["expert_read_thread_s"], stats["expert_convert_thread_s"] = read_s, conv_s
    _log(f"experts: {stats['experts']} loaded in {stats['experts_s']:.1f}s {_device_mem(device)}", verbose)

    # ---- Engram tables: memmaps on the host ----
    stats["engram_tables"] = attach_engram_tables(model, reader)
    unused = [n for n in reader.weight_map if n not in sd_names and ".experts." not in n and "engram.embed" not in n
              and not n.startswith(("vision.", "aligner.", "image_"))
              and not (n.startswith("mtp.") and not any(k.startswith("mtp.") for k in sd_names))]
    unused = [n for n in unused if not n.endswith(".scale") or n[: -len(".scale")] + ".weight" not in sd_names]
    stats["unused"] = unused
    stats["load_time_s"] = time.perf_counter() - t_start
    _log(f"done in {stats['load_time_s']:.1f}s; engram tables {stats['engram_tables']}; {len(unused)} unexpected unused "
         f"checkpoint tensors {unused[:5]} {_device_mem(device)}", verbose)
    return stats


def _bind_banks(mod, d):
    """Make the folded device tensors the module's banks (replacing the never-touched preallocated buffers, whose
    lazy allocation then never happens)."""
    mod._buffers["w13_bank"], mod._buffers["w2_bank"] = d["w13"], d["w2"]
    mod._buffers["s13"], mod._buffers["s2"] = d["w13_scale"], d["w2_scale"]
    mod._lists = None


def _fp4_use_fast() -> bool:
    fast_env = os.environ.get("DSV41_EXPERTS_FP4_FAST", "0").strip().lower()
    if fast_env not in ("", "0", "off"):
        return True
    return os.environ.get("DSV41_EXPERTS_FP4", "").strip().lower().startswith("fast")


def _fp4_layers(main) -> set:
    """DSV41_EXPERTS_FP4=1 (or DSV41_EXPERTS_FP4_FAST=1 / DSV41_EXPERTS_FP4=fast[:...]): every backbone MoE layer on the fused FP8 path keeps
    its experts in FP4 (experts_fp4/fast/routed_sram.py when fast is enabled, else experts_fp4/resident.py); the exact layers (38/39,
    unless DSV41_EXPERTS_FP4_EXACT=1) and the DSpark stages keep the folded FP8 banks. Off (unset or 0): none."""
    raw = os.environ.get("DSV41_EXPERTS_FP4", "").strip()
    if raw.lower().startswith("fast"):
        spec = raw[4:].lstrip(":").strip() or "all"
    elif raw.lower() in ("", "0", "off"):
        fast_spec = os.environ.get("DSV41_EXPERTS_FP4_FAST", "0").strip()
        if fast_spec.lower() in ("", "0", "off"):
            return set()
        spec = "all" if fast_spec == "1" else fast_spec
    else:
        spec = "all" if raw == "1" else raw
    allow_exact = os.environ.get("DSV41_EXPERTS_FP4_EXACT", "0").strip() == "1"
    fast = set(main.keys()) if allow_exact else {L for L, (n, m) in main.items() if m.expert_path() == "fp8"}
    if spec.lower() in ("1", "all"):
        return fast
    want = set()            # a list of layers and ranges, e.g. 0-11 or 0-5,20: the memory each frees against the expansion it costs
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        want |= set(range(int(a), int(b or a) + 1))
    if not want <= fast:
        raise ValueError(f"DSV41_EXPERTS_FP4={raw or spec!r}: layers {sorted(want - fast)} are not on the fused FP8 path")
    return want


def _load_experts_device_fold(moes, device, stats, verbose) -> set:
    """loader/fold_device.py (bit-identical to load_rank_experts, ~10-12 s for a rank's 40 layers on its card):
    backbone layers through load_all_rank_experts_on_device, DSpark stages one by one (prefix mtp.N.ffn.experts.,
    128 experts); a stage that is not exactly foldable (FoldWindowError: mtp.2 on rank 0) is left to the CPU path."""
    import fold_device as FD

    t0 = time.perf_counter()
    done = set()
    main = {m.layer_id: (n, m) for n, m in moes if not n.startswith("mtp.")}
    if main:
        any_mod = next(iter(main.values()))[1]
        world = any_mod.n_routed_experts // any_mod.n_local_experts
        rank = any_mod.experts_start_idx // any_mod.n_local_experts

        fp4 = _fp4_layers(main)
        use_fast_fp4 = _fp4_use_fast()

        def on_layer(L, d):
            n, m = main[L]
            assert d["experts_min"] == m.experts_start_idx, (n, d["experts_min"])
            if L in fp4:    # DSV41_EXPERTS_FP4[_FAST]: keep the FP4 codes, the fold only gives the row scales (and its exact-window check)
                sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                if use_fast_fp4:
                    from experts_fp4.fast.routed_sram import FastResident
                    m.fp4 = FastResident.from_fold(L, rank, device, d, world=world)
                else:
                    from experts_fp4 import resident as RS
                    m.fp4 = RS.from_fold(L, rank, device, d, world=world)
                for k in ("w13", "w2"):     # in place: the loader keeps every layer's dict until it returns
                    d[k] = torch.empty(0, dtype=d[k].dtype, device=device)
                stats["fp4_resident_bytes"] = stats.get("fp4_resident_bytes", 0) + m.fp4.nbytes()
            _bind_banks(m, d)
            done.add(n)

        FD.load_all_rank_experts_on_device(rank, device, world=world, layers=sorted(main), on_layer=on_layer)
    for n, m in moes:
        if not n.startswith("mtp."):
            continue
        world = m.n_routed_experts // m.n_local_experts
        try:
            d = FD.fold_rank_experts_on_device(None, m.experts_start_idx // m.n_local_experts, device, world=world,
                                               prefix=n + ".experts.", n_global=m.n_routed_experts)
        except FD.FoldWindowError as exc:
            _log(f"{n}: device fold not exact ({exc}); CPU path", verbose)
            continue
        _bind_banks(m, d)
        done.add(n)
    stats["experts"] += sum(m.n_local_experts for n, m in moes if n in done)
    stats["expert_layers"] += sorted(m.layer_id for n, m in moes if n in done)
    stats["device_fold_s"] = time.perf_counter() - t0
    _log(f"device fold: {len(done)} MoE layers in {stats['device_fold_s']:.1f}s {_device_mem(device)}", verbose)
    return done


def load_prefixed_experts(prefix: str, e0: int, n: int, threads: int = 12) -> dict:
    """Experts prefix+{e0..e0+n-1} folded FP4 -> FP8 exactly like convert/fp4_to_fp8.convert_expert (fold_int, one
    power-of-two scale per output row, Gaudi2 max 240), in load_rank_experts' output format."""
    from concurrent.futures import ThreadPoolExecutor

    import fp4_to_fp8 as CV

    t0 = time.perf_counter()

    def work(i):
        fd = {}
        raw = {w: (CV.read_tensor(f"{prefix}{e0 + i}.{w}.weight", fd), CV.read_tensor(f"{prefix}{e0 + i}.{w}.scale", fd))
               for w in ("w1", "w3", "w2")}
        for f in fd.values():
            os.close(f)
        q13, s13, ex13 = CV.fold_int(np.concatenate([raw["w1"][0], raw["w3"][0]]), np.concatenate([raw["w1"][1], raw["w3"][1]]))
        q2, s2, ex2 = CV.fold_int(*raw["w2"])
        detail = None
        if not (ex13 and ex2):  # how inexact: elements that differ from the exact FP4 value, worst relative error
            w13 = torch.cat([CV.dequantize(*raw["w1"]), CV.dequantize(*raw["w3"])])
            detail = {}
            for nm, ref, q, sc in (("w13", w13, q13, s13), ("w2", CV.dequantize(*raw["w2"]), q2, s2)):
                got = q.float() * sc[:, None]
                bad = got != ref
                rel = ((got - ref).abs() / ref.abs().clamp_min(1e-30))[bad]
                detail[nm] = dict(n_inexact=int(bad.sum()), of=bad.numel(), max_abs_err=float((got - ref).abs().max()),
                                  max_rel_err_inexact=float(rel.max()) if rel.numel() else 0.0)
        return q13, s13, q2, s2, ex13 and ex2, detail

    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(work, range(n)))
    return dict(w13=torch.stack([r[0] for r in res]), w13_scale=torch.stack([r[1] for r in res]),
                w2=torch.stack([r[2] for r in res]), w2_scale=torch.stack([r[3] for r in res]),
                experts_min=e0, experts_max=e0 + n - 1, inexact_experts=[e0 + i for i, r in enumerate(res) if not r[4]],
                inexact_detail={e0 + i: r[5] for i, r in enumerate(res) if not r[4]},
                timing=dict(wall_s=time.perf_counter() - t0, read_thread_s=0.0, convert_thread_s=0.0))


def attach_engram_tables(model, reader: HFReader) -> int:
    import model as M

    n = 0
    for mod_name, mod in model.named_modules():
        if isinstance(mod, M.HostEngramEmbedding):
            table = reader.memmap(mod_name + ".weight")
            scale = reader.memmap(mod_name + ".scale")
            assert table.shape == (mod.num_embeddings, mod.dim), (table.shape, mod.num_embeddings, mod.dim)
            assert scale.shape == (mod.num_embeddings, mod.dim // mod.block_size), scale.shape
            mod.attach(table, scale)
            n += 1
    return n


def model_args_from_checkpoint(ckpt_dir: str, **overrides):
    """ModelArgs from inference/config.json next to the checkpoint, with overrides (max_batch_size, ...)."""
    import model as M

    with open(os.path.join(ckpt_dir, "inference", "config.json")) as f:
        cfg = json.load(f)
    cfg["vision_n_layers"] = 0  # text only: no ViT/aligner on the device, no VL routing bias
    cfg.update(overrides)
    return M.ModelArgs(**cfg)
