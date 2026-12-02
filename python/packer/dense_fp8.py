"""FP8-resident dense projections for DeepSeek-V4.1-Flash on Gaudi2.

The checkpoint stores the dense projections (wq_a, wkv, wq_b, indexer wq_b, wo_a, wo_b, shared w1/w3/w2, engram wkv)
as OCP F8_E4M3 codes with one ue8m0 (power-of-two) scale per 32x32 block; the reference dequantizes them and rounds
every activation in front of them to E4M3 with one power-of-two scale per 32 elements (act_quant, ue8m0).

Two facts make an FP8 path that is (almost) the reference arithmetic:
  1. E4M3 grids under different power-of-two scales coincide in the normal range: q * 2^a is representable under the
     scale 2^b (b >= a) iff the shifted value is still normal (>= 2^-6) or lands on the subnormal grid (multiples of
     2^-9). So the 160 K-block scales of a weight row fold into ONE power-of-two row scale wherever no small element
     drops below the subnormal grid (fold_weight measures it; the stored values are re-encoded <= 240 because Gaudi2
     reads E4M3 codes >= 0x78 (256) as inf/NaN and one such code makes a whole GEMM NaN).
  2. Likewise, rounding an activation row to E4M3 with ONE power-of-two scale (amax/240 rounded up) gives exactly the
     reference's per-32 rounding for every element >= 2^-6 * row scale (~ row amax / 3840); only smaller elements
     round on the coarser subnormal grid (absolute error <= 2^-10 * row scale).
Then y[m, n] = (sum_k xq[m, k] wq[n, k]) * sx[m] * sw[n] with fp32 accumulation on the MME = the reference GEMM up to
accumulation order and those tiny elements. Powers of two commute with the bf16 output rounding, so the two scales
can be applied after the GEMM without any extra rounding.

API (engine side):
  fold_weight(w_fp8, scale_e8m0)            -> FP8Weight (CPU, at load; exact where stats say so)
  to_device(fw, dev)                        -> FP8Weight on the HPU
  cat_rows([fw...])                         -> one FP8Weight for fused shared-input projections (wq_a|wkv, w1|w3, ...)
  quant_act(x)                              -> (xq fp8 [M, K], sx fp32 [M, 1])   (replaces the bf16 act round trip)
  linear(x, fw) / linear_q(xq, sx, fw)      -> bf16 [M, N]                       (replaces aq(x) @ W_bf16.t())
  grouped_linear(xg, fw)                    -> wo_a: xg [M, G, Kg] against fw.w [G, Ng, Kg] -> [M, G, Ng]
  prepare_fast(model, reader)               -> fast_decode blocks get _fd["f8"] = {qa_kv, qb, wo_a, wo_b, w13, w2}
See RESULTS.md for exactness, speed and the variant choice (VARIANT below).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch

GAUDI_FP8_MAX = 240.0
# How the two scale vectors are applied (RESULTS.md section 4: all three equal within run-to-run noise, same values):
#   "post"  : fp8_gemm_v2 without scales, bf16 out, then out * sx * sw (one fused TPC multiply)  [default]
#   "vv"    : fp8_gemm_v2 with A_scale_inv = sx [M, 1] and B_scale_inv = sw [N] (both vectors)
#   "sv"    : fp8_gemm_v2 with B_scale_inv = sw only, then out * sx
VARIANT = os.environ.get("DSV41_DENSE_FP8_VARIANT", "post")


@dataclass
class FP8Weight:
    w: torch.Tensor  # float8_e4m3fn [N, K] (or [G, Ng, K]); every code < 0x78, |v| <= 240
    s: torch.Tensor  # float32 [N] (or [G, Ng]) power-of-two row scales: W = w * s[:, None]
    stats: dict = field(default_factory=dict)

    @property
    def shape(self):
        return tuple(self.w.shape)


# ----------------------------------------------------------------------------- load-time conversion (CPU)
def _e8m0_exponents(s: torch.Tensor) -> torch.Tensor:
    if s.dtype == torch.float8_e8m0fnu:
        return s.view(torch.uint8).to(torch.int32) - 127
    return torch.log2(s.float()).round().to(torch.int32)


def fold_weight(w: torch.Tensor, s: torch.Tensor, block: int = 32, kchunk: int = 0, stats: bool = False) -> FP8Weight:
    """OCP E4M3 [N, K] + ue8m0 block scales [N/32, K/32] -> Gaudi-safe E4M3 [N, K] + one power-of-two scale per row
    (kchunk = 0) or per (row, kchunk columns) (s then [N, K/kchunk]; analysis only, linear() takes row scales).

    The row exponent is the smallest one under which every element stays <= 240: max over the row's blocks of
    (block exponent + 1 if the block holds a value above 240). Elements are shifted by (block exponent - row exponent)
    <= 0 and rounded to nearest-even on the E4M3 grid; the shift is exact unless the value falls below the normal
    range with bits below 2^-9 (stats["inexact"] counts those)."""
    N, K = w.shape
    assert K % block == 0
    kb = K // block
    q = w.float().view(N, kb, block)
    e = _e8m0_exponents(s).repeat_interleave(block, 0)[:N, :kb]  # [N, kb]
    bmax = q.abs().amax(-1)
    need = torch.where(bmax > 0, e + (bmax > GAUDI_FP8_MAX).to(torch.int32), torch.full_like(e, -10_000))
    G = kb if kchunk == 0 else kchunk // block
    S = need.view(N, kb // G, G).amax(-1)
    S = torch.where(S < -5_000, torch.zeros_like(S), S)  # all-zero row/chunk
    d = e - S.repeat_interleave(G, 1)
    v = q * torch.exp2(d.float()).unsqueeze(-1)  # exact in fp32
    w8 = v.to(torch.float8_e4m3fn)
    scale = torch.exp2(S.float())
    if kchunk == 0:
        scale = scale.squeeze(-1)
    st = {}
    if stats:
        back = w8.float()
        bad = back != v
        Wx = q * torch.exp2(e.float()).unsqueeze(-1)  # exact dequant
        Wf = back * torch.exp2(S.float()).repeat_interleave(G, 1).unsqueeze(-1)
        diff = (Wf - Wx).double()
        nz = (v != 0)
        st = {
            "elems": N * K,
            "inexact": int(bad.sum()),
            "inexact_frac": float(bad.sum()) / (N * K),
            "flushed_to_zero": int((bad & (back == 0)).sum()),
            "rows_exact_frac": float((~bad.view(N, -1).any(-1)).float().mean()),
            "groups_exact_frac": float((~bad.view(N, kb // G, -1).any(-1)).float().mean()),
            "rel_fro_err": float(diff.norm() / Wx.double().norm().clamp_min(1e-300)),
            "max_abs_err_over_rowmax": float((diff.abs().amax((1, 2)) / Wx.abs().amax((1, 2)).double().clamp_min(1e-300)).max()),
            "stored_subnormal_frac": float(((back.abs() < 2 ** -6) & nz).sum()) / (N * K),
            "max_stored": float(back.abs().max()),
            "row_exp_span_max": int((e.amax(1) - torch.where(bmax > 0, e, e.amax(1, keepdim=True)).amin(1)).max()),
        }
    return FP8Weight(w8.view(N, K), scale, st)


def cat_rows(fws: list[FP8Weight]) -> FP8Weight:
    """Shared-input projections concatenated along N (row scales concatenate with them)."""
    return FP8Weight(torch.cat([f.w for f in fws], 0).contiguous(), torch.cat([f.s for f in fws], 0).contiguous(),
                     {"parts": [tuple(f.w.shape) for f in fws]})


def to_device(fw: FP8Weight, dev) -> FP8Weight:
    assert int(fw.w.view(torch.uint8).bitwise_and(0x7F).max()) < 0x78, "E4M3 code >= 0x78 would be inf/NaN on Gaudi2"
    return FP8Weight(fw.w.to(dev), fw.s.float().to(dev), fw.stats)


def grouped(fw: FP8Weight, groups: int) -> FP8Weight:
    """wo_a [G*Ng, K] -> [G, Ng, K] (the reference's einsum over o groups)."""
    N, K = fw.w.shape
    return FP8Weight(fw.w.view(groups, N // groups, K), fw.s.view(groups, N // groups), fw.stats)


# ----------------------------------------------------------------------------- activation quantization (device)
def pow2_scale(amax: torch.Tensor, with_inverse: bool = False):
    """2^ceil(log2(amax / 240)) via the fp32 exponent field (exact; no log2 rounding), amax >= 0 fp32 (and its exact
    reciprocal: multiplying by it is exact, unlike HPU fp32 division)."""
    t = (amax * (1.0 / GAUDI_FP8_MAX)).clamp(2.0 ** -120, 2.0 ** 120).view(torch.int32)
    e = (t >> 23) + (t & 0x7FFFFF).ne(0).to(torch.int32)  # biased exponent, rounded up
    s = (e << 23).view(torch.float32)
    return (s, ((254 - e) << 23).view(torch.float32)) if with_inverse else s


FAST_SCALE = os.environ.get("DSV41_DENSE_FP8_CGUID", "0") == "1"


def quant_act(x: torch.Tensor):
    """x [..., K] bf16/fp32 -> (xq float8_e4m3fn [..., K], sx fp32 [..., 1]); one power-of-two scale per row
    (exact formula: the HPU cast is RNE with subnormals, byte-identical to the CPU, probe.py).
    DSV41_DENSE_FP8_CGUID=1: the native per-row scale op with power-of-two rounding (calculate_scale_for_cast, MAX_ABS
    per row, round mode 1) + cast_to_fp8_v2 -- identical bytes for 2D inputs and ~10 us cheaper standalone, but
    SLOWER inside a GEMM chain (bench.py qg vs qg_bit) and WRONG for 3D inputs (8191 bytes differ on [6, 8, 4096]):
    off by default."""
    if FAST_SCALE and x.device.type == "hpu" and x.dim() == 2:
        s = torch.ops.hpu.calculate_scale_for_cast(x, 2, 1, -1, True, GAUDI_FP8_MAX, 1.0).float().clamp_min(2.0 ** -126)
        s = s.reshape(x.shape[0], 1)
        q = torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / s, False, False, torch.float8_e4m3fn)[0]
        return q, s
    xf = x.float()
    sx, inv = pow2_scale(xf.abs().amax(-1, keepdim=True), with_inverse=True)
    return (xf * inv).to(torch.float8_e4m3fn), sx


# ----------------------------------------------------------------------------- GEMMs (device)
def _gemm(xq, w8, a_s=None, b_s=None, out_dtype=torch.bfloat16):
    return torch.ops.hpu.fp8_gemm_v2(xq, False, w8, True, None, out_dtype, a_s, b_s, None, False)


def linear_q(xq: torch.Tensor, sx: torch.Tensor, fw: FP8Weight, variant: str | None = None) -> torch.Tensor:
    """xq [M, K] fp8, sx [M, 1] fp32, fw.w [N, K] -> bf16 [M, N]."""
    variant = variant or VARIANT
    if variant == "post":
        return (_gemm(xq, fw.w) * sx * fw.s).to(torch.bfloat16)
    if variant == "vv":
        return _gemm(xq, fw.w, sx, fw.s)
    if variant == "sv":
        return (_gemm(xq, fw.w, None, fw.s) * sx).to(torch.bfloat16)
    raise ValueError(variant)


def linear(x: torch.Tensor, fw: FP8Weight, variant: str | None = None) -> torch.Tensor:
    """Drop-in for `aq(x) @ W_bf16.t()` (reference: act_quant per 32 + exact dequantized weight). x [M, K]."""
    xq, sx = quant_act(x)
    return linear_q(xq, sx, fw, variant)


def grouped_linear(xg: torch.Tensor, fw: FP8Weight) -> torch.Tensor:
    """wo_a: xg [M, G, Kg] (already the reference's act round trip input, unquantized) against fw.w [G, Ng, Kg]
    -> bf16 [M, G, Ng]. The reference rounds o per 32 elements; one scale per (row, group) here."""
    M, G, Kg = xg.shape
    xq, sx = quant_act(xg)  # sx [M, G, 1]
    # one batched fp8_gemm_v2 over the groups ([G, M, Kg] x [G, Ng, Kg]^T); faster than G 2D GEMMs (RESULTS.md)
    y = torch.ops.hpu.fp8_gemm_v2(xq.transpose(0, 1).contiguous(), False, fw.w, True, None, torch.bfloat16,
                                  None, None, None, False).transpose(0, 1)  # [M, G, Ng]
    return (y * sx * fw.s.unsqueeze(0)).to(torch.bfloat16)


# ----------------------------------------------------------------------------- engine integration
DENSE = {  # fast_decode fused names -> checkpoint parts (per layer)
    "qa_kv": ("attn.wq_a", "attn.wkv"),
    "qb": ("attn.wq_b", "attn.indexer.wq_b"),  # indexer part only on index-source layers
    "wo_a": ("attn.wo_a",),
    "wo_b": ("attn.wo_b",),
    "w13": ("ffn.shared_experts.w1", "ffn.shared_experts.w3"),
    "w2": ("ffn.shared_experts.w2",),
    "engram_wkv": ("engram.wkv",),  # layers 1 and 14 only
}


def load_layer(reader, prefix: str, dev, o_groups: int = 8, stats: bool = False) -> dict:
    """{fused name: FP8Weight on dev} for one backbone layer (prefix 'layers.<i>.'); reader = engine load_hf.HFReader.
    stats of every part are kept in fw.stats['parts_stats']."""
    out = {}
    for key, parts in DENSE.items():
        fws = []
        for p in parts:
            name = prefix + p + ".weight"
            if not reader.has(name):
                continue
            fws.append(fold_weight(reader.tensor(name), reader.tensor(prefix + p + ".scale"), stats=stats))
        if not fws:
            continue
        fw = fws[0] if len(fws) == 1 else cat_rows(fws)
        fw.stats["parts_stats"] = [f.stats for f in fws]
        if key == "wo_a":
            fw = grouped(fw, o_groups)
        out[key] = to_device(fw, dev)
    return out


def prepare_fast(model, reader, stats: bool = False) -> dict:
    """Attach the FP8 weights to every fast_decode block (blk._fd['f8']) after fast_decode.prepare(model), backbone
    layers and DSpark stages. Returns {'inexact': rounded weight codes, 'elems': total} (stats=True; slower). The bf16 copies stay (exact
    path / reference); releasing them (~12.7 GiB per card) is the engine's call once the fp8 path is golden-gated."""
    tot = {"inexact": 0, "elems": 0}
    blocks = [(f"layers.{i}.", b) for i, b in enumerate(model.layers)]
    blocks += [(f"mtp.{i}.", b) for i, b in enumerate(getattr(model, "mtp", []))]  # DSpark stages (fast shared expert)
    for prefix, blk in blocks:
        f8 = load_layer(reader, prefix, model.device, blk.attn.n_groups, stats)
        for fw in f8.values():
            for st in fw.stats.get("parts_stats", []):
                tot["inexact"] += st.get("inexact", 0)
                tot["elems"] += st.get("elems", 0)
        blk._fd["f8"] = f8
    return tot


# fast_decode call sites with DSV41_DENSE_FP8=1 (f8 = blk._fd["f8"]):
#   t    = linear(h, f8["qa_kv"])                       # was aq(h, a.wq_a) @ d["w_qa_kv"].t()
#   qall = linear(qr, f8["qb"])                         # was aq(qr, a.wq_b) @ d["w_qb"].t()
#   o    = grouped_linear(o_unrounded.view(n, G, -1), f8["wo_a"]).reshape(n, -1)   # was aq(o) + bmm with wo_a
#   out  = linear(o, f8["wo_b"])                        # was aq(o, a.wo_b) @ a.wo_b.weight.t()
#   gu   = linear(x, f8["w13"]).float()                 # was (aq(x, se.w1) @ d["w13"].t()).float()
#   out  = linear(act, f8["w2"])                        # was aq(act, se.w2) @ se.w2.weight.t()
#   kv   = linear(emb.flatten(-2), f8["engram_wkv"])    # Engram.forward: was self.wkv(emb.flatten(-2))
