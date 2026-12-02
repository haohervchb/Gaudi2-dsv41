"""FP4-resident experts, fast format (VPU+LUT hybrid, 2026-11-17): the checkpoint's values, only reordered, and the shared 1 KiB LUT.

What stays on the card per expert (all of it the checkpoint's bytes or today's fold outputs):
  packed  u8 [R, KB]          E2M1 codes, two per byte, low nibble first: the checkpoint's bytes in the checkpoint's order (no re-pack)
  stream  u8 [R / 32, NV, 256] the checkpoint's ue8m0 group scales, permuted (a bijection, no padding, no new values):
          stream[P, v, 64 d + 16 t + 2 j + h] = ue8m0[row 32 P + 8 t + j, group 8 v + 2 d + h]
  rs      f32 [R]             the fold's row scales 2^s (what the GEMM already uses)
plus one 1 KiB lookup table shared by every expert and layer (LUT below).

Per output byte (fp4x_expand's rule, = fold_device._fold_block): c = code & 7, g8 = ((ue8m0 - 127 - s + 6) << 3) & 255,
    byte = (L[code] + M01[code] * g8) & 255,   L = (code & 8) << 4 | (c > 1 ? 4 c : 0), M01 = c > 0 ? 1 : 0.
g8 = (ue8m0 << 3) + rterm, rterm = (48 - ((biased exponent of rs) << 3)) & 255, so the kernel adds the row term to the scale bytes once
per (32 rows, 256 outputs) and never per element.

Kernel step per 8-row block (kernels/fp4f_expand.c): balances Gaudi2's Load pipe and single VPU pipe simultaneously below 3.0 bundles/vec:
  - TJ_M rows (Load-LUT + MSAC): partial 8->16 unpack load (1 LD), lookup_2c (2 LD), scale shuffle (1 VPU), u8_msac(M01, g, 0, L) (1 LD, 1 VPU).
  - TJ_VP row pairs (2-row pre-scaled VPU table): one zero-masked scale shuffle (1 VPU) + base add (1 VPU) builds the 16-entry FP8 tables
    for TWO adjacent rows in each 64-byte dual group (lanes 0..15 & 32..47 = row j0; lanes 16..31 & 48..63 = row j1), then each row uses
    partial 4->8 nibble unpack load (1 LD), index mask OR (1 VPU), and u8_shuffle table lookup (1 VPU) -> (1.0 LD, 3.0 VPU) per 256 outputs.
`emulate` follows both paths lane by lane in numpy.
"""
from __future__ import annotations

import numpy as np

GROUP = 32
ROWS_PER_POINT = 32          # 4 blocks t of 8 rows j share one scale vector per 256-output column v


def lut() -> np.ndarray:
    """u32 [256]: entry b (one packed byte) = L(lo) | L(hi) << 8 | M01(lo) << 16 | M01(hi) << 24, where M01 in {0, 1} for msac.u8."""
    b = np.arange(256, dtype=np.uint32)
    out = np.zeros(256, np.uint32)
    for shift, nib in ((0, b & 15), (8, b >> 4)):
        c = nib & 7
        L = ((nib & 8) << 4) | np.where(c > 1, c << 2, 0)
        M01 = np.where(c > 0, 0x01, 0)
        out |= (L.astype(np.uint32) << shift) | (M01.astype(np.uint32) << (16 + shift))
    return out


def stream_index(R: int, G: int) -> np.ndarray:
    """int64 [R / 32, NV, 256] -> flat index row * G + group into the [R, G] scales (a permutation of range(R * G))."""
    assert R % ROWS_PER_POINT == 0 and G % 8 == 0
    NV = G // 8
    P, v, d, t, j, h = np.meshgrid(np.arange(R // 32), np.arange(NV), np.arange(4), np.arange(4), np.arange(8), np.arange(2), indexing="ij")
    row = 32 * P + 8 * t + j
    grp = 8 * v + 2 * d + h
    return (row * G + grp).reshape(R // 32, NV, 256)


def make_stream(sc: np.ndarray) -> np.ndarray:
    """ue8m0 u8 [..., R, G] -> u8 [..., R / 32, NV, 256], only reordered."""
    *lead, R, G = sc.shape
    idx = stream_index(R, G)
    flat = sc.reshape(*lead, R * G)
    return flat[..., idx]


def unstream(st: np.ndarray, R: int, G: int) -> np.ndarray:
    idx = stream_index(R, G).reshape(-1)
    out = np.empty(st.shape[:-3] + (R * G,), st.dtype)
    out[..., idx] = st.reshape(st.shape[:-3] + (-1,))
    return out.reshape(st.shape[:-3] + (R, G))


def row_term(rs: np.ndarray) -> np.ndarray:
    """f32 row scales 2^s -> u8 (48 - 8 * biased exponent) & 255 = ((6 - (s + 127)) << 3) & 255."""
    e = (rs.astype(np.float32).view(np.uint32) >> 23) & 255
    return ((48 - (e << 3)) & 255).astype(np.uint8)


def reference(pk: np.ndarray, sc: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """The per-element rule on whole arrays: pk u8 [R, KB], sc u8 [R, G], rs f32 [R] -> u8 [R, 2 KB]."""
    R, KB = pk.shape
    g8 = (((sc.astype(np.int64) << 3) + row_term(rs).astype(np.int64)[:, None]) & 255).repeat(GROUP // 2, axis=1)
    u = pk.astype(np.int64)
    out = np.empty((R, KB, 2), np.int64)
    for k, nib in enumerate((u & 15, u >> 4)):
        c = nib & 7
        out[..., k] = (((nib & 8) << 4) + np.where(c > 1, c << 2, 0) + np.where(c > 0, g8, 0)) & 255
    return out.reshape(R, 2 * KB).astype(np.uint8)


def emulate(pk: np.ndarray, st: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """kernels/fp4f_expand.c (TJ_M + TJ_VP hybrid) lane by lane for one expert (pk u8 [R, KB], st u8 [R/32, NV, 256], rs f32 [R])."""
    R, KB = pk.shape
    NV = st.shape[1]
    lanes = np.arange(256, dtype=np.int64)
    p = lanes & 63
    tab = lut()

    def shuffle(v, b):
        # each 32-lane output group takes source group = bit 5 of its first lane's index (simulator, 11-15); element = bits 0-4 per lane
        src_group = np.repeat((b[::32] >> 5) & 1, 32)
        src = (lanes >> 6) * 64 + src_group * 32 + (b & 31)
        return np.where(b & 0x80, v[src], 0)

    def mov_dg(v, s):
        return np.concatenate([v[64 * s:64 * s + 64]] * 4)

    def load_unpk8(r, v):
        idx = np.zeros(128, np.int64)
        take = max(0, min(128, KB - 128 * v))
        idx[:take] = pk[r, 128 * v:128 * v + take]
        return idx

    def load_unpk4(r, v):
        raw = load_unpk8(r, v)
        nib = np.empty(256, np.int64)
        nib[0::2] = raw & 15
        nib[1::2] = raw >> 4
        return nib

    h = (lanes >> 5) & 1
    zm = np.where((lanes & 7) == 0, 0, 0xFF)
    sub = lanes & 16
    C = [0x80 | (2 * j + h) for j in range(8)]
    cp12 = zm & np.where(sub == 0, 0x82 | h, 0x84 | h)
    cp56 = zm & np.where(sub == 0, 0x8A | h, 0x8C | h)
    tc = lanes & 7
    bvec = ((lanes & 8) << 4) | np.where(tc > 1, tc << 2, 0)
    imask0, imask1 = 0x80 | (lanes & 32), 0x90 | (lanes & 32)
    e4, p16 = (p & 14) << 1, p & 16
    xa, ya = 0x80 | e4, 0xA0 | e4
    ext1, ext2 = 0x90 | (lanes & 15), 0xA0 | (lanes & 31)

    def step_m(S, r, v, j):
        idx = load_unpk8(r, v)
        e = tab[idx & 255]
        L = (e & 0xFFFF).astype(np.uint16).view(np.uint8).astype(np.int64)
        M01 = (e >> 16).astype(np.uint16).view(np.uint8).astype(np.int64)
        G = shuffle(S, C[j])
        return (L + M01 * G) & 255

    def step_vp(S, r0, v, cp):
        gm = shuffle(S, cp)
        trow = (bvec + gm) & 255
        o0 = shuffle(trow, load_unpk4(r0, v) | imask0)
        o1 = shuffle(trow, load_unpk4(r0 + 1, v) | imask1)
        return o0, o1

    out = np.zeros((R, 2 * KB), np.uint8)
    for P in range(R // 32):
        x = np.zeros(64, np.uint32)
        x[:min(64, R - 32 * P)] = rs[32 * P:32 * P + 64].astype(np.float32).view(np.uint32)
        T = ((48 - ((x >> 20) & 0x7F8)) & 0xFFFFFFFF).astype(np.uint32).view(np.uint8).astype(np.int64)
        A, B = mov_dg(T, 0), mov_dg(T, 1)
        r0 = np.where(p16 == 0, shuffle(A, xa), shuffle(A, ya))
        r1 = np.where(p16 == 0, shuffle(B, xa), shuffle(B, ya))
        rvec = np.where(p < 32, r0, r1)
        for v in range(NV):
            s0 = ((st[P, v].astype(np.int64) << 3) + rvec) & 255
            s1 = shuffle(s0, ext1)
            s2 = shuffle(s0, ext2)
            s3 = shuffle(s2, ext1)
            odd_61 = ((v % 2 == 1) and (v + 6 < NV or v == NV - 1)) or (NV == 3 and v >= 1)
            for t, S in enumerate((s0, s1, s2, s3)):
                rb = 32 * P + 8 * t
                if t == 3 and odd_61:
                    for j in (0, 1, 2, 3, 4, 7):
                        out[rb + j, 256 * v:256 * v + 256] = step_m(S, rb + j, v, j)
                    out[rb + 5, 256 * v:256 * v + 256], out[rb + 6, 256 * v:256 * v + 256] = step_vp(S, rb + 5, v, cp56)
                else:
                    for j in (0, 3, 4, 7):
                        out[rb + j, 256 * v:256 * v + 256] = step_m(S, rb + j, v, j)
                    out[rb + 1, 256 * v:256 * v + 256], out[rb + 2, 256 * v:256 * v + 256] = step_vp(S, rb + 1, v, cp12)
                    out[rb + 5, 256 * v:256 * v + 256], out[rb + 6, 256 * v:256 * v + 256] = step_vp(S, rb + 5, v, cp56)
    return out
