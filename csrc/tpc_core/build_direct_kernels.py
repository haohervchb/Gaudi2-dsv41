#!/usr/bin/env python3
"""Build and ELF-verify the Direct-SCAL Standalone Gaudi2 TPC-C Kernel Suite (100% CPU-only!).

Compiles every `direct_*.c` kernel in `csrc/tpc_core/` with:
    /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Werror -c
into `csrc/tpc_core/build/<name>.o` (plus `.s` assembly listings for SRF ABI verification),
verifies every `.o` ELF:
  1. `.text` section exists, non-empty, and `<= 65536` bytes (fits `DirectRuntime::load_tpc_elf` 64 KiB slot)
  2. `main` global entry symbol exists at offset `0x0` in `.text`
  3. ZERO undefined (`UND`) external symbols (100% self-contained standalone ISA)
and writes `csrc/tpc_core/build/manifest.json`.

NOTE: Gaudi2's TPC target flag in `tpc-clang 2.7.33` is `-march=gaudi2` (16 KiB SLM, FP8 E4M3, BF16,
`gaudi2.bc`), NOT `-march=greco` (Greco is Goya2: 2 KiB SLM, no FP8, incompatible ISA).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / "build"
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"
MAX_TEXT_BYTES = 65536


def run_cmd(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(f"[FAIL] {' '.join(cmd)}\n{r.stdout}{r.stderr}\n")
        raise SystemExit(r.returncode)
    return r.stdout + r.stderr


def inspect_elf(obj_path: Path) -> dict:
    """Inspect a compiled TPC ELF64 .o file using `readelf`."""
    # 1. Section headers -> locate `.text`
    sec_out = run_cmd(["readelf", "-S", "-W", str(obj_path)])
    text_size = None
    text_shndx = None
    for line in sec_out.splitlines():
        parts = line.replace("[ ", "[").split()
        if len(parts) >= 7 and parts[0].startswith("[") and parts[1] == ".text":
            text_shndx = parts[0].strip("[]")
            text_size = int(parts[5], 16)
            break
    if text_size is None or text_size <= 0:
        raise RuntimeError(f"{obj_path.name}: missing or empty .text section")
    if text_size > MAX_TEXT_BYTES:
        raise RuntimeError(f"{obj_path.name}: .text size {text_size} exceeds 64 KiB load_tpc_elf limit")

    # 2. Symbol table -> verify `main` at offset 0x0 and ZERO undefined symbols
    sym_out = run_cmd(["readelf", "-s", "-W", str(obj_path)])
    main_offset = None
    main_size = None
    undef_syms: list[str] = []
    for line in sym_out.splitlines():
        parts = line.split()
        if len(parts) < 8 or not parts[0].endswith(":"):
            continue
        val_hex, size_str, stype, bind, vis, ndx, name = (
            parts[1], parts[2], parts[3], parts[4], parts[5], parts[6], parts[7]
        )
        if ndx == "UND" and stype != "NOTYPE":
            undef_syms.append(name)
        elif ndx == "UND" and name != "":
            undef_syms.append(name)
        if name == "main" and bind == "GLOBAL" and stype == "FUNC":
            main_offset = int(val_hex, 16)
            main_size = int(size_str, 0)
            if text_shndx is not None and ndx != text_shndx:
                raise RuntimeError(f"{obj_path.name}: main in section {ndx}, expected .text ({text_shndx})")

    if main_offset is None:
        raise RuntimeError(f"{obj_path.name}: global FUNC symbol `main` not found")
    if main_offset != 0:
        raise RuntimeError(f"{obj_path.name}: `main` offset is 0x{main_offset:x}, expected 0x0")
    if undef_syms:
        raise RuntimeError(f"{obj_path.name}: undefined external symbols: {undef_syms}")

    # 3. Inspect `.tpc_metadata` for Gaudi2 march (4), HW LUT / small_vlm flag (byte 4), and SRF count (byte 12)
    meta_out = run_cmd(["readelf", "-x", ".tpc_metadata", str(obj_path)])
    meta_bytes = bytearray()
    for line in meta_out.splitlines():
        s = line.strip()
        if not s.startswith("0x"):
            continue
        fields = s.split()
        # Hex columns are up to 4 groups of 8 hex chars right after the address
        for tok in fields[1:5]:
            if len(tok) in (2, 4, 6, 8) and all(c in "0123456789abcdefABCDEF" for c in tok):
                meta_bytes.extend(bytes.fromhex(tok))
    if len(meta_bytes) < 16:
        raise RuntimeError(f"{obj_path.name}: truncated .tpc_metadata ({len(meta_bytes)} bytes)")
    uses_hw_lut = bool(meta_bytes[4] & 1)
    march_code = meta_bytes[8]
    num_srfs = meta_bytes[12]

    return {
        "text_bytes": text_size,
        "main_offset": main_offset,
        "main_size": main_size,
        "elf_bytes": obj_path.stat().st_size,
        "undef_symbols": 0,
        "march_code": march_code,
        "uses_hw_lut": uses_hw_lut,
        "num_srfs": num_srfs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Direct-SCAL standalone Gaudi2 TPC-C kernels.")
    ap.add_argument("--arch", default="gaudi2", help="TPC target arch (default: gaudi2)")
    ap.add_argument("--opt", default="-O2", help="Optimization level (default: -O2)")
    ap.add_argument("--no-asm", action="store_true", help="Skip emitting .s assembly files")
    args = ap.parse_args()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    sources = sorted(HERE.glob("direct_*.c"))
    if not sources:
        raise SystemExit(f"No direct_*.c kernels found in {HERE}")

    manifest: dict[str, object] = {
        "compiler": TPC_CLANG,
        "arch": args.arch,
        "flags": [f"-march={args.arch}", args.opt, "-Wall", "-Werror"],
        "kernels": {},
    }
    kernels_map: dict[str, dict] = {}
    total_text = 0

    for src in sources:
        name = src.stem
        obj = BUILD_DIR / f"{name}.o"
        asm = BUILD_DIR / f"{name}.s"
        base_cmd = [TPC_CLANG, f"-march={args.arch}", args.opt, "-Wall", "-Werror", f"-I{HERE}"]
        run_cmd([*base_cmd, "-c", str(src), "-o", str(obj)])
        if not args.no_asm:
            run_cmd([*base_cmd, "-S", str(src), "-o", str(asm)])
        meta = inspect_elf(obj)
        total_text += meta["text_bytes"]
        kernels_map[name] = {
            "name": name,
            "src": str(src),
            "obj": str(obj),
            "asm": str(asm) if not args.no_asm else None,
            **meta,
        }
        print(
            f"[OK] {name:30s} .text={meta['text_bytes']:6d} B  "
            f"main@0x{meta['main_offset']:x}  "
            f"srfs={meta['num_srfs']:2d}  lut={int(meta['uses_hw_lut'])}  "
            f"march={meta['march_code']}  UND={meta['undef_symbols']}"
        )

    manifest["kernels"] = kernels_map
    manifest["count"] = len(kernels_map)
    manifest["total_text_bytes"] = total_text
    manifest_path = BUILD_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n[DONE] Compiled & verified {len(kernels_map)} standalone Gaudi2 TPC kernels "
          f"(total .text={total_text} B) -> {manifest_path}")


if __name__ == "__main__":
    main()
