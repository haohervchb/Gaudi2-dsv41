#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible 4x Gaudi2 HTTP/SSE benchmark for DeepSeek-V4.1-Flash.

Measures:
  1. Prefill throughput & needle-in-a-haystack recall (4K / 16K / 32K / 64K / 131K)
  2. Multi-turn Prefix Cache warm TTFT speedup
  3. C=1 decode throughput across greedy prose, sampling prose, code, and structured JSON
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import httpx


NEEDLE_CODE = "749281"
FILLER_SENTENCE = (
    "In distributed systems engineering, deterministic communication schedules and "
    "predictable memory layouts reduce tail latency across multi-accelerator clusters. "
)


def _stream_chat(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    n_data_chunks = 0

    with client.stream("POST", f"{url}/v1/chat/completions", headers=headers, json=payload, timeout=600.0) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines():
            if not raw_line or not raw_line.startswith("data: "):
                continue
            data = raw_line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(f"API error: {obj['error']}")
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
                n_data_chunks += 1

    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(1e-6, t_end - (t_first or t0))
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    # Streaming decode throughput excludes first token (covered by TTFT)
    decode_toks = max(0, comp_tokens - 1) if comp_tokens > 1 else comp_tokens
    decode_tps = decode_toks / decode_s if decode_toks > 0 else 0.0
    prefill_tps = prompt_tokens / max(1e-6, ttft) if prompt_tokens > 0 else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_s": ttft,
        "total_s": t_end - t0,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "chunks": n_data_chunks,
    }


def _make_haystack(target_tokens: int, seed_tag: str) -> str:
    # ~37 tokens per formatted line with unique section IDs to prevent cross-length prefix cache hits
    n_lines = max(16, int(target_tokens / 37))
    needle_idx = n_lines // 2
    lines = [f"[{seed_tag} section {i:06d}] {FILLER_SENTENCE}" for i in range(n_lines)]
    lines[needle_idx] = (
        f"[{seed_tag} section {needle_idx:06d}] PROJECT ARCHIVE RECORD: "
        f"The catalog reference number for project Orion is {NEEDLE_CODE}. Reference ID: {NEEDLE_CODE}."
    )
    return (
        "\n".join(lines)
        + "\n\nQuestion: What is the exact 6-digit catalog reference number for project Orion? Reply with the 6 digits only."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark 4x Gaudi2 DeepSeek-V4.1-Flash OpenAI server")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash")
    ap.add_argument("--prefill-lengths", default="4096,16384,32768,65536,131072")
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    url = args.url.rstrip("/")
    results: dict[str, Any] = {"url": url, "model": args.model, "c1_decode": [], "prefill": [], "prefix_cache": {}}

    with httpx.Client() as client:
        r = client.get(f"{url}/ready", timeout=10.0)
        if r.status_code != 200:
            print(f"Server not ready at {url}: {r.status_code} {r.text}", file=sys.stderr)
            return 1

        # Warmup request
        _stream_chat(
            client,
            url,
            {**headers, "X-Cache-Scope": f"warmup-{int(time.time())}"},
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "Say OK."}],
                "max_tokens": 8,
                "stream": True,
                "thinking": {"type": "disabled"},
                "temperature": 0.0,
            },
        )

        print("\n=== 1. C=1 Decode Throughput ===")
        c1_cases = [
            (
                "prose_greedy",
                "Write a clear technical explanation of how multi-head latent attention reduces KV cache memory bandwidth during autoregressive transformer decoding.",
                {"thinking": {"type": "disabled"}, "temperature": 0.0},
            ),
            (
                "prose_thinking",
                "Explain how Mixture-of-Experts routing balances compute and memory bandwidth on modern AI accelerators.",
                {"temperature": 1.0, "top_p": 0.95},
            ),
            (
                "code_greedy",
                "Write a complete, well-commented Python implementation of an LRU cache with O(1) get and put using a doubly linked list, plus unit tests.",
                {"thinking": {"type": "disabled"}, "temperature": 0.0},
            ),
            (
                "json_edit",
                (
                    "Copy the following JSON object verbatim, changing only \"status\" from \"pending\" to \"active\" "
                    "and \"replicas\" from 2 to 4:\n"
                    "{\"service\":\"inference-pod\",\"cluster\":\"gaudi2-tp4-ep4\",\"status\":\"pending\","
                    "\"replicas\":2,\"ports\":[8080,8081],\"limits\":{\"max_batch\":16,\"max_seq_len\":1048576},"
                    "\"features\":{\"prefix_cache\":true,\"speculative_decoding\":true,\"flash_mla\":true},"
                    "\"telemetry\":{\"interval_ms\":1000,\"format\":\"prometheus\",\"retention_hours\":72}}"
                ),
                {"thinking": {"type": "disabled"}, "temperature": 0.0},
            ),
        ]
        for idx, (label, prompt, extra) in enumerate(c1_cases):
            res = _stream_chat(
                client,
                url,
                {**headers, "X-Cache-Scope": f"bench-c1-{int(time.time())}-{idx}"},
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": args.decode_tokens,
                    "stream": True,
                    **extra,
                },
            )
            results["c1_decode"].append({"case": label, **{k: res[k] for k in ("prompt_tokens", "completion_tokens", "ttft_s", "decode_tps")}})
            preview = (res["content"] or res["reasoning"]).replace("\n", " ")[:90]
            print(
                f"  [{label:14s}] tok={res['completion_tokens']:4d}  TTFT={res['ttft_s']*1000:6.1f} ms  "
                f"decode={res['decode_tps']:6.1f} tok/s | {preview!r}"
            )

        if not args.skip_prefill:
            print("\n=== 2. Prefill Throughput & Needle-in-a-Haystack Recall ===")
            lengths = [int(x.strip()) for x in args.prefill_lengths.split(",") if x.strip()]
            run_id = int(time.time())
            for target_len in lengths:
                prompt = _make_haystack(target_len, f"run{run_id}_L{target_len}")
                res = _stream_chat(
                    client,
                    url,
                    {**headers, "X-Cache-Scope": f"bench-pf-{run_id}-{target_len}"},
                    {
                        "model": args.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 16,
                        "stream": True,
                        "thinking": {"type": "disabled"},
                        "temperature": 0.0,
                    },
                )
                needle_ok = NEEDLE_CODE in (res["content"] + res["reasoning"])
                row = {
                    "target_tokens": target_len,
                    "prompt_tokens": res["prompt_tokens"],
                    "ttft_s": res["ttft_s"],
                    "prefill_tps": res["prefill_tps"],
                    "needle_ok": needle_ok,
                    "reply": res["content"].strip()[:40],
                }
                results["prefill"].append(row)
                print(
                    f"  [len={res['prompt_tokens']:7d}] TTFT={res['ttft_s']:6.3f} s  "
                    f"prefill={res['prefill_tps']:8.1f} tok/s  needle={'PASS' if needle_ok else 'FAIL'}  reply={row['reply']!r}"
                )

            print("\n=== 3. Multi-Turn Prefix Cache Speedup (16K Context) ===")
            doc = _make_haystack(16384, f"pc{run_id}")
            pc_headers = {**headers, "X-Cache-Scope": f"bench-pc-{run_id}"}
            cold = _stream_chat(
                client,
                url,
                pc_headers,
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": doc}],
                    "max_tokens": 16,
                    "stream": True,
                    "thinking": {"type": "disabled"},
                    "temperature": 0.0,
                },
            )
            warm = _stream_chat(
                client,
                url,
                pc_headers,
                {
                    "model": args.model,
                    "messages": [
                        {"role": "user", "content": doc},
                        {"role": "assistant", "content": cold["content"] or NEEDLE_CODE},
                        {"role": "user", "content": "Repeat the 6-digit catalog reference number once more."},
                    ],
                    "max_tokens": 16,
                    "stream": True,
                    "thinking": {"type": "disabled"},
                    "temperature": 0.0,
                },
            )
            speedup = cold["ttft_s"] / max(1e-6, warm["ttft_s"])
            warm_ok = NEEDLE_CODE in (warm["content"] + warm["reasoning"])
            results["prefix_cache"] = {
                "prompt_tokens": cold["prompt_tokens"],
                "cold_ttft_s": cold["ttft_s"],
                "warm_ttft_s": warm["ttft_s"],
                "speedup_x": speedup,
                "warm_needle_ok": warm_ok,
            }
            print(
                f"  [16K cache] cold_TTFT={cold['ttft_s']:.3f}s -> warm_TTFT={warm['ttft_s']:.3f}s "
                f"({speedup:.2f}x speedup) needle={'PASS' if warm_ok else 'FAIL'}"
            )

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved JSON report to {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
