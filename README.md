# Gaudi2-dsv41

A standalone, PyTorch-free **4× Intel Gaudi2 (`TP4 + EP4`)** Direct-SCAL C++20 & custom TPC-C inference engine and OpenAI-compatible HTTP/SSE server for **DeepSeek-V4.1-Flash**.

- **Pure 4-GPU execution**: runs the full 40-layer DeepSeek-V4.1-Flash model (4-stream mHC, MLA + K6 sparse indexer, dual-layer Engram, 384-expert FP4 MoE, and 3-layer DSpark MTP) on 4× Gaudi2 96 GB cards (`~74.1 GiB` packed weights per rank).
- **Zero PyTorch / zero Synapse graph-compile overhead at runtime**: pre-compiled Gaudi2 TPC-C kernels (`tpc-clang`), pre-dumped MME descriptors, static SCAL command queues, Host-ECB patching, and 4-card PCIe-SHM Fast AllReduce.
- **Simple single-script workflow**: `./run.sh build`, `./run.sh pack`, `./run.sh serve`, `./run.sh bench`, and ready-to-run `Dockerfile` / `docker-compose.yml`.

---

## Live 4× Intel Gaudi2 Benchmarks

Measured end-to-end over the OpenAI `/v1/chat/completions` HTTP/SSE endpoint on 4× Intel Gaudi2 (96 GB HBM2e) using `./run.sh bench`:

### `C=1` Decode Throughput (18.65 ms/step backbone + 3-layer MTP)

| Workload | Decoding Mode | Prompt / Output | TTFT | Decode Throughput |
|---|---|---:|---:|---:|
| Technical prose | Greedy (`T=0`) | 26 / 256 tok | 72 ms | **149.0 tok/s** |
| Reasoning / thinking | Lossless stochastic (`T=1.0, top_p=0.95`) | 49 / 256 tok | 118 ms | **123.9 – 128.5 tok/s** |
| Python code generation | Greedy (`T=0`) | 36 / 256 tok | 88 ms | **176.7 tok/s** |
| Structured JSON edit | Greedy (`T=0`, prompt lookup) | 135 / 97 tok | 222 ms | **377.2 tok/s** |

### Long-Context Prefill & Needle-in-a-Haystack Recall

| Context Length | HTTP TTFT | Effective Prefill Throughput | Needle Recall |
|---:|---:|---:|:---:|
| 4,100 tok | 0.502 s | 8,171 tok/s | PASS |
| 16,384 tok | 1.308 s | **12,524 tok/s** | PASS |
| 32,775 tok | 2.565 s | **12,776 tok/s** | PASS |
| 65,557 tok | 5.334 s | **12,291 tok/s** | PASS |
| 131,084 tok | 11.344 s | **11,556 tok/s** | PASS |
| 16K Multi-Turn Prefix Cache | 1.555 s → **0.118 s** | **13.20× speedup** | PASS |

---

## Architecture Highlights

- **Direct-SCAL C++20 Runtime (`csrc/engine/`)**: submits pre-built MME and TPC Engine Command Buffers directly through `libscal.so` / `libSynapse.so` with hardware fence chaining (`run_chain`, `submit_async(chain_next=true)`), Host-ECB zero-DMA address patching, and a persistent C ABI (`libep4_direct_engine.so`).
- **45 MiB SRAM RMW-MoE Pipeline**: expands FP4 routed expert weights into Gaudi2's 48 MiB on-die SRAM via a dual-issue HW-LUT + VPU TPC-C kernel (`direct_fp4_rmw_2op`), overlapping `SwiGLU`, `Gather`, `ScatterAdd`, and `w13`/`w2` MME GEMMs in a 3-OP schedule with on-device ascending-sorted expert routing (`direct_moe_route_rmw`).
- **Compact `<16 KiB` Decode TPC-C Kernels (`csrc/tpc_core/`, `csrc/engine/kernels/`)**: single-pass 4-head fused MLA softmax (`direct_fsel_m4`/`m5`), fused PV finalize + inverse RoPE + FP8 group quant (`direct_mla_pv_accum_oq`), fused 4-stream mHC residual + RMSNorm + FP8 quant (`direct_hc_post_pre_rmsnorm_fp8`), and hardware-chained Engram layers.
- **4-Card PCIe-SHM Fast AllReduce**: maps a shared host memory ring over PCIe for `R <= 6` decode collectives using AVX-512 BF16 reduction, falling back to HCCL for prefill and large decode batches.
- **CP4 Long-Context Prefill**: 4-way context-parallel macro-chunk prefill with 64-head SRAM FlashMLA, K6 sparse indexer top-512 selection, and 512-token tiled RMW-SRAM MoE.
- **3-Layer DSpark MTP Speculative Decoding**: on-device 3-layer MTP drafting with 32K Markov bigram head, adaptive `S=6` Top-2 root speculative tree verification (both greedy and lossless exact `min(1, p/q)` stochastic), and zero-torch n-gram prompt lookup for structured edits.
- **OpenAI HTTP/SSE Server (`python/dsv41_server/`)**: lockstep 4-rank pod server with paged host-RAM KV prefix caching, streaming SSE (`content` + `reasoning_content` + tool calls), `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, and `/ready`.

---

## Prerequisites

- **Hardware**: 4× Intel Gaudi2 accelerators (96 GB HBM2e each) on a single host.
- **Software**: Intel Gaudi SynapseAI software stack (`1.22.x`, providing `tpc-clang`, `libSynapse.so`, `libscal.so`, `libhcl.so`), CMake ≥ 3.20, C++20 compiler (`g++`), Python ≥ 3.10.
- **Model Weights**: HuggingFace DeepSeek-V4.1-Flash checkpoint directory (containing `safetensors` and `tokenizer.json`).

---

## Quickstart (`./run.sh`)

### 1. Install Python dependencies & build engine

```bash
pip install -r requirements.txt -r requirements-packer.txt
./run.sh build
```

`./run.sh build` compiles all 25 core TPC-C kernels (`csrc/tpc_core/`), all engine TPC-C kernels (`csrc/engine/kernels/`), `libep4_direct_engine.so`, `bench_direct_e2e`, and dumps the MME hardware descriptors into `build/mme_descs/`.

### 2. Pack HuggingFace weights into 4-GPU `.ep4w` shards (one-time)

```bash
./run.sh pack \
  --model /path/to/DeepSeek-V4.1-Flash \
  --out ./packs \
  --workers 16
```

This creates four zero-copy mmap-ready weight packs (`dsv41_tp4ep4_r0.ep4w` .. `dsv41_tp4ep4_r3.ep4w`, ~74.1 GiB each) that load in ~14 seconds.

### 3. Serve the OpenAI-compatible HTTP/SSE API

```bash
./run.sh serve \
  --model /path/to/DeepSeek-V4.1-Flash \
  --packs ./packs \
  --modules 0,1,2,3 \
  --port 8080
```

Add `--detach` (`-d`) to run in the background, then manage with:

```bash
./run.sh status --port 8080
./run.sh bench --url http://127.0.0.1:8080
./run.sh stop
```

### 4. Run CPU-only unit & ABI tests (no HPU required)

```bash
./run.sh test
```

---

## Docker

Build the image (pre-compiles TPC kernels, C++20 engine, and MME descriptors inside the container):

```bash
docker compose build
```

Launch with 4 Gaudi2 cards:

```bash
HOST_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash \
HOST_PACK_DIR=/path/to/packs \
MODULES=0,1,2,3 \
PORT=8080 \
docker compose up -d
```

Or run directly with `docker run`:

```bash
docker run -d --name gaudi2-dsv41 \
  --runtime=habana --ipc=host --network=host \
  --ulimit memlock=-1 --ulimit nofile=65536:65536 --cap-add=SYS_NICE \
  -e HABANA_VISIBLE_DEVICES=0,1,2,3 \
  -e HABANA_VISIBLE_MODULES=0,1,2,3 \
  -e MODULES=0,1,2,3 \
  -e PORT=8080 \
  -v /path/to/DeepSeek-V4.1-Flash:/models/DeepSeek-V4.1-Flash:ro \
  -v /path/to/packs:/packs:ro \
  gaudi2-dsv41:latest
```

---

## OpenAI API Usage

### `curl`

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": "Explain Multi-Head Latent Attention concisely."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
stream = client.chat.completions.create(
    model="DeepSeek-V4.1-Flash",
    messages=[{"role": "user", "content": "Write a Python LRU cache with unit tests."}],
    max_tokens=512,
    temperature=0.0,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)
```

---

## Repository Layout

```text
Gaudi2-dsv41/
├── run.sh                       # Single entry point: build / pack / serve / stop / status / test / bench
├── Dockerfile                   # Reproducible Intel Gaudi2 container image
├── docker-compose.yml           # 4-GPU Docker Compose deployment
├── csrc/
│   ├── tpc_core/                # 25 core standalone Gaudi2 TPC-C kernels & C++20 ABI verifier
│   └── engine/                  # Direct-SCAL C++20 runtime, 40L engine, CP4 prefill, RMW-MoE, MME dumper
├── python/
│   ├── dsv41_server/            # Lockstep 4-rank pod launcher, KV prefix cache, OpenAI HTTP/SSE server
│   └── packer/                  # Offline HF safetensors -> 4-GPU TP4+EP4 .ep4w binary weight packer
├── scripts/
│   └── bench_4gpu.py            # Reproducible HTTP/SSE decode, prefill, needle, and prefix-cache benchmark
└── tests/
    └── test_server_cpu.py       # CPU-only protocol, scheduler, prefix-cache, and API tests
```

---

## Acknowledgements

Special thanks to **1Cat** and **Jchen** for their pioneering open-source Intel Gaudi2 Direct-SCAL, TPC-C kernel, and low-level hardware engineering work that inspired and informed key techniques in this engine.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
