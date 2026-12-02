#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Single entry-point CLI for DeepSeek-V4.1-Flash 4x Intel Gaudi2 Direct-SCAL engine.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
STATE_DIR="${STATE_DIR:-${ROOT_DIR}/.run}"
POD_PYTHON="${POD_PYTHON:-${PYTHON:-python3}}"
API_PYTHON="${API_PYTHON:-${PYTHON:-python3}}"

MODEL_DIR="${MODEL_DIR:-}"
PACK_DIR="${PACK_DIR:-${ROOT_DIR}/packs}"
MODULES="${MODULES:-0,1,2,3}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
API_KEY="${DSV41_API_KEY:-}"
MAX_BATCH="${MAX_BATCH:-16}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1048576}"
PREFIX_CACHE_GIB="${PREFIX_CACHE_GIB:-64}"
ENGRAM_L1="${ENGRAM_L1:-}"
DETACH=0

usage() {
  cat <<'EOF'
Usage: ./run.sh <command> [options]

Commands:
  build                 Compile TPC kernels, C++20 engine (.so), and MME descriptors
  pack                  Pack HuggingFace safetensors into 4-GPU TP4+EP4 .ep4w files
  serve                 Launch 4-GPU Direct-SCAL engine + OpenAI HTTP/SSE server
  stop                  Gracefully drain and stop a detached server
  status                Check server health and readiness
  test                  Run CPU-only C++20, TPC ABI, and Python server tests
  bench                 Run 4-GPU prefill, C=1 decode, and needle coherency benchmark

Serve options (also configurable via env vars):
  --model DIR           Path to HuggingFace DeepSeek-V4.1-Flash dir (needs tokenizer.json)
  --packs DIR           Path to packed dsv41_tp4ep4_r{0..3}.ep4w dir (default: ./packs)
  --modules LIST        4 Gaudi2 module IDs (default: 0,1,2,3)
  --host IP             Bind host (default: 0.0.0.0)
  --port PORT           HTTP port (default: 8080)
  --api-key KEY         Optional Bearer API key (default: none)
  --max-batch N         Max concurrent decode slots (default: 16)
  --max-seq-len N       Max context length (default: 1048576)
  --prefix-cache-gib G  Host-RAM prefix cache budget per rank in GiB (default: 64)
  --engram-l1 FILE      Optional shared-memory Engram L1 table JSON
  --detach, -d          Run in background (manage with `./run.sh status` / `./run.sh stop`)

Pack options:
  --model DIR           Path to HuggingFace DeepSeek-V4.1-Flash checkpoint
  --out DIR             Output directory for .ep4w files (default: ./packs)
  --workers N           CPU worker threads (default: 16)

Examples:
  ./run.sh build
  ./run.sh pack --model /models/DeepSeek-V4.1-Flash --out /packs
  ./run.sh serve --model /models/DeepSeek-V4.1-Flash --packs /packs --modules 0,1,2,3 --port 8080
  ./run.sh bench --url http://127.0.0.1:8080
EOF
}

cmd_build() {
  local jobs="${JOBS:-$(nproc)}"
  echo "[run.sh] Building Gaudi2 TPC kernels + C++20 Direct-SCAL engine (jobs=${jobs})..."
  cmake -S "${ROOT_DIR}/csrc/engine" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
  cmake --build "${BUILD_DIR}" -j "${jobs}"
  mkdir -p "${BUILD_DIR}/mme_descs"
  if [[ ! -d "${BUILD_DIR}/mme_descs/comp_wkv_bf16_R1" ]]; then
    echo "[run.sh] Generating 507 Gaudi2 MME descriptor templates (CPU-only, ~20s)..."
    "${BUILD_DIR}/dump_mme_descs" --mode all --out-dir "${BUILD_DIR}/mme_descs"
  fi
  echo "[run.sh] Build complete: ${BUILD_DIR}/libep4_direct_engine.so"
}

cmd_pack() {
  local out_dir="${PACK_DIR}"
  local workers=16
  local extra_args=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model) MODEL_DIR="$2"; shift 2 ;;
      --out|--packs) out_dir="$2"; shift 2 ;;
      --workers) workers="$2"; shift 2 ;;
      -h|--help) usage; exit 0 ;;
      *) extra_args+=("$1"); shift ;;
    esac
  done
  if [[ -z "${MODEL_DIR}" ]]; then
    echo "Error: --model DIR is required for 'pack'." >&2
    exit 1
  fi
  mkdir -p "${out_dir}"
  echo "[run.sh] Packing 4-GPU TP4+EP4 weights from ${MODEL_DIR} -> ${out_dir}..."
  PYTHONPATH="${ROOT_DIR}/python" \
  HABANA_VISIBLE_MODULES="" \
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  "${POD_PYTHON}" -m packer.pack_weights \
    --model-dir "${MODEL_DIR}" \
    --out-dir "${out_dir}" \
    --ranks 0,1,2,3 \
    --world-size 4 \
    --workers "${workers}" \
    "${extra_args[@]}"
}

_drain_pod() {
  local sock="$1"
  if [[ ! -S "${sock}" ]]; then
    return 0
  fi
  PYTHONPATH="${ROOT_DIR}/python" "${POD_PYTHON}" - "${sock}" <<'PY' || true
import socket, sys
from dsv41_server import protocol as P
sock = sys.argv[1]
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(5.0)
try:
    s.connect(sock)
    s.sendall(P.encode(P.Drain(deadline_s=30.0)))
finally:
    s.close()
PY
}

cmd_stop() {
  local sock="${STATE_DIR}/pod0.sock"
  if [[ -f "${STATE_DIR}/api.pid" ]]; then
    local api_pid
    api_pid="$(cat "${STATE_DIR}/api.pid")"
    if kill -0 "${api_pid}" 2>/dev/null; then
      echo "[run.sh] Stopping OpenAI API server (pid=${api_pid})..."
      kill -TERM "${api_pid}" 2>/dev/null || true
      for _ in $(seq 1 40); do
        kill -0 "${api_pid}" 2>/dev/null || break
        sleep 0.1
      done
    fi
    rm -f "${STATE_DIR}/api.pid"
  fi
  if [[ -S "${sock}" ]]; then
    echo "[run.sh] Draining 4-GPU pod cleanly..."
    _drain_pod "${sock}"
  fi
  if [[ -f "${STATE_DIR}/pod.pid" ]]; then
    local pod_pid
    pod_pid="$(cat "${STATE_DIR}/pod.pid")"
    if kill -0 "${pod_pid}" 2>/dev/null; then
      for _ in $(seq 1 100); do
        kill -0 "${pod_pid}" 2>/dev/null || break
        sleep 0.2
      done
      if kill -0 "${pod_pid}" 2>/dev/null; then
        kill -TERM "${pod_pid}" 2>/dev/null || true
        for _ in $(seq 1 50); do
          kill -0 "${pod_pid}" 2>/dev/null || break
          sleep 0.2
        done
      fi
    fi
    rm -f "${STATE_DIR}/pod.pid"
    sleep 2
  fi
  rm -f "${sock}" "${STATE_DIR}/pod0.ctrl.sock" "${STATE_DIR}/hccl.rv"
  echo "[run.sh] Stopped."
}

cmd_status() {
  local port="${PORT}"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --port) port="$2"; shift 2 ;;
      *) shift ;;
    esac
  done
  if [[ -f "${STATE_DIR}/pod.pid" ]]; then
    echo "pod_pid=$(cat "${STATE_DIR}/pod.pid") alive=$(kill -0 "$(cat "${STATE_DIR}/pod.pid")" 2>/dev/null && echo yes || echo no)"
  fi
  if [[ -f "${STATE_DIR}/api.pid" ]]; then
    echo "api_pid=$(cat "${STATE_DIR}/api.pid") alive=$(kill -0 "$(cat "${STATE_DIR}/api.pid")" 2>/dev/null && echo yes || echo no)"
  fi
  curl -fsS "http://127.0.0.1:${port}/health" 2>/dev/null && echo "" || echo '{"status":"down"}'
}

cmd_serve() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model) MODEL_DIR="$2"; shift 2 ;;
      --packs) PACK_DIR="$2"; shift 2 ;;
      --modules) MODULES="$2"; shift 2 ;;
      --host) HOST="$2"; shift 2 ;;
      --port) PORT="$2"; shift 2 ;;
      --api-key) API_KEY="$2"; shift 2 ;;
      --max-batch) MAX_BATCH="$2"; shift 2 ;;
      --max-seq-len) MAX_SEQ_LEN="$2"; shift 2 ;;
      --prefix-cache-gib) PREFIX_CACHE_GIB="$2"; shift 2 ;;
      --engram-l1) ENGRAM_L1="$2"; shift 2 ;;
      -d|--detach) DETACH=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
  done

  if [[ -z "${MODEL_DIR}" ]]; then
    echo "Error: --model DIR (or MODEL_DIR env var) is required." >&2
    exit 1
  fi
  local tok_path="${MODEL_DIR}"
  if [[ -d "${tok_path}" ]]; then
    tok_path="${tok_path}/tokenizer.json"
  fi
  if [[ ! -f "${tok_path}" ]]; then
    echo "Error: tokenizer.json not found at ${tok_path}" >&2
    exit 1
  fi
  for r in 0 1 2 3; do
    if [[ ! -f "${PACK_DIR}/dsv41_tp4ep4_r${r}.ep4w" ]]; then
      echo "Error: missing packed weight file ${PACK_DIR}/dsv41_tp4ep4_r${r}.ep4w" >&2
      echo "Run './run.sh pack --model ${MODEL_DIR} --out ${PACK_DIR}' first." >&2
      exit 1
    fi
  done

  if [[ ! -f "${BUILD_DIR}/libep4_direct_engine.so" ]] || [[ ! -d "${BUILD_DIR}/mme_descs/comp_wkv_bf16_R1" ]]; then
    cmd_build
  fi

  mkdir -p "${STATE_DIR}"
  local sock="${STATE_DIR}/pod0.sock"
  local ctrl_sock="${STATE_DIR}/pod0.ctrl.sock"
  local rv_path="${STATE_DIR}/hccl.rv"
  local pod_log="${STATE_DIR}/pod.log"
  local api_log="${STATE_DIR}/api.log"
  rm -f "${sock}" "${ctrl_sock}" "${rv_path}"

  local pod_cmd=(
    "${POD_PYTHON}" -m dsv41_server.pod_launcher
    --modules "${MODULES}"
    --socket "${sock}"
    --ctrl-sock "${ctrl_sock}"
    --hccl-rendezvous "${rv_path}"
    --pack-dir "${PACK_DIR}"
    --lib "${BUILD_DIR}/libep4_direct_engine.so"
    --desc-dir "${BUILD_DIR}/mme_descs"
    --tpc-dirs "${ROOT_DIR}/csrc/tpc_core/build:${BUILD_DIR}/tpc"
    --max-batch "${MAX_BATCH}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --prefix-cache-gib "${PREFIX_CACHE_GIB}"
    --pod-name "dsv41_pod0"
  )
  if [[ -n "${ENGRAM_L1}" ]]; then
    pod_cmd+=(--engram-l1 "${ENGRAM_L1}")
  fi

  local api_cmd=(
    "${API_PYTHON}" -m dsv41_server.openai_api
    --pod-socket "${sock}"
    --tokenizer "${tok_path}"
    --host "${HOST}"
    --port "${PORT}"
    --context-limit "$((MAX_SEQ_LEN - 16))"
  )
  if [[ -n "${API_KEY}" ]]; then
    api_cmd+=(--api-key "${API_KEY}")
  fi

  local launch_prefix=()
  if [[ "${DETACH}" -eq 1 ]]; then
    launch_prefix=(setsid nohup)
  fi

  echo "[run.sh] Starting 4x Gaudi2 Direct-SCAL pod (modules=${MODULES}, packs=${PACK_DIR})..."
  PYTHONPATH="${ROOT_DIR}/python" \
  PYTHONUNBUFFERED=1 \
  HCL_SUBMIT_THRESHOLD="${HCL_SUBMIT_THRESHOLD:-0}" \
  EP4_DIRECT_KV_OFFLOAD="${EP4_DIRECT_KV_OFFLOAD:-0}" \
  EP4_DIRECT_DECODE_RMW_MIN_R="${EP4_DIRECT_DECODE_RMW_MIN_R:-6}" \
  "${launch_prefix[@]}" "${pod_cmd[@]}" </dev/null >"${pod_log}" 2>&1 &
  local pod_pid=$!
  echo "${pod_pid}" > "${STATE_DIR}/pod.pid"

  echo "[run.sh] Starting OpenAI HTTP/SSE API on http://${HOST}:${PORT}..."
  PYTHONPATH="${ROOT_DIR}/python" \
  PYTHONUNBUFFERED=1 \
  "${launch_prefix[@]}" "${api_cmd[@]}" </dev/null >"${api_log}" 2>&1 &
  local api_pid=$!
  echo "${api_pid}" > "${STATE_DIR}/api.pid"

  cleanup() {
    echo ""
    echo "[run.sh] Caught signal, shutting down cleanly..."
    cmd_stop
    exit 0
  }
  if [[ "${DETACH}" -eq 0 ]]; then
    trap cleanup INT TERM
  fi

  echo "[run.sh] Waiting for 4x Gaudi2 engine to load weights and become ready (logs: ${pod_log})..."
  local deadline=$((SECONDS + 240))
  while (( SECONDS < deadline )); do
    if ! kill -0 "${pod_pid}" 2>/dev/null; then
      echo "[run.sh] ERROR: 4-GPU pod exited prematurely. Last 40 lines of ${pod_log}:" >&2
      tail -n 40 "${pod_log}" >&2
      cmd_stop
      exit 1
    fi
    if ! kill -0 "${api_pid}" 2>/dev/null; then
      echo "[run.sh] ERROR: API server exited prematurely. Last 40 lines of ${api_log}:" >&2
      tail -n 40 "${api_log}" >&2
      cmd_stop
      exit 1
    fi
    if curl -fsS "http://127.0.0.1:${PORT}/ready" >/dev/null 2>&1; then
      echo ""
      echo "========================================================================"
      echo " DeepSeek-V4.1-Flash (4x Intel Gaudi2 TP4+EP4) is READY!"
      echo " Endpoint : http://${HOST}:${PORT}/v1/chat/completions"
      echo " Health   : http://127.0.0.1:${PORT}/health"
      echo " Logs     : ${pod_log} | ${api_log}"
      echo "========================================================================"
      if [[ "${DETACH}" -eq 1 ]]; then
        echo "[run.sh] Running in detached mode. Stop cleanly with './run.sh stop'."
        return 0
      fi
      wait "${pod_pid}" "${api_pid}" || true
      cmd_stop
      return 0
    fi
    sleep 1
  done

  echo "[run.sh] ERROR: Timed out waiting for /ready." >&2
  tail -n 40 "${pod_log}" >&2
  cmd_stop
  exit 1
}

cmd_test() {
  if [[ ! -x "${BUILD_DIR}/bench_direct_e2e" ]]; then
    cmd_build
  fi
  echo "[run.sh] 1/3 Running C++20 Direct-SCAL CPU tests..."
  "${BUILD_DIR}/bench_direct_e2e" --test cpu_all
  echo "[run.sh] 2/3 Running TPC kernel ABI verification..."
  make -C "${ROOT_DIR}/csrc/tpc_core" test
  echo "[run.sh] 3/3 Running Python server CPU test suite..."
  PYTHONPATH="${ROOT_DIR}/python" \
  HABANA_VISIBLE_MODULES="" \
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  "${POD_PYTHON}" -m pytest -q "${ROOT_DIR}/tests/test_server_cpu.py"
}

cmd_bench() {
  PYTHONPATH="${ROOT_DIR}/python" "${API_PYTHON}" "${ROOT_DIR}/scripts/bench_4gpu.py" "$@"
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

subcmd="$1"
shift
case "${subcmd}" in
  build)  cmd_build "$@" ;;
  pack)   cmd_pack "$@" ;;
  serve)  cmd_serve "$@" ;;
  stop)   cmd_stop "$@" ;;
  status) cmd_status "$@" ;;
  test)   cmd_test "$@" ;;
  bench)  cmd_bench "$@" ;;
  -h|--help|help) usage ;;
  *) echo "Unknown command: ${subcmd}" >&2; usage; exit 1 ;;
esac
