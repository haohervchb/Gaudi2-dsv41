#!/usr/bin/env python3
"""PyTorch-Free 4-Rank Direct-SCAL Pod Supervisor & Launcher (`python/dsv41_server/pod_launcher.py`).

Launches and supervises `W` (default `4`) `pod_server.py` rank processes sharing one
HCCL rendezvous file + one local binary lockstep control channel (`< 0.5 s` Python startup,
ZERO `torch`/`torchrun` imports!).

Features:
  - Sets `HABANA_VISIBLE_MODULES`, `HLS_MODULE_ID`, `INIT_HCCL_ON_ACQUIRE=true`, `HCCL_COMM_ID`,
    `RANK`, `WORLD_SIZE` cleanly per rank (`--mock` forces `HABANA_VISIBLE_MODULES=""` so CPU tests
    never touch `/dev/accel/*`),
  - Cleans up stale HCCL rendezvous file and Unix sockets before launch and on exit,
  - Clean `SIGTERM`/`SIGINT` forwarding to all child ranks,
  - Clean `P.Drain` shutdown: when Rank 0 exits with code `0`, waits for Worker Ranks `1..W-1`
    (notified via `OP_DRAIN_STOP`) to exit cleanly with ZERO hanging children,
  - Fail-fast sibling teardown if any rank crashes with non-zero exit code.

Usage:
  python3 python/dsv41_server/pod_launcher.py \\
      --modules 0,1,2,3 \\
      --socket /tmp/ep4_direct_pod0.sock \\
      --pack-dir packs \\
      --lib build/libep4_direct_engine.so \\
      --pod-name direct_pod0

  # Pure-CPU 4-rank lockstep mock pod:
  python3 python/dsv41_server/pod_launcher.py \\
      --modules 0,1,2,3 --socket /tmp/ep4_mock_pod0.sock --pod-name mock_pod0 --mock
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

SUITE_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = SUITE_DIR / "pod_server.py"


def _detect_module_numa(mod_id: int) -> int | None:
    """Return the NUMA node owning Gaudi2 module `mod_id`, or None if unavailable."""
    try:
        for dev in sorted(Path("/sys/class/accel").glob("accel*")):
            mid_p = dev / "device" / "module_id"
            numa_p = dev / "device" / "numa_node"
            if mid_p.is_file() and numa_p.is_file():
                if int(mid_p.read_text().strip()) == mod_id:
                    numa = int(numa_p.read_text().strip())
                    return numa if numa >= 0 else None
    except Exception:
        return None
    return None


def _unlink_quiet(path: str | Path | None) -> None:
    if not path:
        return
    try:
        p = Path(path)
        if p.exists() or p.is_symlink():
            p.unlink()
    except OSError:
        pass


def _default_hccl_comm_id(pod_name: str) -> str:
    h = int.from_bytes(hashlib.blake2b(pod_name.encode("utf-8"), digest_size=2).digest(), "little")
    port = 29600 + (h % 300)
    return f"127.0.0.1:{port}"


class DirectPodLauncher:
    """Supervises `world_size` child `pod_server.py` rank processes."""

    def __init__(
        self,
        *,
        modules: Sequence[int],
        socket_path: str,
        pack_dir: str = "packs",
        pack_prefix: str = "dsv41_tp4ep4",
        lib_path: str = "build/libep4_direct_engine.so",
        desc_dir: str = "build/mme_descs",
        tpc_dirs: str = "csrc/tpc_core/build:build/tpc",
        engram_l1: str = "",
        pod_name: str = "direct_pod0",
        ctrl_sock: str = "",
        ctrl_port: int = 0,
        hccl_rendezvous: str = "",
        hccl_comm_id: str = "",
        max_batch: int = 32,
        max_seq_len: int = 1048576,
        max_draft: int = 15,
        heartbeat_s: float = 2.0,
        heartbeat_shm: str = "",
        prefix_cache_gib: float = 64.0,
        prefix_min_tokens: int = 128,
        prefix_page_tokens: int = 128,
        prefix_checkpoint_stride: int = 4096,
        no_prefix_cache: bool = False,
        no_prompt_lookup: bool = False,
        enable_hot_tp4: bool = False,
        mock: bool = False,
        mock_prefill_tok_delay_ms: float = 0.0,
        python_exe: str | None = None,
    ) -> None:
        if not modules:
            raise ValueError("modules must be non-empty (e.g. [0, 2, 3, 5])")
        self.modules = [int(m) for m in modules]
        self.world_size = len(self.modules)
        self.socket_path = str(socket_path)
        self.pack_dir = str(pack_dir)
        self.pack_prefix = str(pack_prefix)
        self.lib_path = str(lib_path)
        self.desc_dir = str(desc_dir)
        self.tpc_dirs = str(tpc_dirs)
        self.engram_l1 = str(engram_l1)
        self.pod_name = str(pod_name)
        self.ctrl_port = int(ctrl_port)
        self.ctrl_sock = ctrl_sock if ctrl_sock else ("" if self.ctrl_port else f"{self.socket_path}.ctrl.sock")
        self.hccl_rendezvous = hccl_rendezvous or f"/tmp/ep4_direct_hccl_{self.pod_name}_{os.getpid()}.rv"
        self.hccl_comm_id = hccl_comm_id or _default_hccl_comm_id(self.pod_name)
        self.max_batch = int(max_batch)
        self.max_seq_len = int(max_seq_len)
        self.max_draft = int(max_draft)
        self.heartbeat_s = float(heartbeat_s)
        self.heartbeat_shm = str(heartbeat_shm)
        self.prefix_cache_gib = float(prefix_cache_gib)
        self.prefix_min_tokens = int(prefix_min_tokens)
        self.prefix_page_tokens = int(prefix_page_tokens)
        self.prefix_checkpoint_stride = int(prefix_checkpoint_stride)
        self.no_prefix_cache = bool(no_prefix_cache)
        self.no_prompt_lookup = bool(no_prompt_lookup)
        self.enable_hot_tp4 = bool(enable_hot_tp4)
        self.mock = bool(mock)
        self.mock_prefill_tok_delay_ms = float(mock_prefill_tok_delay_ms)
        self.python_exe = python_exe or sys.executable

        self.procs: list[subprocess.Popen[bytes]] = []
        self._stop_requested = False

    def _build_cmd_and_env(self, rank: int) -> tuple[list[str], dict[str, str]]:
        mod_id = self.modules[rank]
        pack_path = str(Path(self.pack_dir) / f"{self.pack_prefix}_r{rank}.ep4w")
        numa_prefix: list[str] = []
        if not self.mock and os.environ.get("EP4_DIRECT_NUMA_BIND", "1") != "0":
            numactl = shutil.which("numactl")
            numa = _detect_module_numa(mod_id) if numactl else None
            if numactl and numa is not None:
                numa_prefix = [numactl, f"--cpunodebind={numa}", f"--preferred={numa}"]
        cmd = numa_prefix + [
            self.python_exe,
            str(SERVER_SCRIPT),
            "--rank",
            str(rank),
            "--world-size",
            str(self.world_size),
            "--module-id",
            str(mod_id),
            "--pack-path",
            pack_path,
            "--lib",
            self.lib_path,
            "--desc-dir",
            self.desc_dir,
            "--tpc-dirs",
            self.tpc_dirs,
            "--engram-l1",
            self.engram_l1,
            "--hccl-rendezvous",
            self.hccl_rendezvous,
            "--max-batch",
            str(self.max_batch),
            "--max-seq-len",
            str(self.max_seq_len),
            "--max-draft",
            str(self.max_draft),
            "--pod-name",
            self.pod_name,
            "--heartbeat-s",
            str(self.heartbeat_s),
            "--prefix-cache-gib",
            str(self.prefix_cache_gib),
            "--prefix-min-tokens",
            str(self.prefix_min_tokens),
            "--prefix-page-tokens",
            str(self.prefix_page_tokens),
            "--prefix-checkpoint-stride",
            str(self.prefix_checkpoint_stride),
        ]
        if rank == 0:
            cmd += ["--socket", self.socket_path]
        if self.world_size > 1:
            if self.ctrl_sock:
                cmd += ["--ctrl-sock", self.ctrl_sock]
            elif self.ctrl_port:
                cmd += ["--ctrl-port", str(self.ctrl_port)]
        if self.heartbeat_shm:
            cmd += ["--heartbeat-shm", self.heartbeat_shm]
        if self.no_prefix_cache:
            cmd.append("--no-prefix-cache")
        if self.no_prompt_lookup:
            cmd.append("--no-prompt-lookup")
        if self.enable_hot_tp4:
            cmd.append("--enable-hot-tp4")
        if self.mock:
            cmd.append("--mock")
            if self.mock_prefill_tok_delay_ms > 0.0:
                cmd += ["--mock-prefill-tok-delay-ms", str(self.mock_prefill_tok_delay_ms)]

        env = os.environ.copy()
        env["RANK"] = str(rank)
        env["WORLD_SIZE"] = str(self.world_size)
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        if self.mock:
            env["HABANA_VISIBLE_MODULES"] = ""
            env.pop("HLS_MODULE_ID", None)
        else:
            env["HABANA_VISIBLE_MODULES"] = ",".join(str(m) for m in self.modules)
            env["HLS_MODULE_ID"] = str(mod_id)
            env["INIT_HCCL_ON_ACQUIRE"] = "true"
            env["HCCL_COMM_ID"] = self.hccl_comm_id
            # Prevent Synapse synStreamQuery(synBusy) spin-poll & HCL sync debug tools from flooding
            # hundreds of MB/min of disk logs under concurrent multi-rank decode!
            for _lk in (
                "LOG_LEVEL_ALL",
                "LOG_LEVEL_SYN_API",
                "LOG_LEVEL_SYN_STREAM",
                "LOG_LEVEL_HCL",
                "LOG_LEVEL_SYN_SYNC_DBG_TOOL",
                "LOG_LEVEL_HCL_SYNC_DBG_TOOL",
            ):
                env.setdefault(_lk, "6")
        return cmd, env

    def start(self) -> None:
        """Clean stale rendezvous/sockets and spawn all `world_size` rank child processes."""
        _unlink_quiet(self.hccl_rendezvous)
        _unlink_quiet(self.socket_path)
        if self.ctrl_sock:
            _unlink_quiet(self.ctrl_sock)

        self.procs = []
        for rank in range(self.world_size):
            cmd, env = self._build_cmd_and_env(rank)
            p = subprocess.Popen(cmd, env=env)
            self.procs.append(p)

    def terminate_all(self, grace_s: float = 8.0) -> None:
        """Forward SIGTERM to all alive children, wait up to `grace_s`, then SIGKILL stragglers."""
        self._stop_requested = True
        for p in self.procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass
        deadline = time.monotonic() + max(0.2, float(grace_s))
        while time.monotonic() < deadline:
            if all(p.poll() is not None for p in self.procs):
                break
            time.sleep(0.05)
        for p in self.procs:
            if p.poll() is None:
                try:
                    p.kill()
                except OSError:
                    pass
        for p in self.procs:
            try:
                p.wait(timeout=2.0)
            except Exception:
                pass
        self.cleanup_files()

    def cleanup_files(self) -> None:
        _unlink_quiet(self.hccl_rendezvous)
        if self.ctrl_sock:
            _unlink_quiet(self.ctrl_sock)

    def wait(self, drain_grace_s: float = 10.0) -> int:
        """Monitor child ranks until clean Rank-0 drain exit (code 0) or first rank crash."""
        try:
            while True:
                if self._stop_requested:
                    self.terminate_all(grace_s=drain_grace_s)
                    return 0

                codes = [p.poll() for p in self.procs]
                r0_rc = codes[0]
                if r0_rc is not None:
                    # Rank 0 exited: if clean (0, e.g. P.Drain), give workers `drain_grace_s` to exit after OP_DRAIN_STOP!
                    if r0_rc == 0:
                        deadline = time.monotonic() + float(drain_grace_s)
                        while time.monotonic() < deadline:
                            if all(p.poll() is not None for p in self.procs):
                                break
                            time.sleep(0.02)
                        worker_rcs = [p.poll() for p in self.procs[1:]]
                        if any(rc is None for rc in worker_rcs):
                            self.terminate_all(grace_s=2.0)
                            return 1
                        self.cleanup_files()
                        return 0 if all(rc == 0 for rc in worker_rcs) else next(rc for rc in worker_rcs if rc != 0)
                    # Rank 0 crashed -> tear down all workers immediately
                    self.terminate_all(grace_s=3.0)
                    return int(r0_rc)

                # Check if any worker rank exited while Rank 0 is still shutting down
                for rk in range(1, self.world_size):
                    if codes[rk] is not None:
                        rc = int(codes[rk])
                        if rc != 0:
                            # Genuine worker crash -> tear down all siblings immediately
                            self.terminate_all(grace_s=3.0)
                            return rc
                        # Worker exited cleanly with rc == 0 (e.g. finished OP_DRAIN_STOP slightly before Rank 0!)
                        deadline = time.monotonic() + float(drain_grace_s)
                        while time.monotonic() < deadline:
                            if all(p.poll() is not None for p in self.procs):
                                break
                            time.sleep(0.02)
                        final_rcs = [p.poll() for p in self.procs]
                        if any(c is None for c in final_rcs):
                            self.terminate_all(grace_s=2.0)
                            return 1
                        self.cleanup_files()
                        return 0 if all(c == 0 for c in final_rcs) else next(c for c in final_rcs if c != 0)

                time.sleep(0.05)
        finally:
            self.cleanup_files()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="PyTorch-free 4-rank Direct-SCAL pod launcher.")
    ap.add_argument("--modules", default="0,1,2,3", help="Comma-separated Gaudi2 HLS module IDs (length = world_size)")
    ap.add_argument("--socket", required=True, help="Client-facing Unix socket path for Rank 0")
    ap.add_argument("--pack-dir", default="packs")
    ap.add_argument("--pack-prefix", default="dsv41_tp4ep4")
    ap.add_argument("--lib", default="build/libep4_direct_engine.so")
    ap.add_argument("--desc-dir", default="build/mme_descs")
    ap.add_argument("--tpc-dirs", default="csrc/tpc_core/build:build/tpc")
    ap.add_argument("--engram-l1-json", "--engram-l1", dest="engram_l1", default="")
    ap.add_argument("--pod-name", default="direct_pod0")
    ap.add_argument("--ctrl-sock", default="", help="Rank-0 <-> workers Unix control socket (default: <socket>.ctrl.sock)")
    ap.add_argument("--ctrl-port", type=int, default=0, help="Optional loopback TCP control port instead of Unix ctrl-sock")
    ap.add_argument("--hccl-rendezvous", default="", help="Shared HCCL unique-ID rendezvous file path")
    ap.add_argument("--hccl-comm-id", default="", help="HCCL_COMM_ID host:port (default: derived unique 127.0.0.1:port)")
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=1048576)
    ap.add_argument("--max-draft", type=int, default=15)
    ap.add_argument("--heartbeat-s", type=float, default=2.0)
    ap.add_argument("--heartbeat-shm", default="")
    ap.add_argument("--prefix-cache-gib", type=float, default=64.0)
    ap.add_argument("--prefix-min-tokens", type=int, default=128)
    ap.add_argument("--prefix-page-tokens", type=int, default=128)
    ap.add_argument("--prefix-checkpoint-stride", type=int, default=4096)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--no-prompt-lookup", action="store_true")
    ap.add_argument("--enable-hot-tp4", action="store_true", default=False, help="Enable pre-sliced Top-R Hot-Expert TP4 banks (default: off)")
    ap.add_argument("--mock", action="store_true", help="Pure-CPU 4-rank mock pod (never touches HPU)")
    ap.add_argument("--mock-prefill-tok-delay-ms", type=float, default=0.0)
    ap.add_argument("--python", default=sys.executable, help="Python executable for child rank processes")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mods = [int(x.strip()) for x in args.modules.split(",") if x.strip()]
    launcher = DirectPodLauncher(
        modules=mods,
        socket_path=args.socket,
        pack_dir=args.pack_dir,
        pack_prefix=args.pack_prefix,
        lib_path=args.lib,
        desc_dir=args.desc_dir,
        tpc_dirs=args.tpc_dirs,
        engram_l1=args.engram_l1,
        pod_name=args.pod_name,
        ctrl_sock=args.ctrl_sock,
        ctrl_port=args.ctrl_port,
        hccl_rendezvous=args.hccl_rendezvous,
        hccl_comm_id=args.hccl_comm_id,
        max_batch=args.max_batch,
        max_seq_len=args.max_seq_len,
        max_draft=args.max_draft,
        heartbeat_s=args.heartbeat_s,
        heartbeat_shm=args.heartbeat_shm,
        prefix_cache_gib=args.prefix_cache_gib,
        prefix_min_tokens=args.prefix_min_tokens,
        prefix_page_tokens=args.prefix_page_tokens,
        prefix_checkpoint_stride=args.prefix_checkpoint_stride,
        no_prefix_cache=args.no_prefix_cache,
        no_prompt_lookup=args.no_prompt_lookup,
        enable_hot_tp4=args.enable_hot_tp4,
        mock=args.mock,
        mock_prefill_tok_delay_ms=args.mock_prefill_tok_delay_ms,
        python_exe=args.python,
    )

    def _on_sig(_signum: int, _frame: object) -> None:
        launcher._stop_requested = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    launcher.start()
    try:
        return launcher.wait()
    except KeyboardInterrupt:
        launcher.terminate_all()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
