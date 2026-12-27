#!/usr/bin/env python3
"""Turnkey 1x / 2x GH200 DDP Launcher for `surface_model.train` over High-Speed Private VPC.

Features:
  - Zero hardcoded scroll names, host IPs, or dataset paths.
  - Supports 1-node (single-GPU) and N-node (`torchrun --nnodes=N --nproc_per_node=1`) DDP.
  - Auto-detects `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` matching `--master-addr`.
  - Optionally pre-syncs training/validation dataset directories over private VPC (`rsync`).
  - Wraps GPU execution on every node with `flock /tmp/gh200_gpu.lock` so GPU jobs never collide.

Example (2x GH200 DDP over 50 Gbps VPC):
  python -m surface_model.launch_ddp \
    --hosts <HOST0_VPC_IP>,<HOST1_VPC_IP> \
    --master-addr <HOST0_VPC_IP> \
    --repo-dir /path/to/repo \
    -- --data-dir ... --out ... --compile --bf16-master-weights --no-grad-ckpt --batch-size 6 --accum 1
"""
from __future__ import annotations

import argparse
import shlex
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Sequence, Set


def _local_host_aliases() -> Set[str]:
    aliases: Set[str] = {"local", "localhost", "127.0.0.1", socket.gethostname()}
    try:
        res = subprocess.run(["hostname", "-I"], capture_output=True, text=True, check=False)
        for tok in res.stdout.split():
            if tok.strip():
                aliases.add(tok.strip())
    except Exception:
        pass
    return aliases


def _ssh_cmd(host: str, remote_cmd: str) -> List[str]:
    if host in _local_host_aliases():
        return ["bash", "-lc", remote_cmd]
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        host,
        remote_cmd,
    ]


def detect_iface_for_ip(host: str, ip_prefix: str) -> str:
    """Detect the network interface name owning `ip_prefix` (or matching /16 subnet) on `host`."""
    # Match exact IP first, then /16 prefix (e.g. 172.26.)
    parts = ip_prefix.split(".")
    subnet = ".".join(parts[:2]) + "." if len(parts) >= 2 else ip_prefix
    probe = (
        f"ip -o -4 addr show | awk '$4 ~ /^{ip_prefix}\\// {{print $2; exit}}' ; "
        f"ip -o -4 addr show | awk '$4 ~ /^{subnet}/ {{print $2; exit}}'"
    )
    res = subprocess.run(_ssh_cmd(host, probe), capture_output=True, text=True, check=False)
    for line in res.stdout.splitlines():
        if line.strip():
            return line.strip()
    return ""


def sync_paths_to_workers(
    master_host: str,
    worker_hosts: Sequence[str],
    paths: Sequence[str],
) -> None:
    """Fast parallel `rsync` of dataset/checkpoint paths from master to worker nodes over VPC."""
    if not paths or not worker_hosts:
        return
    t0 = time.perf_counter()

    def _sync_one(worker: str, src_path: str) -> None:
        p = src_path.rstrip("/")
        parent = str(Path(p).parent)
        # Ensure parent dir exists on worker, then rsync from master -> worker over VPC
        cmd = (
            f"ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new {shlex.quote(worker)} "
            f"'mkdir -p {shlex.quote(parent)}' && "
            f"rsync -a --info=stats1 {shlex.quote(p)}/ "
            f"{shlex.quote(worker)}:{shlex.quote(p)}/"
        )
        subprocess.run(_ssh_cmd(master_host, cmd), check=True)

    with ThreadPoolExecutor(max_workers=min(4, len(worker_hosts) * len(paths))) as pool:
        futs = [pool.submit(_sync_one, w, p) for w in worker_hosts for p in paths]
        for f in futs:
            f.result()
    print(f"[ddp-launch] Synced {len(paths)} path(s) to {len(worker_hosts)} worker(s) in {time.perf_counter() - t0:.1f}s", flush=True)


def build_node_command(
    *,
    repo_dir: str,
    python_bin: str,
    torchrun_bin: str,
    nnodes: int,
    node_rank: int,
    master_addr: str,
    master_port: int,
    iface: str,
    gpu_lock: str,
    inductor_cache: str,
    train_args: Sequence[str],
) -> str:
    env_exports = [
        f"cd {shlex.quote(repo_dir)}",
        f"export PYTHONPATH={shlex.quote(repo_dir)}:{shlex.quote(repo_dir + '/work')}",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "export OMP_NUM_THREADS=1",
        "export OPENBLAS_NUM_THREADS=1",
        "export MKL_NUM_THREADS=1",
        "export NUMEXPR_NUM_THREADS=1",
        f"export TORCHINDUCTOR_CACHE_DIR={shlex.quote(inductor_cache)}",
    ]
    if iface:
        env_exports.append(f"export NCCL_SOCKET_IFNAME={shlex.quote(iface)}")
        env_exports.append(f"export GLOO_SOCKET_IFNAME={shlex.quote(iface)}")
    if nnodes > 1:
        env_exports.append("export NCCL_IB_DISABLE=1")
        env_exports.append("export NCCL_DEBUG=WARN")

    quoted_train_args = " ".join(shlex.quote(a) for a in train_args)
    if nnodes == 1:
        inner = f"{shlex.quote(python_bin)} -u -m surface_model.train {quoted_train_args}"
    else:
        inner = (
            f"{shlex.quote(torchrun_bin)} "
            f"--nnodes={nnodes} --nproc_per_node=1 --node_rank={node_rank} "
            f"--master_addr={shlex.quote(master_addr)} --master_port={master_port} "
            f"-m surface_model.train {quoted_train_args}"
        )

    body = " && ".join(env_exports + [inner])
    if gpu_lock:
        return f"flock {shlex.quote(gpu_lock)} bash -lc {shlex.quote(body)}"
    return body


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hosts", default="local", help="Comma-separated SSH hostnames/IPs (first host is rank 0)")
    p.add_argument("--master-addr", default="127.0.0.1", help="Private VPC IP of rank-0 master node")
    p.add_argument("--master-port", type=int, default=29505)
    p.add_argument("--repo-dir", default="/home/ubuntu/qual-reverse-eng")
    p.add_argument("--python-bin", default=".venv/bin/python")
    p.add_argument("--torchrun-bin", default=".venv/bin/torchrun")
    p.add_argument("--inductor-cache", default="/home/ubuntu/qual-reverse-eng/runs/.inductor_cache")
    p.add_argument("--gpu-lock", default="/tmp/gh200_gpu.lock")
    p.add_argument("--sync-dir", action="append", default=[], help="Optional directory to rsync from rank-0 to workers before launch")
    p.add_argument("--dry-run", action="store_true", help="Print resolved node commands without executing")
    p.add_argument("train_args", nargs=argparse.REMAINDER, help="Arguments passed directly to `surface_model.train` (prefix with `--`)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    train_args = list(args.train_args)
    if train_args and train_args[0] == "--":
        train_args = train_args[1:]
    if not train_args:
        raise SystemExit("Pass `surface_model.train` arguments after `--`")

    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    nnodes = len(hosts)

    if nnodes > 1 and args.sync_dir and not args.dry_run:
        sync_paths_to_workers(hosts[0], hosts[1:], args.sync_dir)

    cmds = []
    for node_rank, host in enumerate(hosts):
        iface = "" if (nnodes == 1 or args.dry_run) else detect_iface_for_ip(host, args.master_addr)
        cmd = build_node_command(
            repo_dir=args.repo_dir,
            python_bin=args.python_bin,
            torchrun_bin=args.torchrun_bin,
            nnodes=nnodes,
            node_rank=node_rank,
            master_addr=args.master_addr,
            master_port=args.master_port,
            iface=iface,
            gpu_lock=args.gpu_lock,
            inductor_cache=args.inductor_cache,
            train_args=train_args,
        )
        cmds.append((node_rank, host, cmd))

    if args.dry_run:
        for r, h, c in cmds:
            print(f"[rank {r} @ {h}] {c}")
        return 0

    procs = []
    t0 = time.perf_counter()
    for r, h, c in cmds:
        print(f"[ddp-launch] Starting rank {r}/{nnodes} on {h}", flush=True)
        procs.append((r, h, subprocess.Popen(_ssh_cmd(h, c))))

    rc = 0
    finished: Set[int] = set()
    while len(finished) < len(procs):
        for r, h, p in procs:
            if r in finished:
                continue
            code = p.poll()
            if code is not None:
                finished.add(r)
                if code != 0:
                    print(f"[ddp-launch] ERROR: rank {r} on {h} exited with code {code}", file=sys.stderr, flush=True)
                    rc = code
                    for r2, _, p2 in procs:
                        if r2 not in finished and p2.poll() is None:
                            p2.terminate()
        if len(finished) < len(procs):
            time.sleep(0.5)
    print(f"[ddp-launch] Completed in {(time.perf_counter() - t0)/60.0:.2f} min (exit={rc})", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
