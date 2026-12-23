#!/usr/bin/env python3
"""Hardware baseline profiler for LocalForge (P0.4).

Measures GPU (idle/free/total VRAM, compute capability, power cap, temp),
CPU, RAM/swap, NVMe disk space, and real cold NVMe sequential read/write MB/s
using a temporary 1 GiB file that is always deleted after the test.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import mmap
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil


def _run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def _probe_gpu() -> dict[str, Any]:
    fields = [
        "name",
        "driver_version",
        "compute_cap",
        "memory.used",
        "memory.free",
        "memory.total",
        "enforced.power.limit",
        "power.max_limit",
        "temperature.gpu",
        "utilization.gpu",
    ]
    raw = _run_cmd(
        [
            "nvidia-smi",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ]
    )
    parts = [p.strip() for p in raw.splitlines()[0].split(",")]
    if len(parts) != len(fields):
        raise RuntimeError(f"Unexpected nvidia-smi CSV: {raw}")

    full_header = _run_cmd(["nvidia-smi"])
    cuda_match = re.search(r"CUDA Version:\s*([0-9.]+)", full_header)
    cuda_driver_version = cuda_match.group(1) if cuda_match else "unknown"

    mem_used = int(float(parts[3]))
    mem_free = int(float(parts[4]))
    mem_total = int(float(parts[5]))
    driver_reserved = mem_total - (mem_used + mem_free)

    procs_raw = _run_cmd(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    compute_procs = [ln.strip() for ln in procs_raw.splitlines() if ln.strip()]

    return {
        "name": parts[0],
        "driver_version": parts[1],
        "cuda_driver_version": cuda_driver_version,
        "compute_capability": parts[2],
        "vram_used_mib": mem_used,
        "vram_free_mib": mem_free,
        "vram_total_mib": mem_total,
        "vram_driver_reserved_mib": driver_reserved,
        "power_limit_watts": float(parts[6]),
        "power_max_watts": float(parts[7]),
        "temperature_c": int(float(parts[8])),
        "utilization_pct": int(float(parts[9])),
        "active_compute_processes": len(compute_procs),
        "usable_vram_budget_mib": max(0, mem_free - 256),
    }


def _probe_cpu() -> dict[str, Any]:
    model_name = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                model_name = line.split(":", 1)[1].strip()
                break
    return {
        "model_name": model_name,
        "physical_cores": psutil.cpu_count(logical=False) or 0,
        "logical_threads": psutil.cpu_count(logical=True) or 0,
        "architecture": platform.machine(),
    }


def _probe_memory() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    gib = 1024**3
    return {
        "ram_total_gib": round(vm.total / gib, 2),
        "ram_available_gib": round(vm.available / gib, 2),
        "ram_used_gib": round(vm.used / gib, 2),
        "ram_used_pct": round(vm.percent, 1),
        "swap_total_gib": round(sw.total / gib, 2),
        "swap_used_gib": round(sw.used / gib, 2),
    }


def _probe_disk(target_dir: Path) -> dict[str, Any]:
    usage = psutil.disk_usage(str(target_dir))
    gib = 1024**3
    df_out = _run_cmd(["df", "-P", str(target_dir)]).splitlines()[-1].split()
    device = df_out[0] if df_out else "unknown"
    mount = df_out[5] if len(df_out) >= 6 else str(target_dir)
    return {
        "device": device,
        "mount_point": mount,
        "total_gib": round(usage.total / gib, 2),
        "used_gib": round(usage.used / gib, 2),
        "free_gib": round(usage.free / gib, 2),
        "used_pct": round(usage.percent, 1),
    }


def _benchmark_nvme(bench_dir: Path, size_mib: int = 1024) -> dict[str, Any]:
    """Measure sequential write and cold sequential read MB/s via O_DIRECT (fallback: fadvise)."""
    chunk_bytes = 4 * 1024 * 1024  # 4 MiB aligned chunk
    total_bytes = size_mib * 1024 * 1024
    if total_bytes % chunk_bytes != 0:
        raise ValueError("size_mib must be a multiple of 4")

    # Non-compressible-ish deterministic pattern prevents sparse/zero shortcuts
    seed = os.urandom(64 * 1024)
    block = seed * (chunk_bytes // len(seed))

    fd_tmp, raw_path = tempfile.mkstemp(prefix="localforge_nvme_bench_", suffix=".tmp", dir=bench_dir)
    os.close(fd_tmp)
    tmp_path = Path(raw_path)

    write_mb_s = 0.0
    read_mb_s = 0.0
    read_mode = "unknown"
    file_cleaned = False

    try:
        # 1. Sequential write + fsync
        t0 = time.perf_counter()
        with open(tmp_path, "wb", buffering=0) as wf:
            written = 0
            while written < total_bytes:
                wf.write(block)
                written += chunk_bytes
            wf.flush()
            os.fsync(wf.fileno())
        t1 = time.perf_counter()
        write_mb_s = (total_bytes / (1024 * 1024)) / (t1 - t0)

        # Drop page cache for this file before cold read
        fd_adv = os.open(tmp_path, os.O_RDONLY)
        try:
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(fd_adv, 0, total_bytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd_adv)

        # 2. Cold sequential read — prefer O_DIRECT to bypass Linux page cache
        o_direct = getattr(os, "O_DIRECT", 0)
        if o_direct:
            try:
                buf = mmap.mmap(-1, chunk_bytes)
                fd_r = os.open(tmp_path, os.O_RDONLY | o_direct)
                try:
                    t2 = time.perf_counter()
                    read_total = 0
                    while read_total < total_bytes:
                        n = os.readv(fd_r, [buf])
                        if n == 0:
                            break
                        read_total += n
                    t3 = time.perf_counter()
                    if read_total != total_bytes:
                        raise RuntimeError(f"Short O_DIRECT read: {read_total}/{total_bytes}")
                    read_mb_s = (read_total / (1024 * 1024)) / (t3 - t2)
                    read_mode = "O_DIRECT (bypasses page cache)"
                finally:
                    os.close(fd_r)
                    buf.close()
            except OSError:
                read_mode = ""

        if not read_mode:
            # Fallback: fadvise DONTNEED + unbuffered read
            fd_r = os.open(tmp_path, os.O_RDONLY)
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(fd_r, 0, total_bytes, os.POSIX_FADV_DONTNEED)
                t2 = time.perf_counter()
                read_total = 0
                while read_total < total_bytes:
                    data = os.read(fd_r, chunk_bytes)
                    if not data:
                        break
                    read_total += len(data)
                t3 = time.perf_counter()
                read_mb_s = (read_total / (1024 * 1024)) / (t3 - t2)
                read_mode = "posix_fadvise(DONTNEED)+read"
            finally:
                os.close(fd_r)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
        file_cleaned = not tmp_path.exists()

    read_gb_s = read_mb_s / 1024.0
    # Theoretical I/O-only floor for AirLLM streaming a 4-bit compressed model once per token
    est_airllm_sec_per_tok = {
        "7b_4bit_4gb_est": round(4.0 / read_gb_s, 2) if read_gb_s > 0 else 0.0,
        "14b_4bit_8gb_est": round(8.0 / read_gb_s, 2) if read_gb_s > 0 else 0.0,
        "32b_4bit_18gb_est": round(18.0 / read_gb_s, 2) if read_gb_s > 0 else 0.0,
        "70b_4bit_38gb_est": round(38.0 / read_gb_s, 2) if read_gb_s > 0 else 0.0,
    }

    return {
        "bench_dir": str(bench_dir),
        "test_size_mib": size_mib,
        "chunk_mib": chunk_bytes // (1024 * 1024),
        "seq_write_mb_s": round(write_mb_s, 1),
        "seq_read_mb_s": round(read_mb_s, 1),
        "read_mode": read_mode,
        "temp_file_cleaned": file_cleaned,
        "airllm_theoretical_io_floor_sec_per_tok": est_airllm_sec_per_tok,
    }


def _has_null(obj: Any) -> list[str]:
    found: list[str] = []
    if obj is None:
        return ["<root>"]
    if isinstance(obj, dict):
        for k, v in obj.items():
            if v is None:
                found.append(str(k))
            else:
                found.extend(f"{k}.{sub}" for sub in _has_null(v))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if v is None:
                found.append(f"[{i}]")
            else:
                found.extend(f"[{i}].{sub}" for sub in _has_null(v))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile LocalForge hardware baseline.")
    parser.add_argument(
        "--output",
        default="evals/phase_0/baseline.json",
        help="Destination JSON path (default: evals/phase_0/baseline.json)",
    )
    parser.add_argument(
        "--bench-size-mib",
        type=int,
        default=1024,
        help="Temp file size in MiB for NVMe benchmark (multiple of 4, default: 1024)",
    )
    parser.add_argument(
        "--bench-dir",
        default="/tmp",
        help="Directory on target NVMe for temp benchmark file (default: /tmp)",
    )
    args = parser.parse_args()

    bench_dir = Path(args.bench_dir).resolve()
    out_path = Path(args.output)

    report = {
        "step_id": "P0.4",
        "timestamp_local": dt.datetime.now().isoformat(),
        "os": {
            "platform": platform.platform(),
            "kernel": platform.release(),
            "python": sys.version.split()[0],
        },
        "gpu": _probe_gpu(),
        "cpu": _probe_cpu(),
        "memory": _probe_memory(),
        "disk": _probe_disk(Path.cwd()),
        "nvme_benchmark": _benchmark_nvme(bench_dir, size_mib=args.bench_size_mib),
    }

    null_fields = _has_null(report)
    report["checks"] = {
        "null_fields": null_fields,
        "no_null_fields": len(null_fields) == 0,
        "temp_file_cleaned": bool(report["nvme_benchmark"]["temp_file_cleaned"]),
        "nvme_read_positive": report["nvme_benchmark"]["seq_read_mb_s"] > 0,
    }
    report["verdict"] = (
        "PASS"
        if (
            report["checks"]["no_null_fields"]
            and report["checks"]["temp_file_cleaned"]
            and report["checks"]["nvme_read_positive"]
        )
        else "FAIL"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"VERDICT: {report['verdict']}")
    print(f"Saved: {out_path}")
    print(
        f"GPU: {report['gpu']['name']} (sm_{report['gpu']['compute_capability'].replace('.', '')}) "
        f"| free={report['gpu']['vram_free_mib']} MiB / {report['gpu']['vram_total_mib']} MiB "
        f"| usable_budget={report['gpu']['usable_vram_budget_mib']} MiB | {report['gpu']['temperature_c']}C"
    )
    print(
        f"CPU: {report['cpu']['model_name']} "
        f"({report['cpu']['physical_cores']}C/{report['cpu']['logical_threads']}T)"
    )
    print(
        f"RAM: {report['memory']['ram_available_gib']} / {report['memory']['ram_total_gib']} GiB avail "
        f"| Disk free: {report['disk']['free_gib']} GiB ({report['disk']['device']})"
    )
    nb = report["nvme_benchmark"]
    print(
        f"NVMe ({nb['read_mode']}): write={nb['seq_write_mb_s']} MB/s | "
        f"read={nb['seq_read_mb_s']} MB/s | temp_cleaned={nb['temp_file_cleaned']}"
    )
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
