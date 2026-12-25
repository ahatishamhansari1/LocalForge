#!/usr/bin/env python3
"""Quick local prompt tester for LocalForge (prints clean reply + tok/s + peak VRAM).

Examples:
  python3 scripts/ask.py "Write a Python function to check if a number is prime."
  python3 scripts/ask.py --temp 0 --max-tokens 256 "Fix: def f(x): return 1/x"
  python3 scripts/ask.py --file my_prompt.txt
  python3 scripts/ask.py                 # interactive mode (type 'exit' to quit)
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_CLI = Path("tools/llama.cpp/build/bin/llama-cli")
DEFAULT_MODEL = Path("models/gguf/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")


def _query_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _extract_reply(stdout: str, prompt: str) -> str:
    lines = stdout.splitlines()
    start_idx = 0
    for i, ln in enumerate(lines):
        if ln.strip() == ">" or ln.startswith("> "):
            start_idx = i + 1
    end_idx = len(lines)
    for i in range(start_idx, len(lines)):
        if "[ Prompt:" in lines[i] or lines[i].strip() == "Exiting...":
            end_idx = i
            break
    reply_lines = lines[start_idx:end_idx]

    # For multi-line prompts, llama-cli may echo trailing prompt lines after '> '
    prompt_tail = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    while reply_lines and reply_lines[0].strip() in prompt_tail:
        reply_lines.pop(0)

    return "\n".join(reply_lines).strip()


def _parse_timings(text: str) -> tuple[float | None, float | None]:
    m = re.search(
        r"Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s", text
    )
    if m:
        return float(m.group(1)), float(m.group(2))
    return None, None


def run_prompt(
    cli: Path,
    model: Path,
    prompt: str,
    *,
    ctx: int,
    max_tokens: int,
    temp: float,
    seed: int,
    cpu_only: bool,
) -> int:
    idle_vram = _query_vram_mib()
    peak_vram = idle_vram or 0
    stop = threading.Event()

    def poll() -> None:
        nonlocal peak_vram
        while not stop.is_set():
            v = _query_vram_mib()
            if v is not None:
                peak_vram = max(peak_vram, v)
            time.sleep(0.05)

    th = threading.Thread(target=poll, daemon=True)
    th.start()

    cmd = [
        str(cli),
        "-m",
        str(model),
        "-ngl",
        "0" if cpu_only else "99",
        "-c",
        str(ctx),
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--temp",
        str(temp),
        "--seed",
        str(seed),
        "-n",
        str(max_tokens),
        "-st",
        "--simple-io",
        "--no-display-prompt",
        "--show-timings",
        "-p",
        prompt,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, check=False, text=True, capture_output=True, stdin=subprocess.DEVNULL
    )
    wall = time.perf_counter() - t0
    stop.set()
    th.join(timeout=2)

    if proc.returncode != 0:
        print(f"[ERROR exit={proc.returncode}]\n{proc.stderr.strip()}", file=sys.stderr)
        return proc.returncode

    reply = _extract_reply(proc.stdout, prompt)
    ptps, gtps = _parse_timings(proc.stdout + "\n" + proc.stderr)
    delta = (peak_vram - idle_vram) if (idle_vram is not None and peak_vram) else None

    print(reply)
    print("-" * 60)
    vram_str = (
        f"{peak_vram} MiB (+{delta} MiB)" if delta is not None else f"{peak_vram} MiB"
    )
    print(
        f"[gen: {gtps} t/s | prompt: {ptps} t/s | wall: {wall:.2f}s | peak VRAM: {vram_str}]"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Quickly test prompts on local GGUF model.")
    parser.add_argument("prompt", nargs="?", help="Prompt text (omit for interactive mode)")
    parser.add_argument("-f", "--file", type=Path, help="Read prompt from a text file")
    parser.add_argument("-m", "--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--cli", type=Path, default=DEFAULT_CLI)
    parser.add_argument("-c", "--ctx", type=int, default=2048)
    parser.add_argument("-n", "--max-tokens", type=int, default=256)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU-only (-ngl 0)")
    args = parser.parse_args()

    if not args.cli.exists():
        print(f"Missing llama-cli at {args.cli}", file=sys.stderr)
        return 1
    if not args.model.exists():
        print(f"Missing model at {args.model}", file=sys.stderr)
        return 1

    if args.file:
        prompt_text = args.file.read_text(encoding="utf-8")
        return run_prompt(
            args.cli,
            args.model,
            prompt_text,
            ctx=args.ctx,
            max_tokens=args.max_tokens,
            temp=args.temp,
            seed=args.seed,
            cpu_only=args.cpu,
        )

    if args.prompt is not None:
        return run_prompt(
            args.cli,
            args.model,
            args.prompt,
            ctx=args.ctx,
            max_tokens=args.max_tokens,
            temp=args.temp,
            seed=args.seed,
            cpu_only=args.cpu,
        )

    print(f"LocalForge Quick Prompt ({args.model.name}) — type 'exit' to quit.")
    while True:
        try:
            line = input("\nprompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.lower() in {"exit", "quit", ":q"}:
            return 0
        run_prompt(
            args.cli,
            args.model,
            line,
            ctx=args.ctx,
            max_tokens=args.max_tokens,
            temp=args.temp,
            seed=args.seed,
            cpu_only=args.cpu,
        )


if __name__ == "__main__":
    raise SystemExit(main())
