#!/usr/bin/env python3
"""Run Phase 1 P1.5 golden coding prompts twice at temp=0 to verify determinism & correctness."""

from __future__ import annotations

import ast
import datetime as dt
import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

CLI = Path("tools/llama.cpp/build/bin/llama-cli")
MODEL = Path("models/gguf/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
OUT_JSON = Path("evals/phase_1/golden_baseline.json")

GOLDEN_PROMPTS: list[dict[str, Any]] = [
    {
        "id": "golden_fibonacci_code",
        "category": "code_generation",
        "prompt": (
            "Write only a Python function fibonacci(n: int) -> list[int] that returns "
            "the first n Fibonacci numbers starting with 0, 1. "
            "Output only a ```python code block with no extra text."
        ),
        "max_tokens": 160,
    },
    {
        "id": "golden_bugfix_code",
        "category": "code_bugfix",
        "prompt": (
            "Fix the ZeroDivisionError bug when nums is empty (return 0.0) in this Python "
            "function and output only a ```python code block:\n\n"
            "def average(nums: list[float]) -> float:\n"
            "    return sum(nums) / len(nums)"
        ),
        "max_tokens": 140,
    },
    {
        "id": "golden_json_tool",
        "category": "structured_json",
        "prompt": (
            'Return ONLY a single valid JSON object (no markdown, no explanation) with keys '
            '"language", "function_name", and "time_complexity" describing a Python '
            "binary_search function."
        ),
        "max_tokens": 96,
    },
]


def query_gpu() -> tuple[int, int, int]:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    u, t, util = [int(x.strip()) for x in raw.splitlines()[0].split(",")]
    return u, t, util


def extract_clean_reply(stdout: str) -> str:
    # llama-cli 1.2.0-dev prints ASCII banner, then '> ' (blank prompt due to --no-display-prompt),
    # then the generated response, ending before '[ Prompt: ... ]' and 'Exiting...'.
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
    reply = "\n".join(lines[start_idx:end_idx]).strip()
    return reply


def parse_timings(text: str) -> tuple[float | None, float | None]:
    m = re.search(
        r"Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s", text
    )
    if m:
        return float(m.group(1)), float(m.group(2))
    return None, None


def extract_python_block(reply: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else reply.strip()


def validate_case(case_id: str, reply: str) -> tuple[bool, str]:
    if case_id == "golden_fibonacci_code":
        code = extract_python_block(reply)
        ast.parse(code)
        ns: dict[str, Any] = {}
        exec(code, ns)  # noqa: S102
        fn = ns.get("fibonacci")
        if not callable(fn):
            return False, "Missing fibonacci() function"
        assert fn(0) == [], f"fibonacci(0)={fn(0)}"
        assert fn(1) == [0], f"fibonacci(1)={fn(1)}"
        assert fn(7) == [0, 1, 1, 2, 3, 5, 8], f"fibonacci(7)={fn(7)}"
        return True, "AST valid; fibonacci(0)==[], (1)==[0], (7)==[0,1,1,2,3,5,8]"

    if case_id == "golden_bugfix_code":
        code = extract_python_block(reply)
        ast.parse(code)
        ns = {}
        exec(code, ns)  # noqa: S102
        fn = ns.get("average")
        if not callable(fn):
            return False, "Missing average() function"
        assert fn([]) == 0.0, f"average([])={fn([])}"
        assert abs(fn([2.0, 4.0, 6.0]) - 4.0) < 1e-9
        return True, "AST valid; average([])==0.0 (ZeroDivisionError fixed), average([2,4,6])==4.0"

    if case_id == "golden_json_tool":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip(), flags=re.IGNORECASE)
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return False, f"No JSON object found in: {reply!r}"
        obj = json.loads(m.group(0))
        for k in ("language", "function_name", "time_complexity"):
            if k not in obj:
                return False, f"Missing key {k}"
        if str(obj["language"]).lower() != "python":
            return False, f"Unexpected language: {obj['language']}"
        if "binary" not in str(obj["function_name"]).lower():
            return False, f"Unexpected function_name: {obj['function_name']}"
        if "log" not in str(obj["time_complexity"]).lower():
            return False, f"Unexpected time_complexity: {obj['time_complexity']}"
        return True, f"Valid JSON keys & semantics: {obj}"

    return False, f"Unknown case {case_id}"


def run_once(prompt: str, max_tokens: int) -> dict[str, Any]:
    idle_before, _, _ = query_gpu()
    peak_vram = idle_before
    peak_temp = 0
    stop = threading.Event()

    def poll() -> None:
        nonlocal peak_vram, peak_temp
        while not stop.is_set():
            try:
                u, t, _ = query_gpu()
                peak_vram = max(peak_vram, u)
                peak_temp = max(peak_temp, t)
            except (subprocess.SubprocessError, ValueError):
                time.sleep(0.04)
                continue
            time.sleep(0.04)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    cmd = [
        str(CLI),
        "-m",
        str(MODEL),
        "-ngl",
        "99",
        "-c",
        "2048",
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--temp",
        "0",
        "--seed",
        "42",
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
        cmd, check=False, text=True, capture_output=True, timeout=120, stdin=subprocess.DEVNULL
    )
    wall = time.perf_counter() - t0
    stop.set()
    th.join(timeout=2)
    time.sleep(0.35)
    idle_after, _, _ = query_gpu()

    combined = proc.stdout + "\n" + proc.stderr
    ptps, gtps = parse_timings(combined)
    reply = extract_clean_reply(proc.stdout)
    return {
        "exit_code": proc.returncode,
        "wall_seconds": round(wall, 3),
        "prompt_eval_tps": ptps,
        "eval_tps": gtps,
        "idle_before_mib": idle_before,
        "peak_vram_mib": peak_vram,
        "idle_after_mib": idle_after,
        "released_cleanly": abs(idle_after - idle_before) <= 50,
        "peak_temp_c": peak_temp,
        "reply": reply,
    }


def main() -> int:
    results: list[dict[str, Any]] = []
    all_passed = True

    for item in GOLDEN_PROMPTS:
        r1 = run_once(item["prompt"], item["max_tokens"])
        r2 = run_once(item["prompt"], item["max_tokens"])
        deterministic = (r1["reply"] == r2["reply"]) and bool(r1["reply"])
        try:
            valid, detail = validate_case(item["id"], r1["reply"])
        except (SyntaxError, AssertionError, json.JSONDecodeError, ValueError, KeyError) as exc:
            valid, detail = False, f"Validation error: {exc}"

        case_ok = (
            r1["exit_code"] == 0
            and r2["exit_code"] == 0
            and deterministic
            and valid
            and r1["released_cleanly"]
            and r2["released_cleanly"]
        )
        if not case_ok:
            all_passed = False

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "run_1": r1,
                "run_2": r2,
                "deterministic_byte_match": deterministic,
                "functional_valid": valid,
                "validation_detail": detail,
                "case_passed": case_ok,
            }
        )
        print(
            f"[{item['id']}] pass={case_ok} | det={deterministic} | valid={valid} "
            f"| gen={r1['eval_tps']} t/s | peak={r1['peak_vram_mib']} MiB | {detail}"
        )

    evidence = {
        "step_id": "P1.5",
        "timestamp_local": dt.datetime.now().isoformat(),
        "title": "Golden coding prompts determinism & functional verification",
        "verdict": "PASS" if all_passed else "FAIL",
        "git_branch": subprocess.check_output(
            ["git", "branch", "--show-current"], text=True
        ).strip(),
        "model": str(MODEL),
        "flags": "-ngl 99 -c 2048 -fa on -ctk q8_0 -ctv q8_0 --temp 0 --seed 42",
        "cases": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("OVERALL VERDICT:", evidence["verdict"])
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
