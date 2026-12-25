"""Pytest verification for Phase 1 golden coding prompts & measured baselines."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts.run_p1_golden import CLI, MODEL, validate_case

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASE_1_DIR = REPO_ROOT / "evals" / "phase_1"


def test_phase1_evidence_files_pass() -> None:
    for fname in ("build.json", "model.json", "cpu_vs_gpu.json", "vram_curve.json", "golden_baseline.json"):
        fpath = PHASE_1_DIR / fname
        assert fpath.exists(), f"Missing Phase 1 evidence: {fpath}"
        data = json.loads(fpath.read_text(encoding="utf-8"))
        assert data["verdict"] == "PASS", f"{fname} verdict is {data.get('verdict')}"


def test_golden_baseline_determinism_and_correctness() -> None:
    golden_path = PHASE_1_DIR / "golden_baseline.json"
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) == 3

    for case in cases:
        r1 = case["run_1"]
        r2 = case["run_2"]
        assert r1["exit_code"] == 0
        assert r2["exit_code"] == 0
        assert r1["reply"] == r2["reply"] and r1["reply"]
        assert r1["released_cleanly"] is True
        assert r2["released_cleanly"] is True
        assert case["deterministic_byte_match"] is True
        assert case["case_passed"] is True
        valid, detail = validate_case(case["id"], r1["reply"])
        assert valid is True, f"{case['id']} failed re-validation: {detail}"


@pytest.mark.skipif(
    os.environ.get("RUN_GPU_TESTS") != "1",
    reason="Set RUN_GPU_TESTS=1 to run live RTX 2050 inference determinism checks.",
)
def test_live_gpu_golden_smoke() -> None:
    assert CLI.exists(), "llama-cli binary missing"
    assert MODEL.exists(), "0.5B GGUF model missing"
    from scripts.run_p1_golden import GOLDEN_PROMPTS, run_once

    item = GOLDEN_PROMPTS[0]
    r1 = run_once(item["prompt"], item["max_tokens"])
    r2 = run_once(item["prompt"], item["max_tokens"])
    assert r1["exit_code"] == 0 and r2["exit_code"] == 0
    assert r1["reply"] == r2["reply"]
    assert r2["released_cleanly"] is True
    valid, detail = validate_case(item["id"], r1["reply"])
    assert valid is True, detail
