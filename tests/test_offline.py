"""Smoke tests for Phase 0 offline guardrails and hardware baseline integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.common.offline import (
    OFFLINE_ENV_VARS,
    OfflineViolationError,
    assert_loopback_host,
    assert_loopback_url,
    enable_offline_env,
    is_loopback_host,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "localhost", "LOCALHOST", "::1", "[::1]"])
def test_loopback_hosts_accepted(host: str) -> None:
    assert is_loopback_host(host) is True
    assert assert_loopback_host(host)


@pytest.mark.parametrize(
    "host",
    [
        "",
        "   ",
        "0.0.0.0",
        "::",
        "192.168.1.10",
        "10.0.0.1",
        "api.openai.com",
        "huggingface.co",
        "127.0.0.1.evil.com",
        "localhost.localdomain",
    ],
)
def test_non_loopback_hosts_rejected(host: str) -> None:
    assert is_loopback_host(host) is False
    with pytest.raises(OfflineViolationError):
        assert_loopback_host(host)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11435/v1",
        "http://localhost:8080/health",
        "http://[::1]:11435/v1/models",
        "https://127.0.0.1:8443",
    ],
)
def test_loopback_urls_accepted(url: str) -> None:
    assert assert_loopback_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://127.0.0.1:21/file",
        "file:///etc/passwd",
        "http://0.0.0.0:11435/v1",
        "https://api.openai.com/v1/chat/completions",
        "http://127.0.0.1@evil.com/v1",
        "http://user:pass@127.0.0.1:11435/v1",
    ],
)
def test_non_loopback_or_unsafe_urls_rejected(url: str) -> None:
    with pytest.raises(OfflineViolationError):
        assert_loopback_url(url)


def test_enable_offline_env_sets_all_flags() -> None:
    env: dict[str, str] = {}
    applied = enable_offline_env(env)
    assert applied == OFFLINE_ENV_VARS
    for key, expected in OFFLINE_ENV_VARS.items():
        assert env[key] == expected


def test_phase_0_baseline_json_smoke() -> None:
    baseline_path = REPO_ROOT / "evals" / "phase_0" / "baseline.json"
    assert baseline_path.exists(), "Run scripts/profile_hw.py to generate baseline.json"
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert data["verdict"] == "PASS"
    assert data["checks"]["no_null_fields"] is True
    assert data["checks"]["temp_file_cleaned"] is True
    assert data["gpu"]["compute_capability"] == "8.6"
    assert data["nvme_benchmark"]["seq_read_mb_s"] > 0
