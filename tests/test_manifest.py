"""Unit tests for the Phase 2 P2.1 models/manifest.json Pydantic schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.hf_runner.manifest import (
    EngineKind,
    ModelEntry,
    ModelFormat,
    ModelManifest,
    ModelRole,
    load_manifest,
    save_manifest_atomic,
)

VALID_SHA = "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32"


def _valid_entry_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "alias": "qwen2.5-coder-0.5b-q4_k_m",
        "repo_id": "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
        "revision_sha": "ebb2015119c907b064c512bf053e945850b5875f",
        "filename": "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
        "local_path": "models/gguf/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
        "quant": "Q4_K_M",
        "format": "gguf",
        "license": "apache-2.0",
        "sha256": VALID_SHA.upper(),  # tests lowercase normalization
        "disk_bytes": 491400064,
        "est_vram_mib": 512,
        "role": "router",
        "engine": "llama_cpp",
        "verified": True,
        "verified_at": "2026-12-24T12:00:00",
    }
    base.update(overrides)
    return base


def test_valid_entry_and_manifest_roundtrip(tmp_path: Path) -> None:
    entry = ModelEntry.model_validate(_valid_entry_dict())
    assert entry.sha256 == VALID_SHA
    assert entry.format is ModelFormat.GGUF
    assert entry.role is ModelRole.ROUTER
    assert entry.engine is EngineKind.LLAMA_CPP

    manifest = ModelManifest()
    manifest.upsert(entry)

    target = tmp_path / "models" / "manifest.json"
    save_manifest_atomic(manifest, target)
    assert target.exists()

    reloaded = load_manifest(target)
    assert reloaded.schema_version == 1
    got = reloaded.get("Qwen2.5-Coder-0.5B-Q4_K_M")  # case-insensitive lookup
    assert got == entry
    assert reloaded.remove(entry.alias) == entry
    assert reloaded.get(entry.alias) is None


def test_cpu_pinned_zero_vram_allowed() -> None:
    entry = ModelEntry.model_validate(
        _valid_entry_dict(
            alias="nomic-embed-text-v1.5",
            repo_id="nomic-ai/nomic-embed-text-v1.5",
            filename="model.onnx",
            local_path="models/hf/nomic/model.onnx",
            quant="INT8",
            format="safetensors",
            est_vram_mib=0,
            role="embedder",
            engine="cpu_onnx",
        )
    )
    assert entry.est_vram_mib == 0


@pytest.mark.parametrize("bad_license", ["", "   ", "unknown", "NONE", "n/a"])
def test_rejects_missing_or_unknown_license(bad_license: str) -> None:
    with pytest.raises(ValidationError):
        ModelEntry.model_validate(_valid_entry_dict(license=bad_license))


def test_rejects_missing_license_key() -> None:
    data = _valid_entry_dict()
    del data["license"]
    with pytest.raises(ValidationError):
        ModelEntry.model_validate(data)


@pytest.mark.parametrize("bad_sha", ["", "abc123", "z" * 64, VALID_SHA[:-1]])
def test_rejects_invalid_sha256(bad_sha: str) -> None:
    with pytest.raises(ValidationError):
        ModelEntry.model_validate(_valid_entry_dict(sha256=bad_sha))


@pytest.mark.parametrize("bad_size", [0, -1, -4096])
def test_rejects_non_positive_disk_bytes(bad_size: int) -> None:
    with pytest.raises(ValidationError):
        ModelEntry.model_validate(_valid_entry_dict(disk_bytes=bad_size))


def test_rejects_negative_vram() -> None:
    with pytest.raises(ValidationError):
        ModelEntry.model_validate(_valid_entry_dict(est_vram_mib=-1))


@pytest.mark.parametrize(
    "field,val",
    [
        ("format", "pickle"),
        ("role", "magic_oracle"),
        ("engine", "cloud_openai"),
        ("repo_id", "no-slash"),
        ("repo_id", "../evil/repo"),
        ("filename", "../secret.gguf"),
        ("local_path", "/etc/passwd"),
        ("local_path", "src/not_models/x.gguf"),
        ("local_path", "models/../escape.gguf"),
        ("alias", "bad alias!"),
    ],
)
def test_rejects_invalid_enums_and_unsafe_paths(field: str, val: Any) -> None:
    with pytest.raises(ValidationError):
        ModelEntry.model_validate(_valid_entry_dict(**{field: val}))


def test_rejects_extra_fields_and_key_alias_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        ModelEntry.model_validate(_valid_entry_dict(unexpected_field=123))

    bad_manifest = {
        "schema_version": 1,
        "models": {"wrong-key": _valid_entry_dict()},
    }
    with pytest.raises(ValidationError):
        ModelManifest.model_validate(bad_manifest)

    corrupt_path = tmp_path / "manifest.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_manifest(corrupt_path)

    missing_path = tmp_path / "does_not_exist.json"
    empty = load_manifest(missing_path)
    assert empty.models == {}
    assert json.loads(empty.model_dump_json()) == {"schema_version": 1, "models": {}}
