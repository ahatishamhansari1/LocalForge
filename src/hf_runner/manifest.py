"""Pydantic schema and atomic persistence for models/manifest.json (P2.1)."""

from __future__ import annotations

import os
import re
import tempfile
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DEFAULT_MANIFEST_PATH = Path("models/manifest.json")

_ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REV_SHA_RE = re.compile(r"^[0-9a-f]{7,40}$")


class ModelFormat(StrEnum):
    GGUF = "gguf"
    SAFETENSORS = "safetensors"


class ModelRole(StrEnum):
    ROUTER = "router"
    FIM = "fim"
    CODER = "coder"
    PLANNER = "planner"
    ARCHITECT = "architect"
    EMBEDDER = "embedder"
    RERANKER = "reranker"
    GENERAL = "general"


class EngineKind(StrEnum):
    LLAMA_CPP = "llama_cpp"
    TRANSFORMERS = "transformers"
    AIRLLM = "airllm"
    VLLM = "vllm"
    SGLANG = "sglang"
    CPU_ONNX = "cpu_onnx"


def _validate_safe_rel_path(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    posix = PurePosixPath(cleaned)
    if posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"{field_name} must be a safe relative path (no leading '/' or '..'): {value!r}")
    return cleaned


class ModelEntry(BaseModel):
    """Single registered open-weight model entry inside models/manifest.json."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    alias: str = Field(..., description="Short unique lookup key, e.g. qwen2.5-coder-0.5b-q4_k_m")
    repo_id: str = Field(..., description="Hugging Face repository id, e.g. owner/repo")
    revision_sha: str | None = Field(default=None, description="Pinned Hugging Face commit SHA")
    filename: str = Field(..., description="Target file or directory name inside the HF repo")
    local_path: str = Field(..., description="Workspace-relative path under models/")
    quant: str = Field(..., min_length=1, description="Quantization tag, e.g. Q4_K_M, IQ4_XS, NF4")
    format: ModelFormat
    license: str = Field(..., min_length=1, description="SPDX or HF card license identifier")
    sha256: str = Field(..., description="Lowercase 64-char SHA-256 hex digest")
    disk_bytes: int = Field(..., gt=0, description="Exact artifact size in bytes (> 0)")
    est_vram_mib: int = Field(..., ge=0, description="Estimated GPU VRAM in MiB (0 for CPU-pinned)")
    role: ModelRole
    engine: EngineKind
    verified: bool = False
    verified_at: str | None = None

    @field_validator("alias")
    @classmethod
    def _check_alias(cls, v: str) -> str:
        low = v.lower()
        if not _ALIAS_RE.match(low):
            raise ValueError(f"Invalid alias {v!r}; must match ^[a-z0-9][a-z0-9._-]{{1,63}}$")
        return low

    @field_validator("repo_id")
    @classmethod
    def _check_repo_id(cls, v: str) -> str:
        if not _REPO_ID_RE.match(v) or ".." in v:
            raise ValueError(f"Invalid Hugging Face repo_id {v!r}; expected 'owner/repo'")
        return v

    @field_validator("revision_sha")
    @classmethod
    def _check_revision(cls, v: str | None) -> str | None:
        if v is None:
            return None
        low = v.lower()
        if not _REV_SHA_RE.match(low):
            raise ValueError(f"Invalid revision_sha {v!r}; expected 7-40 hex chars")
        return low

    @field_validator("filename")
    @classmethod
    def _check_filename(cls, v: str) -> str:
        return _validate_safe_rel_path(v, "filename")

    @field_validator("local_path")
    @classmethod
    def _check_local_path(cls, v: str) -> str:
        rel = _validate_safe_rel_path(v, "local_path")
        parts = PurePosixPath(rel).parts
        if not parts or parts[0] != "models":
            raise ValueError(f"local_path must live under 'models/': {v!r}")
        return rel

    @field_validator("license")
    @classmethod
    def _check_license(cls, v: str) -> str:
        if not v or v.lower() in {"unknown", "none", "n/a"}:
            raise ValueError(f"Explicit model license required (got {v!r})")
        return v

    @field_validator("sha256")
    @classmethod
    def _check_sha256(cls, v: str) -> str:
        low = v.lower()
        if not _SHA256_RE.match(low):
            raise ValueError(f"sha256 must be exactly 64 hex chars (got len={len(v)})")
        return low


class ModelManifest(BaseModel):
    """Top-level registry stored at models/manifest.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    models: dict[str, ModelEntry] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_keys_match_aliases(self) -> ModelManifest:
        for key, entry in self.models.items():
            if key != entry.alias:
                raise ValueError(f"Manifest key {key!r} does not match entry.alias {entry.alias!r}")
        return self

    def get(self, alias: str) -> ModelEntry | None:
        return self.models.get(alias.strip().lower())

    def upsert(self, entry: ModelEntry) -> None:
        self.models[entry.alias] = entry

    def remove(self, alias: str) -> ModelEntry | None:
        return self.models.pop(alias.strip().lower(), None)


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> ModelManifest:
    """Load and validate manifest JSON; return empty manifest if file does not exist yet."""
    if not path.exists():
        return ModelManifest()
    return ModelManifest.model_validate_json(path.read_text(encoding="utf-8"))


def save_manifest_atomic(manifest: ModelManifest, path: Path = DEFAULT_MANIFEST_PATH) -> None:
    """Validate and atomically write manifest JSON via temp file + os.replace."""
    validated = ModelManifest.model_validate(manifest.model_dump())
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = validated.model_dump_json(indent=2) + "\n"
    fd, tmp_raw = tempfile.mkstemp(prefix=".manifest_", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
