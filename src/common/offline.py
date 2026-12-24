"""Offline execution guards and strict loopback-only host validation.

LocalForge must never make accidental outbound LLM API calls or expose its
local inference gateway on non-loopback interfaces (such as 0.0.0.0 or LAN IPs).
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import MutableMapping
from urllib.parse import urlsplit

OFFLINE_ENV_VARS: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_LOOPBACK_NAMES = frozenset({"localhost", "localhost."})


class OfflineViolationError(ValueError):
    """Raised when a host or URL violates LocalForge's offline loopback policy."""


def enable_offline_env(environ: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Set offline mode environment flags for Hugging Face libraries.

    Mutates ``environ`` (defaults to ``os.environ``) and returns the applied mapping.
    """
    target = os.environ if environ is None else environ
    for key, value in OFFLINE_ENV_VARS.items():
        target[key] = value
    return dict(OFFLINE_ENV_VARS)


def is_loopback_host(host: str) -> bool:
    """Return True strictly for loopback hostnames or IPv4/IPv6 loopback addresses."""
    if not isinstance(host, str):
        return False
    cleaned = host.strip().lower()
    if not cleaned:
        return False
    # Strip optional IPv6 brackets when callers pass literal "[::1]"
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned in _LOOPBACK_NAMES:
        return True
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    return bool(addr.is_loopback)


def assert_loopback_host(host: str) -> str:
    """Validate that ``host`` is strictly loopback; return normalized host or raise."""
    if not is_loopback_host(host):
        raise OfflineViolationError(
            f"Refusing non-loopback host {host!r}; LocalForge binds strictly to 127.0.0.1/::1/localhost."
        )
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return cleaned[1:-1]
    return cleaned


def assert_loopback_url(url: str) -> str:
    """Validate that ``url`` uses http(s), carries no userinfo trick, and targets loopback."""
    if not isinstance(url, str) or not url.strip():
        raise OfflineViolationError(f"Refusing empty or invalid URL {url!r}.")
    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise OfflineViolationError(
            f"Refusing URL scheme {parsed.scheme!r} in {url!r}; only http/https allowed."
        )
    if parsed.username is not None or parsed.password is not None:
        raise OfflineViolationError(
            f"Refusing URL with embedded credentials/userinfo: {url!r}."
        )
    if parsed.hostname is None:
        raise OfflineViolationError(f"Refusing URL without hostname: {url!r}.")
    assert_loopback_host(parsed.hostname)
    return url.strip()
