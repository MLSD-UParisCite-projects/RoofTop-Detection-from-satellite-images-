"""YAML configuration loading with inheritance, deep merge, and short hash."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` without mutating either input."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, Mapping)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_parent_path(parent_ref: str | Path, child_path: Path) -> Path:
    """Resolve an ``inherit`` path relative to CWD, child directory, or repo parents."""
    ref = Path(parent_ref)
    if ref.is_absolute():
        if ref.is_file():
            return ref.resolve()
        raise FileNotFoundError(f"Inherited config not found: {ref}")

    candidates = [
        Path.cwd() / ref,
        child_path.parent / ref,
    ]
    for ancestor in child_path.resolve().parents:
        candidates.append(ancestor / ref)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Inherited config '{parent_ref}' referenced from '{child_path}' not found."
    )


def _load_config_recursive(path: Path, seen: set[Path]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ValueError(f"Circular config inheritance detected at: {resolved}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    seen.add(resolved)
    try:
        with resolved.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if raw is None:
            data: dict[str, Any] = {}
        elif isinstance(raw, dict):
            data = raw
        else:
            raise ValueError(
                f"Config file '{resolved}' must contain a YAML mapping at top level."
            )

        inherit = data.pop("inherit", None)
        if inherit is None:
            return data

        parent_refs = [inherit] if isinstance(inherit, (str, Path)) else list(inherit)
        merged: dict[str, Any] = {}
        for ref in parent_refs:
            parent_path = _resolve_parent_path(ref, resolved)
            parent_cfg = _load_config_recursive(parent_path, seen)
            merged = deep_merge(merged, parent_cfg)

        return deep_merge(merged, data)
    finally:
        seen.remove(resolved)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and recursively merge any ``inherit`` base."""
    return _load_config_recursive(Path(path), seen=set())


def config_hash(cfg: Mapping[str, Any], length: int = 8) -> str:
    """Compute a deterministic short SHA-256 hex digest for a configuration mapping."""
    if length <= 0:
        raise ValueError("Hash length must be positive.")
    canonical = json.dumps(
        cfg,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]
