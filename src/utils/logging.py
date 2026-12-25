"""Append experiment results cleanly to results/experiences.csv."""

from __future__ import annotations

import csv
import subprocess
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_EXPERIENCES_CSV = Path("results/experiences.csv")

EXPERIENCE_COLUMNS: tuple[str, ...] = (
    "run_id",
    "date",
    "member",
    "git_commit",
    "experiment",
    "config_file",
    "config_hash",
    "model",
    "weights",
    "seed",
    "epochs",
    "imgsz",
    "train_split",
    "eval_split",
    "preproc_ops",
    "map50",
    "map50_95",
    "precision",
    "recall",
    "f1",
    "conf_thr",
    "iou_pixel",
    "dice_pixel",
    "area_rel_err",
    "area_signed_err",
    "time_per_km2_s",
    "notes",
)


def get_git_commit(short: bool = True) -> str:
    """Return the current git commit hash, or ``'unknown'`` if unavailable."""
    cmd = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
        return out.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def get_git_user() -> str:
    """Return the configured ``git config user.name``, or ``'unknown'`` if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "config", "user.name"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _read_existing_columns(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
    if not header:
        return list(EXPERIENCE_COLUMNS)
    return header


def _needs_leading_newline(csv_path: Path) -> bool:
    size = csv_path.stat().st_size
    if size == 0:
        return False
    with csv_path.open("rb") as fh:
        fh.seek(-1, 2)
        return fh.read(1) != b"\n"


def log_experience(
    row: Mapping[str, Any],
    csv_path: str | Path = DEFAULT_EXPERIENCES_CSV,
) -> dict[str, Any]:
    """Append one experiment result row to ``csv_path`` without overwriting existing rows.

    Respects the exact column schema already present in ``csv_path`` (or
    ``EXPERIENCE_COLUMNS`` when creating a new file). Automatically fills
    ``date``, ``member``, ``git_commit``, and ``run_id`` when omitted.
    """
    path = Path(csv_path)
    file_exists_and_nonempty = path.is_file() and path.stat().st_size > 0
    columns = _read_existing_columns(path) if file_exists_and_nonempty else list(EXPERIENCE_COLUMNS)

    unknown_keys = [k for k in row if k not in columns]
    if unknown_keys:
        raise ValueError(
            f"Unknown column(s) for '{path}': {unknown_keys}. "
            f"Expected subset of: {columns}"
        )

    now = datetime.now()
    normalized: dict[str, Any] = {col: "" for col in columns}
    for col, val in row.items():
        normalized[col] = "" if val is None else val

    if "date" in normalized and normalized["date"] == "":
        normalized["date"] = now.isoformat(timespec="seconds")
    if "member" in normalized and normalized["member"] == "":
        normalized["member"] = get_git_user()
    if "git_commit" in normalized and normalized["git_commit"] == "":
        normalized["git_commit"] = get_git_commit(short=True)
    if "run_id" in normalized and normalized["run_id"] == "":
        exp = str(normalized.get("experiment") or "run")
        cfg_h = str(normalized.get("config_hash") or "nocfg")
        normalized["run_id"] = f"{now.strftime('%Y%m%d_%H%M%S')}_{exp}_{cfg_h}"

    path.parent.mkdir(parents=True, exist_ok=True)

    if not file_exists_and_nonempty:
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerow(normalized)
    else:
        needs_nl = _needs_leading_newline(path)
        with path.open("a", encoding="utf-8", newline="") as fh:
            if needs_nl:
                fh.write("\n")
            writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
            writer.writerow(normalized)

    return normalized
