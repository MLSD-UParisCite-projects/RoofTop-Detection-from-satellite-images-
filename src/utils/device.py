"""Automatic compute device selection (CUDA when available, otherwise CPU)."""

from __future__ import annotations

import warnings

import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Select the compute device automatically (``cuda`` if available, else ``cpu``).

    Args:
        preferred: Optional explicit device (e.g. ``"auto"``, ``"cpu"``, ``"cuda"``,
            ``"cuda:0"``). When ``None`` or ``"auto"``, selects ``cuda`` if available
            (Kaggle/Colab GPU), otherwise ``cpu``. If a CUDA device is requested on a
            CPU-only machine, warns and falls back to ``cpu``.
    """
    if preferred is None or preferred.strip().lower() in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    requested = preferred.strip()
    if requested.lower().startswith("cuda") and not torch.cuda.is_available():
        warnings.warn(
            f"Requested device '{requested}' is unavailable (no CUDA GPU); "
            "falling back to 'cpu'.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.device("cpu")

    return torch.device(requested)


def get_device_str(preferred: str | None = None) -> str:
    """Return the selected device as a string (e.g. ``'cuda'`` or ``'cpu'``)."""
    return str(get_device(preferred))
