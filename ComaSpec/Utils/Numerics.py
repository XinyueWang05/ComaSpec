"""Small numerical helpers shared by ComaSpec solvers."""

from __future__ import annotations

import numpy as np


def safe_divide(numerator, denominator, *, fill=0.0, where=None):
    """Divide with a deterministic fill value where division is disabled."""

    num = np.asarray(numerator, dtype=np.float64)
    den = np.asarray(denominator, dtype=np.float64)
    num, den = np.broadcast_arrays(num, den)
    mask = den != 0.0
    if where is not None:
        mask = mask & np.broadcast_to(np.asarray(where, dtype=bool), num.shape)
    out = np.full(num.shape, fill, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(num, den, out=out, where=mask)
    return np.ascontiguousarray(out)


def normalize_rows(values, *, fill=0.0):
    """Normalize each row by its row sum, filling zero-sum rows."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("values must be two-dimensional")
    totals = array.sum(axis=1)
    return safe_divide(array, totals[:, None], fill=fill, where=totals[:, None] != 0.0)


def relative_change(new, old, *, floor=0.0):
    """Return max(abs(new - old) / max(abs(new), floor))."""

    new_array = np.asarray(new, dtype=np.float64)
    old_array = np.asarray(old, dtype=np.float64)
    new_array, old_array = np.broadcast_arrays(new_array, old_array)
    scale = np.maximum(np.abs(new_array), float(floor))
    return float(np.max(safe_divide(np.abs(new_array - old_array), scale, fill=0.0)))


def finite_or(value, fallback):
    """Return fallback wherever value is not finite."""

    array = np.asarray(value, dtype=np.float64)
    out = np.where(np.isfinite(array), array, fallback)
    return np.ascontiguousarray(out)


__all__ = ["safe_divide", "normalize_rows", "relative_change", "finite_or"]
