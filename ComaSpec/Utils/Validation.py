"""Shared validation helpers for ComaSpec numerical arrays."""

from __future__ import annotations

import numpy as np


class ValidationError(ValueError):
    """Raised when a ComaSpec array or physical value fails validation."""


def as_float64_c(value, *, name="array", shape=None, ndim=None, finite=True):
    """Return an owned C-contiguous float64 array after basic validation."""

    array = np.array(value, dtype=np.float64, order="C", copy=True)
    validate_array(array, name=name, shape=shape, ndim=ndim, finite=finite)
    return array


def validate_array(array, *, name="array", shape=None, ndim=None, finite=True):
    """Validate dtype, layout, shape, dimensionality, and finiteness."""

    if not isinstance(array, np.ndarray):
        raise ValidationError(f"{name} must be a numpy.ndarray")
    if array.dtype != np.float64:
        raise ValidationError(f"{name} must have dtype float64")
    if not array.flags["C_CONTIGUOUS"]:
        raise ValidationError(f"{name} must be C-contiguous")
    if ndim is not None and array.ndim != ndim:
        raise ValidationError(f"{name} must have ndim {ndim}, got {array.ndim}")
    if shape is not None and array.shape != tuple(shape):
        raise ValidationError(f"{name} must have shape {tuple(shape)}, got {array.shape}")
    if finite and not np.all(np.isfinite(array)):
        raise ValidationError(f"{name} must contain only finite values")
    return array


def require_positive(array, *, name="array"):
    """Require every value in an array-like object to be finite and > 0."""

    values = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValidationError(f"{name} must contain only finite values")
    if not np.all(values > 0.0):
        raise ValidationError(f"{name} must be positive")
    return array


def require_nonnegative(array, *, name="array"):
    """Require every value in an array-like object to be finite and >= 0."""

    values = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValidationError(f"{name} must contain only finite values")
    if not np.all(values >= 0.0):
        raise ValidationError(f"{name} must be non-negative")
    return array


def require_rows_sum_to_one(array, *, name="array", rtol=1.0e-12, atol=1.0e-12):
    """Require each row of a 2-D array to sum to one within tolerance."""

    values = np.asarray(array, dtype=np.float64)
    if values.ndim != 2:
        raise ValidationError(f"{name} must be two-dimensional")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=rtol, atol=atol):
        raise ValidationError(f"{name} rows must sum to one")
    return array


__all__ = [
    "ValidationError",
    "as_float64_c",
    "validate_array",
    "require_positive",
    "require_nonnegative",
    "require_rows_sum_to_one",
]
