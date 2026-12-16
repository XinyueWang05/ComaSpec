"""Tests for shared utility helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Utils import Numerics, Units, Validation


def test_as_float64_c_owns_contiguous_copy():
    source = np.asfortranarray([[1, 2], [3, 4]], dtype=np.int64)
    array = Validation.as_float64_c(source, name="source", shape=(2, 2))

    assert array.dtype == np.float64
    assert array.flags["C_CONTIGUOUS"]
    source[0, 0] = 99
    assert array[0, 0] == 1.0


def test_validate_array_rejects_bad_shape_dtype_layout_and_nonfinite():
    with pytest.raises(Validation.ValidationError):
        Validation.validate_array(np.ones((2,), dtype=np.float32), name="x")
    with pytest.raises(Validation.ValidationError):
        Validation.validate_array(np.ones((2, 2), dtype=np.float64).T, name="x")
    with pytest.raises(Validation.ValidationError):
        Validation.validate_array(np.ones((2, 3), dtype=np.float64), name="x", shape=(2, 2))
    with pytest.raises(Validation.ValidationError):
        Validation.validate_array(np.array([np.nan], dtype=np.float64), name="x")


def test_physical_value_checks():
    Validation.require_positive([1.0, 2.0], name="temperature")
    Validation.require_nonnegative([0.0, 2.0], name="density")
    Validation.require_rows_sum_to_one(np.array([[0.25, 0.75], [1.0, 0.0]], dtype=np.float64), name="frac")

    with pytest.raises(Validation.ValidationError):
        Validation.require_positive([0.0], name="temperature")
    with pytest.raises(Validation.ValidationError):
        Validation.require_nonnegative([-1.0], name="density")
    with pytest.raises(Validation.ValidationError):
        Validation.require_rows_sum_to_one(np.array([[0.25, 0.5]], dtype=np.float64), name="frac")


def test_safe_divide_and_row_normalization():
    result = Numerics.safe_divide([2.0, 1.0], [2.0, 0.0], fill=-1.0)
    assert result.dtype == np.float64
    assert result.flags["C_CONTIGUOUS"]
    assert np.allclose(result, [1.0, -1.0])

    normalized = Numerics.normalize_rows([[1.0, 3.0], [0.0, 0.0]])
    assert np.allclose(normalized[0], [0.25, 0.75])
    assert np.allclose(normalized[1], [0.0, 0.0])


def test_relative_change_uses_floor():
    assert Numerics.relative_change([2.0], [1.0], floor=1.0) == 0.5
    assert Numerics.relative_change([0.0], [1.0], floor=2.0) == 0.5


def test_unit_conventions_are_si_and_separate_from_constants():
    assert Units.METER == 1.0
    assert Units.SECOND == 1.0
    assert Units.KELVIN == 1.0
    assert Units.AU == 1.495978707e11
    assert Units.GHz == 1.0e9
    assert Units.VELOCITY == 1.0
    assert Units.NUMBER_DENSITY == 1.0
