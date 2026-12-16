"""Common line-profile interface.

The profile contract keeps the three frequency roles explicit:

* ``nu_ul`` is the rest transition frequency from ``MolecularLine``.
* ``nu_center`` is the local Doppler-shifted line center.
* ``nu`` is the arbitrary frequency where the profile is evaluated.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..Utils.Constants import c
from ..Utils.Validation import ValidationError


_DISALLOWED_FREQUENCY_ALIASES = {
    "center",
    "center_frequency",
    "frequency",
    "frequency_hz",
    "nu0",
    "nu_c",
    "nu_lu",
    "nuCenter",
    "nuUl",
    "rest_frequency",
    "rest_frequency_hz",
    "vLos",
}


class LineProfile(ABC):
    """Abstract base for interchangeable spectral-line profile shapes."""

    @staticmethod
    def _reject_frequency_aliases(kwargs):
        disallowed = set(kwargs) & _DISALLOWED_FREQUENCY_ALIASES
        if disallowed:
            names = ", ".join(sorted(disallowed))
            raise ValidationError(f"non-notational line-profile field(s): {names}")

    @staticmethod
    def _require_frequency(value, *, name, scalar=False):
        if value is None:
            raise ValidationError(f"{name} is required")
        array = np.asarray(value, dtype=np.float64)
        if scalar and array.ndim != 0:
            raise ValidationError(f"{name} must be scalar")
        if not np.all(np.isfinite(array)):
            raise ValidationError(f"{name} must contain only finite values")
        if not np.all(array > 0.0):
            raise ValidationError(f"{name} must be positive")
        return float(array) if array.ndim == 0 else array

    @classmethod
    def validate_frequency_roles(cls, *, nu_ul=None, nu_center=None, nu=None, **kwargs):
        """Validate and return the explicit ``nu_ul``/``nu_center``/``nu`` roles."""

        cls._reject_frequency_aliases(kwargs)
        return (
            cls._require_frequency(nu_ul, name="nu_ul", scalar=True),
            cls._require_frequency(nu_center, name="nu_center"),
            cls._require_frequency(nu, name="nu"),
        )

    @classmethod
    def nu_center_from_velocity(cls, *, nu_ul=None, v_los=None, **kwargs):
        """Return the first-order Doppler-shifted center ``nu_ul * (1 - v_los/c)``."""

        cls._reject_frequency_aliases(kwargs)
        nu_ul = cls._require_frequency(nu_ul, name="nu_ul", scalar=True)
        if v_los is None:
            raise ValidationError("v_los is required")
        velocity = np.asarray(v_los, dtype=np.float64)
        if not np.all(np.isfinite(velocity)):
            raise ValidationError("v_los must contain only finite values")
        nu_center = nu_ul * (1.0 - velocity / c)
        if not np.all(nu_center > 0.0):
            raise ValidationError("nu_center must be positive")
        return float(nu_center) if nu_center.ndim == 0 else nu_center

    def evaluate(self, *, nu_ul=None, nu_center=None, nu=None, **kwargs):
        """Evaluate ``phi(nu)`` using explicit frequency roles."""

        self._reject_frequency_aliases(kwargs)
        nu_ul, nu_center, nu = self.validate_frequency_roles(
            nu_ul=nu_ul,
            nu_center=nu_center,
            nu=nu,
        )
        return self._evaluate(
            nu_ul=nu_ul,
            nu_center=nu_center,
            nu=nu,
            **kwargs,
        )

    @abstractmethod
    def _evaluate(self, *, nu_ul, nu_center, nu, **kwargs):
        """Implementation hook for concrete profile shapes."""


__all__ = ["LineProfile"]
