"""Temperature-tabulated collisional rate coefficients."""

from __future__ import annotations

import numpy as np

from ..Utils.Constants import k_B
from ..Utils.Validation import ValidationError, as_float64_c


class CollisionData:
    """Interpolation-ready de-excitation coefficients for one transition."""

    def __init__(
        self,
        *,
        partner,
        level_u,
        level_l,
        temperatures,
        k_ul,
        source=None,
        metadata=None,
    ):
        if not partner:
            raise ValidationError("partner must be non-empty")
        self.partner = str(partner)
        self.level_u = int(level_u)
        self.level_l = int(level_l)
        if self.level_u < 0 or self.level_l < 0 or self.level_u == self.level_l:
            raise ValidationError("level indices must be distinct and non-negative")
        self.temperatures = as_float64_c(temperatures, name="temperatures", ndim=1)
        self.k_ul = as_float64_c(k_ul, name="k_ul", shape=self.temperatures.shape)
        if self.temperatures.size < 1:
            raise ValidationError("temperatures must not be empty")
        if np.any(self.temperatures <= 0.0):
            raise ValidationError("temperatures must be positive")
        if np.any(np.diff(self.temperatures) <= 0.0):
            raise ValidationError("temperatures must be strictly increasing")
        if np.any(self.k_ul < 0.0):
            raise ValidationError("k_ul must be non-negative")
        self.source = source
        self.metadata = {} if metadata is None else dict(metadata)

    def deexcitation_rate(self, temperature):
        """Interpolate `k_ul(T)` onto scalar or array temperatures."""
        T = np.asarray(temperature, dtype=np.float64)
        if not np.all(np.isfinite(T)) or np.any(T <= 0.0):
            raise ValidationError("temperature must be finite and positive")
        return np.interp(T, self.temperatures, self.k_ul)

    def excitation_rate(self, temperature, line):
        """Detailed-balance excitation coefficient for a matching line."""
        k_ul = self.deexcitation_rate(temperature)
        T = np.asarray(temperature, dtype=np.float64)
        delta_E = line.E_u - line.E_l
        return k_ul * (line.g_u / line.g_l) * np.exp(-delta_E / (k_B * T))


__all__ = ["CollisionData"]
