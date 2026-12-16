"""Nucleus context object: geometry plus the radiative inner boundary.

The nucleus bounds the coma from inside. For radiative transfer it is an
opaque sphere whose surface sends out, in every direction,

    ``I_N(nu) = epsilon B_nu(T_B) + (1 - epsilon) F_in(nu)/pi``

— thermal emission at the **brightness temperature** `T_B`, plus the incident
coma and background radiation reflected diffusely (Lambert). Emissivity and
reflectance are tied by Kirchhoff's law for an opaque body, ``R = 1 - epsilon``.

At sub-millimetre wavelengths the emission comes from a few electrical skin
depths below the surface, so `T_B` is a weighted sub-surface temperature, not
the surface temperature. A spherically symmetric coma needs an isotropic
nucleus, so `T_B` and `epsilon` are disk- (or hemisphere-) averaged values; a
day/night asymmetric nucleus is outside the one-dimensional model.

``F_in(nu)/pi = 2∫_0^1 I_in(nu, mu) mu dmu`` is the flux-weighted mean of the
radiation arriving at the surface. The nucleus is convex, so nothing it emits
or reflects ever falls back on it: `F_in` comes from the coma and the outer
boundary alone, and a solver can compute it once, without iteration.

A nucleus with no `brightness_temperature` is purely geometric — the radius
the coma grid is built on — and solvers treat its surface as they did before
it carried radiative properties.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Constants import c, h, k_B
from ..Utils.Validation import ValidationError, as_float64_c


class Nucleus:
    """Nucleus radius and position, plus optional surface radiative properties."""

    def __init__(self, *, radius, brightness_temperature=None, emissivity=1.0,
                 position=None, metadata=None):
        self.radius = float(radius)
        if not np.isfinite(self.radius) or self.radius <= 0.0:
            raise ValidationError("radius must be finite and positive")
        if brightness_temperature is None:
            self.brightness_temperature = None
        else:
            T_B = float(brightness_temperature)
            if not np.isfinite(T_B) or T_B < 0.0:
                raise ValidationError("brightness_temperature must be finite and non-negative")
            self.brightness_temperature = T_B
        self.emissivity = float(emissivity)
        if not np.isfinite(self.emissivity) or not 0.0 <= self.emissivity <= 1.0:
            raise ValidationError("emissivity must lie in [0, 1]")
        self.position = (
            np.zeros(3, dtype=np.float64)
            if position is None
            else as_float64_c(position, name="position", shape=(3,))
        )
        self.metadata = {} if metadata is None else dict(metadata)

    @property
    def radiative(self) -> bool:
        """True when the surface has radiative properties (a brightness temperature)."""

        return self.brightness_temperature is not None

    @property
    def reflectance(self) -> float:
        """Lambert albedo ``1 - epsilon`` (Kirchhoff, opaque surface)."""

        return 1.0 - self.emissivity

    def thermal_intensity(self, nu):
        """``epsilon B_nu(T_B)`` [W m^-2 sr^-1 Hz^-1]; zero for a non-radiative nucleus."""

        if not self.radiative or self.brightness_temperature == 0.0:
            return np.zeros_like(np.asarray(nu, dtype=np.float64))
        x = h * np.asarray(nu, dtype=np.float64) / (k_B * self.brightness_temperature)
        return self.emissivity * (2.0 * h * np.asarray(nu, dtype=np.float64) ** 3 / c**2) / np.expm1(x)

    def intensity(self, nu, incident=0.0):
        """Surface intensity ``epsilon B_nu(T_B) + (1 - epsilon) incident``.

        `incident` is ``F_in/pi`` [W m^-2 sr^-1 Hz^-1], broadcast against `nu`.
        """

        return self.thermal_intensity(nu) + self.reflectance * np.asarray(incident, dtype=np.float64)

    def __repr__(self) -> str:
        if not self.radiative:
            return f"Nucleus(radius={self.radius:g})"
        return (f"Nucleus(radius={self.radius:g}, brightness_temperature="
                f"{self.brightness_temperature:g}, emissivity={self.emissivity:g})")


__all__ = ["Nucleus"]
