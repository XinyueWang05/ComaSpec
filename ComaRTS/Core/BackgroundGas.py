"""The bulk coma gas that the modelled molecule moves through.

A coma has two layers (design D18):

* the **background gas** — the dominant species, water near perihelion — which
  sets the collider density, drives the ionosphere (electron density and
  temperature) and fixes the ortho/para split of water;
* the **modelled molecule** — HDO, A- or E-CH3OH, ortho- or para-H2O — whose
  density `props[IDEN]` normalizes the populations, opacity and emission.

They coincide only when the modelled molecule *is* all of the water. Even
ortho- and para-H2O are not: collisions do not convert one isomer into the
other, but a para molecule is hit by ortho and para partners alike, so the
collider is the total water

    ``n_H2O(r) = Q_W / (4 pi r² v) · exp(-beta r / (v r_h²))``

while the modelled para-H2O has ``Q_W / (1 + OPR)`` and ortho-H2O
``Q_W · OPR / (1 + OPR)``, with the ortho-to-para ratio `OPR` = 3 (the
high-temperature statistical value; Salazar Manzano et al. 2026).

`velocity_profile` and `density_profile` describe the background's own outflow.
Left at `None`, the background shares the modelled molecule's velocity profile
(one outflow for all species, as in SUBLIME-D1DC, which has a single `vexp`)
and uses `DensityProfile()` (beta = 1.042e-5 s^-1 at 1 AU, SUBLIME's fixed
water photolysis rate).
"""

from __future__ import annotations

import numpy as np

from ..Profiles.DensityProfile import DensityProfile
from ..Utils.Validation import ValidationError

#: Statistical-equilibrium ortho-to-para ratio of H2O.
DEFAULT_ORTHO_PARA_RATIO = 3.0


class BackgroundGas:
    """Bulk collider gas: total production rate, ortho/para ratio, outflow."""

    def __init__(self, *, production_rate, name="H2O", ortho_para_ratio=DEFAULT_ORTHO_PARA_RATIO,
                 velocity_profile=None, density_profile=None):
        self.production_rate = float(production_rate)
        if not np.isfinite(self.production_rate) or self.production_rate <= 0.0:
            raise ValidationError("production_rate must be finite and positive")
        self.name = str(name)
        self.ortho_para_ratio = float(ortho_para_ratio)
        if not np.isfinite(self.ortho_para_ratio) or self.ortho_para_ratio <= 0.0:
            raise ValidationError("ortho_para_ratio must be finite and positive")
        self.velocity_profile = velocity_profile
        self.density_profile = density_profile if density_profile is not None else DensityProfile()

    @property
    def ortho_fraction(self):
        """``OPR / (1 + OPR)`` (3/4 for OPR = 3)."""
        return self.ortho_para_ratio / (1.0 + self.ortho_para_ratio)

    @property
    def para_fraction(self):
        """``1 / (1 + OPR)`` (1/4 for OPR = 3)."""
        return 1.0 / (1.0 + self.ortho_para_ratio)

    def production_rate_of(self, molecule):
        """Production rate [s^-1] of `molecule` as a part of this gas.

        The ortho or para share of `production_rate` for a spin isomer of this
        gas, all of it for the gas itself; any other molecule (HDO, CH3OH, ...)
        needs its own production rate and raises.
        """

        if molecule is None or getattr(molecule, "parent", None) != self.name:
            name = getattr(molecule, "name", molecule)
            raise ValidationError(
                f"{name!r} is not a spin isomer of the background {self.name!r}: "
                "give its production_rate explicitly")
        isomer = getattr(molecule, "spin_isomer", None)
        if isomer == "ortho":
            return self.production_rate * self.ortho_fraction
        if isomer == "para":
            return self.production_rate * self.para_fraction
        return self.production_rate

    def __repr__(self) -> str:
        return (f"BackgroundGas({self.name!r}, Q={self.production_rate:.3e} s^-1, "
                f"OPR={self.ortho_para_ratio:g})")


__all__ = ["BackgroundGas", "DEFAULT_ORTHO_PARA_RATIO"]
