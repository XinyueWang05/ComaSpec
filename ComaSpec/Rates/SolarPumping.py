"""Solar pumping — excitation by the solar infrared field, as effective rates.

A molecule in the coma absorbs solar infrared photons into a vibrational state
and cascades back into a *different* rotational level. ComaSpec does not
propagate the vibrational bands: their net effect on the ground-state rotational
manifold is a matrix of effective rates at 1 AU, diluted geometrically,

    ``R^sun(i -> j) = G_ij(1 AU) / r_h^2``   [s^-1]

for every ordered level pair, radiatively connected or not (design D16), with
the heliocentric distance `r_h = coma.heliocentric_distance` in AU. `G` is the
molecule's `SolarPumpingMatrix` (`molecule.solar_pumping`), whatever its source
— Zakharov et al. (2007), PSG. A molecule without one
falls back to its per-line coefficients `pump_lu_1au`/`pump_ul_1au` (a matrix
with entries on radiatively connected pairs only, as for the built-in two-level
`Water()`). Carrying both is rejected: the per-line coefficients are a subset of
the same rates, and adding them to a matrix would count them twice. A molecule
with more than two levels and no pumping data at all draws a warning, since its
outer-coma excitation would silently miss the solar field.

The rates are uniform across the coma — no attenuation of the solar field on
its way in, no Swings effect — so the process is switched off only by omitting
it from the mechanism list.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..Spectroscopy.SolarPumpingMatrix import SolarPumpingMatrix
from ..Utils.Validation import ValidationError
from .TransitionMechanism import TransitionMechanism


class SolarPumping(TransitionMechanism):
    """Effective solar-pumping rates `G_1au / r_h^2` over all level pairs."""

    def evaluate(self, *, coma, molecule, radiation_field):
        G = self.pumping_matrix(molecule).at(self.heliocentric_distance(coma))
        rates = self.zero_rates(coma, molecule)
        rates[:] = G
        return rates

    def pumping_matrix(self, molecule):
        """The `SolarPumpingMatrix` on the molecule's levels at 1 AU."""

        per_line = any(line.pump_lu_1au > 0.0 or line.pump_ul_1au > 0.0
                       for line in molecule.transitions)
        matrix = getattr(molecule, "solar_pumping", None)
        if matrix is not None:
            if per_line:
                raise ValidationError(
                    f"{self.name}: {molecule.name} carries both a solar_pumping matrix and "
                    "per-line pump coefficients; they would be counted twice")
            return matrix
        if not per_line and molecule.nlevel > 2:
            warnings.warn(f"{self.name}: {molecule.name} ({molecule.nlevel} levels) has no "
                          "solar-pumping data; its pumping is zero", stacklevel=2)
        return SolarPumpingMatrix.from_lines(molecule)

    def heliocentric_distance(self, coma):
        """Heliocentric distance `r_h` [AU] of the coma."""

        r_h = getattr(coma, "heliocentric_distance", None)
        if r_h is None:
            raise ValidationError(
                f"{self.name} requires coma.heliocentric_distance [AU]"
            )
        r_h = float(r_h)
        if not np.isfinite(r_h) or r_h <= 0.0:
            raise ValidationError(
                f"{self.name}: heliocentric_distance must be finite and positive, "
                f"got {r_h}"
            )
        return r_h

    def dilution(self, coma):
        """Geometric dilution `r_h^-2` of the solar field at the coma [AU^-2]."""
        return self.heliocentric_distance(coma) ** -2


__all__ = ["SolarPumping"]
