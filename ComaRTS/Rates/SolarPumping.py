"""Solar pumping — excitation by the solar infrared field, as effective rates.

A molecule in the coma absorbs solar infrared photons into a vibrational state
and cascades back into a *different* rotational level. ComaRTS v1 does not
propagate the vibrational bands: their net effect on the ground-state rotational
manifold is carried as the effective rates of each transition, tabulated at
1 AU on the `MolecularLine` and diluted geometrically,

    ``R^sun(l -> u) = line.pump_lu_1au / r_h^2``   [s^-1]
    ``R^sun(u -> l) = line.pump_ul_1au / r_h^2``   [s^-1]

with the heliocentric distance `r_h = coma.heliocentric_distance` in AU. The
1 AU coefficients are transition-specific, not molecule-level: two lines of the
same molecule are pumped at different rates. The rates are uniform across the
coma — v1 applies no attenuation of the solar field on its way in — so the
process is switched off only by omitting it from the mechanism list.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Validation import ValidationError
from .TransitionMechanism import TransitionMechanism


class SolarPumping(TransitionMechanism):
    """Effective solar-pumping rates diluted as `r_h^-2`."""

    def evaluate(self, *, coma, molecule, radiation_field):
        dilution = self.dilution(coma)
        rates = self.zero_rates(coma, molecule)
        for line in molecule.transitions:
            self.add_pair(
                rates,
                line,
                rate_lu=line.pump_lu_1au * dilution,
                rate_ul=line.pump_ul_1au * dilution,
            )
        return rates

    def dilution(self, coma):
        """Geometric dilution `r_h^-2` of the solar field at the coma [AU^-2]."""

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
        return r_h ** -2


__all__ = ["SolarPumping"]
