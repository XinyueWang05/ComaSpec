"""Solar (infrared fluorescence) pumping as effective rates.

Physics (per transition), effective pumping rates scaled by heliocentric distance:

    scale = r_h^-2                          # r_h = coma.heliocentric_distance [AU]
    G_lu  = pump_lu_1au * scale             # line.pump_lu_1au excitation l->u
    G_ul  = pump_ul_1au * scale             # line.pump_ul_1au de-excitation u->l

Reads `r_h` from `coma` and `pump_*_1au` from each `MolecularLine`.
"""

from __future__ import annotations

import numpy as np

from .AbcTransitionMechanism import AbcTransitionMechanism, add_pair, empty_rate_matrix


class SolarPumping(AbcTransitionMechanism):
    def evaluate(self, *, coma, molecule, radiation_field=None):
        if coma.heliocentric_distance is None:
            raise ValueError("SolarPumping requires coma.heliocentric_distance")
        r_h = float(coma.heliocentric_distance)
        if not np.isfinite(r_h) or r_h <= 0.0:
            raise ValueError("SolarPumping requires positive finite heliocentric_distance")
        scale = r_h ** -2
        P = empty_rate_matrix(coma, molecule)
        for line in molecule.transitions:
            add_pair(
                P, line,
                rate_lu=line.pump_lu_1au * scale,
                rate_ul=line.pump_ul_1au * scale,
            )
        return P
