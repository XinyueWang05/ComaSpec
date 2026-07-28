"""Neutral (water-water) collisions.

Physics (per transition `u <-> l`):

    v_th = sqrt(8 k T / (pi * mu))          # mu = molecule.reduced_mass
    C_ul = n * v_th * sigma_ul              # sigma_ul = line.sigma_ul
    C_lu = C_ul * (g_upper/g_lower) * exp(-(E_upper - E_lower) / (k T))   # detailed balance

Reads T and n from `coma`; `reduced_mass` from `molecule`; and
`sigma_ul`/`g_*`/`E_*` from each `MolecularLine`. No loose physics arguments.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Constants import k_B
from .TransitionMechanism import TransitionMechanism, add_pair, empty_rate_matrix


class WaterWaterCollision(TransitionMechanism):
    def evaluate(self, *, coma, molecule, radiation_field=None):
        T = coma.gas_temperature          # (ncell,)
        n = coma.total_density            # (ncell,)
        v_th = np.sqrt(8.0 * k_B * T / (np.pi * molecule.reduced_mass))
        P = empty_rate_matrix(coma, molecule)
        for line in molecule.transitions:
            C_ul = n * v_th * line.sigma_ul
            C_lu = C_ul * (line.g_upper / line.g_lower) * np.exp(-(line.E_upper - line.E_lower) / (k_B * T))
            add_pair(P, line, rate_lu=C_lu, rate_ul=C_ul)
        return P
