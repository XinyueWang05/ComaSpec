"""Neutral (water-water) collisions.

Physics (per transition `u <-> l`):

    v_th = sqrt(8 k T / (pi * mu))          # mu = molecule.reduced_mass
    C_ul = n * v_th * sigma_ul              # sigma_ul = line.sigma_ul
    C_lu = C_ul * (g_u/g_l) * exp(-(E_u - E_l) / (k T))   # detailed balance

Reads T and n from `coma`; `reduced_mass` from `molecule`; and
`sigma_ul`/`g_*`/`E_*` from each `MolecularLine`. No loose physics arguments.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Constants import k_B
from .AbcTransitionMechanism import AbcTransitionMechanism, add_pair, empty_rate_matrix


class WaterWaterCollision(AbcTransitionMechanism):
    def evaluate(self, *, coma, molecule, radiation_field=None):
        T = coma.gas_temperature          # (ncell,)
        n = coma.total_density            # (ncell,)
        v_th = np.sqrt(8.0 * k_B * T / (np.pi * molecule.reduced_mass))
        P = empty_rate_matrix(coma, molecule)
        for line in molecule.transitions:
            C_ul = n * v_th * line.sigma_ul
            C_lu = C_ul * (line.g_u / line.g_l) * np.exp(-(line.E_u - line.E_l) / (k_B * T))
            add_pair(P, line, rate_lu=C_lu, rate_ul=C_ul)
        return P
