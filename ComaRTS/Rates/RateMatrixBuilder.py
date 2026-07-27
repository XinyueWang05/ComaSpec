"""Assemble the per-cell statistical-equilibrium rate matrix from a mechanism list.

The active physics is the ordered `mechanisms` list. `accumulate_rates` sums each
mechanism's off-diagonal contribution into `P (ncell, nlevel, nlevel)`; `build`
forms `M` with `M_ii = -sum_j P_ij`, `M_ij = P_ji`, and replaces one row with the
normalization `sum_i n_i = n_tot` so that `M n = rhs`.
"""

from __future__ import annotations

import numpy as np


class RateMatrixBuilder:
    def __init__(self, mechanisms):
        self.mechanisms = list(mechanisms)

    def accumulate_rates(self, *, coma, molecule, radiation_field=None):
        """Return summed off-diagonal rates `P (ncell, nlevel, nlevel)`."""
        P = np.zeros((coma.ncell, molecule.nlevel, molecule.nlevel), dtype=np.float64)
        for mechanism in self.mechanisms:
            P += mechanism.evaluate(
                coma=coma, molecule=molecule, radiation_field=radiation_field
            )
        return P

    def build(self, *, coma, molecule, radiation_field=None, normalization_level=None):
        """Return `(M, rhs)` for the per-cell system `M n = rhs`.

        `normalization_level` is the row replaced by `sum_i n_i = n_tot`
        (defaults to the last level).
        """
        P = self.accumulate_rates(
            coma=coma, molecule=molecule, radiation_field=radiation_field
        )
        ncell, nlevel, _ = P.shape
        # M[c, i, j] = P[c, j, i] (in-rate j->i); diagonal = -total out-rate
        M = np.transpose(P, (0, 2, 1)).copy()
        idx = np.arange(nlevel)
        M[:, idx, idx] = -P.sum(axis=2)
        # normalization row: sum_i n_i = n_tot
        row = nlevel - 1 if normalization_level is None else int(normalization_level)
        rhs = np.zeros((ncell, nlevel), dtype=np.float64)
        M[:, row, :] = 1.0
        rhs[:, row] = coma.total_density
        return M, rhs
