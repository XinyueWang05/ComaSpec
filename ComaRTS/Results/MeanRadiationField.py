"""`MeanRadiationField` — profile-integrated mean intensity `jBar`."""

from __future__ import annotations

import numpy as np


class MeanRadiationField:
    """Holds `jBar (ncell, ntransition)`, `jBar_ul = ∫ J_nu phi_ul dnu`.

    This is the profile-integrated contract returned by the population-coupling
    RT solvers and consumed by the radiative mechanisms. No frequency grid.

    Solvers may attach diagnostics of how `jBar` was formed. Every one is
    optional, `(ncell, ntransition)` unless noted, and ignored by the mechanisms:

    * `jBar_external` — the incident field at the outer boundary (e.g. CMB);
    * `escape_probability` — the profile- and angle-averaged transmission from
      the edge of the model to the cell: ``<beta>`` for the local model, the
      transmission to the outer boundary or the nucleus surface for the
      spherical Λ solver;
    * `lambda_star` — the cell's coupling to its own source function, so that
      ``jBar = lambda_star * S + (everything else)``; ``1 - <beta>`` locally;
    * `lambda_operator` — the full ``Λ_ij`` `(ncell, ncell, ntransition)` of the
      spherical Λ solver, with ``jBar_i = sum_j Λ_ij S_j + jBar^boundary_i``;
    * `inverted` — bool mask of cells whose opacity was negative and was
      treated as zero (no maser amplification);
    * `metadata` — free-form solver settings.
    """

    def __init__(
        self,
        jBar,
        *,
        jBar_external=None,
        escape_probability=None,
        lambda_star=None,
        lambda_operator=None,
        inverted=None,
        metadata=None,
    ):
        self.jBar = np.ascontiguousarray(jBar, dtype=np.float64)  # (ncell, ntransition)
        self.jBar_external = _optional(jBar_external)
        self.escape_probability = _optional(escape_probability)
        self.lambda_star = _optional(lambda_star)
        self.lambda_operator = _optional(lambda_operator)
        self.inverted = None if inverted is None else np.ascontiguousarray(inverted, dtype=bool)
        self.metadata = {} if metadata is None else dict(metadata)

    @property
    def ntransition(self):
        return self.jBar.shape[1]


def _optional(values):
    return None if values is None else np.ascontiguousarray(values, dtype=np.float64)
