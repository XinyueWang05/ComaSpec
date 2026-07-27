"""`MeanRadiationField` — profile-integrated mean intensity `jBar`."""

from __future__ import annotations

import numpy as np


class MeanRadiationField:
    """Holds `jBar (ncell, ntransition)`, `jBar_ul = ∫ J_nu phi_ul dnu`.

    This is the profile-integrated contract returned by the population-coupling
    RT solvers and consumed by the radiative mechanisms. No frequency grid.
    """

    def __init__(self, jBar):
        self.jBar = np.ascontiguousarray(jBar, dtype=np.float64)  # (ncell, ntransition)

    @property
    def ntransition(self):
        return self.jBar.shape[1]
