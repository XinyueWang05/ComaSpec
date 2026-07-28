"""Base class for excitation mechanisms.

Design rule: a mechanism takes **no physical parameters** — only the physical
objects `coma`, `molecule`, and (optionally) `radiation_field`. Everything it
needs is read from those objects. `evaluate` returns the off-diagonal transition
rates it contributes, `P (ncell, nlevel, nlevel)`, where `P[c, i, j]` is the rate
from level `i` to level `j` in s^-1.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class TransitionMechanism(ABC):
    @abstractmethod
    def evaluate(self, *, coma, molecule, radiation_field=None):
        """Return `P (ncell, nlevel, nlevel)` of s^-1 rates, `P[c, i, j] = i->j`."""
        raise NotImplementedError


def empty_rate_matrix(coma, molecule):
    """Allocate a zeroed `(ncell, nlevel, nlevel)` rate array."""
    return np.zeros((coma.ncell, molecule.nlevel, molecule.nlevel), dtype=np.float64)


def add_pair(P, line, *, rate_lu, rate_ul):
    """Accumulate a transition's up (`l->u`) and down (`u->l`) rates into `P`."""
    P[:, line.level_lower, line.level_upper] += rate_lu
    P[:, line.level_upper, line.level_lower] += rate_ul
