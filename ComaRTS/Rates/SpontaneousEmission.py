"""Spontaneous emission: `R(u->l) = A_ul` (radiation-independent)."""

from __future__ import annotations

from .AbcTransitionMechanism import AbcTransitionMechanism, add_pair, empty_rate_matrix


class SpontaneousEmission(AbcTransitionMechanism):
    def evaluate(self, *, coma, molecule, radiation_field=None):
        P = empty_rate_matrix(coma, molecule)
        for line in molecule.transitions:
            add_pair(P, line, rate_lu=0.0, rate_ul=line.A_ul)
        return P
