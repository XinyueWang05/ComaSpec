"""Stimulated emission: `R(u->l) = B_ul * jBar_ul`."""

from __future__ import annotations

from .AbcTransitionMechanism import AbcTransitionMechanism, add_pair, empty_rate_matrix


class StimulatedEmission(AbcTransitionMechanism):
    def evaluate(self, *, coma, molecule, radiation_field=None):
        P = empty_rate_matrix(coma, molecule)
        for t, line in enumerate(molecule.transitions):
            jbar = radiation_field.jBar[:, t]
            add_pair(P, line, rate_lu=0.0, rate_ul=line.B_ul * jbar)
        return P
