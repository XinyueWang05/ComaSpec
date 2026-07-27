"""Radiative absorption: `R(l->u) = B_lu * jBar_ul`."""

from __future__ import annotations

from .AbcTransitionMechanism import AbcTransitionMechanism, add_pair, empty_rate_matrix


class RadiativeAbsorption(AbcTransitionMechanism):
    def evaluate(self, *, coma, molecule, radiation_field=None):
        P = empty_rate_matrix(coma, molecule)
        for t, line in enumerate(molecule.transitions):
            jbar = radiation_field.jBar[:, t]
            add_pair(P, line, rate_lu=line.B_lu * jbar, rate_ul=0.0)
        return P
