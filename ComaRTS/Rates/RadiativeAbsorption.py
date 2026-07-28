"""Radiative absorption: `R(l->u) = B_lu * jBar_ul`."""

from __future__ import annotations

from .TransitionMechanism import TransitionMechanism, add_pair, empty_rate_matrix


class RadiativeAbsorption(TransitionMechanism):
    def evaluate(self, *, coma, molecule, radiation_field=None):
        P = empty_rate_matrix(coma, molecule)
        for t, line in enumerate(molecule.transitions):
            jbar = radiation_field.jBar[:, t]
            add_pair(P, line, rate_lu=line.B_lu * jbar, rate_ul=0.0)
        return P
