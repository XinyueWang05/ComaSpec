"""Spontaneous emission — radiative decay `u -> l` at the Einstein `A` rate.

    ``R^sp(u -> l) = A_ul``   [s^-1]

The only mechanism of the model that is independent of the radiation field: the
rate is a property of the transition alone, identical in every cell. It is still
called with `radiation_field` so the whole mechanism list shares one signature.
"""

from __future__ import annotations

from .TransitionMechanism import TransitionMechanism


class SpontaneousEmission(TransitionMechanism):
    """Spontaneous radiative decay of every transition of the molecule."""

    def evaluate(self, *, coma, molecule, radiation_field):
        rates = self.zero_rates(coma, molecule)
        for line in molecule.transitions:
            self.add_pair(rates, line, rate_ul=line.A_ul)
        return rates


__all__ = ["SpontaneousEmission"]
