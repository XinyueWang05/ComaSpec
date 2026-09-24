"""Stimulated emission — radiation-induced decay `u -> l`.

    ``R^stim(u -> l) = B_ul jBar_ul``   [s^-1]

`jBar_ul = ∫ J_nu phi_ul dnu` is the profile-integrated mean intensity of the
transition, read from the radiation field returned by the population-coupling RT
solver. The rate is local: cell `c` sees `jBar[c, t]`, so a vanishing radiation
field switches this process off by itself.
"""

from __future__ import annotations

from .TransitionMechanism import TransitionMechanism


class StimulatedEmission(TransitionMechanism):
    """Stimulated de-excitation driven by the local mean intensity."""

    def evaluate(self, *, coma, molecule, radiation_field):
        jBar = self.mean_intensity(radiation_field, coma=coma, molecule=molecule)
        rates = self.zero_rates(coma, molecule)
        for t, line in enumerate(molecule.transitions):
            self.add_pair(rates, line, rate_ul=line.B_ul * jBar[:, t])
        return rates


__all__ = ["StimulatedEmission"]
