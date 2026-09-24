"""Electron-impact collisions.

    ``C^(e)_ij(r) = n_e(r) k^(e)_ij[T_e(r)]``   [s^-1]

Electron rates use the *electron* fields — `n_e = coma.props[IELE]` and
`T_e = coma.props[ITEL]` — never the neutral temperature. In a coma the two
differ by a large factor over much of the relevant volume, and electron impact
dominates the excitation exactly where the neutral density has dropped away.

The mechanism owns its collision model, in this order of preference per
transition:

1. **Tabulated coefficients**, if the molecule carries `CollisionData` for the
   transition with partner ``"e-"``, interpolated to the local `T_e`.
2. **Born dipole approximation** otherwise. For a dipole-allowed transition the
   thermally averaged de-excitation coefficient is

       ``<v> = sqrt(8 k_B T_e / (pi m_e))``
       ``sigma_e = m_e e^2 c^3 A_ul / (16 pi^2 eps0 h^2 nu_ul^4)``
       ``a = h nu_ul / (2 k_B T_e)``
       ``k_ul = 2 <v> sigma_e a e^a K0(a)``

   with `K0` the modified Bessel function of the second kind. The dipole
   strength enters only through `A_ul`, so no extra per-transition data is
   needed. `e^a K0(a)` is evaluated as the exponentially scaled `k0e`, which
   stays finite at the small `T_e` where `e^a` alone would overflow.

Either way the upward coefficient comes from detailed balance at `T_e`.
"""

from __future__ import annotations

import numpy as np
from scipy.special import k0e as scaled_bessel_k0

from ..Utils.Constants import c, e, epsilon0, h, k_B, m_e
from .TransitionMechanism import TransitionMechanism

#: Collision partner these rates describe (the `CollisionData.partner` label).
PARTNER = "e-"


class WaterElectronCollision(TransitionMechanism):
    """Electron-impact excitation and de-excitation at the electron temperature."""

    partner = PARTNER

    def evaluate(self, *, coma, molecule, radiation_field):
        T_e = coma.electron_temperature   # props[ITEL] (ncell,)
        n_e = coma.electron_density       # props[IELE] (ncell,)
        rates = self.zero_rates(coma, molecule)
        for line in molecule.transitions:
            k_ul = self.deexcitation_coefficient(molecule, line, temperature=T_e)
            C_ul = n_e * k_ul
            C_lu = self.detailed_balance(C_ul, line=line, temperature=T_e)
            self.add_pair(rates, line, rate_lu=C_lu, rate_ul=C_ul)
        return rates

    def deexcitation_coefficient(self, molecule, line, *, temperature):
        """`k_ul(T_e)` [m^3 s^-1]: tabulated where available, Born dipole otherwise."""

        data = self.collision_dataset(molecule, line, partner=self.partner)
        if data is not None:
            return data.deexcitation_rate(temperature)
        return self.born_dipole_coefficient(line, temperature=temperature)

    def born_dipole_coefficient(self, line, *, temperature):
        """Thermally averaged Born dipole `k_ul(T_e)` [m^3 s^-1] from `A_ul`."""

        T_e = np.asarray(temperature, dtype=np.float64)
        speed = np.sqrt(8.0 * k_B * T_e / (np.pi * m_e))
        sigma_e = (m_e * e**2 * c**3 * line.A_ul) / (
            16.0 * np.pi**2 * epsilon0 * h**2 * line.nu_ul**4
        )
        a = h * line.nu_ul / (2.0 * k_B * T_e)
        # k0e(a) = exp(a) K0(a): the exponential is cancelled analytically.
        return 2.0 * speed * sigma_e * a * scaled_bessel_k0(a)


__all__ = ["PARTNER", "WaterElectronCollision"]
