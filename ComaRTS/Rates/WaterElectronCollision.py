"""Electron-impact (water-electron) collisions.

Physics (per transition `u <-> l`), Itikawa-style dipole electron cross-section:

    v_e     = sqrt(8 k T_e / (pi m_e))
    sigma_e = m_e e^2 c^3 A_ul / (16 pi^2 eps0 h^2 nu_ul^4)
    a       = h nu_ul / (2 k T_e)
    C_ul = 2 n_e v_e sigma_e * a * exp(+a) * K0(a)                 # de-excitation
    C_lu = 2 n_e (g_upper/g_lower) v_e sigma_e * a * exp(-a) * K0(a)       # excitation

Reads T_e, n_e from `coma`; `A_ul`/`nu_ul`/`g_*` from each `MolecularLine`.
`K0` is the modified Bessel function of the second kind (order 0).
"""

from __future__ import annotations

import numpy as np
from scipy.special import k0 as bessel_k0

from ..Utils.Constants import c, e, epsilon0, h, k_B, m_e
from .TransitionMechanism import TransitionMechanism, add_pair, empty_rate_matrix


class WaterElectronCollision(TransitionMechanism):
    def evaluate(self, *, coma, molecule, radiation_field=None):
        T_e = coma.electron_temperature    # (ncell,)
        n_e = coma.electron_density        # (ncell,)
        v_e = np.sqrt(8.0 * k_B * T_e / (np.pi * m_e))
        P = empty_rate_matrix(coma, molecule)
        for line in molecule.transitions:
            sigma_e = (m_e * e**2 * c**3 * line.A_ul) / (
                16.0 * np.pi**2 * epsilon0 * h**2 * line.nu_ul**4
            )
            a = h * line.nu_ul / (2.0 * k_B * T_e)
            K0a = bessel_k0(a)
            C_ul = 2.0 * n_e * v_e * sigma_e * a * np.exp(a) * K0a
            C_lu = 2.0 * n_e * (line.g_upper / line.g_lower) * v_e * sigma_e * a * np.exp(-a) * K0a
            add_pair(P, line, rate_lu=C_lu, rate_ul=C_ul)
        return P
