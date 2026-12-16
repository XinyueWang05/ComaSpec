"""Electron density and temperature — Biver (1997) style model.

Electron temperature rises from the neutral value near the nucleus to a hot outer
plateau across the contact-surface scale `r_cs`:

    r_cs = x_re * 1.125e6 * q29^0.75 ,   r_rec = x_re * 3.2e6 * q29^0.5 ,   q29 = 1e-29 * Q

    T_e(r) = T_kin                              (r < r_cs)
           = T_kin + (t_emax - T_kin)(r-r_cs)/r_cs   (r_cs <= r < 2 r_cs)
           = t_emax                             (r >= 2 r_cs)

Electron density from ionization/recombination balance plus a floor:

    k_ion = 4.1e-7 / r_h^2 ,   k_rec = k_rec300 (300/T_e)^0.5   [m^3 s^-1]
    n_e = x_ne * sqrt(Q k_ion / (v k_rec r_h^2)) (T_e/300)^0.15 (r_rec/r^2)(1 - e^{-r/r_rec})
          + 5.0e6 / r_h^2

The scaling factors follow Zakharov et al. (2007, eqs. 4-5): `x_re` scales the
contact and recombination surfaces, `x_ne` scales the ionospheric electron
density but not the solar-wind floor `5e6 / r_h^2`. The defaults
`x_re = 1, x_ne = 1` give the unscaled Biver (1997) model, which matches the
Giotto measurements at 1P/Halley (Xie & Mumma 1992).

The recombination coefficient at 300 K, `k_rec300`, defaults to 7.0e-13 m^3 s^-1
(7e-7 cm^3 s^-1, Biver 1997). SUBLIME-D1DC, the code of Salazar Manzano et al.
(2026), uses 3.0e-13 m^3 s^-1 (from RATE12), which raises the ionospheric
electron density by sqrt(7/3) = 1.53.

Values used in the literature:

    work                                     target              x_re   x_ne
    Biver (1997); Lee et al. (2011)          67P (Lee)           1      1    (no scaling factors)
    Zakharov et al. (2007)                   model comae         1      1    (notes 0.2 is preferred)
    Biver et al. (2007), Odin H2O 557 GHz    several comets      -      0.2
    Hartogh et al. (2010)                    C/2008 Q3 Garradd   -      0.2
    de Val-Borro et al. (2010)               81P/Wild 2          -      0.2
    Bockelee-Morvan et al. (2012)            C/2009 P1 Garradd   -      0.2
    Biver et al. (2019), Rosetta/MIRO        67P                 -      0.2
    Salazar Manzano et al. (2026)            3I/ATLAS            -      0.2

The x_ne = 0.2 entries after Zakharov et al. (2007) are as cited by Salazar
Manzano et al. (2026, Methods); "-" means x_re is not stated (taken as 1).

Electron fields are independent inputs to the electron-impact rates; swap in any
model returning finite, non-negative `(n_e, T_e)` arrays.
"""

from __future__ import annotations

import numpy as np


class ElectronProfile:
    def __init__(self, t_emax=1.0e4, x_re=1.0, x_ne=1.0, k_rec300=7.0e-13):
        if not np.isfinite(t_emax) or t_emax <= 0.0:
            raise ValueError("t_emax must be finite and positive")
        if not np.isfinite(x_re) or x_re <= 0.0:
            raise ValueError("x_re (contact-surface scaling) must be finite and positive")
        if not np.isfinite(x_ne) or x_ne < 0.0:
            raise ValueError("x_ne (electron-density scaling) must be finite and non-negative")
        if not np.isfinite(k_rec300) or k_rec300 <= 0.0:
            raise ValueError("k_rec300 (recombination coefficient at 300 K) must be finite and positive")
        self.k_rec300 = float(k_rec300)
        self.t_emax = float(t_emax)
        self.x_re = float(x_re)
        self.x_ne = float(x_ne)

    def evaluate(self, *, xcell, velocity, temperature, production_rate, heliocentric_distance):
        r = np.asarray(xcell, dtype=np.float64)
        v = np.broadcast_to(np.asarray(velocity, dtype=np.float64), r.shape)
        t_kin = np.broadcast_to(np.asarray(temperature, dtype=np.float64), r.shape)
        r_h = float(heliocentric_distance)
        q = float(production_rate)
        if not np.isfinite(q) or q <= 0.0:
            raise ValueError("production_rate must be finite and positive")
        if not np.isfinite(r_h) or r_h <= 0.0:
            raise ValueError("heliocentric_distance must be finite and positive")
        if not np.all(np.isfinite(r)) or np.any(r <= 0.0):
            raise ValueError("xcell must be finite and positive")
        if not np.all(np.isfinite(v)) or np.any(v <= 0.0):
            raise ValueError("velocity must be finite and positive")
        if not np.all(np.isfinite(t_kin)) or np.any(t_kin <= 0.0):
            raise ValueError("temperature must be finite and positive")

        q29 = 1.0e-29 * q
        r_cs = self.x_re * 1.125e6 * q29**0.75
        r_rec = self.x_re * 3.2e6 * q29**0.5

        t_e = np.empty_like(r)
        inner = r < r_cs
        mid = (r >= r_cs) & (r < 2.0 * r_cs)
        outer = r >= 2.0 * r_cs
        t_e[inner] = t_kin[inner]
        t_e[mid] = t_kin[mid] + (self.t_emax - t_kin[mid]) * (r[mid] - r_cs) / r_cs
        t_e[outer] = self.t_emax

        k_ion = 4.1e-7 * r_h**-2
        k_rec = self.k_rec300 * (300.0 / t_e) ** 0.5
        n_e = (
            self.x_ne
            * np.sqrt(q * k_ion / (v * k_rec * r_h**2))
            * (t_e / 300.0) ** 0.15
            * (r_rec / r**2)
            * (1.0 - np.exp(-r / r_rec))
            + 5.0e6 * r_h**-2
        )
        if not np.all(np.isfinite(n_e)) or np.any(n_e < 0.0):
            raise ValueError("electron density profile produced non-physical values")
        if not np.all(np.isfinite(t_e)) or np.any(t_e <= 0.0):
            raise ValueError("electron temperature profile produced non-physical values")
        return np.ascontiguousarray(n_e, dtype=np.float64), np.ascontiguousarray(t_e, dtype=np.float64)
