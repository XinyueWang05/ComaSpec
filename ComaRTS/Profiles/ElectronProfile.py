"""Electron density and temperature — Biver (1997) style model.

Electron temperature rises from the neutral value near the nucleus to a hot outer
plateau across the contact-surface scale `r_cs`:

    r_cs = 1.125e6 * q29^0.75 ,   r_rec = 3.2e6 * q29^0.5 ,   q29 = 1e-29 * Q

    T_e(r) = T_kin                              (r < r_cs)
           = T_kin + (t_emax - T_kin)(r-r_cs)/r_cs   (r_cs <= r < 2 r_cs)
           = t_emax                             (r >= 2 r_cs)

Electron density from ionization/recombination balance plus a floor:

    k_ion = 4.1e-7 / r_h^2 ,   k_rec = 7.0e-13 (300/T_e)^0.5
    n_e = sqrt(Q k_ion / (v k_rec r_h^2)) (T_e/300)^0.15 (r_rec/r^2)(1 - e^{-r/r_rec})
          + 5.0e6 / r_h^2

Electron fields are independent inputs to the electron-impact rates; swap in any
model returning finite, non-negative `(n_e, T_e)` arrays.
"""

from __future__ import annotations

import numpy as np


class ElectronProfile:
    def __init__(self, t_emax=1.0e4):
        if not np.isfinite(t_emax) or t_emax <= 0.0:
            raise ValueError("t_emax must be finite and positive")
        self.t_emax = float(t_emax)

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
        r_cs = 1.125e6 * q29**0.75
        r_rec = 3.2e6 * q29**0.5

        t_e = np.empty_like(r)
        inner = r < r_cs
        mid = (r >= r_cs) & (r < 2.0 * r_cs)
        outer = r >= 2.0 * r_cs
        t_e[inner] = t_kin[inner]
        t_e[mid] = t_kin[mid] + (self.t_emax - t_kin[mid]) * (r[mid] - r_cs) / r_cs
        t_e[outer] = self.t_emax

        k_ion = 4.1e-7 * r_h**-2
        k_rec = 7.0e-13 * (300.0 / t_e) ** 0.5
        n_e = (
            np.sqrt(q * k_ion / (v * k_rec * r_h**2))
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
