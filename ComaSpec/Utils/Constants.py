"""Physical constants for ComaSpec in SI units.

This module holds ONLY physical constants; array indices live in
:mod:`ComaSpec.Utils.Indices`, and unit conventions live in
:mod:`ComaSpec.Utils.Units`.
"""

from __future__ import annotations

# --- Fundamental constants (SI) ---------------------------------------------
c = 2.99792458e8          #: Speed of light in vacuum [m s^-1]
h = 6.62607015e-34        #: Planck constant [J s]
hbar = 1.054571817e-34    #: Reduced Planck constant [J s]
k_B = 1.380649e-23        #: Boltzmann constant [J K^-1]
e = 1.602176634e-19       #: Elementary charge [C]
epsilon0 = 8.8541878128e-12  #: Vacuum permittivity [F m^-1]

# --- Particle masses (SI) ----------------------------------------------------
m_e = 9.1093837015e-31    #: Electron mass [kg]
u = 1.66053906660e-27     #: Atomic mass unit [kg]
m_h2o = 18.010565 * u     #: Mass of a water (H2O) molecule [kg]

__all__ = [
    "c",
    "h",
    "hbar",
    "k_B",
    "e",
    "epsilon0",
    "m_e",
    "u",
    "m_h2o",
]
