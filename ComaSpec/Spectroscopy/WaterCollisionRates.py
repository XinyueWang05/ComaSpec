"""H2O-H2O de-excitation coefficients for the ortho-H2O 1_10 -> 1_01 line.

Data source:

    Buffa, G., Tarrini, O., Scappini, F., & Cecchi-Pestellini, C. 2000,
    ApJS, 128, 597, "H2O-H2O Collision Rate Coefficients", Table 1
    (row J'K'aK'c = 1 1 0 -> J"K"aK"c = 1 0 1, nu = 18.577 cm^-1).

Table 1 gives the de-excitation cross-section at 100-800 K (quoted accuracy
10-20%). The rate coefficient is Buffa et al. eqs. (10)-(11),

    ``k_ul(T) = <v> sigma_ul(T)``,  ``<v> = sqrt(8 k_B T / (pi mu))``,

with `mu` the H2O-H2O reduced mass. Three treatments of the same table:

``"buffa2000"`` (default)
    `k_ul` at the eight tabulated temperatures. `CollisionData` interpolates
    linearly between them and holds the end values outside 100-800 K (no
    extrapolation).
``"buffa2000_fit"``
    The power law ``sigma_ul(T) = sigma_0 (T / 100 K)^beta`` fitted to the whole
    table (`scipy.optimize.curve_fit` on the cross-sections in m^2, unweighted;
    beta = -1.003), extrapolated outside 100-800 K.
``"lee2011"``
    The same power law with the same sigma_0, but beta = -0.17: Lee et al.
    (2011, Icarus 215, 721), Eq. (2), ``sigma = a T^b`` with |b| = 0.17-0.89
    depending on the transition. They do not list the exponent per transition,
    so b = -0.17 for 1_10 -> 1_01 is an assumption. Used at all temperatures.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Constants import k_B, m_h2o
from .CollisionData import CollisionData

#: Buffa et al. (2000) Table 1 temperatures [K].
BUFFA2000_TEMPERATURES = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0])
#: Buffa et al. (2000) Table 1, 1_10 -> 1_01 de-excitation cross-section [m^2]
#: (tabulated in A^2; 1 A^2 = 1e-20 m^2).
BUFFA2000_SIGMA_UL = np.array([292.4, 135.2, 91.6, 71.3, 59.5, 51.8, 46.4, 42.3]) * 1.0e-20

#: Power-law fit to `BUFFA2000_SIGMA_UL`: sigma_0 [m^2] at T_ref [K], and beta.
#: Residuals against the table are within -15%..+7% over 100-800 K.
BUFFA2000_FIT_T_REF = 100.0
BUFFA2000_FIT_SIGMA_0 = 2.88902264e-18
BUFFA2000_FIT_BETA = -1.00285515

#: Lee et al. (2011) exponent assumed for 1_10 -> 1_01 (with `BUFFA2000_FIT_SIGMA_0`).
LEE2011_BETA = -0.17

#: Temperatures [K] the power laws are tabulated on: log-spaced and dense enough
#: that linear interpolation follows them to < 0.1%.
POWER_LAW_TEMPERATURES = np.geomspace(1.0, 1000.0, 121)

#: H2O-H2O reduced mass [kg].
H2O_H2O_REDUCED_MASS = m_h2o / 2.0

DEFAULT = "buffa2000"
SOURCES = ("buffa2000", "buffa2000_fit", "lee2011")


def thermal_speed(temperature):
    """Mean relative H2O-H2O speed ``sqrt(8 k_B T / (pi mu))`` [m s^-1]."""

    T = np.asarray(temperature, dtype=np.float64)
    return np.sqrt(8.0 * k_B * T / (np.pi * H2O_H2O_REDUCED_MASS))


def buffa2000_fit_cross_section(temperature):
    """Power-law `sigma_ul(T)` [m^2] fitted to the whole Buffa et al. (2000) table."""

    T = np.asarray(temperature, dtype=np.float64)
    return BUFFA2000_FIT_SIGMA_0 * (T / BUFFA2000_FIT_T_REF) ** BUFFA2000_FIT_BETA


def lee2011_cross_section(temperature):
    """`sigma_ul(T)` [m^2]: the Buffa fit's sigma_0 with Lee et al.'s beta = -0.17."""

    T = np.asarray(temperature, dtype=np.float64)
    return BUFFA2000_FIT_SIGMA_0 * (T / BUFFA2000_FIT_T_REF) ** LEE2011_BETA


def water_water_collisions(source=DEFAULT, *, level_upper, level_lower):
    """`CollisionData` (partner ``"H2O"``) for 1_10 -> 1_01 from `source`."""

    if source == "buffa2000":
        temperatures = BUFFA2000_TEMPERATURES
        sigma = BUFFA2000_SIGMA_UL
        reference = "Buffa et al. (2000), ApJS 128, 597, Table 1; held constant outside 100-800 K"
    elif source == "buffa2000_fit":
        temperatures = POWER_LAW_TEMPERATURES
        sigma = buffa2000_fit_cross_section(temperatures)
        reference = ("power law (beta = -1.003) fitted to Buffa et al. (2000) Table 1; "
                     "extrapolated outside 100-800 K")
    elif source == "lee2011":
        temperatures = POWER_LAW_TEMPERATURES
        sigma = lee2011_cross_section(temperatures)
        reference = ("power law with sigma_0 fitted to Buffa et al. (2000) Table 1 and "
                     "Lee et al. (2011) beta = -0.17")
    else:
        raise ValueError(f"unknown H2O-H2O collision source {source!r}; "
                         f"expected one of {SOURCES}")
    return CollisionData(
        partner="H2O",
        level_upper=level_upper,
        level_lower=level_lower,
        temperatures=temperatures,
        k_ul=thermal_speed(temperatures) * sigma,
        source=reference,
        metadata={"name": source},
    )


__all__ = [
    "BUFFA2000_FIT_BETA",
    "BUFFA2000_FIT_SIGMA_0",
    "BUFFA2000_FIT_T_REF",
    "BUFFA2000_SIGMA_UL",
    "BUFFA2000_TEMPERATURES",
    "DEFAULT",
    "H2O_H2O_REDUCED_MASS",
    "LEE2011_BETA",
    "POWER_LAW_TEMPERATURES",
    "SOURCES",
    "buffa2000_fit_cross_section",
    "lee2011_cross_section",
    "thermal_speed",
    "water_water_collisions",
]
