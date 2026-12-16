"""Built-in solar-pumping matrices (no external file).

``BuiltinPumping.ZAKHAROV2007_ORTHO_H2O``
    Zakharov, V., Bockelée-Morvan, D., Biver, N., Crovisier, J., & Lecacheux, A.
    2007, A&A 473, 303, Table 3: "effective" pumping rates `G_ij` [s^-1] at
    r_h = 1 AU among the seven lowest ortho-H2O levels, computed as in
    Bockelée-Morvan & Crovisier (1989) through the (001), (010), (100), (101)
    and (011) vibrational states from GEISA data. Their statistical-equilibrium
    equation, ``n_i(Σ_{j<i} A_ij + Σ_j G_ij) = Σ_{j>i} n_j A_ji + Σ_j n_j G_ji``,
    makes `G_ij` the rate `i -> j` (row `i`, column `j`). Seven rotational
    levels per vibrational state make the rates approximate (the 3_12
    population at fluorescence equilibrium is low by ~30 %, Zakharov et al.).
    The ComaSpec two-level `Water()` line carries its 1_01 <-> 1_10 entries.

Level labels and energies follow the LAMDA `oh2o@daniel.dat` file (energies
from the para 0_00 ground level, degeneracies including the ortho spin weight
3), so the matrix maps onto LAMDA ortho-H2O by label or by energy.
"""

from __future__ import annotations

import numpy as np

from .EnergyLevel import EnergyLevel
from .SolarPumpingMatrix import CM_TO_J, SolarPumpingMatrix

_ZAKHAROV2007_LEVELS = (
    # label, energy [cm^-1], g
    ("1_0_1", 23.794356, 9.0),
    ("1_1_0", 42.371741, 9.0),
    ("2_1_2", 79.496382, 15.0),
    ("2_2_1", 134.901638, 15.0),
    ("3_0_3", 136.761650, 21.0),
    ("3_1_2", 173.365803, 21.0),
    ("3_2_1", 212.156362, 21.0),
)

#: Zakharov et al. (2007) Table 3, G_ij [s^-1] at 1 AU, row i -> column j.
_ZAKHAROV2007_G = np.array([
    #  1_01       1_10       2_12       2_21       3_03       3_12       3_21
    [0.0,      1.654e-5, 2.464e-5, 8.486e-5, 1.471e-4, 1.359e-5, 2.905e-5],   # 1_01
    [1.423e-5, 0.0,      1.882e-4, 1.696e-5, 1.118e-5, 9.143e-5, 1.294e-5],   # 1_10
    [1.323e-5, 1.154e-4, 0.0,      1.315e-5, 1.492e-5, 1.341e-4, 1.421e-5],   # 2_12
    [5.619e-5, 1.602e-5, 1.531e-5, 0.0,      2.846e-5, 1.694e-5, 1.415e-4],   # 2_21
    [6.620e-5, 5.189e-6, 1.113e-5, 1.982e-5, 0.0,      1.013e-5, 5.302e-5],   # 3_03
    [4.428e-6, 4.090e-5, 1.006e-4, 5.843e-6, 7.287e-6, 0.0,      9.177e-6],   # 3_12
    [1.448e-5, 7.867e-6, 9.250e-6, 1.038e-4, 5.593e-5, 1.166e-5, 0.0],        # 3_21
])


def _zakharov2007_ortho_h2o():
    levels = [EnergyLevel(index=k, label=label, energy=E * CM_TO_J, degeneracy=g)
              for k, (label, E, g) in enumerate(_ZAKHAROV2007_LEVELS)]
    return SolarPumpingMatrix(
        G_1au=_ZAKHAROV2007_G, levels=levels, symmetry=["ortho"] * len(levels),
        source="Zakharov et al. (2007), A&A 473, 303, Table 3",
        metadata={"molecule": "ortho-H2O", "heliocentric_distance_au": 1.0},
    )


class BuiltinPumping:
    """Ready-made `SolarPumpingMatrix` objects."""

    ZAKHAROV2007_ORTHO_H2O = _zakharov2007_ortho_h2o()


ZAKHAROV2007_ORTHO_H2O = BuiltinPumping.ZAKHAROV2007_ORTHO_H2O

__all__ = ["BuiltinPumping", "ZAKHAROV2007_ORTHO_H2O"]
