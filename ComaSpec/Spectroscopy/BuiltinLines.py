"""Built-in line library (default path).

`BuiltinLines` exposes ready-made `MolecularLine` objects as class attributes
(good IDE autocompletion) and they are also importable as module constants.
No external file is read.
"""

from __future__ import annotations

from ..Utils.Constants import h
from .MolecularLine import MolecularLine

_NU_H2O_ORTHO_557 = 556.9359877e9  # Hz


class BuiltinLines:
    #: ortho-H2O 1_10 - 1_01 ground-state rotational line (~557 GHz)
    H2O_ORTHO_557 = MolecularLine(
        species="ortho-H2O",
        label="1_10-1_01",
        nu_ul=_NU_H2O_ORTHO_557,
        A_ul=3.497e-3,          # s^-1
        level_lower=0,
        level_upper=1,
        g_lower=9.0,
        g_upper=9.0,
        E_lower=0.0,                # take the lower level as the energy zero
        E_upper=h * _NU_H2O_ORTHO_557,
        sigma_ul=2.924e-18,     # m^2, w-w de-excitation cross-section at 100 K (Buffa et al. 2000, Table 1)
        pump_lu_1au=1.654e-5,   # s^-1, solar pumping l->u at 1 AU
        pump_ul_1au=1.423e-5,   # s^-1, solar pumping u->l at 1 AU
    )
    H2O_PARA_1113 = MolecularLine(
        species="para-H2O",
        label="1_11-0_00",
        nu_ul=1113.34306e9,
        A_ul=1.84e-2,
        level_lower=0,
        level_upper=1,
        g_lower=1.0,
        g_upper=3.0,
        E_lower=0.0,
        E_upper=h * 1113.34306e9,
    )
    CO_115 = MolecularLine(
        species="CO",
        label="1-0",
        nu_ul=115.2712018e9,
        A_ul=7.203e-8,
        level_lower=0,
        level_upper=1,
        g_lower=1.0,
        g_upper=3.0,
        E_lower=0.0,
        E_upper=h * 115.2712018e9,
    )
    CO_230 = MolecularLine(
        species="CO",
        label="2-1",
        nu_ul=230.5380000e9,
        A_ul=6.91e-7,
        level_lower=1,
        level_upper=2,
        g_lower=3.0,
        g_upper=5.0,
        E_lower=h * 115.2712018e9,
        E_upper=h * (115.2712018e9 + 230.5380000e9),
    )
    NH3_572 = MolecularLine(
        species="NH3",
        label="1_0-0_0",
        nu_ul=572.4981598e9,
        A_ul=1.61e-3,
        level_lower=0,
        level_upper=1,
        g_lower=1.0,
        g_upper=3.0,
        E_lower=0.0,
        E_upper=h * 572.4981598e9,
    )
    OH_1667 = MolecularLine(
        species="OH",
        label="1667",
        nu_ul=1667.35903e6,
        A_ul=7.78e-11,
        level_lower=0,
        level_upper=1,
        g_lower=3.0,
        g_upper=5.0,
        E_lower=0.0,
        E_upper=h * 1667.35903e6,
    )


# also importable as `from ComaSpec.Spectroscopy.BuiltinLines import H2O_ORTHO_557`
H2O_ORTHO_557 = BuiltinLines.H2O_ORTHO_557
H2O_PARA_1113 = BuiltinLines.H2O_PARA_1113
CO_115 = BuiltinLines.CO_115
CO_230 = BuiltinLines.CO_230
NH3_572 = BuiltinLines.NH3_572
OH_1667 = BuiltinLines.OH_1667

__all__ = [
    "BuiltinLines",
    "H2O_ORTHO_557",
    "H2O_PARA_1113",
    "CO_115",
    "CO_230",
    "NH3_572",
    "OH_1667",
]
