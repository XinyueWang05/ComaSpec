"""Shared array indices and axis conventions for ComaSpec.

Modules use these symbolic indices instead of hard-coded integers. Physical
constants live in :mod:`ComaSpec.Utils.Constants`.
"""

from __future__ import annotations

# --- Property row indices into props (nprops, ncell) -------------------------
ITEMP = 0   #: Gas kinetic temperature [K]
IDEN = 1    #: Total modeled-species number density [m^-3]
IVEL = 2    #: Radial expansion velocity [m s^-1]
IELE = 3    #: Electron number density [m^-3]
ITEL = 4    #: Electron temperature [K]

NPROPS = 5  #: Number of background property rows in props

# --- Shared axis positions ---------------------------------------------------
ICELL = 0    #: Cell (radial shell) axis
ILEVEL = 1   #: Molecular level axis (in frac / population)
ITRANS = 1   #: Transition axis (in jBar)
IBIN = 1     #: Observer-frame bin axis (in the formal solver)

__all__ = [
    "ITEMP", "IDEN", "IVEL", "IELE", "ITEL", "NPROPS",
    "ICELL", "ILEVEL", "ITRANS", "IBIN",
]
