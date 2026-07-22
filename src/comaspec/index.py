"""Shared array indices and axis conventions for ComaSpec.

All modules use these symbolic indices instead of hard-coded integers. This file
contains ONLY indices and axis conventions; physical constants live in
:mod:`comaspec.constants`.

Canonical array layouts::

    props        (NPROPS, ncell)   background physical state
    frac         (ncell, nlevel)   user-facing population fractions
    population   (ncell, nlevel)   solver-facing level populations
    profile      (ncell, nfreq)    normalized line profile over evaluation grid

Property indices below address the *rows* of ``props`` (axis 0). The shared axis
constants name the *positions* of the cell / level / frequency dimensions in the
``(ncell, ...)`` family of arrays (``frac``, ``population``, ``profile``); in that
family the cell axis is always leading. Note ``props`` is transposed relative to
this family — its cell dimension is axis 1, not ``ICELL``.
"""

from __future__ import annotations

# --- Property row indices into props (nprops, ncell) -------------------------
ITEMP = 0   #: Kinetic (gas) temperature [K]
IDEN = 1    #: Total number density [m^-3]
IVEL = 2    #: Radial expansion velocity [m s^-1]
IELE = 3    #: Electron number density [m^-3]
ITEL = 4    #: Electron temperature [K]

NPROPS = 5  #: Number of background property rows in props

# --- Shared axis positions for the (ncell, ...) array family -----------------
# Applies to frac, population (ncell, nlevel) and profile (ncell, nfreq).
ICELL = 0    #: Cell (radial shell) axis
ILEVEL = 1   #: Molecular level axis (in frac / population)
IFREQ = 1    #: Frequency axis (in line-profile / spectrum arrays)

__all__ = [
    "ITEMP",
    "IDEN",
    "IVEL",
    "IELE",
    "ITEL",
    "NPROPS",
    "ICELL",
    "ILEVEL",
    "IFREQ",
]
