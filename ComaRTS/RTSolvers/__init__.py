"""Radiative-transfer solver interfaces and implementations.

Population-coupling solvers share one contract, `solve(coma, molecule) ->
MeanRadiationField` with `jBar (ncell, ntransition)`, so they are
interchangeable inside the non-LTE iteration:

* `LocalEscapeProbabilitySolver` — Sobolev escape probability, cell by cell;
* `SphericalCoupledEscapeProbabilitySolver` — shell-to-shell coupling `Λ_ij`
  by ray tracing through the spherical shells.
"""

from .LocalEscapeProbabilitySolver import LocalEscapeProbabilitySolver
from .RTSolver import RTSolver, T_CMB, planck, radiation_temperature
from .SphericalCoupledEscapeProbabilitySolver import SphericalCoupledEscapeProbabilitySolver

__all__ = [
    "LocalEscapeProbabilitySolver",
    "RTSolver",
    "SphericalCoupledEscapeProbabilitySolver",
    "T_CMB",
    "planck",
    "radiation_temperature",
]
