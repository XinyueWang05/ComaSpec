"""Radiative-transfer solver interfaces and implementations.

Population-coupling solvers share one contract, `solve(coma, molecule) ->
MeanRadiationField` with `jBar (ncell, ntransition)`, so they are
interchangeable inside the non-LTE iteration:

* `LocalEscapeProbabilitySolver` — Sobolev escape probability, cell by cell;
* `SphericalLambdaSolver` — formal solution along long characteristics
  through the spherical shells, returning the full Λ operator;
* `SphericalDisortSolver` — the same rays integrated by DISORT; non-scattering,
  for cross-validating `SphericalLambdaSolver` only (optional `pydisort`).
"""

from .LocalEscapeProbabilitySolver import LocalEscapeProbabilitySolver
from .RTSolver import RTSolver, T_CMB, planck, radiation_temperature
from .SphericalDisortSolver import SphericalDisortSolver
from .SphericalLambdaSolver import SphericalLambdaSolver

__all__ = [
    "LocalEscapeProbabilitySolver",
    "RTSolver",
    "SphericalDisortSolver",
    "SphericalLambdaSolver",
    "T_CMB",
    "planck",
    "radiation_temperature",
]
