"""Radiative-transfer solver interfaces and implementations.

Population-coupling solvers share one contract, `solve(coma, molecule) ->
MeanRadiationField` with `jBar (ncell, ntransition)`, so they are
interchangeable inside the non-LTE iteration:

* `LocalEscapeProbabilitySolver` — Sobolev escape probability, cell by cell;
* `SphericalLambdaSolver` — formal solution along long characteristics
  through the spherical shells, returning the full Λ operator;
* `SphericalDisortSolver` — the same rays integrated by DISORT; non-scattering,
  for cross-validating `SphericalLambdaSolver` only (optional `pydisort`).

Formal solvers turn converged populations into an instrument's spectrum,
`solve(coma, molecule, observer, window=...) -> Spectrum`:

* `FormalRTSolver` — template (rays and frequencies from the instrument,
  continuum subtraction, `observer.observe`);
* `SphericalFormalSolver` — long characteristics along observer rays, on the
  `ShellRayTracer` kernel it shares with `SphericalLambdaSolver` (design D19).
"""

from .FormalRTSolver import FormalRTSolver
from .LocalEscapeProbabilitySolver import LocalEscapeProbabilitySolver
from .RTSolver import RTSolver, T_CMB, planck, radiation_temperature
from .SphericalDisortSolver import SphericalDisortSolver
from .SphericalFormalSolver import SphericalFormalSolver
from .SphericalLambdaSolver import SphericalLambdaSolver

__all__ = [
    "FormalRTSolver",
    "LocalEscapeProbabilitySolver",
    "RTSolver",
    "SphericalDisortSolver",
    "SphericalFormalSolver",
    "SphericalLambdaSolver",
    "T_CMB",
    "planck",
    "radiation_temperature",
]
