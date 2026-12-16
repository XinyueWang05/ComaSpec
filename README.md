# ComaSpec — Coma Atmospheric Radiative Transfer Simulator

A modular radiative transfer simulator for cometary atmospheres and planetary
plume ejecta, with extensible solvers and high-performance computing.

ComaSpec treats non-LTE molecular excitation and spectral-line radiative
transfer. The first application is sub-millimeter water lines in cometary
comae.

ComaSpec is designed around the underlying physics: physical entities are
first-class objects (`Coma`, `MolecularLine`, `MeanRadiationField`, `Spectrum`),
state is stored as contiguous `float64` arrays, and algorithms are vectorized for
NumPy/CuPy/JAX.

> **Physics determines the software architecture.**

## Status

Early development. Building the v1 radiative-transfer core:

```
Coma → Molecule/MolecularLine → LineProfile → Rates → RT (Local EP / SphericalLambdaSolver)
     → Statistical Equilibrium → NonLTESolver → SphericalFormalSolver → Spectrum T_A(v)
```

Deferred RT solvers (Monte Carlo, spherical Λ-iteration, plane-parallel DISORT)
are stubs only. The binding design rules live in
[`ComaSpec-project-design-spec-v2.md`](ComaSpec-project-design-spec-v2.md).

## Install (development)

```bash
pip install -e ".[dev]"
```

## Run the tests

```bash
pytest
```

## Layout

```
ComaSpec/         the package
  Core/           Coma, ComaFactory, Molecule, Observer
  Profiles/       density / temperature / velocity / electron profiles
  Geometry/       spherical ray tracer, beam geometry
  Spectroscopy/   MolecularLine, BuiltinLines, LAMDA/HITRAN/CDMS readers,
                  line profiles, line optics
  Rates/          excitation mechanisms + rate-matrix assembly
  Populations/    StatisticalEquilibriumSolver, NonLTESolver
  RTSolvers/      RTSolver / FormalRTSolver + Local EP, spherical Λ,
                  SphericalFormalSolver (+ deferred stubs)
  Results/        MeanRadiationField, NonLTESolution, FormalSolution, Spectrum
  Instruments/    beam pattern, MIRO / ALMA
  Utils/          Constants, Indices, Numerics, Units, Validation
  Tests/          Unit / Integration / Benchmarks
examples/         runnable end-to-end examples
```
