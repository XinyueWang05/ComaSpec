# ComaSpec

A physics-first framework for non-LTE molecular line radiative transfer in cometary
comae, planetary atmospheres, and other astrophysical media. The first application is
sub-millimeter water lines in cometary comae.

ComaSpec is designed around the underlying physics: physical entities are first-class
objects (`Coma`, `LineTransition`, `RadiationField`, `Observation`), state is stored as
contiguous arrays, and algorithms are vectorized for NumPy/CuPy/JAX.

> **Physics determines the software architecture.**

## Status

Early development. Building the Phase-1 radiative-transfer core plus a minimal
observation layer:

```
Coma → LineTransition → LineProfile → Mechanisms → RadiationField
     → Statistical Equilibrium → Radiative Transfer → Spectrum → T_A(ν)
```

Geometry (rays, shape models, SPICE) and additional solvers (Monte Carlo, ALI) are
deferred.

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
src/comaspec/     the package (coma, molecule, line_profiles, mechanisms,
                  radiation, solver, observation; constants.py, index.py)
tests/            unit tests
examples/         runnable end-to-end examples
```
