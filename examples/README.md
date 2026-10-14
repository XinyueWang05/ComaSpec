# ComaRTS examples

Runnable, end-to-end examples of the ComaRTS pipeline. These are populated as the
implementation lands.

Notebooks, in pipeline order:

- `make_coma.ipynb` — build the coma state from the profile models
- `line_profile.ipynb` — the Gaussian local line profile
- `line_optics.ipynb` / `line_optics_nonLTE.ipynb` — emissivity, opacity, `S_ν`, `T_ex`
  for an LTE and for an imposed non-LTE coma
- `rates_water.ipynb` — the excitation mechanisms, the rate matrix, and statistical
  equilibrium for ortho-H₂O 557 GHz
- `statistical_equilibrium.ipynb` — `StatisticalEquilibriumSolver`: batched per-cell
  populations from a mechanism list and `jBar`, the two-level closed-form check, the
  response to `jBar`, and a three-level density sweep from the radiative limit to LTE
- `LocalEP_vs_spherical_lambda.ipynb` — the population-coupling RT solvers: the physics of
  local (Sobolev) escape probability and the spherical Λ-operator solver, `jBar` and `Λ_ij` on the same
  coma, a homologous-flow check where Sobolev is exact, where and why the two differ, and
  the converged `T_ex` from each, the nucleus boundary, and a DISORT cross-check of the
  spherical Λ solver
- `LocalEP_SphericalLambda_SphericalDisort.ipynb` — the three radiation-field solvers side by
  side: `jBar`, cost and transmission on one coma, the split of their differences into
  physics (local vs. spherical) and numerics (DISORT vs. analytic integration, shared
  direction quadrature), a radiative nucleus, populations converged with each, and what the
  non-scattering DISORT cross-check refuses
- `nonLTE_water_vs_production_rate.ipynb` — `NonLTESolver`: the converged non-LTE solution
  for ortho-H₂¹⁶O 557 GHz at Q = 10²⁶–10³⁰ s⁻¹, the excitation structure (`T_ex`, upper-level
  fraction, `⟨β⟩`, `jBar`), which mechanism makes which feature, how the thermalization
  radius scales with Q and how much of that is radiative trapping, what plain Λ-iteration
  costs as the line thickens, and the same controller driven by either RT solver

Still to come:

- `h2o_557_escape_probability.py` — converge the ortho-H₂O 557 GHz line with the
  escape-probability solver
- `simple_observation.py` — carry the converged coma through to an antenna-temperature
  spectrum `T_A(v)`

Notebooks expect to be run from this directory (they put the repository root on
`sys.path`, so ComaRTS need not be installed):

```bash
cd examples && jupyter lab rates_water.ipynb
```
