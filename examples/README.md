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
- `escape_probability.ipynb` — the two population-coupling RT solvers: the physics of
  local (Sobolev) and spherical coupled escape probability, `jBar` and `Λ_ij` on the same
  coma, a homologous-flow check where Sobolev is exact, where and why the two differ, and
  the converged `T_ex` from each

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
