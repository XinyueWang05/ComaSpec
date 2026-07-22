# ComaSpec examples

Runnable, end-to-end examples of the ComaSpec pipeline. These are populated as the
implementation lands:

- `two_level_water.py` — minimal two-level statistical-equilibrium sanity check
- `h2o_557_escape_probability.py` — converge the ortho-H₂O 557 GHz line with the
  escape-probability solver
- `simple_observation.py` — carry the converged coma through to an antenna-temperature
  spectrum `T_A(ν)`

Run one with, e.g.:

```bash
python examples/h2o_557_escape_probability.py
```
