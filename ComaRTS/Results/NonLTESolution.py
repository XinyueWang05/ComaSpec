"""`NonLTESolution` — what the non-LTE iteration converged to, or stopped at.

The controller mutates `coma` in place, so the authoritative final state is the
coma itself; this object records what happened on the way there and keeps a
snapshot of the populations that were accepted last.

One subtlety worth knowing when reading `radiation_field`: it is the field of
the **last RT call**, computed from the previous iterate's populations, not
recomputed from the final ones. At convergence the two populations differ by
less than `tolerance`, so it is the right field for diagnostics (`jBar`,
`escape_probability`, `lambda_star`); it is not a self-consistent field for an
unconverged run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..Utils.Validation import ValidationError


@dataclass(frozen=True)
class NonLTESolution:
    """The outcome of `NonLTESolver.solve`."""

    coma: object                      #: the coma, carrying the final `population`/`frac`
    molecule: object                  #: the molecule the populations belong to
    radiation_field: object           #: `MeanRadiationField` of the last RT call
    population: np.ndarray            #: snapshot of the accepted `(ncell, nlevel)` [m^-3]
    residual: float                   #: last relative population residual
    n_iter: int                       #: iterations performed (RT + SE pairs)
    converged: bool                   #: `residual <= tolerance`
    tolerance: float                  #: the convergence threshold that was used
    residual_history: tuple = ()      #: residual after every iteration
    metadata: dict = field(default_factory=dict)  #: controller and solver settings

    @property
    def jBar(self):
        """`jBar (ncell, ntransition)` of the last RT call [W m^-2 sr^-1 Hz^-1]."""

        return self.radiation_field.jBar

    @property
    def frac(self):
        """Normalized level fractions `(ncell, nlevel)` of the final state."""

        return self.coma.frac

    def raise_if_not_converged(self):
        """Raise `ValidationError` unless the iteration met its tolerance.

        The controller itself reports non-convergence rather than raising, so a
        caller that would rather fail loudly asks for it here.
        """

        if not self.converged:
            raise ValidationError(
                f"non-LTE iteration did not converge: residual {self.residual:.3e} > "
                f"tolerance {self.tolerance:.3e} after {self.n_iter} iterations "
                f"({self.metadata.get('rt_solver', 'unknown solver')})"
            )
        return self

    def __repr__(self) -> str:
        state = "converged" if self.converged else "NOT converged"
        return (
            f"NonLTESolution({state}, n_iter={self.n_iter}, "
            f"residual={self.residual:.3e}, tolerance={self.tolerance:.3e})"
        )


__all__ = ["NonLTESolution"]
