"""Photochemical level-specific production and destruction — optional, off by default.

Photodissociation destroys molecules and photochemistry creates them; neither
moves population between levels of the *same* molecule, so these terms are not
pair rates. They enter the rate equation as the source and sink

    ``dn_i/dt = sum_j (n_j P_ji - n_i P_ij) + P_i - D_i n_i``

with production `P_i` [m^-3 s^-1] and destruction `D_i` [s^-1]. Accordingly this
class contributes a zero pair-rate matrix from `evaluate` and returns its terms
from :meth:`source_sink`, which `RateMatrixBuilder` folds in as ``-D_i`` on the
diagonal and ``-P_i`` on the right-hand side.

**This mechanism is not part of the default model.** The v1 solve is stationary
local statistical equilibrium, where every molecule that is destroyed is also
replaced; listing it makes sense once a daughter species is populated by its
parent, or a level is fed selectively by photodissociation. It is written like
every other mechanism — zero-argument constructor, state read from the objects —
and it reads the terms the molecule declares::

    molecule.photochemical_production    # None, scalar, (nlevel,) or (ncell, nlevel)
    molecule.photochemical_destruction   # same, in s^-1

A molecule that declares neither (such as the built-in `Water`) makes this
mechanism a no-op, so it never changes a result by being listed alone.

The terms break the pure ``sum_i n_i = n_tot`` closure: with a net source or
sink the total density is no longer whatever `coma.props[IDEN]` says. v1 keeps
the normalization row regardless, so `n_tot` continues to set the scale and
these terms only redistribute the levels within it.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Validation import ValidationError
from .TransitionMechanism import TransitionMechanism


class PhotochemicalRates(TransitionMechanism):
    """Level-specific photochemical source `P_i` and sink `D_i`."""

    def evaluate(self, *, coma, molecule, radiation_field):
        """No pair rates: photochemistry does not move population between levels."""

        return self.zero_rates(coma, molecule)

    def source_sink(self, *, coma, molecule):
        production = getattr(molecule, "photochemical_production", None)
        destruction = getattr(molecule, "photochemical_destruction", None)
        if production is None and destruction is None:
            return None
        return (
            self.as_level_field(production, coma=coma, molecule=molecule,
                                name="photochemical_production"),
            self.as_level_field(destruction, coma=coma, molecule=molecule,
                                name="photochemical_destruction"),
        )

    def as_level_field(self, values, *, coma, molecule, name):
        """Broadcast a declared term to `(ncell, nlevel)`, validated and owned.

        Accepts `None` (zero), a scalar (same for every level and cell), a
        `(nlevel,)` array (radially uniform, level-specific), or a full
        `(ncell, nlevel)` field.
        """

        shape = (coma.ncell, molecule.nlevel)
        if values is None:
            return np.zeros(shape, dtype=np.float64)
        array = np.asarray(values, dtype=np.float64)
        if array.ndim > 2 or (array.ndim and array.shape[-1] != molecule.nlevel):
            raise ValidationError(
                f"{self.name}: {name} must be a scalar, (nlevel,), or (ncell, nlevel) "
                f"= {shape}, got shape {array.shape}"
            )
        field = np.ascontiguousarray(np.broadcast_to(array, shape), dtype=np.float64)
        if not np.all(np.isfinite(field)):
            raise ValidationError(f"{self.name}: {name} must be finite")
        if np.any(field < 0.0):
            raise ValidationError(f"{self.name}: {name} must be non-negative")
        return field


__all__ = ["PhotochemicalRates"]
