"""`Molecule` - molecular data owning levels, transitions, and defaults.

A `Molecule` carries the parameters that mechanisms read, so mechanisms never
take loose physics arguments: molecular mass, level energies and degeneracies,
its `MolecularLine` list, and per-molecule collision defaults such as
`reduced_mass`. Transition-specific collision cross sections and pumping
coefficients live on each `MolecularLine`.

A molecule may name its `parent` species and `spin_isomer` — the nuclear-spin
symmetry species, ``"ortho"``/``"para"`` for H2O, ``"A"``/``"E"`` for CH3OH.
Spin isomers never interconvert, so each is a separate `Molecule` carrying the
same `parent`: a `BackgroundGas` of total water hands ortho- and para-H2O their
shares of the production rate, and a symmetry-labelled `SolarPumpingMatrix`
(e.g. from PSG) maps onto the molecule's own species.

`collision_cross_section` [m^2] is the molecule's average cross-section for
collisions with the coma water, the single parameter of `ThermalizingCollision`
(5e-18 m² = 5e-14 cm² is the value commonly adopted for comets).

`solar_pumping` is the molecule's `SolarPumpingMatrix` over its own levels,
read by `SolarPumping`. `attach_solar_pumping(matrix)` maps any source matrix
(Zakharov et al. 2007, PSG) onto the levels; swapping the
source is that one call. Without a matrix, the per-line `pump_*_1au`
coefficients are used.

A molecule may also declare level-specific photochemical terms
(`photochemical_production` [m^-3 s^-1], `photochemical_destruction` [s^-1]);
they stay `None` for a molecule whose levels are neither fed nor destroyed
selectively, which makes `Rates/PhotochemicalRates.py` a no-op.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Validation import ValidationError


#: Allowed `Molecule.spin_isomer` values.
SPIN_ISOMERS = (None, "ortho", "para", "A", "E")


class Molecule:
    def __init__(
        self,
        *,
        name,
        transitions,
        mass,
        reduced_mass,
        energies=None,
        degeneracies=None,
        levels=None,
        collision_datasets=None,
        photochemical_production=None,
        photochemical_destruction=None,
        parent=None,
        spin_isomer=None,
        collision_cross_section=None,
        solar_pumping=None,
        metadata=None,
    ):
        if not name:
            raise ValidationError("name must be non-empty")
        self.name = str(name)
        self.levels = [] if levels is None else list(levels)
        if self.levels:
            indices = [level.index for level in self.levels]
            if sorted(indices) != list(range(len(self.levels))):
                raise ValidationError("level indices must be contiguous from zero")
            if energies is None:
                energies = [level.energy for level in self.levels]
            if degeneracies is None:
                degeneracies = [level.degeneracy for level in self.levels]
        if energies is None or degeneracies is None:
            raise ValidationError("energies and degeneracies are required without levels")
        self.energies = np.ascontiguousarray(energies, dtype=np.float64)
        self.degeneracies = np.ascontiguousarray(degeneracies, dtype=np.float64)
        if self.energies.ndim != 1:
            raise ValidationError("energies must be one-dimensional")
        if self.degeneracies.shape != self.energies.shape:
            raise ValidationError("degeneracies must have the same shape as energies")
        if self.energies.size < 1:
            raise ValidationError("Molecule must have at least one level")
        if not np.all(np.isfinite(self.energies)):
            raise ValidationError("energies must be finite")
        if not np.all(np.isfinite(self.degeneracies)) or np.any(
            self.degeneracies <= 0.0
        ):
            raise ValidationError("degeneracies must be finite and positive")
        self.transitions = list(transitions)
        for line in self.transitions:
            if line.level_lower >= self.energies.size or line.level_upper >= self.energies.size:
                raise ValidationError("transition level index is out of bounds")
        self.collision_datasets = (
            [] if collision_datasets is None else list(collision_datasets)
        )
        # Optional level-specific photochemistry, validated and broadcast by
        # `PhotochemicalRates` (scalar, (nlevel,), or (ncell, nlevel)).
        self.photochemical_production = photochemical_production
        self.photochemical_destruction = photochemical_destruction
        self.mass = float(mass)
        self.reduced_mass = float(reduced_mass)
        if not np.isfinite(self.mass) or self.mass <= 0.0:
            raise ValidationError("mass must be finite and positive")
        if not np.isfinite(self.reduced_mass) or self.reduced_mass <= 0.0:
            raise ValidationError("reduced_mass must be finite and positive")
        self.parent = None if parent is None else str(parent)
        if spin_isomer not in SPIN_ISOMERS:
            raise ValidationError(f"spin_isomer must be one of {SPIN_ISOMERS}, got {spin_isomer!r}")
        if spin_isomer is not None and self.parent is None:
            raise ValidationError("a spin isomer needs its parent species (e.g. parent='H2O')")
        self.spin_isomer = spin_isomer
        self.collision_cross_section = (
            None if collision_cross_section is None else float(collision_cross_section))
        if self.collision_cross_section is not None and not (
                np.isfinite(self.collision_cross_section) and self.collision_cross_section > 0.0):
            raise ValidationError("collision_cross_section must be finite and positive [m^2]")
        self.solar_pumping = None
        if solar_pumping is not None:
            self._set_solar_pumping(solar_pumping)
        self.metadata = {} if metadata is None else dict(metadata)

    def _set_solar_pumping(self, matrix):
        shape = getattr(getattr(matrix, "G_1au", None), "shape", None)
        if shape != (self.nlevel, self.nlevel):
            raise ValidationError(
                f"solar_pumping must be a SolarPumpingMatrix on this molecule's "
                f"{self.nlevel} levels (got shape {shape}); use attach_solar_pumping()")
        self.solar_pumping = matrix

    def attach_solar_pumping(self, matrix, **match):
        """Map `matrix` onto this molecule's levels (`SolarPumpingMatrix.on`) and keep it.

        Returns the mapped matrix, whose `metadata["coverage"]` reports what
        the mapping kept.
        """
        mapped = matrix.on(self, **match)
        self._set_solar_pumping(mapped)
        return mapped

    @property
    def nlevel(self):
        return int(self.energies.size)

    @property
    def ntransition(self):
        return len(self.transitions)

    def get_transition(self, label):
        for line in self.transitions:
            if line.label == label:
                return line
        raise KeyError(f"no transition with label {label!r} in {self.name}")

    @property
    def transition_labels(self):
        return tuple(line.label for line in self.transitions)


__all__ = ["Molecule", "SPIN_ISOMERS"]
