"""Molecular energy level metadata."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from ..Utils.Validation import ValidationError


class EnergyLevel:
    """One molecule-level state used by `MolecularLine` level indices."""

    def __init__(self, *, index, label, energy, degeneracy):
        if isinstance(index, (bool, np.bool_)) or not isinstance(index, Integral):
            raise ValidationError("index must be an integer >= 0")
        self.index = int(index)
        if self.index < 0:
            raise ValidationError("index must be an integer >= 0")
        if not label:
            raise ValidationError("label must be non-empty")
        self.label = str(label)
        self.energy = float(energy)
        self.degeneracy = float(degeneracy)
        if not np.isfinite(self.energy):
            raise ValidationError("energy must be finite")
        if not np.isfinite(self.degeneracy) or self.degeneracy <= 0.0:
            raise ValidationError("degeneracy must be finite and positive")

    def __repr__(self):
        return (
            f"EnergyLevel(index={self.index}, label={self.label!r}, "
            f"energy={self.energy:.6e}, degeneracy={self.degeneracy:g})"
        )


__all__ = ["EnergyLevel"]
