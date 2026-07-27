"""Nucleus context object for coma construction and geometry."""

from __future__ import annotations

import numpy as np

from ..Utils.Validation import ValidationError, as_float64_c


class Nucleus:
    """Minimal nucleus descriptor.

    The coma grid and profile factory consume the radius; later geometry code can
    use the position and metadata without changing the construction interface.
    """

    def __init__(self, *, radius, position=None, metadata=None):
        self.radius = float(radius)
        if not np.isfinite(self.radius) or self.radius <= 0.0:
            raise ValidationError("radius must be finite and positive")
        self.position = (
            np.zeros(3, dtype=np.float64)
            if position is None
            else as_float64_c(position, name="position", shape=(3,))
        )
        self.metadata = {} if metadata is None else dict(metadata)


__all__ = ["Nucleus"]
