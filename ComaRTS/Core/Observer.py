"""Observer context object for synthetic-observation setup."""

from __future__ import annotations

import numpy as np

from ..Utils.Validation import ValidationError, as_float64_c


class Observer:
    """Minimal observer descriptor.

    Formal solvers will own the spectral bins; this object carries observer
    geometry/context without becoming a solver configuration bundle.
    """

    def __init__(
        self,
        *,
        distance=None,
        position=None,
        velocity=None,
        beam=None,
        metadata=None,
    ):
        self.distance = None if distance is None else float(distance)
        if self.distance is not None and (
            not np.isfinite(self.distance) or self.distance <= 0.0
        ):
            raise ValidationError("distance must be finite and positive")
        self.position = (
            None
            if position is None
            else as_float64_c(position, name="position", shape=(3,))
        )
        self.velocity = (
            None
            if velocity is None
            else as_float64_c(velocity, name="velocity", shape=(3,))
        )
        self.beam = beam
        self.metadata = {} if metadata is None else dict(metadata)


__all__ = ["Observer"]
