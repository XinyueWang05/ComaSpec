"""Common instrument interface: the observer as the formal solver sees it.

An `Instrument` is an `Observer` — it is what the formal solver receives as
``observer`` — with a beam, a distance to the coma and its own spectral
sampling. It splits the synthetic observation into the two steps that belong
to the instrument, around the step that belongs to the formal solver:

1. `sky_quadrature(r_min=..., r_max=...)` tells the formal solver which lines
   of sight to trace: impact parameters `b_k` [m] in the coma, with weights
   `w_k` [sr] such that a spherically symmetric sky brightness gives the beam
   flux

       ``S_beam(nu) = ∫ I_nu(b) <B>(b/Delta) 2 pi b db / Delta² ≈ sum_k w_k I_nu(b_k)``

   with `Delta` the observer-coma distance and `<B>` the azimuthally averaged
   beam (`BeamPattern.radial_response`);
2. the formal solver integrates the intensity along those rays on the model
   frequencies the instrument asks for;
3. `observe(...)` reduces the ray intensities to the instrument's `Spectrum`.

The intensity handed back is the *line* intensity: the continuum and background
(CMB, nucleus) are removed first, as an ON-OFF single-dish spectrum or a
continuum-subtracted interferometric cube do.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..Core.Observer import Observer
from ..Utils.Validation import ValidationError, as_float64_c
from .BeamPattern import BeamPattern


@dataclass(frozen=True)
class SkyQuadrature:
    """Lines of sight and their beam weights for a spherically symmetric source."""

    impact_parameter: np.ndarray    #: (nray,) [m], ascending, measured in the coma
    weight: np.ndarray              #: (nray,) [sr]; sum = beam solid angle within r_max
    metadata: dict = field(default_factory=dict)

    @property
    def nray(self):
        return int(self.impact_parameter.size)


class Instrument(Observer, ABC):
    """Abstract instrument: an observer at `distance` [m] with a `beam`."""

    def __init__(self, *, distance, beam, metadata=None):
        if distance is None:
            raise ValidationError("an instrument needs the observer-coma distance [m]")
        if not isinstance(beam, BeamPattern):
            raise ValidationError("beam must be a BeamPattern")
        super().__init__(distance=distance, beam=beam, metadata=metadata)

    def projected(self, angle):
        """Projected length at the coma [m] of a sky angle [rad] (small angles)."""
        return np.asarray(angle, dtype=np.float64) * self.distance

    def sky_quadrature(self, *, r_min, r_max=None, n_ray=64, n_inner=4):
        """Impact parameters and weights covering the beam.

        Gauss-Legendre in `b` on ``[0, r_min]`` (`n_inner` rays; `r_min` is
        normally the nucleus radius, inside which rays end on the nucleus) and
        in `ln b` on ``[r_min, b_max]`` (`n_ray` rays), where `b_max` is the
        projected `beam.extent`, or `r_max` (the outer coma radius) if smaller.
        The `ln b` nodes follow the ~1/b coma column density.
        """

        r_min = float(r_min)
        b_beam = float(self.projected(self.beam.extent))
        b_max = b_beam if r_max is None else min(float(r_max), b_beam)
        if not (np.isfinite(r_min) and 0.0 < r_min < b_max):
            raise ValidationError(f"need 0 < r_min < b_max, got r_min={r_min}, b_max={b_max}")

        x, w = np.polynomial.legendre.leggauss(int(n_inner))
        b_in = 0.5 * r_min * (x + 1.0)
        w_in = 0.5 * r_min * w * b_in
        x, w = np.polynomial.legendre.leggauss(int(n_ray))
        s_lo, s_hi = np.log(r_min), np.log(b_max)
        b_out = np.exp(0.5 * (s_hi - s_lo) * (x + 1.0) + s_lo)
        w_out = 0.5 * (s_hi - s_lo) * w * b_out**2

        b = np.concatenate([b_in, b_out])
        weight = (2.0 * np.pi * np.concatenate([w_in, w_out]) / self.distance**2
                  * self.beam.radial_response(b / self.distance))
        return SkyQuadrature(
            impact_parameter=np.ascontiguousarray(b),
            weight=np.ascontiguousarray(weight),
            metadata={"r_min": r_min, "b_max": b_max, "truncated_by_r_max": b_max < b_beam,
                      "n_inner": int(n_inner), "n_ray": int(n_ray)},
        )

    @staticmethod
    def beam_flux(intensity, quadrature, *, continuum=None):
        """``S_beam(nu) = sum_k w_k [I_k(nu) - I_cont]`` [W m^-2 Hz^-1 per beam].

        `intensity` is `(nray, nnu)` [W m^-2 Hz^-1 sr^-1] on the quadrature's
        rays; `continuum` (broadcastable to it) is subtracted when given.
        """

        intensity = as_float64_c(intensity, name="intensity", ndim=2)
        if intensity.shape[0] != quadrature.nray:
            raise ValidationError(f"intensity has {intensity.shape[0]} rays, "
                                  f"quadrature has {quadrature.nray}")
        if continuum is not None:
            intensity = intensity - np.asarray(continuum, dtype=np.float64)
        return quadrature.weight @ intensity

    @abstractmethod
    def model_frequencies(self, window=None, **kwargs):
        """Model frequencies [Hz] the formal solver evaluates for `window`."""

    @abstractmethod
    def observe(self, intensity, *, quadrature, nu, **kwargs):
        """Reduce ray intensities `(nray, nnu)` on model frequencies `nu` to a `Spectrum`."""


__all__ = ["Instrument", "SkyQuadrature"]
