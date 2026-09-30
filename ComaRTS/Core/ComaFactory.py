"""Build a `Coma` by orchestrating the profile models in the standard sequence.

Sequence (v2 design spec section 5.1):
    boundaries -> centers -> velocity -> temperature -> density
    -> electrons -> assemble props -> Coma -> (optional) initialize populations

The factory keeps the physics in the swappable `Profiles/` objects; `Coma`
remains a validated state container.
"""

from __future__ import annotations

import numpy as np

from ..Profiles.DensityProfile import DensityProfile
from ..Profiles.ElectronProfile import ElectronProfile
from ..Profiles.TemperatureProfile import TemperatureProfile
from ..Profiles.VelocityProfile import VelocityProfile
from ..Populations.PopulationInitializer import GroundStateInitializer
from ..Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL, NPROPS
from .Coma import Coma


class ComaFactory:
    def __init__(
        self,
        velocity_profile=None,
        temperature_profile=None,
        density_profile=None,
        electron_profile=None,
        initializer=None,
    ):
        self.velocity_profile = velocity_profile or VelocityProfile()
        self.temperature_profile = temperature_profile or TemperatureProfile()
        self.density_profile = density_profile or DensityProfile()
        self.electron_profile = electron_profile or ElectronProfile()
        self.initializer = initializer if initializer is not None else GroundStateInitializer()

    def build(
        self,
        *,
        ncell,
        r_nucleus,
        r_outer,
        production_rate,
        heliocentric_distance,
        nlevel,
        molecule=None,
        nucleus=None,
    ):
        if ncell < 1:
            raise ValueError("ncell must be >= 1")
        if not np.isfinite(r_nucleus) or not np.isfinite(r_outer):
            raise ValueError("r_nucleus and r_outer must be finite")
        if not (0.0 < r_nucleus < r_outer):
            raise ValueError("require 0 < r_nucleus < r_outer")
        if not np.isfinite(heliocentric_distance) or heliocentric_distance <= 0.0:
            raise ValueError("heliocentric_distance must be finite and positive")

        # logarithmic shells; cell centers are the geometric means
        xbound = np.geomspace(r_nucleus, r_outer, ncell + 1)
        xcell = np.sqrt(xbound[:-1] * xbound[1:])

        velocity = self.velocity_profile.evaluate(xcell)
        temperature = self.temperature_profile.evaluate(xcell)
        density = self.density_profile.evaluate(
            xcell, velocity,
            production_rate=production_rate,
            heliocentric_distance=heliocentric_distance,
            r_nucleus=r_nucleus,
        )
        electron_density, electron_temperature = self.electron_profile.evaluate(
            xcell=xcell,
            velocity=velocity,
            temperature=temperature,
            production_rate=production_rate,
            heliocentric_distance=heliocentric_distance,
        )

        props = np.zeros((NPROPS, ncell), dtype=np.float64, order="C")
        props[ITEMP] = temperature
        props[IDEN] = density
        props[IVEL] = velocity
        props[IELE] = electron_density
        props[ITEL] = electron_temperature

        coma = Coma(
            xcell=xcell,
            xbound=xbound,
            props=props,
            nlevel=nlevel,
            heliocentric_distance=heliocentric_distance,
            production_rate=production_rate,
            nucleus=nucleus,
        )
        self.initializer.apply(coma, molecule=molecule)
        return coma.validate()


def make_coma(
    *,
    ncell,
    r_nucleus,
    r_outer,
    production_rate,
    heliocentric_distance,
    nlevel,
    molecule=None,
    initializer=None,
    velocity_profile=None,
    temperature_profile=None,
    density_profile=None,
    electron_profile=None,
    nucleus=None,
):
    """Convenience one-call builder using default profiles unless overridden.

    `nucleus` (a `Nucleus` with `radius == r_nucleus`) is attached as
    `coma.nucleus`, the inner radiative boundary the RT solvers read.
    """
    factory = ComaFactory(
        velocity_profile=velocity_profile,
        temperature_profile=temperature_profile,
        density_profile=density_profile,
        electron_profile=electron_profile,
        initializer=initializer,
    )
    return factory.build(
        ncell=ncell,
        r_nucleus=r_nucleus,
        r_outer=r_outer,
        production_rate=production_rate,
        heliocentric_distance=heliocentric_distance,
        nlevel=nlevel,
        molecule=molecule,
        nucleus=nucleus,
    )
