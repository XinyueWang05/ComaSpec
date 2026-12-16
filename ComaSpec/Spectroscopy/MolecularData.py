"""Built-in molecules (`Molecule` instances carrying molecule-level data)."""

from __future__ import annotations

from ..Core.Molecule import Molecule
from ..Utils.Constants import m_h2o
from .BuiltinLines import BuiltinLines
from .EnergyLevel import EnergyLevel
from .WaterCollisionRates import DEFAULT, H2O_H2O_REDUCED_MASS, water_water_collisions


class Water(Molecule):
    """Ortho-H2O as a two-level system for the 557 GHz line.

    Molecular mass and H2O-H2O reduced mass live on the molecule. The line owns
    the transition-specific cross-section and solar-pumping coefficients. The
    H2O-H2O `CollisionData` comes from `collisions` (``"buffa2000"``,
    ``"buffa2000_fit"`` or ``"lee2011"``, see `WaterCollisionRates`) and takes
    precedence over `line.sigma_ul`.
    """

    def __init__(self, collisions=DEFAULT):
        line = BuiltinLines.H2O_ORTHO_557
        levels = [
            EnergyLevel(
                index=line.level_lower,
                label="1_01",
                energy=line.E_lower,
                degeneracy=line.g_lower,
            ),
            EnergyLevel(
                index=line.level_upper,
                label="1_10",
                energy=line.E_upper,
                degeneracy=line.g_upper,
            ),
        ]
        super().__init__(
            name="ortho-H2O",
            energies=[line.E_lower, line.E_upper],
            degeneracies=[line.g_lower, line.g_upper],
            transitions=[line],
            levels=levels,
            collision_datasets=[
                water_water_collisions(collisions, level_upper=line.level_upper,
                                       level_lower=line.level_lower)
            ],
            mass=m_h2o,
            reduced_mass=H2O_H2O_REDUCED_MASS,
            parent="H2O",
            spin_isomer="ortho",
        )
