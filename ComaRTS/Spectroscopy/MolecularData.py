"""Built-in molecules (`Molecule` instances carrying molecule-level data)."""

from __future__ import annotations

from ..Core.Molecule import Molecule
from ..Utils.Constants import m_h2o
from .BuiltinLines import BuiltinLines
from .CollisionData import CollisionData
from .EnergyLevel import EnergyLevel


class Water(Molecule):
    """Ortho-H2O as a two-level system for the 557 GHz line.

    Molecular mass and H2O-H2O reduced mass live on the molecule. The line owns
    the transition-specific cross-section and solar-pumping coefficients.
    """

    def __init__(self):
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
        collisions = [
            CollisionData(
                partner="H2O",
                level_upper=line.level_upper,
                level_lower=line.level_lower,
                temperatures=[20.0, 50.0, 100.0, 200.0],
                k_ul=[1.0e-16, 1.2e-16, 1.6e-16, 2.2e-16],
                source="builtin",
            )
        ]
        super().__init__(
            name="ortho-H2O",
            energies=[line.E_lower, line.E_upper],
            degeneracies=[line.g_lower, line.g_upper],
            transitions=[line],
            levels=levels,
            collision_datasets=collisions,
            mass=m_h2o,
            reduced_mass=m_h2o / 2.0,   # H2O-H2O reduced mass
        )
