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
                index=line.level_l,
                label="1_01",
                energy=line.E_l,
                degeneracy=line.g_l,
            ),
            EnergyLevel(
                index=line.level_u,
                label="1_10",
                energy=line.E_u,
                degeneracy=line.g_u,
            ),
        ]
        collisions = [
            CollisionData(
                partner="H2O",
                level_u=line.level_u,
                level_l=line.level_l,
                temperatures=[20.0, 50.0, 100.0, 200.0],
                k_ul=[1.0e-16, 1.2e-16, 1.6e-16, 2.2e-16],
                source="builtin",
            )
        ]
        super().__init__(
            name="ortho-H2O",
            energies=[line.E_l, line.E_u],
            degeneracies=[line.g_l, line.g_u],
            transitions=[line],
            levels=levels,
            collision_datasets=collisions,
            mass=m_h2o,
            reduced_mass=m_h2o / 2.0,   # H2O-H2O reduced mass
        )
