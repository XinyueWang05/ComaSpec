"""Unit tests for spectroscopy and molecular-data objects."""

from __future__ import annotations

import numpy as np
import pytest

from ComaRTS.Core.Molecule import Molecule
from ComaRTS.Spectroscopy.BuiltinLines import (
    CO_115,
    CO_230,
    H2O_ORTHO_557,
    H2O_PARA_1113,
    NH3_572,
    OH_1667,
    BuiltinLines,
)
from ComaRTS.Spectroscopy.CDMS import CDMS
from ComaRTS.Spectroscopy.CollisionData import CollisionData
from ComaRTS.Spectroscopy.EnergyLevel import EnergyLevel
from ComaRTS.Spectroscopy.Hitran import Hitran
from ComaRTS.Spectroscopy.Lamda import Lamda
from ComaRTS.Spectroscopy.MolecularLine import MolecularLine
from ComaRTS.Spectroscopy.MolecularData import Water
from ComaRTS.Utils.Constants import c, h, k_B, m_h2o
from ComaRTS.Utils.Validation import ValidationError


def assert_equivalent_line(left, right):
    fields = (
        "species",
        "label",
        "nu_ul",
        "A_ul",
        "B_ul",
        "B_lu",
        "level_lower",
        "level_upper",
        "g_lower",
        "g_upper",
        "E_lower",
        "E_upper",
        "sigma_ul",
        "pump_lu_1au",
        "pump_ul_1au",
    )
    for field in fields:
        l_value = getattr(left, field)
        r_value = getattr(right, field)
        if isinstance(l_value, str):
            assert l_value == r_value
        else:
            assert np.isclose(l_value, r_value, rtol=1.0e-12, atol=0.0)


def test_energy_level_validates_required_metadata():
    level = EnergyLevel(index=0, label="1_01", energy=0.0, degeneracy=9.0)

    assert level.index == 0
    assert level.label == "1_01"
    assert level.energy == 0.0
    assert level.degeneracy == 9.0

    with pytest.raises(ValidationError, match="degeneracy"):
        EnergyLevel(index=1, label="bad", energy=0.0, degeneracy=0.0)


def test_molecular_line_uses_literature_symbol_fields():
    line = MolecularLine(
        species="ortho-H2O",
        label="1_10-1_01",
        nu_ul=556.9359877e9,
        A_ul=3.497e-3,
        level_lower=0,
        level_upper=1,
        g_lower=9.0,
        g_upper=9.0,
        E_lower=0.0,
        E_upper=h * 556.9359877e9,
        sigma_ul=2.924e-18,
        pump_lu_1au=1.654e-5,
        pump_ul_1au=1.423e-5,
    )

    assert line.nu_ul == 556.9359877e9
    assert line.A_ul == 3.497e-3
    assert line.level_lower == 0
    assert line.level_upper == 1
    assert line.g_lower == 9.0
    assert line.g_upper == 9.0
    assert line.E_lower == 0.0
    assert line.E_upper == h * line.nu_ul
    assert line.sigma_ul == 2.924e-18
    assert line.pump_lu_1au == 1.654e-5
    assert line.pump_ul_1au == 1.423e-5
    assert not hasattr(line, "mass")
    assert not hasattr(line, "frequency_hz")
    assert not hasattr(line, "A21")
    assert not hasattr(line, "lower")
    assert not hasattr(line, "gLower")


def test_molecular_line_rejects_missing_and_non_notational_fields():
    with pytest.raises(ValidationError, match="missing required.*E_upper"):
        MolecularLine(
            species="CO",
            label="1-0",
            nu_ul=115.2712018e9,
            A_ul=7.203e-8,
            level_lower=0,
            level_upper=1,
            g_lower=1.0,
            g_upper=3.0,
            E_lower=0.0,
        )

    with pytest.raises(ValidationError, match="non-notational.*frequency_hz"):
        MolecularLine(
            species="CO",
            label="1-0",
            frequency_hz=115.2712018e9,
            A_ul=7.203e-8,
            level_lower=0,
            level_upper=1,
            g_lower=1.0,
            g_upper=3.0,
            E_lower=0.0,
            E_upper=h * 115.2712018e9,
        )

    with pytest.raises(ValidationError, match="non-notational.*mass"):
        MolecularLine(
            species="CO",
            label="1-0",
            nu_ul=115.2712018e9,
            A_ul=7.203e-8,
            level_lower=0,
            level_upper=1,
            g_lower=1.0,
            g_upper=3.0,
            E_lower=0.0,
            E_upper=h * 115.2712018e9,
            mass=28.0,
        )


def test_line_name_is_read_only_and_identifies_transition():
    line = H2O_ORTHO_557

    assert line.name == "ortho-H2O:1_10-1_01"
    with pytest.raises(AttributeError):
        line.name = "mutated"


def test_einstein_b_coefficients_are_derived_from_a_ul():
    line = H2O_ORTHO_557

    assert np.isclose(line.B_ul, line.A_ul * c**2 / (2.0 * h * line.nu_ul**3))
    assert np.isclose(line.g_lower * line.B_lu, line.g_upper * line.B_ul)


def test_builtin_lines_are_ready_made_attributes_and_constants():
    assert BuiltinLines.H2O_ORTHO_557 is H2O_ORTHO_557
    assert BuiltinLines.H2O_PARA_1113 is H2O_PARA_1113
    assert BuiltinLines.CO_115 is CO_115
    assert BuiltinLines.CO_230 is CO_230
    assert BuiltinLines.NH3_572 is NH3_572
    assert BuiltinLines.OH_1667 is OH_1667
    assert H2O_ORTHO_557.name == "ortho-H2O:1_10-1_01"
    assert H2O_ORTHO_557.sigma_ul == 2.924e-18
    assert H2O_ORTHO_557.pump_lu_1au == 1.654e-5
    assert H2O_ORTHO_557.pump_ul_1au == 1.423e-5


def test_lamda_reader_yields_equivalent_molecular_line():
    built_in = H2O_ORTHO_557
    from_lamda = Lamda.read("h2o.dat", transition="1_10-1_01")

    assert from_lamda is not built_in
    assert_equivalent_line(from_lamda, built_in)


def test_hitran_and_cdms_reader_interfaces_are_stubs():
    with pytest.raises(NotImplementedError):
        Hitran.read("hitran.par")
    with pytest.raises(NotImplementedError):
        CDMS.read("cdms.cat")


def test_collision_data_interpolates_and_applies_detailed_balance():
    line = H2O_ORTHO_557
    collisions = CollisionData(
        partner="H2O",
        level_upper=line.level_upper,
        level_lower=line.level_lower,
        temperatures=[20.0, 100.0, 200.0],
        k_ul=[1.0e-16, 2.0e-16, 4.0e-16],
    )

    T = np.array([60.0, 150.0])
    k_ul = collisions.deexcitation_rate(T)
    expected_k_ul = np.array([1.5e-16, 3.0e-16])
    expected_k_lu = expected_k_ul * (line.g_upper / line.g_lower) * np.exp(
        -(line.E_upper - line.E_lower) / (k_B * T)
    )

    assert np.allclose(k_ul, expected_k_ul)
    assert np.allclose(collisions.excitation_rate(T, line), expected_k_lu)


def test_water_is_a_molecule_owning_levels_transitions_and_collisions():
    water = Water()
    line = H2O_ORTHO_557

    assert isinstance(water, Molecule)
    assert water.name == "ortho-H2O"
    assert water.mass == m_h2o
    assert water.reduced_mass == m_h2o / 2.0
    assert [level.index for level in water.levels] == [0, 1]
    assert np.allclose(water.energies, [line.E_lower, line.E_upper])
    assert np.allclose(water.degeneracies, [line.g_lower, line.g_upper])
    assert water.transitions == [line]
    assert water.get_transition("1_10-1_01") is line
    assert water.collision_datasets
    assert water.collision_datasets[0].partner == "H2O"
    assert not hasattr(water, "sigma_ul")
    assert not hasattr(water, "pump_lu_1au")
    assert not hasattr(water, "pump_ul_1au")
