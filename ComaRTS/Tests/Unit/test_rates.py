"""Unit tests for the Rates/ mechanism layer and rate-matrix assembly."""

from __future__ import annotations

import numpy as np
import pytest

from ComaRTS.Core.Coma import Coma
from ComaRTS.Results.MeanRadiationField import MeanRadiationField
from ComaRTS.Spectroscopy.BuiltinLines import BuiltinLines
from ComaRTS.Spectroscopy.MolecularData import Water
from ComaRTS.Utils.Constants import c, h, k_B
from ComaRTS.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL
from ComaRTS.Rates.TransitionMechanism import TransitionMechanism
from ComaRTS.Rates.RadiativeAbsorption import RadiativeAbsorption
from ComaRTS.Rates.RateMatrixBuilder import RateMatrixBuilder
from ComaRTS.Rates.SolarPumping import SolarPumping
from ComaRTS.Rates.SpontaneousEmission import SpontaneousEmission
from ComaRTS.Rates.StimulatedEmission import StimulatedEmission
from ComaRTS.Rates.WaterElectronCollision import WaterElectronCollision
from ComaRTS.Rates.WaterWaterCollision import WaterWaterCollision


def make_coma(ncell=4, n_tot=1.0e10, t_gas=50.0):
    props = np.zeros((5, ncell), dtype=np.float64)
    props[ITEMP] = t_gas
    props[IDEN] = n_tot
    props[IVEL] = 700.0
    props[IELE] = 1.0e-5 * n_tot
    props[ITEL] = max(t_gas, 100.0)
    xbound = np.geomspace(1.0e3, 1.0e6, ncell + 1)
    xcell = np.sqrt(xbound[:-1] * xbound[1:])
    return Coma(xcell=xcell, xbound=xbound, props=props, nlevel=2,
                heliocentric_distance=2.5)


def make_field(coma, molecule, jbar_value=1.0e-18):
    jbar = np.full((coma.ncell, molecule.ntransition), jbar_value, dtype=np.float64)
    return MeanRadiationField(jbar)


ALL_MECHANISMS = [
    SpontaneousEmission, StimulatedEmission, RadiativeAbsorption,
    WaterWaterCollision, WaterElectronCollision, SolarPumping,
]


def test_einstein_relations():
    line = BuiltinLines.H2O_ORTHO_557
    assert np.isclose(line.B_ul, line.A_ul * c**2 / (2.0 * h * line.nu_ul**3), rtol=1e-12)
    assert np.isclose(line.g_lower * line.B_lu, line.g_upper * line.B_ul, rtol=1e-12)


def test_name_property():
    assert BuiltinLines.H2O_ORTHO_557.name == "ortho-H2O:1_10-1_01"


def test_evaluate_is_keyword_only():
    coma, molecule = make_coma(), Water()
    field = make_field(coma, molecule)
    with pytest.raises(TypeError):
        SpontaneousEmission().evaluate(coma, molecule, field)  # positional -> error


def test_all_mechanisms_derive_from_base_and_are_zero_arg():
    for cls in ALL_MECHANISMS:
        assert issubclass(cls, TransitionMechanism)
        cls()  # zero-argument constructor


def test_spontaneous_emission_is_a_ul_down_only():
    coma, molecule = make_coma(), Water()
    line = molecule.transitions[0]
    P = SpontaneousEmission().evaluate(coma=coma, molecule=molecule, radiation_field=None)
    assert np.allclose(P[:, line.level_upper, line.level_lower], line.A_ul)
    assert np.allclose(P[:, line.level_lower, line.level_upper], 0.0)


def test_detailed_balance_water_water():
    coma, molecule = make_coma(t_gas=60.0), Water()
    line = molecule.transitions[0]
    P = WaterWaterCollision().evaluate(coma=coma, molecule=molecule, radiation_field=None)
    c_ul = P[:, line.level_upper, line.level_lower]   # de-excitation
    c_lu = P[:, line.level_lower, line.level_upper]   # excitation
    v_th = np.sqrt(8.0 * k_B * coma.gas_temperature / (np.pi * molecule.reduced_mass))
    expected_c_ul = coma.total_density * v_th * line.sigma_ul
    expected = (line.g_upper / line.g_lower) * np.exp(-(line.E_upper - line.E_lower) / (k_B * coma.gas_temperature))
    assert np.allclose(c_ul, expected_c_ul, rtol=1e-12)
    assert np.allclose(c_lu / c_ul, expected, rtol=1e-12)


def test_solar_pumping_uses_transition_coefficients():
    coma, molecule = make_coma(), Water()
    line = molecule.transitions[0]

    P = SolarPumping().evaluate(coma=coma, molecule=molecule, radiation_field=None)
    scale = coma.heliocentric_distance ** -2

    assert np.allclose(P[:, line.level_lower, line.level_upper], line.pump_lu_1au * scale)
    assert np.allclose(P[:, line.level_upper, line.level_lower], line.pump_ul_1au * scale)


def test_omitting_mechanism_removes_only_its_rates():
    coma, molecule = make_coma(), Water()
    field = make_field(coma, molecule)
    full = [m() for m in ALL_MECHANISMS]
    without_pump = full[:-1]                    # drop SolarPumping (its line commented out)
    p_full = RateMatrixBuilder(full).accumulate_rates(
        coma=coma, molecule=molecule, radiation_field=field)
    p_without = RateMatrixBuilder(without_pump).accumulate_rates(
        coma=coma, molecule=molecule, radiation_field=field)
    p_pump = SolarPumping().evaluate(coma=coma, molecule=molecule, radiation_field=field)
    assert np.allclose(p_full - p_without, p_pump)


def test_two_level_closed_form_matches_matrix_solve():
    coma, molecule = make_coma(), Water()
    field = make_field(coma, molecule)
    line = molecule.transitions[0]
    mechanisms = [SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
                  WaterWaterCollision(), WaterElectronCollision()]
    builder = RateMatrixBuilder(mechanisms)

    P = builder.accumulate_rates(coma=coma, molecule=molecule, radiation_field=field)
    l, u = line.level_lower, line.level_upper
    p_ul = P[:, u, l]   # u -> l
    p_lu = P[:, l, u]   # l -> u
    n_tot = coma.total_density
    n_u_closed = n_tot * p_lu / (p_lu + p_ul)

    M, rhs = builder.build(coma=coma, molecule=molecule, radiation_field=field)
    n = np.linalg.solve(M, rhs)                 # (ncell, nlevel)
    assert np.allclose(n.sum(axis=1), n_tot)
    assert np.all(n >= 0.0)
    assert np.allclose(n[:, u], n_u_closed, rtol=1e-10)
