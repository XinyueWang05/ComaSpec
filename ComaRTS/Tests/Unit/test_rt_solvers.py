"""Unit tests for the population-coupling RT solvers (task group 9).

Pinned here: the shared `jBar` contract, the optically thin limit, the thick
thermalized limit, the exact Sobolev result in a homologous flow (where local
escape probability is the correct answer and the coupled solver must reproduce
it), the photon-conservation sum rule of `Λ`, storage-order independence, and
the handling of empty and inverted cells.
"""

from __future__ import annotations

import numpy as np
import pytest

from ComaRTS.Core.Coma import Coma
from ComaRTS.Core.ComaFactory import make_coma
from ComaRTS.Core.Molecule import Molecule
from ComaRTS.Populations.PopulationInitializer import LTEInitializer
from ComaRTS.Populations.StatisticalEquilibriumSolver import StatisticalEquilibriumSolver
from ComaRTS.Rates.RadiativeAbsorption import RadiativeAbsorption
from ComaRTS.Rates.SpontaneousEmission import SpontaneousEmission
from ComaRTS.Rates.StimulatedEmission import StimulatedEmission
from ComaRTS.Rates.WaterWaterCollision import WaterWaterCollision
from ComaRTS.Results.MeanRadiationField import MeanRadiationField
from ComaRTS.RTSolvers import (
    LocalEscapeProbabilitySolver,
    RTSolver,
    SphericalCoupledEscapeProbabilitySolver,
    planck,
    radiation_temperature,
)
from ComaRTS.RTSolvers.RTSolver import escape_beta, trapped_per_tau
from ComaRTS.Spectroscopy.LineOptics import LineOptics
from ComaRTS.Spectroscopy.MolecularData import Water
from ComaRTS.Spectroscopy.MolecularLine import MolecularLine
from ComaRTS.Utils.Constants import h
from ComaRTS.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL
from ComaRTS.Utils.Validation import ValidationError

SOLVERS = (LocalEscapeProbabilitySolver, SphericalCoupledEscapeProbabilitySolver)


def outflow_coma(molecule, *, production_rate=3.7e26, ncell=24):
    return make_coma(
        ncell=ncell, r_nucleus=1.6e3, r_outer=1.0e9, production_rate=production_rate,
        heliocentric_distance=2.5, nlevel=molecule.nlevel, molecule=molecule,
        initializer=LTEInitializer(),
    )


def hubble_coma(molecule, *, n_tot, ncell=30, T=10.0, rate=1.0e-2, reverse=False):
    """Uniform, isothermal, homologous flow ``v = rate · r``: the Sobolev test bed.

    ``dv_los/ds = rate`` in every direction, so the Sobolev optical depth is
    isotropic and uniform, and with ``v >> sigma_v`` the local escape
    probability is the exact answer away from the edges.
    """

    xbound = np.geomspace(1.0e5, 1.0e6, ncell + 1)
    xcell = np.sqrt(xbound[:-1] * xbound[1:])
    if reverse:
        xbound, xcell = xbound[::-1].copy(), xcell[::-1].copy()
    props = np.zeros((5, ncell))
    props[ITEMP] = T
    props[IDEN] = n_tot
    props[IVEL] = rate * xcell
    props[ITEL] = T
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=molecule.nlevel)
    LTEInitializer().apply(coma, molecule)
    return coma


def three_level_molecule():
    nu_01, nu_12 = 500.0e9, 800.0e9
    lines = [
        MolecularLine(species="X", label="1-0", nu_ul=nu_01, A_ul=1.0e-3,
                      level_lower=0, level_upper=1, g_lower=1.0, g_upper=3.0,
                      E_lower=0.0, E_upper=h * nu_01, sigma_ul=1.0e-18,
                      pump_lu_1au=0.0, pump_ul_1au=0.0),
        MolecularLine(species="X", label="2-1", nu_ul=nu_12, A_ul=5.0e-3,
                      level_lower=1, level_upper=2, g_lower=3.0, g_upper=5.0,
                      E_lower=h * nu_01, E_upper=h * (nu_01 + nu_12), sigma_ul=4.0e-19,
                      pump_lu_1au=0.0, pump_ul_1au=0.0),
    ]
    return Molecule(name="X", transitions=lines,
                    energies=[0.0, h * nu_01, h * (nu_01 + nu_12)],
                    degeneracies=[1.0, 3.0, 5.0], mass=3.0e-26, reduced_mass=1.5e-26)


def source_function(coma, molecule, line):
    return LineOptics(coma=coma, molecule=molecule, line=line).source_function().value


# --- numerics -----------------------------------------------------------------


def test_escape_functions_are_accurate_across_the_series_switch():
    tau = np.array([0.0, 1e-8, 1e-5, 9.9e-5, 1.01e-4, 5e-3, 9.9e-3, 1.01e-2, 1.0, 50.0, 1e12])
    exact_beta = np.where(tau > 0, -np.expm1(-tau) / np.where(tau > 0, tau, 1), 1.0)
    assert np.allclose(escape_beta(tau), exact_beta, rtol=1e-10)
    assert escape_beta(0.0) == 1.0
    assert trapped_per_tau(0.0) == 0.5
    large = tau >= 1.0
    assert np.allclose(trapped_per_tau(tau)[large], (1 - exact_beta[large]) / tau[large], rtol=1e-12)
    # Smooth through the series switch at 1e-2.
    assert trapped_per_tau(9.99e-3) == pytest.approx(trapped_per_tau(1.001e-2), rel=1e-4)


def test_planck_and_radiation_temperature_are_inverse():
    nu = 556.936e9
    T = np.array([2.725, 10.0, 300.0])
    assert np.allclose(radiation_temperature(nu, planck(nu, T)), T, rtol=1e-12)
    assert planck(nu, 0.0) == 0.0
    assert radiation_temperature(nu, 0.0) == 0.0


# --- the shared contract ------------------------------------------------------


def test_rt_solver_is_abstract():
    with pytest.raises(TypeError):
        RTSolver()


@pytest.mark.parametrize("solver_cls", SOLVERS)
@pytest.mark.parametrize("molecule_factory", [Water, three_level_molecule])
def test_both_solvers_return_the_same_jbar_contract(solver_cls, molecule_factory):
    molecule = molecule_factory()
    coma = outflow_coma(molecule, ncell=12)
    field = solver_cls().solve(coma, molecule)

    assert isinstance(field, MeanRadiationField)
    assert field.jBar.shape == (coma.ncell, molecule.ntransition)
    assert field.jBar.dtype == np.float64 and field.jBar.flags.c_contiguous
    assert np.all(np.isfinite(field.jBar)) and np.all(field.jBar >= 0.0)
    for diagnostic in (field.jBar_external, field.escape_probability, field.lambda_star):
        assert diagnostic.shape == field.jBar.shape
    assert field.inverted.shape == field.jBar.shape


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_either_solver_feeds_statistical_equilibrium_unchanged(solver_cls):
    molecule = Water()
    coma = outflow_coma(molecule, ncell=12)
    se = StatisticalEquilibriumSolver([SpontaneousEmission(), StimulatedEmission(),
                                       RadiativeAbsorption(), WaterWaterCollision()])
    populations = se.solve(coma, molecule, solver_cls().solve(coma, molecule))
    assert np.allclose(populations.sum(axis=1), coma.total_density)


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_level_mismatch_is_rejected(solver_cls):
    coma = outflow_coma(Water(), ncell=6)
    with pytest.raises(ValidationError, match="nlevel"):
        solver_cls().solve(coma, three_level_molecule())


# --- physical limits ----------------------------------------------------------


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_optically_thin_jbar_tends_to_the_external_field(solver_cls):
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e10, ncell=12)
    field = solver_cls().solve(coma, molecule)
    J_ext = planck(molecule.transitions[0].nu_ul, 2.725)
    assert np.allclose(field.jBar, J_ext, rtol=1e-6)
    assert np.allclose(field.escape_probability, 1.0, atol=1e-6)


def test_local_and_coupled_agree_in_the_thin_limit():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e18, ncell=16)
    local = LocalEscapeProbabilitySolver().solve(coma, molecule)
    coupled = SphericalCoupledEscapeProbabilitySolver().solve(coma, molecule)
    assert np.allclose(coupled.jBar, local.jBar, rtol=1e-4)


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_thick_lte_gas_thermalizes_jbar_to_the_source_function(solver_cls):
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=1.0e17)
    field = solver_cls().solve(coma, molecule)
    S = source_function(coma, molecule, molecule.transitions[0])
    assert np.allclose(field.jBar[:, 0], S, rtol=1e-3)
    assert np.all(field.lambda_star > 0.99)


@pytest.mark.parametrize("n_tot", [1.0e10, 1.0e12, 1.0e13])
def test_local_solver_is_the_exact_sobolev_result_in_a_homologous_flow(n_tot):
    molecule = Water()
    line = molecule.transitions[0]
    coma = hubble_coma(molecule, n_tot=n_tot)
    field = LocalEscapeProbabilitySolver().solve(coma, molecule)

    # dv_los/ds = rate for every direction: one tau, one beta, no angular average.
    kappa = LineOptics(coma=coma, molecule=molecule, line=line).opacity_coefficient()
    tau = (h * 2.99792458e8 / (4 * np.pi)) * kappa / 1.0e-2
    beta = -np.expm1(-tau) / tau
    S = source_function(coma, molecule, line)
    expected = (1 - beta) * S + beta * planck(line.nu_ul, 2.725)
    assert np.allclose(field.escape_probability[:, 0], beta, rtol=1e-12)
    assert np.allclose(field.jBar[:, 0], expected, rtol=1e-12)


@pytest.mark.parametrize("n_tot", [1.0e10, 1.0e12, 1.0e13])
def test_coupled_solver_reproduces_sobolev_away_from_the_edges(n_tot):
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=n_tot)
    local = LocalEscapeProbabilitySolver().solve(coma, molecule)
    coupled = SphericalCoupledEscapeProbabilitySolver().solve(coma, molecule)
    interior = slice(8, 22)
    assert np.allclose(coupled.jBar[interior], local.jBar[interior], rtol=1e-4)
    assert np.allclose(coupled.escape_probability[interior],
                       local.escape_probability[interior], rtol=1e-3)


def test_local_angular_quadrature_resolves_a_coasting_flow():
    # Constant velocity: tau_S(mu) ~ 1/(1 - mu^2), the case a mu-uniform rule misses.
    molecule = Water()
    coma = outflow_coma(molecule, ncell=24)
    reference = LocalEscapeProbabilitySolver(n_mu=2000).solve(coma, molecule).jBar
    assert np.allclose(LocalEscapeProbabilitySolver().solve(coma, molecule).jBar,
                       reference, rtol=1e-4)


def test_coupled_quadrature_is_converged_at_the_defaults():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e28, ncell=24)
    default = SphericalCoupledEscapeProbabilitySolver().solve(coma, molecule).jBar
    refined = SphericalCoupledEscapeProbabilitySolver(
        n_mu=48, n_mu_nucleus=16, n_freq=24, n_sub=6).solve(coma, molecule).jBar
    assert np.allclose(default, refined, rtol=1e-2)


# --- coupled operator ---------------------------------------------------------


def test_lambda_operator_reconstructs_jbar():
    molecule = three_level_molecule()
    coma = outflow_coma(molecule, production_rate=1.0e28, ncell=12)
    field = SphericalCoupledEscapeProbabilitySolver().solve(coma, molecule)
    for t, line in enumerate(molecule.transitions):
        S = source_function(coma, molecule, line)
        rebuilt = field.lambda_operator[:, :, t] @ S + field.metadata["boundary"][:, t]
        assert np.allclose(rebuilt, field.jBar[:, t], rtol=1e-12)
    assert np.allclose(np.einsum("iit->it", field.lambda_operator), field.lambda_star)


def test_lambda_rows_and_escape_conserve_photons():
    # Along each ray the weights e^-tau_before (1 - e^-dtau) and e^-tau_total
    # telescope to one: every direction ends somewhere.
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e28, ncell=16)
    field = SphericalCoupledEscapeProbabilitySolver().solve(coma, molecule)
    assert np.all(field.lambda_operator >= 0.0)
    total = field.lambda_operator.sum(axis=1) + field.escape_probability
    assert np.allclose(total, 1.0, rtol=1e-12)


# --- grid handling, empty and inverted cells ------------------------------------


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_reversed_storage_order_gives_the_same_physics(solver_cls):
    molecule = Water()
    forward = solver_cls().solve(hubble_coma(molecule, n_tot=1e12, ncell=12), molecule)
    reverse = solver_cls().solve(hubble_coma(molecule, n_tot=1e12, ncell=12, reverse=True), molecule)
    assert np.allclose(reverse.jBar[::-1], forward.jBar, rtol=1e-12)
    if forward.lambda_operator is not None:
        assert np.allclose(reverse.lambda_operator[::-1, ::-1], forward.lambda_operator,
                           rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_empty_cells_are_transparent(solver_cls):
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=1e12, ncell=12)
    coma.props[IDEN, 5] = 0.0
    coma.population[5] = 0.0
    coma.frac[5] = 0.0
    field = solver_cls().solve(coma, molecule)
    assert np.all(np.isfinite(field.jBar)) and np.all(field.jBar > 0.0)


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_inverted_cells_are_flagged_and_do_not_amplify(solver_cls):
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=1e12, ncell=12)
    coma.population[4] = [0.1 * coma.total_density[4], 0.9 * coma.total_density[4]]
    field = solver_cls().solve(coma, molecule)
    assert field.inverted[4, 0] and field.inverted.sum() == 1
    assert np.all(np.isfinite(field.jBar)) and np.all(field.jBar >= 0.0)


def test_zero_background_leaves_only_the_gas_emission():
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=1e12, ncell=10)
    local = LocalEscapeProbabilitySolver(background_temperature=0.0).solve(coma, molecule)
    coupled = SphericalCoupledEscapeProbabilitySolver(background_temperature=0.0).solve(coma, molecule)
    S = source_function(coma, molecule, molecule.transitions[0])
    assert np.allclose(local.jBar[:, 0], local.lambda_star[:, 0] * S, rtol=1e-12)
    assert coupled.escape_probability is None
    assert np.all(coupled.jBar > 0.0)


@pytest.mark.parametrize("kwargs", [dict(n_mu=0), dict(background_temperature=-1.0)])
def test_invalid_settings_are_rejected(kwargs):
    for solver_cls in SOLVERS:
        with pytest.raises(ValidationError):
            solver_cls(**kwargs)
