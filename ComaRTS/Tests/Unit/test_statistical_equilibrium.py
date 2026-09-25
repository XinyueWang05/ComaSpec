"""Unit tests for `StatisticalEquilibriumSolver`.

Pinned here: the batched matrix solve agrees with the two-level closed form,
collision-dominated cells recover the Boltzmann distribution (two and three
levels), the returned field is normalized, non-negative, and a new array (the
coma is not touched), and the failure modes name what went wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from ComaRTS.Core.Coma import Coma
from ComaRTS.Core.Molecule import Molecule
from ComaRTS.Populations.StatisticalEquilibriumSolver import StatisticalEquilibriumSolver
from ComaRTS.Rates.PhotochemicalRates import PhotochemicalRates
from ComaRTS.Rates.RadiativeAbsorption import RadiativeAbsorption
from ComaRTS.Rates.SolarPumping import SolarPumping
from ComaRTS.Rates.SpontaneousEmission import SpontaneousEmission
from ComaRTS.Rates.StimulatedEmission import StimulatedEmission
from ComaRTS.Rates.WaterElectronCollision import WaterElectronCollision
from ComaRTS.Rates.WaterWaterCollision import WaterWaterCollision
from ComaRTS.Results.MeanRadiationField import MeanRadiationField
from ComaRTS.Spectroscopy.MolecularData import Water
from ComaRTS.Spectroscopy.MolecularLine import MolecularLine
from ComaRTS.Utils.Constants import c, h, k_B
from ComaRTS.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL
from ComaRTS.Utils.Validation import ValidationError


def full_model():
    return [
        SpontaneousEmission(),
        StimulatedEmission(),
        RadiativeAbsorption(),
        WaterWaterCollision(),
        WaterElectronCollision(),
        SolarPumping(),
    ]


def make_coma(n_tot=None, t_gas=None, nlevel=2, r_h=2.5):
    """A coma spanning collision- to radiation-dominated densities."""

    n_tot = np.geomspace(1.0e20, 1.0e8, 7) if n_tot is None else np.atleast_1d(n_tot)
    ncell = n_tot.size
    props = np.zeros((5, ncell), dtype=np.float64)
    props[ITEMP] = np.linspace(80.0, 20.0, ncell) if t_gas is None else t_gas
    props[IDEN] = n_tot
    props[IVEL] = 700.0
    props[IELE] = 1.0e-4 * n_tot
    props[ITEL] = 5.0e3
    xbound = np.geomspace(1.0e3, 1.0e8, ncell + 1)
    xcell = np.sqrt(xbound[:-1] * xbound[1:])
    return Coma(xcell=xcell, xbound=xbound, props=props, nlevel=nlevel,
                heliocentric_distance=r_h)


def planck_field(coma, molecule, temperature=2.725):
    nu = np.array([line.nu_ul for line in molecule.transitions])
    jbar = (2.0 * h * nu**3 / c**2) / np.expm1(h * nu / (k_B * temperature))
    return MeanRadiationField(np.broadcast_to(jbar, (coma.ncell, nu.size)).copy())


def three_level_molecule():
    nu_01, nu_12 = 500.0e9, 800.0e9
    lines = [
        MolecularLine(
            species="X", label="1-0", nu_ul=nu_01, A_ul=1.0e-3,
            level_lower=0, level_upper=1, g_lower=1.0, g_upper=3.0,
            E_lower=0.0, E_upper=h * nu_01,
            sigma_ul=1.0e-18, pump_lu_1au=2.0e-5, pump_ul_1au=1.0e-5,
        ),
        MolecularLine(
            species="X", label="2-1", nu_ul=nu_12, A_ul=5.0e-3,
            level_lower=1, level_upper=2, g_lower=3.0, g_upper=5.0,
            E_lower=h * nu_01, E_upper=h * (nu_01 + nu_12),
            sigma_ul=4.0e-19, pump_lu_1au=3.0e-5, pump_ul_1au=7.0e-6,
        ),
    ]
    return Molecule(
        name="X", transitions=lines,
        energies=[0.0, h * nu_01, h * (nu_01 + nu_12)],
        degeneracies=[1.0, 3.0, 5.0],
        mass=3.0e-26, reduced_mass=1.5e-26,
    )


def boltzmann_fractions(molecule, temperature):
    weights = molecule.degeneracies[None, :] * np.exp(
        -molecule.energies[None, :] / (k_B * np.asarray(temperature)[:, None]))
    return weights / weights.sum(axis=1, keepdims=True)


# --- two-level reference ----------------------------------------------------


def test_matrix_solve_matches_the_two_level_closed_form():
    coma, molecule = make_coma(), Water()
    field = planck_field(coma, molecule)
    solver = StatisticalEquilibriumSolver(full_model())

    matrix = solver.solve(coma, molecule, field)
    closed = solver.solve_two_level(coma, molecule, field)
    assert np.allclose(matrix, closed, rtol=1e-10, atol=0.0)


def test_closed_form_reads_the_same_pair_rates_as_the_matrix():
    coma, molecule = make_coma(), Water()
    field = planck_field(coma, molecule)
    solver = StatisticalEquilibriumSolver(full_model())
    line = molecule.transitions[0]
    P = solver.build(coma, molecule, field).pair_rates
    P_lu = P[:, line.level_lower, line.level_upper]
    P_ul = P[:, line.level_upper, line.level_lower]

    closed = solver.solve_two_level(coma, molecule, field)
    expected = coma.total_density * P_lu / (P_lu + P_ul)
    assert np.allclose(closed[:, line.level_upper], expected, rtol=1e-14)


def test_two_level_path_refuses_other_molecules_and_photochemistry():
    coma3 = make_coma(nlevel=3)
    molecule3 = three_level_molecule()
    solver = StatisticalEquilibriumSolver(full_model())
    with pytest.raises(ValidationError, match="two-level"):
        solver.solve_two_level(coma3, molecule3, planck_field(coma3, molecule3))

    coma, molecule = make_coma(), Water()
    molecule.photochemical_destruction = [1.0e-6, 1.0e-6]
    chemical = StatisticalEquilibriumSolver(full_model() + [PhotochemicalRates()])
    with pytest.raises(ValidationError, match="photochemistry"):
        chemical.solve_two_level(coma, molecule, planck_field(coma, molecule))


# --- physical limits --------------------------------------------------------


@pytest.mark.parametrize("molecule_factory, nlevel", [(Water, 2), (three_level_molecule, 3)])
def test_collision_dominated_cells_recover_lte(molecule_factory, nlevel):
    t_gas = np.array([30.0, 60.0, 120.0])
    coma = make_coma(n_tot=np.full(3, 1.0e22), t_gas=t_gas, nlevel=nlevel)
    coma.props[ITEL] = t_gas    # every collider thermal at T_gas: one temperature to recover
    molecule = molecule_factory()
    solver = StatisticalEquilibriumSolver(full_model())

    populations = solver.solve(coma, molecule, planck_field(coma, molecule))
    fractions = populations / coma.total_density[:, None]
    assert np.allclose(fractions, boltzmann_fractions(molecule, t_gas), rtol=1e-4)


def test_radiation_only_model_thermalizes_to_the_background():
    coma, molecule = make_coma(nlevel=3), three_level_molecule()
    T_rad = 15.0
    solver = StatisticalEquilibriumSolver(
        [SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption()])

    populations = solver.solve(coma, molecule, planck_field(coma, molecule, T_rad))
    fractions = populations / coma.total_density[:, None]
    expected = boltzmann_fractions(molecule, np.full(coma.ncell, T_rad))
    assert np.allclose(fractions, expected, rtol=1e-10)


def test_low_density_line_is_subthermal():
    coma, molecule = make_coma(), Water()
    line = molecule.transitions[0]
    populations = StatisticalEquilibriumSolver(
        [SpontaneousEmission(), WaterWaterCollision()]
    ).solve(coma, molecule, planck_field(coma, molecule))

    ratio = populations[:, line.level_upper] / populations[:, line.level_lower]
    lte = boltzmann_fractions(molecule, coma.gas_temperature)
    lte_ratio = lte[:, line.level_upper] / lte[:, line.level_lower]
    assert ratio[0] == pytest.approx(lte_ratio[0], rel=1e-3)   # dense cell: thermal
    assert ratio[-1] < 1e-3 * lte_ratio[-1]                    # tenuous cell: sub-thermal


# --- invariants of the returned field ---------------------------------------


@pytest.mark.parametrize("molecule_factory, nlevel", [(Water, 2), (three_level_molecule, 3)])
def test_populations_are_normalized_non_negative_and_well_formed(molecule_factory, nlevel):
    coma, molecule = make_coma(nlevel=nlevel), molecule_factory()
    populations = StatisticalEquilibriumSolver(full_model()).solve(
        coma, molecule, planck_field(coma, molecule))

    assert populations.shape == (coma.ncell, molecule.nlevel)
    assert populations.dtype == np.float64 and populations.flags.c_contiguous
    assert np.all(np.isfinite(populations)) and np.all(populations >= 0.0)
    assert np.allclose(populations.sum(axis=1), coma.total_density, rtol=1e-12)


def test_solve_returns_a_new_field_and_leaves_the_coma_untouched():
    coma, molecule = make_coma(), Water()
    coma.frac[:] = [1.0, 0.0]
    coma.fraction_to_population()
    before_pop, before_frac = coma.population.copy(), coma.frac.copy()

    populations = StatisticalEquilibriumSolver(full_model()).solve(
        coma, molecule, planck_field(coma, molecule))
    assert not np.shares_memory(populations, coma.population)
    assert np.array_equal(coma.population, before_pop)
    assert np.array_equal(coma.frac, before_frac)


def test_zero_density_cells_solve_to_zero():
    coma, molecule = make_coma(n_tot=np.array([1.0e14, 0.0, 1.0e10])), Water()
    field = planck_field(coma, molecule)
    solver = StatisticalEquilibriumSolver(full_model())
    for populations in (solver.solve(coma, molecule, field),
                        solver.solve_two_level(coma, molecule, field)):
        assert np.all(populations[1] == 0.0)
        assert np.allclose(populations.sum(axis=1), coma.total_density)


def test_any_normalization_row_gives_the_same_populations():
    coma, molecule = make_coma(nlevel=3), three_level_molecule()
    field = planck_field(coma, molecule)
    results = [
        StatisticalEquilibriumSolver(full_model(), normalization_level=row).solve(
            coma, molecule, field)
        for row in range(molecule.nlevel)
    ]
    for other in results[1:]:
        assert np.allclose(other, results[0], rtol=1e-9)


def test_photochemistry_is_folded_into_the_solve():
    coma, molecule = make_coma(n_tot=np.full(2, 1.0e10)), Water()
    molecule.photochemical_destruction = [1.0e-3, 1.0e-3]
    molecule.photochemical_production = [0.0, 1.0e5]
    field = planck_field(coma, molecule)
    plain = StatisticalEquilibriumSolver(full_model()).solve(coma, molecule, field)
    chemical = StatisticalEquilibriumSolver(
        full_model() + [PhotochemicalRates()], normalization_level=0
    ).solve(coma, molecule, field)
    # A source feeding the upper level raises its share; n_tot is still imposed.
    assert chemical[0, 1] > plain[0, 1]
    assert np.allclose(chemical.sum(axis=1), coma.total_density)


# --- failure modes ----------------------------------------------------------


def test_disconnected_level_is_reported_as_singular():
    coma, molecule = make_coma(nlevel=3), three_level_molecule()
    # Collisions only reach 0 <-> 1 and 1 <-> 2 through the two lines; with an
    # empty list nothing connects anything.
    with pytest.raises(ValidationError, match="singular.*model: empty"):
        StatisticalEquilibriumSolver([]).solve(coma, molecule, planck_field(coma, molecule))
    with pytest.raises(ValidationError, match="no rate between its levels"):
        StatisticalEquilibriumSolver([]).solve_two_level(
            make_coma(), Water(), planck_field(make_coma(), Water()))


def test_level_count_mismatch_is_rejected():
    coma = make_coma(nlevel=3)
    with pytest.raises(ValidationError, match="nlevel"):
        StatisticalEquilibriumSolver(full_model()).solve(
            coma, Water(), MeanRadiationField(np.zeros((coma.ncell, 1))))


def test_invalid_negative_tolerance_is_rejected():
    with pytest.raises(ValidationError):
        StatisticalEquilibriumSolver(full_model(), negative_tolerance=-1.0)
