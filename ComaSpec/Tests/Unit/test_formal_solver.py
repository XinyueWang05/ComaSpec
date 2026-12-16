"""Tests for the observer rays, the shared transfer kernel and `SphericalFormalSolver`."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import BackgroundGas, Coma, Molecule, Nucleus, make_coma
from ComaSpec.Instruments import ALMAInstrument, GaussianBeam, SpectralWindow
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.TemperatureProfile import TemperatureProfile
from ComaSpec.Profiles.VelocityProfile import VelocityProfile
from ComaSpec.RTSolvers import FormalRTSolver, SphericalFormalSolver
from ComaSpec.RTSolvers.RTSolver import line_state, planck
from ComaSpec.RTSolvers.ShellRays import ShellRayTracer, SortedGrid
from ComaSpec.Spectroscopy import EnergyLevel, Lamda, MolecularLine
from ComaSpec.Utils.Constants import c, h, k_B
from ComaSpec.Utils.Units import AU
from ComaSpec.Utils.Validation import ValidationError

NU_HDO = 241.561550e9
V = 423.5
DELTA = 2.24 * AU


def coma_for(molecule, *, q=1.5e27, ncell=120, r_nucleus=2.0e3, r_outer=1.0e9, T=70.4,
             v=V, beta=0.0, nucleus=None, background=True):
    return make_coma(ncell=ncell, r_nucleus=r_nucleus, r_outer=r_outer, heliocentric_distance=1.37,
                     nlevel=molecule.nlevel, molecule=molecule, production_rate=q,
                     velocity_profile=VelocityProfile(v_terminal=v, scale=1e-3),
                     temperature_profile=TemperatureProfile(t0=T, a=0.0, b=1.0),
                     density_profile=DensityProfile(beta=beta), nucleus=nucleus,
                     background=BackgroundGas(production_rate=1.6e29) if background else None,
                     initializer=LTEInitializer())


def alma(nu0=NU_HDO, half_width=3.0e6, beam=5.26):
    window = SpectralWindow(frequency=np.arange(nu0 - half_width, nu0 + half_width, 244140.625),
                            nu_ref=nu0, channel_average=2, name="w")
    return ALMAInstrument(distance=DELTA, beam=GaussianBeam.from_arcsec(beam),
                          spectral_windows=window, flux_recovery=1.0)


def hdo():
    return Lamda.read_molecule("hdo.dat")


# --- observer rays -------------------------------------------------------------------

def test_observer_rays_chords_and_nucleus():
    coma = coma_for(hdo(), ncell=40, r_nucleus=5.0e3, r_outer=1.0e7)
    grid = SortedGrid(coma, coma.inner_to_outer_indices())
    b = np.array([0.0, 2.0e3, 5.0e4, 9.0e6])
    rays = ShellRayTracer.observer_rays(grid, b)
    R, R_N = 1.0e7, 5.0e3
    expected = np.where(b < R_N, np.sqrt(R**2 - b**2) - np.sqrt(np.maximum(R_N**2 - b**2, 0)),
                        2 * np.sqrt(R**2 - b**2))
    assert np.allclose(rays["s_end"], expected) and list(rays["hits"]) == [True, True, False, False]
    # the profile path integrates to the chord length over velocity
    sigma = np.full(coma.ncell, 200.0)
    y = np.linspace(-3000.0, 3000.0, 6001)
    D, _ = ShellRayTracer(n_sub=3).profile_path(grid, sigma, rays, np.broadcast_to(y, (4, y.size)))
    assert np.allclose(D.sum(axis=(1, 2)) * (y[1] - y[0]), expected, rtol=1e-6)
    with pytest.raises(ValidationError):
        ShellRayTracer.observer_rays(grid, np.array([R]))


def test_gas_near_the_observer_approaches_it():
    coma = coma_for(hdo(), ncell=40, r_outer=1.0e7)
    grid = SortedGrid(coma, coma.inner_to_outer_indices())
    rays = ShellRayTracer.observer_rays(grid, np.array([1.0e4]))
    y = np.array([[+V, -V]])                      # blue-shifted, red-shifted
    D, _ = ShellRayTracer(n_sub=3).profile_path(grid, np.full(coma.ncell, 50.0), rays, y)
    near, far = D[0, :5], D[0, -5:]               # first pieces: observer side
    assert near[:, 0].sum() > 0 and near[:, 1].sum() == pytest.approx(0, abs=1e-30)
    assert far[:, 1].sum() > 0 and far[:, 0].sum() == pytest.approx(0, abs=1e-30)


# --- transfer kernel -----------------------------------------------------------------

def test_transfer_matches_a_uniform_slab():
    dtau = np.full((1, 50, 1), 0.06)              # tau = 3 in 50 pieces
    S, I_end = 2.0, 0.5
    I, _, transmitted = ShellRayTracer.transfer(dtau, S * dtau, I_end)
    assert np.isclose(I[0, 0], I_end * np.exp(-3.0) + S * (1 - np.exp(-3.0)), rtol=1e-12)
    assert np.isclose(transmitted[0, 0], np.exp(-3.0))


def test_static_uniform_sphere_through_the_centre():
    molecule = hdo()
    coma = coma_for(molecule, ncell=30, r_nucleus=1.0, r_outer=1.0e5, v=1e-3, q=1.0)
    coma.population[:] = coma.frac * 1.0e15       # uniform density, LTE fractions
    line = next(l for l in molecule.transitions if abs(l.nu_ul - NU_HDO) < 1e6)
    solver = SphericalFormalSolver(background_temperature=2.725)
    b = np.array([10.0])
    nu = np.array([line.nu_ul])
    I, I_end = solver.intensity(coma, molecule, [line], b, nu)
    state = line_state(coma, molecule, line, background_temperature=2.725)
    phi0 = 1.0 / (np.sqrt(2 * np.pi) * state.sigma_v[0])
    L = 2 * np.sqrt(1.0e5**2 - 10.0**2)          # b = 10 m misses the 1 m nucleus
    tau = state.K[0] * phi0 * L
    S = state.E[0] / state.K[0]
    assert 0.1 < tau < 50
    assert np.isclose(I[0, 0], I_end[0, 0] * np.exp(-tau) + S * (1 - np.exp(-tau)), rtol=1e-6)
    # LTE: S = B_nu(T)
    assert np.isclose(S, planck(line.nu_ul, 70.4), rtol=1e-9)


# --- formal solver --------------------------------------------------------------------

def test_no_populations_no_line():
    molecule = hdo()
    coma = coma_for(molecule, ncell=40)
    coma.population[:] = 0.0
    spectrum = SphericalFormalSolver().solve(coma, molecule, alma())
    assert np.array_equal(spectrum.flux_density, np.zeros_like(spectrum.flux_density))


def test_optically_thin_column_of_a_constant_velocity_coma():
    molecule = hdo()
    coma = coma_for(molecule, ncell=240)
    solver = SphericalFormalSolver(background_temperature=0.0)
    instrument = alma()
    spectrum = solver.solve(coma, molecule, instrument)
    sol = spectrum.metadata["formal_solution"]
    line = next(l for l in molecule.transitions if abs(l.nu_ul - NU_HDO) < 1e6)
    x = coma.frac[0]                                   # LTE, isothermal: same in every cell
    b = sol.impact_parameter
    L = np.sqrt(1.0e9**2 - b**2)
    N = 1.5e27 / (4 * np.pi * V) * (2 / b) * np.arctan(L / b)        # column density
    expected = h * line.nu_ul / (4 * np.pi) * line.A_ul * x[line.level_upper] * N
    dnu = sol.frequency[1] - sol.frequency[0]
    got = sol.line_intensity.sum(axis=1) * dnu
    outer = b > 2.0e5                                  # where the line is thin
    assert np.allclose(got[outer], expected[outer], rtol=5e-3)
    # flat-topped emission within the outflow velocity, nothing beyond it
    v = spectrum.velocity
    assert np.all(spectrum.flux_density[np.abs(v) > V + 1500] < 1e-6 * spectrum.flux_density.max())
    assert np.isclose((spectrum.flux_density * v).sum() / spectrum.flux_density.sum(), 0, atol=15)


def test_velocity_offset_shifts_the_line_red():
    molecule = hdo()
    coma = coma_for(molecule, ncell=60)
    spectrum = SphericalFormalSolver(velocity_offset=300.0).solve(coma, molecule, alma())
    S, v = spectrum.flux_density, spectrum.velocity
    assert np.isclose((S * v).sum() / S.sum(), 300.0, atol=15)


def test_absorption_against_a_bright_nucleus():
    molecule = hdo()
    nucleus = Nucleus(radius=2.0e3, brightness_temperature=300.0, emissivity=1.0)
    coma = coma_for(molecule, ncell=60, q=1.5e30, T=20.0, nucleus=nucleus)   # cold, thick inner coma
    sol = SphericalFormalSolver().solve(coma, molecule, alma()).metadata["formal_solution"]
    hits = sol.impact_parameter < 2.0e3
    centre = np.argmin(np.abs(sol.frequency - NU_HDO * (1 + V / c)))       # near-side gas
    assert np.all(sol.boundary[hits, centre] > sol.boundary[~hits, centre].max())
    assert np.all(sol.line_intensity[hits, centre] < 0)


def coincident_line_molecule():
    levels = [EnergyLevel(index=k, label=f"L{k}", energy=k * 1.0e-22, degeneracy=3.0) for k in range(3)]
    nu = NU_HDO
    def line(u, l, label):
        return MolecularLine(species="X", label=label, nu_ul=nu, A_ul=1.0e-5, level_lower=l,
                             level_upper=u, g_lower=3.0, g_upper=3.0,
                             E_lower=levels[l].energy, E_upper=levels[l].energy + h * nu)
    return Molecule(name="X", levels=levels, transitions=[line(1, 0, "a"), line(2, 0, "b")],
                    mass=19 * 1.6605e-27, reduced_mass=9.2 * 1.6605e-27)


@pytest.mark.parametrize("q, thin", [(1.0e24, True), (1.0e31, False)])
def test_coincident_lines_add_when_thin_and_saturate_when_thick(q, thin):
    molecule = coincident_line_molecule()
    coma = coma_for(molecule, q=q, ncell=40, background=False)
    a, b = molecule.transitions
    solver = SphericalFormalSolver(background_temperature=0.0)
    f = lambda lines: solver.solve(coma, molecule, alma(), lines=lines).flux_density
    both, separate = f([a, b]), f([a]) + f([b])
    if thin:
        assert np.allclose(both, separate, rtol=1e-3, atol=1e-6 * separate.max())
    else:
        assert both.max() < 0.95 * separate.max()


def test_reversed_storage_order_gives_the_same_spectrum():
    molecule = hdo()
    coma = coma_for(molecule, ncell=50)
    rev = Coma(xcell=coma.xcell[::-1], xbound=coma.xbound[::-1], props=coma.props[:, ::-1],
               nlevel=coma.nlevel, frac=coma.frac[::-1], population=coma.population[::-1],
               heliocentric_distance=coma.heliocentric_distance,
               collider_density=coma.collider_density[:, ::-1], collider_names=coma.collider_names)
    solver = SphericalFormalSolver()
    assert np.allclose(solver.solve(rev, molecule, alma()).flux_density,
                       solver.solve(coma, molecule, alma()).flux_density, rtol=1e-12, atol=0)


def test_line_selection_and_template_contract():
    molecule = hdo()
    coma = coma_for(molecule, ncell=30)
    lines = SphericalFormalSolver().select_lines(coma, molecule, alma().model_frequencies())
    assert [abs(l.nu_ul - NU_HDO) < 1e6 for l in lines] == [True]
    with pytest.raises(ValidationError, match="no line"):
        SphericalFormalSolver().solve(coma, molecule, alma(nu0=300.0e9))
    with pytest.raises(TypeError):
        FormalRTSolver()                                  # abstract: intensity()
    spectrum = SphericalFormalSolver().solve(coma, molecule, alma())
    assert spectrum.metadata["lines"] == ("hdo:2_1_1-2_1_2",)
    assert spectrum.metadata["formal_solution"].nray == 68
