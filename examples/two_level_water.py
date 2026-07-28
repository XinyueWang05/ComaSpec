"""Two-level ortho-H2O 557 GHz — the vertical slice ComaRTS implements today.

Pipeline exercised here:

    make_coma (Profiles + ComaFactory)  +  Water  +  mechanisms
        ->  RateMatrixBuilder  ->  populations  ->  T_ex

The mechanism *list* is the model definition: comment a line out to switch that
physical process off. The full non-LTE loop (RT solver <-> SE) and the formal
solver / spectrum are the next task groups; their target API is sketched at the
bottom of this file.

Run:  python examples/two_level_water.py
"""

from __future__ import annotations

import numpy as np

from ComaRTS.Core.ComaFactory import make_coma
from ComaRTS.Populations.PopulationInitializer import LTEInitializer
from ComaRTS.Results.MeanRadiationField import MeanRadiationField
from ComaRTS.Spectroscopy.MolecularData import Water
from ComaRTS.Utils.Constants import h, k_B
from ComaRTS.Utils.Indices import IDEN, ITEMP
from ComaRTS.Rates.RadiativeAbsorption import RadiativeAbsorption
from ComaRTS.Rates.RateMatrixBuilder import RateMatrixBuilder
from ComaRTS.Rates.SolarPumping import SolarPumping
from ComaRTS.Rates.SpontaneousEmission import SpontaneousEmission
from ComaRTS.Rates.StimulatedEmission import StimulatedEmission
from ComaRTS.Rates.WaterElectronCollision import WaterElectronCollision
from ComaRTS.Rates.WaterWaterCollision import WaterWaterCollision


def main():
    molecule = Water()

    # Build the coma from the profile model (velocity / temperature / density /
    # electrons), start populations at LTE.
    coma = make_coma(
        ncell=6,
        r_nucleus=1.0e3,
        r_outer=1.0e6,
        production_rate=1.0e28,
        heliocentric_distance=1.5,
        nlevel=molecule.nlevel,
        molecule=molecule,
        initializer=LTEInitializer(),
    )

    # The model IS this list — comment a line to disable that physical process.
    mechanisms = [
        SpontaneousEmission(),
        StimulatedEmission(),
        RadiativeAbsorption(),
        WaterWaterCollision(),
        WaterElectronCollision(),
        SolarPumping(),
    ]

    # Given radiation field jBar (the RT solver will produce this later; here a
    # small background so the absorption / stimulated terms are active).
    jbar = np.full((coma.ncell, molecule.ntransition), 1.0e-18)
    radiation_field = MeanRadiationField(jbar)

    # Assemble M n = rhs per cell and solve statistical equilibrium.
    builder = RateMatrixBuilder(mechanisms)
    M, rhs = builder.build(coma=coma, molecule=molecule, radiation_field=radiation_field)
    coma.population[:] = np.linalg.solve(M, rhs)
    coma.population_to_fraction()

    # Excitation temperature per cell: n_upper/n_lower = (g_upper/g_lower) exp(-h nu / k T_ex).
    line = molecule.transitions[0]
    lo, up = line.level_lower, line.level_upper
    n_lower, n_upper = coma.population[:, lo], coma.population[:, up]
    T_ex = (h * line.nu_ul / k_B) / np.log((n_lower * line.g_upper) / (n_upper * line.g_lower))

    print(f"line: {line.name}   nu_ul = {line.nu_ul / 1e9:.3f} GHz   A_ul = {line.A_ul:.3e} s^-1")
    print("mechanisms:", ", ".join(type(m).__name__ for m in mechanisms))
    print()
    print(f"{'r [m]':>10} {'T_gas[K]':>9} {'n_tot[m^-3]':>13} {'x_l':>7} {'x_u':>7} {'T_ex[K]':>8}")
    for i in range(coma.ncell):
        print(f"{coma.xcell[i]:10.2e} {coma.props[ITEMP, i]:9.1f} {coma.props[IDEN, i]:13.3e} "
              f"{coma.frac[i, lo]:7.4f} {coma.frac[i, up]:7.4f} {T_ex[i]:8.2f}")

    assert np.allclose(coma.population.sum(axis=1), coma.props[IDEN])
    print("\nok: populations sum to n_tot in every cell")


# ---------------------------------------------------------------------------
# Target end-to-end API (later task groups — not yet runnable):
#
#     coma     = make_coma(ncell=200, r_nucleus=1.7e3, r_outer=1.0e9,
#                          production_rate=1e28, heliocentric_distance=1.5,
#                          nlevel=molecule.nlevel)
#     molecule = Water()
#
#     solution = NonLTESolver(
#         rt_solver=SphericalCoupledEscapeProbabilitySolver(),
#         mechanisms=mechanisms,
#     ).solve(coma=coma, molecule=molecule)
#
#     spectrum = SphericalFormalSolver().solve(
#         coma=solution.coma, molecule=molecule,
#         line=molecule.get_transition("1_10-1_01"),
#         observer=miro, bins=np.linspace(-3000, 3000, 241),
#     )
#     print(spectrum.ta)          # antenna temperature T_A(v), shape (nbin,)
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    main()
