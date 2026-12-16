# LAMDA data files

Molecular data files from the Leiden Atomic and Molecular Database (LAMDA),
<https://home.strw.leidenuniv.nl/~moldata/>, downloaded unmodified on 2026-10-14.
Read them with `ComaSpec.Spectroscopy.Lamda` (`Lamda.parse`, `Lamda.read`,
`Lamda.read_molecule`); a bare file name resolves to this directory.

They are the molecules used by Salazar Manzano et al. (2026, *Nat. Astron.*,
3I/ATLAS water D/H), whose non-LTE model takes level and radiative data from LAMDA.

| file | molecule | levels | radiative lines | collision tables (LAMDA partner code) | spectroscopy / collisions |
|---|---|---:|---:|---|---|
| `hdo.dat` | HDO | 30 | 115 | p-H2 (2), o-H2 (3), 10 temperatures 5–300 K | JPL; Faure, Wiesenfeld et al. (2012) |
| `a-ch3oh.dat` | A-CH3OH, v = 0 | 256 | 1853 | H2 (1), 20 temperatures 10–200 K | CDMS; Rabli & Flower (2010) |
| `e-ch3oh.dat` | E-CH3OH, v = 0 | 256 | 2324 | H2 (1), 20 temperatures 10–200 K | CDMS; Rabli & Flower (2010) |
| `ph2o@daniel.dat` | para-H2O | 45 | 158 | p-H2 (2), o-H2 (3), 16 temperatures | JPL / H. Müller; Daniel et al. (2011), Dubernet et al. (2009) |
| `oh2o@daniel.dat` | ortho-H2O | 45 | 158 | p-H2 (2), o-H2 (3), 16 temperatures | JPL / H. Müller; Daniel et al. (2011), Dubernet et al. (2009) |

Lines of interest for 3I/ATLAS: HDO `2_1_1-2_1_2` (241.561550 GHz), para-H2O
`3_1_3-2_2_0` (183.310087 GHz), A/E-CH3OH `5_K-4_K` (241.7–241.9 GHz) and
`4_K-3_K` (193.4–193.5 GHz).

Notes for use in a coma:

* **Energy zero.** Ortho-H2O energies are measured from the para-H2O ground
  state (1_01 at 23.79 cm⁻¹) and E-CH3OH from the A-CH3OH ground state (7.9 K),
  as in the files. Level ratios within one molecule do not depend on it.
* **Collision partners.** All tables are for H2 (or electrons in other LAMDA
  files). Water, the dominant collider in a coma, is not in LAMDA, so
  `read_molecule` attaches no collision table unless asked. The CH3OH files use
  partner code 1 (H2) although the description says para-H2.
* **Frequencies vs. energies.** `nu_ul` comes from the line list; level
  energies are rounded in the files, so `h nu_ul` and `E_upper − E_lower`
  differ by up to 1.7 % for the lowest-frequency CH3OH lines (1–2.5 GHz) and
  by < 0.1 % elsewhere.

When using these data, cite LAMDA — Schöier, F. L., van der Tak, F. F. S.,
van Dishoeck, E. F., & Black, J. H. 2005, A&A, 432, 369; van der Tak, F. F. S.,
Lique, F., Faure, A., Black, J. H., & van Dishoeck, E. F. 2020, Atoms, 8, 15 —
and the original sources listed above.
