# PSG rotational excitation files

Rotational excitation data from the NASA-GSFC Planetary Spectrum Generator (PSG) fluorescence
database, <https://psg.gsfc.nasa.gov/helpatm.php> ("GSFC Fluorescence Database"), downloaded
unmodified on 2026-10-14 from `https://psg.gsfc.nasa.gov/data/linelists/gsfc/rot/<file>`
(files dated 2025-05-09, "Last updated May 2025").

Salazar Manzano et al. (2026, *Nat. Astron.*) take their solar pumping rates from PSG; these files
carry those rates for the three molecules of that study.

**Bundled:** `hdo.txt` and `h2o.txt`. **Not bundled:** `ch3oh.txt` (18 MB, mostly H2 collision rates
that a water-dominated coma does not use). The PSG reader downloads it on first use from the URL
above into a user cache (`$COMASPEC_DATA_DIR/psg/`, default `~/.cache/comaspec/psg/`) and checks it
against the full sha256 below; `.gitignore` here keeps a local copy out of the repository.

| file | sha256 (first 16) | levels | radiative lines | pumping entries | H2 collision rows | photodissociation lifetime at 1 AU |
|---|---|---:|---:|---:|---:|---:|
| `hdo.txt` | `bf5511aad93cf26a` | 90 | 637 | 7 204 | 435 | 77 000 s |
| `h2o.txt` | `a801337f923e91c4` | 63 (ortho + para) | 187 | 1 838 | 961 | 77 000 s |
| `ch3oh.txt` (downloaded on first use) | `85da4987e71affcb` | 1 339 (A + E) | 5 358 | 20 548 | 64 918 | 80 000 s |

Full sha256 checksums (the reader verifies downloads against these):

```
bf5511aad93cf26af9a2b41994d2a9624a0f0a2a0dc1dda94c565570e4df8a89  hdo.txt
a801337f923e91c4ec7166d67a6557a291c0ef87fc1a5b00732b31310aa3e9c5  h2o.txt
85da4987e71affcbec3ed1f958be5a111e724f82cb163f4d864345658a48140a  ch3oh.txt
```

## Format

`#` lines are comments; each section starts with a header line:

* `# ID Energy[cm-1] Weight Symmetry[0:Para,1:Ortho]  Quanta` / `# Levels: N` — level index (1-based),
  energy [cm⁻¹], statistical weight including nuclear spin, a symmetry flag and quantum numbers.
  The flag separates ortho/para H2O and A/E CH3OH (0 = A, 1 = E); HDO has no quantum-number column.
  CH3OH quanta read `J K A+|A-|E1|E2`.
* `# Einstein coefficient of spontaneous emission: IDup IDlow Aul[s-1] Frequency[cm-1]`.
* `# Pumping rate at 1AU: IDup IDlow Gul[s-1]` — effective solar pumping rates between ground-state
  levels at 1 AU. **Despite the header, an entry `i j G` is the rate from level `i` to level `j`**:
  every table starts with entries from the ground level 1, which can only be pumped upward, both
  directions of a pair are listed separately, and the o-H2O 1_01 → 1_10 entry (2.03×10⁻⁵ s⁻¹)
  exceeds 1_10 → 1_01 (1.88×10⁻⁵ s⁻¹), as do the corresponding built-in ComaSpec coefficients
  (1.65×10⁻⁵ and 1.42×10⁻⁵ s⁻¹). The HCN table agrees with SUBLIME's `g_hcn_1au.dat` under the same
  reading (1 → 3: 2.71×10⁻⁴ vs 2.70×10⁻⁴ s⁻¹). About 80 % of the entries connect level pairs that no
  rotational line connects; none connects the two symmetry species.
* `# Collisional rates with H2 considering OPR at Tkin: IDup IDlow Cul[cm3/s]` — H2 rates as in LAMDA
  (not used for a water-dominated coma).

PSG computed the pumping rates from a multi-cascade analysis over the infrared bands with a realistic
solar spectrum at 1 AU and a heliocentric velocity of +10 km/s.

## Relation to the bundled LAMDA files (`../lamda/`)

* **Energies.** Every LAMDA HDO and A/E-CH3OH level has a PSG counterpart within 10⁻³ cm⁻¹; the PSG
  H2O levels (63) are a subset of the LAMDA `@daniel` levels (45 + 45) and include both levels of the
  183.310 GHz line. Near-degenerate CH3OH A+/A− pairs (Δ ≈ 2×10⁻⁴ cm⁻¹) must be matched by quantum
  numbers: LAMDA `J_K` with K < 0 is PSG `J |K| A-` (A) or `J |K| E2` (E), K ≥ 0 is `A+` or `E1`.
* **Weights.** PSG weights include nuclear spin: ×6 for HDO and ×4 for CH3OH relative to LAMDA; the
  H2O weights agree. A constant factor per species leaves level ratios unchanged.
* **Level sets.** PSG has more HDO (90 vs 30) and CH3OH (1 339 vs 512) levels than LAMDA. Restricting
  the PSG pumping to the LAMDA levels drops the part that lands above them. Weighted by LTE
  populations at 70 K, that is 3.6 % (HDO) and 0.9 % (A- and E-CH3OH) of the pumping out of the
  LAMDA levels; averaged over the levels without weights it is ~7 % for CH3OH, up to ~50 % for
  the highest LAMDA levels. The PSG H2O levels all lie within LAMDA's, so nothing is dropped.

## Reading the files

`ComaSpec.Spectroscopy.Psg` (`Psg.parse`, `Psg.read_pumping`, `Psg.read_molecule`) reads these
files; `Psg.read_pumping` returns a `SolarPumpingMatrix` whose levels carry their spin isomer
(`ortho`/`para`, `A`/`E`), so one matrix maps onto either LAMDA species:

    pump = Psg.read_pumping("h2o.txt")
    p_h2o = Lamda.read_molecule("ph2o@daniel.dat", solar_pumping=pump)   # para levels, by energy

CH3OH levels are labelled like LAMDA (`J K A-|E2` -> `J_-K`, `J K A+|E1` -> `J_K`) and matched
by label; H2O and HDO levels (no quanta) are labelled `psg:<ID>` and matched by energy. Two
degenerate HDO "lines" with zero frequency (A < 1e-19 s⁻¹) are skipped when a molecule is built.

Cite Villanueva, G. L., et al. 2011, Icarus, 216, 227 (as the database page asks), Villanueva, G. L.,
Smith, M. D., Protopapa, S., Faggi, S., & Mandell, A. M. 2018, JQSRT, 217, 86 (PSG), and the sources
the files name (LAMDA, ExoMol, CDMS, JPL, HITRAN2020).
