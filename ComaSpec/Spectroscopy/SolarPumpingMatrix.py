"""Effective solar-pumping rates between ground-state rotational levels.

Solar infrared photons excite a molecule from rotational level `i` into a
vibrational state, which cascades back within seconds to rotational level `j`.
Against the rotational time scales that is one effective transition `i -> j`,

    ``G_ij(r_h) = G_ij(1 AU) / r_h²``   [s^-1]

(Bockelée-Morvan & Crovisier 1989; Zakharov et al. 2007; the `g_*_1au.dat`
files of LIME/SUBLIME; the PSG fluorescence database). Absorption and emission
each change J by 0 or ±1, so `G` links levels no rotational line connects: it is
a full matrix over the levels, not a coefficient per line (design D16). It is
driven by the ~5800 K solar field, so ``G_ij`` and ``G_ji`` are independent and
never related by detailed balance.

A `SolarPumpingMatrix` is source-agnostic. The built-in Zakharov et al. (2007)
ortho-H2O table (`BuiltinPumping`), a PSG file or the per-line coefficients of a `MolecularLine` all produce one, over *their own*
levels; `on(molecule)` maps it onto a molecule's levels, by quantum-number label
or by energy, and records how much of the pumping the mapping keeps. Rates into
levels the molecule does not have are dropped, which is what any truncated level
set does; the `coverage` report says how much.
"""

from __future__ import annotations

import re

import numpy as np

from ..Utils.Constants import c, h, k_B
from ..Utils.Validation import ValidationError, as_float64_c
from .EnergyLevel import EnergyLevel

#: 1 cm^-1 in J.
CM_TO_J = h * c * 100.0
#: Default energy tolerance for matching levels by energy [J] (1e-3 cm^-1).
DEFAULT_ENERGY_TOL = 1.0e-3 * CM_TO_J
MATCH_MODES = ("auto", "label", "energy")


class SolarPumpingMatrix:
    """`G_1au[i, j]` = pumping rate `i -> j` at 1 AU [s^-1] over `levels`.

    Parameters
    ----------
    G_1au
        `(n, n)` non-negative rates with a zero diagonal.
    levels
        The `n` `EnergyLevel`s of the rows and columns, in order (their labels
        and energies are what `on` matches).
    symmetry
        Optional `(n,)` symmetry species (``"ortho"``/``"para"``, ``"A"``/``"E"``),
        used by `subset`.
    source
        Where the rates come from.
    """

    def __init__(self, *, G_1au, levels, symmetry=None, source="", metadata=None):
        self.G_1au = as_float64_c(G_1au, name="G_1au", ndim=2)
        n = self.G_1au.shape[0]
        if self.G_1au.shape != (n, n):
            raise ValidationError(f"G_1au must be square, got {self.G_1au.shape}")
        if np.any(self.G_1au < 0.0):
            raise ValidationError("G_1au must be non-negative")
        if np.any(np.diagonal(self.G_1au) != 0.0):
            raise ValidationError("G_1au must have a zero diagonal")
        self.levels = list(levels)
        if len(self.levels) != n or not all(isinstance(lv, EnergyLevel) for lv in self.levels):
            raise ValidationError(f"levels must be {n} EnergyLevel objects")
        self.symmetry = None if symmetry is None else tuple(symmetry)
        if self.symmetry is not None and len(self.symmetry) != n:
            raise ValidationError(f"symmetry must have {n} entries")
        self.source = str(source)
        self.metadata = {} if metadata is None else dict(metadata)

    # --- basic quantities ------------------------------------------------------
    @property
    def nlevel(self):
        return int(self.G_1au.shape[0])

    @property
    def labels(self):
        return tuple(level.label for level in self.levels)

    @property
    def energies(self):
        return np.array([level.energy for level in self.levels], dtype=np.float64)

    @property
    def row_sums(self):
        """Total pumping rate out of each level at 1 AU [s^-1]."""
        return self.G_1au.sum(axis=1)

    def at(self, heliocentric_distance):
        """`G_1au / r_h²` [s^-1] at `heliocentric_distance` [AU]."""

        r_h = float(heliocentric_distance)
        if not np.isfinite(r_h) or r_h <= 0.0:
            raise ValidationError(f"heliocentric_distance must be finite and positive, got {r_h}")
        return self.G_1au / r_h**2

    def subset(self, symmetry):
        """The levels of one symmetry species, re-indexed from zero."""

        if self.symmetry is None:
            raise ValidationError("this matrix carries no symmetry labels")
        keep = [i for i, s in enumerate(self.symmetry) if s == symmetry]
        if not keep:
            raise ValidationError(f"no levels of symmetry {symmetry!r}")
        return SolarPumpingMatrix(
            G_1au=self.G_1au[np.ix_(keep, keep)],
            levels=[_reindexed(self.levels[i], k) for k, i in enumerate(keep)],
            symmetry=[symmetry] * len(keep),
            source=self.source,
            metadata={**self.metadata, "subset": symmetry},
        )

    # --- mapping onto a molecule -------------------------------------------------
    def on(self, molecule, *, match="auto", energy_tol=DEFAULT_ENERGY_TOL):
        """This matrix on `molecule`'s levels, in the molecule's order.

        ``match="label"`` pairs levels by quantum-number label (underscores and
        spaces ignored, so ``"1_01"`` = ``"1_0_1"`` = ``"101"``); ``"energy"`` by
        the nearest energy within `energy_tol` [J] (same energy zero required);
        ``"auto"`` uses labels when any label matches, energies otherwise.
        Molecule levels with no counterpart get zero rows and columns. A
        symmetry-labelled matrix is first restricted to `molecule.spin_isomer`
        (ortho/para, A/E), so one PSG matrix serves both species.

        The result's `metadata["coverage"]` holds the matched pairs, the
        unmatched molecule levels, and per molecule level the share of the
        source's pumping out of that level that lands on the molecule's levels
        (`retained_fraction`, NaN where unmatched); `lost_fraction(T)` weights
        the loss by LTE populations.
        """

        if match not in MATCH_MODES:
            raise ValidationError(f"match must be one of {MATCH_MODES}, got {match!r}")
        isomer = getattr(molecule, "spin_isomer", None)
        if self.symmetry is not None and isomer is not None and set(self.symmetry) != {isomer}:
            if isomer not in self.symmetry:
                raise ValidationError(f"{self.source or 'the matrix'} has no {isomer!r} levels "
                                      f"(has {sorted(set(self.symmetry) - {None})})")
            return self.subset(isomer).on(molecule, match=match, energy_tol=energy_tol)
        mol_levels = _molecule_levels(molecule)
        if match == "auto":
            match = "label" if _label_pairs(self.levels, mol_levels) else "energy"
        pairs = (_label_pairs(self.levels, mol_levels) if match == "label"
                 else _energy_pairs(self.levels, mol_levels, energy_tol))
        if not pairs:
            raise ValidationError(f"no level of {self.source or 'the matrix'} matches "
                                  f"{getattr(molecule, 'name', molecule)} by {match}")

        n = len(mol_levels)
        src = np.array([s for s, _ in pairs], dtype=np.intp)
        dst = np.array([d for _, d in pairs], dtype=np.intp)
        G = np.zeros((n, n), dtype=np.float64)
        G[np.ix_(dst, dst)] = self.G_1au[np.ix_(src, src)]

        source_row_sums = np.full(n, np.nan)
        source_row_sums[dst] = self.row_sums[src]
        retained = np.full(n, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            retained[dst] = np.where(self.row_sums[src] > 0.0,
                                     G[dst].sum(axis=1) / self.row_sums[src], 1.0)
        matched = np.zeros(n, dtype=bool)
        matched[dst] = True
        coverage = {
            "match": match,
            "pairs": [(self.levels[s].label, mol_levels[d].label) for s, d in pairs],
            "n_matched": len(pairs),
            "unmatched_molecule_levels": [mol_levels[k].label for k in np.flatnonzero(~matched)],
            "n_unmatched_source_levels": self.nlevel - len(pairs),
            "retained_fraction": retained,
            "source_row_sums": source_row_sums,
        }
        symmetry = None
        if self.symmetry is not None:
            symmetry = [None] * n
            for s, d in pairs:
                symmetry[d] = self.symmetry[s]
        return SolarPumpingMatrix(
            G_1au=G, levels=[_reindexed(lv, k) for k, lv in enumerate(mol_levels)],
            symmetry=symmetry, source=self.source,
            metadata={**self.metadata, "mapped_onto": getattr(molecule, "name", None),
                      "coverage": coverage},
        )

    def lost_fraction(self, temperature):
        """Share of the source pumping out of the molecule's levels that the
        mapping dropped, weighted by LTE populations at `temperature` [K]."""

        coverage = self.metadata.get("coverage")
        if coverage is None:
            raise ValidationError("lost_fraction applies to a matrix returned by on()")
        src = coverage["source_row_sums"]
        ok = np.isfinite(src)
        E = self.energies - self.energies.min()
        g = np.array([lv.degeneracy for lv in self.levels])
        x = g * np.exp(-E / (k_B * float(temperature)))
        total = np.sum(x[ok] * src[ok])
        return float(np.sum(x[ok] * (src[ok] - self.row_sums[ok])) / total) if total > 0 else 0.0

    # --- other sources ----------------------------------------------------------------
    @classmethod
    def from_lines(cls, molecule):
        """The per-line `pump_lu_1au`/`pump_ul_1au` coefficients as a matrix."""

        levels = _molecule_levels(molecule)
        n = len(levels)
        G = np.zeros((n, n), dtype=np.float64)
        for line in molecule.transitions:
            G[line.level_lower, line.level_upper] += line.pump_lu_1au
            G[line.level_upper, line.level_lower] += line.pump_ul_1au
        return cls(G_1au=G, levels=levels, source=f"{molecule.name}: per-line coefficients")

    def __repr__(self) -> str:
        return f"SolarPumpingMatrix(nlevel={self.nlevel}, source={self.source!r})"


# --- helpers ---------------------------------------------------------------------------
def _molecule_levels(molecule):
    """The molecule's `EnergyLevel`s (synthesized from energies if it has none)."""

    levels = list(getattr(molecule, "levels", []) or [])
    if levels:
        return sorted(levels, key=lambda lv: lv.index)
    return [EnergyLevel(index=i, label=str(i), energy=E, degeneracy=g)
            for i, (E, g) in enumerate(zip(molecule.energies, molecule.degeneracies))]


def _reindexed(level, index):
    return EnergyLevel(index=index, label=level.label, energy=level.energy,
                       degeneracy=level.degeneracy)


def _normalized(label):
    return re.sub(r"[\s_]", "", str(label))


def _label_pairs(src_levels, mol_levels):
    keys_src = [_normalized(lv.label) for lv in src_levels]
    keys_mol = [_normalized(lv.label) for lv in mol_levels]
    for keys, what in ((keys_src, "matrix"), (keys_mol, "molecule")):
        if len(set(keys)) != len(keys):
            raise ValidationError(f"{what} level labels are not unique once underscores are "
                                  "ignored; match by energy instead")
    where = {key: k for k, key in enumerate(keys_mol)}
    return [(s, where[key]) for s, key in enumerate(keys_src) if key in where]


def _energy_pairs(src_levels, mol_levels, tol):
    E_mol = np.array([lv.energy for lv in mol_levels])
    pairs, used = [], set()
    for s, lv in enumerate(src_levels):
        close = np.flatnonzero(np.abs(E_mol - lv.energy) <= tol)
        if close.size > 1:
            raise ValidationError(f"level {lv.label!r} matches {close.size} molecule levels within "
                                  "the energy tolerance; match by label instead")
        if close.size == 1:
            d = int(close[0])
            if d in used:
                raise ValidationError(f"two matrix levels match molecule level {mol_levels[d].label!r}")
            used.add(d)
            pairs.append((s, d))
    return pairs


__all__ = ["CM_TO_J", "DEFAULT_ENERGY_TOL", "MATCH_MODES", "SolarPumpingMatrix"]
