"""PSG reader: rotational levels, lines and solar-pumping rates from the NASA-GSFC
Planetary Spectrum Generator fluorescence database (`ComaSpec/data/psg/README.md`).

Same layers as the LAMDA reader:

    Psg.path(name)            -> Path           (package data, user cache, or download)
    Psg.parse(name)           -> PsgData        (arrays, 1-based IDs made 0-based)
    Psg.read_pumping(name)    -> SolarPumpingMatrix   (all levels, symmetry-labelled)
    Psg.read_molecule(name, symmetry=...) -> Molecule (PSG levels and lines, pumping attached)

A PSG file can hold two symmetry species that never interconvert — ortho/para
H2O, A/E CH3OH. `read_pumping` keeps both, labelled ``"ortho"``/``"para"`` or
``"A"``/``"E"``, and `SolarPumpingMatrix.on(molecule)` picks the molecule's own
species from `molecule.spin_isomer`, so one matrix serves both:

    pump = Psg.read_pumping("h2o.txt")
    p_h2o = Lamda.read_molecule("ph2o@daniel.dat", solar_pumping=pump)   # para levels, by energy

Levels are labelled for matching onto LAMDA molecules: CH3OH quanta ``J K A+|E1``
become ``"J_K"`` and ``J K A-|E2`` become ``"J_-K"`` (the LAMDA convention for
the near-degenerate A± pairs, which only labels can tell apart); files without
quanta (H2O, HDO) get ``"psg:<ID>"`` and are matched by energy. An entry
``i j G`` of the pumping table is the rate from `i` to `j` despite the file
header (README).

`ch3oh.txt` (18 MB) is not bundled: `path` looks in the package data directory,
then in the user cache (``$COMASPEC_DATA_DIR/psg/``, default
``~/.cache/comaspec/psg/``), then downloads it into the cache and checks its
sha256, deleting a mismatching file.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..Core.Molecule import Molecule
from ..Utils.Constants import c, m_h2o, u
from ..Utils.Validation import ValidationError
from .EnergyLevel import EnergyLevel
from .MolecularLine import MolecularLine
from .SolarPumpingMatrix import CM_TO_J, SolarPumpingMatrix

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "psg"
URL = "https://psg.gsfc.nasa.gov/data/linelists/gsfc/rot/{name}"

#: sha256 of the files this reader may download (from `data/psg/README.md`).
CHECKSUMS = {
    "hdo.txt": "bf5511aad93cf26af9a2b41994d2a9624a0f0a2a0dc1dda94c565570e4df8a89",
    "h2o.txt": "a801337f923e91c4ec7166d67a6557a291c0ef87fc1a5b00732b31310aa3e9c5",
    "ch3oh.txt": "85da4987e71affcbec3ed1f958be5a111e724f82cb163f4d864345658a48140a",
}

#: File stem -> (parent species, {symmetry flag: spin isomer}); one-species files map to None.
SPECIES = {
    "h2o": ("H2O", {1: "ortho", 0: "para"}),
    "ch3oh": ("CH3OH", {0: "A", 1: "E"}),
    "hdo": ("HDO", None),
}


def cache_dir():
    """User cache for downloaded PSG files."""
    root = os.environ.get("COMASPEC_DATA_DIR")
    return (Path(root) if root else Path.home() / ".cache" / "comaspec") / "psg"


def _download(url, destination):
    """Fetch `url` into `destination` (replaced in tests)."""
    with urllib.request.urlopen(url, timeout=120) as response, open(destination, "wb") as fh:
        while chunk := response.read(1 << 20):
            fh.write(chunk)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class PsgData:
    """One PSG rotational file as arrays (0-based level indices)."""

    source: Path
    name: str                       #: e.g. "CH3OH"
    mass_amu: float
    lifetime_1au: float             #: photodissociation lifetime at 1 AU [s]
    level_energy_cm: np.ndarray     #: (nlevel,) [cm^-1]
    level_weight: np.ndarray        #: (nlevel,) including nuclear spin
    level_flag: np.ndarray          #: (nlevel,) symmetry flag of the file
    level_label: tuple              #: (nlevel,) LAMDA-style or "psg:<ID>"
    level_symmetry: tuple           #: (nlevel,) spin isomer name, or all None
    line_upper: np.ndarray          #: (nline,)
    line_lower: np.ndarray
    A_ul: np.ndarray                #: [s^-1]
    nu_ul: np.ndarray               #: [Hz]
    pump_from: np.ndarray           #: (npump,) level i of "i j G"
    pump_to: np.ndarray             #: level j
    pump_G_1au: np.ndarray          #: rate i -> j at 1 AU [s^-1]

    @property
    def nlevel(self):
        return int(self.level_energy_cm.size)

    @property
    def symmetries(self):
        """Spin isomers present, in file order (``(None,)`` for a one-species file)."""
        return tuple(dict.fromkeys(self.level_symmetry))

    def levels(self, indices=None):
        indices = range(self.nlevel) if indices is None else indices
        return [EnergyLevel(index=k, label=self.level_label[i],
                            energy=self.level_energy_cm[i] * CM_TO_J,
                            degeneracy=self.level_weight[i])
                for k, i in enumerate(indices)]

    def solar_pumping(self):
        """All the file's pumping as a `SolarPumpingMatrix` (symmetry-labelled)."""

        G = np.zeros((self.nlevel, self.nlevel), dtype=np.float64)
        G[self.pump_from, self.pump_to] = self.pump_G_1au
        symmetry = None if self.symmetries == (None,) else self.level_symmetry
        return SolarPumpingMatrix(
            G_1au=G, levels=self.levels(), symmetry=symmetry,
            source=f"PSG {self.source.name}",
            metadata={"molecule": self.name, "psg_file": str(self.source)},
        )

    def molecule(self, *, symmetry=None, collision_cross_section=None, reduced_mass=None,
                 collider_mass=m_h2o):
        """A `Molecule` on the PSG levels of one spin isomer, its pumping attached."""

        species = self.symmetries
        if species != (None,) and symmetry not in species:
            raise ValidationError(f"{self.source.name} holds {species}: choose symmetry= one of them")
        if species == (None,) and symmetry is not None:
            raise ValidationError(f"{self.source.name} has a single symmetry species")
        keep = [i for i in range(self.nlevel) if self.level_symmetry[i] == symmetry]
        new = {old: k for k, old in enumerate(keep)}
        levels = self.levels(keep)
        name = self.name if symmetry is None else f"{symmetry}-{self.name}"
        lines, skipped = [], 0
        for up, lo, A, nu in zip(self.line_upper, self.line_lower, self.A_ul, self.nu_ul):
            if nu <= 0.0:                 # degenerate pairs (two in hdo.txt, A < 1e-19 s^-1)
                skipped += 1
                continue
            if up in new and lo in new:
                iu, il = new[up], new[lo]
                lines.append(MolecularLine(
                    species=name, label=f"{levels[iu].label}-{levels[il].label}", nu_ul=nu,
                    A_ul=A, level_lower=il, level_upper=iu,
                    g_lower=levels[il].degeneracy, g_upper=levels[iu].degeneracy,
                    E_lower=levels[il].energy, E_upper=levels[iu].energy))
        mass = self.mass_amu * u
        if reduced_mass is None:
            reduced_mass = mass * collider_mass / (mass + collider_mass)
        parent = SPECIES.get(self.source.stem, (None, None))[0] if symmetry is not None else None
        pumping = self.solar_pumping()
        if symmetry is not None:
            pumping = pumping.subset(symmetry)
        return Molecule(
            name=name, levels=levels, transitions=lines, mass=mass, reduced_mass=reduced_mass,
            parent=parent, spin_isomer=symmetry, collision_cross_section=collision_cross_section,
            solar_pumping=pumping,
            metadata={"source": str(self.source), "photodissociation_lifetime_1au": self.lifetime_1au,
                      "zero_frequency_lines_skipped": skipped},
        )


class Psg:
    """PSG reader: `path`, `parse`, `read_pumping`, `read_molecule`."""

    DATA_DIR = DATA_DIR

    @staticmethod
    def available():
        """PSG files bundled in ``ComaSpec/data/psg/`` or in the user cache."""
        found = {p.name for d in (DATA_DIR, cache_dir()) if d.is_dir() for p in d.glob("*.txt")}
        return sorted(found)

    @staticmethod
    def path(name):
        """Resolve a PSG file: an existing path, the package data, the cache, or a download."""

        path = Path(name)
        if path.exists():
            return path
        if path.parent != Path("."):
            raise FileNotFoundError(f"PSG file {name!r} not found")
        for directory in (DATA_DIR, cache_dir()):
            if (directory / path.name).is_file():
                return directory / path.name
        if path.name not in CHECKSUMS:
            raise FileNotFoundError(f"PSG file {name!r} is neither bundled, cached nor "
                                    f"downloadable (known: {sorted(CHECKSUMS)})")
        target = cache_dir() / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        try:
            _download(URL.format(name=path.name), partial)
        except OSError as exc:
            partial.unlink(missing_ok=True)
            raise ConnectionError(f"cannot download PSG {path.name} from "
                                  f"{URL.format(name=path.name)}: {exc}") from exc
        if _sha256(partial) != CHECKSUMS[path.name]:
            partial.unlink(missing_ok=True)
            raise ValidationError(f"downloaded PSG {path.name} does not match its recorded sha256")
        partial.replace(target)
        return target

    @staticmethod
    def parse(name):
        """Read a PSG file into a `PsgData` record (cached per file)."""
        return _parse(Psg.path(name).resolve())

    @staticmethod
    def read_pumping(name):
        """The file's solar pumping as a `SolarPumpingMatrix` over all its levels."""
        return Psg.parse(name).solar_pumping()

    @staticmethod
    def read_molecule(name, *, symmetry=None, collision_cross_section=None, reduced_mass=None,
                      collider_mass=m_h2o):
        """A `Molecule` from the PSG levels and lines of one spin isomer (see `PsgData.molecule`)."""
        return Psg.parse(name).molecule(symmetry=symmetry,
                                        collision_cross_section=collision_cross_section,
                                        reduced_mass=reduced_mass, collider_mass=collider_mass)


# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _parse(path):
    with open(path) as fh:
        rows = fh.read().splitlines()

    header, sections, k = {}, {}, 0
    while k < len(rows):
        text = rows[k]
        if text.startswith("# Mass:"):
            header["mass"] = float(text.split(":")[1])
        elif text.startswith("# Lifetime:"):
            header["lifetime"] = float(text.split(":")[1])
        elif text.startswith("# ") and text.endswith(" molecule") and "name" not in header:
            header["name"] = text[2:-len(" molecule")].strip()
        elif text.startswith("# Collisional rates"):
            break                                   # H2 collisions: not used for a water coma
        else:
            for key in ("Levels", "Lines", "Pumpings"):
                if text.startswith(f"# {key}:"):
                    n = int(text.split(":")[1])
                    sections[key] = rows[k + 1:k + 1 + n]
                    if len(sections[key]) != n:
                        raise ValidationError(f"{path.name}: {key} declares {n} rows")
                    k += n
        k += 1
    missing = {"Levels", "Lines", "Pumpings"} - set(sections)
    if missing or "mass" not in header:
        raise ValidationError(f"{path.name}: not a PSG rotational file (missing {sorted(missing)})")

    level_rows = [r.split() for r in sections["Levels"]]
    ids = [int(r[0]) for r in level_rows]
    if ids != list(range(1, len(ids) + 1)):
        raise ValidationError(f"{path.name}: level IDs must run 1..N")
    flags = np.array([int(r[3]) for r in level_rows])
    quanta = tuple(r[4:] for r in level_rows)
    species = SPECIES.get(path.stem, (None, None))[1]
    if species is None and len(set(flags)) > 1:
        species = {f: f"sym{f}" for f in sorted(set(flags))}
    symmetry = tuple(None if species is None else species[f] for f in flags)

    lines = np.array([r.split() for r in sections["Lines"]], dtype=np.float64).reshape(-1, 4)
    pumps = np.array([r.split() for r in sections["Pumpings"]], dtype=np.float64).reshape(-1, 3)
    return PsgData(
        source=path,
        name=header.get("name", path.stem.upper()),
        mass_amu=header["mass"],
        lifetime_1au=header.get("lifetime", np.nan),
        level_energy_cm=np.array([float(r[1]) for r in level_rows]),
        level_weight=np.array([float(r[2]) for r in level_rows]),
        level_flag=flags,
        level_label=tuple(_label(i, q) for i, q in zip(ids, quanta)),
        level_symmetry=symmetry,
        line_upper=lines[:, 0].astype(np.intp) - 1,
        line_lower=lines[:, 1].astype(np.intp) - 1,
        A_ul=lines[:, 2].copy(),
        nu_ul=lines[:, 3] * c * 100.0,
        pump_from=pumps[:, 0].astype(np.intp) - 1,
        pump_to=pumps[:, 1].astype(np.intp) - 1,
        pump_G_1au=pumps[:, 2].copy(),
    )


def _label(level_id, quanta):
    """LAMDA-style label from PSG quanta; ``"psg:<ID>"`` when there are none."""

    if not quanta:
        return f"psg:{level_id}"
    if len(quanta) == 3 and quanta[2] in ("A+", "A-", "E1", "E2"):
        J, K, kind = int(quanta[0]), int(quanta[1]), quanta[2]
        return f"{J}_{-K if kind in ('A-', 'E2') else K}"
    return "_".join(quanta)


__all__ = ["CHECKSUMS", "DATA_DIR", "Psg", "PsgData", "SPECIES", "cache_dir"]
