"""Reader for Leiden Atomic and Molecular Database (LAMDA) data files.

LAMDA files (Schoier et al. 2005; van der Tak et al. 2020) hold, in order:

    molecule name; molecular weight [amu];
    energy levels   — index (1-based), E [cm^-1], statistical weight g, quantum numbers;
    radiative lines — index, upper, lower, A_ul [s^-1], nu_ul [GHz], E_upper [K];
    collision partners — for each: partner code + description, the temperatures [K],
                         and downward rate coefficients k_ul(T) [cm^3 s^-1] per level pair.

Lines starting with ``!`` are comments. `Lamda.parse` reads a file into a
`LamdaData` record that keeps every table as arrays (the CH3OH files carry
~32 000 collisional pairs, which stay as one `(ntrans, ntemp)` array).
`LamdaData.molecule(...)` turns it into the solver-facing `Molecule` with
`EnergyLevel`, `MolecularLine` and, for the partners asked for, `CollisionData`.

Units on the way in: energies `h c (100 E[cm^-1])` [J], frequencies [Hz],
masses [kg], rate coefficients [m^3 s^-1]. Energies keep the file's zero: the
LAMDA ortho-H2O levels are measured from the para ground state and E-CH3OH
from the A-type ground state, which leaves level ratios within one molecule
unchanged and keeps A/E or ortho/para files on a common scale.

Collision partners are named by the LAMDA codes (`PARTNER_NAMES`): "H2",
"p-H2", "o-H2", "e-", "H", "He", "H+". None of these is water, the dominant
collider in a coma, so `molecule()` attaches no collision tables unless asked
(`collision_partners=("p-H2",)`, ...). Electron tables, where a file has them,
are picked up by `ElectronCollision` under the partner name "e-".

Bundled files live in ``ComaSpec/data/lamda/`` (`Lamda.available()`); a bare
file name resolves there, any other path is read as given.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..Core.Molecule import Molecule
from ..Utils.Constants import c, h, k_B, m_h2o, u
from ..Utils.Validation import ValidationError
from .CollisionData import CollisionData
from .EnergyLevel import EnergyLevel
from .MolecularLine import MolecularLine

#: Directory of the LAMDA files shipped with ComaSpec.
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "lamda"

#: LAMDA collision-partner codes -> partner names used by `CollisionData.partner`.
PARTNER_NAMES = {1: "H2", 2: "p-H2", 3: "o-H2", 4: "e-", 5: "H", 6: "He", 7: "H+"}

_CM_TO_J = h * c * 100.0          # 1 cm^-1 in J
_CM3_TO_M3 = 1.0e-6


@dataclass(frozen=True)
class LamdaCollisionTable:
    """Downward rate coefficients for one collision partner."""

    partner: str                    #: partner name, e.g. "p-H2" (see `PARTNER_NAMES`)
    partner_code: int               #: LAMDA partner code
    description: str                #: the file's partner line, e.g. "HDO - para-H2, Faure ..."
    temperatures: np.ndarray        #: (ntemp,) [K], strictly increasing
    level_upper: np.ndarray         #: (ntrans,) 0-based
    level_lower: np.ndarray         #: (ntrans,) 0-based
    k_ul: np.ndarray                #: (ntrans, ntemp) [m^3 s^-1]

    @property
    def ntransition(self):
        return int(self.level_upper.size)


@dataclass(frozen=True)
class LamdaData:
    """Everything in one LAMDA file, as arrays (0-based level indices)."""

    source: Path
    name: str                       #: the file's molecule line
    mass_amu: float
    level_energy_cm: np.ndarray     #: (nlevel,) [cm^-1], file zero
    level_weight: np.ndarray        #: (nlevel,)
    level_label: tuple              #: (nlevel,) quantum-number strings
    line_upper: np.ndarray          #: (nline,) 0-based
    line_lower: np.ndarray          #: (nline,) 0-based
    A_ul: np.ndarray                #: (nline,) [s^-1]
    nu_ul: np.ndarray               #: (nline,) [Hz]
    E_upper_K: np.ndarray           #: (nline,) [K] as tabulated (NaN where absent)
    collisions: tuple               #: tuple of `LamdaCollisionTable`

    # --- sizes and derived arrays ------------------------------------------
    @property
    def nlevel(self):
        return int(self.level_energy_cm.size)

    @property
    def nline(self):
        return int(self.A_ul.size)

    @property
    def level_energy(self):
        """Level energies [J] (file zero)."""
        return self.level_energy_cm * _CM_TO_J

    @property
    def mass(self):
        """Molecular mass [kg] from the file's weight [amu]."""
        return self.mass_amu * u

    @property
    def line_labels(self):
        """`"<upper>-<lower>"` from the level quantum numbers, one per line."""
        return tuple(f"{self.level_label[i]}-{self.level_label[j]}"
                     for i, j in zip(self.line_upper, self.line_lower))

    @property
    def partners(self):
        return tuple(table.partner for table in self.collisions)

    def collision_table(self, partner):
        for table in self.collisions:
            if table.partner == partner:
                return table
        raise KeyError(f"{self.source.name} has no collision table for {partner!r}; "
                       f"available: {self.partners}")

    def partition_function(self, temperature):
        """`Z(T) = sum_i g_i exp(-E_i / k_B T)` over the tabulated levels (file zero)."""
        T = np.asarray(temperature, dtype=np.float64)
        if not np.all(np.isfinite(T)) or np.any(T <= 0.0):
            raise ValidationError("temperature must be finite and positive")
        x = self.level_energy[:, None] / (k_B * T.reshape(1, -1))
        return (self.level_weight[:, None] * np.exp(-x)).sum(axis=0).reshape(T.shape)

    def line_index(self, transition):
        """Index of a line by label (`"2_1_1-2_1_2"`; underscores optional, so
        `"1_10-1_01"` also finds `"1_1_0-1_0_1"`)."""
        labels = self.line_labels
        if transition in labels:
            return labels.index(transition)
        compact = [label.replace("_", "") for label in labels]
        key = str(transition).replace("_", "")
        if compact.count(key) == 1:
            return compact.index(key)
        if compact.count(key) > 1:
            raise KeyError(f"transition {transition!r} is ambiguous in {self.source.name}; "
                           "give the label with underscores")
        raise KeyError(f"no transition {transition!r} in {self.source.name}")

    # --- conversion to solver objects --------------------------------------
    def line(self, transition, *, species=None):
        """One `MolecularLine` by label."""
        k = self.line_index(transition)
        return self._make_line(k, species or default_species(self.source))

    def molecule(self, *, species=None, collision_partners=(), reduced_mass=None,
                 collider_mass=m_h2o, collision_cross_section=None, solar_pumping=None):
        """Build a `Molecule` with every level and radiative line in the file.

        `collision_partners` names the LAMDA tables to attach as `CollisionData`
        (none by default: the coma collider, H2O, is not in LAMDA). The
        molecule-level `reduced_mass` defaults to the pair with `collider_mass`
        (H2O), the value used by hard-sphere and thermalizing collision models.
        Files listed in `SPIN_ISOMER_FILES` (``oh2o``, ``ph2o``, ``a-ch3oh``, ``e-ch3oh``) are tagged with
        their parent species and spin isomer. `collision_cross_section` [m^2]
        is passed to the `Molecule` for `ThermalizingCollision`; a
        `solar_pumping` `SolarPumpingMatrix` is mapped onto the levels
        (``match="auto"``, see `Molecule.attach_solar_pumping`).
        """
        parent, spin_isomer = SPIN_ISOMER_FILES.get(default_species(self.source), (None, None))
        species = species or default_species(self.source)
        energies = self.level_energy
        levels = [
            EnergyLevel(index=i, label=self.level_label[i] or str(i),
                        energy=energies[i], degeneracy=self.level_weight[i])
            for i in range(self.nlevel)
        ]
        lines = [self._make_line(k, species) for k in range(self.nline)]
        datasets = []
        for partner in collision_partners:
            table = self.collision_table(partner)
            source = f"{self.source.name}: {table.description}"
            for n in range(table.ntransition):
                datasets.append(CollisionData(
                    partner=table.partner,
                    level_upper=int(table.level_upper[n]),
                    level_lower=int(table.level_lower[n]),
                    temperatures=table.temperatures,
                    k_ul=table.k_ul[n],
                    source=source,
                ))
        mass = self.mass
        if reduced_mass is None:
            reduced_mass = mass * collider_mass / (mass + collider_mass)
        molecule = Molecule(
            name=species,
            levels=levels,
            transitions=lines,
            collision_datasets=datasets,
            mass=mass,
            reduced_mass=reduced_mass,
            parent=parent,
            spin_isomer=spin_isomer,
            collision_cross_section=collision_cross_section,
            metadata={"source": str(self.source), "lamda_name": self.name,
                      "collision_partners_available": self.partners},
        )
        if solar_pumping is not None:
            molecule.attach_solar_pumping(solar_pumping)
        return molecule

    def _make_line(self, k, species):
        i, j = int(self.line_upper[k]), int(self.line_lower[k])
        E = self.level_energy
        return MolecularLine(
            species=species,
            label=f"{self.level_label[i]}-{self.level_label[j]}",
            nu_ul=self.nu_ul[k],
            A_ul=self.A_ul[k],
            level_lower=j,
            level_upper=i,
            g_lower=self.level_weight[j],
            g_upper=self.level_weight[i],
            E_lower=E[j],
            E_upper=E[i],
        )


#: LAMDA file stems that hold one nuclear-spin isomer: stem -> (parent, spin_isomer).
SPIN_ISOMER_FILES = {"oh2o": ("H2O", "ortho"), "ph2o": ("H2O", "para"),
                     "a-ch3oh": ("CH3OH", "A"), "e-ch3oh": ("CH3OH", "E")}


def default_species(path):
    """Species name from a LAMDA file name: ``"oh2o@daniel.dat"`` -> ``"oh2o"``."""
    return Path(path).name.split("@")[0].removesuffix(".dat")


class Lamda:
    """LAMDA reader: `parse` to arrays, `read` one line, `read_molecule` a `Molecule`."""

    DATA_DIR = DATA_DIR

    @staticmethod
    def available():
        """Names of the LAMDA files bundled in ``ComaSpec/data/lamda/``."""
        return sorted(p.name for p in DATA_DIR.glob("*.dat"))

    @staticmethod
    def path(name):
        """Resolve a bare bundled file name; any existing path is returned as is."""
        path = Path(name)
        if path.exists():
            return path
        bundled = DATA_DIR / path.name
        if path.parent == Path(".") and bundled.exists():
            return bundled
        raise FileNotFoundError(f"LAMDA file {name!r} not found (bundled: {Lamda.available()})")

    @staticmethod
    def parse(path):
        """Read a LAMDA file into a `LamdaData` record."""
        return _parse(Lamda.path(path))

    @staticmethod
    def read(path, *, transition, species=None):
        """One radiative transition as a `MolecularLine`."""
        return Lamda.parse(path).line(transition, species=species)

    @staticmethod
    def read_molecule(path, *, species=None, collision_partners=(), reduced_mass=None,
                      collider_mass=m_h2o, collision_cross_section=None, solar_pumping=None):
        """The whole file as a `Molecule` (see `LamdaData.molecule`)."""
        return Lamda.parse(path).molecule(
            species=species, collision_partners=collision_partners,
            reduced_mass=reduced_mass, collider_mass=collider_mass,
            collision_cross_section=collision_cross_section, solar_pumping=solar_pumping)


# ---------------------------------------------------------------------------
def _parse(path):
    rows = [s.strip() for s in path.read_text().splitlines()]
    rows = [s for s in rows if s and not s.startswith("!")]
    cursor = _Cursor(rows, path)

    name = cursor.line()
    mass_amu = cursor.float_("molecular weight")
    nlevel = cursor.int_("number of energy levels")

    energy, weight, label = np.empty(nlevel), np.empty(nlevel), []
    for i in range(nlevel):
        parts = cursor.line().split()
        if len(parts) < 3:
            cursor.fail(f"energy level {i + 1} needs index, energy and weight")
        if int(parts[0]) != i + 1:
            cursor.fail(f"energy levels must be numbered 1..{nlevel}, got {parts[0]} at row {i + 1}")
        energy[i], weight[i] = float(parts[1]), float(parts[2])
        label.append(" ".join(parts[3:]))
    if not np.all(np.isfinite(energy)):
        cursor.fail("level energies must be finite")
    if not np.all(np.isfinite(weight)) or np.any(weight <= 0.0):
        cursor.fail("level weights must be finite and positive")

    nline = cursor.int_("number of radiative transitions")
    upper, lower = np.empty(nline, dtype=np.int64), np.empty(nline, dtype=np.int64)
    A_ul, nu_ul, E_up = np.empty(nline), np.empty(nline), np.full(nline, np.nan)
    for k in range(nline):
        parts = cursor.line().split()
        if len(parts) < 5:
            cursor.fail(f"radiative transition {k + 1} needs index, up, low, A and frequency")
        upper[k], lower[k] = int(parts[1]) - 1, int(parts[2]) - 1
        A_ul[k], nu_ul[k] = float(parts[3]), float(parts[4]) * 1.0e9
        if len(parts) > 5:
            E_up[k] = float(parts[5])
    _check_levels(cursor, upper, lower, nlevel, "radiative transition")
    if np.any(~np.isfinite(A_ul) | (A_ul <= 0.0)) or np.any(~np.isfinite(nu_ul) | (nu_ul <= 0.0)):
        cursor.fail("A_ul and frequencies must be finite and positive")

    collisions = []
    if cursor.more():
        npartner = cursor.int_("number of collision partners")
        for _ in range(npartner):
            head = cursor.line().split(maxsplit=1)
            code = int(head[0])
            description = head[1] if len(head) > 1 else ""
            ntrans = cursor.int_("number of collisional transitions")
            ntemp = cursor.int_("number of collision temperatures")
            temps = np.array(cursor.tokens(ntemp), dtype=np.float64)
            if np.any(temps <= 0.0) or np.any(np.diff(temps) <= 0.0):
                cursor.fail(f"collision temperatures for partner {code} must be positive and increasing")
            table = np.array(cursor.tokens(ntrans * (3 + ntemp)), dtype=np.float64)
            table = table.reshape(ntrans, 3 + ntemp)
            c_up = table[:, 1].astype(np.int64) - 1
            c_low = table[:, 2].astype(np.int64) - 1
            _check_levels(cursor, c_up, c_low, nlevel, f"collisional transition (partner {code})")
            rates = np.ascontiguousarray(table[:, 3:]) * _CM3_TO_M3
            if not np.all(np.isfinite(rates)) or np.any(rates < 0.0):
                cursor.fail(f"collision rates for partner {code} must be finite and non-negative")
            collisions.append(LamdaCollisionTable(
                partner=PARTNER_NAMES.get(code, f"partner-{code}"), partner_code=code,
                description=description, temperatures=temps,
                level_upper=c_up, level_lower=c_low, k_ul=rates))
    if cursor.more():
        cursor.fail("unexpected data after the last collision table")

    return LamdaData(
        source=path, name=name, mass_amu=mass_amu,
        level_energy_cm=energy, level_weight=weight, level_label=tuple(label),
        line_upper=upper, line_lower=lower, A_ul=A_ul, nu_ul=nu_ul, E_upper_K=E_up,
        collisions=tuple(collisions),
    )


def _check_levels(cursor, upper, lower, nlevel, what):
    if np.any((upper < 0) | (upper >= nlevel) | (lower < 0) | (lower >= nlevel)):
        cursor.fail(f"{what} refers to a level outside 1..{nlevel}")
    if np.any(upper == lower):
        cursor.fail(f"{what} connects a level to itself")


class _Cursor:
    """Walks the non-comment rows of a LAMDA file."""

    def __init__(self, rows, path):
        self.rows, self.path, self.i = rows, path, 0

    def more(self):
        return self.i < len(self.rows)

    def line(self):
        if not self.more():
            self.fail("file ends early")
        self.i += 1
        return self.rows[self.i - 1]

    def int_(self, what):
        text = self.line().split()[0]
        try:
            return int(text)
        except ValueError:
            self.fail(f"expected the {what} (an integer), got {text!r}")

    def float_(self, what):
        text = self.line().split()[0]
        try:
            return float(text)
        except ValueError:
            self.fail(f"expected the {what} (a number), got {text!r}")

    def tokens(self, count):
        """The next `count` whitespace-separated values, across rows."""
        out = []
        while len(out) < count:
            out.extend(self.line().split())
        if len(out) != count:
            self.fail(f"expected {count} values, got {len(out)}")
        return out

    def fail(self, message):
        raise ValidationError(f"{self.path.name} (data row {self.i}): {message}")


__all__ = ["DATA_DIR", "Lamda", "LamdaCollisionTable", "LamdaData", "PARTNER_NAMES", "SPIN_ISOMER_FILES",
           "default_species"]
