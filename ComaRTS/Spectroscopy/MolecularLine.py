"""`MolecularLine` — the universal, source-agnostic radiative-transition object.

Fields use literature symbols (`nu_ul`, `A_ul`, `B_ul`, `B_lu`, `g_l`, `g_u`,
`E_l`, `E_u`, `level_l`, `level_u`). Transition-specific neutral-collision and
solar-pumping coefficients live on the line as `sigma_ul`, `pump_lu_1au`, and
`pump_ul_1au`. `B_ul`/`B_lu` are derived from `A_ul` and level data if not
supplied. A read-only `name` property `species:label` identifies the line in
logs and exceptions.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Constants import c, h
from ..Utils.Validation import ValidationError

_REQUIRED = (
    "species", "label", "nu_ul", "A_ul", "level_l", "level_u",
    "g_l", "g_u", "E_l", "E_u",
)

_DISALLOWED = {
    "frequency",
    "frequency_hz",
    "nu0",
    "A21",
    "Aul",
    "B21",
    "B12",
    "lower",
    "upper",
    "lowerLevel",
    "upperLevel",
    "gLower",
    "gUpper",
    "E_lower",
    "E_upper",
    "mass",
    "molecular_mass",
    "molecularMass",
    "lineProfile",
}


class MolecularLine:
    def __init__(
        self,
        *,
        species=None,
        label=None,
        nu_ul=None,
        A_ul=None,
        level_l=None,
        level_u=None,
        g_l=None,
        g_u=None,
        E_l=None,
        E_u=None,
        sigma_ul=0.0,
        pump_lu_1au=0.0,
        pump_ul_1au=0.0,
        line_profile=None,
        B_ul=None,
        B_lu=None,
        **kwargs,
    ):
        unexpected = set(kwargs)
        disallowed = unexpected & _DISALLOWED
        if disallowed:
            names = ", ".join(sorted(disallowed))
            raise ValidationError(f"non-notational MolecularLine field(s): {names}")
        if unexpected:
            names = ", ".join(sorted(unexpected))
            raise ValidationError(f"unexpected MolecularLine field(s): {names}")
        missing = [
            field
            for field, value in {
                "species": species,
                "label": label,
                "nu_ul": nu_ul,
                "A_ul": A_ul,
                "level_l": level_l,
                "level_u": level_u,
                "g_l": g_l,
                "g_u": g_u,
                "E_l": E_l,
                "E_u": E_u,
            }.items()
            if value is None
        ]
        if missing:
            raise ValidationError(
                "MolecularLine missing required field(s): " + ", ".join(missing)
            )
        self.species = species
        self.label = label
        self.nu_ul = float(nu_ul)
        self.A_ul = float(A_ul)
        self.level_l = int(level_l)
        self.level_u = int(level_u)
        self.g_l = float(g_l)
        self.g_u = float(g_u)
        self.E_l = float(E_l)
        self.E_u = float(E_u)
        self.sigma_ul = float(sigma_ul)
        self.pump_lu_1au = float(pump_lu_1au)
        self.pump_ul_1au = float(pump_ul_1au)
        self.line_profile = line_profile
        self.B_ul = (
            float(B_ul)
            if B_ul is not None
            else self.A_ul * c**2 / (2.0 * h * self.nu_ul**3)
        )
        self.B_lu = (
            float(B_lu)
            if B_lu is not None
            else (self.g_u / self.g_l) * self.B_ul
        )
        self._validate()

    def _validate(self):
        if not self.species:
            raise ValidationError("species must be non-empty")
        self.species = str(self.species)
        if not self.label:
            raise ValidationError("label must be non-empty")
        self.label = str(self.label)
        for field in (
            "nu_ul", "A_ul", "g_l", "g_u", "E_l", "E_u", "B_ul", "B_lu",
            "sigma_ul", "pump_lu_1au", "pump_ul_1au",
        ):
            if not np.isfinite(getattr(self, field)):
                raise ValidationError(f"{field} must be finite")
        if self.nu_ul <= 0.0:
            raise ValidationError("nu_ul must be positive")
        if self.A_ul <= 0.0:
            raise ValidationError("A_ul must be positive")
        if self.g_l <= 0.0 or self.g_u <= 0.0:
            raise ValidationError("degeneracies must be positive")
        if self.B_ul <= 0.0 or self.B_lu <= 0.0:
            raise ValidationError("Einstein B coefficients must be positive")
        if self.sigma_ul < 0.0:
            raise ValidationError("sigma_ul must be non-negative")
        if self.pump_lu_1au < 0.0 or self.pump_ul_1au < 0.0:
            raise ValidationError("solar pumping coefficients must be non-negative")
        if self.level_l < 0 or self.level_u < 0 or self.level_l == self.level_u:
            raise ValidationError("level indices must be distinct and non-negative")
        if self.E_u <= self.E_l:
            raise ValidationError("E_u must be greater than E_l")
        if not np.isclose(self.g_l * self.B_lu, self.g_u * self.B_ul, rtol=1.0e-12):
            raise ValidationError("B coefficients violate detailed balance")

    @property
    def name(self) -> str:
        return f"{self.species}:{self.label}"

    def __repr__(self) -> str:
        return f"MolecularLine({self.name}, nu_ul={self.nu_ul:.6e} Hz)"
