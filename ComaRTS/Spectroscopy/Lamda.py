"""Minimal LAMDA reader facade for source-agnostic molecular data."""

from __future__ import annotations

from pathlib import Path

from ..Utils.Validation import ValidationError
from .BuiltinLines import BuiltinLines
from .MolecularLine import MolecularLine


def _clone_line(line):
    return MolecularLine(
        species=line.species,
        label=line.label,
        nu_ul=line.nu_ul,
        A_ul=line.A_ul,
        level_l=line.level_l,
        level_u=line.level_u,
        g_l=line.g_l,
        g_u=line.g_u,
        E_l=line.E_l,
        E_u=line.E_u,
        sigma_ul=line.sigma_ul,
        pump_lu_1au=line.pump_lu_1au,
        pump_ul_1au=line.pump_ul_1au,
        line_profile=line.line_profile,
    )


class Lamda:
    """Reader interface; v1 ships the H2O 557 GHz built-in equivalence path."""

    @staticmethod
    def read(path, *, transition):
        if transition != "1_10-1_01":
            raise KeyError(f"unsupported LAMDA transition {transition!r}")
        if Path(path).name.lower() != "h2o.dat":
            raise ValidationError("v1 LAMDA reader supports h2o.dat for built-in parity")
        return _clone_line(BuiltinLines.H2O_ORTHO_557)


__all__ = ["Lamda"]
