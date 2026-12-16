"""Scaffold smoke tests: package imports and foundational conventions."""

from __future__ import annotations

import ComaSpec
from ComaSpec.Utils import Constants, Indices


def test_package_version():
    assert isinstance(ComaSpec.__version__, str)
    assert ComaSpec.__version__


def test_constants_are_physical_and_positive():
    assert Constants.c == 2.99792458e8
    for name in ("c", "h", "k_B", "hbar", "e", "epsilon0", "m_e", "u", "m_h2o"):
        value = getattr(Constants, name)
        assert value > 0.0, f"{name} must be positive"


def test_constants_do_not_export_indices_or_unit_conversions():
    forbidden = (
        "ITEMP",
        "IDEN",
        "IVEL",
        "IELE",
        "ITEL",
        "ICELL",
        "ILEVEL",
        "ITRANS",
        "IBIN",
        "AU",
        "GHz",
    )
    for name in forbidden:
        assert not hasattr(Constants, name)
        assert name not in Constants.__all__


def test_water_mass_is_about_18_amu():
    assert Constants.m_h2o == 18.010565 * Constants.u


def test_property_indices_are_contiguous():
    assert Indices.ITEMP == 0
    assert Indices.IDEN == 1
    assert Indices.IVEL == 2
    assert Indices.IELE == 3
    assert Indices.ITEL == 4
    rows = (Indices.ITEMP, Indices.IDEN, Indices.IVEL, Indices.IELE, Indices.ITEL)
    assert sorted(rows) == list(range(Indices.NPROPS))


def test_shared_axes_defined():
    assert Indices.ICELL == 0
    assert Indices.ILEVEL == 1
    assert Indices.ITRANS == 1
    assert Indices.IBIN == 1


def test_indices_exports_are_only_indices_and_axes():
    assert set(Indices.__all__) == {
        "ITEMP",
        "IDEN",
        "IVEL",
        "IELE",
        "ITEL",
        "NPROPS",
        "ICELL",
        "ILEVEL",
        "ITRANS",
        "IBIN",
    }
    for name in ("c", "h", "k_B", "m_e", "m_h2o", "AU", "GHz", "IFREQ"):
        assert not hasattr(Indices, name)
