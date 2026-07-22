"""Scaffold smoke tests: package imports and foundational conventions.

These verify task-group 1 (package skeleton, constants, index) before later
modules depend on them.
"""

import comaspec
from comaspec import constants, index


def test_package_version():
    assert isinstance(comaspec.__version__, str)
    assert comaspec.__version__


def test_constants_are_physical_and_positive():
    # A few sanity anchors; constants.py holds SI values only.
    assert constants.c == 2.99792458e8
    for name in ("c", "h", "k", "hbar", "m_e", "u", "m_h2o", "AU", "GHz"):
        value = getattr(constants, name)
        assert value > 0.0, f"{name} must be positive"


def test_water_mass_is_about_18_amu():
    assert constants.m_h2o == 18.010565 * constants.u


def test_property_indices_are_contiguous():
    rows = (index.ITEMP, index.IDEN, index.IVEL, index.IELE, index.ITEL)
    # Property indices must be the contiguous rows 0..NPROPS-1 with no gaps/dupes.
    assert sorted(rows) == list(range(index.NPROPS))


def test_shared_axes_defined():
    # Cell axis leads the (ncell, ...) family; level/freq are the second axis.
    assert index.ICELL == 0
    assert index.ILEVEL == 1
    assert index.IFREQ == 1
