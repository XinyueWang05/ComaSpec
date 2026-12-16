"""Unit tests for lightweight Core object skeletons."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import Molecule, Nucleus, Observer
from ComaSpec.Spectroscopy.BuiltinLines import BuiltinLines
from ComaSpec.Utils.Constants import m_h2o
from ComaSpec.Utils.Validation import ValidationError


def test_molecule_owns_levels_transitions_defaults_and_metadata():
    line = BuiltinLines.H2O_ORTHO_557
    metadata = {"source": "unit-test"}
    molecule = Molecule(
        name="ortho-H2O",
        energies=[line.E_lower, line.E_upper],
        degeneracies=[line.g_lower, line.g_upper],
        transitions=[line],
        mass=m_h2o,
        reduced_mass=m_h2o / 2.0,
        metadata=metadata,
    )

    assert molecule.name == "ortho-H2O"
    assert molecule.energies.dtype == np.float64
    assert molecule.energies.flags["C_CONTIGUOUS"]
    assert molecule.nlevel == 2
    assert molecule.ntransition == 1
    assert molecule.mass == m_h2o
    assert molecule.reduced_mass == m_h2o / 2.0
    assert molecule.get_transition("1_10-1_01") is line
    assert molecule.transition_labels == ("1_10-1_01",)
    assert molecule.metadata == metadata
    assert molecule.metadata is not metadata


def test_molecule_rejects_inconsistent_level_arrays():
    line = BuiltinLines.H2O_ORTHO_557
    with pytest.raises(ValidationError, match="degeneracies"):
        Molecule(
            name="bad",
            energies=[0.0, 1.0],
            degeneracies=[1.0],
            transitions=[line],
            mass=1.0,
            reduced_mass=1.0,
        )


def test_nucleus_stores_radius_position_and_metadata_copy():
    metadata = {"shape": "sphere"}
    nucleus = Nucleus(radius=1.0e3, position=[1.0, 2.0, 3.0], metadata=metadata)

    assert nucleus.radius == 1.0e3
    assert np.array_equal(nucleus.position, np.array([1.0, 2.0, 3.0]))
    assert nucleus.position.dtype == np.float64
    assert nucleus.position.flags["C_CONTIGUOUS"]
    assert nucleus.metadata == metadata
    assert nucleus.metadata is not metadata


def test_nucleus_defaults_position_and_rejects_bad_radius():
    nucleus = Nucleus(radius=1.0)
    assert np.array_equal(nucleus.position, np.zeros(3, dtype=np.float64))
    with pytest.raises(ValidationError, match="radius"):
        Nucleus(radius=0.0)


def test_observer_stores_optional_geometry_context():
    metadata = {"instrument": "MIRO"}
    observer = Observer(
        distance=1.0e7,
        position=[1.0e7, 0.0, 0.0],
        velocity=[0.0, 1.0, 0.0],
        beam="placeholder",
        metadata=metadata,
    )

    assert observer.distance == 1.0e7
    assert np.array_equal(observer.position, np.array([1.0e7, 0.0, 0.0]))
    assert np.array_equal(observer.velocity, np.array([0.0, 1.0, 0.0]))
    assert observer.beam == "placeholder"
    assert observer.metadata == metadata
    assert observer.metadata is not metadata


def test_observer_allows_missing_geometry_and_rejects_bad_distance():
    observer = Observer()
    assert observer.distance is None
    assert observer.position is None
    assert observer.velocity is None
    with pytest.raises(ValidationError, match="distance"):
        Observer(distance=-1.0)
