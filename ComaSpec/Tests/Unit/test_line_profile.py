"""Tests for the common line-profile interface."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Spectroscopy.LineProfile import LineProfile
from ComaSpec.Utils.Constants import c
from ComaSpec.Utils.Validation import ValidationError


class TrackingProfile(LineProfile):
    def _evaluate(self, *, nu_ul, nu_center, nu, scale=1.0):
        self.seen = {
            "nu_ul": nu_ul,
            "nu_center": nu_center,
            "nu": nu,
            "scale": scale,
        }
        return scale * (np.asarray(nu, dtype=np.float64) - np.asarray(nu_center, dtype=np.float64))


def test_line_profile_is_abstract():
    with pytest.raises(TypeError):
        LineProfile()


def test_evaluate_keeps_frequency_roles_addressable():
    profile = TrackingProfile()
    nu_ul = 556.9359877e9
    nu_center = nu_ul * 0.99999
    nu = np.array([nu_center - 1.0e6, nu_center, nu_center + 1.0e6])

    phi = profile.evaluate(nu_ul=nu_ul, nu_center=nu_center, nu=nu, scale=2.0)

    assert profile.seen["nu_ul"] == nu_ul
    assert profile.seen["nu_center"] == nu_center
    assert profile.seen["nu"] is nu
    assert np.allclose(phi, 2.0 * (nu - nu_center))


def test_frequency_aliases_are_rejected():
    profile = TrackingProfile()

    with pytest.raises(ValidationError, match="non-notational.*frequency_hz"):
        profile.evaluate(
            nu_ul=1.0e9,
            nu_center=1.0e9,
            nu=np.array([1.0e9]),
            frequency_hz=np.array([1.0e9]),
        )

    with pytest.raises(ValidationError, match="non-notational.*nu0"):
        profile.nu_center_from_velocity(nu_ul=1.0e9, v_los=0.0, nu0=1.0e9)


def test_frequency_roles_are_required_positive_and_finite():
    profile = TrackingProfile()

    with pytest.raises(ValidationError, match="nu_ul is required"):
        profile.evaluate(nu_center=1.0e9, nu=np.array([1.0e9]))
    with pytest.raises(ValidationError, match="nu_ul must be scalar"):
        profile.evaluate(nu_ul=[1.0e9], nu_center=1.0e9, nu=np.array([1.0e9]))
    with pytest.raises(ValidationError, match="nu_center must contain only finite"):
        profile.evaluate(nu_ul=1.0e9, nu_center=np.nan, nu=np.array([1.0e9]))
    with pytest.raises(ValidationError, match="nu must be positive"):
        profile.evaluate(nu_ul=1.0e9, nu_center=1.0e9, nu=np.array([0.0]))


def test_doppler_center_uses_nu_ul_and_v_los():
    nu_ul = 556.9359877e9
    v_los = np.array([-100.0, 0.0, 100.0])

    nu_center = TrackingProfile.nu_center_from_velocity(nu_ul=nu_ul, v_los=v_los)

    assert np.allclose(nu_center, nu_ul * (1.0 - v_los / c))
    assert nu_center[0] > nu_ul
    assert nu_center[2] < nu_ul
