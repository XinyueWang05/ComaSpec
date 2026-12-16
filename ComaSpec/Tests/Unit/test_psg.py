"""Tests for the PSG reader and the symmetry-aware mapping of its pumping matrices."""

from __future__ import annotations

import hashlib
import importlib

import numpy as np
import pytest

from ComaSpec.Core import BackgroundGas
from ComaSpec.Spectroscopy import Lamda, Psg, ZAKHAROV2007_ORTHO_H2O
from ComaSpec.Spectroscopy.SolarPumpingMatrix import CM_TO_J
from ComaSpec.Utils.Validation import ValidationError

psg_module = importlib.import_module("ComaSpec.Spectroscopy.Psg")

HAVE_CH3OH = "ch3oh.txt" in Psg.available()
needs_ch3oh = pytest.mark.skipif(not HAVE_CH3OH, reason="PSG ch3oh.txt not downloaded")


@pytest.mark.parametrize("name, species, nlevel, nline, npump, symmetries", [
    ("hdo.txt", "HDO", 90, 637, 7204, (None,)),
    ("h2o.txt", "H2O", 63, 187, 1838, ("para", "ortho")),
    pytest.param("ch3oh.txt", "CH3OH", 1339, 5358, 20548, ("A", "E"), marks=needs_ch3oh),
])
def test_declared_counts_and_symmetries(name, species, nlevel, nline, npump, symmetries):
    d = Psg.parse(name)
    assert (d.name, d.nlevel, d.A_ul.size, d.pump_G_1au.size, d.symmetries) == (
        species, nlevel, nline, npump, symmetries)
    assert d.lifetime_1au > 0 and d.mass_amu > 0
    assert d.line_upper.min() >= 0 and d.pump_from.max() < d.nlevel


def test_h2o_split_and_pumping_direction():
    d = Psg.parse("h2o.txt")
    assert d.symmetries == ("para", "ortho") and d.level_symmetry.count("para") == 32
    pump = Psg.read_pumping("h2o.txt")
    sym = np.array(pump.symmetry)
    assert not pump.G_1au[np.ix_(sym == "ortho", sym == "para")].any()   # species never mix
    # "i j G" is the rate i -> j: o-H2O 1_01 -> 1_10 exceeds 1_10 -> 1_01 (README)
    oh2o = Lamda.read_molecule("oh2o@daniel.dat", solar_pumping=pump)
    G = oh2o.solar_pumping.G_1au
    assert np.isclose(G[0, 1], 2.03e-5, rtol=5e-3) and np.isclose(G[1, 0], 1.88e-5, rtol=5e-3)


def test_one_h2o_matrix_serves_ortho_and_para_lamda_molecules():
    pump = Psg.read_pumping("h2o.txt")
    para = Lamda.read_molecule("ph2o@daniel.dat", solar_pumping=pump)
    ortho = Lamda.read_molecule("oh2o@daniel.dat", solar_pumping=pump)
    for molecule, n in ((para, 32), (ortho, 31)):
        cov = molecule.solar_pumping.metadata["coverage"]
        assert cov["match"] == "energy" and cov["n_matched"] == n
        assert abs(molecule.solar_pumping.lost_fraction(70.0)) < 1e-12   # PSG levels within LAMDA's
    # the 183.310 GHz line's levels (3_13, 2_20) are pumped in para-H2O
    line = min(para.transitions, key=lambda l: abs(l.nu_ul - 183.310087e9))
    assert para.solar_pumping.G_1au[line.level_upper].any()
    assert para.solar_pumping.G_1au[line.level_lower].any()


def test_hdo_mapping_drops_the_pumping_above_the_lamda_levels():
    hdo = Lamda.read_molecule("hdo.dat", solar_pumping=Psg.read_pumping("hdo.txt"))
    pumping = hdo.solar_pumping
    assert pumping.metadata["coverage"]["n_matched"] == 30
    assert np.isclose(pumping.lost_fraction(70.0), 0.036, atol=0.002)


@needs_ch3oh
@pytest.mark.parametrize("lamda_file, isomer", [("a-ch3oh.dat", "A"), ("e-ch3oh.dat", "E")])
def test_ch3oh_matched_by_quantum_numbers(lamda_file, isomer):
    full = Psg.read_pumping("ch3oh.txt")
    molecule = Lamda.read_molecule(lamda_file, solar_pumping=full)
    assert (molecule.parent, molecule.spin_isomer) == ("CH3OH", isomer)
    cov = molecule.solar_pumping.metadata["coverage"]
    assert cov["match"] == "label" and cov["n_matched"] == 256
    source = full.subset(isomer)
    index = {label: k for k, label in enumerate(source.labels)}
    levels = {lv.label: lv for lv in molecule.levels}
    for psg_label, lamda_label in cov["pairs"]:
        assert psg_label == lamda_label
        assert abs(source.levels[index[psg_label]].energy - levels[lamda_label].energy) < 1e-3 * CM_TO_J
        assert source.levels[index[psg_label]].degeneracy == 4 * levels[lamda_label].degeneracy
    # LTE-weighted at 70 K, ~0.9 % of the pumping lands above the LAMDA levels
    assert 0.005 < molecule.solar_pumping.lost_fraction(70.0) < 0.015


def test_symmetry_mismatch_is_reported():
    with pytest.raises(ValidationError, match="no 'para' levels"):
        Lamda.read_molecule("ph2o@daniel.dat", solar_pumping=ZAKHAROV2007_ORTHO_H2O)


def test_molecule_from_psg_levels():
    with pytest.raises(ValidationError, match="choose symmetry"):
        Psg.read_molecule("h2o.txt")
    para = Psg.read_molecule("h2o.txt", symmetry="para", collision_cross_section=5e-18)
    assert para.nlevel == 32 and (para.parent, para.spin_isomer) == ("H2O", "para")
    assert para.solar_pumping.G_1au.shape == (32, 32)
    assert BackgroundGas(production_rate=1.6e29).production_rate_of(para) == 0.4e29
    assert any(abs(l.nu_ul - 183.310e9) < 5e6 for l in para.transitions)

    hdo = Psg.read_molecule("hdo.txt")
    assert hdo.nlevel == 90 and hdo.spin_isomer is None
    assert any(abs(l.nu_ul - 241.5616e9) < 5e6 for l in hdo.transitions)
    assert hdo.metadata["photodissociation_lifetime_1au"] == 77000.0
    assert hdo.metadata["zero_frequency_lines_skipped"] == 2
    with pytest.raises(ValidationError):
        Psg.read_molecule("hdo.txt", symmetry="ortho")


# --- file resolution and download ----------------------------------------------------

@pytest.fixture
def fake_remote(tmp_path, monkeypatch):
    content = b"# PSG test file\n"
    monkeypatch.setenv("COMASPEC_DATA_DIR", str(tmp_path / "cache"))
    monkeypatch.setitem(psg_module.CHECKSUMS, "fake.txt", hashlib.sha256(content).hexdigest())
    calls = []

    def download(url, destination):
        calls.append(url)
        destination.write_bytes(content)

    monkeypatch.setattr(psg_module, "_download", download)
    return tmp_path / "cache" / "psg", calls


def test_download_then_cache_hit(fake_remote):
    cache, calls = fake_remote
    assert Psg.path("fake.txt") == cache / "fake.txt"
    assert Psg.path("fake.txt") == cache / "fake.txt"
    assert len(calls) == 1 and calls[0].endswith("/rot/fake.txt")


def test_checksum_mismatch_deletes_the_download(fake_remote, monkeypatch):
    cache, _ = fake_remote
    monkeypatch.setitem(psg_module.CHECKSUMS, "fake.txt", "0" * 64)
    with pytest.raises(ValidationError, match="sha256"):
        Psg.path("fake.txt")
    assert not list(cache.glob("fake.txt*"))


def test_offline_and_unknown_files(fake_remote, monkeypatch):
    def offline(url, destination):
        raise OSError("network unreachable")

    monkeypatch.setattr(psg_module, "_download", offline)
    with pytest.raises(ConnectionError, match="cannot download"):
        Psg.path("fake.txt")
    with pytest.raises(FileNotFoundError):
        Psg.path("nosuch.txt")
