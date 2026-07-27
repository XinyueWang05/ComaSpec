"""Tests for the ComaRTS pytest layout and runner configuration."""

from __future__ import annotations

from pathlib import Path


def test_test_tree_has_required_domains():
    tests_root = Path(__file__).resolve().parents[1]

    assert (tests_root / "Unit").is_dir()
    assert (tests_root / "Integration").is_dir()
    assert (tests_root / "Benchmarks").is_dir()


def test_pytest_runner_uses_comarts_tests(pytestconfig):
    assert str(pytestconfig.rootpath).endswith("ComaRTS")

    configured_paths = {str(path) for path in pytestconfig.getini("testpaths")}
    assert configured_paths == {"ComaRTS/Tests"}

    markers = "\n".join(pytestconfig.getini("markers"))
    assert "unit:" in markers
    assert "integration:" in markers
    assert "benchmark:" in markers
