"""fairchem API audit policy tests."""

from __future__ import annotations

from scripts.local_mace_benchmark.fairchem_api_audit import _PROBE


def test_fairchem_probe_names_both_official_loader_generations() -> None:
    assert "OCPCalculator" in _PROBE
    assert "FAIRChemCalculator" in _PROBE
    assert "load_predict_unit" in _PROBE
