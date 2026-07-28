"""Energy-audit extraction tests."""

from __future__ import annotations

from scripts.local_mace_benchmark.energy_audit import (
    CUSTOM_PROVENANCE_REQUIREMENTS,
    CUSTOM_TASK_GATES,
    _checkpoint_energy_metadata,
)


def test_checkpoint_energy_metadata_requires_e0s_and_atomic_numbers() -> None:
    good = {
        "devices": {
            "cpu": {
                "model_metadata": {
                    "atomic_numbers": [1, 8],
                    "atomic_energies_fn.atomic_energies": [-1.0, -2.0],
                }
            }
        }
    }
    assert _checkpoint_energy_metadata(good)["status"] == "pass"
    assert _checkpoint_energy_metadata({"devices": {}})["status"] == "fail"


def test_custom_discovery_gate_requires_full_energy_provenance() -> None:
    assert "checkpoint_sha256" in CUSTOM_PROVENANCE_REQUIREMENTS
    assert "mixed_dataset_alignment_equation" in CUSTOM_PROVENANCE_REQUIREMENTS
    discovery = CUSTOM_TASK_GATES["PASS_MP_FORMATION_ENERGY"]
    assert discovery["required_for"] == ["discovery"]
    assert "PASS_ABSOLUTE_TOTAL_ENERGY" in discovery["depends_on"]
