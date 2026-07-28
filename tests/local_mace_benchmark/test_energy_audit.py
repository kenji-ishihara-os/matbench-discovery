"""Energy-audit extraction tests."""

from __future__ import annotations

from scripts.local_mace_benchmark.energy_audit import _checkpoint_energy_metadata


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
