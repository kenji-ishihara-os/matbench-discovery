"""Controlled-MACE comparison tests."""

from __future__ import annotations

from scripts.local_mace_benchmark.runtime import canonical_hash


def test_controlled_protocol_hash_ignores_mapping_order() -> None:
    first = {
        "max_force": 0.05,
        "max_steps": 500,
        "kappa_protocol": {"protocol": "phonondb-v1", "save_forces": True},
    }
    second = {
        "kappa_protocol": {"save_forces": True, "protocol": "phonondb-v1"},
        "max_steps": 500,
        "max_force": 0.05,
    }
    assert canonical_hash(first) == canonical_hash(second)
