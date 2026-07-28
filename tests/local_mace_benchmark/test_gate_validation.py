"""Evidence-file validation tests for custom scientific gates."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from scripts.local_mace_benchmark.config import (
    GATE_EVIDENCE_VALIDATOR,
    load_benchmark_config,
)
from scripts.local_mace_benchmark.gate_validation import (
    REQUIRED_DECLARATIONS,
    REQUIRED_PROVENANCE_ARTIFACTS,
    validate_energy_gate,
)
from scripts.local_mace_benchmark.provenance import sha256_file

if TYPE_CHECKING:
    from pathlib import Path


def test_energy_gate_requires_hash_bound_provenance_files(model_dir: Path) -> None:
    provenance_dir = model_dir / "provenance"
    provenance_dir.mkdir()
    artifacts = {}
    for name in REQUIRED_PROVENANCE_ARTIFACTS:
        path = provenance_dir / f"{name}.json"
        path.write_text(json.dumps({"status": "verified", "name": name}))
        artifacts[name] = {
            "path": path.relative_to(model_dir).as_posix(),
            "sha256": sha256_file(path),
        }
    gate = "PASS_FORCE_STRESS"
    evidence = {
        "schema_version": 1,
        "gate": gate,
        "status": "pass",
        "checkpoint_sha256": sha256_file(model_dir / "checkpoint.model"),
        "declarations": {name: f"verified-{name}" for name in REQUIRED_DECLARATIONS},
        "provenance_artifacts": artifacts,
        "independent_validation": {
            "status": "pass",
            "independent": True,
            "validator": "independent-test-reviewer",
        },
    }
    evidence_path = provenance_dir / "pass-force-stress.json"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    config = replace(
        load_benchmark_config(model_dir),
        gate_evidence={
            gate: {
                "status": "pass",
                "evidence_file": evidence_path.relative_to(model_dir).as_posix(),
                "evidence_sha256": sha256_file(evidence_path),
                "validator": GATE_EVIDENCE_VALIDATOR,
                "validated_at": datetime.now(tz=UTC).isoformat(),
            }
        },
    )
    assert validate_energy_gate(config, gate)["status"] == "pass"

    (provenance_dir / "training_config.json").write_text('{"changed":true}')
    result = validate_energy_gate(config, gate)
    assert result["status"] == "blocked"
    assert "hash mismatch" in str(result["reason"])
