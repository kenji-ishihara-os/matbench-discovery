"""Identity-bound direct full-gate tests."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from scripts.local_mace_benchmark.direct import (
    _manifest_binding,
    direct_execution_profile,
    full_gate_template,
    validate_full_gate,
)
from scripts.local_mace_benchmark.identity import attach_run_identity
from scripts.local_mace_benchmark.provenance import sha256_file

if TYPE_CHECKING:
    from pathlib import Path


def _manifest(tmp_path: Path) -> dict[str, object]:
    checkpoint = tmp_path / "checkpoint.model"
    checkpoint.write_bytes(b"checkpoint")
    manifest: dict[str, object] = {
        "run_id": "full-test",
        "mode": "full",
        "logical_model_key": "custom",
        "profile_model_key": "mace_mp_0",
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": sha256_file(checkpoint),
        },
        "repository": {
            "commit": "a" * 40,
            "source_state_hash": "b" * 64,
        },
        "configuration": {"tasks": {"discovery": {"enabled": True}}},
        "environment": {
            "current_runtime": {
                "resolved_environment_hash": "c" * 64,
                "runtime_profile_hash": "d" * 64,
                "protocol": {"name": "test"},
            }
        },
        "datasets": {
            "discovery": {
                "path": "/data/wbm",
                "exists": True,
                "size_bytes": 1,
                "actual_sha256": "e" * 64,
                "expected_registry_md5": "f" * 32,
                "actual_md5": "f" * 32,
                "hash_verified": True,
            }
        },
        "tasks": {"discovery": {"status": "pending", "commands": []}},
    }
    attach_run_identity(manifest)
    return manifest


def test_schema_v3_full_gate_is_bound_to_identity_and_pilot(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    execution = direct_execution_profile(
        gpu_indices=(0, 1),
        max_workers=2,
        retry_limit=1,
    )
    dag_path = tmp_path / "direct-dag.json"
    dag_path.write_text('{"schema_version":1}\n', encoding="utf-8")
    gate = full_gate_template(
        manifest,
        dag_path=dag_path,
        execution=execution,
    )
    pilot = {
        "status": "pass",
        "checkpoint_sha256": gate["checkpoint_sha256"],
        "repository_commit": gate["repository_commit"],
        "source_state_hash": gate["source_state_hash"],
        "base_environment_hash": gate["base_environment_hash"],
        "model_runtime_profile_hash": gate["model_runtime_profile_hash"],
        "protocol_hash": gate["protocol_hash"],
        "covered_tasks": ["discovery"],
    }
    pilot_path = tmp_path / "pilot.json"
    pilot_path.write_text(json.dumps(pilot), encoding="utf-8")
    now = datetime.now(tz=UTC)
    gate.update(
        {
            "pilot_report_file": str(pilot_path),
            "pilot_report_sha256": sha256_file(pilot_path),
            "resources_by_task": {
                "discovery": {
                    "estimated_wall_time_seconds": 100,
                    "estimated_storage_bytes": 1000,
                    "gpu_count": 2,
                }
            },
            "approved_by": "test-reviewer",
            "approved_at": (now - timedelta(minutes=1)).isoformat(),
            "expires_at": (now + timedelta(hours=1)).isoformat(),
            "authorize_full_execution": True,
        }
    )
    gate_path = tmp_path / "authorized-gate.json"
    gate_path.write_text(json.dumps(gate), encoding="utf-8")
    validated = validate_full_gate(
        gate_path,
        manifest=manifest,
        dag_path=dag_path,
        execution=execution,
    )
    assert validated["run_identity_hash"] == manifest["run_identity_hash"]

    gate["checkpoint_sha256"] = "0" * 64
    gate_path.write_text(json.dumps(gate), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatches"):
        validate_full_gate(
            gate_path,
            manifest=manifest,
            dag_path=dag_path,
            execution=execution,
        )


def test_full_gate_task_binding_survives_sorted_json_round_trip(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    manifest["tasks"] = {
        "discovery": {"status": "pending", "commands": []},
        "diatomics": {"status": "pending", "commands": []},
    }
    attach_run_identity(manifest)

    before = _manifest_binding(manifest)
    reloaded = json.loads(json.dumps(manifest, sort_keys=True))
    after = _manifest_binding(reloaded)

    assert before == after
    assert before["enabled_tasks"] == ["diatomics", "discovery"]
