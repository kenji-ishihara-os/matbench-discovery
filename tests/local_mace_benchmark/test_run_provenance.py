"""Lightweight run provenance tests."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from scripts.local_mace_benchmark.identity import attach_run_identity
from scripts.local_mace_benchmark.run_provenance import build_run_provenance

if TYPE_CHECKING:
    from pathlib import Path


def test_run_provenance_separates_hash_hierarchy(tmp_path: Path) -> None:
    manifest = {
        "run_id": "test-run",
        "mode": "subset",
        "status": "completed",
        "checkpoint": {"sha256": "c" * 64},
        "repository": {
            "commit": "a" * 40,
            "source_state_hash": "s" * 64,
            "dirty": True,
        },
        "configuration": {"tasks": {"md": {"seed": 7}}},
        "environment": {
            "current_runtime": {
                "resolved_environment_hash": "e" * 64,
                "runtime_profile_hash": "r" * 64,
            }
        },
        "datasets": {
            "discovery": {
                "path": "/data/test",
                "exists": True,
                "size_bytes": 3,
                "expected_registry_md5": "d" * 32,
                "actual_md5": "d" * 32,
                "actual_sha256": "x" * 64,
                "hash_verified": True,
            }
        },
        "tasks": {"md": {"status": "completed", "commands": []}},
    }
    attach_run_identity(manifest)
    (tmp_path / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    report = build_run_provenance(tmp_path)
    hashes = report["hash_hierarchy"]
    assert hashes["base_environment_hash"] == "e" * 64
    assert hashes["model_runtime_profile_hash"] == "r" * 64
    assert len(hashes["run_identity_hash"]) == 64
    assert report["run_md_seed"] == 7
