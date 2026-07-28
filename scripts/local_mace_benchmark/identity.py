"""Canonical, manifest-owned identity for local benchmark runs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from scripts.local_mace_benchmark.provenance import dataset_inventory, write_manifest
from scripts.local_mace_benchmark.runtime import canonical_hash

RUN_IDENTITY_SCHEMA_VERSION: Final = 1
DATASET_IDENTITY_FIELDS: Final = (
    "path",
    "exists",
    "size_bytes",
    "actual_sha256",
    "expected_registry_md5",
    "actual_md5",
    "hash_verified",
)


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    return value


def build_run_identity_payload(manifest: Mapping[str, object]) -> dict[str, object]:
    """Build the sole canonical run-identity payload.

    Mutable execution state, timestamps, logs, and output artifacts are deliberately
    excluded. The payload is computed once when the manifest is created and every
    downstream table reuses the stored hash.
    """
    checkpoint = _mapping(manifest.get("checkpoint"), "manifest.checkpoint")
    repository = _mapping(manifest.get("repository"), "manifest.repository")
    environment = _mapping(manifest.get("environment"), "manifest.environment")
    runtime = _mapping(
        environment.get("current_runtime"),
        "manifest.environment.current_runtime",
    )
    configuration = _mapping(
        manifest.get("configuration"), "manifest.configuration"
    )
    datasets = _mapping(manifest.get("datasets"), "manifest.datasets")
    dataset_identity = {
        str(name): {
            field: record.get(field)
            for field in DATASET_IDENTITY_FIELDS
        }
        for name, record in sorted(datasets.items())
        if isinstance(record, Mapping)
    }
    tasks = manifest.get("tasks")
    enabled_tasks = (
        sorted(map(str, tasks))
        if isinstance(tasks, Mapping)
        else sorted(map(str, configuration.get("tasks", {})))
    )
    protocol = runtime.get("protocol")
    return {
        "schema_version": RUN_IDENTITY_SCHEMA_VERSION,
        "run_id": manifest.get("run_id"),
        "mode": manifest.get("mode"),
        "scientific_output_mode": manifest.get(
            "scientific_output_mode",
            (
                "evidence_bound"
                if manifest.get("mode") == "full"
                else "diagnostic_only_bounded"
            ),
        ),
        "logical_model_key": manifest.get("logical_model_key"),
        "profile_model_key": manifest.get("profile_model_key"),
        "checkpoint_sha256": checkpoint.get("sha256"),
        "repository_commit": repository.get("commit"),
        "source_state_hash": repository.get("source_state_hash"),
        "effective_configuration": configuration,
        "base_environment_hash": runtime.get("resolved_environment_hash"),
        "model_runtime_profile_hash": runtime.get("runtime_profile_hash"),
        "protocol_hash": canonical_hash(protocol),
        "enabled_tasks": enabled_tasks,
        "dataset_identity": dataset_identity,
    }


def attach_run_identity(manifest: dict[str, object]) -> str:
    """Attach the canonical payload and hash to a newly created manifest."""
    payload = build_run_identity_payload(manifest)
    identity_hash = canonical_hash(payload)
    manifest["run_identity"] = {
        "schema_version": RUN_IDENTITY_SCHEMA_VERSION,
        "payload": payload,
        "run_identity_hash": identity_hash,
    }
    manifest["run_identity_hash"] = identity_hash
    manifest["protocol_hash"] = payload["protocol_hash"]
    return identity_hash


def manifest_run_identity_hash(manifest: Mapping[str, object]) -> str:
    """Read, but never recompute, a manifest-owned run identity hash."""
    value = manifest.get("run_identity_hash")
    nested = manifest.get("run_identity")
    nested_value = (
        nested.get("run_identity_hash") if isinstance(nested, Mapping) else None
    )
    if (
        not isinstance(value, str)
        or len(value) != 64
        or value != nested_value
    ):
        raise ValueError(
            "Manifest lacks one canonical run_identity_hash; backfill the manifest "
            "before generating reports"
        )
    return value


def backfill_run_manifest(
    run_dir: str | Path,
    *,
    refresh_datasets: bool = True,
) -> str:
    """One-time migration for legacy manifests; reports still only read the result."""
    root = Path(run_dir).resolve()
    manifest_path = root / "manifest.json"
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"Manifest is not a JSON object: {manifest_path}")
    repository = _mapping(loaded.get("repository"), "manifest.repository")
    repo_root = repository.get("root")
    if refresh_datasets:
        if not isinstance(repo_root, str):
            raise TypeError("manifest.repository.root must be a string")
        loaded["datasets"] = dataset_inventory(repo_root)
    identity_hash = attach_run_identity(loaded)
    write_manifest(manifest_path, loaded)
    return identity_hash


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--no-refresh-datasets", action="store_true")
    args = parser.parse_args(raw_args)
    for run_dir in args.run_dir:
        identity_hash = backfill_run_manifest(
            run_dir,
            refresh_datasets=not args.no_refresh_datasets,
        )
        print(f"{Path(run_dir).resolve()} {identity_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
