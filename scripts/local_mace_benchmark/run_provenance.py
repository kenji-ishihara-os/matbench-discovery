"""Build lightweight, hash-addressed provenance for completed benchmark runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from matbench_discovery.phonons.pipeline import atomic_write_json
from scripts.local_mace_benchmark.provenance import utc_now
from scripts.local_mace_benchmark.runtime import canonical_hash


def _read_json(path: Path) -> dict[str, object]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return loaded


def _sha256_regular(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _tracked_files(run_dir: Path) -> list[Path]:
    """Return small provenance/config/log files, excluding prediction artifacts."""
    explicit = (
        "manifest.json",
        "effective-config.toml",
        "effective-config.json",
        "summary.json",
        "summary.md",
        "commands.log",
    )
    paths = [run_dir / name for name in explicit if (run_dir / name).is_file()]
    for directory in ("runtime", "slurm", "logs"):
        root = run_dir / directory
        if root.is_dir():
            paths.extend(path for path in root.rglob("*") if path.is_file())
    return sorted(set(paths))


def build_run_provenance(run_dir: str | Path) -> dict[str, object]:
    """Fingerprint one run without copying large benchmark prediction artifacts."""
    root = Path(run_dir).resolve()
    manifest = _read_json(root / "manifest.json")
    summary_path = root / "summary.json"
    summary = _read_json(summary_path) if summary_path.is_file() else {}
    checkpoint = manifest.get("checkpoint")
    repository = manifest.get("repository")
    environment = manifest.get("environment")
    configuration = manifest.get("configuration")
    runtime = (
        environment.get("current_runtime")
        if isinstance(environment, Mapping)
        else None
    )
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Run manifest lacks checkpoint data")
    if not isinstance(repository, Mapping):
        raise TypeError("Run manifest lacks repository data")
    if not isinstance(configuration, Mapping):
        raise TypeError("Run manifest lacks configuration data")
    if not isinstance(runtime, Mapping):
        raise TypeError("Run manifest lacks checkpoint/repository/config/runtime data")

    files = [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_regular(path),
        }
        for path in _tracked_files(root)
    ]
    datasets = manifest.get("datasets")
    dataset_identity = {}
    if isinstance(datasets, Mapping):
        dataset_identity = {
            str(key): {
                field: value.get(field)
                for field in ("path", "exists", "size_bytes", "registry_md5")
            }
            for key, value in datasets.items()
            if isinstance(value, Mapping)
        }
    tasks = configuration.get("tasks")
    md = tasks.get("md") if isinstance(tasks, Mapping) else None
    identity_payload = {
        "run_id": manifest.get("run_id"),
        "mode": manifest.get("mode"),
        "repository_commit": repository.get("commit"),
        "source_state_hash": repository.get("source_state_hash"),
        "checkpoint_sha256": checkpoint.get("sha256"),
        "effective_configuration": configuration,
        "model_runtime_profile_hash": runtime.get("runtime_profile_hash"),
        "dataset_identity": dataset_identity,
    }
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "run_dir": str(root),
        "run_id": manifest.get("run_id"),
        "mode": manifest.get("mode"),
        "status": manifest.get("status"),
        "repository": {
            "commit": repository.get("commit"),
            "source_state_hash": repository.get("source_state_hash"),
            "dirty_at_run_start": repository.get("dirty"),
        },
        "checkpoint_sha256": checkpoint.get("sha256"),
        "hash_hierarchy": {
            "base_environment_hash": runtime.get("resolved_environment_hash"),
            "model_runtime_profile_hash": runtime.get("runtime_profile_hash"),
            "run_identity_hash": canonical_hash(identity_payload),
        },
        "dataset_identity": dataset_identity,
        "md_seed": md.get("seed") if isinstance(md, Mapping) else None,
        "summary_status": summary.get("status"),
        "files": files,
        "file_manifest_hash": canonical_hash(files),
        "large_prediction_artifacts_included": False,
        "large_prediction_artifact_policy": (
            "Prediction files remain in the run directory and are referenced by "
            "summary/manifest hashes; this lightweight report does not copy them."
        ),
        "secret_policy": (
            "Authentication tokens are neither read nor written by this collector."
        ),
    }


def build_multi_run_provenance(
    runs: Mapping[str, Path],
) -> dict[str, object]:
    """Build a deterministic model-keyed provenance document."""
    reports = {
        model_key: build_run_provenance(path)
        for model_key, path in sorted(runs.items())
    }
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "runs": reports,
        "run_identity_hashes": {
            key: value["hash_hierarchy"]["run_identity_hash"]
            for key, value in reports.items()
        },
    }


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument(
        "--output",
        default="reports/current-oam-comparison/run-provenance.json",
    )
    args = parser.parse_args(raw_args)
    runs: dict[str, Path] = {}
    for item in args.run:
        model_key, separator, path = item.partition("=")
        if not separator or not model_key or not path:
            parser.error("--run must be model-key=/absolute/path")
        runs[model_key] = Path(path).resolve()
    report = build_multi_run_provenance(runs)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(output), report)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
