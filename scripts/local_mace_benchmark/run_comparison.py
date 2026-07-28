"""Build source-labeled current-runtime and controlled-MACE comparison tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from matbench_discovery.enums import Model
from scripts.local_mace_benchmark.runtime import canonical_hash

RESULT_SOURCE: Final = "current_runtime_rerun"
FIELDS: Final = (
    "model_key",
    "task",
    "metric_path",
    "value",
    "task_status",
    "coverage_scope",
    "result_source",
    "run_id",
    "run_mode",
    "checkpoint_sha256",
    "runtime_profile_hash",
    "resolved_environment_hash",
    "hardware",
    "dtype",
    "protocol_hash",
)


def _read_json(path: Path) -> dict[str, object]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return loaded


def _flatten(value: object, prefix: str = "") -> list[tuple[str, object]]:
    if isinstance(value, Mapping):
        flattened = []
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.extend(_flatten(child, path))
        return flattened
    return [(prefix, value)]


def controlled_protocol(manifest: dict[str, object]) -> dict[str, object]:
    """Extract explicit settings that must be identical within MACE comparisons."""
    configuration = manifest.get("configuration")
    if not isinstance(configuration, Mapping):
        raise TypeError("manifest.configuration must be a mapping")
    tasks = configuration.get("tasks")
    if not isinstance(tasks, Mapping):
        raise TypeError("manifest.configuration.tasks must be a mapping")
    discovery = tasks.get("discovery")
    if not isinstance(discovery, Mapping):
        discovery = {}
    profile_key = str(manifest["profile_model_key"])
    model = Model.from_ref(profile_key)
    evaluation = model.metadata.get("hyperparams", {}).get("evaluation", {})
    kappa = evaluation.get("kappa", {}) if isinstance(evaluation, Mapping) else {}
    return {
        "max_force": discovery.get("max_force"),
        "max_steps": discovery.get("max_steps"),
        "ase_optimizer": discovery.get("ase_optimizer"),
        "cell_filter": discovery.get("cell_filter"),
        "dtype": configuration.get("dtype"),
        "kappa_protocol": kappa,
    }


def _environment_hash(runtime: Mapping[str, object]) -> str:
    existing = runtime.get("resolved_environment_hash")
    if isinstance(existing, str):
        return existing
    inspected = {
        key: runtime[key] for key in ("python", "packages", "torch") if key in runtime
    }
    return canonical_hash(inspected)


def _run_rows(model_key: str, run_dir: Path) -> tuple[list[dict[str, object]], str]:
    manifest = _read_json(run_dir / "manifest.json")
    summary = _read_json(run_dir / "summary.json")
    checkpoint = manifest.get("checkpoint")
    environment = manifest.get("environment")
    runtime = (
        environment.get("current_runtime") if isinstance(environment, Mapping) else None
    )
    configuration = manifest.get("configuration")
    if not isinstance(checkpoint, Mapping) or not isinstance(runtime, Mapping):
        raise TypeError("manifest checkpoint/current runtime must be mappings")
    if not isinstance(configuration, Mapping):
        raise TypeError("manifest configuration must be a mapping")
    torch = runtime.get("torch")
    devices = torch.get("devices") if isinstance(torch, Mapping) else None
    hardware = (
        ", ".join(str(item.get("name")) for item in devices)
        if isinstance(devices, list)
        else "unknown"
    )
    protocol_hash = canonical_hash(controlled_protocol(manifest))
    tasks = summary.get("tasks")
    if not isinstance(tasks, Mapping):
        raise TypeError("summary.tasks must be a mapping")
    rows: list[dict[str, object]] = []
    for task, raw_result in tasks.items():
        if not isinstance(raw_result, Mapping):
            continue
        metrics = raw_result.get("metrics")
        values = (
            _flatten(metrics)
            if isinstance(metrics, Mapping) and metrics
            else [("__status__", raw_result.get("status"))]
        )
        for metric_path, value in values:
            rows.append(
                {
                    "model_key": model_key,
                    "task": task,
                    "metric_path": metric_path,
                    "value": value,
                    "task_status": raw_result.get("status"),
                    "coverage_scope": (
                        "full" if manifest.get("mode") == "full" else "bounded"
                    ),
                    "result_source": RESULT_SOURCE,
                    "run_id": manifest.get("run_id"),
                    "run_mode": manifest.get("mode"),
                    "checkpoint_sha256": checkpoint.get("sha256"),
                    "runtime_profile_hash": runtime.get("runtime_profile_hash"),
                    "resolved_environment_hash": _environment_hash(runtime),
                    "hardware": hardware,
                    "dtype": configuration.get("dtype"),
                    "protocol_hash": protocol_hash,
                }
            )
    return rows, protocol_hash


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def build_run_comparisons(
    output_dir: str | Path, runs: dict[str, Path]
) -> dict[str, object]:
    """Read completed wrapper runs and write both required rerun products."""
    all_rows: list[dict[str, object]] = []
    protocol_hashes: dict[str, str] = {}
    for model_key, run_dir in runs.items():
        rows, protocol_hash = _run_rows(model_key, run_dir)
        all_rows.extend(rows)
        protocol_hashes[model_key] = protocol_hash
    output = Path(output_dir).resolve()
    _write_csv(output / "current_runtime_rerun_metrics.csv", all_rows)
    controlled_equal = len(set(protocol_hashes.values())) <= 1
    _write_csv(
        output / "controlled_mace_metrics.csv",
        all_rows if controlled_equal else [],
    )
    return {
        "models": sorted(runs),
        "rows": len(all_rows),
        "controlled_protocol_equal": controlled_equal,
        "protocol_hashes": protocol_hashes,
    }


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="reports/current-oam-comparison")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="model-key=/absolute/path/to/completed/run",
    )
    args = parser.parse_args(raw_args)
    runs = {}
    for item in args.run:
        model_key, separator, path = item.partition("=")
        if not separator or not model_key or not path:
            parser.error("--run must be model-key=/absolute/path")
        runs[model_key] = Path(path).resolve()
    result = build_run_comparisons(args.output_dir, runs)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["controlled_protocol_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
