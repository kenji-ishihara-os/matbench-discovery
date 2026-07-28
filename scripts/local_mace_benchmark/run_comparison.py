"""Build source-labeled current-runtime and controlled-MACE comparison tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from matbench_discovery.enums import Model
from matbench_discovery.phonons.pipeline import atomic_write_json
from scripts.local_mace_benchmark.identity import manifest_run_identity_hash
from scripts.local_mace_benchmark.provenance import sha256_file, utc_now
from scripts.local_mace_benchmark.runtime import canonical_hash

RESULT_SOURCE: Final = "current_runtime_rerun"
CONTROLLED_MACE_KEYS: Final = frozenset({"mace-mp-0", "mace-mpa-0"})
FIELDS: Final = (
    "model_key",
    "task",
    "metric_path",
    "value",
    "task_status",
    "coverage_scope",
    "comparison_scope",
    "derived_from_sha256",
    "result_source",
    "run_id",
    "run_mode",
    "checkpoint_sha256",
    "runtime_profile_hash",
    "base_environment_hash",
    "model_runtime_profile_hash",
    "run_identity_hash",
    "resolved_environment_hash",
    "repository_commit",
    "source_state_hash",
    "hardware",
    "dtype",
    "protocol_hash",
    "n_expected",
    "n_present",
    "n_finite",
    "coverage_fraction",
    "selected_ids",
    "selected_atomic_numbers",
    "selected_formulas",
    "n_curves",
    "n_points",
    "valid_for_ranking",
    "metric_validity",
    "md_seed",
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


def _metric_values(
    task: str,
    result: Mapping[str, object],
    *,
    mode: object,
) -> list[tuple[str, object]]:
    """Suppress misleading canonical metrics for bounded Discovery artifacts."""
    metrics = result.get("metrics")
    if not isinstance(metrics, Mapping) or not metrics:
        return [("__status__", result.get("status"))]
    if task != "discovery" or mode == "full":
        return _flatten(metrics)

    coverage = result.get("coverage")
    coverage = coverage if isinstance(coverage, Mapping) else {}
    n_finite = coverage.get(
        "n_finite", coverage.get("actual_ids", coverage.get("n_present", "unknown"))
    )
    output: list[tuple[str, object]] = []
    for path, value in _flatten(metrics):
        metric_name = path.rsplit(".", maxsplit=1)[-1]
        if metric_name not in {"MAE", "RMSE", "R2"}:
            continue
        output.append((f"subset_{n_finite}.{metric_name}", value))
    return output or [("__status__", result.get("status"))]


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
    base_environment_hash = _environment_hash(runtime)
    repository = manifest.get("repository")
    repository = repository if isinstance(repository, Mapping) else {}
    source_state_hash = repository.get("source_state_hash")
    run_identity_hash = manifest_run_identity_hash(manifest)
    tasks = summary.get("tasks")
    if not isinstance(tasks, Mapping):
        raise TypeError("summary.tasks must be a mapping")
    rows: list[dict[str, object]] = []
    for task, raw_result in tasks.items():
        if not isinstance(raw_result, Mapping):
            continue
        coverage = raw_result.get("coverage")
        coverage = coverage if isinstance(coverage, Mapping) else {}
        n_expected = coverage.get(
            "n_expected", coverage.get("expected_ids", coverage.get("expected_systems"))
        )
        n_present = coverage.get(
            "n_present",
            coverage.get(
                "actual_ids",
                coverage.get("actual_systems", coverage.get("n_curves")),
            ),
        )
        n_finite = coverage.get("n_finite", n_present)
        coverage_fraction = (
            float(n_finite) / float(n_expected)
            if isinstance(n_finite, int | float)
            and isinstance(n_expected, int | float)
            and n_expected
            else None
        )
        selected_ids = coverage.get(
            "selected_ids", coverage.get("system_names", [])
        )
        selected_atomic_numbers = coverage.get("selected_atomic_numbers", [])
        selected_formulas = coverage.get("selected_formulas", [])
        values = _metric_values(task, raw_result, mode=manifest.get("mode"))
        tasks_config = configuration.get("tasks")
        md_config = (
            tasks_config.get("md") if isinstance(tasks_config, Mapping) else None
        )
        md_seed = md_config.get("seed") if isinstance(md_config, Mapping) else None
        valid_for_ranking = raw_result.get(
            "valid_for_ranking",
            manifest.get("mode") == "full"
            and raw_result.get("status") == "complete",
        )
        metric_validity = raw_result.get(
            "metric_validity",
            "official_evaluator" if valid_for_ranking else "diagnostic_only",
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
                    "comparison_scope": "all_current_runtime",
                    "derived_from_sha256": "",
                    "result_source": RESULT_SOURCE,
                    "run_id": manifest.get("run_id"),
                    "run_mode": manifest.get("mode"),
                    "checkpoint_sha256": checkpoint.get("sha256"),
                    "runtime_profile_hash": runtime.get("runtime_profile_hash"),
                    "base_environment_hash": base_environment_hash,
                    "model_runtime_profile_hash": runtime.get(
                        "runtime_profile_hash"
                    ),
                    "run_identity_hash": run_identity_hash,
                    "resolved_environment_hash": base_environment_hash,
                    "repository_commit": repository.get("commit"),
                    "source_state_hash": source_state_hash,
                    "hardware": hardware,
                    "dtype": configuration.get("dtype"),
                    "protocol_hash": protocol_hash,
                    "n_expected": n_expected,
                    "n_present": n_present,
                    "n_finite": n_finite,
                    "coverage_fraction": coverage_fraction,
                    "selected_ids": json.dumps(
                        selected_ids,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "selected_atomic_numbers": json.dumps(
                        selected_atomic_numbers,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "selected_formulas": json.dumps(
                        selected_formulas,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "n_curves": coverage.get("n_curves"),
                    "n_points": coverage.get("n_points"),
                    "valid_for_ranking": valid_for_ranking,
                    "metric_validity": metric_validity,
                    "md_seed": md_seed if task == "md" else None,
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
    current_path = output / "current_runtime_rerun_metrics.csv"
    _write_csv(current_path, all_rows)
    current_sha256 = sha256_file(current_path)
    controlled_model_keys = set(runs) & CONTROLLED_MACE_KEYS
    controlled_equal = (
        len(controlled_model_keys) >= 2
        and len({protocol_hashes[key] for key in controlled_model_keys}) == 1
    )
    controlled_rows = [
        {
            **row,
            "comparison_scope": "controlled_mace",
            "derived_from_sha256": current_sha256,
        }
        for row in all_rows
        if row["model_key"] in controlled_model_keys
    ]
    controlled_path = output / "controlled_mace_metrics.csv"
    _write_csv(
        controlled_path,
        controlled_rows if controlled_equal else [],
    )
    result = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "models": sorted(runs),
        "rows": len(all_rows),
        "controlled_rows": len(controlled_rows) if controlled_equal else 0,
        "controlled_protocol_equal": controlled_equal,
        "protocol_hashes": protocol_hashes,
        "current_runtime_csv_sha256": current_sha256,
        "controlled_mace_csv_sha256": sha256_file(controlled_path),
        "controlled_derived_from_sha256": current_sha256,
        "hash_hierarchy": {
            "base_environment_hash": (
                "Resolved current Python/package/hardware environment."
            ),
            "model_runtime_profile_hash": (
                "Model-specific runtime plus source/protocol identity."
            ),
            "run_identity_hash": (
                "Source state, checkpoint, effective config, runtime profile, and mode."
            ),
        },
    }
    atomic_write_json(str(output / "run_comparison.json"), result)
    return result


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
