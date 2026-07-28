"""Aggregate local-run artifacts through Matbench Discovery evaluators."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from matbench_discovery.phonons.pipeline import atomic_write_json

if TYPE_CHECKING:
    from collections.abc import Callable


class EvaluationError(ValueError):
    """Raised when run artifacts are missing, ambiguous, or malformed."""


def _single_artifact(task_dir: Path, pattern: str) -> Path:
    paths = sorted(path for path in task_dir.rglob(pattern) if path.is_file())
    if not paths:
        raise EvaluationError(f"No artifact matching {pattern!r} under {task_dir}")
    if len(paths) > 1:
        raise EvaluationError(
            f"Multiple artifacts matching {pattern!r} under {task_dir}: {paths}"
        )
    return paths[0]


def _artifact(path: Path) -> dict[str, object]:
    from scripts.local_mace_benchmark.provenance import sha256_file

    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def evaluate_discovery(task_dir: Path, *, full_coverage: bool) -> dict[str, object]:
    """Evaluate a discovery CSV using the canonical WBM alignment and metrics."""
    from matbench_discovery.data import df_wbm
    from matbench_discovery.enums import MbdKey
    from matbench_discovery.metrics import discovery

    path = _single_artifact(task_dir, "*-discovery.csv.gz")
    frame = pd.read_csv(path)
    required = {"material_id", "e_form_per_atom"}
    if missing := required - set(frame):
        raise EvaluationError(f"Discovery artifact missing columns: {sorted(missing)}")
    if frame["material_id"].isna().any():
        raise EvaluationError("Discovery artifact contains null material IDs")
    if frame["material_id"].duplicated().any():
        raise EvaluationError("Discovery artifact contains duplicate material IDs")
    predictions = frame.set_index("material_id")["e_form_per_atom"]
    expected_ids = set(map(str, df_wbm.index))
    actual_ids = set(map(str, predictions.index))
    coverage_exact = actual_ids == expected_ids

    metric_reference, model_predictions, subset_indices = (
        discovery.prepare_model_predictions(df_wbm, predictions)
    )
    evaluator_missing = model_predictions.isna()
    evaluator_missing_ids = set(map(str, model_predictions.index[evaluator_missing]))
    canonical_absent_ids = expected_ids - actual_ids
    present_but_evaluator_masked_ids = evaluator_missing_ids - canonical_absent_ids
    n_expected = len(expected_ids)
    n_present = len(expected_ids & actual_ids)
    n_finite = int((~evaluator_missing).sum())
    valid_for_ranking = bool(full_coverage and coverage_exact)
    if valid_for_ranking:
        metrics_by_subset = discovery.calc_discovery_metrics(
            metric_reference,
            model_predictions,
            subset_indices=subset_indices,
            uniq_proto_prevalence=discovery.wbm_uniq_proto_prevalence(),
        )
        metrics = {
            str(subset): {
                **{
                    key: (
                        int(value)
                        if key in {"TP", "FP", "TN", "FN"}
                        else round(float(value), 3)
                    )
                    for key, value in values.items()
                },
                str(MbdKey.missing_preds): int(
                    model_predictions.reindex(subset_indices[subset]).isna().sum()
                ),
            }
            for subset, values in metrics_by_subset.items()
        }
        metric_validity = "official_evaluator"
    else:
        each_true = metric_reference.loc[~evaluator_missing, MbdKey.each_true]
        each_pred = (
            each_true
            + model_predictions.loc[~evaluator_missing]
            - metric_reference.loc[~evaluator_missing, MbdKey.e_form_dft]
        )
        diagnostic = discovery.stable_metrics(each_true, each_pred, fillna=False)
        metrics = {
            f"subset_{n_finite}": {
                key: (
                    round(float(diagnostic[key]), 3)
                    if math.isfinite(float(diagnostic[key]))
                    else None
                )
                for key in ("MAE", "RMSE", "R2")
            }
        }
        metric_validity = "diagnostic_only"
    return {
        "status": "complete" if valid_for_ranking else "bounded_or_incomplete",
        "valid_for_ranking": valid_for_ranking,
        "metric_validity": metric_validity,
        "coverage": {
            "n_expected": n_expected,
            "n_present": n_present,
            "n_finite": n_finite,
            "present_fraction": n_present / n_expected,
            "finite_fraction": n_finite / n_expected,
            "exact_id_set": coverage_exact,
            "canonical_absent_count": len(canonical_absent_ids),
            "present_but_evaluator_masked_count": len(
                present_but_evaluator_masked_ids
            ),
            "evaluator_missing_count": len(evaluator_missing_ids),
            "unexpected_count": len(actual_ids - expected_ids),
            "selected_ids": list(map(str, predictions.index)),
            "classification_policy": (
                "Canonical classification metrics are emitted only for a full-mode "
                "artifact with the exact canonical ID set. The official evaluator "
                "maps absent/NaN values to unstable; such outcomes are evaluator-"
                "imputed, not model predictions."
            ),
            "regression_policy": (
                "Bounded artifacts emit only subset_N MAE/RMSE/R2 diagnostics over "
                "finite rows and are invalid for ranking."
            ),
        },
        "artifact": _artifact(path),
        "metrics": metrics,
    }


def evaluate_geo_opt(task_dir: Path) -> dict[str, object]:
    """Evaluate existing official geo-opt analysis CSVs, without redoing analysis."""
    from matbench_discovery.metrics.geo_opt import calc_geo_opt_metrics

    structure_paths = sorted(task_dir.rglob("*-geo-opt.jsonl.gz"))
    analysis_paths = sorted(task_dir.rglob("*-geo-opt-symprec=*.csv.gz"))
    result: dict[str, object] = {
        "status": "analysis_required" if not analysis_paths else "complete",
        "artifacts": [_artifact(path) for path in structure_paths],
        "analysis_artifacts": [_artifact(path) for path in analysis_paths],
        "metrics": {},
    }
    if analysis_paths:
        result["metrics"] = {
            path.name: calc_geo_opt_metrics(pd.read_csv(path))
            for path in analysis_paths
        }
    else:
        result["reason"] = (
            "Run scripts/analyze_geo_opt.py on the relaxed-structure artifact; "
            "the wrapper does not duplicate upstream symmetry analysis."
        )
    return result


def evaluate_kappa(task_dir: Path, *, full_coverage: bool) -> dict[str, object]:
    """Evaluate a complete 103-ID kappa artifact through the official evaluator."""
    from matbench_discovery.enums import DataFiles
    from matbench_discovery.metrics.phonons import evaluate_kappa_predictions
    from matbench_discovery.phonons import read_kappa_json

    path = _single_artifact(task_dir, "*-phonons-kappa-103.json.gz")
    predictions = read_kappa_json(str(path))
    reference = read_kappa_json(DataFiles.phonondb_pbe_103_kappa_no_nac.path)
    exact_ids = predictions.index.is_unique and set(predictions.index) == set(
        reference.index
    )
    metrics = evaluate_kappa_predictions(predictions) if exact_ids else {}
    return {
        "status": "complete"
        if full_coverage and exact_ids
        else "bounded_or_incomplete",
        "coverage": {
            "expected_ids": len(reference),
            "actual_ids": len(predictions),
            "exact_id_set": exact_ids,
            "selected_ids": list(map(str, predictions.index)),
        },
        "artifact": _artifact(path),
        "metrics": metrics,
    }


def evaluate_md(
    task_dir: Path, *, profile_model_key: str, full_coverage: bool
) -> dict[str, object]:
    """Aggregate per-system MD CSVs with the official public metrics helper."""
    from matbench_discovery.enums import Model
    from matbench_discovery.metrics import md as md_metrics

    paths = sorted(task_dir.rglob("*-md-metrics*.csv.gz"))
    if not paths:
        raise EvaluationError(f"No MD metrics CSV under {task_dir}")
    frames = [pd.read_csv(path) for path in paths]
    combined = md_metrics.combine_per_system_metrics(frames)
    metrics = md_metrics.calc_md_metrics(combined)
    profile = Model.from_ref(profile_model_key)
    expected_n = int((profile.metrics.get("md") or {}).get("n_systems", 17))
    return {
        "status": (
            "complete"
            if full_coverage and len(combined) == expected_n
            else "bounded_or_incomplete"
        ),
        "coverage": {
            "expected_systems": expected_n,
            "actual_systems": len(combined),
            "system_names": list(map(str, combined.index)),
        },
        "artifacts": [_artifact(path) for path in paths],
        "metrics": metrics,
    }


def evaluate_diatomics(
    task_dir: Path, *, profile_model_key: str, full_coverage: bool
) -> dict[str, object]:
    """Evaluate diatomic curves with official references, exclusions, and aggregate."""
    from matbench_discovery.metrics import diatomics
    from matbench_discovery.metrics.diatomics.exclusions import drop_metric_exclusions

    path = _single_artifact(task_dir, "*-diatomics.json.gz")
    with gzip.open(path, mode="rt", encoding="utf-8") as file:
        raw = json.load(file)
    curves = diatomics.DiatomicCurves.from_dict(raw)
    per_element = diatomics.calc_diatomic_metrics(
        ref_curves=diatomics.load_dft_reference_curves("PBE"),
        pred_curves=curves,
        interpolate=200,
    )
    per_element = drop_metric_exclusions(profile_model_key, per_element)
    metrics = diatomics.summarize_diatomic_metrics(per_element)
    n_curves = len(curves.homo_nuclear)
    from ase.data import atomic_numbers

    selected_elements = sorted(
        map(str, curves.homo_nuclear),
        key=lambda value: atomic_numbers[value.split("-", maxsplit=1)[0]],
    )
    selected_formulas = [
        value if "-" in value else f"{value}-{value}" for value in selected_elements
    ]
    selected_atomic_numbers = sorted(
        {
            atomic_numbers[value.split("-", maxsplit=1)[0]]
            for value in selected_elements
        }
    )
    distances = raw.get("distances")
    n_points = len(distances) if isinstance(distances, list) else None
    return {
        "status": "complete" if full_coverage else "bounded_or_incomplete",
        "coverage": {
            "raw_homonuclear_curves": n_curves,
            "scored_elements": len(per_element),
            "n_expected": 92 if full_coverage else None,
            "n_present": n_curves,
            "n_curves": n_curves,
            "n_points": n_points,
            "selected_atomic_numbers": selected_atomic_numbers,
            "selected_formulas": selected_formulas,
        },
        "artifact": _artifact(path),
        "metrics": metrics,
    }


def _error_result(exc: Exception) -> dict[str, object]:
    return {"status": "not_evaluated", "reason": f"{type(exc).__name__}: {exc}"}


def render_summary_markdown(summary: dict[str, object]) -> str:
    """Render a concise human-readable companion to summary.json."""
    lines = [
        "# Local MACE benchmark summary",
        "",
        f"- Run mode: `{summary['mode']}`",
        f"- Profile model: `{summary['profile_model_key']}`",
        "- Cross-task aggregate: `not_defined_by_upstream`",
        "",
        "## Tasks",
        "",
    ]
    tasks = summary["tasks"]
    if not isinstance(tasks, dict):
        raise TypeError("summary.tasks must be a mapping")
    for task, result in tasks.items():
        if not isinstance(result, dict):
            raise TypeError(f"summary task {task!r} must be a mapping")
        lines.extend((f"### {task}", "", f"Status: `{result.get('status')}`", ""))
        if reason := result.get("reason"):
            lines.extend((f"Reason: {reason}", ""))
        metrics = result.get("metrics")
        if isinstance(metrics, dict) and metrics:
            lines.extend(("```json", json.dumps(metrics, indent=2, sort_keys=True)))
            lines.extend(("```", ""))
    return "\n".join(lines)


def evaluate_run(
    run_dir: str | Path,
    *,
    profile_model_key: str,
    mode: str,
    enabled_tasks: tuple[str, ...],
) -> dict[str, object]:
    """Evaluate all available task artifacts and atomically write both summaries."""
    from scripts.local_mace_benchmark.provenance import utc_now

    resolved_run_dir = Path(run_dir).resolve()
    manifest_path = resolved_run_dir / "manifest.json"
    manifest: dict[str, object] = {}
    try:
        loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded_manifest, dict):
            manifest = loaded_manifest
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass
    scientific_gate_report = manifest.get("scientific_gate_report")
    scientific_full_publishable = bool(
        isinstance(scientific_gate_report, dict)
        and scientific_gate_report.get("scientific_full_publishable") is True
    )
    scientific_output_mode = str(
        manifest.get(
            "scientific_output_mode",
            (
                "evidence_bound"
                if mode == "full" and scientific_full_publishable
                else "diagnostic_only_unvalidated_full"
                if mode == "full"
                else "diagnostic_only_bounded"
            ),
        )
    )
    full_coverage = mode == "full"
    evaluators: dict[str, Callable[[], dict[str, object]]] = {
        "discovery": lambda: evaluate_discovery(
            resolved_run_dir / "discovery", full_coverage=full_coverage
        ),
        "kappa": lambda: evaluate_kappa(
            resolved_run_dir / "kappa", full_coverage=full_coverage
        ),
        "md": lambda: evaluate_md(
            resolved_run_dir / "md",
            profile_model_key=profile_model_key,
            full_coverage=full_coverage,
        ),
        "diatomics": lambda: evaluate_diatomics(
            resolved_run_dir / "diatomics",
            profile_model_key=profile_model_key,
            full_coverage=full_coverage,
        ),
    }
    tasks: dict[str, dict[str, object]] = {}
    for task in enabled_tasks:
        try:
            tasks[task] = evaluators[task]()
        except (
            EvaluationError,
            FileNotFoundError,
            ImportError,
            OSError,
            TypeError,
            ValueError,
        ) as exc:
            tasks[task] = _error_result(exc)
        if task == "discovery":
            try:
                geo_opt_dir = resolved_run_dir / "geo-opt"
                if not geo_opt_dir.is_dir():
                    geo_opt_dir = resolved_run_dir / "discovery"
                tasks["geo_opt"] = evaluate_geo_opt(geo_opt_dir)
            except (
                EvaluationError,
                FileNotFoundError,
                ImportError,
                OSError,
                TypeError,
                ValueError,
            ) as exc:
                tasks["geo_opt"] = _error_result(exc)
    if mode == "full" and not scientific_full_publishable:
        for result in tasks.values():
            result["scientific_publishable"] = False
        discovery = tasks.get("discovery")
        if isinstance(discovery, dict):
            discovery["valid_for_ranking"] = False
            discovery["metric_validity"] = "diagnostic_only_unvalidated_full"
    summary: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "mode": mode,
        "profile_model_key": profile_model_key,
        "scientific_output_mode": scientific_output_mode,
        "aggregate_status": "not_defined_by_upstream",
        "tasks": tasks,
    }
    families = (
        scientific_gate_report.get("metric_family_gate_requirements")
        if isinstance(scientific_gate_report, dict)
        else {}
    )
    summary["metric_publication_policy"] = {
        "mode": (
            "evidence_bound_all_or_nothing"
            if mode == "full" and scientific_full_publishable
            else scientific_output_mode
        ),
        "partial_metric_family_results": False,
        "metric_families": families if mode == "full" else {
            key: {**value, "publishable": False}
            for key, value in families.items()
            if isinstance(value, dict)
        },
    }
    atomic_write_json(str(resolved_run_dir / "summary.json"), summary)
    markdown_path = resolved_run_dir / "summary.md"
    temporary_path = markdown_path.with_suffix(".md.tmp")
    temporary_path.write_text(render_summary_markdown(summary), encoding="utf-8")
    temporary_path.replace(markdown_path)
    return summary


def main(raw_args: list[str] | None = None) -> int:
    """Standalone score-only entry point for completed wrapper run directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--profile-model", default="mace-mp-0")
    parser.add_argument("--mode", choices=("dry-run", "subset", "full"), default="full")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=("discovery", "kappa", "md", "diatomics"),
        default=("discovery", "kappa", "md", "diatomics"),
    )
    args = parser.parse_args(raw_args)
    evaluate_run(
        args.run_dir,
        profile_model_key=args.profile_model,
        mode=args.mode,
        enabled_tasks=tuple(args.tasks),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
