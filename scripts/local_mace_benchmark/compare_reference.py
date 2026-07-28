"""Re-evaluate public model artifacts without modifying official model YAML."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from matbench_discovery.data import file_ref_name, file_ref_url
from matbench_discovery.enums import MbdKey, Model, TestSubset
from matbench_discovery.phonons.pipeline import atomic_write_json
from matbench_discovery.remote.fetch import maybe_auto_download_file
from scripts.local_mace_benchmark.provenance import sha256_file, utc_now

REFERENCE_TASKS: Final = ("discovery", "geo_opt", "kappa", "md", "diatomics")
DISCOVERY_COUNT_KEYS: Final = frozenset({"TP", "FP", "TN", "FN"})
DIATOMIC_METADATA_KEYS: Final = frozenset(
    {
        "pred_file",
        "hardware",
        "run_time_sec",
        "max_rss_gb",
        "max_gpu_mem_gb",
        "excluded_formula_reasons",
    }
)
COMPLETENESS_STATUSES: Final = frozenset({"pass", "fail", "not_verifiable"})


def aggregate_completeness(statuses: object) -> str:
    """Aggregate completeness without collapsing unknown coverage into failure."""
    values = tuple(map(str, statuses))
    if any(value not in COMPLETENESS_STATUSES for value in values):
        raise ValueError(f"Invalid completeness statuses: {values}")
    if "fail" in values:
        return "fail"
    if "not_verifiable" in values:
        return "not_verifiable"
    return "pass"


def _md5(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def _artifact_info(path: str | Path, reference: object) -> dict[str, object]:
    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    info: dict[str, object] = {
        "path": str(artifact),
        "size_bytes": artifact.stat().st_size,
        "sha256": sha256_file(artifact),
    }
    if isinstance(reference, dict):
        expected_size = reference.get("size")
        expected_md5 = reference.get("md5")
        if expected_size is not None:
            info["expected_size_bytes"] = expected_size
            info["size_matches"] = artifact.stat().st_size == expected_size
            if not info["size_matches"]:
                raise ValueError(
                    f"Artifact size mismatch for {artifact}: "
                    f"{artifact.stat().st_size} != {expected_size}"
                )
        if isinstance(expected_md5, str):
            actual_md5 = _md5(artifact)
            info["md5"] = actual_md5
            info["expected_md5"] = expected_md5
            info["md5_matches"] = actual_md5 == expected_md5
            if actual_md5 != expected_md5:
                raise ValueError(
                    f"Artifact MD5 mismatch for {artifact}: "
                    f"{actual_md5} != {expected_md5}"
                )
    declared_checks = [
        bool(info.get(key))
        for key in ("size_matches", "md5_matches")
        if key in info
    ]
    info["integrity_status"] = (
        "pass"
        if declared_checks and all(declared_checks)
        else "fail"
        if declared_checks
        else "not_verifiable"
    )
    return info


def _compare_mapping(
    expected: dict[str, object],
    actual: dict[str, object],
    *,
    atol: float,
    prefix: str = "",
) -> dict[str, object]:
    mismatches: list[dict[str, object]] = []
    expected_keys, actual_keys = set(expected), set(actual)
    mismatches.extend(
        {"path": f"{prefix}{key}", "reason": "missing_actual_key"}
        for key in sorted(expected_keys - actual_keys)
    )
    mismatches.extend(
        {"path": f"{prefix}{key}", "reason": "unexpected_actual_key"}
        for key in sorted(actual_keys - expected_keys)
    )
    checked = 0
    for key in sorted(expected_keys & actual_keys):
        path = f"{prefix}{key}"
        expected_value, actual_value = expected[key], actual[key]
        if isinstance(expected_value, dict) and isinstance(actual_value, dict):
            nested = _compare_mapping(
                expected_value, actual_value, atol=atol, prefix=f"{path}."
            )
            checked += int(nested["checked"])
            nested_mismatches = nested["mismatches"]
            if not isinstance(nested_mismatches, list):
                raise TypeError("nested mismatches must be a list")
            mismatches.extend(nested_mismatches)
            continue
        checked += 1
        if isinstance(expected_value, bool | int) or isinstance(
            actual_value, bool | int
        ):
            matches = type(expected_value) is type(actual_value) and (
                expected_value == actual_value
            )
        elif isinstance(expected_value, float) and isinstance(actual_value, float):
            matches = (
                math.isfinite(expected_value)
                and math.isfinite(actual_value)
                and math.isclose(
                    expected_value, actual_value, rel_tol=0.0, abs_tol=atol
                )
            )
        else:
            matches = (
                type(expected_value) is type(actual_value)
                and expected_value == actual_value
            )
        if not matches:
            mismatches.append(
                {
                    "path": path,
                    "reason": "value_mismatch",
                    "expected": expected_value,
                    "actual": actual_value,
                }
            )
    return {
        "status": "pass" if not mismatches else "fail",
        "checked": checked,
        "mismatches": mismatches,
    }


def _strict_result(
    comparison: dict[str, object],
    *,
    completeness_status: str,
    completeness_details: dict[str, object],
    protocol_conformance: str = "pass",
    **values: object,
) -> dict[str, object]:
    """Keep saved-metric parity independent from artifact completeness."""
    if completeness_status not in COMPLETENESS_STATUSES:
        raise ValueError(f"Invalid completeness status: {completeness_status}")
    metric_parity = str(comparison["status"])
    if protocol_conformance not in COMPLETENESS_STATUSES:
        raise ValueError(f"Invalid protocol conformance: {protocol_conformance}")
    strict_overall = aggregate_completeness(
        (metric_parity, completeness_status, protocol_conformance)
    )
    return {
        **comparison,
        **values,
        "status": strict_overall,
        "metric_parity": metric_parity,
        "strict_evaluation_coverage": completeness_status,
        "protocol_conformance": protocol_conformance,
        "strict_overall": strict_overall,
        "completeness_details": completeness_details,
    }


def _discovery(model: Model, *, atol: float) -> dict[str, object]:
    from matbench_discovery.data import df_wbm
    from matbench_discovery.metrics import discovery

    yaml_block = model.metrics["discovery"]
    path = Path(model.discovery_path)
    predictions_frame = pd.read_csv(path)
    required = {"material_id", "e_form_per_atom"}
    if missing := required - set(predictions_frame):
        raise ValueError(f"Discovery artifact missing columns: {sorted(missing)}")
    ids = predictions_frame["material_id"]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Discovery artifact has null or duplicate material IDs")
    predictions = predictions_frame.set_index("material_id")["e_form_per_atom"]
    expected_ids = set(map(str, df_wbm.index))
    actual_ids = set(map(str, predictions.index))
    missing_ids = sorted(expected_ids - actual_ids)
    unexpected_ids = sorted(actual_ids - expected_ids)
    reference, aligned, subsets = discovery.prepare_model_predictions(
        df_wbm, predictions
    )
    raw_metrics = discovery.calc_discovery_metrics(
        reference,
        aligned,
        subset_indices=subsets,
        uniq_proto_prevalence=discovery.wbm_uniq_proto_prevalence(),
    )
    actual = {
        str(subset): {
            **{
                key: (
                    int(value)
                    if key in DISCOVERY_COUNT_KEYS
                    else round(float(value), 3)
                )
                for key, value in metrics.items()
            },
            str(MbdKey.missing_preds): int(
                aligned.reindex(subsets[subset]).isna().sum()
            ),
        }
        for subset, metrics in raw_metrics.items()
    }
    expected = {
        subset: {key: value for key, value in values.items() if key != "pred_file"}
        for subset, values in yaml_block.items()
        if subset != "pred_file" and isinstance(values, dict)
    }
    comparison = _compare_mapping(expected, actual, atol=atol)
    full_index = subsets[TestSubset.full_test_set]
    full_true = reference.loc[full_index, MbdKey.each_true]
    full_pred = (
        full_true
        + aligned.loc[full_index]
        - reference.loc[full_index, MbdKey.e_form_dft]
    )
    evaluator_missing_mask = aligned.loc[full_index].isna()
    evaluator_missing_ids = list(map(str, full_index[evaluator_missing_mask]))
    missing_id_set = set(missing_ids)
    present_but_evaluator_masked_ids = sorted(
        set(evaluator_missing_ids) - missing_id_set
    )
    complete_case_metrics = discovery.stable_metrics(
        full_true.loc[~evaluator_missing_mask],
        full_pred.loc[~evaluator_missing_mask],
        fillna=False,
    )
    official_metrics = raw_metrics[TestSubset.full_test_set]
    from matbench_discovery import STABILITY_THRESHOLD

    imputed_true_stable = int(
        (full_true.loc[evaluator_missing_mask] <= STABILITY_THRESHOLD).sum()
    )
    imputed_true_unstable = int(
        (full_true.loc[evaluator_missing_mask] > STABILITY_THRESHOLD).sum()
    )
    n_expected = len(expected_ids)
    n_present = len(expected_ids & actual_ids)
    n_finite = int((~evaluator_missing_mask).sum())
    raw_prediction_values = pd.to_numeric(predictions, errors="coerce")
    raw_finite = bool(np.isfinite(raw_prediction_values.to_numpy()).all())
    artifact = _artifact_info(path, yaml_block["pred_file"])
    declared_integrity = str(artifact["integrity_status"])
    classification_policy = (
        "The official evaluator reindexes predictions to canonical IDs and maps "
        "absent/NaN predictions to the unstable class for classification only. "
        "Those outcomes are evaluator-imputed, not model-generated predictions."
    )
    completeness = {
        "schema": "pass",
        "declared_artifact_integrity": declared_integrity,
        "raw_prediction_id_coverage": (
            "pass" if not missing_ids and not unexpected_ids else "fail"
        ),
        "analysis_eligible_coverage": "not_applicable",
        "finite_metric_coverage": "pass" if n_finite == n_expected else "fail",
        "raw_prediction_values_finite": "pass" if raw_finite else "fail",
        "canonical_absent_count": len(missing_ids),
        "canonical_absent_ids": missing_ids,
        "unexpected_count": len(unexpected_ids),
        "unexpected_ids": unexpected_ids,
        "present_but_evaluator_masked_count": len(
            present_but_evaluator_masked_ids
        ),
        "present_but_evaluator_masked_ids": present_but_evaluator_masked_ids,
        "evaluator_missing_count": len(evaluator_missing_ids),
        "evaluator_missing_ids": evaluator_missing_ids,
        "missing_reason_verifiable_from_artifact": False,
    }
    return _strict_result(
        comparison,
        completeness_status=(
            "pass"
            if not missing_ids
            and not unexpected_ids
            and raw_finite
            and n_finite == n_expected
            and declared_integrity == "pass"
            else "fail"
        ),
        completeness_details=completeness,
        artifact=artifact,
        material_ids=len(predictions),
        coverage={
            "n_expected": n_expected,
            "n_present": n_present,
            "n_finite": n_finite,
            "present_fraction": n_present / n_expected,
            "finite_fraction": n_finite / n_expected,
            "canonical_absent_count": len(missing_ids),
            "present_but_evaluator_masked_count": len(
                present_but_evaluator_masked_ids
            ),
            "evaluator_missing_count": len(evaluator_missing_ids),
            "unexpected_count": len(unexpected_ids),
            "classification_policy": classification_policy,
            "regression_policy": (
                "MAE/RMSE/R2 exclude evaluator-missing rows and use n_finite rows."
            ),
            "evaluator_imputed_classification_contributions": {
                "false_negative": imputed_true_stable,
                "true_negative": imputed_true_unstable,
                "interpretation": (
                    "Contributions caused by the evaluator's missing-value policy; "
                    "not model-generated unstable predictions."
                ),
            },
            "complete_case_classification_sensitivity": {
                "metric_validity": "sensitivity_only_not_leaderboard",
                "n_complete_cases": n_finite,
                "official_F1_with_evaluator_imputation": float(
                    official_metrics["F1"]
                ),
                "complete_case_F1": float(complete_case_metrics["F1"]),
                "F1_delta_complete_case_minus_official": float(
                    complete_case_metrics["F1"] - official_metrics["F1"]
                ),
            },
        },
        actual_metrics=actual,
    )


def _fetch_analysis(model: Model, block: dict[str, object]) -> Path:
    reference = block.get("analysis_file")
    name = file_ref_name(reference)
    if name is None:
        raise ValueError(f"Missing analysis_file for {model.name}")
    path = Path(name)
    if not path.is_absolute():
        from matbench_discovery import ROOT

        path = Path(ROOT) / path
    if url := file_ref_url(reference):
        md5 = reference.get("md5") if isinstance(reference, dict) else None
        maybe_auto_download_file(url, str(path), label=model.label, md5=md5)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _geo_opt(model: Model, *, atol: float) -> dict[str, object]:
    from pymatviz.enums import Key

    from matbench_discovery.metrics.geo_opt import calc_geo_opt_metrics

    yaml_block = model.metrics["geo_opt"]
    expected: dict[str, object] = {}
    actual: dict[str, object] = {}
    artifacts: list[dict[str, object]] = []
    for symprec, block_value in yaml_block.items():
        if not symprec.startswith("symprec="):
            continue
        if not isinstance(block_value, dict):
            raise TypeError(f"metrics.geo_opt.{symprec} must be a mapping")
        path = _fetch_analysis(model, block_value)
        raw = calc_geo_opt_metrics(pd.read_csv(path))
        actual[symprec] = {
            str(Key.rmsd): round(float(raw[MbdKey.structure_rmsd_vs_dft]), 4),
            str(Key.n_sym_ops_mae): round(float(raw[Key.n_sym_ops_mae]), 4),
            str(Key.symmetry_decrease): round(float(raw[Key.symmetry_decrease]), 4),
            str(Key.symmetry_match): round(float(raw[Key.symmetry_match]), 4),
            str(Key.symmetry_increase): round(float(raw[Key.symmetry_increase]), 4),
            str(Key.n_structures): int(raw[Key.n_structures]),
        }
        expected[symprec] = {
            key: value for key, value in block_value.items() if key != "analysis_file"
        }
        artifacts.append(_artifact_info(path, block_value["analysis_file"]))
    comparison = _compare_mapping(expected, actual, atol=atol)
    expected_blocks = sum(str(key).startswith("symprec=") for key in yaml_block)
    finite_values = all(
        math.isfinite(value)
        for metrics in actual.values()
        if isinstance(metrics, dict)
        for value in metrics.values()
        if isinstance(value, float)
    )
    complete = len(artifacts) == expected_blocks and finite_values
    declared_integrity = aggregate_completeness(
        artifact["integrity_status"] for artifact in artifacts
    )
    return _strict_result(
        comparison,
        completeness_status=(
            "not_verifiable"
            if complete and declared_integrity == "pass"
            else "fail"
        ),
        completeness_details={
            "schema": "pass",
            "declared_artifact_integrity": declared_integrity,
            "raw_prediction_id_coverage": "not_verifiable",
            "analysis_eligible_coverage": "not_verifiable",
            "finite_metric_coverage": "pass" if finite_values else "fail",
            "declared_analysis_artifacts": expected_blocks,
            "validated_analysis_artifacts": len(artifacts),
            "interpretation": (
                "The public analysis CSV schema, declared checksum/size, and finite "
                "metrics were validated. Raw relaxed-structure IDs and the analysis "
                "eligibility rule are not available from this artifact, so canonical "
                "coverage is not verifiable."
            ),
        },
        artifacts=artifacts,
        actual_metrics=actual,
    )


def _kappa(model: Model, *, atol: float) -> dict[str, object]:
    from matbench_discovery.metrics.phonons import evaluate_kappa_predictions
    from matbench_discovery.phonons import read_kappa_json

    yaml_block = model.metrics["phonons"]["kappa_103"]
    path_value = model.kappa_103_path
    if path_value is None:
        raise ValueError(f"{model.name} has no kappa artifact")
    path = Path(path_value)
    predictions = read_kappa_json(str(path))
    from matbench_discovery.enums import DataFiles

    reference = read_kappa_json(DataFiles.phonondb_pbe_103_kappa_no_nac.path)
    exact_ids = predictions.index.is_unique and set(predictions.index) == set(
        reference.index
    )
    raw = evaluate_kappa_predictions(predictions)
    key_map = {
        "κ_SRME": "srme",
        "κ_SRE": "sre",
        "κ_SRD": "srd",
        "κ_failure_rate": "failure_rate",
        "imaginary_mode_rate": "imaginary_mode_rate",
        "spectrum_w1": "spectrum_w1",
    }
    actual = {
        yaml_key: None if raw[metric_key] is None else round(raw[metric_key], 4)
        for yaml_key, metric_key in key_map.items()
    }
    expected = {key: yaml_block[key] for key in key_map}
    comparison = _compare_mapping(expected, actual, atol=atol)
    finite_values = all(value is None or math.isfinite(value) for value in raw.values())
    artifact = _artifact_info(path, yaml_block["pred_file"])
    declared_integrity = str(artifact["integrity_status"])
    return _strict_result(
        comparison,
        completeness_status=(
            "pass"
            if exact_ids and finite_values and declared_integrity == "pass"
            else "fail"
        ),
        completeness_details={
            "schema": "pass",
            "declared_artifact_integrity": declared_integrity,
            "raw_prediction_id_coverage": "pass" if exact_ids else "fail",
            "analysis_eligible_coverage": "not_applicable",
            "finite_metric_coverage": "pass" if finite_values else "fail",
            "expected_ids": len(reference),
            "actual_ids": len(predictions),
        },
        artifact=artifact,
        material_ids=len(predictions),
        actual_metrics=actual,
    )


def _md(model: Model, *, atol: float) -> dict[str, object]:
    from matbench_discovery.metrics import md as md_metrics

    yaml_block = model.metrics["md"]
    path_value = model.md_path
    if path_value is None:
        raise ValueError(f"{model.name} has no MD artifact")
    path = Path(path_value)
    frame = pd.read_csv(path)
    if "system" in frame:
        frame = frame.set_index("system")
    if frame.index.has_duplicates:
        raise ValueError("MD artifact contains duplicate systems")
    raw = md_metrics.calc_md_metrics(frame)
    actual = {
        key: (
            int(value)
            if key == "n_systems"
            else value
            if isinstance(value, str)
            else round(float(value), 4)
        )
        for key, value in raw.items()
    }
    expected = {key: yaml_block[key] for key in actual}
    if int(expected.get("n_systems", -1)) != len(frame):
        raise ValueError("MD YAML n_systems does not match the public artifact")
    comparison = _compare_mapping(expected, actual, atol=atol)
    numeric = frame.select_dtypes(include="number")
    pressure_columns = [
        column for column in numeric if str(column).startswith("pressure_")
    ]
    required_numeric = numeric.drop(columns=pressure_columns)
    finite_required = bool(np.isfinite(required_numeric.to_numpy()).all())
    finite_defined_pressure = all(
        np.isfinite(numeric[column].dropna().to_numpy()).all()
        for column in pressure_columns
    )
    # MD explicitly emits NaN pressure metrics when a reference or prediction
    # trajectory has no stress. Those protocol-defined inapplicable cells are not
    # failed predictions and are excluded by the official aggregate helper.
    finite_values = finite_required and finite_defined_pressure
    undefined_pressure_values = int(numeric[pressure_columns].isna().sum().sum())
    expected_n = int(expected.get("n_systems", -1))
    complete = len(frame) == expected_n and frame.index.is_unique and finite_values
    artifact = _artifact_info(path, yaml_block["pred_file"])
    declared_integrity = str(artifact["integrity_status"])
    return _strict_result(
        comparison,
        completeness_status=(
            "pass" if complete and declared_integrity == "pass" else "fail"
        ),
        completeness_details={
            "schema": "pass",
            "declared_artifact_integrity": declared_integrity,
            "raw_prediction_id_coverage": (
                "pass" if len(frame) == expected_n and frame.index.is_unique else "fail"
            ),
            "analysis_eligible_coverage": "not_applicable",
            "finite_metric_coverage": "pass" if finite_values else "fail",
            "expected_systems": expected_n,
            "actual_systems": len(frame),
            "unique_systems": bool(frame.index.is_unique),
            "protocol_defined_undefined_pressure_values": undefined_pressure_values,
        },
        artifact=artifact,
        systems=len(frame),
        actual_metrics=actual,
    )


def _model_metric_path(model: Model, task: str) -> tuple[Path, object]:
    from matbench_discovery import ROOT

    block = model.metrics[task]
    reference = block["pred_file"]
    name = file_ref_name(reference)
    if name is None:
        raise ValueError(f"{model.name} metrics.{task}.pred_file is invalid")
    path = Path(ROOT) / name
    if url := file_ref_url(reference):
        md5 = reference.get("md5") if isinstance(reference, dict) else None
        maybe_auto_download_file(url, str(path), label=model.label, md5=md5)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path, reference


def _diatomics(model: Model, *, atol: float) -> dict[str, object]:
    from matbench_discovery.metrics import diatomics
    from matbench_discovery.metrics.diatomics.exclusions import drop_metric_exclusions

    yaml_block = model.metrics["diatomics"]
    path, reference = _model_metric_path(model, "diatomics")
    with gzip.open(path, mode="rt", encoding="utf-8") as file:
        raw = json.load(file)
    curves = diatomics.DiatomicCurves.from_dict(raw)
    metrics = diatomics.calc_diatomic_metrics(
        ref_curves=diatomics.load_dft_reference_curves("PBE"),
        pred_curves=curves,
        interpolate=200,
    )
    metrics = drop_metric_exclusions(model.name, metrics)
    actual = diatomics.summarize_diatomic_metrics(metrics)
    expected = {
        key: value
        for key, value in yaml_block.items()
        if key not in DIATOMIC_METADATA_KEYS
    }
    comparison = _compare_mapping(expected, actual, atol=atol)
    finite_values = all(
        math.isfinite(float(value))
        for value in actual.values()
        if isinstance(value, int | float)
    )
    complete = len(curves.homo_nuclear) > 0 and finite_values
    artifact = _artifact_info(path, reference)
    declared_integrity = str(artifact["integrity_status"])
    return _strict_result(
        comparison,
        completeness_status=(
            "pass" if complete and declared_integrity == "pass" else "fail"
        ),
        completeness_details={
            "schema": "pass",
            "declared_artifact_integrity": declared_integrity,
            "raw_prediction_id_coverage": "not_verifiable",
            "analysis_eligible_coverage": "pass",
            "finite_metric_coverage": "pass" if finite_values else "fail",
            "homonuclear_curves": len(curves.homo_nuclear),
        },
        artifact=artifact,
        curves=len(curves.homo_nuclear),
        scored_elements=len(metrics),
        actual_metrics=actual,
    )


def render_markdown(report: dict[str, object]) -> str:
    """Render a compact report suitable for review and source control."""
    lines = [
        "# Reference artifact reproduction",
        "",
        f"- Model: `{report['model']}`",
        f"- Generated: `{report['generated_at']}`",
        f"- Overall status: `{report['status']}`",
        (
            "- Evaluation path: official public evaluator functions; "
            "model YAML was read-only"
        ),
        "",
    ]
    tasks = report["tasks"]
    if not isinstance(tasks, dict):
        raise TypeError("report.tasks must be a mapping")
    for task, result in tasks.items():
        if not isinstance(result, dict):
            raise TypeError(f"report task {task!r} must be a mapping")
        lines.extend((f"## {task}", "", f"Status: `{result.get('status')}`", ""))
        if error := result.get("error"):
            lines.extend((f"Error: `{error}`", ""))
        mismatches = result.get("mismatches")
        if isinstance(mismatches, list) and mismatches:
            lines.extend(("```json", json.dumps(mismatches, indent=2, sort_keys=True)))
            lines.extend(("```", ""))
    return "\n".join(lines)


def compare_reference(
    model_ref: str,
    *,
    tasks: tuple[str, ...] = REFERENCE_TASKS,
    atol: float = 1e-12,
) -> dict[str, object]:
    """Download as needed, evaluate each public artifact, and compare saved metrics."""
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and non-negative")
    model = Model.from_ref(model_ref)
    evaluators = {
        "discovery": _discovery,
        "geo_opt": _geo_opt,
        "kappa": _kappa,
        "md": _md,
        "diatomics": _diatomics,
    }
    task_results: dict[str, dict[str, object]] = {}
    for task in tasks:
        try:
            task_results[task] = evaluators[task](model, atol=atol)
        except (
            FileNotFoundError,
            ImportError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
        ) as exc:
            task_results[task] = {
                "status": "fail",
                "metric_parity": "fail",
                "strict_evaluation_coverage": "fail",
                "protocol_conformance": "fail",
                "strict_overall": "fail",
                "error": f"{type(exc).__name__}: {exc}",
                "mismatches": [],
            }
    metric_parity = (
        "pass"
        if all(result["metric_parity"] == "pass" for result in task_results.values())
        else "fail"
    )
    strict_evaluation_coverage = aggregate_completeness(
        result["strict_evaluation_coverage"] for result in task_results.values()
    )
    protocol_conformance = aggregate_completeness(
        result["protocol_conformance"] for result in task_results.values()
    )
    strict_overall = aggregate_completeness(
        (metric_parity, strict_evaluation_coverage, protocol_conformance)
    )
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "model": model.name,
        "model_key": model.key,
        "status": strict_overall,
        "metric_parity": metric_parity,
        "strict_evaluation_coverage": strict_evaluation_coverage,
        "protocol_conformance": protocol_conformance,
        "strict_overall": strict_overall,
        "result_source": "official_artifact_current_evaluator",
        "protocol_source": "model_yaml",
        "float_absolute_tolerance": atol,
        "tasks": task_results,
    }


def main(raw_args: list[str] | None = None) -> int:
    """CLI entry point; never invokes an ingestion/YAML-writing script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="mace-mp-0")
    parser.add_argument(
        "--tasks", nargs="+", choices=REFERENCE_TASKS, default=REFERENCE_TASKS
    )
    parser.add_argument("--atol", type=float, default=1e-12)
    parser.add_argument(
        "--json-out", default="reports/01-reference-artifact-reproduction.json"
    )
    parser.add_argument(
        "--markdown-out", default="reports/01-reference-artifact-reproduction.md"
    )
    args = parser.parse_args(raw_args)
    report = compare_reference(args.model, tasks=tuple(args.tasks), atol=args.atol)
    json_path = Path(args.json_out).resolve()
    markdown_path = Path(args.markdown_out).resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(json_path), report)
    temporary_markdown = markdown_path.with_suffix(".md.tmp")
    temporary_markdown.write_text(render_markdown(report), encoding="utf-8")
    temporary_markdown.replace(markdown_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
