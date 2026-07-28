"""Re-evaluate selected official artifacts and build source-labeled comparisons."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from matbench_discovery.enums import Model
from matbench_discovery.phonons.pipeline import atomic_write_json
from scripts.local_mace_benchmark.compare_reference import (
    aggregate_completeness,
    compare_reference,
)
from scripts.local_mace_benchmark.inventory import SELECTED_OAM_KEYS
from scripts.local_mace_benchmark.provenance import utc_now

REFERENCE_MACE_KEYS: Final = ("mace-mp-0", "mace-mpa-0")
RESULT_SOURCE: Final = "official_artifact_current_evaluator"
PROTOCOL_SOURCE: Final = "model_yaml"
CSV_FIELDS: Final = (
    "model_key",
    "model_name",
    "task",
    "metric_path",
    "value",
    "result_source",
    "protocol_source",
    "metric_parity",
    "strict_evaluation_coverage",
    "protocol_conformance",
    "strict_overall",
    "declared_artifact_integrity",
    "raw_prediction_id_coverage",
    "analysis_eligible_coverage",
    "finite_metric_coverage",
    "n_expected",
    "n_present",
    "n_finite",
    "present_fraction",
    "finite_fraction",
    "canonical_absent_count",
    "present_but_evaluator_masked_count",
    "evaluator_missing_count",
    "metric_validity",
)


def declared_artifact_tasks(model: Model) -> tuple[str, ...]:
    """Return only task sections with a public artifact declared in the model card."""
    metrics = model.metrics
    tasks = []
    if isinstance(metrics.get("discovery"), Mapping):
        tasks.append("discovery")
    if isinstance(metrics.get("geo_opt"), Mapping):
        tasks.append("geo_opt")
    phonons = metrics.get("phonons")
    if isinstance(phonons, Mapping) and isinstance(phonons.get("kappa_103"), Mapping):
        tasks.append("kappa")
    tasks.extend(
        task for task in ("md", "diatomics") if isinstance(metrics.get(task), Mapping)
    )
    return tuple(tasks)


def _flatten_metrics(value: object, *, prefix: str = "") -> list[tuple[str, object]]:
    if isinstance(value, Mapping):
        flattened = []
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            flattened.extend(_flatten_metrics(child, prefix=path))
        return flattened
    return [(prefix, value)]


def _metric_rows(report: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    tasks = report.get("tasks")
    if not isinstance(tasks, Mapping):
        raise TypeError("artifact report tasks must be a mapping")
    for task, raw_result in tasks.items():
        if not isinstance(raw_result, Mapping):
            raise TypeError("artifact task result must be a mapping")
        metrics = raw_result.get("actual_metrics")
        if not isinstance(metrics, Mapping):
            continue
        details = raw_result.get("completeness_details")
        coverage = raw_result.get("coverage")
        details = details if isinstance(details, Mapping) else {}
        coverage = coverage if isinstance(coverage, Mapping) else {}
        for metric_path, value in _flatten_metrics(metrics):
            rows.append(
                {
                    "model_key": report["model_key"],
                    "model_name": report["model"],
                    "task": task,
                    "metric_path": metric_path,
                    "value": value,
                    "result_source": RESULT_SOURCE,
                    "protocol_source": PROTOCOL_SOURCE,
                    "metric_parity": raw_result["metric_parity"],
                    "strict_evaluation_coverage": raw_result[
                        "strict_evaluation_coverage"
                    ],
                    "protocol_conformance": raw_result["protocol_conformance"],
                    "strict_overall": raw_result["strict_overall"],
                    "declared_artifact_integrity": details.get(
                        "declared_artifact_integrity"
                    ),
                    "raw_prediction_id_coverage": details.get(
                        "raw_prediction_id_coverage"
                    ),
                    "analysis_eligible_coverage": details.get(
                        "analysis_eligible_coverage"
                    ),
                    "finite_metric_coverage": details.get(
                        "finite_metric_coverage"
                    ),
                    "n_expected": coverage.get("n_expected"),
                    "n_present": coverage.get("n_present"),
                    "n_finite": coverage.get("n_finite"),
                    "present_fraction": coverage.get("present_fraction"),
                    "finite_fraction": coverage.get("finite_fraction"),
                    "canonical_absent_count": coverage.get(
                        "canonical_absent_count"
                    ),
                    "present_but_evaluator_masked_count": coverage.get(
                        "present_but_evaluator_masked_count"
                    ),
                    "evaluator_missing_count": coverage.get(
                        "evaluator_missing_count"
                    ),
                    "metric_validity": "official_evaluator_saved_metric_parity",
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _render_markdown(validation: dict[str, object]) -> str:
    reports = validation["models"]
    if not isinstance(reports, Mapping):
        raise TypeError("validation models must be a mapping")
    lines = [
        "# Official artifacts under the current evaluator",
        "",
        f"- Generated: `{validation['generated_at']}`",
        f"- Result source: `{RESULT_SOURCE}`",
        f"- Protocol source: `{PROTOCOL_SOURCE}`",
        (
            "- Saved-metric parity, declared-artifact integrity, raw-ID coverage, "
            "analysis-eligible coverage, and finite-metric coverage are reported "
            "separately."
        ),
        (
            "- `not_verifiable` is not converted to pass or fail. In particular, a "
            "geo-opt analysis CSV can pass checksum/schema/finite validation while "
            "raw prediction and eligibility coverage remain unverifiable."
        ),
        "",
        (
            "| model | task | metric parity | strict evaluation coverage | "
            "strict | notes |"
        ),
        "|---|---|---:|---:|---:|---|",
    ]
    for model_key, report in reports.items():
        if not isinstance(report, Mapping):
            raise TypeError("model validation report must be a mapping")
        tasks = report.get("tasks")
        if not isinstance(tasks, Mapping):
            continue
        for task, result in tasks.items():
            if not isinstance(result, Mapping):
                continue
            details = result.get("completeness_details")
            note = ""
            if isinstance(details, Mapping):
                missing = details.get("canonical_absent_count")
                unexpected = details.get("unexpected_count")
                if missing or unexpected:
                    note = f"missing IDs={missing}; unexpected IDs={unexpected}"
                if task == "geo_opt":
                    note = (
                        "declared analysis integrity validated; raw/eligible "
                        "coverage not verifiable"
                    )
            if error := result.get("error"):
                note = str(error).replace("|", "\\|")
            lines.append(
                f"| `{model_key}` | {task} | {result['metric_parity']} | "
                f"{result['strict_evaluation_coverage']} | "
                f"{result['strict_overall']} | "
                f"{note} |"
            )
            coverage = result.get("coverage")
            if task == "discovery" and isinstance(coverage, Mapping):
                sensitivity = coverage.get(
                    "complete_case_classification_sensitivity"
                )
                lines.extend(
                    (
                        "",
                        (
                            f"`{model_key}` Discovery coverage: "
                            f"n_present={coverage.get('n_present')}/"
                            f"{coverage.get('n_expected')}, "
                            f"n_finite={coverage.get('n_finite')}; "
                            f"canonical absent="
                            f"{coverage.get('canonical_absent_count')}, "
                            f"present but evaluator-masked="
                            f"{coverage.get('present_but_evaluator_masked_count')}."
                        ),
                        (
                            "Absent/NaN values are mapped to the unstable class by "
                            "the official evaluator for classification. These are "
                            "evaluator-imputed outcomes, not model-generated "
                            "unstable predictions."
                        ),
                    )
                )
                if isinstance(sensitivity, Mapping):
                    lines.append(
                        "Complete-case sensitivity only: "
                        f"F1={sensitivity.get('complete_case_F1')} versus "
                        "official evaluator-imputed "
                        "F1="
                        f"{sensitivity.get('official_F1_with_evaluator_imputation')}; "
                        "this does not replace the official metric."
                    )
    lines.extend(
        (
            "",
            "未公開taskは比較対象から除外し、0値や失敗値には置換していません。",
            "",
        )
    )
    return "\n".join(lines)


def build_artifact_comparison(
    output_dir: str | Path,
    *,
    model_keys: tuple[str, ...] = (*REFERENCE_MACE_KEYS, *SELECTED_OAM_KEYS),
    atol: float = 1e-12,
) -> dict[str, object]:
    """Evaluate all declared public artifacts for the requested model keys."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    reports: dict[str, dict[str, object]] = {}
    metric_rows: list[dict[str, object]] = []
    for model_key in model_keys:
        model = Model.from_ref(model_key)
        report = compare_reference(
            model_key,
            tasks=declared_artifact_tasks(model),
            atol=atol,
        )
        reports[model_key] = report
        metric_rows.extend(_metric_rows(report))
    validation: dict[str, object] = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "result_source": RESULT_SOURCE,
        "protocol_source": PROTOCOL_SOURCE,
        "models": reports,
        "metric_parity": (
            "pass"
            if all(report["metric_parity"] == "pass" for report in reports.values())
            else "fail"
        ),
        "strict_evaluation_coverage": aggregate_completeness(
            report["strict_evaluation_coverage"] for report in reports.values()
        ),
        "protocol_conformance": aggregate_completeness(
            report["protocol_conformance"] for report in reports.values()
        ),
    }
    validation["strict_overall"] = aggregate_completeness(
        (
            validation["metric_parity"],
            validation["strict_evaluation_coverage"],
            validation["protocol_conformance"],
        )
    )
    _write_csv(out / "artifact_metrics_current_eval.csv", metric_rows)
    atomic_write_json(str(out / "artifact_validation.json"), validation)
    markdown = _render_markdown(validation)
    markdown_path = out / "artifact_comparison.md"
    temporary = markdown_path.with_suffix(".md.tmp")
    temporary.write_text(markdown, encoding="utf-8")
    temporary.replace(markdown_path)
    return validation


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="reports/current-oam-comparison")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--atol", type=float, default=1e-12)
    args = parser.parse_args(raw_args)
    validation = build_artifact_comparison(
        args.output_dir,
        model_keys=tuple(args.models)
        if args.models
        else (
            *REFERENCE_MACE_KEYS,
            *SELECTED_OAM_KEYS,
        ),
        atol=args.atol,
    )
    print(
        json.dumps(
            {
                key: validation[key]
                for key in (
                    "metric_parity",
                    "strict_evaluation_coverage",
                    "protocol_conformance",
                    "strict_overall",
                )
            },
            sort_keys=True,
        )
    )
    return 0 if validation["metric_parity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
