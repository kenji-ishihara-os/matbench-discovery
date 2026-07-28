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
from scripts.local_mace_benchmark.compare_reference import compare_reference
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
    "artifact_completeness",
    "strict_overall",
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
                    "artifact_completeness": raw_result["artifact_completeness"],
                    "strict_overall": raw_result["strict_overall"],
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
            "- Saved-metric parity and artifact completeness are independent gates; "
            "strict overall passes only when both pass."
        ),
        "",
        "| model | task | metric parity | completeness | strict | notes |",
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
                missing = details.get("missing_count")
                unexpected = details.get("unexpected_count")
                if missing or unexpected:
                    note = f"missing IDs={missing}; unexpected IDs={unexpected}"
            if error := result.get("error"):
                note = str(error).replace("|", "\\|")
            lines.append(
                f"| `{model_key}` | {task} | {result['metric_parity']} | "
                f"{result['artifact_completeness']} | {result['strict_overall']} | "
                f"{note} |"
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
        "artifact_completeness": (
            "pass"
            if all(
                report["artifact_completeness"] == "pass" for report in reports.values()
            )
            else "fail"
        ),
    }
    validation["strict_overall"] = (
        "pass"
        if validation["metric_parity"] == "pass"
        and validation["artifact_completeness"] == "pass"
        else "fail"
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
                for key in ("metric_parity", "artifact_completeness", "strict_overall")
            },
            sort_keys=True,
        )
    )
    return 0 if validation["metric_parity"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
