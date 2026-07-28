"""Build a reproducible inventory of current model cards and OAM candidates."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Final

from ruamel.yaml import YAML

from matbench_discovery.calculators import CALCULATORS

INVENTORY_COLUMNS: Final = (
    "model_key",
    "model_name",
    "model_version",
    "lifecycle",
    "training_sets",
    "architecture_types",
    "targets",
    "calculator_registered",
    "checkpoint_url_present",
    "historical_environment",
    "discovery_status",
    "geo_opt_status",
    "kappa_status",
    "md_status",
    "diatomics_status",
    "artifact_dates",
    "canonical_ids_absent",
    "present_but_evaluator_masked",
    "evaluator_missing_predictions",
    "discovery_coverage_verifiability",
    "oam_candidate",
    "model_card",
)
TASK_NAMES: Final = ("discovery", "geo_opt", "kappa", "md", "diatomics")
REQUIRED_OAM_KEYS: Final = frozenset(
    {"esen-30m-oam", "eqv2-m-omat-salex-mp", "equiformer-v3-oam"}
)
SELECTED_OAM_KEYS: Final = (
    "equflashv2-45m-oam",
    "equiformer-v3-oam",
    "esen-30m-oam",
    "eqv2-m-omat-salex-mp",
    "tece-oam-rra-1.0",
)
DATE_PATTERN: Final = re.compile(r"(?<!\d)(20\d{2}-\d{2}-\d{2})(?!\d)")


def _json(value: object) -> str:
    """Serialize nested metadata deterministically for a CSV cell."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _as_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    return []


def _artifact_reference(block: object) -> object | None:
    """Return the first declared public artifact reference in a metric block."""
    if not isinstance(block, Mapping):
        return None
    if block.get("pred_file"):
        return block["pred_file"]
    for value in block.values():
        if isinstance(value, Mapping) and value.get("analysis_file"):
            return value["analysis_file"]
    return None


def _metric_blocks(card: Mapping[str, object]) -> dict[str, object]:
    metrics = card.get("metrics")
    if not isinstance(metrics, Mapping):
        metrics = {}
    phonons = metrics.get("phonons")
    kappa = phonons.get("kappa_103") if isinstance(phonons, Mapping) else None
    return {
        "discovery": metrics.get("discovery"),
        "geo_opt": metrics.get("geo_opt"),
        "kappa": kappa,
        "md": metrics.get("md"),
        "diatomics": metrics.get("diatomics"),
    }


def _artifact_name(reference: object) -> str | None:
    if isinstance(reference, str):
        return reference
    if isinstance(reference, Mapping) and isinstance(reference.get("name"), str):
        return str(reference["name"])
    return None


def _artifact_dates(blocks: Mapping[str, object]) -> dict[str, str]:
    dates: dict[str, str] = {}
    for task, block in blocks.items():
        name = _artifact_name(_artifact_reference(block))
        if name and (match := DATE_PATTERN.search(name)):
            dates[task] = match.group(1)
    return dates


def _discovery_missing_predictions(card: Mapping[str, object]) -> int | None:
    metrics = card.get("metrics")
    discovery = metrics.get("discovery") if isinstance(metrics, Mapping) else None
    full = discovery.get("full_test_set") if isinstance(discovery, Mapping) else None
    missing = full.get("missing_preds") if isinstance(full, Mapping) else None
    return int(missing) if isinstance(missing, int) else None


def _searchable_text(card: Mapping[str, object]) -> str:
    values = (
        card.get("model_key"),
        card.get("model_name"),
        card.get("notes"),
    )
    return _json(values).casefold()


def is_oam_candidate(card: Mapping[str, object]) -> bool:
    """Apply the prompt's active OMat24/OAM candidate rule."""
    if str(card.get("lifecycle", "")).casefold() != "active":
        return False
    training_sets = {item.casefold() for item in _as_list(card.get("training_sets"))}
    return "omat24" in training_sets or "oam" in _searchable_text(card)


def _calculator_registered(model_key: str) -> bool:
    return model_key.replace("-", "_").replace(".", "_") in CALCULATORS


def inventory_row(
    card: Mapping[str, object], path: Path, repo_root: Path
) -> dict[str, object]:
    """Convert one validated-looking model card into a flat inventory row."""
    model_key = str(card["model_key"])
    blocks = _metric_blocks(card)
    environment = card.get("environment")
    historical_environment = environment if isinstance(environment, Mapping) else {}
    row: dict[str, object] = {
        "model_key": model_key,
        "model_name": str(card.get("model_name", "")),
        "model_version": str(card.get("model_version", "")),
        "lifecycle": str(card.get("lifecycle", "")),
        "training_sets": _json(_as_list(card.get("training_sets"))),
        "architecture_types": _json(_as_list(card.get("architecture_types"))),
        "targets": str(card.get("targets", "")),
        "calculator_registered": _calculator_registered(model_key),
        "checkpoint_url_present": bool(card.get("checkpoint_url")),
        "historical_environment": _json(historical_environment),
        "artifact_dates": _json(_artifact_dates(blocks)),
        # Model YAML stores only evaluator-level missing_preds. It cannot establish
        # whether rows were absent from the raw artifact or present then masked.
        "canonical_ids_absent": None,
        "present_but_evaluator_masked": None,
        "evaluator_missing_predictions": _discovery_missing_predictions(card),
        "discovery_coverage_verifiability": "requires_artifact_id_audit",
        "oam_candidate": is_oam_candidate(card),
        "model_card": path.relative_to(repo_root).as_posix(),
    }
    for task, block in blocks.items():
        row[f"{task}_status"] = (
            "official_artifact_declared"
            if _artifact_reference(block) is not None
            else "not_declared"
        )
    return row


def load_inventory(repo_root: str | Path) -> list[dict[str, object]]:
    """Read every model YAML containing a model_key in deterministic order."""
    root = Path(repo_root).resolve()
    yaml = YAML(typ="safe")
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for path in sorted((root / "models").glob("**/*.yml")):
        loaded = yaml.load(path)
        if not isinstance(loaded, Mapping) or not isinstance(
            loaded.get("model_key"), str
        ):
            continue
        model_key = str(loaded["model_key"])
        if model_key in seen:
            raise ValueError(f"Duplicate model_key {model_key!r}: {path}")
        seen.add(model_key)
        rows.append(inventory_row(loaded, path, root))
    available = {str(row["model_key"]) for row in rows}
    missing_required = REQUIRED_OAM_KEYS - available
    if missing_required:
        raise ValueError(f"Required OAM cards missing: {sorted(missing_required)}")
    return rows


def _write_csv(
    path: Path, rows: Iterable[Mapping[str, object]], fields: Iterable[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(fields)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _coverage_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in rows:
        if row["oam_candidate"] is not True:
            continue
        task_values = {
            task: row[f"{task}_status"] == "official_artifact_declared"
            for task in TASK_NAMES
        }
        output.append(
            {
                "model_key": row["model_key"],
                "selected_main_comparison": row["model_key"] in SELECTED_OAM_KEYS,
                "calculator_registered": row["calculator_registered"],
                **task_values,
                "artifact_task_count": sum(task_values.values()),
                "canonical_ids_absent": row["canonical_ids_absent"],
                "present_but_evaluator_masked": row[
                    "present_but_evaluator_masked"
                ],
                "evaluator_missing_predictions": row[
                    "evaluator_missing_predictions"
                ],
                "discovery_coverage_verifiability": row[
                    "discovery_coverage_verifiability"
                ],
            }
        )
    return output


def _git(repo_root: Path, *args: str) -> str:
    git_executable = shutil.which("git")
    if git_executable is None:
        raise FileNotFoundError("git executable not found")
    result = subprocess.run(
        [git_executable, *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _selection_markdown(rows: list[dict[str, object]]) -> str:
    by_key = {str(row["model_key"]): row for row in rows}
    reasons = {
        "equflashv2-45m-oam": (
            "直近世代でDiscovery F1=0.910。MD/diatomicsは未公開のため、"
            "公開3 taskだけを比較する。"
        ),
        "equiformer-v3-oam": (
            "必須候補。Discovery F1=0.912でcalculator登録がある。checkpoint URLは"
            "repositoryを指すためactual rerunには明示的な重みが必要。"
            "MD/diatomicsは未公開。"
        ),
        "esen-30m-oam": (
            "必須候補。5 taskすべてのartifactを持ち、current-runtime dry-run候補。"
        ),
        "eqv2-m-omat-salex-mp": (
            "必須候補。5 taskすべてのartifactを持ち、同じfairchem系の比較軸になる。"
        ),
        "tece-oam-rra-1.0": (
            "2026-07公開、Discovery F1=0.910、κ_SRME=0.0927で5 taskを完備する。"
        ),
    }
    lines = [
        "# Main OAM comparison selection",
        "",
        (
            "抽出条件は `lifecycle == active` かつ、training_setsにOMat24を含むか、"
            "model metadataがOAMを明示することです。比較対象は性能だけでなく、"
            "task coverage、artifact有無、calculator登録を併せて5件に固定しました。"
        ),
        "",
        "| model_key | calculator | artifact tasks | selection reason |",
        "|---|---:|---:|---|",
    ]
    for key in SELECTED_OAM_KEYS:
        row = by_key[key]
        count = sum(
            row[f"{task}_status"] == "official_artifact_declared" for task in TASK_NAMES
        )
        lines.append(
            f"| `{key}` | {str(row['calculator_registered']).lower()} | "
            f"{count}/5 | {reasons[key]} |"
        )
    lines.extend(
        (
            "",
            (
                "公開artifactに存在しないtaskは0や失敗値で補完せず、比較表では "
                "`not_available` として扱います。公式artifactの比較と今回の"
                "current-runtime再推論は別表です。"
            ),
            "",
        )
    )
    return "\n".join(lines)


def _baseline_markdown(
    repo_root: Path,
    rows: list[dict[str, object]],
    coverage: list[dict[str, object]],
    *,
    baseline_commit: str,
) -> str:
    implementation_commit = _git(repo_root, "rev-parse", "HEAD")
    baseline_date = _git(repo_root, "show", "-s", "--format=%cI", baseline_commit)
    baseline_subject = _git(repo_root, "show", "-s", "--format=%s", baseline_commit)
    status = _git(repo_root, "status", "--short")
    return "\n".join(
        (
            "# Current MACE/OAM benchmark baseline",
            "",
            f"- Fixed upstream MBD baseline: `{baseline_commit}`",
            f"- Upstream commit date: `{baseline_date}`",
            f"- Upstream subject: `{baseline_subject}`",
            f"- Local implementation HEAD at generation: `{implementation_commit}`",
            f"- Model cards inventoried: {len(rows)}",
            f"- Active OAM candidates: {len(coverage)}",
            f"- Main OAM comparison models: {len(SELECTED_OAM_KEYS)}",
            f"- Worktree dirty while generated: `{bool(status)}`",
            "- Official model YAML files are treated as read-only.",
            (
                "- Historical model-card dependencies are provenance only; current "
                "runs use a separately resolved current-compatible runtime."
            ),
            (
                "- No upstream push, artifact upload, release, or leaderboard write "
                "is part of this workflow."
            ),
            "",
        )
    )


def write_inventory_reports(
    repo_root: str | Path,
    output_dir: str | Path,
    *,
    baseline_ref: str = "upstream/main",
) -> None:
    """Generate the inventory, task coverage, selection, and baseline reports."""
    root = Path(repo_root).resolve()
    out = Path(output_dir).resolve()
    baseline_commit = _git(root, "merge-base", "HEAD", baseline_ref)
    rows = load_inventory(root)
    coverage = _coverage_rows(rows)
    _write_csv(out / "model-inventory.csv", rows, INVENTORY_COLUMNS)
    coverage_fields = (
        "model_key",
        "selected_main_comparison",
        "calculator_registered",
        *TASK_NAMES,
        "artifact_task_count",
        "canonical_ids_absent",
        "present_but_evaluator_masked",
        "evaluator_missing_predictions",
        "discovery_coverage_verifiability",
    )
    _write_csv(out / "task-coverage.csv", coverage, coverage_fields)
    out.mkdir(parents=True, exist_ok=True)
    (out / "oam-selection.md").write_text(_selection_markdown(rows), encoding="utf-8")
    (out / "00-baseline.md").write_text(
        _baseline_markdown(root, rows, coverage, baseline_commit=baseline_commit),
        encoding="utf-8",
    )


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", default="reports/current-oam-comparison")
    parser.add_argument(
        "--baseline-ref",
        default="upstream/main",
        help="Ref whose merge-base with HEAD is the pinned upstream baseline",
    )
    args = parser.parse_args(raw_args)
    write_inventory_reports(
        args.repo_root, args.output_dir, baseline_ref=args.baseline_ref
    )
    print(f"Wrote inventory reports under {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
