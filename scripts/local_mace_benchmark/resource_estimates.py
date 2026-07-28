"""Estimate full-run resources from completed bounded wrapper runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Final

FIELDS: Final = (
    "model_key",
    "run_id",
    "source_mode",
    "task",
    "observed_wall_sec",
    "observed_work_items",
    "full_work_items",
    "linear_scale",
    "linear_estimate_sec",
    "linear_estimate_gpu_hours",
    "observed_output_bytes",
    "linear_estimated_output_bytes",
    "confidence",
    "estimate_limitations",
    "scheduler_status",
    "full_gate",
)
FULL_WORK: Final = {
    "discovery": 256_963,
    "kappa": 103,
    "md": 17 * 80_000,
    "diatomics": 92 * 119,
}


def _read_json(path: Path) -> dict[str, object]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return loaded


def _duration(record: dict[str, object]) -> float:
    start = datetime.fromisoformat(str(record["started_at"]))
    end = datetime.fromisoformat(str(record["ended_at"]))
    return (end - start).total_seconds()


def _observed_work(task: str, mode: str, configuration: dict[str, object]) -> int:
    tasks = configuration.get("tasks")
    settings = tasks.get(task, {}) if isinstance(tasks, dict) else {}
    if not isinstance(settings, dict):
        settings = {}
    if mode == "full":
        return FULL_WORK[task]
    if task == "discovery":
        return 4
    if task == "kappa":
        return int(settings.get("dry_run_size", 1))
    if task == "md":
        if mode == "subset" and settings.get("subset_systems"):
            return len(settings["subset_systems"]) * int(
                settings.get("subset_n_steps", 200)
            )
        return 200
    if task == "diatomics":
        points = int(settings.get("subset_n_points", 20)) if mode == "subset" else 10
        max_z = int(settings.get("subset_max_z", 3)) if mode == "subset" else 3
        return max_z * points
    raise KeyError(task)


def _output_bytes(run_dir: Path, task: str) -> int:
    directories = [run_dir / task]
    if task == "discovery":
        directories.append(run_dir / "geo-opt")
    return sum(
        path.stat().st_size
        for directory in directories
        if directory.is_dir()
        for path in directory.rglob("*")
        if path.is_file()
    )


def estimate_run(
    model_key: str,
    run_dir: Path,
    *,
    scheduler_status: str,
) -> list[dict[str, object]]:
    """Return per-task scaling estimates with explicit low-confidence caveats."""
    manifest = _read_json(run_dir / "manifest.json")
    records = manifest.get("command_records")
    configuration = manifest.get("configuration")
    if not isinstance(records, list) or not isinstance(configuration, dict):
        raise TypeError("manifest command_records/configuration have invalid types")
    wall_by_task: defaultdict[str, float] = defaultdict(float)
    for record in records:
        if isinstance(record, dict) and record.get("return_code") == 0:
            wall_by_task[str(record["task"])] += _duration(record)
    mode = str(manifest["mode"])
    limitations = {
        "discovery": (
            "Four dry-run structures use at most two optimization steps; full "
            "structures may need up to 500, so this is a non-binding lower estimate."
        ),
        "kappa": ("Linear in structures only; displacement count and atom count vary."),
        "md": (
            "Linear step/system estimate; system atom counts and initialization vary."
        ),
        "diatomics": (
            "Linear in element-distance evaluations; model-load overhead is included."
        ),
    }
    rows = []
    for task in FULL_WORK:
        if task not in wall_by_task:
            continue
        observed = _observed_work(task, mode, configuration)
        scale = FULL_WORK[task] / observed
        wall = wall_by_task[task]
        output_bytes = _output_bytes(run_dir, task)
        rows.append(
            {
                "model_key": model_key,
                "run_id": manifest["run_id"],
                "source_mode": mode,
                "task": task,
                "observed_wall_sec": round(wall, 3),
                "observed_work_items": observed,
                "full_work_items": FULL_WORK[task],
                "linear_scale": round(scale, 3),
                "linear_estimate_sec": round(wall * scale, 3),
                "linear_estimate_gpu_hours": round(wall * scale / 3600, 3),
                "observed_output_bytes": output_bytes,
                "linear_estimated_output_bytes": round(output_bytes * scale),
                "confidence": "low",
                "estimate_limitations": limitations[task],
                "scheduler_status": scheduler_status,
                "full_gate": "blocked",
            }
        )
    return rows


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="reports/current-oam-comparison/resource-estimates.csv"
    )
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument(
        "--scheduler-status",
        default="Slurm commands unavailable; account/partition/limits unknown",
    )
    args = parser.parse_args(raw_args)
    rows = []
    for item in args.run:
        model_key, separator, path = item.partition("=")
        if not separator:
            parser.error("--run must be model-key=/absolute/path")
        rows.extend(
            estimate_run(
                model_key,
                Path(path).resolve(),
                scheduler_status=args.scheduler_status,
            )
        )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    print(f"Wrote {len(rows)} rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
