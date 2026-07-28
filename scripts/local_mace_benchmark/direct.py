"""Plan and execute full benchmarks directly, without a batch scheduler."""

from __future__ import annotations

import argparse
import json
import socket
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

from matbench_discovery.phonons.pipeline import atomic_write_json
from scripts.local_mace_benchmark.identity import manifest_run_identity_hash
from scripts.local_mace_benchmark.provenance import (
    append_command_record,
    run_command,
    sha256_file,
    utc_now,
)
from scripts.local_mace_benchmark.runtime import canonical_hash

if TYPE_CHECKING:
    from scripts.local_mace_benchmark.commands import PlannedCommand

DIRECT_DAG_SCHEMA_VERSION: Final = 1
FULL_GATE_SCHEMA_VERSION: Final = 3
DIATOMIC_MAX_Z: Final = 92


def direct_execution_profile(
    *,
    gpu_indices: Sequence[int],
    max_workers: int,
    retry_limit: int,
    launcher: str = "tmux",
) -> dict[str, object]:
    """Describe direct execution settings that the authorization must bind."""
    if max_workers < 1:
        raise ValueError("max_workers must be positive")
    if retry_limit < 0:
        raise ValueError("retry_limit must be non-negative")
    if len(set(gpu_indices)) != len(gpu_indices) or any(idx < 0 for idx in gpu_indices):
        raise ValueError("gpu_indices must be unique non-negative integers")
    if gpu_indices and max_workers > len(gpu_indices):
        raise ValueError("max_workers cannot exceed the number of selected GPUs")
    return {
        "type": "direct",
        "host": socket.gethostname(),
        "launcher": launcher,
        "gpu_indices": list(gpu_indices),
        "max_workers": max_workers,
        "retry_limit": retry_limit,
    }


def _add_option(argv: tuple[str, ...], option: str, *values: str) -> tuple[str, ...]:
    return (*argv, option, *values)


def expand_full_commands(
    commands: Sequence[PlannedCommand],
    *,
    md_systems: Sequence[str],
) -> list[PlannedCommand]:
    """Expand MD and diatomics into scheduler-independent parallel shards."""
    expanded: list[PlannedCommand] = []
    for command in commands:
        if command.task == "md" and command.phase == "run":
            expanded.extend(
                replace(
                    command,
                    phase=f"system-{index:03d}",
                    argv=_add_option(command.argv, "--systems", system),
                )
                for index, system in enumerate(md_systems)
            )
            continue
        if command.task == "diatomics" and command.phase == "run":
            expanded.extend(
                replace(
                    command,
                    phase=f"shard-{index:03d}",
                    argv=_add_option(command.argv, "--shard-index", str(index)),
                )
                for index in range(DIATOMIC_MAX_Z)
            )
            expanded.append(
                replace(
                    command,
                    phase="merge",
                    argv=_add_option(command.argv, "--merge-shards"),
                )
            )
            continue
        expanded.append(command)
    return expanded


def _runner_script_info(command: PlannedCommand, repo_root: Path) -> dict[str, object]:
    script = Path(command.argv[1])
    path = script if script.is_absolute() else repo_root / script
    return {
        "runner_script": str(path.resolve()),
        "runner_script_sha256": sha256_file(path),
        "command_sha256": canonical_hash(list(command.argv)),
    }


def build_direct_dag(
    commands: Sequence[PlannedCommand],
    *,
    repo_root: str | Path,
    execution: Mapping[str, object],
) -> dict[str, object]:
    """Describe exact commands, shard counts, retries, merges, and final report."""
    root = Path(repo_root).resolve()
    retry_limit = int(execution["retry_limit"])
    nodes = []
    task_commands: dict[str, list[PlannedCommand]] = {}
    for sequence, command in enumerate(commands, start=1):
        task_commands.setdefault(command.task, []).append(command)
        nodes.append(
            {
                "id": f"{command.task}:{command.phase}",
                "task": command.task,
                "phase": command.phase,
                "kind": "merge" if command.phase == "merge" else "shard",
                "sequence": sequence,
                "retry_limit": 0 if command.phase == "merge" else retry_limit,
                **_runner_script_info(command, root),
            }
        )
    arrays: dict[str, dict[str, object]] = {}
    edges = []
    final_dependencies = []
    for task, task_items in task_commands.items():
        shards = [item for item in task_items if item.phase != "merge"]
        merges = [item for item in task_items if item.phase == "merge"]
        arrays[task] = {
            "array_range": [0, len(shards) - 1],
            "array_concurrency": execution["max_workers"],
            "expected_shards": len(shards),
            "retry_limit": retry_limit,
            "merge_condition": "all_expected_shards_success_after_retries",
        }
        if merges:
            merge_id = f"{task}:{merges[0].phase}"
            edges.extend(
                {
                    "from": f"{task}:{shard.phase}",
                    "to": merge_id,
                    "dependency": "after_all_success",
                }
                for shard in shards
            )
            final_dependencies.append(merge_id)
        else:
            final_dependencies.extend(f"{task}:{item.phase}" for item in shards)
    evaluate_script = root / "scripts/local_mace_benchmark/evaluate.py"
    nodes.append(
        {
            "id": "final:aggregate-and-report",
            "task": "all",
            "phase": "aggregate-and-report",
            "kind": "final_report",
            "runner_script": str(evaluate_script),
            "runner_script_sha256": sha256_file(evaluate_script),
            "retry_limit": 0,
        }
    )
    edges.extend(
        {
            "from": dependency,
            "to": "final:aggregate-and-report",
            "dependency": "after_all_success",
        }
        for dependency in final_dependencies
    )
    return {
        "schema_version": DIRECT_DAG_SCHEMA_VERSION,
        "generated_at": utc_now(),
        "execution_backend": dict(execution),
        "submission_authorized": False,
        "nodes": nodes,
        "arrays": arrays,
        "edges": edges,
        "strict_merge_policy": (
            "A merge and the final report run only after every expected shard has "
            "succeeded within the identity-bound retry limit."
        ),
    }


def write_direct_plan(
    commands: Sequence[PlannedCommand],
    *,
    run_dir: str | Path,
    repo_root: str | Path,
    manifest: Mapping[str, object],
    execution: Mapping[str, object],
) -> tuple[Path, Path]:
    """Write an exact direct DAG and a fail-closed schema-v3 gate template."""
    root = Path(run_dir).resolve()
    direct_dir = root / "direct"
    direct_dir.mkdir(parents=True, exist_ok=True)
    dag_path = direct_dir / "direct-dag.json"
    atomic_write_json(
        str(dag_path),
        build_direct_dag(commands, repo_root=repo_root, execution=execution),
    )
    gate_path = direct_dir / "full-gate-template.json"
    atomic_write_json(
        str(gate_path),
        full_gate_template(
            manifest,
            dag_path=dag_path,
            execution=execution,
        ),
    )
    return dag_path, gate_path


def _manifest_binding(manifest: Mapping[str, object]) -> dict[str, object]:
    checkpoint = manifest.get("checkpoint")
    repository = manifest.get("repository")
    environment = manifest.get("environment")
    runtime = (
        environment.get("current_runtime") if isinstance(environment, Mapping) else None
    )
    tasks = manifest.get("tasks")
    datasets = manifest.get("datasets")
    if not all(
        isinstance(value, Mapping)
        for value in (checkpoint, repository, environment, runtime, tasks, datasets)
    ):
        raise TypeError("manifest lacks checkpoint/repository/runtime/tasks bindings")
    return {
        "run_identity_hash": manifest_run_identity_hash(manifest),
        "checkpoint_sha256": checkpoint.get("sha256"),
        "repository_commit": repository.get("commit"),
        "source_state_hash": repository.get("source_state_hash"),
        "base_environment_hash": runtime.get("resolved_environment_hash"),
        "model_runtime_profile_hash": runtime.get("runtime_profile_hash"),
        "protocol_hash": manifest.get("protocol_hash"),
        "enabled_tasks": sorted(map(str, tasks)),
        "dataset_registry_mismatches": sorted(
            str(name)
            for name, record in datasets.items()
            if isinstance(record, Mapping)
            and record.get("hash_verified") is not True
        ),
    }


def full_gate_template(
    manifest: Mapping[str, object],
    *,
    dag_path: str | Path,
    execution: Mapping[str, object],
) -> dict[str, object]:
    """Build a schema-v3 authorization template bound to an exact direct plan."""
    return {
        "schema_version": FULL_GATE_SCHEMA_VERSION,
        **_manifest_binding(manifest),
        "dag_file": str(Path(dag_path).resolve()),
        "dag_sha256": sha256_file(dag_path),
        "pilot_report_file": "",
        "pilot_report_sha256": "",
        "execution_backend": dict(execution),
        "resources_by_task": {},
        "approved_by": "",
        "approved_at": "",
        "expires_at": "",
        "authorize_full_execution": False,
        "status": "blocked",
        "note": (
            "Populate an identity-matched passing pilot, concrete resources for every "
            "task, approval identity/timestamps, and authorization. A boolean alone "
            "cannot authorize this plan."
        ),
    }


def _timestamp(value: object, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty ISO-8601 timestamp")
    normalized = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError(f"{label} must include a timezone")
    return parsed.astimezone(UTC)


def _resolve_evidence_path(gate_path: Path, value: object, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} is required")
    path = Path(value).expanduser()
    return (
        (gate_path.parent / path).resolve()
        if not path.is_absolute()
        else path.resolve()
    )


def validate_full_gate(
    gate_file: str | Path,
    *,
    manifest: Mapping[str, object],
    dag_path: str | Path,
    execution: Mapping[str, object],
) -> dict[str, object]:
    """Validate all identity, pilot, resource, backend, and approval bindings."""
    gate_path = Path(gate_file).expanduser().resolve()
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if not isinstance(gate, dict):
        raise TypeError("Full gate must be a JSON object")
    if gate.get("schema_version") != FULL_GATE_SCHEMA_VERSION:
        raise ValueError("Full gate schema_version must be 3")
    expected = {
        **_manifest_binding(manifest),
        "dag_sha256": sha256_file(dag_path),
        "execution_backend": dict(execution),
    }
    mismatches = [
        key for key, value in expected.items() if gate.get(key) != value
    ]
    if mismatches:
        raise ValueError(f"Full gate identity/backend mismatches: {mismatches}")
    declared_dag = _resolve_evidence_path(gate_path, gate.get("dag_file"), "dag_file")
    if declared_dag != Path(dag_path).resolve():
        raise ValueError("Full gate dag_file does not identify the current direct DAG")
    pilot_path = _resolve_evidence_path(
        gate_path, gate.get("pilot_report_file"), "pilot_report_file"
    )
    if sha256_file(pilot_path) != gate.get("pilot_report_sha256"):
        raise ValueError("Pilot report SHA-256 does not match")
    pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
    if not isinstance(pilot, Mapping) or pilot.get("status") != "pass":
        raise ValueError("Pilot report is not a passing JSON object")
    pilot_binding_fields = (
        "checkpoint_sha256",
        "repository_commit",
        "source_state_hash",
        "base_environment_hash",
        "model_runtime_profile_hash",
        "protocol_hash",
    )
    pilot_mismatches = [
        key for key in pilot_binding_fields if pilot.get(key) != expected[key]
    ]
    if pilot_mismatches:
        raise ValueError(f"Pilot identity mismatches: {pilot_mismatches}")
    covered = pilot.get("covered_tasks")
    if not isinstance(covered, list) or set(expected["enabled_tasks"]) - set(covered):
        raise ValueError("Pilot report does not cover every enabled task")
    resources = gate.get("resources_by_task")
    if not isinstance(resources, Mapping):
        raise TypeError("resources_by_task must be an object")
    missing_resources = [
        task
        for task in expected["enabled_tasks"]
        if not isinstance(resources.get(task), Mapping)
        or not all(
            isinstance(resources[task].get(key), int | float)
            and resources[task][key] >= 0
            for key in (
                "estimated_wall_time_seconds",
                "estimated_storage_bytes",
                "gpu_count",
            )
        )
    ]
    if missing_resources:
        raise ValueError(f"Missing concrete task resources: {missing_resources}")
    approved_by = gate.get("approved_by")
    if not isinstance(approved_by, str) or not approved_by.strip():
        raise ValueError("approved_by is required")
    approved_at = _timestamp(gate.get("approved_at"), "approved_at")
    expires_at = _timestamp(gate.get("expires_at"), "expires_at")
    now = datetime.now(tz=UTC)
    if approved_at > now or expires_at <= now or approved_at >= expires_at:
        raise ValueError("Full gate approval timestamps are not currently valid")
    if gate.get("authorize_full_execution") is not True:
        raise ValueError("authorize_full_execution is not true")
    return gate


def build_pilot_report(
    pilot_run_dir: str | Path,
    *,
    full_manifest: Mapping[str, object],
) -> dict[str, object]:
    """Bind a completed bounded run as the representative direct-execution pilot."""
    run_dir = Path(pilot_run_dir).resolve()
    pilot_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(pilot_manifest, Mapping) or not isinstance(summary, Mapping):
        raise TypeError("Pilot manifest and summary must be JSON objects")
    binding = _manifest_binding(full_manifest)
    pilot_binding = _manifest_binding(pilot_manifest)
    identity_fields = (
        "checkpoint_sha256",
        "repository_commit",
        "source_state_hash",
        "base_environment_hash",
        "model_runtime_profile_hash",
        "protocol_hash",
    )
    mismatches = [
        key for key in identity_fields if pilot_binding.get(key) != binding.get(key)
    ]
    tasks = summary.get("tasks")
    enabled = binding["enabled_tasks"]
    failed_tasks = [
        task
        for task in enabled
        if not isinstance(tasks, Mapping)
        or not isinstance(tasks.get(task), Mapping)
        or tasks[task].get("status") == "not_evaluated"
    ]
    status = "pass" if not mismatches and not failed_tasks else "fail"
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "status": status,
        **{key: binding[key] for key in identity_fields},
        "pilot_run_identity_hash": manifest_run_identity_hash(pilot_manifest),
        "pilot_run_dir": str(run_dir),
        "covered_tasks": list(enabled) if not failed_tasks else [
            task for task in enabled if task not in failed_tasks
        ],
        "identity_mismatches": mismatches,
        "failed_tasks": failed_tasks,
        "representative_scope": "bounded_subset_all_enabled_tasks",
    }


def _round_robin(commands: Sequence[PlannedCommand]) -> list[PlannedCommand]:
    by_task: dict[str, deque[PlannedCommand]] = {}
    for command in commands:
        by_task.setdefault(command.task, deque()).append(command)
    ordered: list[PlannedCommand] = []
    while any(by_task.values()):
        ordered.extend(queue.popleft() for queue in by_task.values() if queue)
    return ordered


def execute_direct(
    commands: Sequence[PlannedCommand],
    *,
    repo_root: str | Path,
    run_dir: str | Path,
    manifest: dict[str, object],
    expected_checkpoint_sha256: str,
    execution: Mapping[str, object],
    persist_manifest: Callable[[], None],
) -> int:
    """Execute shards on fixed GPUs, retry failures, then run strict merges."""
    gpu_indices = list(execution["gpu_indices"])
    max_workers = int(execution["max_workers"])
    retry_limit = int(execution["retry_limit"])
    records = manifest.setdefault("command_records", [])
    if not isinstance(records, list):
        raise TypeError("manifest.command_records must be a list")
    completed = {
        str(record["shell_command"])
        for record in records
        if isinstance(record, Mapping)
        and record.get("return_code") == 0
        and isinstance(record.get("shell_command"), str)
    }
    indexed = list(enumerate(commands, start=1))
    leaves = _round_robin(
        [command for _, command in indexed if command.phase != "merge"]
    )
    sequence_by_command = {
        command.shell_command: sequence for sequence, command in indexed
    }

    def record_result(command: PlannedCommand, record: dict[str, object]) -> None:
        append_command_record(Path(run_dir) / "commands.log", record)
        records.append(record)
        tasks = manifest.get("tasks")
        if not isinstance(tasks, dict) or not isinstance(tasks.get(command.task), dict):
            raise TypeError(f"manifest task state missing for {command.task}")
        task_state = tasks[command.task]
        command_records = task_state.setdefault("commands", [])
        if not isinstance(command_records, list):
            raise TypeError("manifest task commands must be a list")
        command_records.append(record)
        task_state["status"] = (
            "running" if record["return_code"] == 0 else "retrying_or_failed"
        )
        persist_manifest()

    def run_parallel(stage: Sequence[PlannedCommand]) -> int:
        pending = deque(
            command for command in stage if command.shell_command not in completed
        )
        available_devices: deque[int | None] = deque(
            gpu_indices or [None] * max_workers
        )
        attempts: dict[str, int] = {}
        running: dict[Future[dict[str, object]], tuple[PlannedCommand, int | None]] = {}
        failed_return_code = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            while pending or running:
                while pending and available_devices and not failed_return_code:
                    command = pending.popleft()
                    gpu = available_devices.popleft()
                    attempt = attempts.get(command.shell_command, 0) + 1
                    attempts[command.shell_command] = attempt
                    environment = {"MBD_DIRECT_RUN_ID": str(manifest["run_id"])}
                    if gpu is not None:
                        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
                    future = pool.submit(
                        run_command,
                        command,
                        repo_root=repo_root,
                        run_dir=run_dir,
                        sequence=sequence_by_command[command.shell_command],
                        attempt=attempt,
                        extra_environment=environment,
                        append_record=False,
                    )
                    running[future] = (command, gpu)
                if not running:
                    break
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    command, gpu = running.pop(future)
                    available_devices.append(gpu)
                    record = future.result()
                    record_result(command, record)
                    if record["return_code"] == 0:
                        completed.add(command.shell_command)
                    elif attempts[command.shell_command] <= retry_limit:
                        pending.appendleft(command)
                    else:
                        failed_return_code = int(record["return_code"]) or 1
            return failed_return_code

    if sha256_file(manifest["checkpoint"]["path"]) != expected_checkpoint_sha256:
        raise RuntimeError("Checkpoint changed before direct execution")
    if return_code := run_parallel(leaves):
        return return_code
    merges = [
        command
        for command in commands
        if command.phase == "merge" and command.shell_command not in completed
    ]
    for command in merges:
        record = run_command(
            command,
            repo_root=repo_root,
            run_dir=run_dir,
            sequence=sequence_by_command[command.shell_command],
            attempt=1,
            extra_environment={"MBD_DIRECT_RUN_ID": str(manifest["run_id"])},
            append_record=False,
        )
        record_result(command, record)
        if record["return_code"] != 0:
            return int(record["return_code"]) or 1
        completed.add(command.shell_command)
    if sha256_file(manifest["checkpoint"]["path"]) != expected_checkpoint_sha256:
        raise RuntimeError("Checkpoint changed during direct execution")
    tasks = manifest.get("tasks")
    if isinstance(tasks, dict):
        for state in tasks.values():
            if isinstance(state, dict):
                state["status"] = "completed"
    persist_manifest()
    return 0


def main(raw_args: list[str] | None = None) -> int:
    """Create a pilot report for an already planned full run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-run-dir", required=True)
    parser.add_argument("--full-run-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(raw_args)
    full_manifest = json.loads(
        (Path(args.full_run_dir) / "manifest.json").read_text(encoding="utf-8")
    )
    report = build_pilot_report(
        args.pilot_run_dir,
        full_manifest=full_manifest,
    )
    atomic_write_json(str(Path(args.output).resolve()), report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
