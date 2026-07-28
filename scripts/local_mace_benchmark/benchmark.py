"""Safe wrapper around Matbench Discovery's four shared model runners."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from matbench_discovery.enums import Model
from scripts.local_mace_benchmark.commands import build_commands
from scripts.local_mace_benchmark.config import (
    BenchmarkConfig,
    ConfigError,
    load_benchmark_config,
    render_effective_config,
    require_task_energy_gates,
)
from scripts.local_mace_benchmark.direct import (
    direct_execution_profile,
    execute_direct,
    expand_full_commands,
    validate_full_gate,
    write_direct_plan,
)
from scripts.local_mace_benchmark.evaluate import evaluate_run
from scripts.local_mace_benchmark.gate_validation import validate_scientific_gates
from scripts.local_mace_benchmark.identity import (
    attach_run_identity,
    manifest_run_identity_hash,
)
from scripts.local_mace_benchmark.provenance import (
    dataset_inventory,
    git_snapshot,
    installed_versions,
    run_command,
    sha256_file,
    utc_now,
    write_manifest,
)
from scripts.local_mace_benchmark.runtime import (
    build_runtime_profile,
    write_runtime_bundle,
)
from scripts.local_mace_benchmark.slurm import write_slurm_scripts

MODES = ("validate", "dry-run", "subset", "full", "score-only")
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
EVIDENCE_BOUND_OUTPUT = "evidence_bound"
BOUNDED_DIAGNOSTIC_OUTPUT = "diagnostic_only_bounded"
UNVALIDATED_FULL_DIAGNOSTIC_OUTPUT = "diagnostic_only_unvalidated_full"


def build_parser() -> argparse.ArgumentParser:
    """Build the local benchmark command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        choices=MODES,
        default="validate",
        help="Safe default: validate",
    )
    parser.add_argument(
        "--model-dir",
        help="Model directory; defaults to the CUSTOM_MODEL_DIR environment variable",
    )
    parser.add_argument(
        "--checkpoint",
        help="Explicit checkpoint override; defaults to CUSTOM_CHECKPOINT",
    )
    parser.add_argument(
        "--runtime-python",
        help="Current-compatible runner Python; defaults to config/environment/current",
    )
    parser.add_argument("--repo-root", help="Defaults to this checkout")
    parser.add_argument("--run-id")
    parser.add_argument("--run-dir")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--print-commands",
        action="store_true",
        help="Print commands without creating a run directory or executing jobs",
    )
    parser.add_argument(
        "--slurm-only",
        action="store_true",
        help="Legacy: create Slurm scripts without executing or submitting them",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Create an identity-bound direct DAG/gate without executing it",
    )
    parser.add_argument(
        "--gpu-indices",
        default="0",
        help="Comma-separated physical GPU indices for direct full execution",
    )
    parser.add_argument(
        "--direct-workers",
        type=int,
        help="Concurrent direct workers; defaults to the selected GPU count",
    )
    parser.add_argument(
        "--retry-limit",
        type=int,
        default=1,
        help="Per-shard retry limit for direct full execution",
    )
    parser.add_argument(
        "--confirm-expensive-run",
        action="store_true",
        help="Required for full mode; acknowledges WBM/103/20 ps/H-U cost",
    )
    parser.add_argument(
        "--full-gate-file",
        help="Required for direct full execution after all dry/subset/resource gates",
    )
    parser.add_argument(
        "--allow-unvalidated-full-diagnostic",
        action="store_true",
        help=(
            "Allow full artifact computation with failed scientific evidence gates. "
            "Metrics remain diagnostic, non-ranking, and non-publishable."
        ),
    )
    return parser


def _repo_root(value: str | None) -> Path:
    root = (
        Path(value).expanduser().resolve()
        if value
        else Path(__file__).resolve().parents[2]
    )
    if not (root / "pyproject.toml").is_file() or not (root / ".git").exists():
        raise ConfigError(f"Not a Matbench Discovery Git checkout: {root}")
    return root


def _model_dir(value: str | None) -> str:
    selected = value or os.environ.get("CUSTOM_MODEL_DIR")
    if not selected:
        raise ConfigError("--model-dir is required unless CUSTOM_MODEL_DIR is set")
    return selected


def _validate_md_subset_systems(config: BenchmarkConfig, repository_root: Path) -> None:
    """Fail before costly tasks when configured MD systems are not in current data."""
    if "md" not in config.enabled_tasks:
        return
    selected = config.task_options("md").get("subset_systems")
    if not isinstance(selected, list) or not selected:
        return
    reference = dataset_inventory(repository_root)["md_reference"]
    if reference.get("exists") is not True:
        return
    from matbench_discovery.md import list_reference_systems

    available = set(list_reference_systems(str(reference["path"])))
    missing = sorted(set(map(str, selected)) - available)
    if missing:
        raise ConfigError(
            f"Unknown MD subset systems in current reference: {missing}; "
            f"available systems: {sorted(available)}"
        )


def _generated_run_id(config: BenchmarkConfig, mode: str) -> str:
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{config.logical_model_key}-{mode}-{stamp}"


def _resolve_run_dir(
    config: BenchmarkConfig,
    *,
    mode: str,
    run_id: str | None,
    run_dir: str | None,
) -> Path:
    if run_id and run_dir:
        raise ConfigError("--run-id and --run-dir are mutually exclusive")
    if run_id and not RUN_ID_PATTERN.fullmatch(run_id):
        raise ConfigError(f"--run-id must match {RUN_ID_PATTERN.pattern!r}")
    if run_dir:
        return Path(run_dir).expanduser().resolve()
    return (config.output_root / (run_id or _generated_run_id(config, mode))).resolve()


def _write_effective_config(config: BenchmarkConfig, run_dir: Path) -> None:
    path = run_dir / "effective-config.toml"
    temporary = path.with_suffix(".toml.tmp")
    temporary.write_text(render_effective_config(config), encoding="utf-8")
    temporary.replace(path)
    json_path = run_dir / "effective-config.json"
    temporary_json = json_path.with_suffix(".json.tmp")
    temporary_json.write_text(
        json.dumps(
            config.as_manifest_dict(),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary_json.replace(json_path)


def _runtime_protocol(config: BenchmarkConfig) -> dict[str, object]:
    """Return all run semantics that must invalidate a runtime resume."""
    return {
        "logical_model_key": config.logical_model_key,
        "profile_model_key": config.profile_model_key,
        "head": config.head,
        "dtype": config.dtype,
        "device": config.device,
        "tasks": config.tasks,
        "historical_dependency_injection": False,
    }


def _new_manifest(
    config: BenchmarkConfig,
    *,
    mode: str,
    run_dir: Path,
    repository: dict[str, object],
    checkpoint_sha256: str,
    runtime_profile: dict[str, object],
    scientific_output_mode: str,
) -> dict[str, Any]:
    profile = Model.from_ref(config.profile_model_key)
    environment = profile.metadata.get("environment") or {}
    now = utc_now()
    datasets = dataset_inventory(repository["root"])
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "mode": mode,
        "scientific_output_mode": scientific_output_mode,
        "status": "planned",
        "created_at": now,
        "updated_at": now,
        "logical_model_key": config.logical_model_key,
        "profile_model_key": config.profile_model_key,
        "checkpoint": {
            "path": str(config.checkpoint_path),
            "basename": config.checkpoint_path.name,
            "sha256": checkpoint_sha256,
            "size_bytes": config.checkpoint_path.stat().st_size,
        },
        "configuration": config.as_manifest_dict(),
        "repository": repository,
        "environment": {
            "orchestrator_installed": installed_versions(),
            "historical_profile_read_only": environment,
            "current_runtime": runtime_profile,
            "historical_dependencies_injected": False,
            "requested_current_dependencies": list(config.dependencies),
            "user_provenance": config.provenance,
        },
        "datasets": datasets,
        "tasks": {
            task: {"status": "pending", "commands": []} for task in config.enabled_tasks
        },
        "command_records": [],
    }
    attach_run_identity(manifest)
    return manifest


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Run manifest does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid run manifest {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Run manifest is not a JSON object: {path}")
    return data


def _validate_resume(
    manifest: dict[str, Any],
    config: BenchmarkConfig,
    *,
    repository_commit: str,
    repository_state_hash: str,
    checkpoint_sha256: str,
    runtime_profile_hash: str,
    mode: str | None = None,
    scientific_output_mode: str | None = None,
) -> None:
    expected = {
        "logical_model_key": config.logical_model_key,
        "profile_model_key": config.profile_model_key,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ConfigError(
                f"Cannot resume: manifest {key}={manifest.get(key)!r}, "
                f"expected {value!r}"
            )
    manifest_checkpoint = manifest.get("checkpoint")
    if (
        not isinstance(manifest_checkpoint, dict)
        or manifest_checkpoint.get("sha256") != checkpoint_sha256
    ):
        raise ConfigError("Cannot resume: checkpoint SHA-256 differs from manifest")
    repository = manifest.get("repository")
    if (
        not isinstance(repository, dict)
        or repository.get("commit") != repository_commit
    ):
        raise ConfigError("Cannot resume: Matbench Discovery commit differs")
    if repository.get("source_state_hash") != repository_state_hash:
        raise ConfigError("Cannot resume: benchmark source-state hash differs")
    if mode is not None and manifest.get("mode") != mode:
        raise ConfigError(
            f"Cannot resume: manifest mode={manifest.get('mode')!r}, expected {mode!r}"
        )
    if (
        scientific_output_mode is not None
        and manifest.get("scientific_output_mode") != scientific_output_mode
    ):
        raise ConfigError(
            "Cannot resume: scientific output mode differs from the manifest"
        )
    environment = manifest.get("environment")
    current_runtime = (
        environment.get("current_runtime") if isinstance(environment, dict) else None
    )
    if (
        not isinstance(current_runtime, dict)
        or current_runtime.get("runtime_profile_hash") != runtime_profile_hash
    ):
        raise ConfigError("Cannot resume: current runtime profile hash differs")
    if manifest.get("configuration") != config.as_manifest_dict():
        raise ConfigError(
            "Cannot resume: benchmark.toml or its resolved paths differ from manifest"
        )
    manifest_run_identity_hash(manifest)


def _prepare_run(
    config: BenchmarkConfig,
    *,
    mode: str,
    run_dir: Path,
    resume: bool,
    repository: dict[str, object],
    checkpoint_sha256: str,
    runtime_profile: dict[str, object],
    scientific_output_mode: str,
) -> tuple[dict[str, Any], Path]:
    manifest_path = run_dir / "manifest.json"
    if run_dir.exists():
        if not resume:
            raise ConfigError(
                f"Run directory already exists; pass --resume explicitly: {run_dir}"
            )
        manifest = _read_manifest(manifest_path)
        _validate_resume(
            manifest,
            config,
            repository_commit=str(repository["commit"]),
            repository_state_hash=str(repository["source_state_hash"]),
            checkpoint_sha256=checkpoint_sha256,
            runtime_profile_hash=str(runtime_profile["runtime_profile_hash"]),
            mode=mode,
            scientific_output_mode=scientific_output_mode,
        )
    else:
        if resume:
            raise ConfigError(f"Cannot resume missing run directory: {run_dir}")
        run_dir.mkdir(parents=True)
        for directory in ("logs", "runtime", "geo-opt", *config.enabled_tasks):
            (run_dir / directory).mkdir()
        manifest = _new_manifest(
            config,
            mode=mode,
            run_dir=run_dir,
            repository=repository,
            checkpoint_sha256=checkpoint_sha256,
            runtime_profile=runtime_profile,
            scientific_output_mode=scientific_output_mode,
        )
        _write_effective_config(config, run_dir)
        write_runtime_bundle(run_dir / "runtime", runtime_profile)
        write_manifest(manifest_path, manifest)
    return manifest, manifest_path


def _print_validation(
    config: BenchmarkConfig,
    repository: dict[str, object],
    runtime_profile: dict[str, object],
) -> None:
    gate_report = validate_scientific_gates(config)
    output = {
        "status": "valid",
        "configuration": config.as_manifest_dict(),
        "checkpoint_sha256": sha256_file(config.checkpoint_path),
        "repository_commit": repository["commit"],
        "repository_dirty": repository["dirty"],
        "runtime_profile_hash": runtime_profile["runtime_profile_hash"],
        "runtime_python": str(config.runtime_python),
        "historical_dependencies_injected": False,
        "legacy_unbound_energy_gates": config.energy_gates,
        "scientific_gate_report": gate_report,
        "scientific_metrics_status": (
            "publishable"
            if gate_report["scientific_full_publishable"]
            else "blocked_missing_evidence"
        ),
    }
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


def _completed_commands(manifest: dict[str, Any]) -> set[str]:
    records = manifest.get("command_records")
    if not isinstance(records, list):
        return set()
    return {
        str(record["shell_command"])
        for record in records
        if isinstance(record, dict)
        and record.get("return_code") == 0
        and isinstance(record.get("shell_command"), str)
    }


def _update_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = utc_now()
    write_manifest(path, manifest)


def _parse_gpu_indices(value: str, *, device: str) -> tuple[int, ...]:
    if device == "cpu":
        return ()
    try:
        indices = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise ConfigError("--gpu-indices must be comma-separated integers") from exc
    if not indices:
        raise ConfigError("CUDA direct execution requires at least one GPU index")
    if len(set(indices)) != len(indices) or any(index < 0 for index in indices):
        raise ConfigError("--gpu-indices must be unique non-negative integers")
    return indices


def _full_md_systems(
    config: BenchmarkConfig, repository_root: Path
) -> tuple[str, ...]:
    if "md" not in config.enabled_tasks:
        return ()
    from matbench_discovery.md import list_reference_systems

    reference = dataset_inventory(repository_root)["md_reference"]
    if reference.get("exists") is not True:
        raise ConfigError("Full MD requires the current DynaMat reference file")
    return tuple(list_reference_systems(str(reference["path"])))


def _require_dataset_hashes(
    manifest: dict[str, Any], enabled_tasks: tuple[str, ...]
) -> None:
    required_by_task = {
        "discovery": ("discovery_wbm_summary", "discovery_wbm_structures"),
        "kappa": ("kappa_structures", "kappa_reference"),
        "md": ("md_reference",),
        "diatomics": ("diatomics_reference",),
    }
    datasets = manifest.get("datasets")
    if not isinstance(datasets, dict):
        raise ConfigError("Manifest lacks dataset byte identities")
    required = {
        dataset
        for task in enabled_tasks
        for dataset in required_by_task[task]
    }
    failures = [
        name
        for name in sorted(required)
        if not isinstance(datasets.get(name), dict)
        or datasets[name].get("exists") is not True
        or not datasets[name].get("actual_sha256")
        or not datasets[name].get("actual_md5")
    ]
    if failures:
        raise ConfigError(
            f"Full execution dataset byte hashes are missing: {failures}"
        )
    manifest["dataset_registry_mismatches"] = [
        name
        for name in sorted(required)
        if datasets[name].get("hash_verified") is not True
    ]


def _score_existing(
    config: BenchmarkConfig, *, run_dir: Path, manifest: dict[str, Any]
) -> int:
    checkpoint = manifest.get("checkpoint")
    expected_hash = checkpoint.get("sha256") if isinstance(checkpoint, dict) else None
    if sha256_file(config.checkpoint_path) != expected_hash:
        raise ConfigError("Checkpoint changed since the run manifest was written")
    mode = str(manifest.get("mode", "full"))
    enabled = tuple(task for task in config.enabled_tasks if (run_dir / task).is_dir())
    evaluate_run(
        run_dir,
        profile_model_key=config.profile_model_key,
        mode=mode,
        enabled_tasks=enabled,
    )
    print(f"Wrote {run_dir / 'summary.json'} and {run_dir / 'summary.md'}")
    return 0


def main(raw_args: list[str] | None = None) -> int:  # noqa: PLR0911
    """Validate, plan, execute, resume, or score a local MACE benchmark."""
    parser = build_parser()
    args = parser.parse_args(raw_args)
    try:
        repository_root = _repo_root(args.repo_root)
        config = load_benchmark_config(
            _model_dir(args.model_dir),
            default_output_root=repository_root.parent / "mbd-runs",
            checkpoint_override=args.checkpoint or os.environ.get("CUSTOM_CHECKPOINT"),
            runtime_python_override=args.runtime_python,
        )
        _validate_md_subset_systems(config, repository_root)
        repository = git_snapshot(repository_root)
        checkpoint_sha256 = sha256_file(config.checkpoint_path)
        runtime_profile = build_runtime_profile(
            config.runtime_python,
            repository_commit=str(repository["commit"]),
            repository_state_hash=str(repository["source_state_hash"]),
            protocol=_runtime_protocol(config),
            requested_dependencies=config.dependencies,
        )

        if args.mode == "validate":
            if args.resume or args.slurm_only or args.plan_only or args.print_commands:
                parser.error(
                    "validate does not accept --resume, planning, or --print-commands"
                )
            _print_validation(config, repository, runtime_profile)
            return 0

        if args.plan_only and args.slurm_only:
            parser.error("--plan-only and --slurm-only are mutually exclusive")
        if args.allow_unvalidated_full_diagnostic and args.mode != "full":
            parser.error(
                "--allow-unvalidated-full-diagnostic is only valid with full mode"
            )
        if args.plan_only and args.mode != "full":
            parser.error("--plan-only is only valid with full mode")
        if args.mode == "full" and not args.confirm_expensive_run:
            parser.error("full requires --confirm-expensive-run")
        if args.mode == "score-only" and not args.run_dir:
            parser.error("score-only requires --run-dir")
        if args.mode == "score-only" and (
            args.print_commands or args.slurm_only or args.plan_only
        ):
            parser.error("score-only cannot print commands or generate plans")

        run_dir = _resolve_run_dir(
            config,
            mode=args.mode,
            run_id=args.run_id,
            run_dir=args.run_dir,
        )
        if args.mode == "score-only":
            manifest = _read_manifest(run_dir / "manifest.json")
            _validate_resume(
                manifest,
                config,
                repository_commit=str(repository["commit"]),
                repository_state_hash=str(repository["source_state_hash"]),
                checkpoint_sha256=checkpoint_sha256,
                runtime_profile_hash=str(runtime_profile["runtime_profile_hash"]),
            )
            if (
                manifest.get("mode") == "full"
                and manifest.get("scientific_output_mode")
                != UNVALIDATED_FULL_DIAGNOSTIC_OUTPUT
            ):
                require_task_energy_gates(config)
            return _score_existing(config, run_dir=run_dir, manifest=manifest)

        scientific_output_mode = (
            UNVALIDATED_FULL_DIAGNOSTIC_OUTPUT
            if args.mode == "full" and args.allow_unvalidated_full_diagnostic
            else (
                EVIDENCE_BOUND_OUTPUT
                if args.mode == "full"
                else BOUNDED_DIAGNOSTIC_OUTPUT
            )
        )
        commands = build_commands(config, args.mode, run_dir)
        gpu_indices: tuple[int, ...] = ()
        execution: dict[str, object] | None = None
        direct_commands = commands
        if args.mode == "full":
            gpu_indices = _parse_gpu_indices(args.gpu_indices, device=config.device)
            worker_default = len(gpu_indices) if gpu_indices else 1
            execution = direct_execution_profile(
                gpu_indices=gpu_indices,
                max_workers=args.direct_workers or worker_default,
                retry_limit=args.retry_limit,
            )
            direct_commands = expand_full_commands(
                commands,
                md_systems=_full_md_systems(config, repository_root),
            )
        if args.print_commands:
            for command in direct_commands:
                print(f"# {command.task}/{command.phase}")
                print(command.shell_command)
            return 0

        manifest, manifest_path = _prepare_run(
            config,
            mode=args.mode,
            run_dir=run_dir,
            resume=args.resume,
            repository=repository,
            checkpoint_sha256=checkpoint_sha256,
            runtime_profile=runtime_profile,
            scientific_output_mode=scientific_output_mode,
        )
        manifest["scientific_gate_report"] = validate_scientific_gates(config)
        _update_manifest(manifest_path, manifest)
        if args.slurm_only:
            slurm_paths = write_slurm_scripts(
                config,
                run_dir=run_dir,
                repo_root=repository_root,
                commit=str(repository["commit"]),
            )
            manifest["slurm_scripts"] = [str(path) for path in slurm_paths]
            manifest["status"] = "planned"
            _update_manifest(manifest_path, manifest)
            print(f"Generated {len(slurm_paths)} scripts under {run_dir / 'slurm'}")
            print("No jobs were submitted.")
            return 0

        if args.mode == "full":
            if execution is None:
                raise RuntimeError("Direct execution profile was not created")
            dag_path = run_dir / "direct/direct-dag.json"
            gate_template_path = run_dir / "direct/full-gate-template.json"
            if args.plan_only:
                dag_path, gate_template_path = write_direct_plan(
                    direct_commands,
                    run_dir=run_dir,
                    repo_root=repository_root,
                    manifest=manifest,
                    execution=execution,
                )
                manifest["status"] = "planned"
                manifest["direct_execution"] = {
                    "dag_path": str(dag_path),
                    "dag_sha256": sha256_file(dag_path),
                    "gate_template_path": str(gate_template_path),
                    "execution_backend": execution,
                }
                _update_manifest(manifest_path, manifest)
                print(f"Direct full plan: {dag_path}")
                print(f"Fail-closed gate template: {gate_template_path}")
                print("No benchmark process was started.")
                return 0
            if not args.resume:
                raise ConfigError(
                    "Direct full execution requires a prior --plan-only run and "
                    "--resume with its run directory"
                )
            if not dag_path.is_file():
                raise ConfigError(f"Direct DAG does not exist: {dag_path}")
            if not args.full_gate_file:
                raise ConfigError("Direct full execution requires --full-gate-file")
            _require_dataset_hashes(manifest, config.enabled_tasks)
            if scientific_output_mode != UNVALIDATED_FULL_DIAGNOSTIC_OUTPUT:
                require_task_energy_gates(config)
            gate = validate_full_gate(
                args.full_gate_file,
                manifest=manifest,
                dag_path=dag_path,
                execution=execution,
            )
            manifest["full_authorization"] = {
                "gate_file": str(Path(args.full_gate_file).resolve()),
                "gate_sha256": sha256_file(args.full_gate_file),
                "approved_by": gate["approved_by"],
                "approved_at": gate["approved_at"],
                "expires_at": gate["expires_at"],
                "scientific_output_mode": scientific_output_mode,
            }
            manifest["status"] = "running"
            if manifest.get("started_at") is None:
                manifest["started_at"] = utc_now()
            _update_manifest(manifest_path, manifest)

            def persist_direct_manifest() -> None:
                _update_manifest(manifest_path, manifest)

            return_code = execute_direct(
                direct_commands,
                repo_root=repository_root,
                run_dir=run_dir,
                manifest=manifest,
                expected_checkpoint_sha256=checkpoint_sha256,
                execution=execution,
                persist_manifest=persist_direct_manifest,
            )
            if return_code:
                manifest["status"] = "failed"
                manifest["ended_at"] = utc_now()
                _update_manifest(manifest_path, manifest)
                return return_code
            manifest["status"] = "completed"
            manifest["ended_at"] = utc_now()
            _update_manifest(manifest_path, manifest)
            evaluate_run(
                run_dir,
                profile_model_key=config.profile_model_key,
                mode=args.mode,
                enabled_tasks=config.enabled_tasks,
            )
            print(f"Direct full run completed: {run_dir}")
            return 0

        manifest["status"] = "running"
        if manifest.get("started_at") is None:
            manifest["started_at"] = utc_now()
        _update_manifest(manifest_path, manifest)
        completed = _completed_commands(manifest)
        for sequence, command in enumerate(commands, start=1):
            if sha256_file(config.checkpoint_path) != checkpoint_sha256:
                raise RuntimeError("Checkpoint changed before command execution")
            if command.shell_command in completed:
                print(f"Skipping completed command: {command.task}/{command.phase}")
                continue
            task_state = manifest["tasks"][command.task]
            task_state["status"] = "running"
            _update_manifest(manifest_path, manifest)
            print(f"Running {command.task}/{command.phase}")
            record = run_command(
                command,
                repo_root=repository_root,
                run_dir=run_dir,
                sequence=sequence,
            )
            manifest["command_records"].append(record)
            task_state["commands"].append(record)
            if record["return_code"] != 0:
                task_state["status"] = "failed"
                manifest["status"] = "failed"
                manifest["ended_at"] = utc_now()
                _update_manifest(manifest_path, manifest)
                print(
                    f"Command failed; see {record['stderr']}",
                    file=sys.stderr,
                )
                return int(record["return_code"])
            task_state["status"] = "completed"
            _update_manifest(manifest_path, manifest)

        if sha256_file(config.checkpoint_path) != checkpoint_sha256:
            raise RuntimeError("Checkpoint changed during the benchmark")
        manifest["status"] = "completed"
        manifest["ended_at"] = utc_now()
        _update_manifest(manifest_path, manifest)
        evaluate_run(
            run_dir,
            profile_model_key=config.profile_model_key,
            mode=args.mode,
            enabled_tasks=config.enabled_tasks,
        )
        print(f"Run completed: {run_dir}")
        return 0  # noqa: TRY300
    except KeyboardInterrupt:
        return 130
    except (
        ConfigError,
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
