"""Safe wrapper around Matbench Discovery's four shared model runners."""

from __future__ import annotations

import argparse
import json
import re
import shutil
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
)
from scripts.local_mace_benchmark.evaluate import evaluate_run
from scripts.local_mace_benchmark.provenance import (
    dataset_inventory,
    git_snapshot,
    installed_versions,
    run_command,
    sha256_file,
    utc_now,
    write_manifest,
)
from scripts.local_mace_benchmark.slurm import write_slurm_scripts

MODES = ("validate", "dry-run", "subset", "full", "score-only")
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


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
    parser.add_argument("--model-dir", required=True)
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
        help="Create manifests and Slurm scripts without executing or submitting them",
    )
    parser.add_argument(
        "--confirm-expensive-run",
        action="store_true",
        help="Required for full mode; acknowledges WBM/103/20 ps/H-U cost",
    )
    parser.add_argument("--uv", help="uv executable; defaults to PATH lookup")
    return parser


def _repo_root(value: str | None) -> Path:
    root = (
        Path(value).expanduser().resolve()
        if value
        else Path(__file__).resolve().parents[2]
    )
    if not (root / "pyproject.toml").is_file() or not (root / ".git").is_dir():
        raise ConfigError(f"Not a Matbench Discovery Git checkout: {root}")
    return root


def _resolve_uv(value: str | None) -> str:
    if value:
        executable = Path(value).expanduser()
        if executable.parent != Path("."):
            resolved = executable.resolve()
            if not resolved.is_file():
                raise ConfigError(f"uv executable does not exist: {resolved}")
            return str(resolved)
        found = shutil.which(value)
    else:
        found = shutil.which("uv")
    if not found:
        raise ConfigError("uv was not found; pass --uv /absolute/path/to/uv")
    return found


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


def _new_manifest(
    config: BenchmarkConfig,
    *,
    mode: str,
    run_dir: Path,
    repository: dict[str, object],
    checkpoint_sha256: str,
) -> dict[str, Any]:
    profile = Model.from_ref(config.profile_model_key)
    environment = profile.metadata.get("environment") or {}
    now = utc_now()
    return {
        "schema_version": 1,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "mode": mode,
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
            "installed": installed_versions(),
            "profile_declared": environment,
            "user_declared_dependencies": list(config.dependencies),
            "user_provenance": config.provenance,
        },
        "datasets": dataset_inventory(repository["root"]),
        "tasks": {
            task: {"status": "pending", "commands": []} for task in config.enabled_tasks
        },
        "command_records": [],
    }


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
    checkpoint_sha256: str,
    mode: str | None = None,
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
    if mode is not None and manifest.get("mode") != mode:
        raise ConfigError(
            f"Cannot resume: manifest mode={manifest.get('mode')!r}, expected {mode!r}"
        )
    if manifest.get("configuration") != config.as_manifest_dict():
        raise ConfigError(
            "Cannot resume: benchmark.toml or its resolved paths differ from manifest"
        )


def _prepare_run(
    config: BenchmarkConfig,
    *,
    mode: str,
    run_dir: Path,
    resume: bool,
    repository: dict[str, object],
    checkpoint_sha256: str,
) -> tuple[dict[str, Any], Path]:
    manifest_path = run_dir / "run-manifest.json"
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
            checkpoint_sha256=checkpoint_sha256,
            mode=mode,
        )
    else:
        if resume:
            raise ConfigError(f"Cannot resume missing run directory: {run_dir}")
        run_dir.mkdir(parents=True)
        for directory in ("logs", *config.enabled_tasks):
            (run_dir / directory).mkdir()
        manifest = _new_manifest(
            config,
            mode=mode,
            run_dir=run_dir,
            repository=repository,
            checkpoint_sha256=checkpoint_sha256,
        )
        _write_effective_config(config, run_dir)
        write_manifest(manifest_path, manifest)
    return manifest, manifest_path


def _print_validation(config: BenchmarkConfig, repository: dict[str, object]) -> None:
    output = {
        "status": "valid",
        "configuration": config.as_manifest_dict(),
        "checkpoint_sha256": sha256_file(config.checkpoint_path),
        "repository_commit": repository["commit"],
        "repository_dirty": repository["dirty"],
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
            args.model_dir, default_output_root=repository_root.parent / "mbd-runs"
        )
        repository = git_snapshot(repository_root)
        checkpoint_sha256 = sha256_file(config.checkpoint_path)

        if args.mode == "validate":
            if args.resume or args.slurm_only or args.print_commands:
                parser.error(
                    "validate does not accept --resume, --slurm-only, or "
                    "--print-commands"
                )
            _print_validation(config, repository)
            return 0

        if args.mode == "full" and not args.confirm_expensive_run:
            parser.error("full requires --confirm-expensive-run")
        if args.mode == "score-only" and not args.run_dir:
            parser.error("score-only requires --run-dir")
        if args.mode == "score-only" and (args.print_commands or args.slurm_only):
            parser.error("score-only cannot print commands or generate Slurm scripts")

        run_dir = _resolve_run_dir(
            config,
            mode=args.mode,
            run_id=args.run_id,
            run_dir=args.run_dir,
        )
        if args.mode == "score-only":
            manifest = _read_manifest(run_dir / "run-manifest.json")
            _validate_resume(
                manifest,
                config,
                repository_commit=str(repository["commit"]),
                checkpoint_sha256=checkpoint_sha256,
            )
            return _score_existing(config, run_dir=run_dir, manifest=manifest)

        uv_executable = _resolve_uv(args.uv)
        commands = build_commands(
            config, args.mode, run_dir, uv_executable=uv_executable
        )
        if args.print_commands:
            for command in commands:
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
        )
        slurm_paths = write_slurm_scripts(
            config,
            run_dir=run_dir,
            repo_root=repository_root,
            commit=str(repository["commit"]),
            uv_executable=uv_executable,
        )
        manifest["slurm_scripts"] = [str(path) for path in slurm_paths]
        _update_manifest(manifest_path, manifest)
        if args.slurm_only:
            manifest["status"] = "planned"
            _update_manifest(manifest_path, manifest)
            print(f"Generated {len(slurm_paths)} scripts under {run_dir / 'slurm'}")
            print("No jobs were submitted.")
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
    except (ConfigError, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
