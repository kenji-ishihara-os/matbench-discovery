"""Generate, but never submit, Slurm scripts for a local MACE run."""

from __future__ import annotations

import os
import shlex
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Final

from matbench_discovery.calculators import CALCULATORS
from scripts.local_mace_benchmark.provenance import sha256_file

if TYPE_CHECKING:
    from scripts.local_mace_benchmark.config import BenchmarkConfig

MD_SYSTEM_COUNT: Final = 17
DIATOMIC_MAX_Z: Final = 92


def _runner_command(
    config: BenchmarkConfig,
    script: str,
    args: list[str],
    *,
    uv_executable: str,
) -> list[str]:
    command = CALCULATORS[config.profile_model_key].uv_run_cmd(script, *args)
    command[0] = uv_executable
    return command


def _common_args(config: BenchmarkConfig, out_dir: Path) -> list[str]:
    return [
        "--model",
        config.profile_model_key,
        "--checkpoint",
        str(config.checkpoint_path),
        "--dtype",
        config.dtype,
        "--device",
        config.device,
        "--out-dir",
        str(out_dir),
    ]


def _header(
    *,
    job_name: str,
    log_pattern: Path,
    repo_root: Path,
    checkpoint: Path,
    checkpoint_sha256: str,
    commit: str,
    array_max: int | None = None,
) -> list[str]:
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --output={log_pattern}",
    ]
    if array_max is not None:
        lines.append(f"#SBATCH --array=0-{array_max}")
    lines.extend(
        (
            "",
            "set -euo pipefail",
            f"cd {shlex.quote(str(repo_root))}",
            f"CHECKPOINT={shlex.quote(str(checkpoint))}",
            f"EXPECTED_CHECKPOINT_SHA256={shlex.quote(checkpoint_sha256)}",
            f"MBD_COMMIT={shlex.quote(commit)}",
            (
                '[[ -s "$CHECKPOINT" ]] || { '
                'echo "Missing checkpoint: $CHECKPOINT" >&2; exit 2; }'
            ),
            "ACTUAL_CHECKPOINT_SHA256=$(sha256sum \"$CHECKPOINT\" | awk '{print $1}')",
            '[[ "$ACTUAL_CHECKPOINT_SHA256" == "$EXPECTED_CHECKPOINT_SHA256" ]] || {',
            '  echo "Checkpoint hash changed" >&2',
            "  exit 2",
            "}",
            'echo "MBD commit: $MBD_COMMIT"',
            'echo "Checkpoint: $CHECKPOINT"',
            'echo "Checkpoint SHA-256: $ACTUAL_CHECKPOINT_SHA256"',
            "",
        )
    )
    return lines


def _script(
    *,
    header: list[str],
    body: list[str],
) -> str:
    return "\n".join((*header, *body, "")) + "\n"


def render_slurm_scripts(
    config: BenchmarkConfig,
    *,
    run_dir: str | Path,
    repo_root: str | Path,
    commit: str,
    uv_executable: str = "uv",
) -> dict[str, str]:
    """Render task arrays and strict merge/aggregate scripts with fixed provenance."""
    resolved_run = Path(run_dir).resolve()
    resolved_repo = Path(repo_root).resolve()
    checkpoint_sha256 = sha256_file(config.checkpoint_path)
    log_dir = resolved_run / "logs/slurm"
    scripts: dict[str, str] = {}

    if "discovery" in config.enabled_tasks:
        settings = config.task_options("discovery")
        n_shards = int(settings.get("n_shards", 1))
        args = _common_args(config, resolved_run / "discovery")
        for key in ("max_force", "max_steps", "ase_optimizer", "cell_filter"):
            if (value := settings.get(key)) is not None:
                args.extend((f"--{key.replace('_', '-')}", str(value)))
        array_cmd = _runner_command(
            config,
            "models/run_discovery.py",
            [*args, "--n-shards", str(n_shards)],
            uv_executable=uv_executable,
        )
        merge_cmd = _runner_command(
            config,
            "models/run_discovery.py",
            [*args, "--merge-shards", "--n-shards", str(n_shards)],
            uv_executable=uv_executable,
        )
        scripts["discovery-array.sh"] = _script(
            header=_header(
                job_name="mbd-discovery",
                log_pattern=log_dir / "discovery-%A_%a.log",
                repo_root=resolved_repo,
                checkpoint=config.checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
                commit=commit,
                array_max=n_shards - 1,
            ),
            body=[f'{shlex.join(array_cmd)} --shard-index "$SLURM_ARRAY_TASK_ID"'],
        )
        scripts["discovery-merge.sh"] = _script(
            header=_header(
                job_name="mbd-discovery-merge",
                log_pattern=log_dir / "discovery-merge-%j.log",
                repo_root=resolved_repo,
                checkpoint=config.checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
                commit=commit,
            ),
            body=[shlex.join(merge_cmd)],
        )

    if "kappa" in config.enabled_tasks:
        settings = config.task_options("kappa")
        n_shards = int(settings.get("n_shards", 1))
        args = _common_args(config, resolved_run / "kappa")
        if settings.get("retry_failures"):
            args.append("--retry-failures")
        array_cmd = _runner_command(
            config,
            "models/run_kappa.py",
            [*args, "--n-shards", str(n_shards)],
            uv_executable=uv_executable,
        )
        merge_cmd = _runner_command(
            config,
            "models/run_kappa.py",
            [*args, "--merge-shards", "--n-shards", str(n_shards)],
            uv_executable=uv_executable,
        )
        scripts["kappa-array.sh"] = _script(
            header=_header(
                job_name="mbd-kappa",
                log_pattern=log_dir / "kappa-%A_%a.log",
                repo_root=resolved_repo,
                checkpoint=config.checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
                commit=commit,
                array_max=n_shards - 1,
            ),
            body=[f'{shlex.join(array_cmd)} --shard-index "$SLURM_ARRAY_TASK_ID"'],
        )
        scripts["kappa-merge.sh"] = _script(
            header=_header(
                job_name="mbd-kappa-merge",
                log_pattern=log_dir / "kappa-merge-%j.log",
                repo_root=resolved_repo,
                checkpoint=config.checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
                commit=commit,
            ),
            body=[shlex.join(merge_cmd)],
        )

    if "md" in config.enabled_tasks:
        settings = config.task_options("md")
        args = _common_args(config, resolved_run / "md")
        for key in ("time_step_fs", "record_interval", "seed"):
            if (value := settings.get(key)) is not None:
                args.extend((f"--{key.replace('_', '-')}", str(value)))
        md_cmd = _runner_command(
            config, "models/run_md.py", args, uv_executable=uv_executable
        )
        list_systems_code = (
            "from matbench_discovery.md import default_md_reference_path, "
            "list_reference_systems; "
            "print(*list_reference_systems(default_md_reference_path()), sep='\\n')"
        )
        system_cmd = [
            uv_executable,
            "run",
            "--with-editable",
            ".",
            "python",
            "-c",
            list_systems_code,
        ]
        scripts["md-array.sh"] = _script(
            header=_header(
                job_name="mbd-md",
                log_pattern=log_dir / "md-%A_%a.log",
                repo_root=resolved_repo,
                checkpoint=config.checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
                commit=commit,
                array_max=MD_SYSTEM_COUNT - 1,
            ),
            body=[
                f"mapfile -t SYSTEMS < <({shlex.join(system_cmd)})",
                (
                    '[[ "${#SYSTEMS[@]}" -eq 17 ]] || { '
                    'echo "Expected 17 MD systems" >&2; exit 2; }'
                ),
                "SYSTEM=${SYSTEMS[$SLURM_ARRAY_TASK_ID]}",
                f'{shlex.join(md_cmd)} --systems "$SYSTEM"',
            ],
        )
        aggregate_cmd = [
            uv_executable,
            "run",
            "--with-editable",
            ".",
            "python",
            "-m",
            "scripts.local_mace_benchmark.evaluate",
            "--run-dir",
            str(resolved_run),
            "--profile-model",
            config.profile_model_key,
            "--mode",
            "full",
            "--tasks",
            "md",
        ]
        scripts["md-aggregate.sh"] = _script(
            header=_header(
                job_name="mbd-md-aggregate",
                log_pattern=log_dir / "md-aggregate-%j.log",
                repo_root=resolved_repo,
                checkpoint=config.checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
                commit=commit,
            ),
            body=[shlex.join(aggregate_cmd)],
        )

    if "diatomics" in config.enabled_tasks:
        args = [
            *_common_args(config, resolved_run / "diatomics"),
            "--max-z",
            str(DIATOMIC_MAX_Z),
        ]
        diatomic_cmd = _runner_command(
            config, "models/run_diatomics.py", args, uv_executable=uv_executable
        )
        merge_cmd = _runner_command(
            config,
            "models/run_diatomics.py",
            [*args, "--merge-shards"],
            uv_executable=uv_executable,
        )
        scripts["diatomics-array.sh"] = _script(
            header=_header(
                job_name="mbd-diatomics",
                log_pattern=log_dir / "diatomics-%A_%a.log",
                repo_root=resolved_repo,
                checkpoint=config.checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
                commit=commit,
                array_max=DIATOMIC_MAX_Z - 1,
            ),
            body=[shlex.join(diatomic_cmd)],
        )
        scripts["diatomics-merge.sh"] = _script(
            header=_header(
                job_name="mbd-diatomics-merge",
                log_pattern=log_dir / "diatomics-merge-%j.log",
                repo_root=resolved_repo,
                checkpoint=config.checkpoint_path,
                checkpoint_sha256=checkpoint_sha256,
                commit=commit,
            ),
            body=[shlex.join(merge_cmd)],
        )

    if any("sbatch " in script or "qsub " in script for script in scripts.values()):
        raise AssertionError("Generated scripts must not submit jobs")
    if any("--write-yaml" in script for script in scripts.values()):
        raise AssertionError("Generated scripts must not write official model YAML")
    return scripts


def write_slurm_scripts(
    config: BenchmarkConfig,
    *,
    run_dir: str | Path,
    repo_root: str | Path,
    commit: str,
    uv_executable: str = "uv",
) -> tuple[Path, ...]:
    """Write executable Slurm scripts and return their paths without submitting."""
    resolved_run = Path(run_dir).resolve()
    script_dir = resolved_run / "slurm"
    log_dir = resolved_run / "logs/slurm"
    script_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    scripts = render_slurm_scripts(
        config,
        run_dir=resolved_run,
        repo_root=repo_root,
        commit=commit,
        uv_executable=uv_executable,
    )
    paths = []
    for name, contents in scripts.items():
        path = script_dir / name
        path.write_text(contents, encoding="utf-8")
        os.chmod(path, path.stat().st_mode | stat.S_IXUSR)
        paths.append(path)
    return tuple(paths)
