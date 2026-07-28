"""Generate, but never submit, Slurm scripts for a local MACE run."""

from __future__ import annotations

import os
import shlex
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Final

from matbench_discovery.phonons.pipeline import atomic_write_json
from scripts.local_mace_benchmark.provenance import sha256_file, utc_now

if TYPE_CHECKING:
    from scripts.local_mace_benchmark.config import BenchmarkConfig

MD_SYSTEM_COUNT: Final = 17
DIATOMIC_MAX_Z: Final = 92


def slurm_dag(config: BenchmarkConfig) -> dict[str, object]:
    """Describe dependencies without submitting or inventing scheduler resources."""
    nodes: list[dict[str, object]] = []
    edges: list[dict[str, str]] = []
    pairs = {
        "discovery": ("discovery-array.sh", "discovery-merge.sh"),
        "kappa": ("kappa-array.sh", "kappa-merge.sh"),
        "md": ("md-array.sh", "md-aggregate.sh"),
        "diatomics": ("diatomics-array.sh", "diatomics-merge.sh"),
    }
    for task in config.enabled_tasks:
        array, merge = pairs[task]
        nodes.extend(
            (
                {"id": f"{task}_array", "script": array, "kind": "array"},
                {"id": f"{task}_strict_merge", "script": merge, "kind": "merge"},
            )
        )
        edges.append(
            {
                "from": f"{task}_array",
                "to": f"{task}_strict_merge",
                "dependency": "afterok",
            }
        )
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "status": "blocked_scheduler_policy_and_pilots_unknown",
        "submission_authorized": False,
        "nodes": nodes,
        "edges": edges,
        "strict_merge_policy": (
            "Every merge/aggregate node must run only after all array elements "
            "succeed; failed or missing shards must stop the DAG."
        ),
        "required_scheduler_inputs": [
            "scheduler documentation and commands",
            "account",
            "partition",
            "QOS",
            "wall-time limit",
            "memory limit",
            "GPU type/count policy",
            "array-size/concurrency limits",
            "storage and quota limits",
            "representative pilot measurements",
        ],
        "run_identity_policy": (
            "After source, runtime, resource, or scheduler settings change, create a "
            "new run ID. Do not resume an older full-plan directory."
        ),
    }


def full_gate_template(config: BenchmarkConfig) -> dict[str, object]:
    """Return a non-authorizing legacy notice.

    A schema-v3 gate can only be generated after a manifest and exact DAG exist.
    The supported path is ``benchmark --plan-only full`` in ``direct.py``.
    """
    return {
        "schema_version": 3,
        "logical_model_key": config.logical_model_key,
        "execution_backend": {"type": "slurm", "supported_here": False},
        "required_identity_fields": [
            "run_identity_hash",
            "checkpoint_sha256",
            "repository_commit",
            "source_state_hash",
            "base_environment_hash",
            "model_runtime_profile_hash",
            "protocol_hash",
            "enabled_tasks",
            "dag_sha256",
            "pilot_report_sha256",
            "resources_by_task",
        ],
        "authorize_full_execution": False,
        "status": "legacy_unbound_template_not_authorizable",
        "note": (
            "This file cannot authorize execution. Use the identity-bound direct "
            "schema-v3 plan generated under run_dir/direct on this non-Slurm host."
        ),
    }


def _runner_command(
    config: BenchmarkConfig,
    script: str,
    args: list[str],
) -> list[str]:
    return [str(config.runtime_python), script, *args]


def _common_args(config: BenchmarkConfig, out_dir: Path) -> list[str]:
    args = [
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
    if config.head is not None:
        args.extend(("--head", config.head))
    return args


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
        args.extend(
            (
                "--geo-opt-file",
                str(resolved_run / "geo-opt" / "full-geo-opt.jsonl.gz"),
            )
        )
        for key in ("max_force", "max_steps", "ase_optimizer", "cell_filter"):
            if (value := settings.get(key)) is not None:
                args.extend((f"--{key.replace('_', '-')}", str(value)))
        array_cmd = _runner_command(
            config,
            "models/run_discovery.py",
            [*args, "--n-shards", str(n_shards)],
        )
        merge_cmd = _runner_command(
            config,
            "models/run_discovery.py",
            [*args, "--merge-shards", "--n-shards", str(n_shards)],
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
        )
        merge_cmd = _runner_command(
            config,
            "models/run_kappa.py",
            [*args, "--merge-shards", "--n-shards", str(n_shards)],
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
        md_cmd = _runner_command(config, "models/run_md.py", args)
        list_systems_code = (
            "from matbench_discovery.md import default_md_reference_path, "
            "list_reference_systems; "
            "print(*list_reference_systems(default_md_reference_path()), sep='\\n')"
        )
        system_cmd = [
            str(config.runtime_python),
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
            str(config.runtime_python),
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
        diatomic_cmd = _runner_command(config, "models/run_diatomics.py", args)
        merge_cmd = _runner_command(
            config,
            "models/run_diatomics.py",
            [*args, "--merge-shards"],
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
    )
    atomic_write_json(str(script_dir / "slurm-dag.json"), slurm_dag(config))
    atomic_write_json(
        str(script_dir / "full-gate-template.json"), full_gate_template(config)
    )
    paths = []
    for name, contents in scripts.items():
        path = script_dir / name
        path.write_text(contents, encoding="utf-8")
        os.chmod(path, path.stat().st_mode | stat.S_IXUSR)
        paths.append(path)
    return tuple(paths)
