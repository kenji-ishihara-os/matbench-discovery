"""Generate safe commands for the official shared benchmark runners."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from matbench_discovery.calculators import CALCULATORS

if TYPE_CHECKING:
    from scripts.local_mace_benchmark.config import BenchmarkConfig

RUN_MODES: Final = frozenset({"dry-run", "subset", "full"})


@dataclass(frozen=True)
class PlannedCommand:
    """One dependency-isolated shared-runner invocation."""

    task: str
    phase: str
    argv: tuple[str, ...]
    expensive: bool

    @property
    def shell_command(self) -> str:
        """Return a copy/paste-safe shell representation."""
        return shlex.join(self.argv)


def _isolated_command(
    config: BenchmarkConfig,
    script: str,
    args: list[str],
    *,
    uv_executable: str,
) -> tuple[str, ...]:
    command = CALCULATORS[config.profile_model_key].uv_run_cmd(script, *args)
    command[0] = uv_executable
    return tuple(command)


def _common_args(
    config: BenchmarkConfig, *, out_dir: Path, include_device: bool = True
) -> list[str]:
    args = [
        "--model",
        config.profile_model_key,
        "--checkpoint",
        str(config.checkpoint_path),
        "--dtype",
        config.dtype,
        "--out-dir",
        str(out_dir),
    ]
    if include_device:
        args.extend(("--device", config.device))
    return args


def _append_value(args: list[str], option: str, value: object | None) -> None:
    if value is not None:
        args.extend((f"--{option.replace('_', '-')}", str(value)))


def _discovery_commands(
    config: BenchmarkConfig, mode: str, run_dir: Path, uv_executable: str
) -> list[PlannedCommand]:
    settings = config.task_options("discovery")
    common = _common_args(config, out_dir=run_dir / "discovery")
    for key in ("max_force", "max_steps", "ase_optimizer", "cell_filter"):
        _append_value(common, key, settings.get(key))
    n_shards = int(settings.get("n_shards", 1)) if mode == "full" else 1
    expensive = mode == "full"
    run_args = [*common, "--n-shards", str(n_shards)]
    if mode != "full":
        run_args.append("--dry-run")
    commands = [
        PlannedCommand(
            "discovery",
            f"shard-{index:03d}",
            _isolated_command(
                config,
                "models/run_discovery.py",
                [*run_args, "--shard-index", str(index)],
                uv_executable=uv_executable,
            ),
            expensive,
        )
        for index in range(n_shards)
    ]
    merge_args = [*common, "--merge-shards", "--n-shards", str(n_shards)]
    if mode != "full":
        merge_args.append("--dry-run")
    commands.append(
        PlannedCommand(
            "discovery",
            "merge",
            _isolated_command(
                config,
                "models/run_discovery.py",
                merge_args,
                uv_executable=uv_executable,
            ),
            expensive,
        )
    )
    return commands


def _kappa_commands(
    config: BenchmarkConfig, mode: str, run_dir: Path, uv_executable: str
) -> list[PlannedCommand]:
    settings = config.task_options("kappa")
    common = _common_args(config, out_dir=run_dir / "kappa")
    if settings.get("retry_failures"):
        common.append("--retry-failures")
    n_shards = int(settings.get("n_shards", 1)) if mode == "full" else 1
    expensive = mode == "full"
    run_args = [*common, "--n-shards", str(n_shards)]
    if mode != "full":
        run_args.extend(
            ("--dry-run", "--dry-run-size", str(settings.get("dry_run_size", 1)))
        )
    commands = [
        PlannedCommand(
            "kappa",
            f"shard-{index:03d}",
            _isolated_command(
                config,
                "models/run_kappa.py",
                [*run_args, "--shard-index", str(index)],
                uv_executable=uv_executable,
            ),
            expensive,
        )
        for index in range(n_shards)
    ]
    merge_args = [*common, "--merge-shards", "--n-shards", str(n_shards)]
    if mode != "full":
        merge_args.extend(
            ("--dry-run", "--dry-run-size", str(settings.get("dry_run_size", 1)))
        )
    commands.append(
        PlannedCommand(
            "kappa",
            "merge",
            _isolated_command(
                config,
                "models/run_kappa.py",
                merge_args,
                uv_executable=uv_executable,
            ),
            expensive,
        )
    )
    return commands


def _md_commands(
    config: BenchmarkConfig, mode: str, run_dir: Path, uv_executable: str
) -> list[PlannedCommand]:
    settings = config.task_options("md")
    args = _common_args(config, out_dir=run_dir / "md")
    for key in ("time_step_fs", "record_interval", "seed"):
        _append_value(args, key, settings.get(key))
    if mode == "dry-run" or (mode == "subset" and not settings.get("subset_systems")):
        args.append("--dry-run")
    elif mode == "subset":
        args.extend(("--n-steps", str(settings["subset_n_steps"])))
        systems = settings["subset_systems"]
        if not isinstance(systems, list):  # guarded by config validation
            raise TypeError("subset_systems must be a list")
        args.extend(("--systems", *map(str, systems)))
    return [
        PlannedCommand(
            "md",
            "run",
            _isolated_command(
                config, "models/run_md.py", args, uv_executable=uv_executable
            ),
            mode == "full",
        )
    ]


def _diatomic_commands(
    config: BenchmarkConfig, mode: str, run_dir: Path, uv_executable: str
) -> list[PlannedCommand]:
    settings = config.task_options("diatomics")
    args = _common_args(config, out_dir=run_dir / "diatomics")
    if mode == "dry-run":
        args.append("--dry-run")
    elif mode == "subset":
        args.extend(
            (
                "--max-z",
                str(settings["subset_max_z"]),
                "--n-points",
                str(settings["subset_n_points"]),
                "--min-dist",
                str(settings["min_dist"]),
                "--max-dist",
                str(settings["max_dist"]),
            )
        )
    else:
        args.extend(("--max-z", "92"))
    return [
        PlannedCommand(
            "diatomics",
            "run",
            _isolated_command(
                config,
                "models/run_diatomics.py",
                args,
                uv_executable=uv_executable,
            ),
            mode == "full",
        )
    ]


def build_commands(
    config: BenchmarkConfig,
    mode: str,
    run_dir: str | Path,
    *,
    uv_executable: str = "uv",
) -> list[PlannedCommand]:
    """Build official runner commands without ever adding ``--write-yaml``."""
    if mode not in RUN_MODES:
        raise ValueError(f"mode must be one of {sorted(RUN_MODES)}, got {mode!r}")
    resolved_run_dir = Path(run_dir).resolve()
    commands: list[PlannedCommand] = []
    builders = {
        "discovery": _discovery_commands,
        "kappa": _kappa_commands,
        "md": _md_commands,
        "diatomics": _diatomic_commands,
    }
    for task in config.enabled_tasks:
        commands.extend(builders[task](config, mode, resolved_run_dir, uv_executable))
    if any("--write-yaml" in command.argv for command in commands):
        raise AssertionError("Local checkpoint commands must never write model YAML")
    return commands
