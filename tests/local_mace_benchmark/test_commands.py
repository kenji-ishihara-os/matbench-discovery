"""Command and Slurm generation tests."""

from __future__ import annotations

import shlex
from pathlib import Path

from scripts.local_mace_benchmark.commands import build_commands
from scripts.local_mace_benchmark.config import load_benchmark_config
from scripts.local_mace_benchmark.direct import DIATOMIC_MAX_Z, expand_full_commands
from scripts.local_mace_benchmark.slurm import (
    full_gate_template,
    render_slurm_scripts,
    slurm_dag,
)


def test_dry_run_commands_use_only_shared_runners(model_dir: Path) -> None:
    config = load_benchmark_config(model_dir)
    run_dir = model_dir.parent / "run with spaces"
    commands = build_commands(config, "dry-run", run_dir)
    assert {command.task for command in commands} == {
        "discovery",
        "kappa",
        "md",
        "diatomics",
    }
    assert all("--checkpoint" in command.argv for command in commands)
    assert all(str(config.checkpoint_path) in command.argv for command in commands)
    assert all("--write-yaml" not in command.argv for command in commands)
    assert all(command.argv[0] == str(config.runtime_python) for command in commands)
    assert all("pymatgen==2023.7.14" not in command.argv for command in commands)
    assert all(
        shlex.split(command.shell_command) == list(command.argv) for command in commands
    )
    assert sum(command.task == "discovery" for command in commands) == 2
    assert sum(command.task == "kappa" for command in commands) == 2


def test_subset_commands_are_bounded(model_dir: Path) -> None:
    config = load_benchmark_config(model_dir)
    commands = build_commands(config, "subset", model_dir.parent / "run")
    md_command = next(command for command in commands if command.task == "md")
    assert md_command.argv[md_command.argv.index("--n-steps") + 1] == "100"
    assert (
        md_command.argv[md_command.argv.index("--systems") + 1] == "bulkAu_1500K_Kapil"
    )
    diatomic = next(command for command in commands if command.task == "diatomics")
    assert diatomic.argv[diatomic.argv.index("--max-z") + 1] == "4"
    discovery = [command for command in commands if command.task == "discovery"]
    assert all("--dry-run" in command.argv for command in discovery)
    assert not any(command.expensive for command in commands)


def test_full_commands_preserve_original_shard_counts(model_dir: Path) -> None:
    config = load_benchmark_config(model_dir)
    commands = build_commands(config, "full", model_dir.parent / "full")
    discovery = [command for command in commands if command.task == "discovery"]
    kappa = [command for command in commands if command.task == "kappa"]
    assert len(discovery) == 3  # 2 shards + strict merge
    assert len(kappa) == 4  # 3 shards + strict merge
    assert all(command.expensive for command in commands)
    assert all("--dry-run" not in command.argv for command in commands)


def test_direct_full_expands_md_and_diatomics_without_slurm(model_dir: Path) -> None:
    config = load_benchmark_config(model_dir)
    commands = expand_full_commands(
        build_commands(config, "full", model_dir.parent / "full"),
        md_systems=("system-a", "system-b"),
    )
    md = [command for command in commands if command.task == "md"]
    diatomics = [command for command in commands if command.task == "diatomics"]
    assert len(md) == 2
    assert all("--systems" in command.argv for command in md)
    assert len(diatomics) == DIATOMIC_MAX_Z + 1
    shards = [command for command in diatomics if command.phase != "merge"]
    assert all("--shard-index" in command.argv for command in shards)
    assert "--merge-shards" in diatomics[-1].argv


def test_slurm_generation_never_submits_or_writes_yaml(model_dir: Path) -> None:
    config = load_benchmark_config(model_dir)
    scripts = render_slurm_scripts(
        config,
        run_dir=model_dir.parent / "full run",
        repo_root=Path(__file__).resolve().parents[2],
        commit="a" * 40,
    )
    assert {
        "discovery-array.sh",
        "discovery-merge.sh",
        "kappa-array.sh",
        "kappa-merge.sh",
        "md-array.sh",
        "md-aggregate.sh",
        "diatomics-array.sh",
        "diatomics-merge.sh",
    } == set(scripts)
    for script in scripts.values():
        assert "set -euo pipefail" in script
        assert "EXPECTED_CHECKPOINT_SHA256=" in script
        assert "--write-yaml" not in script
        assert not any(
            line.strip().startswith(("sbatch ", "qsub "))
            for line in script.splitlines()
        )
    assert "#SBATCH --array=0-1" in scripts["discovery-array.sh"]
    assert "--n-shards 2" in scripts["discovery-array.sh"]
    assert "#SBATCH --array=0-2" in scripts["kappa-array.sh"]
    assert "--n-shards 3" in scripts["kappa-merge.sh"]
    assert "#SBATCH --array=0-16" in scripts["md-array.sh"]
    assert "#SBATCH --array=0-91" in scripts["diatomics-array.sh"]
    dag = slurm_dag(config)
    assert dag["submission_authorized"] is False
    assert all(edge["dependency"] == "afterok" for edge in dag["edges"])
    gate = full_gate_template(config)
    assert gate["schema_version"] == 3
    assert gate["status"] == "legacy_unbound_template_not_authorizable"
    assert gate["authorize_full_execution"] is False
