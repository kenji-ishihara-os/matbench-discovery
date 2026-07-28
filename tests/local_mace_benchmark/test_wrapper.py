"""CLI, summary, and reference-comparison unit tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts.local_mace_benchmark import benchmark
from scripts.local_mace_benchmark.compare_reference import _compare_mapping
from scripts.local_mace_benchmark.evaluate import evaluate_run


def test_validate_and_print_commands(
    model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    assert (
        benchmark.main(
            ["--model-dir", str(model_dir), "--repo-root", str(repo_root), "validate"]
        )
        == 0
    )
    validation = json.loads(capsys.readouterr().out)
    assert validation["status"] == "valid"
    assert len(validation["checkpoint_sha256"]) == 64

    assert (
        benchmark.main(
            [
                "--model-dir",
                str(model_dir),
                "--repo-root",
                str(repo_root),
                "--uv",
                sys.executable,
                "--print-commands",
                "dry-run",
            ]
        )
        == 0
    )
    commands = capsys.readouterr().out
    assert "models/run_discovery.py" in commands
    assert "--checkpoint" in commands
    assert "--write-yaml" not in commands


def test_full_requires_confirmation(model_dir: Path) -> None:
    with pytest.raises(SystemExit, match="2"):
        benchmark.main(["--model-dir", str(model_dir), "full"])


def test_slurm_only_creates_reproducible_run_directory(
    model_dir: Path, tmp_path: Path
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    run_dir = tmp_path / "planned-full"
    assert (
        benchmark.main(
            [
                "--model-dir",
                str(model_dir),
                "--repo-root",
                str(repo_root),
                "--run-dir",
                str(run_dir),
                "--uv",
                sys.executable,
                "--confirm-expensive-run",
                "--slurm-only",
                "full",
            ]
        )
        == 0
    )
    manifest = json.loads((run_dir / "run-manifest.json").read_text())
    assert manifest["status"] == "planned"
    assert manifest["mode"] == "full"
    assert manifest["checkpoint"]["sha256"]
    assert (run_dir / "effective-config.toml").is_file()
    assert (run_dir / "slurm/discovery-array.sh").is_file()


def test_existing_run_requires_explicit_resume(model_dir: Path, tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    run_dir = tmp_path / "existing"
    run_dir.mkdir()
    with pytest.raises(SystemExit, match="2"):
        benchmark.main(
            [
                "--model-dir",
                str(model_dir),
                "--repo-root",
                str(repo_root),
                "--run-dir",
                str(run_dir),
                "--uv",
                sys.executable,
                "--slurm-only",
                "dry-run",
            ]
        )


def test_resume_rejects_mode_or_config_drift(model_dir: Path, tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    run_dir = tmp_path / "resume-safety"
    base_args = [
        "--model-dir",
        str(model_dir),
        "--repo-root",
        str(repo_root),
        "--run-dir",
        str(run_dir),
        "--uv",
        sys.executable,
        "--slurm-only",
    ]
    assert benchmark.main([*base_args, "dry-run"]) == 0

    with pytest.raises(SystemExit, match="2"):
        benchmark.main(
            [
                *base_args,
                "--resume",
                "--confirm-expensive-run",
                "full",
            ]
        )

    config_path = model_dir / "benchmark.toml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            'dtype = "float32"', 'dtype = "float64"'
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="2"):
        benchmark.main([*base_args, "--resume", "dry-run"])


def test_empty_artifact_summary_is_strict_json(tmp_path: Path) -> None:
    for task in ("discovery", "kappa", "md", "diatomics"):
        (tmp_path / task).mkdir()
    summary = evaluate_run(
        tmp_path,
        profile_model_key="mace_mp_0",
        mode="dry-run",
        enabled_tasks=("discovery", "kappa", "md", "diatomics"),
    )
    assert summary["aggregate_status"] == "not_defined_by_upstream"
    serialized = (tmp_path / "summary.json").read_text()
    assert "NaN" not in serialized
    assert "Infinity" not in serialized
    assert (tmp_path / "summary.md").is_file()


def test_reference_comparison_requires_exact_keys_and_finite_floats() -> None:
    assert _compare_mapping({"count": 3}, {"count": 3}, atol=0)["status"] == "pass"
    missing = _compare_mapping({"count": 3}, {}, atol=0)
    assert missing["status"] == "fail"
    mismatch = _compare_mapping({"score": 1.0}, {"score": float("nan")}, atol=1e-6)
    assert mismatch["status"] == "fail"
