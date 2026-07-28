"""CLI, summary, and reference-comparison unit tests."""

from __future__ import annotations

import json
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


def test_unvalidated_full_diagnostic_plan_is_identity_bound(
    model_dir: Path, tmp_path: Path
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    run_dir = tmp_path / "unvalidated-full-plan"
    assert (
        benchmark.main(
            [
                "--model-dir",
                str(model_dir),
                "--repo-root",
                str(repo_root),
                "--run-dir",
                str(run_dir),
                "--gpu-indices",
                "0,1",
                "--direct-workers",
                "2",
                "--confirm-expensive-run",
                "--allow-unvalidated-full-diagnostic",
                "--plan-only",
                "full",
            ]
        )
        == 0
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert (
        manifest["scientific_output_mode"]
        == benchmark.UNVALIDATED_FULL_DIAGNOSTIC_OUTPUT
    )
    assert (
        manifest["run_identity"]["payload"]["scientific_output_mode"]
        == benchmark.UNVALIDATED_FULL_DIAGNOSTIC_OUTPUT
    )
    assert manifest["scientific_gate_report"]["scientific_full_publishable"] is False
    gate = json.loads(
        (run_dir / "direct/full-gate-template.json").read_text()
    )
    assert gate["run_identity_hash"] == manifest["run_identity_hash"]
    assert gate["authorize_full_execution"] is False


def test_unvalidated_full_diagnostic_flag_is_full_only(model_dir: Path) -> None:
    with pytest.raises(SystemExit, match="2"):
        benchmark.main(
            [
                "--model-dir",
                str(model_dir),
                "--allow-unvalidated-full-diagnostic",
                "dry-run",
            ]
        )


def test_current_md_subset_names_are_validated_before_execution(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reference = tmp_path / "reference.h5"
    reference.write_bytes(b"test fixture")
    monkeypatch.setattr(
        benchmark,
        "dataset_inventory",
        lambda _root: {"md_reference": {"exists": True, "path": str(reference)}},
    )
    monkeypatch.setattr(
        "matbench_discovery.md.list_reference_systems",
        lambda _path: ["current-system"],
    )
    config = benchmark.load_benchmark_config(model_dir)
    with pytest.raises(benchmark.ConfigError, match="Unknown MD subset systems"):
        benchmark._validate_md_subset_systems(config, tmp_path)  # noqa: SLF001


def test_direct_full_requires_all_gate_fields(model_dir: Path, tmp_path: Path) -> None:
    gate = tmp_path / "gate.json"
    gate.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "all_dry_runs_passed": True,
                "bounded_subsets_passed": True,
                "resource_estimate_reviewed": True,
                "storage_checked": True,
                "scheduler_limits_known": False,
                "authorize_full_execution": False,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="2"):
        benchmark.main(
            [
                "--model-dir",
                str(model_dir),
                "--confirm-expensive-run",
                "--full-gate-file",
                str(gate),
                "full",
            ]
        )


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
                "--confirm-expensive-run",
                "--slurm-only",
                "full",
            ]
        )
        == 0
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "planned"
    assert manifest["mode"] == "full"
    assert manifest["checkpoint"]["sha256"]
    assert manifest["environment"]["historical_dependencies_injected"] is False
    assert manifest["environment"]["current_runtime"]["runtime_profile_hash"]
    assert (run_dir / "effective-config.toml").is_file()
    assert (run_dir / "effective-config.json").is_file()
    assert (run_dir / "slurm/discovery-array.sh").is_file()
    dag = json.loads((run_dir / "slurm/slurm-dag.json").read_text())
    assert dag["submission_authorized"] is False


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


def test_unvalidated_full_summary_is_never_ranking_or_publishable(
    tmp_path: Path,
) -> None:
    (tmp_path / "discovery").mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "scientific_output_mode": (
                    benchmark.UNVALIDATED_FULL_DIAGNOSTIC_OUTPUT
                ),
                "scientific_gate_report": {
                    "scientific_full_publishable": False,
                    "metric_family_gate_requirements": {
                        "discovery.formation_energy_and_classification": {
                            "required_gates": ["PASS_MP_FORMATION_ENERGY"],
                            "publishable": False,
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    summary = evaluate_run(
        tmp_path,
        profile_model_key="mace_mp_0",
        mode="full",
        enabled_tasks=("discovery",),
    )
    discovery = summary["tasks"]["discovery"]
    assert discovery["valid_for_ranking"] is False
    assert discovery["scientific_publishable"] is False
    assert (
        summary["metric_publication_policy"]["mode"]
        == benchmark.UNVALIDATED_FULL_DIAGNOSTIC_OUTPUT
    )


def test_reference_comparison_requires_exact_keys_and_finite_floats() -> None:
    assert _compare_mapping({"count": 3}, {"count": 3}, atol=0)["status"] == "pass"
    missing = _compare_mapping({"count": 3}, {}, atol=0)
    assert missing["status"] == "fail"
    mismatch = _compare_mapping({"score": 1.0}, {"score": float("nan")}, atol=1e-6)
    assert mismatch["status"] == "fail"
