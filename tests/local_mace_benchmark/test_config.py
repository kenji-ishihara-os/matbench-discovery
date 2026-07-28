"""Configuration and provenance safety tests."""

from __future__ import annotations

import json
import sys
import tomllib
from typing import TYPE_CHECKING

import pytest

from scripts.local_mace_benchmark.config import (
    ConfigError,
    load_benchmark_config,
    render_effective_config,
    require_task_energy_gates,
)
from scripts.local_mace_benchmark.provenance import sha256_file

if TYPE_CHECKING:
    from pathlib import Path


def test_load_config_resolves_paths_and_tasks(model_dir: Path) -> None:
    config = load_benchmark_config(model_dir)
    assert config.logical_model_key == "local-mace-test"
    assert config.profile_model_key == "mace_mp_0"
    assert config.checkpoint_path == (model_dir / "checkpoint.model").resolve()
    assert config.output_root == (model_dir / "../runs").resolve()
    assert config.enabled_tasks == ("discovery", "kappa", "md", "diatomics")
    assert config.task_options("md")["subset_n_steps"] == 100
    assert len(sha256_file(config.checkpoint_path)) == 64

    rendered = render_effective_config(config)
    parsed = tomllib.loads(rendered)
    assert parsed["profile_model_key"] == "mace_mp_0"
    assert parsed["energy_gates"]["pass_mp_formation_energy"] is True
    assert parsed["tasks"]["discovery"]["n_shards"] == 2


@pytest.mark.parametrize(
    ("replacement", "match"),
    [
        ('checkpoint = "../outside.model"', "stay inside"),
        ('checkpoint = "/tmp/absolute.model"', "must be relative"),
        ('device = "auto"', "device"),
        ('dtype = "float16"', "dtype"),
        ("schema_version = 2", "schema_version"),
        ('profile_model_key = "emt"', "profile_model_key"),
        ("subset_n_steps = 4001", "subset_n_steps"),
        ("subset_max_z = 21", "subset_max_z"),
    ],
)
def test_config_rejects_unsafe_values(
    model_dir: Path, replacement: str, match: str
) -> None:
    config_path = model_dir / "benchmark.toml"
    text = config_path.read_text(encoding="utf-8")
    if replacement.startswith("checkpoint"):
        text = text.replace('checkpoint = "checkpoint.model"', replacement)
        (model_dir.parent / "outside.model").write_bytes(b"outside")
    elif replacement.startswith("device"):
        text = text.replace('device = "cuda"', replacement)
    elif replacement.startswith("dtype"):
        text = text.replace('dtype = "float32"', replacement)
    elif replacement.startswith("schema"):
        text = text.replace("schema_version = 1", replacement)
    elif replacement.startswith("profile"):
        text = text.replace('profile_model_key = "mace-mp-0"', replacement)
    elif replacement.startswith("subset_n_steps"):
        text = text.replace("subset_n_steps = 100", replacement)
    else:
        text = text.replace("subset_max_z = 4", replacement)
    config_path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_benchmark_config(model_dir)


def test_checkpoint_auto_detection_rejects_ambiguity(model_dir: Path) -> None:
    config_path = model_dir / "benchmark.toml"
    text = config_path.read_text(encoding="utf-8").replace(
        'checkpoint = "checkpoint.model"\n', ""
    )
    config_path.write_text(text, encoding="utf-8")
    (model_dir / "second.pt").write_bytes(b"second")
    with pytest.raises(ConfigError, match="Multiple checkpoint"):
        load_benchmark_config(model_dir)


def test_checkpoint_validation_rejects_empty_file(model_dir: Path) -> None:
    (model_dir / "checkpoint.model").write_bytes(b"")
    with pytest.raises(ConfigError, match="empty"):
        load_benchmark_config(model_dir)


def test_manifest_config_is_strict_json(model_dir: Path) -> None:
    data = load_benchmark_config(model_dir).as_manifest_dict()
    serialized = json.dumps(data, allow_nan=False)
    assert "local-mace-test" in serialized


def test_runtime_python_preserves_venv_or_symlink_path(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MBD_CURRENT_RUNTIME_PYTHON", raising=False)
    runtime_link = model_dir / "runtime-python"
    runtime_link.symlink_to(sys.executable)
    config_path = model_dir / "benchmark.toml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            'output_root = "../runs"',
            f'output_root = "../runs"\nruntime_python = "{runtime_link}"',
        ),
        encoding="utf-8",
    )
    config = load_benchmark_config(model_dir)
    assert config.runtime_python == runtime_link.absolute()
    assert config.runtime_python != runtime_link.resolve()


def test_explicit_checkpoint_override_is_hashed_as_selected_file(
    model_dir: Path,
) -> None:
    override = model_dir.parent / "explicit model with spaces.model"
    override.write_bytes(b"explicit checkpoint")
    config = load_benchmark_config(model_dir, checkpoint_override=override)
    assert config.checkpoint_path == override.resolve()
    assert config.checkpoint_relative == override.resolve()


def test_only_explicit_task_tables_are_enabled(model_dir: Path) -> None:
    config_path = model_dir / "benchmark.toml"
    text = config_path.read_text(encoding="utf-8")
    text = text[: text.index("[tasks.kappa]")]
    config_path.write_text(text, encoding="utf-8")
    assert load_benchmark_config(model_dir).enabled_tasks == ("discovery",)


def test_task_specific_energy_gate_blocks_unvalidated_discovery(
    model_dir: Path,
) -> None:
    config_path = model_dir / "benchmark.toml"
    text = config_path.read_text(encoding="utf-8").replace(
        "pass_mp_formation_energy = true",
        "pass_mp_formation_energy = false",
    )
    config_path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=r"discovery=.*PASS_MP_FORMATION_ENERGY"):
        require_task_energy_gates(load_benchmark_config(model_dir))
