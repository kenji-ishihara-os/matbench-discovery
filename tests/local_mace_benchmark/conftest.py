"""Fixtures for local MACE benchmark wrapper tests."""

from pathlib import Path

import pytest


@pytest.fixture(name="model_dir")
def model_dir_fixture(tmp_path: Path) -> Path:
    """Create a valid fake model directory without a real ML checkpoint."""
    model_dir = tmp_path / "model directory"
    model_dir.mkdir()
    (model_dir / "checkpoint.model").write_bytes(b"fake checkpoint")
    (model_dir / "benchmark.toml").write_text(
        """
schema_version = 1
logical_model_key = "local-mace-test"
profile_model_key = "mace-mp-0"
checkpoint = "checkpoint.model"
dtype = "float32"
device = "cuda"
dependencies = ["mace-torch==0.test"]
output_root = "../runs"

[provenance]
training_commit = "abc123"

[energy_gates]
pass_force_stress = true
pass_relative_energy = true
pass_absolute_total_energy = true
pass_mp_formation_energy = true

[tasks.discovery]
n_shards = 2
max_steps = 5

[tasks.kappa]
n_shards = 3
dry_run_size = 2

[tasks.md]
subset_systems = ["bulkAu_1500K_Kapil"]
subset_n_steps = 100

[tasks.diatomics]
subset_max_z = 4
subset_n_points = 12
""".lstrip(),
        encoding="utf-8",
    )
    return model_dir
