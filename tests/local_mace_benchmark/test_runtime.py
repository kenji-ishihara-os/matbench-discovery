"""Current-compatible runtime provenance tests."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from scripts.local_mace_benchmark.runtime import build_runtime_profile, canonical_hash


def test_runtime_profile_hash_is_stable_and_protocol_sensitive() -> None:
    first = build_runtime_profile(
        sys.executable,
        repository_commit="a" * 40,
        protocol={"dtype": "float64", "max_steps": 500},
        requested_dependencies=("mace-torch",),
    )
    second = build_runtime_profile(
        sys.executable,
        repository_commit="a" * 40,
        protocol={"dtype": "float64", "max_steps": 500},
        requested_dependencies=("mace-torch",),
    )
    changed = build_runtime_profile(
        sys.executable,
        repository_commit="a" * 40,
        protocol={"dtype": "float32", "max_steps": 500},
        requested_dependencies=("mace-torch",),
    )
    assert first["runtime_profile_hash"] == second["runtime_profile_hash"]
    assert first["runtime_profile_hash"] != changed["runtime_profile_hash"]
    assert canonical_hash({"b": 2, "a": 1}) == canonical_hash({"a": 1, "b": 2})


def test_resolved_current_runtime_import_contract() -> None:
    runtime_python = os.environ.get("MBD_CURRENT_RUNTIME_PYTHON")
    if not runtime_python:
        pytest.skip("set MBD_CURRENT_RUNTIME_PYTHON for the resolved-runtime contract")
    result = subprocess.run(
        [
            runtime_python,
            "-c",
            (
                "import ase, mace, matbench_discovery, numpy, pandas, pymatgen, torch; "
                "from mace.calculators import mace_mp; "
                "assert callable(mace_mp); "
                "assert torch.__version__"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
