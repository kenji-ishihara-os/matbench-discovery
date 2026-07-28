"""Load and validate a local MACE benchmark model directory."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from matbench_discovery.calculators import resolve_calculator_key

if TYPE_CHECKING:
    from collections.abc import Mapping

SCHEMA_VERSION: Final = 1
TASK_NAMES: Final = ("discovery", "kappa", "md", "diatomics")
MACE_PROFILE_KEYS: Final = frozenset({"mace_mp_0", "mace_mpa_0"})
CHECKPOINT_SUFFIXES: Final = frozenset({".model", ".pt", ".pth", ".ckpt"})
LOGICAL_MODEL_KEY_PATTERN: Final = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
MAX_SUBSET_MD_STEPS: Final = 4_000
MAX_SUBSET_DIATOMIC_Z: Final = 20
ENERGY_GATE_KEYS: Final = (
    "pass_force_stress",
    "pass_relative_energy",
    "pass_absolute_total_energy",
    "pass_mp_formation_energy",
)
CANONICAL_ENERGY_GATES: Final = (
    "PASS_FORCE_STRESS",
    "PASS_RELATIVE_ENERGY",
    "PASS_ABSOLUTE_TOTAL_ENERGY",
    "PASS_MP_FORMATION_ENERGY",
)
GATE_EVIDENCE_VALIDATOR: Final = (
    "scripts.local_mace_benchmark.gate_validation:v1"
)
GATE_RECORD_KEYS: Final = frozenset(
    {"status", "evidence_file", "evidence_sha256", "validator", "validated_at"}
)
TASK_ENERGY_GATES: Final = {
    "discovery": ("PASS_MP_FORMATION_ENERGY",),
    "kappa": ("PASS_FORCE_STRESS",),
    "md": ("PASS_FORCE_STRESS", "PASS_ABSOLUTE_TOTAL_ENERGY"),
    # This wrapper intentionally offers no partially publishable full task.
    "diatomics": ("PASS_RELATIVE_ENERGY", "PASS_ABSOLUTE_TOTAL_ENERGY"),
}
METRIC_FAMILY_GATE_REQUIREMENTS: Final = {
    "discovery.formation_energy_and_classification": (
        "PASS_MP_FORMATION_ENERGY",
    ),
    "kappa.force_stress_derived": ("PASS_FORCE_STRESS",),
    "md.force_stress_metrics": ("PASS_FORCE_STRESS",),
    "md.absolute_energy_metrics": ("PASS_ABSOLUTE_TOTAL_ENERGY",),
    "diatomics.shape_and_relative_energy_metrics": ("PASS_RELATIVE_ENERGY",),
    "diatomics.pbe_absolute_energy_metrics": ("PASS_ABSOLUTE_TOTAL_ENERGY",),
}

_ROOT_KEYS: Final = frozenset(
    {
        "schema_version",
        "logical_model_key",
        "profile_model_key",
        "checkpoint",
        "head",
        "dtype",
        "device",
        "runtime_python",
        "dependencies",
        "output_root",
        "provenance",
        "energy_gates",
        "gate_evidence",
        "contamination_audit",
        "tasks",
    }
)
_TASK_KEYS: Final = {
    "discovery": frozenset(
        {
            "enabled",
            "n_shards",
            "max_force",
            "max_steps",
            "ase_optimizer",
            "cell_filter",
        }
    ),
    "kappa": frozenset({"enabled", "n_shards", "dry_run_size", "retry_failures"}),
    "md": frozenset(
        {
            "enabled",
            "subset_systems",
            "subset_n_steps",
            "time_step_fs",
            "record_interval",
            "seed",
        }
    ),
    "diatomics": frozenset(
        {
            "enabled",
            "subset_max_z",
            "subset_n_points",
            "min_dist",
            "max_dist",
        }
    ),
}


class ConfigError(ValueError):
    """Raised when a model directory or benchmark.toml is unsafe or ambiguous."""


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated benchmark configuration with all filesystem paths resolved."""

    model_dir: Path
    config_path: Path
    logical_model_key: str
    profile_model_key: str
    checkpoint_relative: Path
    checkpoint_path: Path
    head: str | None
    dtype: str
    device: str
    runtime_python: Path
    dependencies: tuple[str, ...]
    provenance: dict[str, str | int | float | bool | list[str]]
    energy_gates: dict[str, bool]
    gate_evidence: dict[str, dict[str, str]]
    contamination_audit: dict[str, str]
    tasks: dict[str, dict[str, object]]
    output_root: Path

    @property
    def enabled_tasks(self) -> tuple[str, ...]:
        """Return enabled tasks in canonical runner order."""
        return tuple(
            task
            for task in TASK_NAMES
            if task in self.tasks and self.tasks[task].get("enabled", True)
        )

    def task_options(self, task: str) -> Mapping[str, object]:
        """Return validated options for one enabled task."""
        if task not in TASK_NAMES:
            raise KeyError(task)
        return self.tasks.get(task, {})

    def failed_energy_gates(self, task: str) -> tuple[str, ...]:
        """Return task-specific energy gates that lack positive evidence."""
        if task not in TASK_NAMES:
            raise KeyError(task)
        return tuple(
            gate
            for gate in TASK_ENERGY_GATES[task]
            if self.gate_evidence.get(gate, {}).get("status") != "pass"
        )

    def as_manifest_dict(self) -> dict[str, object]:
        """Return strict-JSON-compatible effective configuration data."""
        return {
            "schema_version": SCHEMA_VERSION,
            "model_dir": str(self.model_dir),
            "config_path": str(self.config_path),
            "logical_model_key": self.logical_model_key,
            "profile_model_key": self.profile_model_key,
            "checkpoint": self.checkpoint_relative.as_posix(),
            "checkpoint_resolved": str(self.checkpoint_path),
            "head": self.head,
            "dtype": self.dtype,
            "device": self.device,
            "runtime_python": str(self.runtime_python),
            "dependencies": list(self.dependencies),
            "provenance": self.provenance,
            "legacy_unbound_energy_gates": self.energy_gates,
            "gate_evidence": self.gate_evidence,
            "contamination_audit": self.contamination_audit,
            "metric_family_gate_requirements": {
                key: list(value)
                for key, value in METRIC_FAMILY_GATE_REQUIREMENTS.items()
            },
            "metric_family_partial_results": False,
            "tasks": self.tasks,
            "output_root": str(self.output_root),
        }


def _expect_mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ConfigError(f"{label} must be a TOML table")
    return value


def _expect_positive_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ConfigError(f"{label} must be a positive integer")
    return value


def _expect_finite_number(value: object, label: str) -> float:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise ConfigError(f"{label} must be a finite number")
    return float(value)


def _validate_task(task: str, raw: object) -> dict[str, object]:
    settings = _expect_mapping(raw, f"tasks.{task}")
    if unknown := set(settings) - _TASK_KEYS[task]:
        raise ConfigError(f"Unknown tasks.{task} keys: {sorted(unknown)}")
    enabled = settings.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError(f"tasks.{task}.enabled must be true or false")
    validated: dict[str, object] = {"enabled": enabled}

    if task in {"discovery", "kappa"} and "n_shards" in settings:
        validated["n_shards"] = _expect_positive_int(
            settings["n_shards"], f"tasks.{task}.n_shards"
        )
    if task == "discovery":
        for key in ("max_force",):
            if key in settings:
                value = _expect_finite_number(settings[key], f"tasks.{task}.{key}")
                if value <= 0:
                    raise ConfigError(f"tasks.{task}.{key} must be positive")
                validated[key] = value
        if "max_steps" in settings:
            validated["max_steps"] = _expect_positive_int(
                settings["max_steps"], "tasks.discovery.max_steps"
            )
        for key in ("ase_optimizer", "cell_filter"):
            if key in settings:
                if not isinstance(settings[key], str) or not settings[key]:
                    raise ConfigError(
                        f"tasks.discovery.{key} must be a non-empty string"
                    )
                validated[key] = settings[key]
    elif task == "kappa":
        if "dry_run_size" in settings:
            validated["dry_run_size"] = _expect_positive_int(
                settings["dry_run_size"], "tasks.kappa.dry_run_size"
            )
        retry_failures = settings.get("retry_failures", False)
        if not isinstance(retry_failures, bool):
            raise ConfigError("tasks.kappa.retry_failures must be true or false")
        validated["retry_failures"] = retry_failures
    elif task == "md":
        if "subset_systems" in settings:
            systems = settings["subset_systems"]
            if (
                not isinstance(systems, list)
                or not systems
                or any(not isinstance(item, str) or not item for item in systems)
            ):
                raise ConfigError(
                    "tasks.md.subset_systems must be a non-empty string array"
                )
            if len(set(systems)) != len(systems):
                raise ConfigError("tasks.md.subset_systems contains duplicates")
            validated["subset_systems"] = systems
        subset_steps = _expect_positive_int(
            settings.get("subset_n_steps", 200), "tasks.md.subset_n_steps"
        )
        if subset_steps > MAX_SUBSET_MD_STEPS:
            raise ConfigError(
                f"tasks.md.subset_n_steps must be <= {MAX_SUBSET_MD_STEPS}"
            )
        validated["subset_n_steps"] = subset_steps
        for key in ("time_step_fs",):
            if key in settings:
                value = _expect_finite_number(settings[key], f"tasks.md.{key}")
                if value <= 0:
                    raise ConfigError(f"tasks.md.{key} must be positive")
                validated[key] = value
        for key in ("record_interval",):
            if key in settings:
                validated[key] = _expect_positive_int(settings[key], f"tasks.md.{key}")
        if "seed" in settings:
            seed = settings["seed"]
            if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
                raise ConfigError("tasks.md.seed must be a non-negative integer")
            validated["seed"] = seed
    elif task == "diatomics":
        max_z = _expect_positive_int(
            settings.get("subset_max_z", 3), "tasks.diatomics.subset_max_z"
        )
        if max_z > MAX_SUBSET_DIATOMIC_Z:
            raise ConfigError(
                f"tasks.diatomics.subset_max_z must be <= {MAX_SUBSET_DIATOMIC_Z}"
            )
        validated["subset_max_z"] = max_z
        n_points = _expect_positive_int(
            settings.get("subset_n_points", 20),
            "tasks.diatomics.subset_n_points",
        )
        if n_points < 5:
            raise ConfigError("tasks.diatomics.subset_n_points must be >= 5")
        validated["subset_n_points"] = n_points
        min_dist = _expect_finite_number(
            settings.get("min_dist", 0.1), "tasks.diatomics.min_dist"
        )
        max_dist = _expect_finite_number(
            settings.get("max_dist", 6.0), "tasks.diatomics.max_dist"
        )
        if min_dist <= 0 or max_dist <= min_dist:
            raise ConfigError(
                "tasks.diatomics distances must satisfy 0 < min_dist < max_dist"
            )
        validated["min_dist"] = min_dist
        validated["max_dist"] = max_dist
    return validated


def _resolve_checkpoint(model_dir: Path, configured: object) -> tuple[Path, Path]:
    if configured is None:
        candidates = sorted(
            path
            for path in model_dir.iterdir()
            if path.is_file() and path.suffix.casefold() in CHECKPOINT_SUFFIXES
        )
        if not candidates:
            raise ConfigError(
                "No checkpoint configured and no checkpoint candidate found in "
                f"{model_dir}"
            )
        if len(candidates) > 1:
            raise ConfigError(
                "Multiple checkpoint candidates found; set checkpoint explicitly: "
                f"{[path.name for path in candidates]}"
            )
        checkpoint_path = candidates[0].resolve()
        relative = Path(checkpoint_path.name)
    else:
        if not isinstance(configured, str) or not configured.strip():
            raise ConfigError("checkpoint must be a non-empty relative path")
        relative = Path(configured)
        if relative.is_absolute():
            raise ConfigError("checkpoint must be relative to the model directory")
        checkpoint_path = (model_dir / relative).resolve()
        if not checkpoint_path.is_relative_to(model_dir):
            raise ConfigError("checkpoint must stay inside the model directory")

    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
        raise ConfigError(
            f"Checkpoint is missing, empty, or not a file: {checkpoint_path}"
        )
    return relative, checkpoint_path


def _validate_provenance(
    raw: object,
) -> dict[str, str | int | float | bool | list[str]]:
    table = _expect_mapping(raw, "provenance")
    validated: dict[str, str | int | float | bool | list[str]] = {}
    for key, value in table.items():
        if isinstance(value, str | int | float | bool):
            if isinstance(value, float) and not math.isfinite(value):
                raise ConfigError(f"provenance.{key} must be finite")
            validated[key] = value
        elif isinstance(value, list) and all(isinstance(item, str) for item in value):
            validated[key] = value
        else:
            raise ConfigError(
                f"provenance.{key} must be a scalar or an array of strings"
            )
    return validated


def _validate_energy_gates(raw: object) -> dict[str, bool]:
    """Parse legacy booleans without treating them as scientific evidence."""
    table = _expect_mapping(raw, "energy_gates")
    if unknown := set(table) - set(ENERGY_GATE_KEYS):
        raise ConfigError(f"Unknown energy_gates keys: {sorted(unknown)}")
    validated: dict[str, bool] = {}
    for key in ENERGY_GATE_KEYS:
        value = table.get(key, False)
        if not isinstance(value, bool):
            raise ConfigError(f"energy_gates.{key} must be true or false")
        validated[key] = value
    return validated


def _validate_gate_record(raw: object, label: str) -> dict[str, str]:
    table = _expect_mapping(raw, label)
    if unknown := set(table) - GATE_RECORD_KEYS:
        raise ConfigError(f"Unknown {label} keys: {sorted(unknown)}")
    status = table.get("status", "blocked")
    if status not in {"pass", "fail", "blocked"}:
        raise ConfigError(f"{label}.status must be pass, fail, or blocked")
    validated = {"status": str(status)}
    for key in ("evidence_file", "evidence_sha256", "validator", "validated_at"):
        value = table.get(key, "")
        if not isinstance(value, str):
            raise ConfigError(f"{label}.{key} must be a string")
        validated[key] = value
    evidence_file = Path(validated["evidence_file"])
    if evidence_file.is_absolute() or ".." in evidence_file.parts:
        raise ConfigError(f"{label}.evidence_file must stay inside the model directory")
    digest = validated["evidence_sha256"]
    if digest and (
        len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
    ):
        raise ConfigError(f"{label}.evidence_sha256 must be a lowercase SHA-256")
    return validated


def _validate_gate_evidence(raw: object) -> dict[str, dict[str, str]]:
    table = _expect_mapping(raw, "gate_evidence")
    if unknown := set(table) - set(CANONICAL_ENERGY_GATES):
        raise ConfigError(f"Unknown gate_evidence keys: {sorted(unknown)}")
    return {
        gate: _validate_gate_record(record, f"gate_evidence.{gate}")
        for gate, record in table.items()
    }


def require_task_energy_gates(config: BenchmarkConfig) -> None:
    """Require evidence-bound task gates and benchmark-independence evidence."""
    from scripts.local_mace_benchmark.gate_validation import validate_scientific_gates

    report = validate_scientific_gates(config)
    failures = report["task_failures"]
    if failures:
        rendered = ", ".join(
            f"{task}={list(gates)}" for task, gates in failures.items()
        )
        raise ConfigError(
            "Task-specific energy validation gates are not satisfied: "
            f"{rendered}. Legacy booleans are not evidence. Full/scored results "
            "also require a hash-verified PASS_BENCHMARK_INDEPENDENCE audit."
        )


def load_benchmark_config(
    model_dir: str | Path,
    *,
    default_output_root: str | Path | None = None,
    checkpoint_override: str | Path | None = None,
    runtime_python_override: str | Path | None = None,
) -> BenchmarkConfig:
    """Load ``benchmark.toml`` and fail closed on unsafe or ambiguous values."""
    resolved_model_dir = Path(model_dir).expanduser().resolve()
    if not resolved_model_dir.is_dir():
        raise ConfigError(f"Model directory does not exist: {resolved_model_dir}")
    config_path = resolved_model_dir / "benchmark.toml"
    try:
        with config_path.open("rb") as file:
            raw = tomllib.load(file)
    except FileNotFoundError as exc:
        raise ConfigError(f"Missing benchmark.toml in {resolved_model_dir}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {config_path}: {exc}") from exc

    if unknown := set(raw) - _ROOT_KEYS:
        raise ConfigError(f"Unknown benchmark.toml keys: {sorted(unknown)}")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ConfigError(f"schema_version must be {SCHEMA_VERSION}")

    logical_model_key = raw.get("logical_model_key")
    if not isinstance(
        logical_model_key, str
    ) or not LOGICAL_MODEL_KEY_PATTERN.fullmatch(logical_model_key):
        raise ConfigError(
            f"logical_model_key must match {LOGICAL_MODEL_KEY_PATTERN.pattern!r}"
        )

    profile_ref = raw.get("profile_model_key", "mace-mp-0")
    if not isinstance(profile_ref, str):
        raise ConfigError("profile_model_key must be a string")
    try:
        profile_model_key = resolve_calculator_key(profile_ref)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if profile_model_key not in MACE_PROFILE_KEYS:
        raise ConfigError(
            f"profile_model_key must be one of {sorted(MACE_PROFILE_KEYS)}, "
            f"got {profile_ref!r}"
        )

    configured_checkpoint: object = raw.get("checkpoint")
    if checkpoint_override is not None:
        override_path = Path(checkpoint_override).expanduser().resolve()
        if not override_path.is_file() or override_path.stat().st_size == 0:
            raise ConfigError(
                f"Checkpoint override is missing, empty, or not a file: {override_path}"
            )
        checkpoint_relative = override_path
        checkpoint_path = override_path
    else:
        checkpoint_relative, checkpoint_path = _resolve_checkpoint(
            resolved_model_dir, configured_checkpoint
        )
    head = raw.get("head")
    if head is not None and (not isinstance(head, str) or not head.strip()):
        raise ConfigError("head must be a non-empty string when specified")
    dtype = raw.get("dtype", "float64")
    if dtype not in {"float32", "float64"}:
        raise ConfigError("dtype must be 'float32' or 'float64'")
    device = raw.get("device", "cuda")
    if device not in {"cpu", "cuda"}:
        raise ConfigError("device must be 'cpu' or 'cuda'")
    configured_runtime = (
        runtime_python_override
        or os.environ.get("MBD_CURRENT_RUNTIME_PYTHON")
        or raw.get("runtime_python")
        or sys.executable
    )
    if not isinstance(configured_runtime, str | Path) or not str(configured_runtime):
        raise ConfigError("runtime_python must be a non-empty path")
    runtime_path = Path(configured_runtime).expanduser()
    if not runtime_path.is_absolute():
        runtime_path = resolved_model_dir / runtime_path
    # Do not resolve a venv's interpreter symlink to the system Python.
    runtime_python = Path(os.path.abspath(runtime_path))
    if not runtime_python.is_file() or not os.access(runtime_python, os.X_OK):
        raise ConfigError(
            f"runtime_python is missing or not executable: {runtime_python}"
        )

    dependencies = raw.get("dependencies", [])
    if not isinstance(dependencies, list) or any(
        not isinstance(item, str) or not item for item in dependencies
    ):
        raise ConfigError("dependencies must be an array of non-empty strings")

    raw_tasks = _expect_mapping(raw.get("tasks", {}), "tasks")
    if unknown_tasks := set(raw_tasks) - set(TASK_NAMES):
        raise ConfigError(f"Unknown tasks: {sorted(unknown_tasks)}")
    tasks = {
        task: _validate_task(task, task_raw) for task, task_raw in raw_tasks.items()
    }
    if not any(settings.get("enabled", True) for settings in tasks.values()):
        raise ConfigError("At least one task must be enabled")
    if not tasks:
        raise ConfigError("At least one tasks.<name> table is required")

    configured_output = raw.get("output_root")
    if configured_output is None:
        output_root = Path(
            default_output_root
            if default_output_root is not None
            else resolved_model_dir.parent / "mbd-runs"
        )
    elif not isinstance(configured_output, str) or not configured_output:
        raise ConfigError("output_root must be a non-empty path string")
    else:
        configured_path = Path(configured_output).expanduser()
        output_root = (
            configured_path
            if configured_path.is_absolute()
            else resolved_model_dir / configured_path
        )
    output_root = output_root.resolve()

    provenance = _validate_provenance(raw.get("provenance", {}))
    energy_gates = _validate_energy_gates(raw.get("energy_gates", {}))
    gate_evidence = _validate_gate_evidence(raw.get("gate_evidence", {}))
    contamination_audit = _validate_gate_record(
        raw.get("contamination_audit", {}),
        "contamination_audit",
    )
    return BenchmarkConfig(
        model_dir=resolved_model_dir,
        config_path=config_path,
        logical_model_key=logical_model_key,
        profile_model_key=profile_model_key,
        checkpoint_relative=checkpoint_relative,
        checkpoint_path=checkpoint_path,
        head=head,
        dtype=dtype,
        device=device,
        runtime_python=runtime_python,
        dependencies=tuple(dependencies),
        provenance=provenance,
        energy_gates=energy_gates,
        gate_evidence=gate_evidence,
        contamination_audit=contamination_audit,
        tasks=tasks,
        output_root=output_root,
    )


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return str(value).casefold()
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int | float):
        return str(value)
    if isinstance(value, list | tuple):
        return f"[{', '.join(_toml_value(item) for item in value)}]"
    raise TypeError(f"Cannot serialize {type(value).__name__} to TOML")


def render_effective_config(config: BenchmarkConfig) -> str:
    """Render the validated effective config without introducing a TOML dependency."""
    lines = [
        f"schema_version = {SCHEMA_VERSION}",
        f"logical_model_key = {_toml_value(config.logical_model_key)}",
        f"profile_model_key = {_toml_value(config.profile_model_key)}",
        f"checkpoint = {_toml_value(config.checkpoint_relative.as_posix())}",
        *([f"head = {_toml_value(config.head)}"] if config.head is not None else []),
        f"dtype = {_toml_value(config.dtype)}",
        f"device = {_toml_value(config.device)}",
        f"runtime_python = {_toml_value(str(config.runtime_python))}",
        f"dependencies = {_toml_value(config.dependencies)}",
        f"output_root = {_toml_value(str(config.output_root))}",
    ]
    if config.provenance:
        lines.extend(("", "[provenance]"))
        lines.extend(
            f"{key} = {_toml_value(value)}"
            for key, value in sorted(config.provenance.items())
        )
    lines.extend(("", "[energy_gates]"))
    lines.extend(
        f"{key} = {_toml_value(config.energy_gates[key])}"
        for key in ENERGY_GATE_KEYS
    )
    for gate in CANONICAL_ENERGY_GATES:
        if gate not in config.gate_evidence:
            continue
        lines.extend(("", f"[gate_evidence.{gate}]"))
        lines.extend(
            f"{key} = {_toml_value(value)}"
            for key, value in sorted(config.gate_evidence[gate].items())
        )
    if config.contamination_audit:
        lines.extend(("", "[contamination_audit]"))
        lines.extend(
            f"{key} = {_toml_value(value)}"
            for key, value in sorted(config.contamination_audit.items())
        )
    for task in TASK_NAMES:
        if task not in config.tasks:
            continue
        lines.extend(("", f"[tasks.{task}]"))
        lines.extend(
            f"{key} = {_toml_value(value)}"
            for key, value in sorted(config.tasks[task].items())
        )
    return "\n".join(lines) + "\n"
