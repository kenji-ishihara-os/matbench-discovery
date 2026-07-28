"""Validate evidence-bound energy and benchmark-independence gates."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

from scripts.local_mace_benchmark.config import (
    CANONICAL_ENERGY_GATES,
    GATE_EVIDENCE_VALIDATOR,
    METRIC_FAMILY_GATE_REQUIREMENTS,
    TASK_ENERGY_GATES,
)
from scripts.local_mace_benchmark.provenance import sha256_file

if TYPE_CHECKING:
    from scripts.local_mace_benchmark.config import BenchmarkConfig

EVIDENCE_SCHEMA_VERSION: Final = 1
REQUIRED_PROVENANCE_ARTIFACTS: Final = (
    "model_config",
    "training_config",
    "training_data_manifest",
    "training_code",
    "head_map",
    "e0_scale_shift",
    "per_dataset_dft_metadata",
    "mixed_dataset_alignment",
    "independent_validation",
)
REQUIRED_DECLARATIONS: Final = (
    "mace_version",
    "model_class_and_dtype",
    "element_coverage",
    "zbl_policy",
    "heads",
    "e0_scale_shift",
    "energy_output_meaning",
    "units_and_stress_convention",
    "per_dataset_dft_metadata",
    "mixed_dataset_alignment_equation",
    "mixed_dataset_alignment_references",
    "mp2020_compatibility_metadata",
)
CONTAMINATION_CHECKS: Final = (
    "wbm_exact_id_structure_label_overlap",
    "phonondb_103_overlap",
    "dynamat_reference_overlap",
    "diatomic_reference_overlap",
    "train_validation_test_derivation_history",
)
_PLACEHOLDERS: Final = (
    "replace-with",
    "placeholder",
    "todo",
    "tbd",
    "unknown",
    "/path/to/",
)


def energy_gate_evidence_schema() -> dict[str, object]:
    """Return the canonical schema contract used by examples and the validator."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "required_top_level": [
            "schema_version",
            "gate",
            "status",
            "checkpoint_sha256",
            "declarations",
            "provenance_artifacts",
            "independent_validation",
        ],
        "allowed_gates": list(CANONICAL_ENERGY_GATES),
        "required_declarations": list(REQUIRED_DECLARATIONS),
        "required_provenance_artifacts": list(REQUIRED_PROVENANCE_ARTIFACTS),
        "artifact_record": {"required": ["path", "sha256"]},
        "independent_validation": {
            "required": ["status", "independent", "validator"]
        },
        "validator": GATE_EVIDENCE_VALIDATOR,
    }


def contamination_audit_schema() -> dict[str, object]:
    """Return the canonical benchmark-independence evidence contract."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "gate": "PASS_BENCHMARK_INDEPENDENCE",
        "required_top_level": [
            "schema_version",
            "gate",
            "status",
            "checkpoint_sha256",
            "auditor",
            "checks",
        ],
        "required_checks": list(CONTAMINATION_CHECKS),
        "check_record": {"required": ["status", "evidence"]},
        "validator": GATE_EVIDENCE_VALIDATOR,
    }


def _read_object(path: Path) -> dict[str, object]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return loaded


def _non_placeholder(value: object) -> bool:
    if value in (None, "", [], {}):
        return False
    rendered = json.dumps(value, sort_keys=True).casefold()
    return not any(marker in rendered for marker in _PLACEHOLDERS)


def _parse_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("timestamp must be a non-empty ISO-8601 string")
    normalized = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a timezone")
    return parsed.astimezone(UTC)


def _inside_model_dir(model_dir: Path, relative: object, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} path must be a non-empty relative string")
    path_value = Path(relative)
    if path_value.is_absolute():
        raise ValueError(f"{label} path must be relative to the model directory")
    resolved = (model_dir / path_value).resolve()
    if not resolved.is_relative_to(model_dir):
        raise ValueError(f"{label} path escapes the model directory")
    return resolved


def _validate_artifacts(
    model_dir: Path, artifacts: object
) -> dict[str, dict[str, object]]:
    if not isinstance(artifacts, Mapping):
        raise TypeError("provenance_artifacts must be an object")
    results: dict[str, dict[str, object]] = {}
    for name in REQUIRED_PROVENANCE_ARTIFACTS:
        raw = artifacts.get(name)
        if not isinstance(raw, Mapping):
            raise TypeError(f"Missing provenance_artifacts.{name}")
        path = _inside_model_dir(model_dir, raw.get("path"), name)
        expected = raw.get("sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"provenance_artifacts.{name}.sha256 is invalid")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"provenance_artifacts.{name} hash mismatch: {actual} != {expected}"
            )
        results[name] = {
            "path": str(path),
            "sha256": actual,
            "size_bytes": path.stat().st_size,
        }
    return results


def validate_energy_gate(
    config: BenchmarkConfig, gate: str
) -> dict[str, object]:
    """Validate one gate record, its evidence JSON, and all bound provenance files."""
    if gate not in CANONICAL_ENERGY_GATES:
        raise ValueError(f"Unknown energy gate: {gate}")
    record = config.gate_evidence.get(gate)
    if not isinstance(record, Mapping):
        return {"status": "blocked", "reason": "missing gate_evidence record"}
    try:
        if record.get("status") != "pass":
            raise ValueError(f"record status is {record.get('status')!r}, not pass")
        if record.get("validator") != GATE_EVIDENCE_VALIDATOR:
            raise ValueError("validator name/version does not match")
        _parse_timestamp(record.get("validated_at"))
        evidence_path = _inside_model_dir(
            config.model_dir, record.get("evidence_file"), gate
        )
        actual_evidence_sha = sha256_file(evidence_path)
        if actual_evidence_sha != record.get("evidence_sha256"):
            raise ValueError("evidence_file SHA-256 does not match gate record")
        evidence = _read_object(evidence_path)
        if evidence.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
            raise ValueError("evidence schema_version must be 1")
        if evidence.get("gate") != gate or evidence.get("status") != "pass":
            raise ValueError("evidence gate/status does not match the record")
        checkpoint_sha = sha256_file(config.checkpoint_path)
        if evidence.get("checkpoint_sha256") != checkpoint_sha:
            raise ValueError("evidence is bound to a different checkpoint")
        declarations = evidence.get("declarations")
        if not isinstance(declarations, Mapping):
            raise TypeError("evidence declarations must be an object")
        missing_declarations = [
            key
            for key in REQUIRED_DECLARATIONS
            if not _non_placeholder(declarations.get(key))
        ]
        if missing_declarations:
            raise ValueError(
                f"missing/placeholder declarations: {missing_declarations}"
            )
        validation = evidence.get("independent_validation")
        if (
            not isinstance(validation, Mapping)
            or validation.get("status") != "pass"
            or validation.get("independent") is not True
            or not _non_placeholder(validation.get("validator"))
        ):
            raise ValueError("independent_validation is not an independent pass")
        artifacts = _validate_artifacts(
            config.model_dir, evidence.get("provenance_artifacts")
        )
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        return {"status": "blocked", "reason": f"{type(exc).__name__}: {exc}"}
    return {
        "status": "pass",
        "evidence_file": str(evidence_path),
        "evidence_sha256": actual_evidence_sha,
        "checkpoint_sha256": checkpoint_sha,
        "validated_at": record["validated_at"],
        "provenance_artifacts": artifacts,
    }


def validate_contamination_audit(config: BenchmarkConfig) -> dict[str, object]:
    """Require a hash-bound PASS_BENCHMARK_INDEPENDENCE audit."""
    record = config.contamination_audit
    try:
        if record.get("status") != "pass":
            raise ValueError("contamination_audit status is not pass")
        if record.get("validator") != GATE_EVIDENCE_VALIDATOR:
            raise ValueError("contamination_audit validator name/version differs")
        _parse_timestamp(record.get("validated_at"))
        evidence_path = _inside_model_dir(
            config.model_dir,
            record.get("evidence_file"),
            "contamination_audit",
        )
        actual_sha = sha256_file(evidence_path)
        if actual_sha != record.get("evidence_sha256"):
            raise ValueError("contamination audit SHA-256 does not match")
        evidence = _read_object(evidence_path)
        if (
            evidence.get("schema_version") != EVIDENCE_SCHEMA_VERSION
            or evidence.get("status") != "pass"
            or evidence.get("gate") != "PASS_BENCHMARK_INDEPENDENCE"
        ):
            raise ValueError("contamination audit schema/gate/status is invalid")
        if evidence.get("checkpoint_sha256") != sha256_file(config.checkpoint_path):
            raise ValueError("contamination audit is bound to another checkpoint")
        if not _non_placeholder(evidence.get("auditor")):
            raise ValueError("contamination audit lacks an identified auditor")
        checks = evidence.get("checks")
        if not isinstance(checks, Mapping):
            raise TypeError("contamination audit checks must be an object")
        failed = [
            name
            for name in CONTAMINATION_CHECKS
            if not isinstance(checks.get(name), Mapping)
            or checks[name].get("status") != "pass"
            or not _non_placeholder(checks[name].get("evidence"))
        ]
        if failed:
            raise ValueError(f"missing/non-pass contamination checks: {failed}")
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        TypeError,
        ValueError,
    ) as exc:
        return {"status": "blocked", "reason": f"{type(exc).__name__}: {exc}"}
    return {
        "status": "pass",
        "gate": "PASS_BENCHMARK_INDEPENDENCE",
        "evidence_file": str(evidence_path),
        "evidence_sha256": actual_sha,
    }


def validate_scientific_gates(config: BenchmarkConfig) -> dict[str, object]:
    """Return task and metric-family publishability from actual evidence."""
    energy = {
        gate: validate_energy_gate(config, gate)
        for gate in CANONICAL_ENERGY_GATES
    }
    contamination = validate_contamination_audit(config)
    task_failures: dict[str, tuple[str, ...]] = {}
    for task in config.enabled_tasks:
        failed = [
            gate
            for gate in TASK_ENERGY_GATES[task]
            if energy[gate]["status"] != "pass"
        ]
        if contamination["status"] != "pass":
            failed.append("PASS_BENCHMARK_INDEPENDENCE")
        if failed:
            task_failures[task] = tuple(failed)
    metric_families = {
        family: {
            "required_gates": list(gates),
            "publishable": all(energy[gate]["status"] == "pass" for gate in gates)
            and contamination["status"] == "pass",
        }
        for family, gates in METRIC_FAMILY_GATE_REQUIREMENTS.items()
    }
    return {
        "schema_version": 1,
        "energy_gates": energy,
        "contamination_audit": contamination,
        "task_failures": task_failures,
        "metric_family_gate_requirements": metric_families,
        "metric_family_partial_results": False,
        "scientific_full_publishable": not task_failures,
    }
