"""Audit MACE energy conventions against the current Discovery writer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Final

import pandas as pd

from matbench_discovery.energy import mp_elemental_ref_energies
from matbench_discovery.enums import DataFiles, Model
from matbench_discovery.phonons.pipeline import atomic_write_json
from scripts.local_mace_benchmark.gate_validation import (
    contamination_audit_schema,
    energy_gate_evidence_schema,
)
from scripts.local_mace_benchmark.provenance import sha256_file, utc_now
from scripts.local_mace_benchmark.runtime import canonical_hash

REFERENCE_MODELS: Final = ("mace-mp-0", "mace-mpa-0")
CUSTOM_PROVENANCE_REQUIREMENTS: Final = {
    "checkpoint_sha256": "exact checkpoint bytes",
    "model_config_sha256": "resolved architecture/model configuration",
    "training_config_sha256": "resolved training configuration",
    "training_data_manifest_sha256": "immutable per-dataset file manifest",
    "training_code_sha256_or_commit": "exact training code state",
    "mace_version": "MACE package/version or source commit",
    "model_class_and_dtype": "model class, parameter dtype and inference dtype",
    "element_coverage": "atomic numbers/elements supported by the checkpoint",
    "zbl_policy": "ZBL enabled/disabled and parameters",
    "heads": "available heads and selected inference head",
    "e0_scale_shift": "per-head E0s, scale and shift",
    "energy_output_meaning": "absolute/relative and total/per-atom semantics",
    "units_and_stress_convention": "energy/force/stress units, sign and Voigt order",
    "per_dataset_dft_metadata": (
        "functional, pseudopotential, corrections and reference conventions"
    ),
    "mixed_dataset_alignment_equation": "explicit equation used to align datasets",
    "mixed_dataset_alignment_references": "source/reference for every fitted alignment",
    "mp2020_compatibility_metadata": "compatibility/correction assumptions",
    "independent_validation": (
        "held-out non-WBM evidence for energy/force/stress conventions"
    ),
}
CUSTOM_TASK_GATES: Final = {
    "PASS_FORCE_STRESS": {
        "required_for": ["kappa", "md.force_and_stress_metrics"],
        "status": "blocked_missing_evidence",
    },
    "PASS_RELATIVE_ENERGY": {
        "required_for": ["diatomics.shape_and_relative_energy_metrics"],
        "status": "blocked_missing_evidence",
    },
    "PASS_ABSOLUTE_TOTAL_ENERGY": {
        "required_for": [
            "md.absolute_energy_metrics",
            "diatomics.pbe_absolute_energy_metrics",
        ],
        "status": "blocked_missing_evidence",
    },
    "PASS_MP_FORMATION_ENERGY": {
        "required_for": ["discovery"],
        "depends_on": [
            "PASS_ABSOLUTE_TOTAL_ENERGY",
            "MP2020 compatibility",
            "MBD elemental references",
            "independent validation",
        ],
        "status": "blocked_missing_evidence",
    },
}


def _read_json(path: Path) -> dict[str, object]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return loaded


def _checkpoint_energy_metadata(contract: dict[str, object]) -> dict[str, object]:
    devices = contract.get("devices")
    cpu = devices.get("cpu") if isinstance(devices, dict) else None
    metadata = cpu.get("model_metadata") if isinstance(cpu, dict) else None
    if not isinstance(metadata, dict):
        return {
            "status": "fail",
            "reason": "CPU calculator contract has no MACE model metadata",
        }
    atomic_numbers = metadata.get("atomic_numbers")
    atomic_energies = metadata.get("atomic_energies_fn.atomic_energies")
    return {
        "status": (
            "pass"
            if isinstance(atomic_numbers, list)
            and isinstance(atomic_energies, list)
            and len(atomic_numbers) > 0
            else "fail"
        ),
        "atomic_number_count": (
            len(atomic_numbers) if isinstance(atomic_numbers, list) else None
        ),
        "atomic_energies_shape": (
            [len(atomic_energies)] if isinstance(atomic_energies, list) else None
        ),
        "heads": metadata.get("heads"),
        "parameter_dtype": metadata.get("parameter_dtype"),
        "checkpoint_internal_E0s": atomic_energies,
        "atomic_numbers": atomic_numbers,
        "interpretation": (
            "Checkpoint E0s are internal to MACE total-energy prediction. The "
            "Discovery writer must not add or subtract them a second time."
        ),
    }


def _bounded_discovery_comparison(model_key: str, run_dir: Path) -> dict[str, object]:
    paths = sorted((run_dir / "discovery").rglob("*-discovery.csv.gz"))
    if len(paths) != 1:
        return {
            "status": "not_available",
            "reason": f"expected one dry-run Discovery CSV, found {len(paths)}",
        }
    current = pd.read_csv(paths[0]).set_index("material_id")["e_form_per_atom"]
    official = pd.read_csv(Model.from_ref(model_key).discovery_path).set_index(
        "material_id"
    )["e_form_per_atom"]
    common = current.index.intersection(official.index)
    if len(common) == 0:
        return {"status": "fail", "reason": "no common canonical IDs"}
    comparison = pd.DataFrame(
        {
            "current_runtime": current.loc[common],
            "official_artifact": official.loc[common],
        }
    )
    comparison["delta_eV_per_atom"] = (
        comparison["current_runtime"] - comparison["official_artifact"]
    )
    return {
        "status": "observed_not_calibrated",
        "artifact": str(paths[0]),
        "n_common_ids": len(common),
        "mean_delta_eV_per_atom": float(comparison["delta_eV_per_atom"].mean()),
        "mae_delta_eV_per_atom": float(comparison["delta_eV_per_atom"].abs().mean()),
        "rows": comparison.reset_index().to_dict(orient="records"),
        "interpretation": (
            "Diagnostic only. No offset is fitted or applied; dry-run relaxations "
            "are not substituted for full benchmark metrics."
        ),
    }


def build_energy_audit(
    *,
    repo_root: str | Path,
    output_dir: str | Path,
    run_dirs: dict[str, Path] | None = None,
) -> dict[str, object]:
    """Build machine-readable and Markdown audits from contracts and source."""
    root = Path(repo_root).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_dirs = run_dirs or {}
    model_results: dict[str, dict[str, object]] = {}
    for model_key in REFERENCE_MODELS:
        contract_path = out / f"{model_key}-calculator-contract.json"
        if not contract_path.is_file():
            model_results[model_key] = {
                "status": "not_available",
                "reason": f"missing calculator contract {contract_path}",
            }
            continue
        contract = _read_json(contract_path)
        checkpoint_metadata = _checkpoint_energy_metadata(contract)
        result: dict[str, object] = {
            "status": (
                "pass"
                if contract.get("strict_overall") == "pass"
                and checkpoint_metadata["status"] == "pass"
                else "fail"
            ),
            "calculator_contract": contract.get("strict_overall"),
            "checkpoint": contract.get("checkpoint"),
            "head_requested": contract.get("head"),
            "checkpoint_energy_metadata": checkpoint_metadata,
        }
        if model_key in run_dirs:
            result["bounded_current_vs_official"] = _bounded_discovery_comparison(
                model_key, run_dirs[model_key]
            )
        model_results[model_key] = result

    elemental_refs = {
        key: float(value) for key, value in sorted(mp_elemental_ref_energies.items())
    }
    custom_contract: dict[str, object] = {
        "schema_version": 2,
        "status": "blocked_missing_checkpoint_and_training_provenance",
        "required_provenance": CUSTOM_PROVENANCE_REQUIREMENTS,
        "task_specific_gates": CUSTOM_TASK_GATES,
        "energy_gate_evidence_schema": energy_gate_evidence_schema(),
        "contamination_audit_schema": contamination_audit_schema(),
        "benchmark_independence_gate": "PASS_BENCHMARK_INDEPENDENCE",
        "metric_family_partial_results": False,
        "gate_policy": (
            "The wrapper may run diagnostics without a scientific gate. Full/score "
            "results are all-or-nothing: every task gate plus "
            "PASS_BENCHMARK_INDEPENDENCE must be bound to hash-verified evidence. "
            "Discovery requires PASS_MP_FORMATION_ENERGY; diatomics requires both "
            "relative and absolute energy gates."
        ),
        "prohibited": [
            "fit an offset on WBM labels",
            "manually edit prediction artifacts",
            "add or subtract checkpoint E0s outside MACE",
            "mark a gate pass from a load-only smoke test",
        ],
    }
    report: dict[str, object] = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "writer_chain": {
            "raw_calculator_energy": (
                "ASE calculator total potential energy after relaxation"
            ),
            "compatibility": "pymatgen MaterialsProject2020Compatibility",
            "formation_energy": (
                "calc_energy_from_e_refs(corrected_energy, mp_elemental_ref_energies)"
            ),
            "checkpoint_E0_handling": (
                "MACE applies its stored atomic energies internally; the MBD writer "
                "does not consume checkpoint E0s"
            ),
            "manual_shift_allowed": False,
            "source_files": {
                "discovery.py": {
                    "path": str(root / "matbench_discovery/discovery.py"),
                    "sha256": sha256_file(root / "matbench_discovery/discovery.py"),
                },
                "energy.py": {
                    "path": str(root / "matbench_discovery/energy.py"),
                    "sha256": sha256_file(root / "matbench_discovery/energy.py"),
                },
            },
        },
        "mbd_elemental_references": {
            "registry_path": str(DataFiles.mp_elemental_ref_entries.path),
            "registry_file_sha256": sha256_file(
                DataFiles.mp_elemental_ref_entries.path
            ),
            "element_count": len(elemental_refs),
            "mapping_sha256": canonical_hash(elemental_refs),
            "energies_eV_per_atom": elemental_refs,
        },
        "models": model_results,
        "custom_mace": custom_contract,
    }
    report["reference_models_status"] = (
        "pass"
        if all(result["status"] == "pass" for result in model_results.values())
        else "fail"
    )
    atomic_write_json(str(out / "energy-reference-audit.json"), report)
    atomic_write_json(str(out / "custom-mace-energy-gates.json"), custom_contract)
    markdown = _render_markdown(report)
    markdown_path = out / "energy-reference-audit.md"
    temporary = markdown_path.with_suffix(".md.tmp")
    temporary.write_text(markdown, encoding="utf-8")
    temporary.replace(markdown_path)
    return report


def _render_markdown(report: dict[str, object]) -> str:
    models = report["models"]
    if not isinstance(models, dict):
        raise TypeError("models must be a mapping")
    lines = [
        "# Energy-reference audit",
        "",
        f"- Reference-model status: `{report['reference_models_status']}`",
        "- MACE checkpoint E0s are applied inside the model's total-energy output.",
        (
            "- The current Discovery writer then applies MP2020 compatibility and "
            "subtracts MBD's fixed MP elemental references."
        ),
        "- No fitted offset, WBM calibration, or manual artifact repair is used.",
        "",
        "| model | contract/E0 metadata | selected head | bounded diagnostic |",
        "|---|---|---|---|",
    ]
    for model_key, result in models.items():
        bounded = result.get("bounded_current_vs_official", {})
        bounded_status = (
            bounded.get("status", "not_available")
            if isinstance(bounded, dict)
            else "not_available"
        )
        lines.append(
            f"| `{model_key}` | {result.get('status')} | "
            f"`{result.get('head_requested')}` | {bounded_status} |"
        )
    lines.extend(
        (
            "",
            "## Custom checkpoint gate",
            "",
            (
                "自作checkpointは未提供のため、energy alignmentは未判定です。"
                "`CUSTOM_MODEL_DIR`または`CUSTOM_CHECKPOINT`で実体を指定した後も、"
                "学習時energy conventionとmulti-head/multi-dataset alignmentを"
                "確認するまでDiscovery full runへ進みません。"
            ),
            "",
            "| gate | required for | current status |",
            "|---|---|---|",
        )
    )
    for gate, raw in CUSTOM_TASK_GATES.items():
        required_for = raw["required_for"]
        lines.append(
            f"| `{gate}` | {', '.join(required_for)} | `{raw['status']}` |"
        )
    lines.extend(
        (
            "",
            (
                "Discoveryには `PASS_MP_FORMATION_ENERGY` が必須です。MDと"
                "diatomicsはmetric familyごとにforce/stress、relative energy、"
                "absolute total energyのgateを分けます。load-only smoke testや"
                "WBMラベルへのoffset fitだけではgateを通しません。"
            ),
            "",
        )
    )
    return "\n".join(lines)


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", default="reports/current-oam-comparison")
    parser.add_argument(
        "--run-dir",
        action="append",
        default=[],
        help="model-key=/absolute/path for bounded current-vs-official diagnostics",
    )
    args = parser.parse_args(raw_args)
    run_dirs: dict[str, Path] = {}
    for item in args.run_dir:
        model_key, separator, path = item.partition("=")
        if not separator or model_key not in REFERENCE_MODELS:
            parser.error("--run-dir must be mace-mp-0=PATH or mace-mpa-0=PATH")
        run_dirs[model_key] = Path(path).resolve()
    report = build_energy_audit(
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        run_dirs=run_dirs,
    )
    print(report["reference_models_status"])
    return 0 if report["reference_models_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
