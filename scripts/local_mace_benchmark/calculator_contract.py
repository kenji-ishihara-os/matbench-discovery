"""Load a MACE checkpoint and execute CPU/GPU ASE calculator contracts."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk

from matbench_discovery.calculators import load_calculator
from matbench_discovery.phonons.pipeline import atomic_write_json
from scripts.local_mace_benchmark.provenance import sha256_file, utc_now


def _json_ready(value: object, *, max_items: int = 256) -> object:  # noqa: PLR0911
    """Convert small tensors/arrays and metadata into strict JSON values."""
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()  # type: ignore[union-attr]
    if isinstance(value, np.ndarray):
        if value.size > max_items:
            return {"shape": list(value.shape), "dtype": str(value.dtype)}
        return _json_ready(value.tolist(), max_items=max_items)
    if isinstance(value, dict):
        return {
            str(key): _json_ready(child, max_items=max_items)
            for key, child in value.items()
        }
    if isinstance(value, list | tuple):
        if len(value) > max_items:
            return {"length": len(value)}
        return [_json_ready(child, max_items=max_items) for child in value]
    return str(value)


def _model_metadata(calculator: object) -> dict[str, object]:
    models = getattr(calculator, "models", None)
    if not isinstance(models, list | tuple) or not models:
        return {"available": False, "reason": "calculator.models unavailable"}
    model = models[0]
    fields = (
        "atomic_numbers",
        "r_max",
        "num_interactions",
        "heads",
        "model_type",
        "interaction_cls",
        "hidden_irreps",
    )
    metadata: dict[str, object] = {
        "available": True,
        "class": f"{type(model).__module__}.{type(model).__name__}",
    }
    for field in fields:
        if hasattr(model, field):
            metadata[field] = _json_ready(getattr(model, field))
    node_embedding = getattr(model, "node_embedding", None)
    node_embedding_linear = getattr(node_embedding, "linear", None)
    if node_embedding_linear is not None:
        for field in ("irreps_in", "irreps_out"):
            if hasattr(node_embedding_linear, field):
                metadata[f"node_embedding.{field}"] = str(
                    getattr(node_embedding_linear, field)
                )
    interactions = getattr(model, "interactions", None)
    if isinstance(interactions, list | tuple) or hasattr(interactions, "__iter__"):
        interaction_irreps: list[dict[str, str]] = []
        for interaction in interactions:
            linear = getattr(interaction, "linear", None)
            interaction_irreps.append(
                {
                    field: str(getattr(linear, field))
                    for field in ("irreps_in", "irreps_out")
                    if linear is not None and hasattr(linear, field)
                }
            )
        metadata["interaction_irreps"] = interaction_irreps
    products = getattr(model, "products", None)
    if isinstance(products, list | tuple) or hasattr(products, "__iter__"):
        correlations: list[list[int]] = []
        for product in products:
            contractions = getattr(
                getattr(product, "symmetric_contractions", None),
                "contractions",
                (),
            )
            correlations.append(
                [
                    int(contraction.correlation)
                    for contraction in contractions
                    if hasattr(contraction, "correlation")
                ]
            )
        metadata["product_correlations"] = correlations
    for field in ("pair_repulsion", "apply_cutoff"):
        if hasattr(model, field):
            metadata[field] = _json_ready(getattr(model, field))
    pair_repulsion_fn = getattr(model, "pair_repulsion_fn", None)
    if pair_repulsion_fn is not None:
        metadata["pair_repulsion_class"] = (
            f"{type(pair_repulsion_fn).__module__}."
            f"{type(pair_repulsion_fn).__name__}"
        )
    scale_shift = getattr(model, "scale_shift", None)
    if scale_shift is not None:
        for field in ("scale", "shift"):
            if hasattr(scale_shift, field):
                metadata[f"scale_shift.{field}"] = _json_ready(
                    getattr(scale_shift, field)
                )
    atomic_energies_fn = getattr(model, "atomic_energies_fn", None)
    if atomic_energies_fn is not None:
        for field in ("atomic_energies", "heads"):
            if hasattr(atomic_energies_fn, field):
                metadata[f"atomic_energies_fn.{field}"] = _json_ready(
                    getattr(atomic_energies_fn, field)
                )
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        first = next(iter(parameters()), None)
        if first is not None:
            metadata["parameter_dtype"] = str(first.dtype)
            metadata["parameter_device"] = str(first.device)
    return metadata


def _finite_array(value: object, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{label} shape {array.shape} != {shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains NaN or Infinity")
    return array


def _run_contract(
    *,
    model_key: str,
    checkpoint: Path,
    device: str,
    dtype: str,
    head: str | None,
) -> dict[str, object]:
    calculator = load_calculator(
        model_key,
        device=device,
        dtype=dtype,
        checkpoint=str(checkpoint),
        head=head,
    )
    molecule = Atoms("H2", positions=((0, 0, 0), (0, 0, 0.75)), pbc=False)
    molecule.calc = calculator
    molecule_energy = float(molecule.get_potential_energy())
    molecule_forces = _finite_array(molecule.get_forces(), (2, 3), "molecule forces")
    if not math.isfinite(molecule_energy):
        raise ValueError("molecule energy is not finite")

    crystal = bulk("Si", "diamond", a=5.43)
    crystal.calc = calculator
    crystal_energy = float(crystal.get_potential_energy())
    crystal_forces = _finite_array(
        crystal.get_forces(), (len(crystal), 3), "crystal forces"
    )
    crystal_stress = _finite_array(crystal.get_stress(), (6,), "crystal stress")
    if not math.isfinite(crystal_energy):
        raise ValueError("crystal energy is not finite")

    # Reuse the exact same calculator on a different structure and then the original.
    molecule.calc = calculator
    reused_energy = float(molecule.get_potential_energy())
    if not math.isfinite(reused_energy):
        raise ValueError("reused calculator energy is not finite")

    return {
        "status": "pass",
        "device": device,
        "dtype_requested": dtype,
        "head_requested": head,
        "calculator_class": (
            f"{type(calculator).__module__}.{type(calculator).__name__}"
        ),
        "model_metadata": _model_metadata(calculator),
        "non_periodic": {
            "formula": molecule.get_chemical_formula(),
            "energy_eV": molecule_energy,
            "forces_shape": list(molecule_forces.shape),
            "forces_dtype": str(molecule_forces.dtype),
        },
        "periodic": {
            "formula": crystal.get_chemical_formula(),
            "energy_eV": crystal_energy,
            "forces_shape": list(crystal_forces.shape),
            "stress_shape": list(crystal_stress.shape),
            "forces_dtype": str(crystal_forces.dtype),
            "stress_dtype": str(crystal_stress.dtype),
        },
        "calculator_reused": True,
        "reused_energy_eV": reused_energy,
    }


def run_contracts(
    *,
    model_key: str,
    checkpoint: str | Path,
    devices: tuple[str, ...],
    dtype: str,
    head: str | None,
) -> dict[str, object]:
    """Execute requested devices and retain exact failures without false success."""
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Checkpoint is missing, empty, or not regular: {checkpoint_path}"
        )
    results: dict[str, dict[str, object]] = {}
    for device in devices:
        try:
            results[device] = _run_contract(
                model_key=model_key,
                checkpoint=checkpoint_path,
                device=device,
                dtype=dtype,
                head=head,
            )
        except Exception as exc:  # noqa: BLE001 - contract must persist exact blocker
            results[device] = {
                "status": "fail",
                "device": device,
                "error": f"{type(exc).__name__}: {exc}",
            }
    versions = {}
    for distribution in ("matbench-discovery", "mace-torch", "torch", "ase", "numpy"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "model_key": model_key,
        "checkpoint": {
            "path": str(checkpoint_path),
            "size_bytes": checkpoint_path.stat().st_size,
            "sha256": sha256_file(checkpoint_path),
        },
        "python": platform.python_version(),
        "versions": versions,
        "dtype": dtype,
        "head": head,
        "devices": results,
        "strict_overall": (
            "pass"
            if all(result["status"] == "pass" for result in results.values())
            else "fail"
        ),
    }


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--device",
        action="append",
        choices=("cpu", "cuda"),
        dest="devices",
    )
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--head")
    parser.add_argument("--json-out", required=True)
    args = parser.parse_args(raw_args)
    report = run_contracts(
        model_key=args.model,
        checkpoint=args.checkpoint,
        devices=tuple(args.devices or ("cpu", "cuda")),
        dtype=args.dtype,
        head=args.head,
    )
    output = Path(args.json_out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(output), report)
    print(
        json.dumps(
            {device: result["status"] for device, result in report["devices"].items()},
            sort_keys=True,
        )
    )
    return 0 if report["strict_overall"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
