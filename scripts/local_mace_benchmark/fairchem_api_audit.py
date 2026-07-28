"""Probe official fairchem APIs without downloading or guessing a model loader."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from matbench_discovery.phonons.pipeline import atomic_write_json
from scripts.local_mace_benchmark.provenance import utc_now

_PROBE = r"""
import importlib
import importlib.metadata
import importlib.util
import inspect
import json

targets = {
    "legacy_ocp_calculator": (
        "fairchem.core.common.relaxation.ase_utils",
        "OCPCalculator",
    ),
    "modern_ase_calculator": ("fairchem.core", "FAIRChemCalculator"),
    "modern_checkpoint_loader": (
        "fairchem.core.units.mlip_unit",
        "load_predict_unit",
    ),
    "modern_inference_settings": (
        "fairchem.core.units.mlip_unit",
        "InferenceSettings",
    ),
}
result = {"fairchem_core_version": importlib.metadata.version("fairchem-core")}
for label, (module_name, symbol_name) in targets.items():
    item = {"module": module_name, "symbol": symbol_name}
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError) as exc:
        item.update(available=False, error=f"{type(exc).__name__}: {exc}")
        result[label] = item
        continue
    if spec is None:
        item.update(available=False, error="module_not_found")
        result[label] = item
        continue
    module = importlib.import_module(module_name)
    value = getattr(module, symbol_name, None)
    item.update(available=value is not None, module_origin=spec.origin)
    if value is not None:
        try:
            item["signature"] = str(inspect.signature(value))
        except (TypeError, ValueError) as exc:
            item["signature_error"] = f"{type(exc).__name__}: {exc}"
    result[label] = item
print(json.dumps(result, sort_keys=True, allow_nan=False))
"""


def probe_fairchem_api(python_executable: str | Path) -> dict[str, object]:
    """Inspect symbols through the exact requested environment."""
    python = Path(os.path.abspath(Path(python_executable).expanduser()))
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FileNotFoundError(python)
    completed = subprocess.run(
        [str(python), "-c", _PROBE],
        check=True,
        capture_output=True,
        text=True,
    )
    loaded = json.loads(completed.stdout)
    if not isinstance(loaded, dict):
        raise TypeError("fairchem probe did not return an object")
    legacy = loaded.get("legacy_ocp_calculator")
    modern_calc = loaded.get("modern_ase_calculator")
    modern_loader = loaded.get("modern_checkpoint_loader")
    legacy_available = isinstance(legacy, dict) and legacy.get("available") is True
    modern_available = (
        isinstance(modern_calc, dict)
        and modern_calc.get("available") is True
        and isinstance(modern_loader, dict)
        and modern_loader.get("available") is True
    )
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "python": str(python),
        "probe": loaded,
        "version_gated_policy": {
            "legacy_adapter_allowed": legacy_available,
            "modern_adapter_api_available": modern_available,
            "modern_checkpoint_compatibility": "not_verified_without_checkpoint",
            "decision": (
                "Use the official legacy OCPCalculator only in an isolated compatible "
                "runtime. In fairchem 2.x, use FAIRChemCalculator(load_predict_unit"
                "(...)) only after the official loader accepts the exact checkpoint. "
                "Never infer compatibility from a filename or guess a loader."
            ),
        },
        "checkpoint_access_policy": {
            "source": "official_hugging_face_only",
            "gated_access": "lawful_read_only_token_if_user_provides_access",
            "token_logging": False,
            "current_status": "blocked_no_checkpoint_access_or_format_validation",
        },
    }


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument(
        "--output",
        default="reports/current-oam-comparison/fairchem-api-audit.json",
    )
    args = parser.parse_args(raw_args)
    report = probe_fairchem_api(args.python)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(output), report)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
