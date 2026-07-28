"""Inspect and fingerprint a current-compatible benchmark runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Final

RUNTIME_SCHEMA_VERSION: Final = 1
_INSPECT_CODE: Final = r"""
import importlib.metadata
import json
import os
import platform
import sys

packages = []
for dist in importlib.metadata.distributions():
    name = dist.metadata.get("Name") or dist.metadata.get("name")
    if not name:
        continue
    direct_url = None
    try:
        direct_url = dist.read_text("direct_url.json")
    except (FileNotFoundError, OSError):
        pass
    packages.append({
        "name": str(name).casefold().replace("_", "-"),
        "version": dist.version,
        "direct_url": json.loads(direct_url) if direct_url else None,
    })
packages.sort(key=lambda item: (item["name"], item["version"]))

torch_info = {"installed": False}
try:
    import torch
except ImportError:
    pass
else:
    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append({
                "index": index,
                "name": properties.name,
                "total_memory_bytes": properties.total_memory,
                "capability": list(torch.cuda.get_device_capability(index)),
            })
    torch_info = {
        "installed": True,
        "version": torch.__version__,
        "cuda_build_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cudnn_version": torch.backends.cudnn.version(),
        "devices": devices,
    }

print(json.dumps({
    "python": {
        "version": platform.python_version(),
        "version_full": sys.version,
        "executable": os.path.abspath(sys.executable),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
    },
    "packages": packages,
    "torch": torch_info,
}, sort_keys=True, allow_nan=False))
"""


def canonical_hash(value: object) -> str:
    """Return a stable SHA-256 for a strict-JSON-compatible value."""
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def inspect_runtime_python(python_executable: str | Path) -> dict[str, object]:
    """Inspect packages and CUDA through the exact Python used by shared runners."""
    # Preserve a venv's Python symlink path. Resolving it to /usr/bin/python would
    # bypass pyvenv.cfg and inspect/execute the system environment instead.
    python_path = Path(os.path.abspath(Path(python_executable).expanduser()))
    if not python_path.is_file() or not os.access(python_path, os.X_OK):
        raise FileNotFoundError(
            f"Runtime Python is missing or not executable: {python_path}"
        )
    result = subprocess.run(
        [str(python_path), "-c", _INSPECT_CODE],
        check=True,
        capture_output=True,
        text=True,
    )
    inspected = json.loads(result.stdout)
    if not isinstance(inspected, dict):
        raise TypeError("Runtime inspection did not return a JSON object")
    return inspected


def build_runtime_profile(
    python_executable: str | Path,
    *,
    repository_commit: str,
    repository_state_hash: str | None = None,
    protocol: dict[str, object],
    requested_dependencies: tuple[str, ...] = (),
) -> dict[str, object]:
    """Build a runtime profile whose hash covers resolution, commit, and protocol."""
    inspected = inspect_runtime_python(python_executable)
    resolved_environment_hash = canonical_hash(inspected)
    payload = {
        "schema_version": RUNTIME_SCHEMA_VERSION,
        "repository_commit": repository_commit,
        "repository_state_hash": repository_state_hash,
        "requested_dependencies": list(requested_dependencies),
        "protocol": protocol,
        **inspected,
        "resolved_environment_hash": resolved_environment_hash,
    }
    return {**payload, "runtime_profile_hash": canonical_hash(payload)}


def _freeze_lines(profile: dict[str, object]) -> list[str]:
    packages = profile.get("packages")
    if not isinstance(packages, list):
        raise TypeError("runtime profile packages must be a list")
    lines = []
    for package in packages:
        if not isinstance(package, dict):
            raise TypeError("runtime profile package must be an object")
        name, version = package.get("name"), package.get("version")
        if not isinstance(name, str) or not isinstance(version, str):
            raise TypeError("runtime package name/version must be strings")
        line = f"{name}=={version}"
        if package.get("direct_url") is not None:
            line += (
                f"  # direct_url={json.dumps(package['direct_url'], sort_keys=True)}"
            )
        lines.append(line)
    return lines


def write_runtime_bundle(
    output_dir: str | Path,
    profile: dict[str, object],
) -> None:
    """Atomically write the requested runtime provenance bundle."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    requested = profile.get("requested_dependencies")
    if not isinstance(requested, list):
        raise TypeError("requested_dependencies must be a list")
    python = profile.get("python")
    torch = profile.get("torch")
    if not isinstance(python, dict) or not isinstance(torch, dict):
        raise TypeError("runtime profile is missing python/torch mappings")
    devices = torch.get("devices", [])
    cuda = {
        "available": torch.get("cuda_available"),
        "build_version": torch.get("cuda_build_version"),
        "cudnn_version": torch.get("cudnn_version"),
        "device_count": torch.get("cuda_device_count"),
    }
    files = {
        "requested-dependencies.txt": "\n".join(map(str, requested)) + "\n",
        "resolved-freeze.txt": "\n".join(_freeze_lines(profile)) + "\n",
        "python-version.txt": f"{python.get('version_full')}\n",
        "torch-info.txt": json.dumps(torch, indent=2, sort_keys=True) + "\n",
        "cuda-info.txt": json.dumps(cuda, indent=2, sort_keys=True) + "\n",
        "gpu-info.txt": json.dumps(devices, indent=2, sort_keys=True) + "\n",
        "runtime-profile.json": json.dumps(
            profile, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
    }
    for name, contents in files.items():
        path = out / name
        temporary = path.with_suffix(f"{path.suffix}.tmp")
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(path)


def _git_commit(repo_root: Path) -> str:
    git_executable = shutil.which("git")
    if git_executable is None:
        raise FileNotFoundError("git executable not found")
    result = subprocess.run(
        [git_executable, "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, dest="python_executable")
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--requested-dependency", action="append", default=[], dest="dependencies"
    )
    args = parser.parse_args(raw_args)
    root = Path(args.repo_root).resolve()
    from scripts.local_mace_benchmark.provenance import source_state_hash

    profile = build_runtime_profile(
        args.python_executable,
        repository_commit=_git_commit(root),
        repository_state_hash=source_state_hash(root),
        protocol={"purpose": "current-compatible shared-runner MACE benchmark"},
        requested_dependencies=tuple(args.dependencies),
    )
    write_runtime_bundle(args.output_dir, profile)
    print(profile["runtime_profile_hash"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
