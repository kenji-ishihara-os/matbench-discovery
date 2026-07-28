"""Run provenance, hashing, atomic manifests, and subprocess logging."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from matbench_discovery.phonons.pipeline import atomic_write_json

if TYPE_CHECKING:
    from collections.abc import Mapping

    from scripts.local_mace_benchmark.commands import PlannedCommand


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(tz=UTC).isoformat()


def sha256_file(path: str | Path) -> str:
    """Hash a stable non-empty file and reject mutation during the read."""
    import hashlib

    file_path = Path(path)
    if not file_path.is_file() or file_path.stat().st_size == 0:
        raise FileNotFoundError(f"File is missing, empty, or not regular: {file_path}")
    before = file_path.stat()
    digest = hashlib.sha256()
    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    after = file_path.stat()
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if before_identity != after_identity:
        raise RuntimeError(f"File changed while hashing: {file_path}")
    return digest.hexdigest()


def _file_hashes(path: Path) -> dict[str, str]:
    """Compute SHA-256 and MD5 in one mutation-checked pass."""
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"File is missing, empty, or not regular: {path}")
    before = path.stat()
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()  # noqa: S324 - registry integrity, not cryptographic security
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
            sha256.update(chunk)
            md5.update(chunk)
    after = path.stat()
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    after_identity = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    if before_identity != after_identity:
        raise RuntimeError(f"File changed while hashing: {path}")
    return {"actual_sha256": sha256.hexdigest(), "actual_md5": md5.hexdigest()}


def _cached_file_hashes(path: Path, cache_path: Path) -> dict[str, str]:
    """Reuse hashes only when the complete filesystem identity is unchanged."""
    stat = path.stat()
    identity = {
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    cache: dict[str, object] = {}
    try:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            cache = loaded
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass
    key = str(path)
    cached = cache.get(key)
    if isinstance(cached, dict) and cached.get("identity") == identity:
        hashes = cached.get("hashes")
        if (
            isinstance(hashes, dict)
            and isinstance(hashes.get("actual_sha256"), str)
            and isinstance(hashes.get("actual_md5"), str)
        ):
            return {
                "actual_sha256": hashes["actual_sha256"],
                "actual_md5": hashes["actual_md5"],
            }
    hashes = _file_hashes(path)
    cache[key] = {"identity": identity, "hashes": hashes}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(str(cache_path), cache)
    return hashes


def _git(repo_root: Path, *args: str) -> str:
    git_executable = shutil.which("git")
    if git_executable is None:
        raise FileNotFoundError("git executable not found")
    result = subprocess.run(
        [git_executable, *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def git_snapshot(repo_root: str | Path) -> dict[str, object]:
    """Capture the immutable base identity and current dirty state."""
    root = Path(repo_root).resolve()
    status = _git(root, "status", "--porcelain")
    remotes = [
        {"name": fields[0], "url": fields[1], "direction": fields[2].strip("()")}
        for line in _git(root, "remote", "-v").splitlines()
        if len(fields := line.split(maxsplit=2)) == 3
    ]
    return {
        "root": str(root),
        "commit": _git(root, "rev-parse", "HEAD"),
        "commit_fuller": _git(root, "show", "-s", "--format=fuller", "HEAD"),
        "branch": _git(root, "branch", "--show-current"),
        "dirty": bool(status),
        "status_porcelain": status.splitlines(),
        "source_state_hash": source_state_hash(root),
        "remotes": remotes,
    }


def source_state_hash(repo_root: str | Path) -> str:
    """Hash tracked/untracked benchmark source while excluding outputs and caches."""
    root = Path(repo_root).resolve()
    paths = _git(
        root,
        "ls-files",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
        "pyproject.toml",
        "matbench_discovery",
        "models",
        "scripts/local_mace_benchmark",
    ).splitlines()
    files: dict[str, str] = {}
    for relative in sorted(paths):
        path = root / relative
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        files[relative] = digest.hexdigest()
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def installed_versions() -> dict[str, str | None]:
    """Record outer orchestration versions without importing heavyweight runtimes."""

    def distribution_version(*names: str) -> str | None:
        for name in names:
            try:
                return importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                continue
        return None

    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "matbench_discovery": distribution_version("matbench-discovery"),
        "mace": distribution_version("mace-torch", "mace"),
        "torch": distribution_version("torch"),
        "ase": distribution_version("ase"),
        "platform": platform.platform(),
    }


def dataset_inventory(repo_root: str | Path) -> dict[str, dict[str, object]]:
    """Bind canonical datasets to actual bytes and expected registry MD5 values."""
    from matbench_discovery.enums import DataFiles

    root = Path(repo_root).resolve()
    cache_path = root / "tmp/local-mace-dataset-hash-cache.json"
    data_files = {
        "discovery_wbm_summary": DataFiles.wbm_summary,
        "discovery_wbm_structures": DataFiles.wbm_initial_atoms,
        "kappa_structures": DataFiles.phonondb_pbe_103_structures,
        "kappa_reference": DataFiles.phonondb_pbe_103_kappa_no_nac,
        "md_reference": DataFiles.dynamat_v1_0_md_trajectories,
    }
    inventory: dict[str, dict[str, object]] = {}
    for label, data_file in data_files.items():
        relative = Path(data_file.rel_path)
        candidates = (root / relative, root / "data" / relative)
        existing = next((path for path in candidates if path.is_file()), None)
        expected_md5 = data_file.yaml[data_file.name].get("md5")
        hashes = _cached_file_hashes(existing, cache_path) if existing else {}
        actual_md5 = hashes.get("actual_md5")
        inventory[label] = {
            "path": str(existing or candidates[-1]),
            "exists": existing is not None,
            "size_bytes": existing.stat().st_size if existing else None,
            "expected_registry_md5": expected_md5,
            "registry_md5": expected_md5,
            **hashes,
            "hash_verified": bool(
                existing
                and isinstance(expected_md5, str)
                and actual_md5 == expected_md5
            ),
        }
    diatomic_path = root / "site/src/lib/diatomics-dft.json.gz"
    expected_diatomic_md5 = "0998ff21658f9c99d270a885d4be1b47"
    diatomic_hashes = (
        _cached_file_hashes(diatomic_path, cache_path)
        if diatomic_path.is_file()
        else {}
    )
    inventory["diatomics_reference"] = {
        "path": str(diatomic_path),
        "exists": diatomic_path.is_file(),
        "size_bytes": diatomic_path.stat().st_size if diatomic_path.is_file() else None,
        "expected_registry_md5": expected_diatomic_md5,
        "registry_md5": expected_diatomic_md5,
        **diatomic_hashes,
        "hash_verified": bool(
            diatomic_path.is_file()
            and diatomic_hashes.get("actual_md5") == expected_diatomic_md5
        ),
    }
    return inventory


def write_manifest(path: str | Path, manifest: Mapping[str, object]) -> None:
    """Atomically persist a strict JSON run manifest."""
    atomic_write_json(str(path), dict(manifest))


def append_command_record(path: str | Path, record: Mapping[str, object]) -> None:
    """Append one strict JSON command record and fsync it."""
    with Path(path).open("a", encoding="utf-8") as file:
        json.dump(record, file, sort_keys=True, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def run_command(
    command: PlannedCommand,
    *,
    repo_root: str | Path,
    run_dir: str | Path,
    sequence: int,
    attempt: int = 1,
    extra_environment: Mapping[str, str] | None = None,
    append_record: bool = True,
) -> dict[str, object]:
    """Run one command with separate stdout/stderr logs and return provenance."""
    resolved_run_dir = Path(run_dir).resolve()
    log_dir = resolved_run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{sequence:03d}-{command.task}-{command.phase}-attempt-{attempt:02d}"
    stdout_path = log_dir / f"{stem}.stdout.log"
    stderr_path = log_dir / f"{stem}.stderr.log"
    started_at = utc_now()
    with (
        stdout_path.open("w", encoding="utf-8") as stdout,
        stderr_path.open("w", encoding="utf-8") as stderr,
    ):
        result = subprocess.run(
            command.argv,
            cwd=Path(repo_root).resolve(),
            stdout=stdout,
            stderr=stderr,
            check=False,
            text=True,
            env=(
                os.environ | dict(extra_environment)
                if extra_environment is not None
                else None
            ),
        )
    ended_at = utc_now()
    record: dict[str, object] = {
        "task": command.task,
        "phase": command.phase,
        "argv": list(command.argv),
        "shell_command": command.shell_command,
        "started_at": started_at,
        "ended_at": ended_at,
        "return_code": result.returncode,
        "attempt": attempt,
        "execution_environment": dict(extra_environment or {}),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }
    if append_record:
        append_command_record(resolved_run_dir / "commands.log", record)
    return record
