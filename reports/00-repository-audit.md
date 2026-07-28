# Repository audit for local MACE benchmarking

Audit date: 2026-07-28 (Asia/Tokyo)

## Fixed repository state

- Repository: `https://github.com/janosh/matbench-discovery.git`
- Base commit: `21d9b1616442c3f97b30b6b1225d2c3742199112`
- Commit date: 2026-07-26 15:34:53 +0200
- Subject: `Accelerate TACE calculator with OEQ + AOTI and rerun its speed benchmarks (#382)`
- Work branch: `codex/local-mace-benchmark-20260728`
- Initial worktree: clean
- Remote: `origin` points to the official repository for fetch and push. This is a
  fresh official clone, not a fork clone, so no separate `upstream` remote exists.
- Pushes performed: none

The requested companion plan
`matbench_discovery_mace_benchmark_implementation_plan_for_codex_20260728.md`
was not present under `/home/k-ishihara` (searched to depth 5). This audit therefore
uses the execution prompt plus the fixed official source, tests, and
`contributing.md` as its source of truth.

## Host and tooling

- Host: `amakusa`
- User: `k-ishihara`
- Python: 3.12.3
- Git: 2.43.0
- `uv`: 0.11.32, installed standalone under
  `/home/k-ishihara/matbench/.uv-bin`
- Cache used for this work: `/home/k-ishihara/matbench/.uv-cache`
- GPUs visible: 2 × NVIDIA A100 80GB PCIe
- Filesystem at workspace: 1.5 TB free at audit time

The system Python lacked both `pip` and `ensurepip`, so an isolated Python venv
could not be created without changing system packages. No `sudo` or OS package
installation was performed.

## Shared calculator registry

`matbench_discovery/calculators.py` stores each calculator as a `CalcSpec`.
The spec owns:

- a lazy calculator factory;
- isolated `uv` dependencies and optional project/index settings;
- Python version;
- whether a checkpoint is auto-downloaded or explicitly required; and
- an optional checkpoint extension.

At the fixed base, `mace_mp_0` and `mace_mpa_0` were registered through
`_runtime_calc_spec()` with `_mace("medium")` and `_mace("medium-mpa-0")`.
The `_mace()` closure fixed that name as the `mace_mp(model=...)` argument and did
not declare a `checkpoint` parameter. The generic checkpoint infrastructure was
already present, but an explicit MACE override therefore failed the factory-signature
gate.

This differs from the execution prompt's older snapshot in an important way:
checkpoint download/validation and factory capability checks were already generalized
for many other calculators. Only the MACE factory and three runner connections were
missing.

## `load_calculator()` checkpoint contract

At the fixed base:

1. A model enum name, kebab-case model key, or label is normalized to a registered
   calculator key.
2. An explicit checkpoint is converted to an absolute path.
3. Missing paths, directories, and zero-byte files raise `FileNotFoundError`.
4. A spec marked `requires_checkpoint` rejects an omitted checkpoint.
5. A spec marked `auto_checkpoint` downloads its registered artifact when omitted.
6. A resolved checkpoint is passed only when the calculator factory explicitly
   declares a `checkpoint` parameter. Otherwise `ValueError` is raised.
7. `dtype` is likewise passed only to factories declaring it.
8. Device defaults to CUDA when Torch sees a GPU, except for the debug EMT model.

The implementation in this branch makes `_mace()` declare an optional checkpoint
while preserving its existing named defaults, dtype, device, head, and
`enable_cueq` behavior.

## Shared runner CLI audit

All commands below were executed successfully at the base through the standalone
`uv` installation:

```bash
uv run models/run_discovery.py --help
uv run models/run_kappa.py --help
uv run models/run_md.py --help
uv run models/run_diatomics.py --help

uv run models/run_discovery.py --list-models
uv run models/run_kappa.py --list-models
uv run models/run_md.py --list-models
uv run models/run_diatomics.py --list-models
```

Observed baseline:

| Runner | Models listed | `--checkpoint` at base | Dry-run | Merge behavior |
|---|---:|---|---|---|
| discovery | 48 | No | 4 WBM structures, at most 2 optimizer steps | Strict complete shard merge |
| kappa | 51 | Yes | Bounded, default 1 structure | Strict record/provenance merge |
| MD | 52 | No | 1 system, short in-memory rollout | Per-system CSV aggregation is separate |
| diatomics | 52 | No | Z=1..3, 10 distances | Strict expected per-Z shard files |

The implementation forwards `--checkpoint` through parser, printed isolated
command, and `load_calculator()` for discovery, MD, and diatomics. MD and diatomics
also gain an explicit `--device` consistent with discovery and kappa.

## Current official artifact schemas

- Discovery: gzip CSV with exactly `material_id` and `e_form_per_atom`.
- Geometry optimization: gzip JSON Lines with `material_id`, `structure`, `energy`,
  `converged`, and `n_steps`.
- Kappa: gzip JSON records normalized by
  `matbench_discovery.phonons.schema`; final artifacts are accompanied by an optional
  force artifact and a JSON run-info sidecar.
- MD: gzip CSV containing one row per system and the public observable metrics, with
  optional cost and private-diagnostic columns.
- Diatomics: gzip strict JSON with `homo-nuclear`, `hetero-nuclear`, `distances`, and
  `run_metadata`. NaN and Infinity are forbidden.

The local wrapper does not define replacement schemas. It launches these shared
runners and reads their outputs through official readers/evaluator functions.

## Kappa strict merge and provenance

The current kappa pipeline is substantially stricter than the plan snapshot:

- typed schema-versioned per-material records;
- deterministic atom-balanced shard assignment;
- a manifest binding model key, protocol settings, dataset identity, checkpoint
  identity, dtype, device, and shard count;
- provenance validation before reusing a record;
- duplicate, missing, and unexpected ID rejection;
- exact expected-record ordering;
- optional `require_103` validation against `PHONONDB_N_STRUCTURES`;
- atomic artifact writes;
- checkpoint and canonical-dataset revalidation before an official YAML write; and
- no YAML update from an incomplete merge.

The wrapper preserves the original `n_shards` in direct and generated Slurm merge
commands and never adds `--write-yaml`. Resume also rejects changes to the run mode
or effective configuration, in addition to model/checkpoint/commit identity checks.

## Reference model and artifacts

`mace-mp-0` remains the best initial reference:

- it is an active MACE model;
- it has discovery, geo-opt, kappa, MD, and diatomics prediction artifacts;
- it has verified kappa protocol settings; and
- all five task sections have saved metrics.

Read-only reproduction on this branch found:

- geo-opt: 12/12 saved values matched;
- kappa: 6/6 matched and exactly 103 IDs were accepted;
- MD: 9/9 matched;
- diatomics: 12/12 matched;
- discovery: 51/51 saved metric/count values matched after canonical reindexing,
  but the public CSV contains 256,925 rows and omits 38 of 256,963 canonical WBM IDs.

The discovery coverage defect is not hidden. It is reported as failure under the
requested “ID absence fails” rule. It also explains the saved
`full_test_set.missing_preds: 38` value.

## Reference checkpoint dry-run

The public MACE-MP-0 checkpoint named by the fixed model YAML was downloaded outside
the Git checkout and verified before use:

- size: 44,422,970 bytes;
- SHA-256:
  `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845`;
- wrapper `validate`: passed; and
- all discovery, kappa, MD, and diatomic dry-run/merge commands were generated with
  the explicit checkpoint and without `--write-yaml`.

The bounded execution was attempted and stopped at the first discovery process,
before calculator construction or model inference. The current script environment
contains Matbench Discovery 1.3.1, pymatviz 0.18.0, and pymatgen 2026.5.4. The
historical MACE-MP-0 profile overlays `pymatgen==2023.7.14`; pymatviz then imports
`pymatgen.io.ase.MSONAtoms`, which that old pymatgen does not provide. The observed
exception was:

```text
ImportError: cannot import name 'MSONAtoms' from 'pymatgen.io.ase'
```

Resolving the current project and profile requirements as one environment also fails
closed because Matbench Discovery 1.3.1 requires `pymatgen>=2026.5.4`, while the
profile pins 2023.7.14. The historical profile was not silently changed because that
would alter the declared reference provenance. The failed, fully logged attempt is
recorded in `reports/02-reference-checkpoint-dry-run.md`.

## Differences from the supplied execution prompt

1. The separate implementation plan was absent.
2. The base is newer than the design snapshot and already contains generalized
   checkpoint management, dependency-isolated shared runners, atomic writers, and
   strict provenance structures.
3. The prompt's statement that only kappa accepts `--checkpoint` was correct at this
   base for runner CLIs, but generic calculator checkpoint support already existed.
4. Artifact filenames and schemas are more explicit than the plan implied, including
   kappa run-info/force sidecars and strict diatomic JSON handling.
5. There is no upstream-defined cross-task aggregate score in the Python project.
   The wrapper therefore emits task-specific metrics and
   `aggregate_status: not_defined_by_upstream`.
6. Public MACE-MP-0 discovery predictions have a known 38-ID coverage gap even though
   all recomputed saved metric values agree.
7. The fixed MACE-MP-0 environment is incompatible with current Matbench Discovery:
   its pymatgen 2023 pin predates an import required by the current pymatviz/project
   stack. Command generation and checkpoint forwarding pass, but actual reference
   inference needs an explicitly reviewed dependency-profile update.

## Safety state

- No full WBM, full 103-structure PhononDB inference, 20 ps MD, or H–U full
  diatomic sweep was run during the audit.
- No `sbatch`, `qsub`, upload, release, token, push, reset, stash, or official model
  YAML write was performed.
- Downloaded public reference artifacts are ignored by Git.
- No custom checkpoint path was invented; custom-checkpoint execution remains
  unattempted until a real model directory is supplied.
- The reference checkpoint dry-run stopped on dependency import failure before any
  calculator was constructed or GPU inference began.
