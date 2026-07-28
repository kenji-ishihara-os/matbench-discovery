# Local MACE checkpoint benchmark

> Historical implementation note. On the `ama` host, use
> `docs/local-mace-benchmark-current.md` and its scheduler-free direct/tmux
> workflow. The Slurm examples below are retained only to explain older run
> directories and must not be used on `ama`.

This workflow evaluates a local MACE checkpoint through Matbench Discovery's shared
runners without registering a fake model, editing prediction JSON by hand, or writing
results into an official model YAML.

The implementation was built against commit
`21d9b1616442c3f97b30b6b1225d2c3742199112` on branch
`codex/local-mace-benchmark-20260728`. Do not update the base commit in the middle of
a run.

## Safety model

- The default mode is `validate`.
- `dry-run` uses each official runner's bounded smoke test.
- `subset` remains bounded. Discovery uses its official dry-run because upstream has
  no arbitrary safe WBM subset CLI.
- `full` always requires `--confirm-expensive-run`.
- Local-checkpoint commands never include `--write-yaml`.
- Existing run directories are rejected unless `--resume` is explicit.
- Checkpoint SHA-256 is checked before every command and again before scoring.
- `summary.json` is atomically written as strict JSON without NaN or Infinity.
- Generated Slurm scripts are never submitted.
- No deletion propagation or artifact rewriting is part of this workflow.

Full mode means full WBM relaxation, all 103 PhononDB structures, all 17 DynaMat
systems for 20 ps each, and H–U diatomics. Treat it as an expensive production run.

## Setup

From the fixed checkout:

```bash
cd /home/k-ishihara/matbench/matbench-discovery
export PATH=/home/k-ishihara/matbench/.uv-bin:$PATH
export UV_CACHE_DIR=/home/k-ishihara/matbench/.uv-cache
uv --version
git rev-parse HEAD
git status --short
```

The repository uses dependency-isolated commands generated from each model YAML.
The outer wrapper needs the normal Matbench Discovery dependencies; the inner MACE
runner installs the profile model's declared environment.

## Model directory

Create a directory outside the Git checkout:

```text
<model-dir>/
├── checkpoint.model
└── benchmark.toml
```

Copy the supplied example:

```bash
cp scripts/local_mace_benchmark/benchmark.example.toml \
  /path/to/model-dir/benchmark.toml
```

Required identity fields:

- `logical_model_key`: identity of this local run, not an upstream model name.
- `profile_model_key`: upstream MACE protocol/environment source. It defaults to
  `mace-mp-0`; `mace-mpa-0` is also accepted.
- `checkpoint`: relative path inside the model directory.
- `[tasks.<name>]`: tasks to enable.

`dtype`, `device`, dependencies, training provenance, output root, shard counts, and
bounded subset parameters are recorded in the effective config and run manifest.

If `checkpoint` is omitted, exactly one immediate `.model`, `.pt`, `.pth`, or
`.ckpt` candidate must exist. Multiple candidates fail instead of being guessed.
Absolute, escaping, missing, directory, and zero-byte checkpoint paths fail.

The profile model supplies protocol settings and isolated dependencies. The logical
model key remains the run identity in `run-manifest.json`; it is deliberately not
inserted into the generated `Model` enum or official YAML.

## Validate

This performs no model calculation:

```bash
uv run --with-editable . python -m \
  scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  validate
```

It validates TOML, task bounds, checkpoint location/size, profile registration,
checkpoint SHA-256, and the repository commit/dirty state.

## Inspect exact commands

This creates no run directory and executes no model:

```bash
uv run --with-editable . python -m \
  scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --print-commands \
  dry-run
```

Paths are emitted with shell-safe quoting, including checkpoint paths containing
spaces.

## Dry-run

```bash
uv run --with-editable . python -m \
  scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  dry-run
```

The wrapper invokes:

1. discovery dry-run shard and strict dry-run merge;
2. kappa bounded shard and strict dry-run merge;
3. MD's one-system short in-memory dry-run; and
4. the bounded Z=1..3 diatomic dry-run.

Dry-run metrics are smoke-test diagnostics, not leaderboard scores.

### Fixed MACE-MP-0 profile compatibility

At commit `21d9b1616442c3f97b30b6b1225d2c3742199112`, command generation and
checkpoint forwarding for the public MACE-MP-0 checkpoint pass, but actual execution
stops during runner import. The current project requires `pymatgen>=2026.5.4`, while
the historical MACE-MP-0 environment pins `pymatgen==2023.7.14`. Current pymatviz
imports `pymatgen.io.ase.MSONAtoms`, which is absent from the pinned version.

This happens before calculator construction or GPU inference. Do not silently remove
or replace the pin and then describe the result as the original reference
environment. Review and record a compatible profile update first, then resume the
logged run. See `reports/02-reference-checkpoint-dry-run.md` for the exact versions,
hash, command, logs, and retry command.

## Subset

```bash
uv run --with-editable . python -m \
  scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  subset
```

- Discovery stays on the official four-structure dry-run.
- Kappa uses `dry_run_size` and never becomes a 103-structure run.
- MD uses `subset_systems` and `subset_n_steps` when supplied. Without systems it
  falls back to the official dry-run. `subset_n_steps` is capped at 4,000.
- Diatomics uses `subset_max_z` (capped at 20) and `subset_n_points`.

Partial task metrics are labeled `bounded_or_incomplete`.

## Full

First inspect commands or generate scripts. A full command still requires the
confirmation gate even when only printed:

```bash
uv run --with-editable . python -m \
  scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --confirm-expensive-run \
  --print-commands \
  full
```

Direct execution:

```bash
uv run --with-editable . python -m \
  scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --confirm-expensive-run \
  full
```

Do not run this until the reference and local dry-run gates pass and storage/runtime
have been reviewed.

## Resume

Every run has a unique directory by default. To resume a known one:

```bash
uv run --with-editable . python -m \
  scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --run-dir /path/to/mbd-runs/<run-id> \
  --resume \
  dry-run
```

Resume fails if logical/profile identity, checkpoint SHA-256, repository commit, run
mode, or any effective `benchmark.toml` setting/path changed. Completed wrapper
commands are skipped. Discovery, kappa, and MD additionally reuse their official
resumable records/trajectories.

## Score-only

```bash
uv run --with-editable . python -m \
  scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --run-dir /path/to/mbd-runs/<run-id> \
  score-only
```

Scoring calls official functions:

- discovery canonical WBM alignment and subset metrics;
- geo-opt metrics only when official analysis CSVs are present;
- kappa's exact-ID evaluator;
- MD public observable aggregation; and
- diatomic reference, exclusions, and official aggregate helper.

No independent weighted cross-task score is invented. The summary reports
`aggregate_status: not_defined_by_upstream`.

## Output layout

```text
<run-id>/
├── run-manifest.json
├── effective-config.toml
├── commands.log
├── logs/
├── slurm/
├── discovery/
├── kappa/
├── md/
├── diatomics/
├── summary.json
└── summary.md
```

`run-manifest.json` records logical/profile keys, resolved checkpoint and SHA-256,
Matbench Discovery commit and dirty state, Python/MACE/Torch/ASE version availability,
declared profile dependencies, device/dtype, tasks, dataset paths/registry hashes,
timestamps, command return codes, and log paths.

An unavailable installed version is recorded as `null`; the profile YAML's exact
declared dependencies remain alongside it. Inner runner commands and their logs are
the authoritative runtime record.

## Slurm

Generate scripts without running or submitting them:

```bash
uv run --with-editable . python -m \
  scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --run-dir /path/to/mbd-runs/<run-id> \
  --confirm-expensive-run \
  --slurm-only \
  full
```

Generated files cover:

- discovery array and strict merge;
- kappa array and strict merge;
- 17-system MD array and official metric aggregate;
- Z=1..92 diatomic array and strict merge.

Each script uses `set -euo pipefail`, a run-specific log directory, the original
shard count, and fixed checkpoint/commit logging. Merge commands rely on the official
strict merge and fail if shards are incomplete. The generator never invokes
`sbatch` or `qsub`; submission and dependency wiring remain a deliberate user action.

## Reference artifact reproduction

This path downloads only published artifacts/references and does not run MACE
inference or modify YAML:

```bash
uv run \
  --with "phono3py==3.30.0" \
  --with "phonopy>=2.35" \
  --with-editable . \
  python -m scripts.local_mace_benchmark.compare_reference \
  --model mace-mp-0
```

Reports are written to:

```text
reports/01-reference-artifact-reproduction.json
reports/01-reference-artifact-reproduction.md
```

At the fixed commit, all 90 saved metric/count values across the five evaluation
sections reproduced. The public discovery CSV nevertheless omits 38 canonical WBM
IDs, so the strict overall result is `fail`; this agrees with its saved
`missing_preds: 38`.

## Why artifacts must not be hand-edited

The official writers enforce IDs, schema, ordering, finite JSON values, provenance,
and atomic replacement. Manual JSON/JSONL/CSV edits bypass those invariants and can
make a plausible-looking but irreproducible result. Fix or rerun the source shard and
use the official merge/writer instead.

Kappa is especially strict: a leaderboard-complete artifact must match exactly the
103 canonical PhononDB IDs. Duplicate, missing, unexpected, differently ordered, or
provenance-incompatible records fail before publication.

## Updating upstream later

Never update the base during an active run. After all current runs finish:

1. record and archive their manifests/summaries;
2. fetch the desired upstream commit;
3. create a new dedicated branch from that commit;
4. rerun repository audit, `--help`, `--list-models`, reference comparison, and
   targeted tests;
5. create new run IDs because the Matbench Discovery commit changed.

Do not reuse a run directory across commits.

## Troubleshooting

- `uv was not found`: export the standalone install directory in `PATH` or pass
  `--uv /absolute/path/to/uv`.
- `Multiple checkpoint candidates`: set one explicit relative `checkpoint` value.
- `Checkpoint changed`: restore the exact original file or create a new run ID.
- `phono3py` missing during score-only: run with the two explicit `--with` packages
  shown in the reference command.
- `MSONAtoms` import failure with MACE-MP-0: the fixed profile's
  `pymatgen==2023.7.14` conflicts with current Matbench Discovery/pymatviz. This is a
  known reference-profile gate, not evidence that the checkpoint is bad. Review a
  provenance-preserving dependency update before retrying.
- CUDA/cuequivariance failure: inspect the task's separate stdout/stderr logs, then
  try `device = "cpu"` only as a smoke-test diagnostic; do not treat CPU and GPU runs
  as the same provenance.
- Geo-opt says `analysis_required`: run the upstream
  `scripts/analyze_geo_opt.py` workflow on the relaxed structures; the wrapper does
  not clone its symmetry-analysis loop.
- Existing run directory rejected: use a new run ID or pass `--resume` only when the
  manifest identities still match.
- Kappa merge rejects coverage: keep the original `n_shards`, rerun only failed shard
  indices, and merge again. Never join the JSON manually.
