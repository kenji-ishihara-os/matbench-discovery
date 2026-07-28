# Current-runtime local MACE benchmark

This workflow runs a local MACE checkpoint through Matbench Discovery's shared
Discovery/geo-opt, κ-103, MD, and diatomic runners. It does not register a fake
leaderboard model, mutate an official model YAML, repair artifacts by hand, upload
files, or submit jobs by itself.

## Fixed source and runtime

- Upstream base: `21d9b1616442c3f97b30b6b1225d2c3742199112`
- Python: 3.12.3
- Matbench Discovery: 1.3.1 from this editable worktree
- MACE: 0.3.16
- Torch: 2.9.1+cu126
- ASE: 3.29.0
- pymatgen: 2026.5.4
- NumPy: 2.5.1
- GPU: 2 × NVIDIA A100 80 GB, driver 560.35.05

The runtime is:

```text
/home/k-ishihara/matbench/runtimes/current-mace-20260728/.venv
```

Torch 2.13.0 was initially selected by an unconstrained current resolver, but its
CUDA build could not initialize on driver 560.35.05. The environment was therefore
re-resolved with uv's `cu126` backend to Torch 2.9.1+cu126 and then accepted only
after actual CPU and GPU MACE inference passed.

Exact requested and resolved dependencies, Python/Torch/CUDA/GPU data, and the
runtime hash are under:

```text
reports/current-oam-comparison/runtime/
```

The old dependency lists in `models/mace/*.yml` are retained in each manifest as
historical artifact provenance. They are never injected into current commands.

## Model directory contract

```text
<model-dir>/
├── checkpoint.model
└── benchmark.toml
```

Start from `scripts/local_mace_benchmark/benchmark.example.toml`. The checkpoint
must be a non-empty regular file. Relative configured checkpoints must stay within
the model directory; an explicit `CUSTOM_CHECKPOINT` is hashed and recorded.

For multi-head checkpoints, set:

```toml
head = "the-training-head-name"
```

Omitting `head` is valid only when the checkpoint has one unambiguous/default head.
The calculator contract records available MACE head metadata.

## Custom diagnostic run

After placing the real checkpoint and `benchmark.toml`:

```bash
cd /home/k-ishihara/matbench/matbench-discovery-current-oam-20260728
export CUSTOM_MODEL_DIR=/absolute/path/to/custom-model-dir
export MBD_CURRENT_RUNTIME_PYTHON=/home/k-ishihara/matbench/runtimes/current-mace-20260728/.venv/bin/python
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark dry-run
```

Alternatively, `CUSTOM_CHECKPOINT=/absolute/path/to/checkpoint.model` overrides the
checkpoint named by the config. Both paths containing spaces are passed as argv,
not interpolated shell strings.

## Validation and scientific gates

Validate the configuration and inspect gate status without inference. Missing
scientific evidence is reported but does not block configuration validation:

```bash
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir validate
```

Inspect exact current-runtime commands without creating a run:

```bash
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir --print-commands dry-run
```

Run all bounded shared-runner smoke tests:

```bash
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir dry-run
```

Run the deterministic bounded subset:

```bash
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir subset
```

Dry-run and subset outputs are always diagnostic-only. Full/scored scientific
results require hash-bound records for all applicable metric families:

- `PASS_FORCE_STRESS`
- `PASS_RELATIVE_ENERGY`
- `PASS_ABSOLUTE_TOTAL_ENERGY`
- `PASS_MP_FORMATION_ENERGY`
- `PASS_BENCHMARK_INDEPENDENCE`

The last audit covers WBM ID/structure/label overlap, PhononDB-103, DynaMat,
diatomic references, and train/validation/test derivation history. Legacy
`[energy_gates]` booleans are retained only as migration metadata; changing them to
`true` cannot pass a gate. Each `[gate_evidence.*]` record must identify an actual
JSON evidence file, its SHA-256, validator version, and validation timestamp. The
validator re-hashes the checkpoint and every model/training/data/code provenance
file.

This wrapper uses an all-or-nothing full-task publication policy. In particular,
diatomics requires both relative- and absolute-energy evidence, and MD requires both
force/stress and absolute-energy evidence. There are no partially publishable full
task results.

When the user explicitly wants the complete computation before training provenance
is available, full artifact generation can be authorized separately:

```bash
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --run-id <new-full-diagnostic-run-id> \
  --gpu-indices 0,1 \
  --direct-workers 2 \
  --retry-limit 1 \
  --confirm-expensive-run \
  --allow-unvalidated-full-diagnostic \
  --plan-only \
  full
```

The same flag is required when resuming that exact plan. This does not turn a
failed scientific gate into a pass: the manifest/run identity records
`diagnostic_only_unvalidated_full`, Discovery is never marked valid for ranking,
and every failed metric family remains `publishable=false`. It is useful for
getting complete artifacts and provisional diagnostics while keeping later
evidence-bound scoring fail-closed.

## Direct full execution on ama (no Slurm)

Create an exact two-GPU plan first:

```bash
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --run-id <new-full-run-id> \
  --gpu-indices 0,1 \
  --direct-workers 2 \
  --retry-limit 1 \
  --confirm-expensive-run \
  --plan-only \
  full
```

This writes `direct/direct-dag.json` and a fail-closed
`direct/full-gate-template.json`. The schema-v3 gate is bound to the exact run
identity, checkpoint, Git/source state, resolved environment, protocol, enabled
tasks, every runner-script hash, shard range/count, retry policy, direct GPU
settings, pilot report, and per-task resource estimates.

After an all-task subset pilot, create its identity-bound report:

```bash
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.direct \
  --pilot-run-dir /home/k-ishihara/matbench/mbd-runs/<subset-run-id> \
  --full-run-dir /home/k-ishihara/matbench/mbd-runs/<new-full-run-id> \
  --output /home/k-ishihara/matbench/mbd-runs/<new-full-run-id>/direct/pilot.json
```

Populate a copy of the gate template with the pilot path/hash, concrete
`resources_by_task`, approver, current approval/expiry timestamps, and
`authorize_full_execution=true`. A boolean alone cannot authorize execution.
Launch the long-running parent inside `tmux` so SSH disconnection does not stop it:

```bash
tmux new-session -d -s <short-session-name> \
  "$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --run-dir /home/k-ishihara/matbench/mbd-runs/<new-full-run-id> \
  --gpu-indices 0,1 \
  --direct-workers 2 \
  --retry-limit 1 \
  --confirm-expensive-run \
  --full-gate-file /path/to/authorized-schema-v3-gate.json \
  --resume \
  full
```

The parent dynamically assigns Discovery, κ, 17 MD-system, and 92 diatomic-element
shards across the selected GPUs. It retries a failed shard within the bound limit,
then runs each strict merge and the final report only after all expected shards pass.
No `sbatch`, `squeue`, or other Slurm command is used.

## Resume identity

Every run stores `manifest.json`, `effective-config.json`, the checkpoint SHA-256,
the fixed Git commit, a benchmark-source state hash, actual SHA-256/MD5 for every
dataset, registry-MD5 comparison, resolved environment hash, runtime/profile hash,
controlled protocol, and command records. A single canonical `run_identity_hash` is
created in the manifest at run start; CSV/provenance reports reuse that value.
Resume fails if
any checkpoint, source, runtime, protocol, mode, or effective config identity
changes.

Use a new run directory after any such change:

```bash
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark \
  --model-dir /path/to/model-dir \
  --run-dir /home/k-ishihara/matbench/mbd-runs/<run-id> \
  --resume dry-run
```

## Output layout

Large outputs stay outside Git:

```text
/home/k-ishihara/matbench/mbd-runs/<run-id>/
├── manifest.json
├── effective-config.json
├── effective-config.toml
├── runtime/
├── logs/
├── direct/
├── discovery/
├── geo-opt/
├── kappa/
├── md/
├── diatomics/
├── summary.json
└── summary.md
```

Discovery and κ use strict shard merge. Geo-opt analysis remains a separate official
analysis step; the wrapper never fabricates symmetry metrics.

## Energy-reference rule

MACE's stored atomic energies/E0s are applied internally when the calculator returns
total energy. The Discovery writer then applies
`MaterialsProject2020Compatibility` and MBD's fixed MP elemental references.
Do not add/subtract checkpoint E0s again and do not fit an offset on WBM.

For a custom checkpoint, full Discovery is blocked until the training energy
convention, mixed-dataset alignment, and selected head are documented. See:

```text
reports/current-oam-comparison/energy-reference-audit.{md,json}
```

## Comparison-source labels

- `official_artifact_current_evaluator`: downloaded official artifact, recomputed
  with this fixed evaluator; protocol comes from the model YAML.
- `current_runtime_rerun`: actual checkpoint inference in the runtime above.
- `controlled_mace_metrics`: only MACE checkpoints rerun with identical explicit
  force threshold, step limit, optimizer, cell filter, dtype, and κ protocol.

Bounded results are marked `bounded` and are never presented as full metrics.
Unavailable OAM tasks remain unavailable rather than being filled with zero.

For artifact validation, saved-metric parity, strict evaluation coverage, and
protocol conformance are separate:

```json
{
  "metric_parity": "pass|fail",
  "strict_evaluation_coverage": "pass|fail|not_verifiable",
  "protocol_conformance": "pass|fail|not_verifiable",
  "strict_overall": "pass|fail"
}
```

`declared_artifact_integrity`, raw-ID coverage, analysis-eligible coverage, and
finite-metric coverage remain individually visible. `strict_overall` passes only
when metric parity, strict evaluation coverage, and protocol conformance pass.
