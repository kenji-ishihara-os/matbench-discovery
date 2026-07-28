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

## One-command custom run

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

## Execution gates

Validate without inference:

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

`full` has two independent locks:

1. `--confirm-expensive-run`; and
2. a schema-1 `--full-gate-file` whose dry-run, subset, resource, storage,
   scheduler-limit, and explicit-authorization fields are all `true`.

Generating scripts with `--slurm-only` does not submit them and does not require a
passing execution gate. Direct full execution does. Never guess account, partition,
wall time, memory, GPU, or array limits.

## Resume identity

Every run stores `manifest.json`, `effective-config.json`, the checkpoint SHA-256,
the fixed Git commit, a benchmark-source state hash, resolved environment hash,
runtime/profile hash, controlled protocol, and command records. Resume fails if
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
├── slurm/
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

For artifact validation, saved-metric parity and artifact completeness are separate:

```json
{
  "metric_parity": "pass|fail",
  "artifact_completeness": "pass|fail",
  "strict_overall": "pass|fail"
}
```

`strict_overall` passes only when both independent gates pass.
