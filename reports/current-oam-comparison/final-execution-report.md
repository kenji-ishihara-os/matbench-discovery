# Final execution report

Generated on 2026-07-28 for the fixed Matbench Discovery baseline and the
current-compatible MACE/OAM workflow.

## Outcome

The main bounded objective is complete:

- MACE-MP-0 and MACE-MPA-0 were loaded from fixed local checkpoints.
- Both passed float64 CPU and CUDA energy/forces/stress/reuse contracts.
- Both completed all four shared-runner task families in dry-run and bounded
  subset modes.
- EquiformerV3-OAM passed CPU/CUDA contracts and a shared Discovery dry-run.
- Seven public model artifacts (two MACE and five selected OAM) were re-evaluated.
- Full MACE jobs were not submitted because scheduler commands and cluster
  resource policy are unavailable. Fixed-commit scripts were generated instead.
- No custom checkpoint was present, so custom MACE execution remains blocked.

No full benchmark result is claimed.

## Fixed source and implementation

| item | value |
|---|---|
| upstream baseline | `21d9b1616442c3f97b30b6b1225d2c3742199112` |
| upstream date | `2026-07-26T15:34:53+02:00` |
| upstream subject | `Accelerate TACE calculator with OEQ + AOTI and rerun its speed benchmarks (#382)` |
| branch | `codex/current-mace-oam-benchmark-20260728` |
| port commit | `b92906819c4d19a075a434dafe8e7e919152cc78` |
| main implementation commit | `4765882a67341a66ea162543ae1f467b5cc414dd` |
| final source commit (LF-stable report CSVs) | `0181b68c19cbc525b73325d4e7db2775531f6f8c` |
| final benchmark-source hash | `9b620d1593ffa7633be0cddc8c6b2f92456bc9f86ec3f80a65f3e33966780c64` |
| preserved pre-port branch | `codex/local-mace-benchmark-20260728` at `4b39deb18640679973ff404e97531d9a70d093e2` |
| preserved patch | `/home/k-ishihara/matbench/patches/local-mace-benchmark-before-current-port-20260728.patch` |
| patch SHA-256 | `563c059bc74106c9c19084d9c67f68d328d53a41f344bae09782a6d06aee5e4c` |

The port adds explicit checkpoint/head support to registered MACE calculators and
all four shared runners; exact-runtime execution; immutable manifest, checkpoint,
runtime, source, and protocol identities; fail-fast resume; strict merge/read-back
checks; MD subset validation; full-run gates; non-submitting Slurm generation;
artifact inventory/evaluation; energy-reference audit; and source-labeled
comparisons. EquiformerV3 Discovery is permitted only with an explicit
checkpoint. Official model YAML files remain read-only.

## Resolved runtimes

| purpose | Python / Torch | key packages | runtime profile hash |
|---|---|---|---|
| MACE benchmark | Python 3.12.3 / Torch 2.9.1+cu126 | MBD 1.3.1 editable, mace-torch 0.3.16, ASE 3.29.0, NumPy 2.5.1, pandas 3.0.5, pymatgen 2026.5.4 | `576b89b270567a595f8b57be02957cd59637599a8875ec313022dc0262a1ef93` |
| EquiformerV3 | Python 3.11.15 / Torch 2.7.1+cu126 | official source `a7300c58df683dc99cb48027d5bfd4c887486c48`, NumPy 2.2.6, SciPy 1.16.1 | `b1755da259bfb807013602822c5b1dd563e09dcbfb68fb94843a53ffa6d0947e` |
| current fairchem API probe | Python 3.12.3 / Torch 2.8.0+cu126 | fairchem-core 2.21.0 | `0baff5af9c69e5fe906b2d884ef4f6dd342a9da26d08458d859a797a9788b200` |

Hardware was two NVIDIA A100 80 GiB GPUs with driver 560.35.05. The historical
model-card dependency lists were recorded as provenance only. They were not used
to downgrade the current MBD environment because their older NumPy/Torch/API
constraints conflict with the current code.

## Execution-state separation

| stage | MACE-MP-0 | MACE-MPA-0 | EquiformerV3-OAM | custom MACE |
|---|---|---|---|---|
| inspected only | yes | yes | yes | model directory absent |
| command generated | yes | yes | yes | supported by wrapper, no concrete checkpoint command |
| environment resolved | yes | yes | yes | generic MACE runtime resolved |
| checkpoint downloaded/fixed | yes | yes | yes | no |
| checkpoint loaded | yes | yes | yes | no |
| CPU inference executed | pass | pass | pass | no |
| GPU inference executed | pass | pass | pass | no |
| dry-run completed | all tasks, 6/6 | all tasks, 6/6 | Discovery, 4/4 records | no |
| subset completed | all tasks, 6/6 | all tasks, 6/6 | not run | no |
| full job submitted | no | no | no | no |
| full job completed | no | no | no | no |
| official artifact evaluated | all five tasks | all five tasks | three published tasks | not applicable |

Checkpoint identities:

| model | bytes | SHA-256 | CPU | CUDA |
|---|---:|---|---:|---:|
| MACE-MP-0 | 44,422,970 | `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845` | pass | pass |
| MACE-MPA-0 | 79,462,305 | `75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638` | pass | pass |
| EquiformerV3-OAM | 486,243,861 | `429ccded98163122e7ba588d78e2441653f37f3e091e106c432807fe373c8f98` | pass | pass |

## Actual MACE runs

Completed run directories:

```text
/home/k-ishihara/matbench/mbd-runs/current-mace-mp-0-dry-run-20260728-v2
/home/k-ishihara/matbench/mbd-runs/current-mace-mpa-0-dry-run-20260728-v1
/home/k-ishihara/matbench/mbd-runs/current-mace-mp-0-subset-20260728-v2
/home/k-ishihara/matbench/mbd-runs/current-mace-mpa-0-subset-20260728-v2
```

Every completed run has six successful command records: Discovery shard and
strict merge, κ shard and strict merge, MD, and diatomics. Repeating with
unchanged identity skipped all six; changed model/config identity was rejected
before execution.

The controlled subset protocol hash is identical for both checkpoints:
`36c1a66970c2deb8a76b0a2147da83940b996266732c7f4d3f9e25d7c336033f`.
The actual subset source state was
`539dd3e5bdc7136a1f2dbe8f4f6204ea591cd3572d6414fb1e4b1b903058ea6f`;
the final full plans use the later fixed implementation source hash shown above.

The bounded subset covers 4 Discovery structures, 1 κ structure,
`bulkAu_1500K_Kapil` for 200 MD steps, and H–Li homonuclear curves at 20 points.
All corresponding artifacts were persisted and read back. Detailed metrics are
in `current_runtime_rerun_metrics.csv` and `comparison.md`; they are not full
metrics.

## OAM inventory and execution

The dynamic inventory found 63 model cards and 18 active OAM candidates. Five
main comparisons were selected:

- EquFlashV2-45M-OAM and EquiformerV3-OAM for current high Discovery accuracy.
- eSEN-30M-OAM and eqV2-M-OMat-sAlex-MP because the prompt explicitly prioritizes
  them and they publish all five task families.
- TECE-OAM-RRA-1.0 because it is current (2026-07), publishes all five task
  families, and has strong Discovery/κ artifacts.

EquiformerV3 current-runtime Discovery completed 4/4 records with no failed
records, strict merge, and official read-back:

```text
/home/k-ishihara/matbench/mbd-runs/current-equiformer-v3-oam-discovery-dry-run-20260728-v2
```

eSEN and eqV2 are `current_runtime_blocked`: anonymous checkpoint fetches
returned HTTP 401 and the current fairchem API lacks the registered adapter's
`OCPCalculator`. EquFlashV2 and TECE are `artifact_only`.

## Official artifact evaluation

Seven models and all their declared artifact tasks were evaluated. Saved-metric
parity passed for every task. Artifact completeness passed everywhere except the
public MACE-MP Discovery CSV, which lacks 38 of 256,963 canonical IDs.

For those 38 rows, canonical reindexing leaves `NaN`. Classification treats them
as predicted unstable (2 false negatives and 36 true negatives); regression
metrics exclude them and use 256,925 rows. This reproduces the saved MACE-MP
metrics without modifying the CSV.

Full official Discovery headline:

| model | F1 | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| MACE-MP-0 | 0.668 | 0.055 | 0.099 | 0.698 |
| MACE-MPA-0 | 0.836 | 0.028 | 0.073 | 0.837 |
| EquFlashV2-45M-OAM | 0.910 | 0.018 | 0.066 | 0.866 |
| EquiformerV3-OAM | 0.912 | 0.017 | 0.067 | 0.862 |
| eSEN-30M-OAM | 0.902 | 0.018 | 0.067 | 0.860 |
| eqV2-M-OMat-sAlex-MP | 0.896 | 0.020 | 0.071 | 0.842 |
| TECE-OAM-RRA-1.0 | 0.910 | 0.017 | 0.066 | 0.865 |

These are artifact/current-evaluator results, not new full inference.

## Energy-reference audit

Status is `pass` for MACE-MP-0 and MACE-MPA-0. Their stored atomic energies/E0s
are internal to MACE's total-energy output. The current Discovery writer then
applies `MaterialsProject2020Compatibility` and subtracts MBD's fixed MP
elemental references. No second E0 correction, fitted WBM offset, manual shift,
or artifact repair was performed.

Custom Discovery remains gated until a real checkpoint, its training energy
convention, mixed-dataset energy alignment, and selected head are documented.

## Resources, full plans, and scheduler state

Bounded observations produced low-confidence linear estimates:

| model | Discovery GPU-h | κ GPU-h | MD GPU-h | diatomics GPU-h | sum |
|---|---:|---:|---:|---:|---:|
| MACE-MP-0 | 791.250 | 5.551 | 78.491 | 1.339 | 876.631 |
| MACE-MPA-0 | 793.664 | 5.460 | 79.820 | 1.372 | 880.316 |

The Discovery figures are explicitly non-binding lower estimates: only four
structures and at most two relaxation steps were observed, while full structures
may require up to 500 steps. System size and displacement counts also vary for
MD and κ. `/home` had about 1.5 TiB free.

Fixed-commit full plans:

```text
/home/k-ishihara/matbench/mbd-runs/current-mace-mp-0-full-plan-20260728-v3
/home/k-ishihara/matbench/mbd-runs/current-mace-mpa-0-full-plan-20260728-v3
```

Each contains eight scripts for Discovery, κ, MD, and diatomic arrays/merges.
Each script embeds implementation commit
`0181b68c19cbc525b73325d4e7db2775531f6f8c` and the appropriate checkpoint
hash. Each plan manifest records source hash
`9b620d1593ffa7633be0cddc8c6b2f92456bc9f86ec3f80a65f3e33966780c64`.
The scripts contain no `sbatch` command and no `--write-yaml`.

Scheduler state:

- `sbatch`, `sinfo`, `squeue`, `sacct`: unavailable.
- Account/partition/wall-time/memory/GPU/array limits: unknown.
- Job IDs: none.
- Submitted jobs: 0.
- Completed full jobs: 0.

The generated scripts intentionally contain no guessed account, partition, time,
memory, or GPU directives. They must not be submitted until those values and the
user's quota are confirmed.

## Tests and checks

- Targeted suite:
  `157 passed in 33.25s`.
- Full suite:
  `1271 passed, 1 skipped in 139.83s` on the final source commit.
- Post-CSV-writer targeted suite:
  `36 passed in 31.04s`.
- Ruff formatting:
  all changed Python files formatted.
- Ruff lint:
  all changed Python files passed.
- `git diff --check`:
  passed.
- Resolved-runtime import contract:
  executed using the exact MACE runtime, not a command-string-only test.

## Exact blockers and next commands

The next safe scheduler action is inspection, not submission:

```bash
ssh ama
cd /home/k-ishihara/matbench/matbench-discovery-current-oam-20260728
command -v sbatch sinfo squeue sacct
df -h /home/k-ishihara/matbench
sed -n '1,120p' /home/k-ishihara/matbench/mbd-runs/current-mace-mp-0-full-plan-20260728-v3/slurm/discovery-array.sh
sed -n '1,120p' /home/k-ishihara/matbench/mbd-runs/current-mace-mpa-0-full-plan-20260728-v3/slurm/discovery-array.sh
```

After the cluster exposes scheduler commands and the account, partition,
wall-time, memory, GPU, array, and quota constraints are confirmed, regenerate a
new uniquely named plan if any resource or source identity changes. Do not resume
the v3 plan after such a change. There is deliberately no copy/paste submission
command with guessed resource values.

For a custom checkpoint:

```bash
ssh ama
cd /home/k-ishihara/matbench/matbench-discovery-current-oam-20260728
export CUSTOM_MODEL_DIR=/absolute/path/to/custom-model-dir
export MBD_CURRENT_RUNTIME_PYTHON=/home/k-ishihara/matbench/runtimes/current-mace-20260728/.venv/bin/python
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark validate
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark dry-run
"$MBD_CURRENT_RUNTIME_PYTHON" -m scripts.local_mace_benchmark.benchmark subset
```

The custom Discovery task remains blocked until the energy-reference provenance
gate is satisfied.

## Repository and external-action state

At report generation, `git status --short` contained only:

```text
?? reports/current-oam-comparison/
```

The report artifacts are committed locally after generation. No `git push`,
remote branch mutation, PR, release, upload, Figshare write, or leaderboard
submission was performed.
