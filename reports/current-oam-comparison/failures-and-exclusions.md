# Failures, blockers, and exclusions

This document records every material failure or exclusion encountered in the
current MACE/OAM benchmark. A blocked or unavailable task is never replaced with
zero, and no prediction or metric artifact was repaired by hand.

## Active blockers

| scope | status | exact blocker | consequence |
|---|---|---|---|
| MACE-MP-0 full | `planned_not_submitted` | `sbatch`, `sinfo`, `squeue`, and `sacct` are unavailable; account, partition, wall-time, memory, GPU, and array limits are unknown | eight fixed-commit scripts were generated, but no job was submitted |
| MACE-MPA-0 full | `planned_not_submitted` | same scheduler/policy blocker | eight fixed-commit scripts were generated, but no job was submitted |
| custom MACE | `blocked_missing_checkpoint_and_training_provenance` | no custom checkpoint/model directory was present; training energy convention, mixed-dataset alignment, and selected head are unknown | no custom load, contract, dry-run, subset, or full result |
| eSEN-30M-OAM rerun | `current_runtime_blocked` | declared Hugging Face URL returned HTTP 401 without a configured token; current `fairchem-core==2.21.0` also removed `fairchem.core.OCPCalculator`, which the registered adapter imports | official artifacts were evaluated; checkpoint inference was not forced |
| eqV2-M-OMat-sAlex-MP rerun | `current_runtime_blocked` | same checkpoint-access and fairchem API split as eSEN | official artifacts were evaluated; checkpoint inference was not forced |
| EquFlashV2 / TECE rerun | `artifact_only` | not attempted after handling the three required priority candidates | official artifacts only; this is not a failed inference |

Disk availability was checked: `/home` had about 1.5 TiB free. Storage was not the
blocking gate.

## Artifact completeness exception

The public MACE-MP Discovery CSV contains 256,925 of the 256,963 canonical IDs:
38 IDs are absent and no unexpected IDs are present. The evaluator reindexes onto
the canonical ID set and leaves those 38 predictions as `NaN`.

- Saved-metric parity: `pass`.
- Artifact completeness: `fail`.
- Strict overall status: `fail`.
- Classification metrics treat a missing prediction as predicting unstable. Of
  these 38 rows, 2 are actually stable and count as false negatives; 36 are
  actually unstable and count as true negatives.
- MAE, RMSE, and R² exclude the missing rows and use the 256,925 finite
  predictions.
- The CSV was not edited, padded, or regenerated.

MACE-MPA and all five selected OAM artifacts contain the complete canonical ID
set. Their reported `missing_preds` values (4 for MACE-MPA and 2 for each selected
OAM model) are evaluator-masked predictions, not absent material IDs, so their
canonical-ID completeness gate passes.

The four-structure dry-run/subset Discovery artifacts intentionally omit 256,959
canonical IDs. Their metrics are marked `bounded_or_incomplete` and are excluded
from full-model comparisons.

## Preserved diagnostic failures

| attempt | failure | resolution / disposition |
|---|---|---|
| unconstrained current MACE runtime | resolver selected Torch 2.13, whose CUDA build could not initialize with driver 560.35.05 | rebuilt with the cu126 backend; Torch 2.9.1+cu126 passed CPU and CUDA contracts |
| MACE-MP subset v1 | configured MD system `bulkAu` was absent from the current DynaMat reference | added pre-execution system validation and used canonical `bulkAu_1500K_Kapil` in v2 |
| MACE-MPA subset v1 | same stale MD system name | same fix; v2 completed |
| EquiformerV3 runtime, first resolve | SciPy 1.17 removed the `sph_harm` API expected by the official source | pinned the official compatible SciPy 1.16.1 |
| EquiformerV3 Discovery dry-run v1 | historical archival guard rejected execution | public checkpoint and isolated runtime were verified; runner now requires an explicit checkpoint and v2 passed |
| test-generated `alignn.yml.lock` | empty lock file remained after the full test suite | moved outside the repository to `/home/k-ishihara/matbench/mbd-runs/test-generated-files-20260728/alignn.yml.lock` |

Failed v1 run directories were preserved for audit:

```text
/home/k-ishihara/matbench/mbd-runs/current-mace-mp-0-subset-20260728-v1
/home/k-ishihara/matbench/mbd-runs/current-mace-mpa-0-subset-20260728-v1
/home/k-ishihara/matbench/mbd-runs/current-equiformer-v3-oam-discovery-dry-run-20260728-v1
```

## Explicit exclusions

- Historical dependency pins remain provenance and were not injected into the
  current runtime.
- Missing or non-finite predictions were not filtered with a repair script.
- No WBM label was used to fit an energy offset.
- No official model YAML was written.
- No cross-task aggregate was invented because upstream defines none.
- No full metric is inferred from dry-run/subset observations.
- No scheduler account, partition, resource directive, or quota was guessed.
- No push, PR, release, Figshare upload, or leaderboard submission occurred.
