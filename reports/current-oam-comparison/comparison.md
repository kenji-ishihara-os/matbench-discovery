# Current MACE/OAM comparison

## Result-source separation

Two result families are intentionally kept separate:

1. `official_artifact_current_evaluator` reads the model-card artifact and
   recomputes its metrics with the pinned current evaluator.
2. `current_runtime_rerun` is new checkpoint inference. The MACE reruns are
   bounded subsets and must not be interpreted as full benchmark metrics.

`controlled_mace_metrics.csv` contains only MACE-MP-0 and MACE-MPA-0 subset rows
because their explicit protocol hashes are identical:
`36c1a66970c2deb8a76b0a2147da83940b996266732c7f4d3f9e25d7c336033f`.
No cross-family or cross-task aggregate is defined.

## Official artifact, current evaluator

The following are full Discovery metrics from public artifacts, not newly
generated full predictions.

| model | F1 | MAE (eV/atom) | RMSE | R² | evaluator `missing_preds` | canonical IDs |
|---|---:|---:|---:|---:|---:|---:|
| MACE-MP-0 | 0.668 | 0.055 | 0.099 | 0.698 | 38 | 256,925 / 256,963 |
| MACE-MPA-0 | 0.836 | 0.028 | 0.073 | 0.837 | 4 | 256,963 / 256,963 |
| EquFlashV2-45M-OAM | 0.910 | 0.018 | 0.066 | 0.866 | 2 | 256,963 / 256,963 |
| EquiformerV3-OAM | 0.912 | 0.017 | 0.067 | 0.862 | 2 | 256,963 / 256,963 |
| eSEN-30M-OAM | 0.902 | 0.018 | 0.067 | 0.860 | 2 | 256,963 / 256,963 |
| eqV2-M-OMat-sAlex-MP | 0.896 | 0.020 | 0.071 | 0.842 | 2 | 256,963 / 256,963 |
| TECE-OAM-RRA-1.0 | 0.910 | 0.017 | 0.066 | 0.865 | 2 | 256,963 / 256,963 |

All saved metrics reproduced within absolute tolerance `1e-12`. Completeness
passed for every evaluated artifact/task except MACE-MP Discovery, whose public
CSV lacks exactly 38 canonical IDs. See `artifact_validation.json` for per-field
checks.

The full official κ-103 headline is:

| model | κ_SRME |
|---|---:|
| MACE-MP-0 | 0.6823 |
| MACE-MPA-0 | 0.4123 |
| EquFlashV2-45M-OAM | 0.0941 |
| EquiformerV3-OAM | 0.1178 |
| eSEN-30M-OAM | 0.1704 |
| eqV2-M-OMat-sAlex-MP | 1.7707 |
| TECE-OAM-RRA-1.0 | 0.0927 |

These values use each model card's declared protocol and artifact. They are not a
controlled current-runtime rerun.

## Task coverage

| model | Discovery | geo-opt | κ-103 | MD | diatomics | actual current-runtime status |
|---|---:|---:|---:|---:|---:|---|
| MACE-MP-0 | complete except 38 absent IDs | complete | complete | complete | complete | CPU/CUDA contract + all-task dry-run + bounded subset |
| MACE-MPA-0 | complete | complete | complete | complete | complete | CPU/CUDA contract + all-task dry-run + bounded subset |
| EquFlashV2-45M-OAM | complete | complete | complete | not available | not available | artifact only |
| EquiformerV3-OAM | complete | complete | complete | not available | not available | CPU/CUDA contract + Discovery dry-run |
| eSEN-30M-OAM | complete | complete | complete | complete | complete | checkpoint/API blocked |
| eqV2-M-OMat-sAlex-MP | complete | complete | complete | complete | complete | checkpoint/API blocked |
| TECE-OAM-RRA-1.0 | complete | complete | complete | complete | complete | artifact only |

Unavailable tasks are not assigned a zero.

## Actual current-runtime MACE execution

Both checkpoints loaded with float64 and passed energy, forces, periodic stress,
and calculator-reuse contracts on CPU and NVIDIA A100 CUDA.

| item | MACE-MP-0 | MACE-MPA-0 |
|---|---|---|
| checkpoint SHA-256 | `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845` | `75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638` |
| all-task dry-run | completed, 6/6 commands | completed, 6/6 commands |
| unchanged resume | 6/6 skipped | 6/6 skipped |
| bounded subset | completed, 6/6 commands | completed, 6/6 commands |
| Discovery coverage | 4 structures, strict merge | 4 structures, strict merge |
| κ coverage | 1 / 103 structures, strict merge | 1 / 103 structures, strict merge |
| MD coverage | 1 / 17 systems, 200 steps | 1 / 17 systems, 200 steps |
| diatomics coverage | H–H through Li–Li, 20 points, 3 scored | H–H through Li–Li, 20 points, 3 scored |
| full status | planned, not submitted | planned, not submitted |

Selected bounded diagnostics:

| metric | MACE-MP-0 | MACE-MPA-0 |
|---|---:|---:|
| Discovery MAE (4 structures only) | 0.129 | 0.147 |
| Discovery RMSE (4 structures only) | 0.227 | 0.259 |
| MD rollout time (1 system / 200 steps) | 24.23 s | 25.04 s |
| MD max GPU memory | 0.359 GiB | 0.474 GiB |
| MD max RSS | 3.406 GiB | 3.448 GiB |
| MD RDF error | 9.8357 | 9.9872 |
| MD ADF error | 1.1765 | 1.3924 |
| MD VDOS error | 2.4307 | 3.5287 |
| MD pressure MAE | 0.7527 | 1.5394 |
| diatomic PBE energy MAE (3 elements) | 1.903 | 1.704 |
| diatomic PBE force MAE (3 elements) | 2.942 | 2.341 |

These small-sample numbers are pipeline diagnostics. In particular, the
four-structure Discovery classification metrics are dominated by 256,959
intentional `NaN` rows and are not scientifically comparable with the full
official table.

## Actual current-runtime OAM execution

EquiformerV3-OAM's public 486,243,861-byte checkpoint
(`429ccded98163122e7ba588d78e2441653f37f3e091e106c432807fe373c8f98`)
passed CPU/CUDA energy-force-stress-reuse contracts. Its shared Discovery runner
then produced 4/4 records with no failures, strict merge, official artifact
read-back, and a geo-opt artifact. This is a dry-run pipeline result, not a full
metric.

eSEN and eqV2 were not forced through an unverified loader: their declared
checkpoint URLs returned HTTP 401 anonymously, and the current fairchem API no
longer exports the calculator class expected by the registered adapter. EquFlashV2
and TECE remained artifact-only in this execution.

## Interpretation

- On the public full Discovery artifacts, all five selected OAM models markedly
  outperform MACE-MP-0 and also exceed MACE-MPA-0 on F1 and formation-energy
  errors.
- MACE-MPA-0 improves substantially over MACE-MP-0 in the full official
  Discovery and κ-103 artifacts.
- The bounded MACE reruns establish current-runtime compatibility and end-to-end
  runner correctness; they do not establish new full-model rankings.
- The official OAM comparison is not a controlled runtime comparison because
  protocols, historical hardware, and environments differ by model.
