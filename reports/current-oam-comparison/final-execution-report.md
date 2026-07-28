# Final execution report after ChatGPT Pro review

2026-07-28 のレビュー指摘を実装・再検証した最終報告です。bounded
execution は完了しましたが、full benchmark は実行しておらず、full score
は主張しません。

## 結論

- 公式artifact 7モデルの saved-metric parity はすべて `pass`。
- MACE-MP-0 / MACE-MPA-0 は、最終固定ソースから dry-run と subset を
  新規 run ID で再実行して完了。
- EquiformerV3-OAM も同じ固定ソースから Discovery dry-run を再実行。
- bounded Discovery は `subset_4.MAE/RMSE/R2` だけを出力し、
  `valid_for_ranking=false`。canonical full-set分類指標は出力しない。
- full plan は新規IDで DAG と fail-closed gate template だけを生成。
  scheduler情報と representative pilot がないため job submission は0件。
- custom MACE checkpoint は未提供で、task-specific energy gate は blocked。
- eSEN / eqV2 は公式checkpointへのアクセスとloader互換性が未確認のため
  blocked。推測したloaderでは実行していない。

## 3種類のソースID

| identity | value |
|---|---|
| fixed upstream baseline | `21d9b1616442c3f97b30b6b1225d2c3742199112` |
| review-remediation implementation | `fdfebbbd4b727de5da1d4e275829d2b03c73daab` |
| bounded execution source | `dc72b339dc4e34d90b4db373b8d1c2eacdad198b` |
| bounded execution source-state hash | `024b5a41f8b36ed549dc41a6a0f6e8c44807fc77bf25caed49a3db4d4d4ec754` |
| branch | `codex/current-mace-oam-benchmark-20260728` |
| remote pushed | `false` |

全5件の最終runで execution commit と source-state hash は一致し、
`dirty_at_run_start=false` です。レポート生成物は source-state hash の対象外で、
後続の report bundle commit として分離します。

## 最終 bounded runs

```text
/home/k-ishihara/matbench/mbd-runs/current-mace-mp-0-dry-run-review-final-20260728-v1
/home/k-ishihara/matbench/mbd-runs/current-mace-mpa-0-dry-run-review-final-20260728-v1
/home/k-ishihara/matbench/mbd-runs/current-mace-mp-0-subset-review-final-20260728-v1
/home/k-ishihara/matbench/mbd-runs/current-mace-mpa-0-subset-review-final-20260728-v1
/home/k-ishihara/matbench/mbd-runs/current-equiformer-v3-oam-discovery-dry-run-review-final-20260728-v1
```

MACE subset は Discovery 4構造、κ 1構造、MD 1 system/200 steps、
H–Li diatomics 20 points の pipeline diagnostic です。

| bounded Discovery diagnostic | MACE-MP-0 | MACE-MPA-0 | EquiformerV3-OAM |
|---|---:|---:|---:|
| n_present / n_expected | 4 / 256,963 | 4 / 256,963 | 4 / 256,963 |
| MAE | 0.129 | 0.147 | 0.139 |
| RMSE | 0.227 | 0.259 | 0.245 |
| R² | 0.394 | 0.212 | 0.294 |
| metric validity | diagnostic only | diagnostic only | diagnostic only |
| valid for ranking | false | false | false |

## 公式 Discovery artifact の欠損意味論

公式評価器はcanonical IDへ再整列し、absent/NaN を分類時だけ unstable
側へ補完します。これは **evaluator-imputed outcome** であり、モデル自身が
unstable と予測したことを意味しません。MAE/RMSE/R² は欠損行を除外します。

| model | n_present | n_finite | evaluator missing | official F1 |
|---|---:|---:|---:|---:|
| MACE-MP-0 | 256,925 | 256,925 | 38 canonical absent | 0.6677789849 |
| MACE-MPA-0 | 256,963 | 256,959 | 4 present then evaluator-masked | 0.8355690619 |
| EquFlashV2-45M-OAM | 256,963 | 256,961 | 2 present then evaluator-masked | 0.9101602705 |
| EquiformerV3-OAM | 256,963 | 256,961 | 2 present then evaluator-masked | 0.9123350208 |
| eSEN-30M-OAM | 256,963 | 256,961 | 2 present then evaluator-masked | 0.9024823503 |
| eqV2-M-OMat-sAlex-MP | 256,963 | 256,961 | 2 present then evaluator-masked | 0.8963625603 |
| TECE-OAM-RRA-1.0 | 256,963 | 256,961 | 2 present then evaluator-masked | 0.9102568460 |

MACE-MP-0 の38件では、評価器補完により実際にstableな2件が FN、
unstableな36件が TN に寄与します。理由は公開artifactだけからは検証不能です。
complete-case sensitivity は F1=`0.6677919407`、公式値との差は
`+0.0000129558` です。これは sensitivity analysis であり、leaderboard
metric を置換しません。全38 IDは `mace-mp-missing-38-ids.csv` にあります。

## Completeness gate の分離

各taskで次を別々に記録します。

1. `declared_artifact_integrity`
2. `raw_prediction_id_coverage`
3. `analysis_eligible_coverage`
4. `finite_metric_coverage`

Geo-opt の公開analysis CSVは checksum/schema/finite metrics を検証できるため
`declared_artifact_integrity=pass` です。一方、raw relaxed-structure ID と
analysis eligibility rule はartifactから復元できないため両coverageは
`not_verifiable` です。特に MACE-MP-0 の `n_structures=249,254` を
canonical 256,963件の完全性passとは扱いません。

## Controlled MACE view

`current_runtime_rerun_metrics.csv` が全 current-runtime result の一次表です。
`controlled_mace_metrics.csv` は、protocol hash が一致する MACE 2モデルだけを
filterした明示的派生表です。

| file | SHA-256 |
|---|---|
| current runtime source CSV | `6864d9bbbd8db53f6793dbe0f9656972946b3bf5ca80e36c8ab254f80eefd18b` |
| controlled MACE derived CSV | `60a870ad71d70d63c370c2935dca798b9d556fdd1938d4a62200a3de3c31c966` |

派生表の各行に `comparison_scope=controlled_mace` と
`derived_from_sha256=6864d9…` を保存しています。

## Provenance hash hierarchy

- `base_environment_hash`: resolved Python/package/hardware environment。
- `model_runtime_profile_hash`: model-specific runtime と source/protocol。
- `run_identity_hash`: source state、checkpoint、effective config、runtime、
  mode、dataset identity を統合したrun固有ID。

`run-provenance.json` は manifest、effective config、summary、commands、
logs、Slurm plan、dataset registry hash、MD seed をrunごとに記録します。

## Custom MACE energy gate

custom checkpoint がないため全gateは `blocked_missing_evidence` です。

| gate | required for |
|---|---|
| `PASS_FORCE_STRESS` | κ、MD force/stress metrics |
| `PASS_RELATIVE_ENERGY` | diatomics relative-energy/shape metrics |
| `PASS_ABSOLUTE_TOTAL_ENERGY` | MD absolute-energy、diatomics absolute PBE metrics |
| `PASS_MP_FORMATION_ENERGY` | Discovery |

checkpoint/config/data/code hash、MACE version、dtype、elements、ZBL、heads、
E0/scale/shift、energy meaning、units/stress convention、各datasetのDFT metadata、
mixed-dataset alignment equation/reference、MP2020 metadata、独立検証が必須です。
WBM labelへのoffset fit、artifact手修正、checkpoint E0の二重補正は禁止です。

## fairchem / eSEN / eqV2

公式 `fairchem-core==2.21.0` の実環境をprobeし、旧
`fairchem.core.common.relaxation.ase_utils.OCPCalculator` は存在せず、
現行APIが `fairchem.core.FAIRChemCalculator` と
`fairchem.core.units.mlip_unit.load_predict_unit` であることを確認しました。

ただし、eSEN/eqV2 の公式checkpointはanonymous accessで401となり、
2.21 loaderがそのexact checkpoint formatを受理するか未検証です。許可する経路は
次のどちらかだけです。

- official checkpointを2.21 official loaderが実際に受理した後のversion-gated adapter
- official historical 1.10-compatible isolated runtime

公式Hugging Face以外を使わず、tokenはread-only・非loggingとします。

## Full benchmark: BLOCKED

新規 full plan:

```text
/home/k-ishihara/matbench/mbd-runs/current-mace-mp-0-full-plan-review-final-20260728-v1
/home/k-ishihara/matbench/mbd-runs/current-mace-mpa-0-full-plan-review-final-20260728-v1
```

各planには8 scripts、`slurm-dag.json`、`full-gate-template.json` があります。
arrayからstrict merge/aggregateへのedgeは `afterok` です。source/runtime/resource
設定変更後は新run IDを作り、旧planをresumeしません。

未確認事項:

- scheduler commands/documentation
- account、partition、QOS
- wall-time、memory、GPU policy
- array size/concurrency
- storage/quota
- representative pilot と retry policy

`sbatch` 等は利用不能で、job IDはなく、submissionは0件です。resource estimateは
4件Discovery等からの非拘束・low-confidence線形外挿にすぎません。

## Verification と external actions

- lint: all checks passed
- targeted: `41 passed, 1 skipped`
- full: `1276 passed, 2 skipped in 112.72s`
- saved metric parity: all declared tasks pass
- official model YAML writes: 0
- full jobs submitted: 0
- git push / PR / release / upload / leaderboard write: 0

