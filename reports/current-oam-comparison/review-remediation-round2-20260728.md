# 第2回レビュー対応と custom MACE 実行記録

作成日: 2026-07-28（Asia/Tokyo）

## 結論

`chatgpt_pro_review_remediation_round2_20260728.md` の P0 修正を実装し、
既存runから比較表を再生成した。さらに Windows 側で見つかった自作MACE
checkpoint 7件を `ama` へ転送し、最新の
`mace_osaka_oam0_medium.model` を一次評価対象として、CPU/CUDA calculator
contract、all-task dry-run、bounded subset を実行した。

自作モデルは全taskでartifact生成・strict merge/read-backまで成功している。
ただしcheckpointと一緒にtraining config/data manifest/DFT metadata/energy
alignment/benchmark overlap auditは提供されていない。このため、full artifact
計算は明示的な「未検証診断full」として実行可能にした一方、科学gateが通るまで
ランキング・公開可能とは扱わない。

## Round 2 修正

- canonical `run_identity_hash`をrun開始時のmanifest所有値へ一本化した。
- dataset actual SHA-256/MD5、registry MD5、照合結果をmanifestとidentityへ固定した。
- custom energy gateをcheckpoint/config/data/code hashへ結び付くschema-v1
  evidence recordへ変更した。
- `PASS_BENCHMARK_INDEPENDENCE`にWBM、PhononDB-103、DynaMat、diatomic、
  split derivation historyを要求した。
- diatomicsはrelative+absolute、MDはforce/stress+absoluteを要求する
  all-or-nothing policyへ統一した。
- schema-v3 full gateをrun/checkpoint/source/runtime/protocol/DAG/pilot/resource/
  approvalへ結び付けた。
- Slurmに依存しない2-GPU worker pool、retry、strict merge、最終集計を実装した。
- κ material ID、diatomic元素/formula/curve/point数、MD-only seedをmachine-readable
  tableへ保存した。
- artifact integrityをchecksum/size/schemaから導出し、
  `strict_evaluation_coverage`と`protocol_conformance`を分離した。
- official machine-readable table
  `artifact_metrics_current_eval.csv`を引継ぎbundle対象へ追加した。

bundled diatomic referenceは、現在のGit blobのMD5
`d090dcf5d208ad94c188e017d0e0b149`に対してprivate mirror registryが
`0998ff21658f9c99d270a885d4be1b47`のままである。実bytesのSHA-256/MD5はrun
identityへ固定し、registry mismatchもschema-v3 gateへ明示的に結び付ける。
不一致を隠して`hash_verified=true`にはしない。

## custom checkpoint

一次対象:

```text
/home/k-ishihara/matbench/our_models/mace/mace_osaka_oam0_medium.model
SHA-256: 64ef6d084c2fe9a4ff27028cc56e38b55c3d6c56fd16e85163aa77d51ac154ba
size: 79,482,651 bytes
selection: 提供された7 checkpoint中で最も新しいmtime
```

抽出結果:

- `mace.modules.models.ScaleShiftMACE`
- head: `default`（single-head）
- 89元素（Z=1–83, 89–94）
- `r_max=6.0 Å`
- 2 interaction layers
- 128 channels、最大 `l=3`
- ZBL pair repulsion有効
- checkpoint E0 vector有り
- scale `2.7329`、shift `0.0`
- CPU/CUDAともfloat64 energy/forces/stress/reuse contract: PASS

残る6 checkpointもCPU contractは全件PASS。一次対象だけはCPU/CUDA双方を通した。

## 実行済みcustom run

### all-task dry-run

```text
/home/k-ishihara/matbench/mbd-runs/mace-osaka-oam0-medium-dry-round2-20260728-v1
run_identity_hash: fa47055f8558fba585fe76f499cb6e0c13415b847119ba36b50274afc53e1618
source commit: 8c628979aba2bd8153fa06c2cdb591ff372fc870
source dirty: false
wall time: 約3分25秒
status: completed
```

Discovery 4 IDs、κ `mp-1007652`、MD
`CsSnI3_500K_Ivor_VASP`、diatomic H/He/Liを実推論し、全6 commandがreturn
code 0。

### bounded subset

```text
/home/k-ishihara/matbench/mbd-runs/mace-osaka-oam0-medium-subset-round2-20260728-v1
source commit: 8c628979aba2bd8153fa06c2cdb591ff372fc870
source dirty: false
wall time: 約3分23秒
status: completed
```

- Discovery: 4/256,963、MAE `0.234 eV/atom`、RMSE `0.342`、R² `-0.374`
- κ: `mp-1007652` 1/103
- MD: `bulkAu_1500K_Kapil`、200 steps、seed 0、実run time `24.86 s`
- diatomic: H/He/Li、各20 points、3 curves

これらはrunner/loader/artifact contract確認用の診断値であり、fullランキング値ではない。

## 診断fullと科学fullの分離

`--allow-unvalidated-full-diagnostic`を追加した。これを使うfull runは:

- full canonical artifactを同じofficial shared runnerで生成する。
- run identityに`diagnostic_only_unvalidated_full`を保存する。
- schema-v3 direct gate、全task pilot、resource、dataset bytes、approvalを引き続き要求する。
- failed scientific metric familyを必ず`publishable=false`にする。
- Discoveryを`valid_for_ranking=false`、`diagnostic_only_unvalidated_full`にする。
- 後からboolean変更だけで科学fullへ昇格できない。

training provenanceとindependent validationが揃った場合だけ、通常の
evidence-bound full/score経路を使う。

## 検証

- Ruff: PASS
- local benchmark tests: `48 passed, 1 skipped`
- full suite: `1283 passed, 2 skipped in 113.97 s`
- custom CPU/CUDA calculator contract: PASS
- custom all-task dry-run: PASS
- custom bounded subset: PASS

## 実行方式

`ama`にはSlurmがないため、`sbatch`、`squeue`等は使用しない。fullは
`tmux`内のdirect parentがGPU 0/1へshardを動的配分する。Discovery 32 shards、
κ 16 shards、MD 17 systems、diatomic 92 element shardsをretry上限1で処理し、
全expected shard成功後だけstrict mergeと最終reportへ進む。

この文書はfull完了を主張しない。長時間runの正確な状態は、identity-bound
run directoryの`manifest.json`と`direct/`を参照する。
