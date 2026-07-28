# Failures, blockers, and exclusions

blocked/unavailable を0や失敗スコアに置換していません。

## Active blockers

| scope | status | blocker | consequence |
|---|---|---|---|
| MACE-MP-0 full | `BLOCKED` | scheduler docs/commands、account、partition、QOS、time、memory、GPU、array、quota、pilot不明 | DAGのみ生成、submit 0 |
| MACE-MPA-0 full | `BLOCKED` | 同上 | DAGのみ生成、submit 0 |
| custom MACE | `blocked_missing_checkpoint_and_training_provenance` | checkpointとenergy alignment evidenceなし | load/dry/subset/fullなし |
| eSEN-30M-OAM | `current_runtime_blocked` | official HF access 401、exact checkpoint format未取得 | loaderを推測せずartifact比較のみ |
| eqV2-M-OMat-sAlex-MP | `current_runtime_blocked` | 同上 | loaderを推測せずartifact比較のみ |
| EquFlashV2 / TECE rerun | `artifact_only` | actual rerunは今回の優先scope外 | official artifactのみ |

## MACE-MP Discovery 38 IDs

- raw artifact: 256,925 / 256,963 canonical IDs
- canonical absent: 38
- unexpected IDs: 0
- regression finite rows: 256,925
- evaluator-imputed classification contribution: 2 FN / 36 TN
- reason for absence: public artifactからは検証不能
- manual CSV repair: なし

「38件をモデルがunstableと予測した」とは表現しません。公式評価器が
absent/NaNを分類時だけunstable側へ補完した結果です。

## Geo-opt limitation

Geo-opt analysis artifactはdeclared checksum/schema/finite metric validationを
通過しますが、raw prediction IDsとanalysis eligibilityを検証できません。
MACE-MP-0は `n_structures=249,254` であり、canonical completeness passとは
扱いません。

## Preserved diagnostic failures

| attempt | failure | disposition |
|---|---|---|
| unconstrained MACE runtime | driver非互換のTorch CUDA build | cu126 runtimeへ固定 |
| MACE subset v1 | stale MD system `bulkAu` | canonical `bulkAu_1500K_Kapil`へ修正 |
| EquiformerV3 first runtime | SciPy 1.17でexpected API削除 | official-compatible SciPy 1.16.1 |
| EquiformerV3 dry v1 | archival guard | explicit checkpoint + isolated runtimeで再実行 |
| old bounded results | final source-state hashと不一致 | 5件すべて新ID・final sourceから再実行 |

旧runは監査用に保持し、上書き・resumeしていません。

## Explicit exclusions

- historical dependency pinのcurrent runtimeへの注入なし
- WBM labelへのoffset fittingなし
- prediction artifactの手修正なし
- official model YAML writeなし
- guessed scheduler/resource directiveなし
- guessed fairchem loaderなし
- full score extrapolationなし
- push、PR、release、upload、leaderboard writeなし

