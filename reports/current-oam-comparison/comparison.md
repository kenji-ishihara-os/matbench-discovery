# Current MACE/OAM comparison

## Result-source separation

比較対象は混ぜません。

- `official_artifact_current_evaluator`: 公式公開artifactを現行評価器で再計算。
- `current_runtime_rerun`: 今回の新規checkpoint inference。すべてbounded。
- `controlled_mace`: 同一protocol hashの MACE 2モデルだけを一次表から派生。

cross-task aggregate は定義しません。

## Official Discovery artifacts

| model | F1 | MAE | RMSE | R² | n_present | n_finite |
|---|---:|---:|---:|---:|---:|---:|
| MACE-MP-0 | 0.668 | 0.055 | 0.099 | 0.698 | 256,925 | 256,925 |
| MACE-MPA-0 | 0.836 | 0.028 | 0.073 | 0.837 | 256,963 | 256,959 |
| EquFlashV2-45M-OAM | 0.910 | 0.018 | 0.066 | 0.866 | 256,963 | 256,961 |
| EquiformerV3-OAM | 0.912 | 0.017 | 0.067 | 0.862 | 256,963 | 256,961 |
| eSEN-30M-OAM | 0.902 | 0.018 | 0.067 | 0.860 | 256,963 | 256,961 |
| eqV2-M-OMat-sAlex-MP | 0.896 | 0.020 | 0.071 | 0.842 | 256,963 | 256,961 |
| TECE-OAM-RRA-1.0 | 0.910 | 0.017 | 0.066 | 0.865 | 256,963 | 256,961 |

saved metrics は全taskで absolute tolerance `1e-12` 以内に再現しました。
ただし metric parity と coverage は別gateです。

公式評価器は absent/NaN を分類時にunstableへ補完します。これは
evaluator-imputed outcome であり、model-generated predictionではありません。
回帰指標は `n_finite` 行だけを使用します。

MACE-MP-0 は38 canonical IDがraw artifactに存在せず、2 FN/36 TNが評価器補完で
生じます。complete-case F1=`0.6677919407`、公式F1=`0.6677789849` です。
他モデルの `missing_preds` はraw ID absentではなく、present rowが評価器で
maskedされたものです。

## Geo-opt coverage

| model group | declared analysis integrity | raw ID coverage | eligible coverage | n_structures |
|---|---|---|---|---:|
| MACE-MP-0 | pass | not verifiable | not verifiable | 249,254 |
| MACE-MPA-0 | pass | not verifiable | not verifiable | 256,963 |
| selected OAM | pass | not verifiable | not verifiable | 256,963 |

公開analysis CSVのschema/checksum/finite metric validationを、
canonical raw-prediction completenessとは呼びません。

## Bounded current-runtime results

| metric | MACE-MP-0 | MACE-MPA-0 | EquiformerV3-OAM |
|---|---:|---:|---:|
| Discovery subset_4 MAE | 0.129 | 0.147 | 0.139 |
| Discovery subset_4 RMSE | 0.227 | 0.259 | 0.245 |
| Discovery subset_4 R² | 0.394 | 0.212 | 0.294 |
| valid for ranking | false | false | false |

MACE subset の追加diagnostic:

| metric | MACE-MP-0 | MACE-MPA-0 |
|---|---:|---:|
| MD RDF error (1 system/200 steps) | 9.8357 | 9.9872 |
| MD ADF error | 1.1765 | 1.3924 |
| MD VDOS error | 2.4307 | 3.5287 |
| MD pressure MAE | 0.7527 | 1.5394 |
| diatomic PBE energy MAE (3 elements) | 1.903 | 1.704 |
| diatomic PBE force MAE (3 elements) | 2.942 | 2.341 |

canonical classification counts/Precision/Recall/F1 はbounded tableから除外済みです。
4件のみのdiagnosticをfull official tableと比較してrankingしてはいけません。

## Controlled MACE derivation

MACE 2モデルのprotocol hashはともに
`36c1a66970c2deb8a76b0a2147da83940b996266732c7f4d3f9e25d7c336033f`。

- source CSV SHA-256:
  `6864d9bbbd8db53f6793dbe0f9656972946b3bf5ca80e36c8ab254f80eefd18b`
- derived controlled CSV SHA-256:
  `60a870ad71d70d63c370c2935dca798b9d556fdd1938d4a62200a3de3c31c966`

controlled CSVはbyte copyではなく、MACE rowだけをfilterし、
`comparison_scope` と `derived_from_sha256` を付けた派生viewです。

## Interpretation

- 公式full Discovery artifactでは選定OAM 5モデルがMACE-MP-0を大きく上回り、
  MACE-MPA-0よりも高いF1を示す。
- 公式artifact比較はmodelごとにhistorical runtime/protocolが異なるため、
  controlled current-runtime comparisonではない。
- 今回のactual inferenceが証明するのはcurrent runtime compatibilityと
  end-to-end pipeline correctnessまでで、full rankingではない。

