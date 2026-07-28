# OAM current-runtime execution status

| model | official checkpoint | verified runtime/API | actual runner | status |
|---|---|---|---|---|
| `equiformer-v3-oam` | public checkpoint固定、SHA-256 `429ccded…` | official source `a7300c58…`、CPU/CUDA contract pass | Discovery 4/4、strict merge、`subset_4` diagnostic | `current_runtime_dry_run_pass` |
| `esen-30m-oam` | anonymous accessは401 | fairchem 2.21 APIはprobe済み、checkpoint format互換性未検証 | 未実行 | `current_runtime_blocked` |
| `eqv2-m-omat-salex-mp` | anonymous accessは401 | 同上 | 未実行 | `current_runtime_blocked` |
| `equflashv2-45m-oam` | 未取得 | official artifactのみ | 未実行 | `artifact_only` |
| `tece-oam-rra-1.0` | 未取得 | official artifactのみ | 未実行 | `artifact_only` |

## EquiformerV3 final evidence

- execution commit:
  `dc72b339dc4e34d90b4db373b8d1c2eacdad198b`
- source-state hash:
  `024b5a41f8b36ed549dc41a6a0f6e8c44807fc77bf25caed49a3db4d4d4ec754`
- run:
  `/home/k-ishihara/matbench/mbd-runs/current-equiformer-v3-oam-discovery-dry-run-review-final-20260728-v1`
- checkpoint SHA-256:
  `429ccded98163122e7ba588d78e2441653f37f3e091e106c432807fe373c8f98`
- base environment hash:
  `4fc24af565fdb21262baf15a5548cbfe092b916ed96c7be7ec415695d1443ff1`
- model runtime profile hash:
  `74740bdddcd000a17b9fb69d92e5bdf36efa6c274bff5ea33f50d1d06b0dbcd5`
- Discovery artifact SHA-256:
  `90deb7ea75507349c7ed0ab15b86b4db9aa219ec7e8316b482204f92488a34bc`

4件のMAE/RMSE/R²はdiagnostic onlyで、rankingには使いません。

## fairchem 2.21 API decision

実環境で次を確認しました。

- legacy `fairchem.core.common.relaxation.ase_utils.OCPCalculator`: unavailable
- current `fairchem.core.FAIRChemCalculator`: available
- current `fairchem.core.units.mlip_unit.load_predict_unit`: available

2.21経路は exact checkpoint をofficial loaderが受理した場合だけ許可します。
受理しないlegacy checkpointはofficial 1.10-compatible isolated runtimeを使います。
filenameやmodel名からloaderを推測しません。

Access policy:

- official Hugging Faceのみ
- lawful gated accessのみ
- userが用意する場合もread-only token
- tokenをcommand/log/reportへ書かない

