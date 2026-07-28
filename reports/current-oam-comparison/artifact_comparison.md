# Official artifacts under the current evaluator

- Generated: `2026-07-28T08:16:51.832197+00:00`
- Result source: `official_artifact_current_evaluator`
- Protocol source: `model_yaml`
- Saved-metric parity and artifact completeness are independent gates; strict overall passes only when both pass.

| model | task | metric parity | completeness | strict | notes |
|---|---|---:|---:|---:|---|
| `mace-mp-0` | discovery | pass | fail | fail | missing IDs=38; unexpected IDs=0 |
| `mace-mp-0` | geo_opt | pass | pass | pass |  |
| `mace-mp-0` | kappa | pass | pass | pass |  |
| `mace-mp-0` | md | pass | pass | pass |  |
| `mace-mp-0` | diatomics | pass | pass | pass |  |
| `mace-mpa-0` | discovery | pass | pass | pass |  |
| `mace-mpa-0` | geo_opt | pass | pass | pass |  |
| `mace-mpa-0` | kappa | pass | pass | pass |  |
| `mace-mpa-0` | md | pass | pass | pass |  |
| `mace-mpa-0` | diatomics | pass | pass | pass |  |
| `equflashv2-45m-oam` | discovery | pass | pass | pass |  |
| `equflashv2-45m-oam` | geo_opt | pass | pass | pass |  |
| `equflashv2-45m-oam` | kappa | pass | pass | pass |  |
| `equiformer-v3-oam` | discovery | pass | pass | pass |  |
| `equiformer-v3-oam` | geo_opt | pass | pass | pass |  |
| `equiformer-v3-oam` | kappa | pass | pass | pass |  |
| `esen-30m-oam` | discovery | pass | pass | pass |  |
| `esen-30m-oam` | geo_opt | pass | pass | pass |  |
| `esen-30m-oam` | kappa | pass | pass | pass |  |
| `esen-30m-oam` | md | pass | pass | pass |  |
| `esen-30m-oam` | diatomics | pass | pass | pass |  |
| `eqv2-m-omat-salex-mp` | discovery | pass | pass | pass |  |
| `eqv2-m-omat-salex-mp` | geo_opt | pass | pass | pass |  |
| `eqv2-m-omat-salex-mp` | kappa | pass | pass | pass |  |
| `eqv2-m-omat-salex-mp` | md | pass | pass | pass |  |
| `eqv2-m-omat-salex-mp` | diatomics | pass | pass | pass |  |
| `tece-oam-rra-1.0` | discovery | pass | pass | pass |  |
| `tece-oam-rra-1.0` | geo_opt | pass | pass | pass |  |
| `tece-oam-rra-1.0` | kappa | pass | pass | pass |  |
| `tece-oam-rra-1.0` | md | pass | pass | pass |  |
| `tece-oam-rra-1.0` | diatomics | pass | pass | pass |  |

未公開taskは比較対象から除外し、0値や失敗値には置換していません。
