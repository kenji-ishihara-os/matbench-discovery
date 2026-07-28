# Main OAM comparison selection

抽出条件は `lifecycle == active` かつ、training_setsにOMat24を含むか、model metadataがOAMを明示することです。比較対象は性能だけでなく、task coverage、artifact有無、calculator登録を併せて5件に固定しました。

| model_key | calculator | artifact tasks | selection reason |
|---|---:|---:|---|
| `equflashv2-45m-oam` | true | 3/5 | 直近世代でDiscovery F1=0.910。MD/diatomicsは未公開のため、公開3 taskだけを比較する。 |
| `equiformer-v3-oam` | true | 3/5 | 必須候補。Discovery F1=0.912でcalculator登録がある。checkpoint URLはrepositoryを指すためactual rerunには明示的な重みが必要。MD/diatomicsは未公開。 |
| `esen-30m-oam` | true | 5/5 | 必須候補。5 taskすべてのartifactを持ち、current-runtime dry-run候補。 |
| `eqv2-m-omat-salex-mp` | true | 5/5 | 必須候補。5 taskすべてのartifactを持ち、同じfairchem系の比較軸になる。 |
| `tece-oam-rra-1.0` | true | 5/5 | 2026-07公開、Discovery F1=0.910、κ_SRME=0.0927で5 taskを完備する。 |

公開artifactに存在しないtaskは0や失敗値で補完せず、比較表では `not_available` として扱います。公式artifactの比較と今回のcurrent-runtime再推論は別表です。
