# Official artifacts under the current evaluator

- Generated: `2026-07-28T14:15:40.684580+00:00`
- Result source: `official_artifact_current_evaluator`
- Protocol source: `model_yaml`
- Saved-metric parity, declared-artifact integrity, raw-ID coverage, analysis-eligible coverage, and finite-metric coverage are reported separately.
- `not_verifiable` is not converted to pass or fail. In particular, a geo-opt analysis CSV can pass checksum/schema/finite validation while raw prediction and eligibility coverage remain unverifiable.

| model | task | metric parity | strict evaluation coverage | strict | notes |
|---|---|---:|---:|---:|---|
| `mace-mp-0` | discovery | pass | fail | fail | missing IDs=38; unexpected IDs=0 |

`mace-mp-0` Discovery coverage: n_present=256925/256963, n_finite=256925; canonical absent=38, present but evaluator-masked=0.
Absent/NaN values are mapped to the unstable class by the official evaluator for classification. These are evaluator-imputed outcomes, not model-generated unstable predictions.
Complete-case sensitivity only: F1=0.6677919407096987 versus official evaluator-imputed F1=0.6677789849449015; this does not replace the official metric.
| `mace-mp-0` | geo_opt | pass | not_verifiable | not_verifiable | declared analysis integrity validated; raw/eligible coverage not verifiable |
| `mace-mp-0` | kappa | pass | pass | pass |  |
| `mace-mp-0` | md | pass | pass | pass |  |
| `mace-mp-0` | diatomics | pass | pass | pass |  |
| `mace-mpa-0` | discovery | pass | fail | fail |  |

`mace-mpa-0` Discovery coverage: n_present=256963/256963, n_finite=256959; canonical absent=0, present but evaluator-masked=4.
Absent/NaN values are mapped to the unstable class by the official evaluator for classification. These are evaluator-imputed outcomes, not model-generated unstable predictions.
Complete-case sensitivity only: F1=0.8355690619011441 versus official evaluator-imputed F1=0.8355690619011441; this does not replace the official metric.
| `mace-mpa-0` | geo_opt | pass | not_verifiable | not_verifiable | declared analysis integrity validated; raw/eligible coverage not verifiable |
| `mace-mpa-0` | kappa | pass | pass | pass |  |
| `mace-mpa-0` | md | pass | pass | pass |  |
| `mace-mpa-0` | diatomics | pass | pass | pass |  |
| `equflashv2-45m-oam` | discovery | pass | fail | fail |  |

`equflashv2-45m-oam` Discovery coverage: n_present=256963/256963, n_finite=256961; canonical absent=0, present but evaluator-masked=2.
Absent/NaN values are mapped to the unstable class by the official evaluator for classification. These are evaluator-imputed outcomes, not model-generated unstable predictions.
Complete-case sensitivity only: F1=0.9101602705484488 versus official evaluator-imputed F1=0.9101602705484488; this does not replace the official metric.
| `equflashv2-45m-oam` | geo_opt | pass | not_verifiable | not_verifiable | declared analysis integrity validated; raw/eligible coverage not verifiable |
| `equflashv2-45m-oam` | kappa | pass | pass | pass |  |
| `equiformer-v3-oam` | discovery | pass | fail | fail |  |

`equiformer-v3-oam` Discovery coverage: n_present=256963/256963, n_finite=256961; canonical absent=0, present but evaluator-masked=2.
Absent/NaN values are mapped to the unstable class by the official evaluator for classification. These are evaluator-imputed outcomes, not model-generated unstable predictions.
Complete-case sensitivity only: F1=0.9123350207919002 versus official evaluator-imputed F1=0.9123350207919002; this does not replace the official metric.
| `equiformer-v3-oam` | geo_opt | pass | not_verifiable | not_verifiable | declared analysis integrity validated; raw/eligible coverage not verifiable |
| `equiformer-v3-oam` | kappa | pass | pass | pass |  |
| `esen-30m-oam` | discovery | pass | fail | fail |  |

`esen-30m-oam` Discovery coverage: n_present=256963/256963, n_finite=256961; canonical absent=0, present but evaluator-masked=2.
Absent/NaN values are mapped to the unstable class by the official evaluator for classification. These are evaluator-imputed outcomes, not model-generated unstable predictions.
Complete-case sensitivity only: F1=0.9024823502618994 versus official evaluator-imputed F1=0.9024823502618994; this does not replace the official metric.
| `esen-30m-oam` | geo_opt | pass | not_verifiable | not_verifiable | declared analysis integrity validated; raw/eligible coverage not verifiable |
| `esen-30m-oam` | kappa | pass | pass | pass |  |
| `esen-30m-oam` | md | pass | pass | pass |  |
| `esen-30m-oam` | diatomics | pass | pass | pass |  |
| `eqv2-m-omat-salex-mp` | discovery | pass | fail | fail |  |

`eqv2-m-omat-salex-mp` Discovery coverage: n_present=256963/256963, n_finite=256961; canonical absent=0, present but evaluator-masked=2.
Absent/NaN values are mapped to the unstable class by the official evaluator for classification. These are evaluator-imputed outcomes, not model-generated unstable predictions.
Complete-case sensitivity only: F1=0.8963625603204953 versus official evaluator-imputed F1=0.8963625603204953; this does not replace the official metric.
| `eqv2-m-omat-salex-mp` | geo_opt | pass | not_verifiable | not_verifiable | declared analysis integrity validated; raw/eligible coverage not verifiable |
| `eqv2-m-omat-salex-mp` | kappa | pass | pass | pass |  |
| `eqv2-m-omat-salex-mp` | md | pass | pass | pass |  |
| `eqv2-m-omat-salex-mp` | diatomics | pass | pass | pass |  |
| `tece-oam-rra-1.0` | discovery | pass | fail | fail |  |

`tece-oam-rra-1.0` Discovery coverage: n_present=256963/256963, n_finite=256961; canonical absent=0, present but evaluator-masked=2.
Absent/NaN values are mapped to the unstable class by the official evaluator for classification. These are evaluator-imputed outcomes, not model-generated unstable predictions.
Complete-case sensitivity only: F1=0.9102568460170173 versus official evaluator-imputed F1=0.9102568460170173; this does not replace the official metric.
| `tece-oam-rra-1.0` | geo_opt | pass | not_verifiable | not_verifiable | declared analysis integrity validated; raw/eligible coverage not verifiable |
| `tece-oam-rra-1.0` | kappa | pass | pass | pass |  |
| `tece-oam-rra-1.0` | md | pass | pass | pass |  |
| `tece-oam-rra-1.0` | diatomics | pass | pass | pass |  |

未公開taskは比較対象から除外し、0値や失敗値には置換していません。
