# Energy-reference audit

- Reference-model status: `pass`
- MACE checkpoint E0s are applied inside the model's total-energy output.
- The current Discovery writer then applies MP2020 compatibility and subtracts MBD's fixed MP elemental references.
- No fitted offset, WBM calibration, or manual artifact repair is used.

| model | contract/E0 metadata | selected head | bounded diagnostic |
|---|---|---|---|
| `mace-mp-0` | pass | `None` | observed_not_calibrated |
| `mace-mpa-0` | pass | `None` | observed_not_calibrated |

## Custom checkpoint gate

自作checkpointは未提供のため、energy alignmentは未判定です。`CUSTOM_MODEL_DIR`または`CUSTOM_CHECKPOINT`で実体を指定した後も、学習時energy conventionとmulti-head/multi-dataset alignmentを確認するまでDiscovery full runへ進みません。

| gate | required for | current status |
|---|---|---|
| `PASS_FORCE_STRESS` | kappa, md.force_and_stress_metrics | `blocked_missing_evidence` |
| `PASS_RELATIVE_ENERGY` | diatomics.shape_and_relative_energy_metrics | `blocked_missing_evidence` |
| `PASS_ABSOLUTE_TOTAL_ENERGY` | md.absolute_energy_metrics, diatomics.pbe_absolute_energy_metrics | `blocked_missing_evidence` |
| `PASS_MP_FORMATION_ENERGY` | discovery | `blocked_missing_evidence` |

Discoveryには `PASS_MP_FORMATION_ENERGY` が必須です。MDとdiatomicsはmetric familyごとにforce/stress、relative energy、absolute total energyのgateを分けます。load-only smoke testやWBMラベルへのoffset fitだけではgateを通しません。
