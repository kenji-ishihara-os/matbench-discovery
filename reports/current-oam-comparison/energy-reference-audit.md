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
