# ChatGPT Pro review remediation

## Implemented and re-executed

- Missing Discovery rows are labeled evaluator-imputed, not model predictions.
- Full 38-ID list and 2 FN / 36 TN contribution are recorded.
- `n_present`, `n_finite`, coverage fractions, and complete-case F1 sensitivity
  are emitted.
- Completeness is split into declared integrity, raw ID, analysis eligible, and
  finite metric gates.
- Geo-opt raw/eligible coverage is `not_verifiable`; MACE-MP-0
  `n_structures=249,254` is explicit.
- bounded Discovery classification metrics are suppressed; only
  `subset_4.MAE/RMSE/R2` remain.
- controlled MACE CSV is a hash-linked derived view, not a byte copy.
- base environment, model runtime profile, and run identity hashes are separated.
- lightweight per-run provenance and share-bundle manifest tooling were added.
- task-specific custom MACE energy gates and detailed provenance requirements
  were added.
- fairchem 2.21 official API was inspected; guessed loading is prohibited.
- final dry/subset/OAM runs were repeated from one clean fixed source.
- new full-plan IDs contain an explicit array/afterok/strict-merge DAG and a
  schema-v2 fail-closed gate template.

## Verified external blockers

- No custom checkpoint or training provenance is present.
- No usable HF access for eSEN/eqV2 is configured.
- Exact eSEN/eqV2 checkpoint compatibility with fairchem 2.21 is unknown.
- Scheduler commands/docs/account/partition/QOS/resource/quota rules are unknown.
- Representative full-scale pilots have not been authorized or run.

Therefore custom, eSEN/eqV2 actual inference, and all full MACE jobs remain
blocked. No result is fabricated for them.

## Verification

- targeted tests: `41 passed, 1 skipped`
- full tests: `1276 passed, 2 skipped`
- ruff: pass
- public saved-metric parity: pass
- full submissions: 0
- external publication actions: 0

