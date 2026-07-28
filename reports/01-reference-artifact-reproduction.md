# Reference artifact reproduction

- Model: `mace_mp_0`
- Generated: `2026-07-28T03:03:07.942198+00:00`
- Overall status: `fail`
- Evaluation path: official public evaluator functions; model YAML was read-only

## discovery

Status: `fail`

```json
[
  {
    "missing_count": 38,
    "missing_examples": [
      "wbm-1-12452",
      "wbm-1-20292",
      "wbm-1-20783",
      "wbm-1-29393",
      "wbm-1-29401",
      "wbm-1-44507",
      "wbm-1-8502",
      "wbm-2-33685",
      "wbm-3-15335",
      "wbm-3-31144"
    ],
    "path": "artifact.material_ids",
    "reason": "id_set_mismatch",
    "unexpected_count": 0,
    "unexpected_examples": []
  }
]
```

## geo_opt

Status: `pass`

## kappa

Status: `pass`

## md

Status: `pass`

## diatomics

Status: `pass`
