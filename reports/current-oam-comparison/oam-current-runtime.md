# OAM current-runtime execution status

The official-artifact comparison remains the primary cross-family comparison.
Actual OAM inference below is recorded separately and is not presented as a
controlled-MACE result.

| model | lifecycle / registry | checkpoint | runtime / contract | shared runner | status |
|---|---|---|---|---|---|
| `equiformer-v3-oam` | active / registered | official public Hugging Face checkpoint, 486,243,861 bytes, SHA-256 `429ccded98163122e7ba588d78e2441653f37f3e091e106c432807fe373c8f98` | official source `a7300c58df683dc99cb48027d5bfd4c887486c48`; Python 3.11.15, Torch 2.7.1+cu126, NumPy 2.2.6, SciPy 1.16.1; CPU and CUDA energy/forces/stress/reuse contract passed | Discovery dry-run produced 4/4 predictions with zero failed records; strict merge and official read-back passed | `current_runtime_dry_run_pass` |
| `esen-30m-oam` | active / registered | declared Hugging Face URL returned HTTP 401; no HF token was configured | current `fairchem-core==2.21.0` resolves with MBD's NumPy 2 core, but removed the `fairchem.core.OCPCalculator` API used by the registered adapter; the declared 1.10 runtime instead pins NumPy below 2 | not run without an accessible checkpoint and verified loader | `current_runtime_blocked` |
| `eqv2-m-omat-salex-mp` | active / registered | declared Hugging Face URL returned HTTP 401; no HF token was configured | same fairchem access/API split as eSEN | not run without an accessible checkpoint and verified loader | `current_runtime_blocked` |
| `equflashv2-45m-oam` | active / registered | not attempted after the required priority models | official artifacts only in this run | not run | `artifact_only` |
| `tece-oam-rra-1.0` | active / registered | not attempted after the required priority models | official artifacts only in this run | not run | `artifact_only` |

## EquiformerV3 evidence

- Checkpoint:
  `/home/k-ishihara/matbench/oam-checkpoints/equiformer-v3-oam/omat24-mptrj-salex_gradient.pt`
- Calculator contract:
  `reports/current-oam-comparison/equiformer-v3-oam-calculator-contract.json`
- Runtime profile:
  `reports/current-oam-comparison/runtime/equiformer-v3/runtime-profile.json`
- Runtime profile hash:
  `b1755da259bfb807013602822c5b1dd563e09dcbfb68fb94843a53ffa6d0947e`
- Repository/source identity:
  `0181b68c19cbc525b73325d4e7db2775531f6f8c` /
  `9b620d1593ffa7633be0cddc8c6b2f92456bc9f86ec3f80a65f3e33966780c64`
- Discovery dry-run:
  `/home/k-ishihara/matbench/mbd-runs/current-equiformer-v3-oam-discovery-dry-run-20260728-v2`
- Discovery artifact SHA-256:
  `474bd066ba290a1fac25344b3c3cf318ed1f4905306ea28ca0d648df5f3e5724`
- Geo-opt artifact SHA-256:
  `579dc44bb141a5716ed20a955642b7901883f65873f8869b15b13043edf005f7`

The upstream archival guard for EquiformerV3 Discovery said that no stable
checkpoint or isolated runtime existed. Both now exist. The runner was therefore
changed to permit EquiformerV3 only with an explicit checkpoint; an implicit run
still fails before inference.

The four-structure dry-run metrics are pipeline diagnostics only. They are bounded,
contain 256,959 intentionally absent canonical IDs, and must not be compared with
full official metrics.
