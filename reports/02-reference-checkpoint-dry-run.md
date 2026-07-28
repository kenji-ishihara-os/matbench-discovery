# Reference checkpoint dry-run

Attempt date: 2026-07-28 (Asia/Tokyo)

## Fixed identities

- Matbench Discovery commit:
  `21d9b1616442c3f97b30b6b1225d2c3742199112`
- Profile model: `mace_mp_0` (`mace-mp-0`)
- Logical run identity: `reference-mace-mp-0-local-checkpoint`
- Checkpoint source: the public `checkpoint_url` in the fixed MACE-MP-0 YAML
- Checkpoint size: 44,422,970 bytes
- Checkpoint SHA-256:
  `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845`
- Device/dtype: CUDA / float64

The checkpoint and benchmark configuration are outside the Git checkout at
`/home/k-ishihara/matbench/reference-mace-mp-0`. The checkpoint was not added to Git.

## Results

| Gate | Result | Evidence |
|---|---|---|
| wrapper `validate` | pass | config, checkpoint, hash, task bounds, and profile accepted |
| `--print-commands dry-run` | pass | all four shared runners and required merges emitted |
| checkpoint forwarding | pass | every inference command contains the same absolute `--checkpoint` path |
| YAML-write safety | pass | no generated command contains `--write-yaml` |
| Slurm generation | pass | eight scripts generated; none submitted |
| bounded execution | blocked | first discovery process returned 1 before calculator construction |
| kappa/MD/diatomics execution | not run | fail-fast stopped after discovery import failure |

Run directory:

```text
/home/k-ishihara/matbench/mbd-runs/reference-mace-mp-0-dry-run-20260728
```

The run manifest has status `failed`, preserves the command, timestamps, return code,
checkpoint identity, repository state, datasets, and log paths. No prediction
artifact was created.

## Exact blocker

The current runner script environment has:

```text
matbench-discovery=1.3.1
pymatviz=0.18.0
pymatgen=2026.5.4
numpy=2.4.6
ase=3.29.0
```

The MACE-MP-0 model profile overlays:

```text
mace-torch>=0.3.16
cuequivariance
cuequivariance-torch
cuequivariance-ops-torch-cu12
torch==2.0.1
ase==3.22.1
pymatgen==2023.7.14
numpy==1.25.0
```

With that overlay, `pymatviz.typing` attempts to import
`pymatgen.io.ase.MSONAtoms`, which does not exist in pymatgen 2023.7.14:

```text
ImportError: cannot import name 'MSONAtoms' from 'pymatgen.io.ase'
```

An independent import probe reproduced the same failure with MACE-Torch 0.3.16,
Torch 2.0.1, ASE 3.22.1, and pymatgen 2023.7.14. Asking `uv` to resolve the current
editable project and the profile together fails explicitly because Matbench
Discovery 1.3.1 requires `pymatgen>=2026.5.4`.

This is a dependency-profile incompatibility, not a checkpoint, GPU, runner
forwarding, or calculation failure. The exception occurs while importing
`models/run_discovery.py`, before `load_calculator()` and before MACE inference.

## Safety decision

The official MACE-MP-0 profile was not modified speculatively. Replacing its
historical pymatgen pin would change declared runtime provenance and needs an
explicitly reviewed upstream-compatible profile. No full benchmark, scheduler
submission, upload, model YAML write, or fallback calculation was attempted.

After an approved profile fix, retry the recorded run without overwriting it:

```bash
cd /home/k-ishihara/matbench/matbench-discovery
export PATH=/home/k-ishihara/matbench/.uv-bin:$PATH
export UV_CACHE_DIR=/home/k-ishihara/matbench/.uv-cache
uv run --with-editable . python -m scripts.local_mace_benchmark.benchmark \
  --model-dir /home/k-ishihara/matbench/reference-mace-mp-0 \
  --run-dir /home/k-ishihara/matbench/mbd-runs/reference-mace-mp-0-dry-run-20260728 \
  --resume \
  dry-run
```
