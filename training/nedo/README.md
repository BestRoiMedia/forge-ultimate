# Training ForgeNeDO (`forge_nedo_cloth_v1.safetensors`)

`train_nedo_cloth.py` reproduces the shipped `101,444`-parameter (`409 KB`) neural cloth optimizer completely from scratch using **only** procedurally generated cloth panels and cylinders — no external 3D assets, no teacher solver, and under `0.5 GB` of GPU VRAM.

## Quickstart

```bash
pip install torch safetensors
python training/nedo/train_nedo_cloth.py \
  --out models/forge_nedo_cloth_v1.safetensors \
  --report nedo_train_report.json
```

## Reference Convergence (Held-Out Procedural Garments)

| Solver | Mean Energy Ratio | Max Stretch p99 |
|---|---:|---:|
| Jacobi-Newton (8 iters) | `0.5032` | `1.761` |
| Jacobi-Newton (32 iters) | `0.3288` | `1.507` |
| **ForgeNeDO (8 iters)** | **`0.2961`** | **`1.408`** |
| **ForgeNeDO (16 iters)** | **`0.2459`** | **`1.278`** |
