# Model Weights Provenance & Notices

All weights stored in `models/` are clean-room trained with verifiable, commercially safe provenance.

## 1. `forge_nedo_cloth_v1.safetensors` (`409 KB`, `101,444` params)
- **License:** Apache License 2.0 (original Forge Ultimate weights).
- **Training Method:** 100% unsupervised physics-energy minimization of the analytical implicit Euler incremental potential (inertia + membrane stretch + 2-ring isometric bending + quadratic collider barrier) over procedurally generated parametric panel and cylindrical cloth meshes.
- **Reproducibility:** Fully reproducible from scratch in ~37 seconds on a single GPU (< 0.4 GB VRAM) via `training/nedo/train_nedo_cloth.py`.
- **Attribution:** Algorithmically inspired by NeDO (`zhoujingyu.com/nedo/`, Apache-2.0). Zero external 3D assets, teacher solvers, or pretrained checkpoints were used.

## 2. `pose-open.fpm` (`5.16 MB`)
Trained solely on motion capture whose terms permit commercial product use:
- **CMU Graphics Lab Motion Capture Database** (`mocap.cs.cmu.edu`), created with funding from NSF EIA-0196217. May be used in commercial products; raw mocap data is not redistributed.
- **100STYLE** by Ian Mason, Sebastian Starke, and Taku Komura, *"Real-Time Style Modelling of Human Locomotion via Feature-Wise Transformations and Local Motion Phases"* (2022), `doi:10.1145/3522618`, licensed under **CC-BY 4.0**.

No store-purchased animation packs ("Allows usage with AI: No") or non-commercial (`CC-BY-NC`) assets are ever included or used for training.
