# Third-Party Notices & Software Bill of Materials (SBOM)

Forge Ultimate original source code is licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).
This file lists every third-party library, algorithmic credit, model weight notice, and optional runtime component used by Forge Ultimate.

---

## 1. Linked C/C++ Dependencies (Zero Copyleft)

| Component | Source / Pinned Ref | License | Usage |
|---|---|---|---|
| **Manifold** | `elalish/manifold` (`32271a1a`, v3.5.5) | Apache License 2.0 | Watertight CSG & manifold geometry kernel |
| **Clipper2** | Bundled with Manifold 3.5.5 | Boost Software License 1.0 (BSL-1.0) | 2D polygon clipping for cross-sections |
| **Jolt Physics** | `jrouwe/JoltPhysics` (`a63aa3b8`) | MIT License | Rigid-body, fracture & ragdoll simulation |
| **nlohmann/json** | `nlohmann/json` (`v3.11.3`) | MIT License | JSON serialization & CLI contracts |
| **cgltf** | `jkuhlmann/cgltf` (`bbeb5b0b`) | MIT License | glTF 2.0 / GLB parsing |
| **meshoptimizer** | `zeux/meshoptimizer` (`4affad04`) | MIT License | Mesh indexing, simplification & cache optimization |
| **ufbx** | `ufbx/ufbx` (`26a482ae`) | Dual MIT / Unlicense (Public Domain) | Binary FBX 7500 round-trip parsing & verification |
| **xatlas** | `jpcy/xatlas` (`f700c779`) | MIT License | Automatic UV chart generation & packing |
| **stb** | `nothings/stb` (`f58f558c`) | Dual MIT / Public Domain | Image decode on non-Apple platforms |
| **zlib** | `madler/zlib` (`v1.3.1`) | zlib License | Deflate compression / PNG & FBX codecs |
| **libcurl** | `curl/curl` (`8.11.1`) | curl License (MIT-style) | Optional provider/model HTTP fetch |

### Abbreviated License Notices

- **Manifold** — Copyright The Manifold Authors. Licensed under the Apache License, Version 2.0.
- **Clipper2** — Copyright Angus Johnson. Distributed under the Boost Software License, Version 1.0.
- **Jolt Physics** — Copyright 2021 Jorrit Rouwe. Licensed under the MIT License.
- **nlohmann/json** — Copyright 2013-2022 Niels Lohmann. Licensed under the MIT License.
- **cgltf** — Copyright 2018-2021 Johannes Kuhlmann. Licensed under the MIT License.
- **meshoptimizer** — Copyright 2016-2024 Arseny Kapoulkine. Licensed under the MIT License.
- **ufbx** — Copyright 2020 Samuli Raivio. Licensed under the MIT License / Unlicense.
- **xatlas** — Copyright 2018-2020 Jonathan Young. Licensed under the MIT License.
- **stb** — Public Domain / MIT License (Sean Barrett and contributors).
- **zlib** — Copyright 1995-2024 Jean-loup Gailly and Mark Adler. zlib License.
- **libcurl** — Copyright Daniel Stenberg and contributors. curl License.

---

## 2. Included Open Model Weights & Algorithmic Attributions

- **ForgeNeDO Cloth Optimizer (`models/forge_nedo_cloth_v1.safetensors`)**:
  - Original clean-room 101,444-parameter GNN trained 100% unsupervised from scratch on procedural parametric cloth meshes via analytical implicit Euler incremental potential (`training/nedo/train_nedo_cloth.py`).
  - Algorithmically inspired by **NeDO** (*Neural Deformable Optimizer*, `zhojyu/nedo`, Apache License 2.0). Zero upstream code or pretrained weights were copied or redistributed.
- **Open Pose Model (`models/pose-open.fpm`)**:
  - Trained exclusively on:
    - **CMU Graphics Lab Motion Capture Database** (`mocap.cs.cmu.edu`, NSF EIA-0196217 — commercial product use permitted; raw mocap data is not redistributed).
    - **100STYLE** (Ian Mason, Sebastian Starke, Taku Komura, *"Real-Time Style Modelling of Human Locomotion via Feature-Wise Transformations and Local Motion Phases"*, 2022, `doi:10.1145/3522618`, **CC-BY 4.0**).
  - See [models/NOTICE.md](models/NOTICE.md) for full details.
- **Dual Quaternion Skinning (DQS) Shaders (`export/unity/ForgeDQS_Unity.hlsl`, `export/unreal/ForgeDQS_Unreal.usf`)**:
  - Clean-room implementation based on Kavan et al. (2007), *"Skinning with Dual Quaternions"*.
- **Flexible Dual Grid Concept (`generation/src/FlexDualGrid.cpp`)**:
  - Clean-room C++20 implementation inspired by the flexible dual grid formulation from Microsoft TRELLIS.2 (MIT License). Zero `nvdiffrast` or `RMBG-2.0` code or weights are used.

---

## 3. Optional / Opt-In Components (Not Bundled by Default)

- **NVIDIA CUDA Runtime & cuBLAS** (Windows/Linux GPU builds when `FORGE_CUDA=ON`): Subject to the NVIDIA CUDA Toolkit EULA.
- **NVIDIA OptiX Headers (`FORGE_OPTIX=OFF` by default in open-source builds)**: Opt-in only (`-DFORGE_OPTIX=ON`). Headers are fetched at build time from `NVIDIA/optix-dev` (`v9.1.0`) under the NVIDIA OptiX SDK License and are never committed to this repository. Commercial distributors enabling `FORGE_OPTIX=ON` must satisfy NVIDIA's OptiX commercial notification and pass-through terms.
- **Optional On-Demand Generative Backends** (downloaded at runtime only when explicitly invoked by the user, never committed):
  - **TripoSG** (VAST-AI-Research) — MIT License. (Zero `RMBG-1.4` or `FlashVDM/diso` code/weights used.)
  - **DINOv2** (Meta) — Apache License 2.0.
  - **DINOv3** (Meta) — Meta DINOv3 License (commercial use & redistribution allowed subject to Meta's pass-through terms; users must review and accept Meta's license before downloading).
