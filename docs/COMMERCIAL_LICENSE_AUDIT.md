# Forge Ultimate — Commercial Licensing, Clean-Room IP & SBOM Audit

> [!IMPORTANT]
> **Scope & Disclaimer:** This document is a technical Software Bill of Materials (SBOM) and IP-provenance audit generated directly from `CMakeLists.txt`, `build/_deps/*` LICENSE headers, `models/NOTICE.md`, `RELEASE_CHECKLIST.md`, and the on-disk Track A dataset manifest (`<dataset_root>/stage3_trackA_clean.json`). It is **engineering due diligence, not formal legal advice** — independent IP counsel should review the checklist items in Section 5 before commercial launch.

---

## 1. Executive Commercial Readiness Verdict

| Audit Dimension | Status | Summary |
|---|---|---|
| **Runtime C++20/Metal/CUDA Core** | **PASS (Clean)** | Zero copyleft (0 GPL / LGPL / AGPL). Zero Python at runtime. Every linked C++ library is MIT, Apache-2.0, Boost-1.0, Zlib, or curl (MIT-like). |
| **ForgeNeDO Cloth Solver (`forge_nedo_cloth_v1.safetensors`)** | **PASS (Clean-Room)** | 101,444-parameter GNN inspired by NeDO (Apache-2.0, `zhojyu/nedo`). Trained 100% unsupervised from scratch on procedural cloth grids via analytical implicit Euler potential (`0` third-party weights, `0` scraped garments, `0` teacher solvers). |
| **Native Pose Model (`models/pose-open.fpm`)** | **PASS (Permissive)** | Trained exclusively on CMU Graphics Lab Mocap (commercial product use allowed; raw data not redistributed) + 100STYLE (CC-BY 4.0). Zero Fab/store animation packs ("AI use: No") ever ingested. |
| **3D Geometry Evaluation & Training Data (Track A)** | **PASS w/ Attribution Note** | On-disk clean Track A catalog verified: **`5,447` assets total (`5,424` CC-BY 4.0 + `23` CC0)**; **`0` NC / ND / proprietary / Fab assets**. See Section 4 for CC-BY model-training legal review guidance. |
| **Windows GPU Acceleration (CUDA / OptiX)** | **ACTION BEFORE LAUNCH** | Standard NVIDIA CUDA EULA redistributable DLLs (`cublas64_*.dll`, `cublasLt64_*.dll`) + NVIDIA OptiX v9.1.0 SDK commercial notification required (or compile with `-DFORGE_OPTIX=OFF` for pure software BVH). |
| **Optional Downloaded Foundation Weights (TripoSG / DINOv2 / DINOv3)** | **ACTION BEFORE LAUNCH** | TripoSG (MIT), DINOv2 (Apache-2.0), DINOv3 (Meta DINOv3 License — commercial allowed w/ end-use & non-reverse-engineering pass-through; counsel review recommended). Zero `RMBG-1.4`, `RMBG-2.0`, `nvdiffrast`, or `FlashVDM/diso` code/weights used. |

---

## 2. Software Bill of Materials (SBOM) — Linked C++20 Dependencies

All versions and licenses below were verified directly against [CMakeLists.txt](../CMakeLists.txt) and the fetched `LICENSE` headers in `build/_deps/*-src/`.

| Dependency | Pinned Ref / Version | License (Verified on Disk) | Linking / Platform | Commercial Obligations |
|---|---|---|---|---|
| **Manifold** (`elalish/manifold`) | `32271a1a` (v3.5.5) | **Apache-2.0** | Static (`forge_core`), macOS + Win | Retain Apache-2.0 license + NOTICE text. |
| **Clipper2** (Manifold builtin) | Bundled w/ Manifold 3.5.5 | **Boost Software License 1.0 (BSL-1.0)** | Static, macOS + Win | Retain BSL-1.0 notice for source redistributions; binary notice not strictly required (include anyway). |
| **Jolt Physics** (`jrouwe/JoltPhysics`) | `a63aa3b8` | **MIT** | Static (`forge_physics`), macOS + Win | Include copyright & MIT notice in app About/Licenses screen. |
| **nlohmann/json** | `v3.11.3` | **MIT** | Header-only, macOS + Win | Include copyright & MIT notice. |
| **cgltf** (`jkuhlmann/cgltf`) | `bbeb5b0b` | **MIT** | Header-only, macOS + Win | Include copyright & MIT notice. |
| **meshoptimizer** (`zeux/meshoptimizer`) | `4affad04` | **MIT** | Static, macOS + Win | Include copyright & MIT notice. |
| **ufbx** (`ufbx/ufbx`) | `26a482ae` | **Dual: MIT / Public Domain (Unlicense)** | Static (`forge_ufbx_reader`), macOS + Win | Select MIT or Unlicense; include notice if MIT. |
| **xatlas** (`jpcy/xatlas`) | `f700c779` | **MIT** | Static (`xatlas_lib`), macOS + Win | Include copyright & MIT notice. |
| **stb** (`nothings/stb`) | `f58f558c` | **Dual: MIT / Public Domain** | Header-only (Windows/Linux non-Apple) | Select Public Domain or MIT. |
| **zlib** (`madler/zlib`) | `v1.3.1` | **zlib License** | Static (Windows fallback) / system (macOS) | Do not misrepresent origin; retain notice in source. |
| **libcurl** (`curl/curl`) | `8.11.1` | **curl License (MIT-style)** | Static w/ Schannel (Win) / system (macOS) | Include curl copyright & permission notice. |
| **Apple Frameworks** (`Metal`, `MPS`, `CoreML`, `Vision`, `AVFoundation`, `CoreGraphics`, `ImageIO`, `WebKit`) | macOS SDK | **Apple macOS System SDK** | Dynamic OS frameworks (macOS only) | Standard macOS application distribution. |
| **Windows Media Foundation / Win32** | Windows SDK `10.0.26100` | **Microsoft Windows OS API** | Dynamic OS libs (Windows only) | Standard Windows application distribution. |
| **NVIDIA CUDA Runtime + cuBLAS** | CUDA 13.x (`nvcc`, `cudart_static`, `cublas`) | **NVIDIA CUDA Toolkit EULA** | Windows CUDA builds (`FORGE_CUDA=ON`) | Ship only EULA-listed redistributables (`cublas64_*.dll`, `cublasLt64_*.dll`); include NVIDIA notice. |
| **NVIDIA OptiX Headers** (`NVIDIA/optix-dev`) | `v9.1.0` | **NVIDIA OptiX SDK License** | Build-time headers only (`FORGE_OPTIX=ON`, Windows CUDA) | Notify NVIDIA before commercial release; pass end-user terms; never commit headers to repo (`-DFORGE_OPTIX=OFF` fallback uses Forge's own software BVH). |

> [!NOTE]
> **Copyleft Audit:** `0` GPL, `0` LGPL, `0` AGPL, `0` SSPL, and `0` Creative Commons Non-Commercial (`CC-BY-NC`) libraries exist anywhere in `CMakeLists.txt`, `src/`, or `include/`.

---

## 3. Neural Models & Algorithmic Clean-Room Provenance

| Model / Module | Location | Params / Size | Upstream Inspiration / Source | Training Data & Licensing Hygiene |
|---|---|---|---|---|
| **ForgeNeDO Cloth Optimizer** (`forge_nedo_cloth_v1.safetensors`) | [models/forge_nedo_cloth_v1.safetensors](../models/forge_nedo_cloth_v1.safetensors), [physics/src/NedoClothSolver.cpp](../physics/src/NedoClothSolver.cpp) | `101,444` params (`409,360` bytes float32) | Algorithmic inspiration: NeDO (`zhoujingyu.com/nedo/`, **Apache-2.0**). Zero code copied; zero pretrained checkpoints loaded. | **100% Unsupervised & Procedural:** Trained from scratch in `37.4 s` (`0.381 GB` VRAM) on 6 procedurally generated parametric panel/cylinder cloth meshes minimizing the analytical implicit Euler incremental potential (inertia + stretch + 2-ring bend + collision barrier). **Zero external 3D assets or teacher solvers used.** |
| **Pose Model (`pose-open.fpm`)** | [models/pose-open.fpm](../models/pose-open.fpm), [models/NOTICE.md](../models/NOTICE.md) | `5.16 MB` | Forge native MLP | Trained solely on **CMU Graphics Lab Mocap** (NSF EIA-0196217; commercial products allowed, raw data not resold) + **100STYLE** (CC-BY 4.0, Mason et al. 2022). Attribution text ready in `models/NOTICE.md`. |
| **Semantic Mesh Segmentation & Auto-Rig** | [rigging/src/SemanticSegment.cpp](../rigging/src/SemanticSegment.cpp), [rigging/src/RigConstraintsTemplates.cpp](../rigging/src/RigConstraintsTemplates.cpp) | Pure deterministic C++20 geometry (0 neural weights) | Original Forge implementation | 100% original geometric algorithms (topological component analysis, midline cloth detection, dorsal tail detection, distal hand lobe digit detection, geodesic heat diffusion). |
| **Engine DQS Shaders & Drivers** | `ForgeDQS_Unity.hlsl`, `ForgeDQS_Unreal.usf`, `ForgeDQSMorphDriver.cs` | Generated C++/HLSL/USF/C# | Kavan et al. (2007) dual quaternion skinning math | Clean-room HLSL/USF/C# implementation. Verified zero errors via Windows SDK `dxc.exe` (`vs_6_0`) and Unity 6000.6.4f1 `DotNetSdk` against `UnityEngine.*.dll`. |
| **Optional On-Demand Generators** (TripoSG, DINOv2, DINOv3, TRELLIS.2 FlexDualGrid) | [RELEASE_CHECKLIST.md](../RELEASE_CHECKLIST.md), `generation/src/FlexDualGrid.cpp` | Downloaded on first use (never committed) | TripoSG (MIT), DINOv2 (Apache-2.0), TRELLIS.2 FlexDualGrid idea (MIT), DINOv3 (Meta DINOv3 License) | **Verified Exclusions:** Zero `RMBG-1.4` (NC), zero `RMBG-2.0` (NC), zero `nvdiffrast` (NVIDIA NC), zero `FlashVDM/diso` (Tencent). |

---

## 4. Training & Benchmark Dataset Provenance (Track A Verification)

Verified directly on disk from `<dataset_root>/stage3_trackA_clean.json`:

- **Total Verified Track A Catalog Assets:** `5,447`
  - **`cc-by` (Creative Commons Attribution 4.0):** `5,424` (`99.58%`)
  - **`cc0` (Public Domain Dedication):** `23` (`0.42%`)
  - **`nc` / `nd` / `proprietary` / `Fab` assets:** **`0` (`0.00%`)**
- **Usage Distinction:**
  1. **Evaluation benchmarks** (Clean 30-char cohort + Messy 30-char stress cohort): assets remain strictly on the development workstation and are **never shipped** in Forge Ultimate.
  2. **Stage-3 Experimental Neural Retopology (`Stage3Kiln`)**: trained on Track A (`cc0` + `by`) meshes and retained as an **experimental opt-in capability**, while conservative deterministic refinement + semantic segmentation + NeDO cloth solver are the production default (using **zero** Objaverse assets in their shipped weights!).
  3. **Commercial Counsel Action for CC-BY Training:** Before shipping any neural weights trained on CC-BY 4.0 meshes (e.g., if `Stage3Kiln` leaves experimental status), have IP counsel confirm whether a generated attribution manifest of the contributing Sketchfab/Objaverse CC-BY creators should be bundled in `THIRD_PARTY_NOTICES.md` or whether production weights should be trained exclusively on CC0 + synthetic/commissioned meshes.

---

## 5. Concrete Pre-Announcement Legal & Packaging Checklist

1. **Bundle Unified `THIRD_PARTY_NOTICES.txt`** inside the macOS `.app` bundle and Windows installer containing the verbatim license notices for: Manifold (Apache-2.0), Clipper2 (BSL-1.0), Jolt (MIT), nlohmann/json (MIT), cgltf (MIT), meshoptimizer (MIT), ufbx (MIT/Unlicense), xatlas (MIT), stb (MIT/PD), zlib, curl, CMU Mocap + 100STYLE (`models/NOTICE.md`), NeDO algorithmic credit (Apache-2.0), and TripoSG / DINOv2 / TRELLIS.2 (MIT/Apache-2.0).
2. **NVIDIA OptiX Notification (Windows RT-Core Builds):** Submit NVIDIA's required commercial product notification under the OptiX v9.1.0 SDK License prior to public launch (or ship with `-DFORGE_OPTIX=OFF`, using Forge's zero-obligation software BVH).
3. **Meta DINOv3 End-Use Counsel Review:** If enabling TRELLIS.2 with DINOv3 weights, have counsel confirm Meta's 2025-08-19 DINOv3 License pass-through terms fit your store EULA.
4. **Ship `ForgeNeDO` Clean-Room Notice:** Include clear documentation that `models/forge_nedo_cloth_v1.safetensors` is an original unsupervised checkpoint trained solely on synthetic procedural geometry.
5. **Independent Legal Sign-Off:** Obtain final review from a licensed software/IP attorney covering jurisdiction-specific AI training rules and store-distribution EULAs.
