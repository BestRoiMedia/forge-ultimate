<div align="center">

<img src="docs/assets/forge-hero-banner.svg" alt="Forge Ultimate — Zero-Python C++20 / Metal / CUDA 3D Character Engine" width="100%" />

<br />

[![License](https://img.shields.io/badge/License-Apache_2.0-0759f5?style=for-the-badge)](LICENSE)
[![Standard](https://img.shields.io/badge/C%2B%2B-20-1e293b?style=for-the-badge&logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![GPU](https://img.shields.io/badge/GPU-Apple_Metal_%7C_NVIDIA_CUDA-06b6d4?style=for-the-badge)](core/)
[![Runtime](https://img.shields.io/badge/Python_Runtime-ZERO-10b981?style=for-the-badge)](physics/src/NedoClothSolver.cpp)
[![macOS CTest](https://img.shields.io/badge/macOS_CTest-45%2F45_Pass-10b981?style=for-the-badge)](.github/workflows/ci.yml)
[![Windows CTest](https://img.shields.io/badge/Windows_CTest-35%2F35_Pass-10b981?style=for-the-badge)](.github/workflows/ci.yml)
[![Unreal Engine](https://img.shields.io/badge/Unreal_5.8-77_Live_Assets_Verified-f59e0b?style=for-the-badge)](benchmarks/README.md)

<h3>
  <a href="https://bestroi.media/forge-ultimate"><strong>Interactive 3D Showcase &amp; Live Benchmarks ↗</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/ARCHITECTURE.md">Architecture</a>
  &nbsp;·&nbsp;
  <a href="benchmarks/README.md">Benchmarks</a>
  &nbsp;·&nbsp;
  <a href="docs/COMMERCIAL_LICENSE_AUDIT.md">License &amp; SBOM Audit</a>
</h3>

</div>

---

**Forge Ultimate** is a clean-room, **zero-Python C++20 / Apple Metal / NVIDIA CUDA** 3D character authoring compiler built for game pipelines and AI agents. It turns raw or multi-view reconstructed geometry into **engine-ready Unreal Engine 5 & Unity characters** with deterministic **7-gate surface integrity**, **7-class automatic semantic segmentation**, **variable-digit (`0/3/4/5`) rigging**, and a **409 KB clean-room `ForgeNeDO` neural cloth solver**.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Mesh / Sheets"] --> B["generation/<br/>FlexDualGrid · Voxel"]
    B --> C["inspector/<br/>7-Gate Integrity · Auto-Rollback"]
    C --> D["topology/<br/>Conservative Joint Loops · UV · Bake"]
    D --> E["rigging/<br/>7-Class _FORGE_SEMANTIC<br/>0/3/4/5 Digits · Tail1..4 · DQS"]
    E --> F["physics/<br/>Zero-Python ForgeNeDO 101K GNN<br/>Body-BVH · XPBD · Jolt"]
    F --> G["export/<br/>UE 5.8 GLB · Unity FBX 7500<br/>SM6.0 HLSL / USF / C#"]
```

---

## Modular Repository Structure

```text
forge-ultimate/
├── core/        # Native C++20 engine, Metal/CUDA GPU backends, path tracer, FANA anatomy & CLI
├── generation/  # Multi-view reconstruction, FlexDualGrid & sparse-band ForgeVoxel
├── inspector/   # Mesh analysis, non-manifold repair & 7-gate auto-rollback integrity
├── topology/    # Conservative articulation edge loops, UV/baking & opt-in experimental Stage3Kiln
├── rigging/     # 7-class SemanticSegment, variable-digit auto-rig, tails, geodesic heat & DQS/PSD
├── physics/     # Zero-Python C++20 ForgeNeDO 101K cloth solver, XPBD, hair & Jolt physics
├── export/      # Unreal Engine 5.8 & Unity 6 GLB, Binary FBX 7500 (ufbx) & DQS HLSL/USF/C# shaders
├── models/      # Clean-room forge_nedo_cloth_v1.safetensors (409 KB) + pose-open.fpm + NOTICE.md
├── training/    # Reproducible offline training (training/nedo/train_nedo_cloth.py — 37s, 0.38 GB VRAM)
├── benchmarks/  # Clean 30-char, Unfiltered Messy 30-char, NeDO vs XPBD & headless UE 5.8 verifiers
├── tests/       # Dataset-free CTest contract suite (45 macOS / 35 Windows)
├── docs/        # Developer guides, ARCHITECTURE.md & COMMERCIAL_LICENSE_AUDIT.md
├── LICENSE      # Apache License 2.0
└── THIRD_PARTY_NOTICES.md
```

---

## Quick Build (macOS · Windows · Linux)

### macOS (Apple Silicon + Metal)
```bash
git clone https://github.com/BestRoiMedia/forge-ultimate.git
cd forge-ultimate
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -j 6   # 45/45 passed
```

### Windows (MSVC + CUDA)
```powershell
git clone https://github.com/BestRoiMedia/forge-ultimate.git
cd forge-ultimate
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFORGE_OPTIX=OFF
cmake --build build --config Release -j 16
ctest --test-dir build --output-on-failure -C Release -j 8   # 35/35 passed
```

> **Open-Source Default (`FORGE_OPTIX=OFF`):** Default builds compile on Forge's native Apple Metal and CUDA/software BVHs with **zero proprietary NVIDIA OptiX SDK obligations**. Opt in with `-DFORGE_OPTIX=ON` only if you accept NVIDIA's OptiX SDK license terms.

---

## 4-Command End-to-End CLI Workflow

```bash
# 1. Automatic 7-class semantic mesh segmentation (named sub-meshes + fused single-shell meshes)
./build/forge-ultimate segment-mesh character.glb segmented.glb --visualize-colors

# 2. Variable-digit auto-rigging (0/3/4/5 digits/hand, Tail1..4, joint loops, 7-gate integrity, 4-clip audit)
./build/forge-ultimate auto-rig-refine character.glb rigged.glb --digits auto

# 3. Zero-Python C++20 ForgeNeDO neural cloth simulation vs XPBD over a 24-frame combat kick
./build/forge-ultimate nedo-cloth rigged.glb sim_combat.glb \
  --weights models/forge_nedo_cloth_v1.safetensors --clip combat --frames 24 --iters 8

# 4. Export Unreal Engine 5.8 + Unity packages (grounded root, PSD DQS morphs, HLSL/USF/C# + Binary FBX 7500)
./build/forge-ultimate engine-export rigged.glb ./engine_out --target both
./build/forge-ultimate export-mesh ./engine_out/rigged_unity.glb ./engine_out/rigged_unity.fbx --format fbx

# 5. Optional: Validate exported GLB against the official Khronos glTF 2.0 specification
gltf_validator -o ./engine_out/rigged_unity.glb
```

---

## Native MCP Server for AI Agents (`forge-ultimate mcp`)

Forge Ultimate includes a **zero-dependency, native C++20 MCP (`stdio`) server** built straight into the binary — supporting Claude Code, Cursor, Codex, and Antigravity with **13 typed tools** (`forge_inspect_mesh`, `forge_normals_fit`, `forge_segment_mesh`, `forge_auto_rig_refine`, `forge_articulation_refine`, `forge_integrity_gate`, `forge_nedo_cloth`, `forge_animation_audit`, `forge_engine_export`, `forge_remesh_retopo`, `forge_voxel_ops`, `forge_validate_gltf`, and `forge_run_cli`).

```json
{
  "mcpServers": {
    "forge-ultimate": {
      "command": "/path/to/forge-ultimate/build/forge-ultimate",
      "args": ["mcp"]
    }
  }
}
```

Inspect all schemas directly via `./build/forge-ultimate mcp --list-tools` or read [docs/MCP.md](docs/MCP.md).

### Zero-API-Key Nano Banana 3 / Vision-Map Workflow

`reconstruct` reads native transparent PNG alpha cutouts directly, and `normals-fit` natively accepts RGB camera-space normal PNGs (`<view>_normal.png`) and grayscale depth PNGs (`<view>_depth.png`) alongside Forge's binary `.nrm`/`.dep` maps — so you can generate turnarounds, surface normals, depth maps, and layer peels in **Gemini / Nano Banana 3** (using any subscription, zero API key) and drop them straight into Forge Ultimate. See [docs/NANO_BANANA_3_WORKFLOW.md](docs/NANO_BANANA_3_WORKFLOW.md).

---

## Measured Benchmarks (Clean + Unfiltered Messy Stress)

All benchmarks strip original skins and skeletons from held-out permissive-license (CC0 / CC-BY) assets before running `forge-ultimate`. Full methodology and scripts live in [benchmarks/README.md](benchmarks/README.md).

### 1. Clean 30-Character vs Unfiltered Messy 30-Character Stress Cohort

| Metric | Clean 30-Char Cohort | Unfiltered Messy 30-Char Stress |
|---|---:|---:|
| **Completed Without Crash** | `30 / 30` (`100%`) | **`30 / 30` (`100%`)** |
| **7-Gate Surface Integrity (`0` new holes / fragments)** | `30 / 30` (`100%`) | **`30 / 30` (`100%`)** |
| **Full 4-Clip Animation Audit Pass** | `21 / 30` (`70.0%`) | **`18 / 30` (`60.0%`)** |
| **Median Surface Area Drift** | **`4.583%`** | **`8.802%`** |
| **Unity & Unreal Humanoid Export** | `30 / 30` (`100%`) | **`16 / 16` humanoids (`100%`)**; `0 / 14` creatures |

### 2. Zero-Python `ForgeNeDO` (101K GNN) vs `XPBD` Cloth Simulation (24-Frame Combat · `3,143` Cloth Verts)

| Solver (8 iters, 2 substeps) | Mean Energy Ratio | Max Stretch p99 | Body Penetrations |
|---|---:|---:|---:|
| DQS Skin Only | — | `1.058×` (glued) | `9,675` |
| XPBD Baseline (8 iters) | `0.6166` | `2.244×` | `9,673 → 16` (`99.83%` removed) |
| **ForgeNeDO (8 iters · 409 KB GNN)** | **`0.5548` (`1.11×` lower)** | **`1.969×`** | **`9,675 → 14` (`99.86%` removed)** |

### 3. Live Engine & Shader Verification

- **Unreal Engine `5.8.4` (`UnrealEditor-Cmd.exe` Interchange):** Imported **`77` live assets** (`1` `USkeleton` w/ `45` bones, grounded `root`, `18` mapped 3-digit fingers; `23` `USkeletalMesh`es; **`6` live PSD `UMorphTarget`s** on `body`; `3` `UAnimSequence` clips; `23` materials; `4` textures).
- **DirectX SM6.0 (`dxc.exe`, Windows SDK `10.0.26100.0`):** `ForgeDQS_Unity.hlsl` & `ForgeDQS_Unreal.usf` compile to `vs_6_0` DXIL with **`0` errors and `0` warnings**.
- **Unity `6000.6.4f1`:** `ForgeDQSMorphDriver.cs` compiles with **`0` errors** against Unity 6 engine assemblies; Binary FBX 7500 verifies `0.0 mm` round-trip via `ufbx`.

---

## Honest Known Limitations & Active Roadmap

- **Whole-mesh neural retopology** (`Stage3Kiln`) remains opt-in experimental; conservative deterministic refinement is the production default.
- **Unfiltered messy pools** surfaced 4 concrete next items: automatic Z-up orientation detection, a pre-rig character-confidence gate, chibi ratio adaptation, and a generic non-humanoid skeleton export profile for birds/quadrupeds.
- **FBX BlendShapes:** Binary FBX 7500 exports skin clusters and animations cleanly without plugins in stock Unity 6; PSD BlendShape morph targets currently ship in `.glb` (requires `com.unity.cloud.gltfast` in stock Unity 6) and are planned for FBX next.

---

## Commercial Clean-Room Licensing

- **Original code & `ForgeNeDO` weights:** [Apache License 2.0](LICENSE) ([NOTICE](NOTICE)).
- **Dependencies:** `0` GPL / LGPL / AGPL / `CC-BY-NC` code — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/COMMERCIAL_LICENSE_AUDIT.md](docs/COMMERCIAL_LICENSE_AUDIT.md).
- **Models:** [models/NOTICE.md](models/NOTICE.md) · **Contributions (DCO):** [CONTRIBUTING.md](CONTRIBUTING.md) · **Security:** [SECURITY.md](SECURITY.md).
