# Forge Ultimate Architecture

Forge Ultimate is organized into seven clean C++20 domain modules compiled into `forge_engine` and exposed through the single zero-Python `forge-ultimate` executable.

```text
Input Image / Raw Mesh
        │
        ▼
  generation/   ──▶ Multi-view reconstruction, FlexDualGrid, ForgeVoxel
        │
        ▼
   inspector/   ──▶ Non-manifold repair, 7-gate surface integrity, auto-rollback
        │
        ▼
    topology/   ──▶ Conservative articulation loops, Tessimate, UV & map baking
        │           (Stage3Kiln neural retopo kept opt-in experimental)
        ▼
     rigging/   ──▶ 7-class SemanticSegment (_FORGE_SEMANTIC), 0/3/4/5-digit detection,
        │           auto Tail1..Tail4 chains, geodesic heat skinning, DQS + PSD morphs
        ▼
     physics/   ──▶ Zero-Python C++20 ForgeNeDO 101K GNN cloth solver (reads _FORGE_SEMANTIC == 1),
        │           XPBD baseline, body-BVH penetration truncation, Jolt rigid/ragdoll
        ▼
      export/   ──▶ Unity & UE5 GLB + Binary FBX 7500 (ufbx-verified) + HLSL/USF/C# DQS shaders
```

`core/` provides shared mesh/GLB/BVH containers, parallel execution (`forge::parallelFor`), native GPU backends (Metal on macOS, CUDA on Windows/Linux, opt-in OptiX), path-traced rendering, and the unified CLI (`core/src/cli/`).
