# Forge Ultimate Native MCP Server (`forge-ultimate mcp`)

Forge Ultimate includes a **zero-dependency, native C++20 Model Context Protocol (MCP) server** directly inside the `forge-ultimate` binary — no Python wrapper, no Node.js runtime, and no Blender installation required.

It speaks JSON-RPC 2.0 over `stdio` (supporting both newline-delimited JSON and `Content-Length` framing automatically) and isolates every tool call so engine diagnostics never corrupt the MCP stream.

## Quick Start

List all 13 built-in MCP tool schemas directly from the CLI:

```bash
./build/forge-ultimate mcp --list-tools
```

### Claude Code / Cursor / Codex / Antigravity MCP Config

Add Forge Ultimate to your MCP client config (`~/.claude.json`, `.mcp.json`, `.cursor/mcp.json`, or Antigravity MCP config):

```json
{
  "mcpServers": {
    "forge-ultimate": {
      "command": "/absolute/path/to/forge-ultimate",
      "args": ["mcp"]
    }
  }
}
```

## Available MCP Tools (13)

| Tool | Pipeline Stage | Summary |
| :--- | :--- | :--- |
| `forge_inspect_mesh` | Inspector | Audit `.glb` topology, non-manifold edges, holes, spurs, and optional automatic `--fix` repair |
| `forge_normals_fit` | Normal + Depth Sculpt | Sculpt a mesh layer directly from multi-view `.nrm`/`.dep` or RGB normal PNG & grayscale depth PNG maps (Nano Banana 3 / Blender / Marigold) |
| `forge_segment_mesh` | Semantic Seg | Automatic 7-class `_FORGE_SEMANTIC` segmentation (`Body`, `Cloth`, `Rigid`, `Armor`, `Hair`, `Tail`, `Soft`) |
| `forge_auto_rig_refine` | Auto-Rig + 7-Gate | Adaptive `0/3/4/5`-digit rigging, `Tail1..4`, geodesic heat weights, joint edge loops, auto-rollback & 4-clip animation audit |
| `forge_articulation_refine` | Refinement | Conservative `both` / `topology-only` / `skin-only` joint refinement on rigged meshes with 7-gate rollback |
| `forge_integrity_gate` | 7-Gate Audit | Hard before/after surface & deformation contract check (`0` new holes, `0` fragments) |
| `forge_nedo_cloth` | Neural Cloth | Zero-Python 101K-param `ForgeNeDO` GNN cloth solver (`models/forge_nedo_cloth_v1.safetensors`) or XPBD baseline |
| `forge_animation_audit` | Animation QA | Multi-clip `walk,run,combat,finger_grip` surface area drift & flipped-face audit |
| `forge_engine_export` | UE 5.8 & Unity 6 | Grounded root skeleton, Unity Humanoid map, PSD DQS morph targets, binary FBX 7500 & SM6.0 HLSL/USF shaders |
| `forge_remesh_retopo` | Topology | Headless `tessimate`, `density-remesh`, `stage3-refine`, or `flex-dual-remesh` |
| `forge_voxel_ops` | Voxel Sculpting | Sparse-band `vox-import`, `vox-export`, `vox-sculpt`, and `vox-render` |
| `forge_validate_gltf` | Khronos Spec | Runs official [KhronosGroup/glTF-Validator](https://github.com/KhronosGroup/glTF-Validator) (`gltf_validator -o`) on any `.glb`/`.gltf` |
| `forge_run_cli` | General CLI | Direct argument-array dispatch to any other `forge-ultimate` subcommand (zero shell interpolation) |

## Optional: Khronos `glTF-Validator` Certification

Install the official [KhronosGroup/glTF-Validator](https://github.com/KhronosGroup/glTF-Validator/releases) binary (`gltf_validator`) on your `PATH` (or pass `--gltf-validator /path/to/gltf_validator` to `forge-ultimate mcp`).

Once installed:
- Agents can call **`forge_validate_gltf`** immediately after `forge_auto_rig_refine` or `forge_engine_export` to certify every `.glb` against the official Khronos glTF 2.0 specification (`num_errors == 0`).
- `benchmarks/bench_character_suite.py` automatically detects `gltf_validator` and records `khronos_valid`, `khronos_errors`, and `khronos_warnings` for every benchmark asset.
