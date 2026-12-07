# Forge Ultimate Benchmarks

All published metrics are evaluated on **held-out permissive-license (CC0 / CC-BY) characters** whose original skins and skeletons are stripped prior to running `forge-ultimate`.

## 1. Clean 30-Character vs Unfiltered Messy 30-Character Stress Benchmark

| Metric | Clean 30-Char Humanoid Cohort | Unfiltered Messy 30-Char Stress Cohort |
|---|---:|---:|
| **Completed Without Crash** | `30/30` (`100%`) | `30/30` (`100%`) |
| **7-Gate Surface Integrity (`0` new holes/fragments)** | `30/30` (`100%`) | `30/30` (`100%`) |
| **Full 4-Clip Animation Audit Pass** | `21/30` (`70.0%`) | `18/30` (`60.0%`) |
| **Median Surface Area Drift** | `4.583%` | `8.802%` |
| **Unity & UE5 Humanoid Export** | `30/30` (`100%`) | `16/16` humanoids (`100%`); `0/14` non-humanoids |

> **Honest Limitations Identified by the Messy Stress Cohort:**
> - Lying-flat Z-up humanoids and characters holding very wide horizontal weapons can fool aspect-ratio archetype selection into `quadruped`/`bird`.
> - Unfiltered asset pools include non-characters (weapons, vehicles, severed hands) that should be rejected by a pre-rigging character-confidence gate.
> - Extreme chibi proportions (>35% head-to-height ratio) require proportion-adaptive joint placement.
> - `engine-export` currently validates biped Humanoid/IKRig contracts and does not yet emit a generic non-humanoid creature profile.

## 2. Zero-Python `ForgeNeDO` vs `XPBD` Cloth Simulation (24-Frame Combat Clip, `3,143` Cloth Verts)

| Solver (8 iters, 2 substeps) | Mean Energy Ratio | Max Cloth Stretch p99 | Body Penetrations |
|---|---:|---:|---:|
| DQS Skin Only | — | `1.058×` | `9,675` |
| XPBD Baseline (8 iters) | `0.6166` | `2.244×` | `9,673 → 16` (`99.83%` removed) |
| **ForgeNeDO (8 iters, 101K GNN)** | **`0.5548` (`1.11×` lower)** | **`1.969×`** | **`9,675 → 14` (`99.86%` removed)** |

## 3. Real Engine Import & Shader Verification

- **Unreal Engine `5.8.4` (`UnrealEditor-Cmd.exe` headless Interchange):** Imported `77` live assets from `*_unreal.glb` (`1` `USkeleton` w/ `45` bones, grounded `root`, `18` mapped 3-digit finger bones, `23` `USkeletalMesh`es, `6` live `UMorphTarget` PSD targets on `body`, `3` `UAnimSequence` clips, `23` materials, `4` textures) and `29` live assets from Binary FBX 7500 (`1` merged `USkeletalMesh`, `3` clips).
- **DirectX Shader Model 6.0 (`dxc.exe`, Windows SDK `10.0.26100.0`, `vs_6_0`):** Both `export/unity/ForgeDQS_Unity.hlsl` and `export/unreal/ForgeDQS_Unreal.usf` compile with `0` errors and `0` warnings.
- **Unity `6000.6.4f1` C# Driver:** `export/unity/ForgeDQSMorphDriver.cs` compiles with `0` errors and `0` warnings against Unity 6 `UnityEngine.CoreModule.dll` and `UnityEngine.AnimationModule.dll`. Note: stock Unity 6 requires UPM `com.unity.cloud.gltfast` for raw `.glb` imports, whereas Forge's Binary FBX 7500 imports without plugins (FBX BlendShape export is on the roadmap).
