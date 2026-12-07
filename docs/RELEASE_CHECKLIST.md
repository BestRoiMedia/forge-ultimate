# Release checklist (before Forge is sold or open-sourced)

Forge ships as one self-contained app: users install nothing else. Everything bundled or downloaded by Forge must allow
redistribution and sale. This list is what must be done, by a person, before a public or commercial release. Re-read
each licence's current text at release time; the notes below are a summary from 2026-11-30, not legal advice.

## Third-party pieces that carry obligations

| Piece | Where | Licence | What to do at release |
|---|---|---|---|
| NVIDIA OptiX (RT-core ray tracing in the CUDA path tracer) | headers fetched at build time (`FORGE_OPTIX`, NVIDIA/optix-dev v9.1.0); runtime is inside the NVIDIA driver | NVIDIA OptiX SDK licence | Notify NVIDIA of the commercial product before release, as the SDK licence asks; pass NVIDIA's end-user terms on in Forge's licence notices. Never commit the OptiX headers to Forge's repository (they may not be relicensed as open source); an open-source Forge builds with `-DFORGE_OPTIX=OFF` or fetches them itself, and the software BVH is used then. |
| cuBLAS / CUDA runtime | `cublas64_*.dll`, `cublasLt64_*.dll` shipped beside forge-ultimate.exe; CUDA runtime linked statically | NVIDIA CUDA EULA (redistributable runtime files) | Ship only the files the EULA lists as redistributable; include NVIDIA's notice. |
| TripoSG weights and code | weights downloaded by Forge on first use | MIT (VAST-AI-Research) | Include the MIT notice. Do not ship RMBG-1.4 (non-commercial) or the Tencent-licensed FlashVDM/diso code: Forge uses neither. |
| DINOv2 ViT-L/14 weights (TripoSG's image encoder) | with TripoSG's weights | Apache-2.0 | Include the Apache-2.0 notice. |
| DINOv3 ViT-L/16 weights (for Forge's own TRELLIS.2) | gated on Hugging Face; Forge would download them | DINOv3 License (Meta, 2025-08-19): royalty-free, commercial use and redistribution allowed | Ship a copy of the DINOv3 License with them, and distribute them only under its terms; users may not be encouraged to reverse-engineer the weights; trade-control and prohibited-use terms (military, weapons development) pass to users. Have a lawyer confirm the end-use clause is fine for a game-asset tool. Not an OSI licence: an open-source Forge downloads the weights instead of including them in the repository. |
| TRELLIS.2 code ideas (flexible dual grid) | ported into `src/blender/FlexDualGrid.cpp` | MIT (Microsoft) | Keep the MIT notice. Do not use RMBG-2.0 or nvdiffrast (non-commercial). |
| Purchased animation packs | never in the repository | Fab Standard Licence, "AI use: No" | Never bundled, never used for training. |

## Before every release
- Every model's weights: licence checked and listed above; Forge's licence screen shows all notices.
- `FORGE_AI_NO_F16_CACHE`: the fp16 weight copies Forge writes (`*.forge-f16`) are derived weights; they follow the
  source weights' licence and are never shipped separately.
- Mitch accepts store terms and sends the release himself.
