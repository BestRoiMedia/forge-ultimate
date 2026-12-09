# Nano Banana 3 → Forge Ultimate Workflow (Zero API Key)

Use your existing **Gemini / Nano Banana 3** subscription (or any vision model that outputs transparent PNG cutouts, RGB camera-space normal PNGs, and grayscale depth PNGs) to drive Forge Ultimate's native C++20 3D pipeline — **zero API key and zero Python conversion scripts required**.

---

## Why This Works Cleanly

- **Native Alpha Cutouts (`reconstruct`):** `SheetReconstruct` detects PNG alpha channels (`alpha > 64`) automatically and bypasses heuristic background matting.
- **Direct RGB Normal + Grayscale Depth PNG Loading (`normals-fit`):** `NormalsFit` natively decodes standard `<view>_normal.png` (OpenGL camera-space RGB `[0..255] → [-1..+1]`, transparent alpha = ignored background) and `<view>_depth.png` (bright = near, dark = far; bilinearly resampled if dimensions differ slightly).
- **Zero-Shot Layer Peeling:** Nano Banana 3 can peel loose cloaks, belts, or weapons off the base body and fill in the occluded silhouette behind them — giving Forge clean separate layers before `segment-mesh` and `ForgeNeDO` cloth physics run.

---

## Step 1 — Generate Reference Sheets & Perception Maps in Gemini (Nano Banana 3)

Run these prompts in the **same Gemini chat** so character proportions and costume details stay locked across every view and map:

### 1A. Transparent Orthographic Turnaround Sheet
> Generate a clean 1×3 horizontal orthographic character turnaround sheet of **[YOUR CHARACTER DESCRIPTION]** standing in a relaxed A-pose (front view, left side profile, back view). Neutral flat clay/albedo studio lighting, identical head-to-foot height across all three views, zero perspective foreshortening, no ground shadows, pure transparent PNG background.

Save as `turnaround.png` (and save individual crops if preferred: `front.png`, `side_left.png`, `back.png`).

### 1B. Camera-Space 3D Surface Normal Map PNGs
For each view (`front`, `side_left`, `back`, `three_quarter`):
> Generate a pixel-aligned **camera-space 3D surface normal map** for this exact view using standard OpenGL normal encoding: +X right in Red, +Y up in Green, +Z facing camera in Blue (`RGB 128,128,255` = flat facing camera). Keep exact silhouette alignment with the reference image and preserve a pure transparent PNG background outside the character.

Save as:
- `maps/front_normal.png`
- `maps/side_left_normal.png`
- `maps/back_normal.png`

*(If a tool exports DirectX Y-down green channels, simply pass `--flip-normal-y` to `forge-ultimate normals-fit`.)*

### 1C. Metric Depth Map PNGs (Optional Fine Relief Guidance)
For each matching view:
> Generate a pixel-aligned **smooth monocular depth map** for this exact view: bright white = closest to the camera, darker gray = farther from the camera, smooth anti-banded gradients across folds and armor plates, pure transparent PNG background outside the character.

Save as:
- `maps/front_depth.png`
- `maps/side_left_depth.png`
- `maps/back_depth.png`

*(If a depth map uses dark = near instead of bright = near, pass `--depth-dark-near` to `forge-ultimate normals-fit`.)*

### 1D. Optional: Garment / Rigid Layer Peel (Complex Outfits)
> Using the exact same silhouette and camera alignment, split this character into separate transparent PNG layers: (1) underlying body and base suit with occluded areas filled in cleanly behind the cloak/gear, and (2) isolated loose cloak / skirt garment layer only.

---

## Step 2 — Run Forge Ultimate (Native C++20)

### Directory Layout
```text
char_job/
├── turnaround.png           # Native transparent PNG turnaround from Nano Banana 3
├── views.json               # Calibrated view crop / origin_px / pixels_per_meter / yaw_deg
└── maps/
    ├── front_normal.png     # RGB camera-space normal map (PNG, WebP, JPG, or .nrm)
    ├── front_depth.png      # Grayscale depth map (optional; bright = near by default)
    ├── side_left_normal.png
    ├── side_left_depth.png
    └── back_normal.png
```

### Supported Map Filenames (`--normals DIR`)
For every view `"name"` in `views.json`, `normals-fit` automatically resolves in priority order:
- **Normals:** `<name>.nrm` → `<name>_normal.png` → `<name>_normals.png` → `<name>.png` → `<name>_normal.webp` → `<name>_normal.jpg`
- **Depth (optional):** `<name>.dep` → `<name>_depth.png` → `<name>_dep.png` → `<name>_depth.webp` → `<name>_depth.jpg`

### End-to-End Commands
```bash
# 1. Visual-hull base reconstruction from transparent turnaround PNG
forge-ultimate reconstruct char_job/turnaround.png --height 1.78 --res 184 --out char_job/base

# 2. Multi-view normal + depth sculpting directly from Nano Banana 3 PNG maps
forge-ultimate normals-fit char_job/base/model.glb char_job/sculpted.glb \
  --mesh model --views char_job/views.json --normals char_job/maps \
  --iterations 120 --strength 1.0 --depth-weight 1.0

# 3. 7-class semantic segmentation + variable-digit auto-rigging + 7-gate refinement
forge-ultimate segment-mesh char_job/sculpted.glb char_job/segmented.glb --visualize-colors
forge-ultimate auto-rig-refine char_job/sculpted.glb char_job/rigged.glb --digits auto

# 4. Zero-Python ForgeNeDO cloth physics + Unreal 5.8 / Unity 6 export + Khronos validation
forge-ultimate nedo-cloth char_job/rigged.glb char_job/sim.glb --clip combat --frames 24
forge-ultimate engine-export char_job/rigged.glb char_job/engine_out --target both
gltf_validator -o char_job/engine_out/rigged_unity.glb
```

### Driving via MCP (`forge-ultimate mcp`)
AI coding agents can invoke **`forge_normals_fit`** directly over MCP stdio pointing at `normals_dir` containing Nano Banana 3 PNG maps (with optional `flip_normal_y` and `depth_dark_near` booleans).
