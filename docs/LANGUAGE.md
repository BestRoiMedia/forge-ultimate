# Forge language 0.7

Reference-driven outdoor scenes use the separate [Forge land v1 grammar](land/LANGUAGE.md). A land recipe names landforms, routes, vegetation, structures, cameras, image pins and material swatches. Use the native `forge land` commands to check the composition, inspect a point in the reference, capture a walk or export a GLB.

Forge is a compact declarative 3D/4D authoring language built strictly for AI agents in C++20 and Apple Metal. It compiles `.forge` files into a cached recipe DAG backed by Manifold solid CSG, **Inverse Character Reconstruction (`concept` landmark/uncertainty analysis + multi-view visual-hull consistency + `nvdiffrec`-inspired silhouette/contour shape fitting + intrinsic shadow/specular delighting)**, **Topology-Locked 4D Living Entities (`bio_entity` + `anatomy` $C^2$ Wendland facial/10-digit hand sculpting + protected regions + seamed garments + groomed hair clumps)**, continuous mathematical field displacement (`reaction_diffusion`, `strata_erosion`, `fluted`, `tsuka_wrap`, `cellular_cracks`), Jolt Physics (rigid bodies, `CharacterVirtual`, and XPBD soft-body cloth), `meshoptimizer` LODs, `xatlas` UV unwrapping + MikkTSpace tangents, Metal hardware-raytraced PBR baking/preview, **heterogeneous ray-marched participating media**, an **inverse radiometric lighting solver**, **Automatic Visual Review (`inspect review` macro close-ups + deformation strips + actionable failure revisions)**, and a **4-panel Machine Perception Tensor**.

## File, materials and statements

One `asset NAME { ... }` per UTF-8 `.forge` file. Names begin with a letter or underscore and continue with letters, digits or underscores. Newlines or `;` separate statements. `#` and `//` start comments. Nested call expressions such as `ground(box([1m, 2m, 1m]))` are supported directly.

```text
asset armored_warlord {
    role "character"
    use_style "iron_armory"

    material folded_tamahagane {
        substrate "forged_steel"
        pattern "damascus"
        scale 18.0
        bump 0.025
        seam_wear 0.38
        cavity_patina 0.28
        roughness 0.22
        metallic 0.96
    }

    rigged  = auto_rig("statue.glb", archetype: "humanoid", hands: "articulated", height: 180cm)
    morphed = facial_morphs(rigged, preset: "arkit", active: "jawOpen", weight: 0.8)
    gripped = grip(morphed, hand: "right", target: katana, style: "power")
    walking = gait(gripped, style: "walk", duration: 1.2s, time: 0.3s)
    warlord = secondary_motion(walking, part: cape, attach_bone: "Spine1", segments: 5, wind: [0.3, 0, 1.2])

    require rig_integrity(rigged) <= 0
    require morph_integrity(morphed) <= 0
    require grip_quality(gripped) <= 2mm
    require motion_quality(warlord) <= 5mm
    require pbr_valid() <= 0
    show warlord, katana
    inspect pbr sockets
}
```

## Values, units, axes and standard library (`human.*`, `joinery.*`, `profiles.*`)

- Length: `m`, `cm`, `mm`; volume tolerances: `m3`, `cm3`, `mm3`; angles: `deg`, `rad`; time: `s`, `ms`.
- World convention: right-handed, +Y up, forward -Z.
- **`human.*`**: `height` (`1.75m`), `eye_height` (`1.63m`), `shoulder_width` (`0.46m`), `hip_width` (`0.36m`), `arm_reach` (`0.72m`), `door_min` (`2.03m`), `door_width` (`0.90m`), `corridor_min` (`1.20m`), `stair_riser` (`0.18m`), `stair_tread` (`0.28m`), `seat_height` (`0.45m`), `table_height` (`0.75m`), `counter_height` (`0.90m`), `railing_height` (`1.05m`), `grip` / `grip_diameter` (`3.4cm`), `grip_radius` (`1.7cm`), `capsule_radius` (`30cm`), `step_max` (`22cm`).
- **`joinery.*`**: `clearance` (`0.2mm`), `bevel_fine` (`2mm`), `bevel_timber` (`4mm`), `bevel_stone` (`8mm`), `tatami_length` (`1.91m`), `tatami_width` (`0.955m`), `tatami_thickness` (`5.5cm`), `shoji_height` (`1.82m`), `shoji_width` (`0.91m`).
- **`profiles.*`**: `profiles.blade`, `profiles.octagon` / `profiles.grip`, `profiles.hexagon`, `profiles.ibeam`, `profiles.molding`, `profiles.roof_tile`, `profiles.lap_step`.

## Declarative Layered Materials (`material NAME { ... }`)

Replaces human multi-UDIM / 80-node shader graphs with a single auto-sized atlas (`512`–`4096` from `style` texel density):
- `substrate`: canonical physical base (`"forged_steel"`, `"dark_oak"`, `"aged_cedar"`, `"granite"`, `"leather"`, `"cloth"`, etc.).
- `pattern`: `"auto"`, `"wood"`, `"metal"`, `"stone"`, `"woven"`, `"damascus"`, `"scales"`, `"hammered"`, `"ashlar"`, `"lacquer"`.
- `scale`, `bump`, `seam_wear` (raytraced convex bevel polish), `cavity_patina` (AO crevice patina), `roughness`, `metallic`, `albedo [r,g,b]`, `patina_color [r,g,b]`, `emissive [r,g,b]`.

## Anatomical Sculpting & Protected Regions (`anatomy NAME { ... }`)

```text
anatomy warrior_sculpt {
    eyelids 0.35                  # -1..+1 palpebral fold & supratarsal crease
    lips 0.28                     # -1..+1 cupid's bow & vermilion fullness
    cheekbones 0.48               # -1..+1 zygomatic arch projection
    nose 0.34                     # -1..+1 nasal bridge & tip
    jaw 0.36                      # -1..+1 mandibular angle & chin
    ears 0.25                     # -1..+1 bilateral auricular helix & lobe
    fingers 0.68                  # 0..1 curl on all 10 articulated fingers
    muscle_tone 0.65              # 0..1 inter-muscular groove sharpness
    subcutaneous_fat 0.20         # 0..1 adipose smoothing
    head_scale 1.0                # proportion controls (also optimized by fit_reference)
    shoulder_scale 1.0
    hip_scale 1.0
    protected_regions ["eyes", "grip", "joints", "soles"]
}
```

## Participating Media & Inverse Cinematography (`atmosphere { ... }`)

```text
atmosphere {
    preset "shrine_incense"       # chiaroscuro, golden_hour, moonlit_fog, overcast, shrine_incense
    density 0.095                 # extinction sigma_t (m^-1)
    height_falloff 0.42           # vertical mist scale height
    anisotropy 0.82               # Henyey-Greenstein forward Mie god-ray scattering g
    plume [0.55, 1.5]             # 3D curl-advected heterogeneous mist/incense [amp, scale]
    gi_bounces 1                  # 1-bounce path-traced indirect diffuse global illumination
    sun_kelvin 3600               # Planckian blackbody temperature (K)
    contrast 4.4                  # target lit-to-shadow luminance contrast ratio
    rim_separation 0.26           # minimum figure-ground silhouette Weber contrast
    bloom 0.24                    # HDR bloom + AgX display transform
}
```

## Operations

| Expression | Meaning |
|---|---|
| `box([x,y,z], bevel: 2mm, material: "cedar")` | Centered solid with optional rounded bevel |
| `stone([80cm, 50cm, 65cm], seed: 37, detail: 12mm, weathering: 0.7)` | Deterministic closed volumetric rock with fracture planes, eroded surface and fissures; supports cuts/sockets |
| `cloth_fray(fabric, guides: "hem-fray.json")` | Generate an independently selectable layer of rooted, tapered threads and torn strips |
| `cloth_cut(fabric, guides: "reference-cut.json")` | Fit and cut a garment to calibrated image landmarks and closed contours |
| `cloth_layer("fold.json", material: "indigo_linen")` | Thick interpolated sheet with two surfaces and joined edges, authored from a grid of 3D points |
| `reconstruct_sheet(turnaround: turn_sheet, details: det_sheet, height: 42cm, grid_resolution: 224, relief: 1.0, pedestal: true, material: "clay")` | Multi-panel ImageGen gray-clay turnaround + macro detail sheet reconstructor: auto-splits `1xN` sheets, extracts vignette-compensated silhouettes (`front`, `side_left`/`side_right`, `three_quarter`, `low_angle`), carves a watertight 3D craniofacial/pinna/neck SDF + Screened-Poisson SfS + NCC-aligned macro eye/ear relief, and emits `node.Crown`, `node.Eyes`, `node.NoseTip`, `node.LeftEar`, `node.RightEar`, `node.NeckBase` sockets |
| `bio_entity(height: 1.78m, build: 0.56, pose: "guard"\|"stance"\|"strike"\|"stride"\|"meditate", anatomy: warrior_sculpt, head_sheet: turn_sheet, detail_sheet: det_sheet, fit_reference: front_ref, appearance_from: front_ref, exertion: 0.45, gaze_target: [x,y,z], garment: "none"\|"tunic"\|"gi_hakama"\|"haori_cloak", seam_relief: 3mm, obi_tension: 0.68, hair: "none"\|"topknot"\|"flowing"\|"windswept"\|"short_cropped", hair_density: 1.2, hair_direction: [x,y,z], wind: [x,y,z], time: 0s)` | Topology-locked 4D Living Entity: canonical rest mesh + optional `head_sheet`/`detail_sheet` 3D head-sculpt grafting + 10 articulated digits + sculpted facial landmarks + inverse silhouette fitting + intrinsic delighting + seamed garments + groomed strand clumps + `.fent.json` genome |
| `extrude(profile: profiles.blade, height: 72cm, divisions: 8, twist: 0deg, taper: 0.72)` | Extrude planar polygon or stdlib profile along Z |
| `revolve(profile: [[radius,z],...], segments: 64, degrees: 360deg)` | Lathe a profile around Z |
| `union(a,b,...)`, `subtract(a,b,...)`, `intersect(a,b,...)`, `hull(a,b,...)` | Exact solid CSG & convex hull |
| `paint(a, material: "dark_oak")` | Explicitly replace material region names |
| `mortise(a, socket: "top", dimensions: [w, depth, t])` | Cut oriented mortise cavity; adds `<socket>.mortise` & `<socket>.mortise_bottom` |
| `tenon(a, socket: "bottom", dimensions: [w, len, t])` | Fuse oriented tenon; adds `<socket>.tenon_shoulder` & `<socket>.tenon_tip` |
| `weather(a, age: 0.6, seed: 1)` | Parametric aging (`0..1`) from dihedral edge curvature, raycast AO crevices and world-up exposure |
| `displace(a, field: "reaction_diffusion"\|"strata_erosion"\|"fluted"\|"tsuka_wrap"\|"cellular_cracks", amplitude: 8mm, frequency: 10.0, lobes: 12)` | Watertight-preserving adaptive tessellation + continuous 3D mathematical field displacement |
| `fracture(a, pieces: 6, seed: 42, grain: [0,1,0])` | Volume-conserving 3D Voronoi / anisotropic wood-grain splinter decomposition |
| `carve`, `cut`, `transform`, `mirror`, `linear_array`, `radial_array`, `ground`, `socket` | Parametric solid & socket transforms |
| `import("model.glb", height: 178cm, forward: "+X", clip: "walk", loop: true, reproject_pbr: true)` | Native GLB skin/animation evaluator + optional GPU source-albedo re-projection onto clean `xatlas` UVs |
| `auto_rig(mesh_or_path, archetype: "auto"\|"humanoid"\|"quadruped"\|"winged"\|"arachnid", hands: "wrist"\|"articulated", height: 178cm)` | Multi-archetype skeleton extraction + optional 30-bone 5-finger hands + volumetric geodesic voxel skinning |
| `grip(rig_node, hand: "right"\|"left"\|"both", target: prop_node, style: "power"\|"pinch"\|"fist"\|"relaxed")` | Contact-driven 5-finger phalanx curl stopping at surface contact against `target` |
| `gait(rig_node, style: "walk"\|"trot"\|"gallop"\|"crawl"\|"flap", speed: 1.8, duration: 1.2s, time: 0.3s, loop: true)` | Phase-coupled procedural locomotion generator across humanoids, quadrupeds, arachnids and winged rigs |
| `facial_morphs(node, preset: "expressions"\|"visemes"\|"arkit"\|"combat", active: "jawOpen", weight: 0.85)` | Compact $C^2$ Wendland RBF facial blendshapes with rigid armor/visor/eyeball isolation → sparse glTF 2.0 morph accessors |
| `drape(cloth_node, collider: solid_node, pin: "none"\|"top_edge"\|"top_corners"\|"corners"\|"center", duration: 0.8s, wind: [x,y,z])` | Compile-time Jolt XPBD soft-body cloth draping with rigid-body collision |
| `secondary_motion(rig_node, part: cape_node, attach_bone: "Spine1", prefix: "Cape", segments: 5, stiffness: 0.45, wind: [x,y,z])` | XPBD spring-chain simulation + body-capsule collision baked directly into standard glTF skeletal animation keyframes |
| `retarget(rig_node, source: "mocap.glb" or "mocap.fbx", clip: "walk", time: 0s, loop: true, lock_feet: true, grip_offset: [...], left_hand_target: [...], max_wrist_bend: 120deg)` | Cross-skeleton humanoid retargeting + leg-length hip scaling + analytical 2-bone foot-lock & off-hand weapon-grip IK |
| `animate(rig_node, keys: "hop.keys.json", model: "models/pose-open.fpm", fps: 30, time: 0s, loop: false)` | Clip from key poses: reach targets for hands and feet, hips that follow, balance over the feet, tweens and eases |
| `hold(clip_node, prop: sword_node, hand: "right", offset: [0m, 0m, 0m], rotation_degrees: [0deg, 0deg, 0deg], curl: 0.5, support: false, support_offset: -6.5cm, lock: true, time: 0s, loop: false)` | Puts a prop in a hand for the whole clip, closes the fingers on it, and can bring the other hand to the grip |
| `foot_fix(clip_node, joints: "LeftFoot,RightFoot", floor: 0m, contact_height: 5cm, max_speed: 1.1, blend_frames: 4, in_place: false, time: 0s, loop: false)` | Holds planted feet in place, or to one steady glide for a walk on the spot |
| `trajectory(clip_node, joint: "RightHand", smooth: 0.5, time: 0s, loop: false)` | Measures a joint's path and smooths it; the limb is re-posed to follow |
| `ragdoll(clip_node, start: 0.3s, duration: 2s, gravity: 9.81, floor: 0m, friction: 0.8, mass: 70, swing: 50deg, twist: 25deg, time: 0s)` | Releases the body to rigid-body physics from a moment in the clip |
| `motion_physics(clip_node, gravity: 9.81, floor: 0m, contact_height: 3.6cm, correct: true, rotation: true, max_rotation: 35, follow_through: 0.5, from: "Spine", blend_frames: 4, time: 0.3s, loop: true)` | Physical pass over a gait, retarget or secondary-motion clip: gravity arcs and constant spin while airborne, balance and contact measurements, optional follow-through |
| `include("part.forge", param: val)` & `select_state(state, intact: a, damaged: b)` | Modular parameterized child recipes and state variants |

## Cloth layers

Use one named `cloth_layer` node per piece of fabric. Guide points describe the middle of the cloth in metres in the recipe coordinate system (+Y up). Place a row along each cross-section. The same column in consecutive rows follows the same edge, ridge or valley. Those points determine the fold shape in 3D. To move a fold, edit its column across the rows. Give overlapping parts their own layers and leave clearance for the thickness of both pieces.

```text
asset hood_and_cowl {
    hood = cloth_layer("guides/hood.json", material: "indigo_linen")
    cowl = cloth_layer("guides/cowl.json", material: "indigo_linen")
    show hood, cowl
    inspect clay
}
```

| Guide JSON field | Meaning |
|---|---|
| `version` | Integer `1` |
| `rows` | At least two equal-length arrays of `[x, y, z]` points in metres. Order rows and columns consistently. Open rows need at least two points. |
| `thickness_m` | Positive distance between the two cloth surfaces. Each sits half this distance from the guide surface. |
| `closed_across` | Optional, default `false`. Set `true` for a cuff or another loop. Use at least three points per row and omit the repeated endpoint. |
| `along_steps`, `across_steps` | Optional subdivisions per guide interval along and across the sheet. Each defaults to 4 and accepts integers from 1 through 64. |
| `name` | Optional descriptive name. Reference the piece in a recipe by its node binding. |
| `drape_spans` | Optional array of supported spans. Each lowers the fabric between two guide columns. |

For example, `{"from_col": 6, "to_col": 2, "low_at": 0.36, "top_sag_m": 0.008, "hem_sag_m": 0.045}` inside `drape_spans` hangs the cloth between columns 6 and 2 of a closed guide. Columns are zero-based. The span follows increasing column order, wrapping across the seam on a closed sheet. Each span applies zero drop at its own endpoints. The interior moves down along −Y, with peak additional drop at the given fraction of the undraped arc length. `low_at` defaults to 0.5 and accepts values strictly between 0 and 1. Supply both nonnegative sag distances in metres. They apply at the first and last rows respectively and interpolate between those rows. Overlapping spans add their displacements. The tool offsets the draped surface to produce the specified thickness.

Paths resolve relative to the file that declares the layer, including a child recipe loaded with `include`. Guide edits invalidate the cached mesh and downstream nodes. A child recipe carries its custom material definitions into its parent, where an explicit material definition of the same name takes precedence. Materials, sockets, transforms and inspection work through the usual recipe operations. Use the [surface audit](VALIDATION.md#textured-surface-audit) with a `layer_clearance` probe to measure the wall and air gap behind it on the exported model. To see the individual shapes, inspect the layers under a grazing light from both sides of the opening.

Build the [hanging fold example](examples/cloth/fold.forge) with its [editable guide](examples/cloth/fold.json).

```sh
build/forge-ultimate run examples/cloth/fold.forge --out /tmp/forge-fold
```

Agents can also create an in-memory layer in a JSONL session with an inline guide. The reply includes mesh measurements and the ID for subsequent `inspect`, `export` or `assemble` commands.

```jsonl
{"cmd":"cloth_layer","id":"strip","guide":{"version":1,"rows":[[[0,0,0],[0.1,0,0]],[[0,0.2,0.03],[0.1,0.2,0.03]]],"thickness_m":0.003}}
```

## Reference-guided cloth cuts

Use `cloth_cut(fabric, guides: "hem.json")` on an editable mesh, or use the command below on an existing textured GLB. The command edits one named mesh definition in its local coordinate system. A garment expressed in centimetres or world coordinates should be converted to local metres before authoring the guide. For recipes, an optional `collider: body` supplies the occluding mesh for reference checks.

```sh
build/forge-ultimate cloth-cut character.glb --mesh mantle --guide hem.json --out character-edited.glb
```

A version 1 guide names the garment in `node`, defines orthographic `views` and applies `operations` in array order. Each view has orthonormal `right` and `down` vectors, the image position of the mesh origin in `origin_px`, and a positive `pixels_per_m`. A vertex projects to the origin pixel plus its dot product with each axis times the scale. Positive depth points towards the camera along `down × right`. Fix cameras using landmarks outside the edit.

- **Cut a visible contour.** Supply a `cut` with a `view`, ordered `polygon_px` and a `depth_m` interval measured from the mesh origin. Trace the lip on the cloth side of its shadow. Continue the polygon outside the hem to close the area of fabric to remove. The prism cuts the selected solid within that depth interval. The Boolean creates a physical rim. Give each visible interval its own contour when another object hides the intervening fabric.
- **Lower or lift an existing edge.** Supply a `fit` with `handles`. Each handle specifies an `anchor_m` on the current geometry, a positive `radius_m` and one or more `targets_px` keyed by view. The radius bounds the affected vertices. A single view preserves depth along its sight line. Additional views constrain depth. A handle whose projected targets match its anchor can pin a point. Use consistent targets across cameras and compare the rendered result in each view.
- **Measure the visible result.** Optional `checks` take a `name`, a `view`, an ordered `edge_px` polyline, a search interval and an optional `max_mean_error_px`. For a horizontal hem, set `boundary` to `bottom` (default) or `top` and give a `region_y_px` interval. For a vertical flap, use `left` or `right` and `region_x_px`. Give the edge margin on both sides. The tool samples the extremal visible garment point along each scanline after occlusion and reports missing samples. Use individual checks for disconnected visible sections. Reserve an additional angle or edge segment for validation. The GLB command reports before/after sample counts and errors in source pixels. A failing check returns a nonzero exit status and keeps the previous destination.

```json
{
  "version": 1,
  "node": "mantle",
  "views": {
    "front": {"right":[1,0,0], "down":[0,-1,0], "origin_px":[200,400], "pixels_per_m":500}
  },
  "operations": [
    {"type":"fit", "handles":[{"anchor_m":[0.2,0.4,0.1], "radius_m":0.06,
      "targets_px":{"front":[300,208]}}]}
  ],
  "checks": [
    {"name":"front flap", "view":"front", "edge_px":[[298,207],[300,208],[302,207]],
     "region_y_px":[185,225], "max_mean_error_px":2}
  ]
}
```

For an existing GLB, add `--integrity integrity.json` to enforce whole-character geometry checks on the exported bytes. A failed check preserves the previous output. The JSON-lines equivalent accepts an `integrity` path. [Surface integrity contract](VALIDATION.md#surface-integrity)

The JSON-lines agent session advertises `cloth_cut` in `hello` and accepts the guide as an inline object. This sends the same guide through the agent interface.

```sh
jq -nc --slurpfile spec hem.json \
  '{cmd:"cloth_cut",path:"character.glb",mesh:"mantle",guide:$spec[0],out:"edited.glb"}' | build/forge-ultimate
```

The command-line version takes the guide as a file. Use a self-contained GLB. Fitting keeps indices, UVs and skin weights and updates the local shading frame. Topology cuts accept a single closed triangle primitive on the selected garment, interpolate its existing UVs and colors on retained faces and generate planar UVs for the rim. Apply topology cuts before skinning and morph authoring. Visibility checks operate on a static garment instance in the active scene and treat geometry as opaque.

[Runnable cut recipe](examples/cloth/reference-cut.forge) · [Example contour and camera](examples/cloth/reference-cut.json)

## Reference markup

A version-1 board records a person's review of an AI's part and layer suggestions. Coordinates are pixels in each original, upright view, with the origin at the top left. The board, source images and optional matching render plates are ordinary local files. Keep image, render, model and turnaround paths relative to the board. A compiled plan records the source board path when exported from a file.

```json
{
  "version": 1,
  "title": "Shoulder study",
  "views": [{"id":"front","label":"Front","image":"front.png","width":640,"height":800}],
  "parts": [
    {"id":"scarf","label":"Scarf","mesh":"cowl","color":"#79ada6","confidence":"confident","status":"accepted"},
    {"id":"strap","label":"Chest strap","mesh":"chest-strap","color":"#c79973","confidence":"confident","status":"accepted"}
  ],
  "marks": [
    {"id":"scarf-crossing","view":"front","part":"scarf","kind":"front_of","target":"strap",
     "points":[[232,205],[239,206]],"status":"accepted","note":"Strap disappears beneath this fold."}
  ]
}
```

Author new suggestions with `status: "suggested"` and a part confidence of `confident` or `uncertain`. Give each mark a stable ID and a kind of `region`, `free_edge`, `front_of`, `fit_to`, or `detail`. `front_of` and `fit_to` require a different part ID as their target. An accepted region or stroke becomes active once its owner and any target are also accepted. Rejected items are excluded. A custom part may omit `mesh` until geometry exists. Parts sharing a mesh can express a request to separate it.

To measure the edited model, add its GLB path in the board's `model` field. A view's optional `render` is a matching-size plate rendered from the same camera and crop. A calibrated orthographic `camera` supplies `origin_px`, `pixels_per_meter`, `toward_camera` and `up`. A `front_of` mark then tests depth order along its local rays. An optional `edge_check` on a free edge supplies `boundary`, `max_mean_error_px` and the vertical scan interval `region_y_px` for a top or bottom edge, or `region_x_px` for a left or right edge. The editor can author these fields. The board can also link a local movie via `turnaround`.

```sh
open -a "$PWD/build/Forge Reference Studio.app" shoulder.json
build/forge-ultimate reference-plan shoulder.json --out shoulder-plan.json
build/forge-ultimate reference-plan shoulder.json --surface-contract surface-checks.json
build/forge-ultimate surface-audit character.glb --contract surface-checks.json
```

The JSON-lines session accepts `{"cmd":"reference_plan","path":"shoulder.json"}` or the board object under `board`. Compile a surface contract once at least one accepted mark can be measured. Inspect `parts[].instructions` and `pending` for uncalibrated and pending work. A 2D fit instruction needs a 3D surface registration and a clearance target before using the cloth fitter.

### Source lines and cross-view agreement

On macOS the CLI and agent session trace visible boundaries in the original, upright source pixels. A local search compares changes in color on the two sides of a rough line and favors a continuous path. `--radius` is in source pixels (default 8, range 1–32). Every report returns proposed or unchanged points, evidence coverage, ambiguous spans and a reason. A part's review status is independent of its outline. Studio's **Find image edge** overlays the proposal as white dashes. **Use this line** applies it to that mark and supports Undo. **Accept confident** accepts part identities and leaves outline decisions separate.

```sh
build/forge-ultimate reference-lines character.json --mark hood-outline
build/forge-ultimate reference-lines character.json --checkpoints visible-points.json --landmarks gear-tips.json
```

The JSON-lines equivalent is `{"cmd":"reference_lines","path":"character.json","radius_px":8}`. The batch includes open free edges, closed regions and detail strokes explicitly marked `"detail_role":"visible_boundary"`. Use an open visible-boundary stroke for the exposed side of an overlapping plate or for a seam. The plan emits `trace_visible_boundary` for that stroke. A fit or layering arrow expresses a relationship and stays at its authored location.

Supply optional optical checkpoints as an array or an object with a `features` array. An entry such as `{"view":"front","mark_id":"hood-outline","points":[[80,99],[84,90]],"tolerance_px":3}` identifies independently read points along the same visible side of the feature. The evaluator measures each point to the nearest contour segment. It withholds a candidate if any checkpoint exceeds the specified tolerance (default 3 px). A mismatch beyond the search band calls for re-identifying the part. A report records both attempted and original errors. Sparse checkpoints describe only their sampled spans.

For a cross-view check, supply a landmark array. Each entry has `id`, `label`, `tolerance_px`, an optional board `part`, and `observations` such as `{"view":"front","point_px":[80,99]}`. Pick the same visible physical point in at least three distinct calibrated views. For each held-out view, Forge fits the point with the other orthographic cameras and reports the predicted pixel, the observed pixel, and their distance. Near-parallel training rays or missing cameras can leave a fold unobservable. A failed fold calls the correspondence, cameras or depicted placement into question. It cannot identify which input caused the discrepancy. Store these arrays in a board under `line_checkpoints` and `landmarks` to reuse them. A compiled plan carries the source-camera results and identifies instructions whose part or target has unresolved landmarks.

### Paired references and owned edges

Give each view a finished image and an optional black-on-transparent or black-on-white line PNG at the same upright pixel size. Set `line_image` to the board-relative path. In Reference Studio, **Board → Trace current view** creates the line plate. **Pair a line image** attaches an existing one. The Reference, Lines and Overlay buttons share coordinates and zoom. All previous board marks and calibrated render checks work on unpaired views too.

On macOS an agent can generate a trace from the source, propose named strokes, and collect corrections through the CLI.

```sh
build/forge-ultimate reference-pair side.png --out side-lines.png
build/forge-ultimate reference-propose character.json proposed-edges.json --out character-review.json
build/forge-ultimate reference-lines character-review.json --mark sleeve-hem
build/forge-ultimate reference-plan character-review.json --out reviewed-plan.json
```

A proposed edge file is a JSON array. Use an existing view and part ID, and split the line where the owner, role or surface behind it changes. The AI supplies the semantic reading after examining the pair. The tracer supplies pixel evidence. The points in this example describe the visible hem of a sleeve over an arm.

```json
[{"id":"sleeve-hem","view":"side","part":"sleeve","behind":"arm","edge_role":"occlusion",
  "points":[[120,218],[132,208],[145,197],[160,190]],"note":"The torn hem ends against the visible upper arm."}]
```

The proposal command creates `owned_edge` marks in suggested status and keeps the original coordinates in `proposed_points`. It preserves existing suggestions, corrections and rejections on retries with the same ids. The optional output must be a new path. Assets stay registered when the output board is placed in another directory. With no output path the response contains the merged board. JSON-lines clients can send `{"cmd":"reference_propose","path":"character.json","edges":[…]}` or an `edges_path` instead. The image commands are `reference_pair` and `reference_depth`, each with `image`, `out`, and optional `model`.

Select **Owned edges** to review the colored strokes. Drag a point, redraw a span, change its owner or the surface behind it, or leave a note and save. Read `edge_review` in the exported plan to get the current stroke, owner (`part`), optional `behind`, note, status and effective `disposition`. Occlusion means a visible part ends in front of another part. Silhouette borders the background. Crease and seam stay on the owner. Use `unknown` or omit the occlusion target when the evidence is unclear. Suggested, unresolved and dismissed edges remain available for review. Only a fully reviewed edge enters an accepted part’s modeling instructions. Where an original proposal exists, `correction.rms_px` and `max_px` compare the paths in source pixels even after a change in vertex count or drawing direction. They measure the reviewer’s edit.

`reference-lines` checks whether ink across a view lines up with edges in the finished image. It tests small global translations (up to 16 source pixels), reports `pair_registration` and falls back to source evidence when alignment is weak or a shift is suspected. Local snapping still requires optical support. A passing global check cannot certify every stroke. Retain an independent three-quarter reference and use the landmark checks for an AI-drawn turnaround. Consistent image dimensions alone cannot establish a shared pose or camera.

#### Additional camera-matched passes

On a shared model, render front, back and side from locked orthographic cameras with the same pose, scale, crop and masks across each view’s passes. A matte-clay pass with soft directional studio light makes surface changes legible under dark materials. Keep albedo available to identify painted marks. Render detachable props separately when that reveals otherwise hidden surfaces, and keep an assembled view to locate attachments. Favor a per-part ID pass on complex overlaps. Treat a reconstructed model’s passes as evidence about that model when comparing it with the drawing.

A view can include local `passes` entries. Each has an `image` path and a `provenance` of `rendered`, `captured`, `estimated` or `authored`. Choose a pass in Studio to inspect it in source coordinates.

```json
"passes": {
  "clay": {"image":"side-clay.png","provenance":"rendered"},
  "albedo": {"image":"side-albedo.png","provenance":"rendered"},
  "normal": {"image":"side-normal.png","provenance":"rendered","space":"camera"},
  "depth": {"image":"side-depth.png","provenance":"estimated","encoding":"relative","near":"bright"},
  "part_id": {"image":"side-ids.png","provenance":"rendered"}
}
```

The tracer checks a clay pass against the finished drawing before using it as optical evidence and reports `clay_registration`. For each owned edge, `reference-lines` can also sample the supplied depth and normal plates on opposite sides and report `cross_edge`, including sample coverage and provenance. Supply upright data PNGs with the same crop. Normal RGB encodes camera-space XYZ from −1 to +1. Depth is unsigned grayscale, 8 or 16 bits. Transparent samples are excluded. Relative depth differences are view-local fractions of the sample range. Rendered or captured linear depth uses `"encoding":"linear_meters","meters_per_unit":0.001`, where every raw integer step in this example is one millimeter. Image-plane registration of these data passes is the supplier’s responsibility. An estimated difference never defines a metric gap or grants approval to an occlusion.

For an owned occlusion with identified parts, an agent can optionally supply `spacing_evidence`. A design prior uses `{"kind":"design_prior","min_mm":3,"max_mm":5,"note":"Chosen range for the leather strap in this design."}`. A calibrated observation uses `{"kind":"calibrated_view","view":"side","owner_point_px":[130,82],"behind_point_px":[123,82],"uncertainty_px":1,"note":"Both marked surfaces are visible in profile."}`. Supply `part` and `behind` in the evidence to bind it to those IDs. The witness must be a different calibrated orthographic view, nearly perpendicular to the annotated one. The plan’s `spacing` reports a signed projected separation along the primary view’s depth direction, positive toward its camera. Its error bound includes both picked points. A reversed order outside this bound flags the edge for review. The number describes the observed surfaces; it only measures cloth thickness if they are the two faces of that cloth. Accepted resolved occlusions export a local instruction to stop smoothing across layers. Accepted creases preserve surface continuity. A consumer of the plan applies those instructions when building geometry.

#### Optional local models

The native multiscale tracer runs with `reference-pair … --model builtin` and serves as the default where no local line model is installed. Studio and CLI automatically select `~/Library/Application Support/Forge Ultimate/Models/ReferenceLine.mlmodelc` when present. A compatible model has one float32 RGB tensor input [1,3,H,W] in [0,1] and one matching gray [1,1,H,W] float32 output, black ink on white. Source-sized tiling preserves pixel coordinates. Pass a compiled model or ML package with `--model PATH` to use another local model.

For the fine line model used on ReferenceCharacter, the optional offline converter takes the pinned upstream generator and fine weights and verifies their hashes. Use a packaging environment with Torch, torchvision, NumPy and coremltools. The released Forge runtime uses Core ML directly. [Generator at the tested revision](https://github.com/carolineec/informative-drawings/blob/2349aee4daf7cb01d8de645b0bbb4f4392fd1395/model.py) · [Fine weights](https://huggingface.co/lllyasviel/Annotators/blob/main/sk_model.pth)

```sh
python training/reference/export_line_model.py model.py sk_model.pth ReferenceLine.mlpackage
models_dir="$HOME/Library/Application Support/Forge Ultimate/Models"
mkdir -p "$models_dir"
xcrun coremlcompiler compile ReferenceLine.mlpackage "$models_dir"
```

To generate a relative-depth pass, compile Apple’s Depth Anything V2 Small F16 package in the same directory or pass its explicit path. Forge fits each upright view to the model input, restores the output to source coordinates and saves a view-normalized 16-bit grayscale PNG. Bright values indicate nearer estimates. It downloads no weights at runtime. [Apple’s model package and evaluation](https://huggingface.co/apple/coreml-depth-anything-v2-small)

```sh
xcrun coremlcompiler compile DepthAnythingV2SmallF16.mlpackage "$models_dir"
build/forge-ultimate reference-depth side.png --out side-relative-depth.png
```

## Frayed cloth and arm clearance

Use `body_clearance` to fit a flap to a shoulder, elbow or other named body surface. Run this step before registering fray paths. In a `.forge` recipe, pass the body as the `collider` input of `cloth_cut`. In a GLB guide, `body` identifies the active collider. Distances and controls are in garment-local metres.

```json
{"version":1,"node":"mantle","operations":[{
  "type":"body_clearance","body":"torso","clearance_m":0.012,"max_move_m":0.08,
  "minimum_clearance_m":0.004,
  "anchors":[{"anchor_m":[0.27,1.30,0.18],"radius_m":0.075}]
}]}
```

Each anchor supplies a center of influence and a falloff radius. The operator moves the fabric toward the closest collider triangle. To constrain the approach, add a local unit `direction`, such as `[0,0,-1]`. The target gap, travel cap and optional minimum clearance govern the move. Individual anchors may override `clearance_m` to shape the remaining air gap along a curl. The GLB report gives the actual distances to the body at the selected garment vertices before and after the edit. The solver operates on a static pose and limits the motion of affected vertices. A full moving-cloth collision simulation requires separate evaluation.

Use `cloth_fray` to grow loose threads along selected sections of the resulting physical hem. Its output in a recipe is the strand mesh. Show both the garment and the strands, and assign a yarn material as needed. The GLB command keeps the assembled character and attaches a child mesh named `<selected name>.fray` to the garment.

```sh
build/forge-ultimate cloth-cut hero.glb --mesh mantle --guide arm-fit.json --out fitted.glb
build/forge-ultimate cloth-fray fitted.glb --mesh mantle --guide fray.json --out finished.glb --integrity character-checks.json
```

Each named group in the version-1 fray guide has these fields.

| Field | Meaning |
| --- | --- |
| `path_m` | An ordered open polyline of garment-local points along the torn edge. Place each group only where yarn should emerge. |
| `direction` | A nonzero local vector pointing toward the loose tips. |
| `spacing_m` | Average spacing along the path. `cluster_size` controls how many roots bunch together, default 3. |
| `length_m`, `radius_m` | Positive [min, max] ranges. Radius is half the root width. |
| `max_snap_m` | Maximum distance from the authored path to a real garment triangle at each control and sampled root. |
| `ribbon_ratio`, `curl` | Thickness divided by width (default 0.42), and bend amplitude relative to strand length (default 0.24). |

Use small radii for yarn and wider, flatter groups for scraps. Gaps between groups leave stretches of clean hem. Each strand has a closed tip and a root that intersects a registered garment triangle. The seed and group name reproduce its placement. At the top level, `seed` defaults to 1, `color_linear` to `[0.14,0.115,0.10]` and GLB `roughness` to 0.92. Set `inherit_base_color: true` to take the color from the garment at each registered root. The GLB writer samples the base-color factor, vertex color and embedded base-color texture, then bakes the result into each strand. At the attachment it also blends available garment normals into the strand, fading back to the strand’s own curvature toward the tip. Embedded texture decoding uses the native macOS image sampler. A recipe inherits the available face material and vertex color unless it specifies a new material. Use `report_roots: true` to return the source triangle and barycentric coordinates for every root. Group reports include the actual count, length and radius ranges, and maximum snap distance.

For a textured character use a self-contained GLB with a rigid, unit-scale garment in the active scene. A uniquely named instance of a shared mesh can receive its own child strands. Rebuild from the unfrayed input to change a guide. Passing `--integrity` runs the assembled model through the geometry contract before publication. The JSON-lines equivalent is `{"cmd":"cloth_fray","path":"fitted.glb","mesh":"mantle","guide":{…},"out":"finished.glb","integrity":"character-checks.json"}`. Supply the guide object in full. [Runnable recipe](examples/cloth/fray.forge) · [Complete example guide](examples/cloth/hem-fray.json) · [Surface integrity checks](VALIDATION.md#surface-integrity)

## Compiler Assertions (`require`)

```text
require grounding(post) <= 0.1mm
require contact(blade.bottom, hilt.top) < 0.2mm
require interpenetration(post, floor) <= 0.1mm3
require stability(lantern) <= 2deg
require articulation(door, jamb, socket: "hinge", axis: [0, 1, 0], sweep: 90deg) <= 0.1mm3
require playable(from: [0m, 0m, 2m], to: [0m, 0m, -2m]) <= 12cm
require budget(triangles) <= 12000
require style_compliance() <= 0
require uv_valid(part) <= 0
require rig_integrity(hero) <= 0
require grip_quality(gripped) <= 2mm
require morph_integrity(morphed) <= 0
require drape_quality(draped) <= 4mm
require motion_quality(warlord) <= 5mm
require pbr_valid() <= 0
require lighting_quality() <= 0
require detail_spectrum() <= 0
require bio_plausibility(warrior) <= 0
require view_consistency() <= 0.06
require reference_fit(warrior, front_ref) <= 0.25
require sheet_fidelity(bust) <= 0.12
```

`stability` measures peak drift or lean across the simulated steps and reports
whether the body has settled at the end. The simulation floor covers the authored
location of the bodies. `drape_quality` measures residual penetration at cloth
vertices after simulation, including floor penetration before floor correction
and distance to the nearest surface for vertices inside a closed collider.
Open surfaces still participate in cloth contact.

## Inspection Modes (`inspect`)

- `clay`, `wireframe`, `sockets`, `slice`
- `grip`: the same five lit views framed tightly on a held prop (`HeldProp`), or on the right hand when nothing is held, for judging how fingers sit on a handle. Set the shown node's `time` to choose the moment.
- `pbr` displays the material's emissive color alongside its directly lit and ambient color.
- `overlay` writes a reference comparison for each declared concept image. Name the concept or image `front`, `side`, or `back` to select its camera. The inspection manifest records the inferred role and camera for each sheet. Close-ups use the front camera.
- `sheet_compare`: **Studio Clay Reference-vs-3D-Sculpt Comparison Suite** (`sheet_turnaround_compare.png` stacking the original `1x4` ImageGen turnaround sheet above matched `[Front | Left Profile | 3/4 | Low-Angle 3/4]` 16°-FOV telephoto softbox gray-clay Metal renders, plus `sheet_details_compare.png` stacking the `1x4` macro detail sheet above matched `[Eyes/Forehead | Profile Nose/Lips | 3/4 Jaw/Neck | Left Ear]` pure-3D geometry macro renders + `sheet_compare.json`).
- `review`: **Automatic Visual Review Suite** (`review_closeups.png` macro shots locked onto `node.Head` front/3-4, `node.RightHand` 5-finger grip, and `node.Hips` garment seams/obi; `review_motion_strip.png` 4-pose topology-locked deformation strip; `review_reference_match.png` landmark/residual heatmap when `concept` references exist; and `review_diagnostics.json` with ranked `actionable_revisions`).
- `cinematic`: 5-view 38°-FOV perspective Metal hardware-raytraced **volumetric path-tracer** (28-step ray-marched Beer-Lambert participating media + BVH volumetric shadow god-rays + Henyey-Greenstein Mie scattering + 1-bounce indirect GI + HDR bloom + AgX display transform).
- `perceive`: **4-Panel Machine Perception Tensor** (`[1. Volumetric AgX Beauty | 2. Ansel Adams Zones 0–X Exposure Map | 3. Optical Depth tau & Silhouette Edge Readability | 4. 2D Laplacian Pyramid 1/f^beta Macro/Meso/Micro Energy]`) + `perception.json`.

## Agent sessions

Run `forge` without arguments from the desired working directory. Write one JSON
object per line and read one reply per line. Requests run in order. `hello` lists
the commands available in the running build. An optional `request_id` is echoed
on successes and errors for parsed requests, including `quit`.

```jsonl
{"cmd":"explain","recipe":"examples/weathered_pillar.forge","fields":["/asset"]}
{"cmd":"check","recipe":"examples/weathered_pillar.forge","cache_directory":".forge-cache","fields":["/assertions/0/pass","/total_triangles"]}
{"cmd":"quit"}
```

`explain` compiles the source to its recipe representation. `check` evaluates
geometry and spatial assertions. To export the geometry, use `build` with an
`out` directory. A `.forge` parameter override must name a declared parameter
and match its value type. Explicit units must match its declared dimension.
Bare numbers use the parameter's base unit. An `include` preserves the units
of values passed by the parent recipe.

Including one selected output preserves the asset's rig, clips, morphs, and
review data. Its sockets are available both by their original names and with
the child output name as a prefix. Including several outputs assembles their
geometry, shards and named sockets into one mesh.

The build report lists the selected outputs that respond to time under
`animated_outputs`. An animation capture can follow a clip or gait through
an include, a selected variant, or a derived output.

`bundle` applies parameter overrides to its primary asset and every exported
variant. `variant` selects the primary state. Set `all_variants` to false
(`--no-variants` on the CLI) to export only that state. The bundle passes its
spatial checks when every exported state passes. A failing package lists its
`failed_assertions` with the measured value, limit, and source of each
`.forge` assertion. A failure inherited from a child also reports the
`include_chain` from the parent to that child.

On success, an optional `fields` array selects JSON Pointers into the command
report. The reply places matching values in a `fields` object keyed by the
original pointers. Use array indices for list items, `~1` for a literal slash
in a key, and `~0` for a tilde. Missing paths are omitted. An empty array asks
for an acknowledgement with empty `fields`. Omitting the option returns the
full report. Requests with malformed selectors fail before the command runs.
An `ok: false` reply preserves its full diagnostics, including failed assertions
or the line and column of a recipe syntax error.

GLB import, bounds, texture projection and rig extraction use the default scene.
When a document declares scenes without selecting a default, Forge uses its
first scene. Files without scene declarations use their document nodes.
Normalization keeps alternative scenes and shared roots in the output GLB.
With `reproject_pbr: true`, the source UVs follow the same sampled pose and
morph weights as the imported mesh.

## Saved frame comparison

On macOS, `compare-frames` compares two single-frame PNGs at native resolution.
Use the same camera, resolution, lighting and animation time to isolate an edit.
By default, a single changed pixel fails the comparison. Both inputs are decoded
to 8-bit premultiplied sRGB with alpha. Fully transparent pixels compare by their
visible contribution. Each frame supports up to 33,554,432 pixels.

```sh
forge compare-frames accepted.png candidate.png --region 120 60 160 200 \
  --threshold 8 --max-changed-fraction 0.01 --out face-changes.png
```

```jsonl
{"cmd":"compare_frames","before":"accepted.png","after":"candidate.png","region":[120,60,160,200],"threshold":8,"max_changed_fraction":0.01,"out":"face-changes.png"}
```

The region is `[x, y, width, height]` in pixels with the origin at the top
left. Omit it to compare the whole frame. A pixel counts as changed when any
channel differs by more than `threshold` (0–255). This example allows up to
1% of the selected pixels to change. The report includes the count, fraction,
largest channel difference, and bounding rectangle in full-image coordinates.
`mean_absolute_channel_delta` and `rms_channel_delta` measure the magnitude
of changes across every compared RGBA channel, including values below the threshold.
The optional output is a new PNG of the measured region with changes highlighted
in orange. Choose a fresh output path for each comparison. A difference over
the allowance returns `ok: false` and CLI exit code 2 with the measurements.

## Impact Frames

An `impact v1` recipe binds named beats to a contact in a game. Each beat has
a playback time relative to contact. Its `motion` value selects the corresponding
instant of the original motion. Keep objects that must stay in contact, such as
a hand, its sword, and the cut traced by that sword, on the same motion clock.
Unrelated scene motion can continue on the game clock.

```forge
impact v1 bell {
    beat contact at 0ms { cue strike }
    beat rebound at 20ms { motion 12ms material 1 channel haptic 0.7 cue ring }
    beat settle at 140ms {}
}
```

Write times with `ms` or `s`. The first beat begins at zero. Order beats by
increasing time and keep motion time nondecreasing. An omitted `motion` takes
the beat's playback time. The last beat rejoins normal time with both accents
at zero. The optional `material` and `debris` values range from 0 to 1 and
default to zero at each beat. Add `channel NAME STRENGTH` to define further
responses in the same 0–1 range. For example, a bell could map `material`
to visible vibration, `haptic` to controller rumble, and `ring` to a sustained
tone. The game's adapter implements each response. Motion time interpolates
linearly between beats. Strengths ease smoothly between beats, with zero at
every beat that omits that channel. The final beat returns all strengths to zero.

From the Forge Ultimate directory, inspect a recipe or compare two timelines.

```sh
build/forge-ultimate impact inspect examples/impact/cedar.forge
build/forge-ultimate impact compare examples/impact/cedar.forge --fps 60
build/forge-ultimate impact compare edited.forge --before original.forge --fps 30
```

`impact inspect` returns the compiled beats with times in seconds. `impact compare`
samples the untreated clock and the new recipe, or two supplied recipes, with
frame zero at contact. Each sample includes material and debris accents,
named channel strengths, and cues crossed since the previous frame, with their
exact scheduled times.
An untreated clock adds zero accents and cues. A host may already have sounds
or particles of its own. The default rate is 60 fps and the accepted range is
1–240 integer fps.

An agent can ask `hello` for the supported operations, arguments, and an
installed example path, then send requests through the same session.

```jsonl
{"cmd":"hello","fields":["/impact_frames"]}
{"cmd":"impact_inspect","recipe":"examples/impact/cedar.forge","fields":["/name","/beats"]}
{"cmd":"impact_compare","recipe":"examples/impact/cedar.forge","fps":60,"fields":["/frames/1","/frames/6"]}
{"cmd":"impact_reel","before":"before.mp4","after":"after.mp4","out":"comparison.mp4"}
```

For player review, capture equal-length takes with the same camera, frame rate,
and contact time. On macOS, `build/forge-ultimate impact reel before.mp4 after.mp4
--out comparison.mp4` assembles both takes at normal speed and then shows them
side by side with the after take’s sound. Choose a fresh output path.

The cedar binds `fiber_lift` to attached strips along the advancing cut. The
strips curl during resistance and detach on the `release` cue. To tune this
hit, change the named channel or the time of the resistance beat, capture
both takes from the same position, and compare them.
[Cedar recipe](examples/impact/cedar.forge) · [Normal-speed comparison](review/impact-frames/cedar-comparison.mp4) · [Contact frames](review/impact-frames/cedar-contact.jpg)

In a native host, link `forge_impact` and include `forge/impact/Impact.hpp`.
Load the recipe once. For each impact instance, sample with its own elapsed
seconds since first contact. Use `sampleChannel(recipe, name, now)` for
adapter-specific responses and `crossedBeats(recipe, previous, now)` for cues.
Starting the interval before zero
includes the contact cue. Cues retain their exact authored times even when
several fall within one game update.

## CLI Commands

For a provider `stage` dry run, `new_paid_calls` gives the planned number of new
paid tasks and `paid_calls_executed` is zero. An executed stage reports the count
it submitted. Concurrent writers using the same asset manifest share its dispatch
record, so a later caller can resume the recorded task. A failed, cancelled, banned,
or expired task returns `ok: false`, its status, task ID, and the saved task report
path even with `fields: []`. Rechecking the same recorded terminal failure reads
the local result and uses zero paid calls.

- `forge game build FILE.forge --out GAME.json` compiles a top-level `game` declaration for a player. The equivalent JSON-lines command is `game_build` with `recipe` and `out` paths. See the [game language](game/README.md) for states, events, actors, and zones.
- `forge reconstruct TURNAROUND.jpg [--details DETAILS.jpg] [--height 0.42] [--res 224] [--no-pedestal] [--out DIR]`: zero-boilerplate 1-command sheet-to-sculpt pipeline emitting watertight `sculpt.glb`, `sculpt.obj`, `sheet_turnaround_compare.png`, `sheet_details_compare.png`, and multi-view IoU diagnostics JSON.
- `forge check | build | run | explain FILE.forge [--out DIR] [--cache DIR] [--param K=V] [--variant V]`
- `forge bundle FILE.forge [--out DIR]`: emits auto-sized `baked_pbr.glb` (`baseColor.png`, `normal.png`, `orm.png`, optional `emissive.png`), `LOD0`–`LOD3`, `collision.glb`, `physics.json`, `impostor_atlas.png`, `<node>_rigged.glb` (with sparse morphs + retargeted/gait/secondary clips), and `<node>_morphed.glb`.
- `forge rebake INPUT.glb [--out OUT.glb] [--res N]`: unwraps messy external GLBs onto a single `xatlas` layout and GPU closest-hit re-projects source textures alongside raytraced AO + calibrated PBR maps.
  Rebake writes to a separate output file. Use zero for automatic texture sizing
  with `--res` or the `bundle` agent command's `bake_resolution`. Explicit
  requests of 64–8192 pixels fit the baker's 128–4096 range for both UV packing
  and texture generation.
- `forge skin-relax MODEL.glb OUT.glb [--cliff 0.45] [--rings 2] [--iterations 8] [--rounds 3]` repairs torn skin on an auto-rigged character. It finds weight cliffs (neighbouring points on the surface whose bone weights differ by more than `cliff`, on a scale of 0 to 2), smooths the weights across each cliff and `rings` neighbours around it, and repeats while cliffs remain. Only the skin weights in the copy change; points that mostly follow short bones such as fingers are left alone. Use it when `retarget` or `motion-check` reports tears: the report now lists them under `torn_edges` with the vertices, their rest positions and the time, so the torn place can be found. The usual cause is an arm that rested against the body in the rest pose.
- Previews show an imported character's texture. `import` of a rigged GLB and `retarget` onto one read the base colour texture at every vertex and carry it through posing, the clip operations and `hold`, and the native renderer shades with it in captures and inspections. It is the texture at vertex density, not per pixel, so fine painted detail is softened; it is for judging motion and grip, not final art.
- A retarget `source` may be an FBX file. Forge reads its skeleton and one animation, converts centimetres and Z-up to metres and Y-up, samples every bone at 30 fps and continues as with a GLB; Unreal mannequin bone names (`pelvis`, `thigh_l`, `hand_r`...) are recognised. `forge fbx-to-glb MOTION.fbx OUT.glb [--clip NAME]` writes that motion-only GLB. Purchased clips stay in `Games/_library/animations` and are referred to by path: find them with `python3 Games/_tools/animlib/find.py sword slash`. They are licensed files; never copy them into this repository, and never train a model on them.
- `forge retarget TARGET.glb SOURCE.glb [--out OUT.glb] [--clip NAME] [--no-lock-feet] [--max-wrist-bend DEG]` appends the clip to a separate copy of the target. Imported-target retarget bundles use the same exporter. The original scene, mesh primitives, materials, textures, weights, bind data and existing clips carry through. On a name collision the new clip receives a `_forge` suffix and the report gives its name. GLBs with relative external resources must be exported beside the target.
- `forge motion-check MODEL.glb --clip NAME [--max-wrist-bend DEG]` checks the skinned triangle mesh at every animation key and the midpoint of every interval. It reports the extreme edges and their times, the worst fraction of compressed or stretched edges, and the maximum distance between corresponding vertices at the two endpoints. Endpoint distance helps diagnose a loop seam on an in-place walk. The JSONL command is `{"cmd":"motion_check","path":"MODEL.glb","clip":"walk"}`.
- The retarget solver and the serialized GLB audit measure wrist bend from the elbow through the wrist to the middle knuckle. The default maximum is 120°. A failure identifies the clip, joint, angle, time and preceding zero-based key. `at_key: false` identifies an interval midpoint. Rigs without a recognized chain report `unavailable`. For a differently articulated character, supply a measured limit with `max_wrist_bend` in the recipe, `--max-wrist-bend` on the CLI, or `max_wrist_bend_deg` on JSONL requests. Pose plausibility and artistic intent still need in-game review.
- Retarget publication requires passing skeletal checks and a successful audit of the staged GLB. The deformation gate rejects nonfinite vertices, a frame with more than 1% of measured edges outside 0.3–3 times their rest length, or a single edge stretched over fourfold and lengthened by more than 6% of the character’s bounding-box diagonal. It skips rest edges shorter than 0.01% of that diagonal. Inspect foot contact, timing, interpenetration and acting on the textured character at gameplay speed.
- `animate` reads a JSON file of keys beside the recipe. Distances are metres, angles degrees and times seconds; +Y is up and the character faces −Z. Each key starts from the rest pose and may give:
  `time`; `root` (offset of the root joint) and `root_rotation` ([pitch about X, yaw about Y, roll about Z]); `rotate` (joint name → the same three angles from its rest rotation); `reach` (hand or foot joint → world position: the two bones above it bend to meet it, the joint keeps its world rotation, and the root moves toward a target that is out of reach); `look_at` (world point for the head, up to 70°); `balance: true` (shift the root so the weight sits over the reach targets near the floor); `from: "previous"` (start from the key before); `tween` (start from a blend of the neighbouring keys, 0 the one before and 1 the one after, −1 to 2 to overshoot); `ease` toward the next key (`smooth`, `linear`, `in`, `out`, `hold`).
  A joint that two neighbouring keys reach to the same place stays there on every frame between them. With `loop: true` the last frame repeats the first. `require motion_quality(node) <= 1cm` limits the worst reach error; the report adds `max_balance_error_m`, `pinned_frames` and `lowest_point_m`. See `examples/motion/hop.forge`.
- `model` gives `animate` a trained pose network. For each key the reach targets (and the hips, when the key has a `root`) go in and a whole body comes back: hip height, the lean of the spine, where the free arms hang and which way elbows and knees bend. The key's own `rotate` values are applied on top, and the reach targets are then met exactly as without a model. `"pose": "manual"` in a key skips the network. It needs a humanoid rig with recognisable joint names. `models/pose-open.fpm` was trained on the CMU motion capture library and the 100STYLE locomotion set (credits in `models/NOTICE.md`); on clips it had not seen, with both feet and both hands given, it places the other joints 5 to 6 cm from the recorded pose on average (14 to 18 cm for a fixed average pose). See `models/pose-open.report.json`, `training/pose/README.md` and `examples/motion/reach.forge`.
- `hold` expects the prop's origin at the middle of its grip and its long axis on +Z (a blade runs along +Z with its edge on −Y). The grip is laid across the palm using the hand's finger bones: along the knuckle line with +Z leaving on the index-finger side, the edge facing out past the fingers. `offset` and `rotation_degrees` adjust that in the prop's own frame. Without `curl`, the fingers close until their last bones rest on the surface of the grip; a `curl` from 0 to 1 sets it by hand. `support: true` treats the other hand as holding the grip at `support_offset` along +Z, and `lock: true` bends that arm so its palm meets it. The prop becomes a joint named `HeldProp` under the hand with its mesh skinned to it, so it is exported with the clip. The report gives `curl`, `grip_radius_m`, the nearest and farthest finger end from the grip's axis, `max_support_gap_before_m` and `max_support_gap_m` (which `motion_quality` checks), `min_prop_to_head_m` and `lowest_prop_point_m`. A hand without finger bones gets a grip placed from the forearm and a hint to adjust it by eye. An imported character keeps its texture colours in the held copy and the prop takes the colours of its materials.
- `foot_fix` finds the frames where a foot's skin is within `contact_height` of the floor (3% of the character's height unless given) and the ankle moves slower than `max_speed` (m/s; 0.6 heights per second unless given), holds the ankle at its mean position for that contact, and eases the correction in and out over `blend_frames`. The root moves only when the leg cannot reach. `in_place: true` is for a walk on the spot: every touching frame counts and the foot glides in a straight line at one speed. Humanoid feet are found by name; give `joints` for other rigs. `motion_quality` reports the remaining slip, with `max_slip_before_m`, `contact_intervals` and `max_root_pull_m`.
- `trajectory` reports `path_length_m`, `max_speed_mps`, `max_acceleration_mps2`, `jerk_rms_mps3` and sampled points `path_t_x_y_z` for one joint (the root when `joint` is omitted). `smooth` above 0 averages the path with its neighbours, up to 24 passes at 1, keeps both ends of a clip that does not loop, and re-poses the limb or moves the root to follow. It does not know about contacts: run `foot_fix` after smoothing a root or a foot.
- `ragdoll` plays the clip to `start`, then gives every skinned joint a box and its share of `mass`, joins them with cone limits of `swing` and `twist`, and lets them fall with the speed they had. The report gives `settled`, `final_speed_mps`, `fastest_joint`, `final_height_m` and `floor_penetration_m`, which `motion_quality` checks. See `examples/motion/knockdown.forge`.
- Reaching limbs (`animate` keys, `hold`, `foot_fix`) bend the way the body does: knees fold to the pelvis' own front whichever way the character faces, and a straight arm's elbow goes back, down and out from the chest. A limb that already bends keeps its side, except a knee found folding forwards, which is turned round. In a keys file, `"hint": {"LeftHand": [x, y, z]}` points that limb's elbow or knee at a world position (the joint needs a `reach` target in the same key), and `"soft": 0.05` makes every reaching limb in the key ease into full stretch over that fraction of its length: the limb never locks straight and the body starts to follow a far target sooner. `hold` uses a soft 5% for its supporting hand.
- `character_package(idle, walk, attack, name: "samurai", height: 178cm)` writes one folder holding a finished character for a game engine. The inputs are clip nodes on the same character with the same held prop (run `hold` on every clip, or on none); each node's name becomes the clip's name. The model is stood on the floor at `height`, clips made at another size of the same character (motion_match works at real height) are brought to scale, a clip whose last pose is within 8% of the height of its first is marked `loop` and its last fifth eased so it closes exactly, and every clip is checked against joint ranges. `in_place: true` takes steady travel out of every clip and reports it as `travel_m_per_s`. `run` writes `NODE.character/`: `NAME.glb` (standard glTF with skin, textures and every clip), `NAME.character.bin` with the same arrays as plain data, the texture files (base colour, normal, metallic-roughness from the imported model; a small palette image for a held prop), and `NAME.character.json` naming joints, clips, the humanoid bone map, file layout and, for each clip, every joint's position at its middle frame so an importer can prove it reproduced the character. What is shown and captured is the packaged character playing its clips one after another. Unreal imports the `.glb` directly; `engine/unity/` has an importer for Unity. Only the first material's textures are carried, and a character with no texture of its own is limited to 256 colours.
- `crowd_bake(idle, walk, attack, triangles: 2500, fps: 15, height: 178cm, name: "soldier")` bakes one character's clips into textures so a game can draw hundreds of copies with no skeletons. The inputs are clip nodes on the same character (retarget, motion_match, animate and so on); each node's name becomes the clip's name. The model is reduced to the triangle budget, and every vertex's position in every frame is stored in a texture that the engine's vertex shader reads. A clip whose last pose matches its first is marked `loop` and closed exactly; travel is taken out of every clip and reported as `travel_m_per_s` for the game to apply. If the character's texture is cut into too many islands to reduce cleanly (Tripo models are), colour is carried on the vertices instead and the report says `"colour": "vertex"`; it looks blotchy close up and is meant for small, distant units. `require motion_quality(node) <= 0.5mm` reads the largest error between the stored and the true positions. `run` writes `NODE.crowd/`: `NAME.crowd.json` (clips, sizes, how to decode), `NAME.glb` and `NAME.mesh.bin` (the reduced model with a second texture coordinate that finds each vertex's texel), `NAME.positions.f32` and `NAME.positions.png` (the same positions as raw floats and as a 16-bit image), `NAME.normals.png`, and the base colour image when the texture was kept. What is shown and captured is the reduced model as decoded from those textures, clips played one after another. `engine/unity/` has an importer and shader for Unity.
- `keep_clear(node, margin: 1cm)` keeps a humanoid's hands and wrists out of its own body through a clip. Clips performed by a slim actor put the arms inside a bulkier character's robe or armour; each frame it measures how far each hand, wrist and lower forearm sits inside the body sideways from the chest, and moves that arm outward by just enough, eased over neighbouring frames, elbow leading. It tests the arm itself (a radius from the forearm's length), not loose sleeves. Overlaps deeper than 14% of the height (crossed arms, a hand on the belly) are left as posed and counted in `left_too_deep_frames`. The report gives `max_overlap_before_m` with its time, `max_overlap_after_m` (what `require motion_quality(node) <= 1cm` reads), frames overlapping before and after, and `max_push_m`. Run it after `foot_fix` and before `hold`.
- `twist_spread(node, amount: 0.5)` shares the spin of each hand with its forearm through a whole clip, so the skin at the wrist is not wrung. Hands keep their position and direction exactly. `feet: true` adds the feet and shins; `joints: "A,B"` names other end joints. The report gives each joint's largest twist before and after and when it happens (`worst_time_s`). On a rig with one forearm bone the share shows at the elbow instead, so 0.5 is the default and 1 is rarely right.
- `motion_match(rig, index: "motion.fmm", route: "0,0 > 0,4 > 3,4", speed: 1.4)` walks a humanoid along a route by picking and joining clips from an indexed animation library. `route` is ground points in metres, x then z; the character starts at the first, facing the second (or `facing: 90deg`), and stops at the last. `speed` is metres per second. Narrow the clips with `kinds: "idle,walk,run,turn"` (the default; part of the catalog's kind), `packs: "Mobility"`, `words: "rifle"` (all must be in the clip id) and `exclude: "crouch"`. Optional: `duration` (fixed length instead of stopping `settle: 0.8s` after arrival), `blend: 0.3s`, `follow: 0.3` (how far a clip's own step and turn may be bent to stay on the route, 0 to 1) and `stickiness: 0.4` (how much cheaper another clip must be before leaving the current one). An imported character is used at its `height`. Each moment is scored on where the route goes over the next 0.7 s, the current speed, feet and hip height; the clip in play carries on unless another is clearly better. The report (`require motion_quality(node) <= 30cm` reads `goal_error_m`) lists every segment with its clip, time, reason and cost, plus `max_route_deviation_m`, `max_lag_m`, `mean_bend`, the clips considered by kind and the source files. It fails when the character ends more than 25 cm from the last point, which usually means the allowed clips cannot travel that way at that speed. Clips that step on the spot are never used, so a pack whose loops are all in-place versions can only supply starts, stops and turns. Follow with `foot_fix(node)`: joins and bending leave up to about 15 cm of foot slide, which it removes. Build the index once with `forge-ultimate motion-index CATALOG.json OUT.fmm`; keep it with the library, outside git.
- `capture animation ... follow: true` keeps the camera on a travelling character; without it the capture frames the whole path.
- `require pose_limits(node) <= 5deg` checks every frame of a humanoid clip against anatomical joint ranges and reports how far past a range the worst joint goes. Ranges are measured from where the bones point, not from the rig's rest pose, so a character modelled with its arms down is judged like one in a T-pose: knee and elbow fold 0 to 160° and a knee may not fold forwards; hip 120° forward, 35° back, 60° in or out; upper arm 145° forward to 85° back of the shoulder line; ankle 50° either way from its resting angle; spine 100° bend and 100° twist between hips and chest; neck 80°. The report lists, for each joint motion that goes more than 2° over, its value, range, time and frame (`findings`), with `frames_over` and a hint naming the worst. Twist about a bone's own length is not measured. A lunge or a splits can exceed these ranges on purpose; read the finding before changing the clip.
- `ragdoll` hinges knees and elbows so they fold one way only, and gives hips, shoulders, spine, neck, wrists and ankles cones sized to that body part; `swing` and `twist` apply to joints it does not recognise.
- `motion_physics` weighs the character from its skinned mesh and follows its centre of mass through the clip. Frames with no skin within `contact_height` of the floor (2% of the character's height unless given) are airborne. Between a takeoff and a landing the centre of mass is moved onto the arc gravity allows, and the whole body is turned about it so that its spin stays constant; both contact poses and the authored acting of every joint are kept. `correct: false` measures without editing, and `rotation: false` keeps the arc but leaves the spin alone. The air time is kept, so a hop authored to hang for too long rises higher: read `apex_rise_m` and `implied_gravity`, and shorten the air time if the jump should stay low. Airborne frames that touch the start or end of the clip have no arc to aim at and are reported as `unanchored_airborne_frames`.
- `follow_through` from 0 to 1 lets joints trail their authored rotation and overshoot before settling, up to 30° at 1. Joints that carry a floor contact, and both ends of a clip that does not loop, keep the authored pose; `blend_frames` sets how quickly a limb eases in and out of contact. `from` limits it to one joint and its descendants, such as a tail or the spine. Leave it off for hands that hold a two-handed weapon.
- `require motion_physics(node) <= 1cm` limits how far the centre of mass leaves its gravity arc. Its report gives each airborne interval (`takeoff_frame`, `landing_frame`, `air_time_s`, `apex_rise_m`, `implied_gravity`, deviation and spin variation before and after, `rotation_correction_deg`) and, for supported frames, `max_balance_error_m` with `unbalanced_frames` (the push the motion needs falls outside the contact area), `pulled_down_frames` (dropping faster than free fall) and `max_contact_slip_m`. An in-place walk cycle reports slip and imbalance by design. These numbers do not replace watching the clip on its character at gameplay speed.
- A `walk` or `crawl` gait keeps its lowest point on the floor in every frame.
- `forge diff BEFORE.forge AFTER.forge [--out DIR]` & `forge registry add | query`
- `forge anatomy parse-registry | audit-coverage | run | diff ...` (and standalone `forge_fana`): executes versioned `FANA_REGISTRY 0.1` & `FANA_RECIPE 0.1` polygon-free semantic anatomy & garment recipes — see [ANATOMY.md](ANATOMY.md).


## Architectural Ratios, Phyllotaxis & Dimensional Scaling

`.forge` provides exact classical, botanical, and Japanese `kiwari` carpentry ratios alongside dimension-checked `*` and `/` expressions:

- **Dimensionless Ratios:**
  - `PHI` / `ratio.phi` / `ratio.golden` ($\varphi = \frac{1 + \sqrt{5}}{2} \approx 1.61803398875$) and `INV_PHI` / `ratio.inv_phi` ($\varphi - 1 \approx 0.61803398875$)
  - `SILVER` / `ratio.silver` ($\delta_S = 1 + \sqrt{2} \approx 2.41421356237$) and `INV_SILVER` / `ratio.inv_silver` ($\sqrt{2} - 1 \approx 0.41421356237$)
  - `YAMATO` / `ratio.yamato` / `joinery.yamato` ($\sqrt{2} \approx 1.41421356237$ — traditional Japanese `sashigane` `ura-me` proportion)
  - `PI` / `ratio.pi` ($\pi \approx 3.14159265359$)
- **Botanical Divergence Angles (`angle` dimension):**
  - `GOLDEN_ANGLE` / `ratio.golden_angle` ($360^\circ / \varphi^2 \approx 137.507764^\circ$)
  - `SILVER_ANGLE` / `ratio.silver_angle` ($360^\circ / (1 + \sqrt{2}) \approx 149.116882^\circ$)
- **Standard Profiles (`length` dimension):** `profiles.yamato_beam` (`18cm` $\times$ `18cm * sqrt(2)` log-cut tie-beam), `profiles.golden_rect`, `profiles.silver_rect`.
- **Phyllotaxis Spiral Layout:** `phyllotaxis_array(node, count: N, spread: 8cm, divergence: GOLDEN_ANGLE, rise: 1cm, taper: 0.25)` (alias `golden_spiral(...)`) arranges `1..256` copies on a Vogel spiral $r_i = \text{spread}\sqrt{i + 0.5}$, $\theta_i = i \cdot \text{divergence}$.
- **Scope Rule:** Ratio constants are opt-in architectural, joinery, prop, and botanical design priors—never override measured character anatomy or calibrated reference evidence with idealized ratios.

## Universal Contour & Surface Relief (`contour_relief` / `surface_relief`)

`contour_relief(node, ...)` (alias `surface_relief(...)`) sculpts real 3D cross-sectional bolster lips, drafted margins, chamfers, flutes, moldings, and drapery folds onto any `.forge` mesh (including 12-triangle `box(...)` architectural walls via 10-pass crack-free corridor refinement):

- **Guide & Pattern Sources:**
  - `pattern: "running_bond" | "ashlar_courses" | "coffered_grid" | "shoji_frame" | "fluted_band" | "ogee_cornice" | "roof_tiles"` with `view: "front" | "back" | "left" | "right" | "top" | "bottom"`, `rows`, `cols`, `ratio` (e.g. `PHI`, `YAMATO`, `SILVER`), `depth`, `joint_width`, `bevel`, and `margin`.
  - `guides: "relief_guide.json"` for explicit calibrated 2D orthographic contours.
  - `from_reference: "plate.png"` to automatically extract closed interior stone/panel/scute cells (`discoverReferenceReliefGuide`).
- **Cross-Section Presets (`preset` / contour `kind`):**
  - *Closed plates (Voronoi/max shared-channel combiner via `adjacent_bolster: "auto"`):* `scute_plate` / `armor_plate` / `scute_bolster`, `ashlar_masonry` (recessed mortar + drafted margin + pitched stone boss), `chamfer_panel` / `timber_joinery` (45° linear bevels), `lap_course` (stepped roof tiles / clapboard / lamellar `kozane`), `quilted_pad`.
  - *Open curves & moldings:* `cloth_fold` (asymmetric heavy roll over tucked crease), `ogee_molding` (classical cyma recta S-curve cornice), `cove_flute` (concave column fluting), `v_carve` (chiseled V-groove), `leather_welt`, `seam_channel`.
- **CLI & JSONL Multi-Mesh Relief:** `forge-ultimate reference-relief MODEL.glb (--guide GUIDE.json | --auto-from IMAGE.png) --out OUT.glb [--mesh auto|NAME]` defaults to `--mesh auto`, projecting across all visible scene meshes (`exclude_meshes` + foreground occluder cliff masking); `forge-ultimate reference-relief-auto IMAGE.png --out GUIDE.json` extracts closed cell guides directly; `forge-ultimate reference-light-sweep MODEL.(glb|obj|forge)` verifies 3D relief in untextured Metal raking light.

## Layered Garments & Occluded Underbody Separation (`garment_panels` / `reference-garment`)

`garment_panels(node, guides: "garment_guide.json", material: "linen")` and CLI/JSONL `reference-garment` + `reference-garment-check` separate fused lower-garment silhouettes into distinct anatomical/trouser underbodies and independent two-sided hanging cloth panels:

- **`underbody` (Occluded Limb & Pelvis Continuation):** Excises fused skirt/tunic-to-thigh bridges while preserving detached belt accessories (such as nunchaku handles or chains) and `preserve_zones` (belt buckles, hip pouches), auto-fitting bloused trouser thigh tubes (`mid_billow_m`, `gather_above_knee_mm`) and a pelvic arch (`crotch_arch_y_m`) seamlessly into the character's waist and knee wraps.
- **`panels` (Semantic Boundary Roles & Real Underside Thickness):** Each traced polygon tags boundary segments as `attached` (conformal belt/pouch anchor), `slit` (vertical partings between panels), or `free_hem` (tagged `"cloth_cut_edge"` for `cloth-fray`), extrudes a watertight two-sided manifold shell (`thickness_mm`), applies a rest-vs-curl profile (`curl_side`, `curl_mm`, `point_curl_mm`) so slits reveal trousers behind via parallax, seeds **belt-pinch vertical flutes** (`pinch_folds`) and **thigh-catch diagonal folds** (`catch_folds`), and optionally attaches frayed hem strands (`fray`).
- **Articulated Knee-Lift & Slit Parallax Gate (`reference-garment-check`):** Renders untextured Metal ray-traced gray clay across rest Front, ¾ slit-parallax turn, and a pinned-belt XPBD lifted-knee pose (`--lift-side left|right --lift-angle DEG`), verifying topological independence, slit parallax ray delta, zero belt drift, and zero thigh penetration.

## Reference review commands

`forge-ultimate reference-agreement MODEL.glb --views VIEWS.json --out DIR [--against OLDER.glb]` and `forge-ultimate reference-coverage MODEL.glb --views VIEWS.json --out DIR` grade a finished model against its drawings without changing it. The views file and every reported number are described in [REFERENCE_REVIEW.md](REFERENCE_REVIEW.md).
