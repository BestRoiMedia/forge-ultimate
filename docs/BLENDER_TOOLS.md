# Blender-Parity Polygonal, Retopology & Surface Tools (`forge-ultimate`)

All Phase 0 (Editable Polygonal Foundation), Phase 1 (Shape Quality & Retopology), and Phase 2 (Surface, Sculpting, UV, Baking & Line-Art) tools in `forge-ultimate` are **100% clean-room C++20 implementations** derived strictly from published academic geometry-processing papers and permissive libraries (zero GPL code).

Every tool exposes **three entry points**:
1. **CLI command** (`forge-ultimate <command> ...`)
2. **`.forge` recipe operation** (compiled via `Language.cpp` & `Recipe.cpp` with matching `require` gates)
3. **JSON-lines agent session verb** (`{"cmd": "<verb>", ...}`)

Every report includes measured metrics, `visual_approval: false`, `hint`, and `next_actions`. When a gate fails (`ok == false`), CLI commands exit with code `2` and leave any pre-existing output `.glb` untouched.

---

## Clean-Room Academic References

| Tool / Subsystem | Published Paper / Clean-Room Method |
|---|---|
| `ForgeMesh` polygonal topology & multi-domain attributes | Weiler (1985), *Edge-Based Data Structures for Solid Modeling in Curved-Surface Environments* (Radial-Edge); Botsch et al. (2010), *Polygon Mesh Processing*. |
| `mesh-analyze` self-intersections & wall thickness | Möller (1997), *A Fast Triangle-Triangle Intersection Test*; surface-normal ray thickness over midpoint-split AABB BVH. |
| `remesh --voxel` | Gibson (1998), *Constrained Elastic Surface Nets: Generating Smooth Surfaces from Binary Segmented Data*; narrow-band signed distance & BVH surface reprojection. |
| `remesh --quad` | Jakob, Tarini, Panozzo & Sorkine-Hornung (2015), *Instant Field-Aligned Meshes* (ACM TOG, 4-RoSy cross-field smoothing) combined with skeletal joint-plane loop alignment. |
| `subdivide --smooth` | Catmull & Clark (1978), *Recursively Generated B-Spline Surfaces on Arbitrary Topological Meshes*; Loop (1987); DeRose, Kass & Truong (1998), *Subdivision Surfaces in Character Animation* (semi-sharp edge creases & multiresolution base displacements). |
| `bevel` | Trickey (2014), *Mesh Beveling* — corner offset miter solver with superellipse profile interpolation, overlap clamping, and area-squared face-weighted corner normals. |
| `solidify` | Dihedral miter-compensated shell offsetting ($1/\cos\theta$ corner compensation) with closed quad boundary rims. |
| `shrinkwrap` | BVH closest-point, bidirectional vertex-normal ray projection, and target-normal surface clamping. |
| `smooth` | Taubin (1995), *A Signal Processing Approach to Fair Surface Design* ($\lambda/\mu$ non-shrinking filter). |
| `corrective-smooth` | Mancewicz, Derksen, Rijpkema & Wilson (2014), *Delta Mush: Smoothing Deformations While Preserving Detail*; Le & Lewis (2019), *Direct Delta Mush Skinning and Variants* (ACM TOG). |
| `deform` (`lattice`, `surface`, `mesh`, `laplacian`) | Sederberg & Parry (1986), *Free-Form Deformation of Solid Geometric Models* (Bernstein FFD); triangle barycentric + normal-height surface binding; Ju, Schaefer & Warren (2005), *Mean Value Coordinates for Closed Triangular Meshes*; Sorkine et al. (2004), *Laplacian Surface Editing* (Conjugate Gradient normal equations). |
| `skin-mesh` | Ji, Liu & Wang (2010), *B-Mesh*; Bærentzen, Abdrashitov & Singh (2012), *Converting Skeletal Structures to Quad Dominant Meshes* — $C^2$ polynomial smooth-union skeletal field + Surface-Nets pure-quad cage + Catmull-Clark smooth subdivision + automatic glTF skeleton & skin weights. |
| `sculpt` goal operators & Kelvinlet grab | Botsch & Sorkine (2008), *On Linear Variational Surface Deformation Methods*; de Goes & James (2017), *Regularized Kelvinlets: Sculpting Brushes based on Fundamental Solutions of Elasticity* (ACM TOG); Rusinkiewicz (2004), *Estimating Curvatures and Their Derivatives on Triangle Meshes* (cavity masking). |
| `uv-seams`, `unwrap` (`lscm`, `slim`), & `uv-pack` | Lévy, Petitjean, Ray & Maillot (2002), *Least Squares Conformal Maps for Automatic Texture Atlas Generation* (ACM SIGGRAPH, normal-cone chart segmentation + LSCM); Rabinovich, Poranne, Panozzo & Sorkine-Hornung (2017), *Scalable Locally Injective Maps* (SLIM, ACM TOG); Sander, Snyder, Gortler & Hoppe (2001), *Texture Mapping Progressive Meshes* ($L^2$ stretch metric). |
| `bake` selected-to-active cage baker | Mikkelsen (2008), *Simulation of Wrinkled Surfaces Revisited* (MikkTSpace full $90^\circ$ hemisphere tangent-space normals, zero $60^\circ$ cap) + smooth-normal penetration-clamped extrusion cage + BVH ray-casting across 8 map types. |
| `normals` weighted split normals | Jin, Lewis & West (2005), *A Comparison of Algorithms for Vertex Normal Computation* ($\text{area}^2 \times \text{corner angle}$ weighting with sharp-crease fan splitting). |
| `data-transfer` & `dirt` pass | Barycentric BVH surface/ray attribute projection + glTF skin hierarchy transfer; discrete mean-curvature ("pointiness") + cosine-weighted Hammersley AO cavity/wear shading. |
| `line-art` 3D stroke renderer & sheet grader | Saito & Takahashi (1990), *Comprehensible Rendering of 3-D Shapes* (silhouette, crease, part-border & intersection strokes); Felzenszwalb & Huttenlocher (2012), *Distance Transforms of Sampled Functions* (exact $O(WH)$ Euclidean Distance Transform bidirectional Chamfer grade). |

---

## Phase 0 — Editable Polygonal Mesh, Selection, Topology Ops, Clean & Analyze

### 1. `mesh-roundtrip` — Lossless Multi-Layer GLB Bridge
Loads every mesh primitive in a `.glb` into `ForgeMesh` (UVs, normals, tangents, vertex colors, materials, textures, skeletons, skin weights, animations, and `extras`), builds radial-edge topology, and writes back a `.glb` with deterministic SHA-256 verification. GLB itself stores triangles only: quads, n-gons and Forge attributes travel in the side file described next.

### 1a. `NAME.forgemesh` — what GLB cannot hold (ZBrush plan P0, 29 Nov 2026)
Every `ForgeScene::saveGLB` also writes `NAME.forgemesh` beside `NAME.glb` for each layer that holds something a GLB would lose: quads and n-gons, edge creases, float masks (`point:sculpt_mask`), `point:multires_disp`, face strings, any custom attribute, and double-precision positions. `ForgeScene::loadGLB` restores those layers exactly, so a remesh followed by a separate `subdivide` call now starts from quads, not triangles. Code: `src/blender/ForgeMeshFile.cpp`; test: `forge_mesh_file_contract`.
- **Safety:** each stored layer keeps a fingerprint of the triangles its GLB holds. If anything else rewrites the GLB, the fingerprint no longer matches and the layer loads from the GLB as before. The GLB bytes are identical with or without the side file. A triangle-only save removes an old side file of the same name.
- **Staged saves:** CLI commands write `OUT.staged.glb` and rename it; the side file is written as `OUT.forgemesh` directly.
- **Check it:** `forge-ultimate mesh-file IN.glb` lists each stored layer, its quads, the attributes kept, and whether it still matches the GLB.
- **Off switch:** `FORGE_MESH_FILE=0`. Ship and hand off the GLB only; the side file is Forge's working copy.
- Tools that write GLB through their own writers (for example `skin-mesh`, `game-weight`) do not write a side file yet.
- **Session verb:** `{"cmd": "mesh_roundtrip", "in": "IN.glb", "out": "OUT.glb"}`

### 2. `select` — Named Region Selection (`region:<name>`)
Stores reusable boolean masks on `point`, `edge`, or `face` domains (converting automatically across domains when downstream tools consume them).

```bash
forge-ultimate select IN.glb OUT.glb --name REGION --by MODE [--mesh PART] [--domain point|edge|face] \
  [--box x0,y0,z0,x1,y1,z1] [--center x,y,z --radius-m R] [--view front --outline x0,y0,... --views views.json] \
  [--material MAT] [--attribute ATTR --min A --max B] [--angle-deg 35] [--seed 0 --rings 3] \
  [--from V0 --to V1] [--joint LeftForeArm --radius-m 0.08] [--picture selected.png] [--report select.json]
```
- **Supported `--by` modes:** `box`, `sphere`, `outline` (with `--view` & `--views`), `material`, `attribute`, `edge_angle`, `boundary`, `non_manifold`, `loop`, `ring`, `island`, `shortest_path`, `mirror`, `grow`, `shrink`, `joint_distance`.
- **Recipe op:** `s = mesh_select(src, name: "cap", by: "box", bounds: [-1m, 0.2m, -1m, 1m, 1m, 1m], domain: "face")`
- **Session verb:** `{"cmd": "mesh_select", "in": "IN.glb", "out": "OUT.glb", "name": "cap", "by": "boundary"}`

### 3. `mesh-ops` (`mesh-edit`) — Polygonal Topology Operators
```bash
forge-ultimate mesh-ops IN.glb OUT.glb --op OP [--mesh PART] [--region REG] \
  [--distance-mm 12] [--inset-mm 4 --depth-mm 2] [--cuts 2 --axis y] [--max-edges 16] \
  [--angle-deg 30] [--plane 0,1,0,0.5] [--pictures dir] [--report ops.json]
```
- **Supported `--op` values:** `extrude_faces`, `inset`, `loop_cut`, `bridge`, `fill_hole`, `grid_fill`, `dissolve`, `tris_to_quads`, `edge_collapse`, `knife`, `bisect`, `symmetrize`.
- **Recipe ops:** `extrude_faces`, `inset_faces`, `loop_cut`, `bridge_loops`, `fill_holes`, `dissolve_region`, `tris_to_quads`, `knife_project`, `bisect_mesh`, `symmetrize_mesh`.
- **Session verb:** `{"cmd": "mesh_ops", "in": "IN.glb", "out": "OUT.glb", "op": "extrude_faces", "region": "cap", "distance_mm": 15}`

### 4. `mesh-clean` & `mesh-analyze` — Repair & Geometric Audit
```bash
forge-ultimate mesh-clean IN.glb OUT.glb [--weld-mm 0.05] [--fill-holes 16] [--min-island-faces 4] [--pictures dir]
forge-ultimate mesh-analyze MODEL.glb [--thin-mm 2.0] [--sharp-deg 35] [--overhang-deg 45] [--strict] [--pictures dir]
```
- Reports `non_manifold_edges`, `boundary_edges`, `self_intersecting_faces`, `min_wall_thickness_mm`, `thin_wall_face_share`, `zero_area_faces`, and heat-map PNGs (`wall-thickness.png`, `self-intersections.png`). `--strict` exits `2` on non-manifold or self-intersecting geometry.
- **Recipe op & `require` gates:**
  ```forge
  cleaned = mesh_clean(raw, weld_distance: 0.1mm, max_edges: 16)
  require self_intersections(cleaned) <= 0
  require non_manifold_edges(cleaned) <= 0
  require thin_walls(cleaned, min_thickness: 2mm) <= 0.02
  ```

---

## Phase 1 — Shape Quality, Retopology, Subdivision, Bevel, Deform & Skin Mesh

### 5. `remesh` — Voxel Surface-Nets & Joint-Aligned Quad Retopology
```bash
# Clean watertight all-quad Surface-Nets voxel remesh:
forge-ultimate remesh IN.glb OUT.glb --voxel 8 [--max-deviation-mm 5] [--pictures dir]

# Joint-aligned 4-RoSy quad retopology (places circumferential edge loops around limb joints):
forge-ultimate remesh IN.glb OUT.glb --quad 14 [--quads 12000] [--max-deviation-mm 6] [--pictures dir]
```
- Reprojects UVs, vertex colors, materials, and 4-bone skin weights from the source surface, and reports `quad_share`, `irregular_vertex_count`, `hausdorff_max_mm`, and `joint_edge_loops`.
- **Grid (fixed 29 Nov 2026):** the grid used to stop at 260 cells per axis while keeping the voxel size, so anything past 260 voxels was cut off (the an armored character's body layer ended at 1.026 m at 4 mm). It now stores only the cells near the surface (one bit per cell plus 8 bytes per surface cell), so it is never clamped; only past 2^31 cells does the voxel grow. Every report has `voxel_grid`: `voxel_mm_requested`, `voxel_mm_used`, `voxel_coarsened`, `grid`, `band_cells`, `threads`. Distance, smoothing and deviation run on all cores (`FORGE_THREADS=1` for serial; output is identical). ReferenceCharacter 60k at 8 mm: 2.0 s → 0.44 s.
- **Recipe ops & `require` gates:**
  ```forge
  q = quad_remesh(body, edge_length: 14mm)
  require remesh_deviation(q) <= 4mm
  require non_quad_share(q) <= 0.05
  ```

### 6. `subdivide` — Catmull-Clark & Loop Smooth Subdivision (+ Creases & Multires)
```bash
forge-ultimate subdivide IN.glb OUT.glb --smooth --levels 2 [--scheme catmull-clark|loop] \
  [--crease 0.0] [--crease-region sharp_rim] [--multires] [--pictures dir]
```
- **Recipe op:** `smooth_hi = subdivide_smooth(cage, levels: 2, scheme: "catmull-clark", crease_region: "rim", multires: true)`

### 7. `bevel` — Superellipse Per-Edge Bevel
```bash
forge-ultimate bevel IN.glb OUT.glb [--region sharp_edges | --angle-deg 32] \
  --width-mm 2.5 --segments 2 [--profile 0.5] [--no-clamp] [--no-harden-normals] [--pictures dir]
```
- `--profile`: `0.5` circular fillet, `1.0` flat chamfer, `0.15` concave cove. `clamp_overlap` prevents self-crossing on narrow corners; `harden_normals` writes area-weighted face normals onto adjacent flat faces.
- **Recipe op:** `b = bevel_edges(plate, degrees: 35deg, width: 2.5mm, segments: 2, shape: 0.5)`

### 8. `solidify`, `shrinkwrap`, `weld` — Layered Armor, Straps & Garments
```bash
forge-ultimate solidify IN.glb OUT.glb --thickness-mm 3.0 [--offset -1.0] [--region panel] [--pictures dir]
forge-ultimate shrinkwrap IN.glb OUT.glb --target body [--mode nearest_surface|project_normal|target_normal] --offset-mm 0.8 [--pictures dir]
forge-ultimate weld IN.glb OUT.glb --distance-mm 0.1 [--boundary-only] [--pictures dir]
```
- **Recipe ops:** `solidify(s, thickness: 3mm)`, `shrinkwrap(belt, target: body, offset: 0.8mm)`, `weld_vertices(s, weld_distance: 0.1mm)`.

### 9. `smooth` & `corrective-smooth` — Taubin Filter & Direct Delta Mush
```bash
forge-ultimate smooth IN.glb OUT.glb --iterations 10 [--region area] [--pictures dir]
forge-ultimate corrective-smooth RIGGED.glb OUT.glb --iterations 16 --strength 1.0 [--pictures dir]
```
- `corrective-smooth` evaluates Mancewicz et al. (2014) Delta Mush across posed animations and applies Direct Delta Mush (Le & Lewis 2019) skin-weight & `Half*` helper-bone bulge refinement while keeping overlying garment layers locked to the body. Reports before/after `edge_stretch_99th` and `joint_that_pinches_the_body_most`.
- **Recipe ops:** `smooth_mesh(m, iterations: 10, preserve_volume: true)`, `corrective_smooth(posed, target: rest, iterations: 16)`.

### 10. `deform` — Lattice FFD, Surface Deform, Mean-Value Cage & Laplacian Editing
```bash
forge-ultimate deform IN.glb OUT.glb --mode lattice --taper -0.15 --twist-deg 20 [--pictures dir]
forge-ultimate deform IN.glb OUT.glb --mode surface --rest-target body_rest.glb --posed-target body_posed.glb
forge-ultimate deform IN.glb OUT.glb --mode mesh --rest-target cage_rest.glb --posed-target cage_posed.glb
forge-ultimate deform IN.glb OUT.glb --mode laplacian --handle-region head_top --offset-m 0.03,0.02,0.0
```
- **Recipe ops:** `lattice_deform`, `surface_deform`, `laplacian_deform`.

### 11. `skin-mesh` — Skeleton-Graph & Station-Curve All-Quad Skin Builder
Builds a watertight **100% pure-quad** Catmull-Clark organic mesh plus a matching glTF skeleton, smooth 4-bone skin weights, and procedural walk/idle/pose animations from either an explicit joint-radius graph (`nodes` + `edges`) or a `reference-loft` station spec (such as `donkey-loft.json`).

```bash
forge-ultimate skin-mesh SPEC.json OUT.glb [--subdivide 2] [--no-rig] [--pictures dir] [--report skin.json]
```
- **Recipe op:** `creature = skin_mesh(spec: "donkey-loft.json", levels: 2)`

---

## Phase 2 — Surface: Declarative Sculpting, Seams/SLIM UVs, Selected-to-Active Baking, Normals, Data Transfer, Procedural Materials & Line-Art

### 12. `sculpt` — 10 Declarative Sculpt Goal Operators & Sheet-Driven Detail Sculpting
```bash
# Sheet-driven drawn-line crease & band sculpting (works on both unrigged and skinned multi-layer GLBs!):
forge-ultimate sculpt IN.glb OUT.glb --from-sheet views.json [--target-mm 4.2] [--detail-mm 2.8] [--pictures dir] [--report sculpt.json]

# Region / 3D-curve / 2D-view goal sculpting:
forge-ultimate sculpt IN.glb OUT.glb --op raise|lower|crease|inflate|deflate|flatten|pinch|smooth|move|boundary_bend|trim|mask_from \
  [--region REG] [--along-3d x0,y0,z0,x1,y1,z1] [--view front --line x0,y0,... --views views.json] \
  [--target-mm 4.0] [--falloff-mm 10.0] [--detail-mm 3.5] [--move-m 0,0.02,0] [--mask-mode cavity|boundary|color] [--pictures dir]
```
- Updates `multires_disp` when subdividing with `--multires`, preserves UVs, textures, `JOINTS_0`/`WEIGHTS_0` skinning, and rig joint closures, and verifies `spill_outside_region_mm == 0`.
- **Recipe op:** `s = sculpt_goal(mesh, goal: "raise", region: "brow", amount: 4mm, falloff: 12mm)` or `s = sculpt_goal(mesh, from_sheet: "views.json", amount: 4.2mm)`
- **Session verb:** `{"cmd": "sculpt", "in": "IN.glb", "out": "OUT.glb", "from_sheet": "views.json"}`

### 13. `uv-seams`, `unwrap`, & `uv-pack` — Hidden-Camera Seams, SLIM/LSCM & Multi-Density UDIM Packing
> 29 Nov 2026: `unwrap` keeps quads and n-gons, rescues folded charts (Tutte + SLIM, split-and-retry) instead of shredding them with xatlas, and merges tiny islands. See ZBRUSH_TOOLS.md "Imperfect sources".
```bash
forge-ultimate uv-seams IN.glb OUT.glb [--angle-deg 55] [--plan plan.json --views views.json] [--no-hidden-bias] [--pictures dir]
forge-ultimate unwrap IN.glb OUT.glb [--method slim|lscm|smart_project|follow_active_quads|xatlas] [--iterations 8] [--max-stretch 1.5] [--pictures dir]
forge-ultimate uv-pack IN.glb OUT.glb [--size 2048] [--margin-px 8] [--udim 1] [--density head=2.0 --density cloth=0.75] [--pictures dir]
```
- Routes seams away from the `+Z` front/three-quarter game camera and along sharp borders / `kept_clear` parting lines, guarantees `flipped_uv_triangles == 0`, scales islands by per-part texel density multipliers, and supports multi-tile UDIMs (`1001, 1002, ...`).
- **Recipe ops & `require` gates:**
  ```forge
  seams = uv_seams(body, degrees: 55deg, hidden_bias: true)
  unwrapped = uv_unwrap(seams, method: "slim", iterations: 8)
  packed = uv_pack(unwrapped, resolution: 2048, margin_px: 8, udim_tiles: 1)
  require visible_seam_share(seams) <= 0.45
  require uv_stretch(unwrapped) <= 1.35
  ```
- **Session verbs:** `uv_seams`, `unwrap`, `uv_pack`.

### 14. `bake` — Selected-to-Active Cage & BVH Ray-Cast Baker (8 Maps, No 60° Cap)
```bash
forge-ultimate bake LOW.glb OUT.glb --high HIGH.glb [--cage CAGE.glb] \
  [--cage-extrude-mm 14] [--max-ray-mm 40] [--size 2048] [--margin-px 12] [--ao-samples 24] \
  [--maps normal,ao,curvature,thickness,position,height,material_id,color] \
  [--max-miss-pct 1.0] [--out-dir baked_maps] [--report bake.json]
```
- Extrudes a welded smooth-normal cage (automatically clamping opposite-wall self-penetrations in tight armpit/finger gaps), casts front-facing BVH rays into `HIGH.glb`, encodes full $90^\circ$ MikkTSpace tangent normals (**no $60^\circ$ slope cap**), dilates UV gutters by `--margin-px`, embeds `normalTexture` / `occlusionTexture` / `baseColorTexture` into `OUT.glb`, and writes standalone `.png` maps + normal-mapped low-poly vs high-poly comparison renders.
- **Recipe op & `require` gate:**
  ```forge
  baked = bake_maps(low_packed, target: high_sculpted, resolution: 2048, margin_px: 12, cage_extrude: 14mm, max_ray: 40mm, maps: "normal,ao,curvature")
  require bake_ray_misses(baked) <= 0.01
  ```
- **Session verb:** `{"cmd": "bake", "in": "LOW.glb", "out": "OUT.glb", "high": "HIGH.glb", "maps": ["normal", "ao", "curvature"]}`

### 15. `normals` — Area/Angle Weighted Split Normals & Normal Edit
```bash
forge-ultimate normals IN.glb OUT.glb [--mode area_angle|area|angle|radial|directional] \
  [--sharp-deg 42] [--sharp-region sharp_rim] [--dir 0,1,0] [--pictures dir] [--report normals.json]
```
- Splits shading fans cleanly across sharp edges while keeping beveled flat plates crisp (`area^2 * angle` weighting) or steering foliage/stylized normals (`radial` / `directional`), locking `custom_normals_locked` for GLB export.
- **Recipe op:** `n = weighted_normals(plate, mode: "area_angle", degrees: 42deg)`
- **Session verb:** `normals`

### 16. `data-transfer` — Cross-Mesh Attribute & Rig Skinning Transfer
```bash
forge-ultimate data-transfer TARGET.glb OUT.glb --from SOURCE.glb \
  [--mode nearest_surface|ray_normal|topology] [--attributes weights,color,uv,normals,regions] \
  [--max-distance-mm 50] [--blend 1.0] [--pictures dir] [--report transfer.json]
```
- Projects `JOINTS_0`/`WEIGHTS_0` (automatically carrying the glTF `skins` hierarchy onto unrigged remeshed targets and re-normalizing top-4 weights to `1.0`), vertex colors, UVs, normals, and `region:*` masks across meshes of different topology.
- **Recipe op:** `dt = data_transfer(remeshed, target: source_mesh, mode: "nearest_surface", attributes: "color,uv,normals,regions")`
- **Session verb:** `data_transfer`

### 17. Procedural `material {}` Patterns & `dirt` Cavity/Wear Pass
- **New `material {}` procedural `pattern` kinds (`Materials.cpp` / `Baker.mm` / `Atmosphere.mm`):**
  `"voronoi"`, `"wave"`, `"brick"`, `"fbm"`, `"ridged"`, `"gradient"`, `"ao"`, `"pointiness"` (alongside `"wood"`, `"metal"`, `"stone"`, `"woven"`, `"paper"`, `"dirt"`, `"damascus"`, `"scales"`, `"hammered"`, `"ashlar"`, `"lacquer"`, `"skin"`, `"cornea"`, `"hair"`).
- **Standalone / Recipe `dirt` cavity & edge-wear pass:**
  ```bash
  forge-ultimate dirt IN.glb OUT.glb [--cavity 0.48] [--wear 0.22] [--ao-samples 16] [--ao-radius-mm 65] [--pictures dir]
  ```
  - **Recipe op:** `weathered = dirt_pass(mesh, cavity: 0.48, wear: 0.22, ao_samples: 16, radius: 65mm)`
  - **Session verb:** `dirt`

### 18. `line-art` — 3D Feature-Stroke Renderer & Exact EDT Chamfer Sheet Grader
```bash
forge-ultimate line-art MODEL.glb [--views views.json] [--crease-deg 34] [--tolerance-px 6] \
  [--max-chamfer-px 3.0] [--out lineart_dir] [--report lineart.json]
```
- Extracts crisp 3D silhouettes, sharp creases, material/part borders, and mesh-to-mesh intersection strokes per view, computes exact $O(WH)$ Euclidean Distance Transform bidirectional Chamfer distance (`drawing_to_model_chamfer_px`, `model_to_drawing_chamfer_px`, `symmetric_chamfer_px`, `line_f1_score`), and ranks localized $8 \times 8$ `top_fault_tiles` (`missing_drawn_lines` vs `unexplained_model_lines`).
- **Recipe `require` gate:** `require line_art_chamfer(model, views: "views.json") <= 3.0`
- **Session verb:** `{"cmd": "line_art", "in": "MODEL.glb", "views_path": "views.json", "out_dir": "lineart_dir"}`

---

## Phase 3 — Rig: Bone-Heat Weights, Weight Editing, Declarative Constraints + Unity Export, PSD Corrective Blendshapes, Modular Metarigs & Skeleton Edits

### 19. `weights` — Cotangent-Laplacian Bone-Heat Solver & Rule-Driven Skin Weight Ops
```bash
# Baran & Popović (2007) cotangent-Laplacian bone-heat solver with BVH line-of-sight occlusion,
# parting-seam (`forge_joint_closures` / contralateral limb) leak protection, and X-mirror:
forge-ultimate weights IN.glb OUT.glb --heat [--force-heat] [--no-mirror] [--max-influences 4] \
  [--rings 2] [--max-stretch 2.4] [--pictures dir] [--report heat.json]

# Rule-driven weight editing (`normalize`, `limit`, `clean`, `smooth`, `mirror`, `proximity`, `gradient`):
forge-ultimate weights IN.glb OUT.glb --op normalize|limit|clean|smooth|mirror|proximity|gradient \
  [--region REG] [--joint J] [--from TARGET.glb] [--max-influences 4] [--threshold 0.01] \
  [--rings 3] [--strength 0.65] [--min-mm 5 --max-mm 80] [--axis x|y|z --from-m 0.2 --to-m 1.1] \
  [--max-stretch 2.5] [--max-unweighted 0] [--pictures dir] [--report weights.json]
```
- Evaluates `trial_each_joint` calisthenics before and after (`stretch_99th_before` vs `stretch_99th_after`, `stretch_by_joint_after`, `unweighted_vertices`, `max_weight_sum_error`, `parting_seam_leaks`), locks rigid dorsal armor shells (`Spine1`) when `--force-heat` is omitted, and propagates updated `body` weights onto overlying non-rigid resting-cloth/strap layers.
- **Recipe ops & `require` gates:**
  ```forge
  hw = heat_weights(rigged, mirror_x: true, rings: 2)
  sm = weight_edit(hw, mode: "smooth", rings: 3, strength: 0.55)
  require unweighted_vertices(hw) <= 0
  require joint_stretch(sm) <= 2.4
  ```
- **Session verb:** `{"cmd": "weights", "in": "IN.glb", "out": "OUT.glb", "heat": true}`

### 20. `constraints` — 8 Declarative Rig Constraint Families + Engine Package Round-Trip
```bash
forge-ultimate constraints IN.glb OUT.glb --spec CONSTRAINTS.json [--no-bake] [--max-error-mm 5.0] [--pictures dir] [--report constraints.json]

# Single-rule inline shorthand:
forge-ultimate constraints IN.glb OUT.glb --type copy_rotation|copy_location|limit_rotation|damped_track|stretch_to|ik|spline_ik|child_of|transform_remap \
  --bone BONE [--target TGT] [--target-pos x,y,z] [--pole-pos x,y,z] [--chain-length 2] \
  [--axes xyz] [--track-axis +Z] [--min-deg -30,-45,-20 --max-deg 30,45,20] [--influence 1.0] [--scale 0.5]
```
- Includes Buss & Kim (2005) Selectively Damped Least Squares (`ik`) with pole-vector twist control and Catmull-Rom `spline_ik` for tails, spines, and tentacles.
- Evaluates across every animation frame, optionally bakes solved poses into glTF keyframe tracks, persists `asset.extras.forge_constraints` in GLB, exports `manifest["constraints"]` in `character_package` (`.character.json`), and maps directly onto `ForgeRigConstraints.cs` in Unity (`engine/unity/Editor/ForgeCharacterImporter.cs`).
- **Recipe op & `require` gate:**
  ```forge
  cst = rig_constraints(walk_clip, spec: "constraints.json")
  require constraint_error(cst) <= 5mm
  ```
- **Session verb:** `constraints`

### 21. `corrective-shapes` — Pose-Space Deformation (PSD) Joint Blendshapes
```bash
forge-ultimate corrective-shapes IN.glb OUT.glb [--bend-deg 75] [--delta-mm 0.4] [--iterations 14] \
  [--joints LeftForeArm,RightForeArm,LeftLeg,RightLeg] [--pictures dir] [--report psd.json]
```
- Evaluates Kavan et al. (2007) Dual-Quaternion Skinning (`SO(3)` volume-preserving) + Delta-Mush inner-crease relief at extreme joint bends, inverts each vertex's `3x3` Linear Blend Skinning Jacobian (Lewis, Cordner & Fong 2000) to author rest-space glTF morph `targets`, records `asset.extras.forge_shape_drivers`, and writes pose-angle-driven morph `weights` animation channels across embedded clips.
- **Recipe op:** `psd = corrective_shapes(rigged, degrees: 75deg, iterations: 14)`
- **Session verb:** `corrective_shapes`

### 22. `rig-template` — Modular Metarigs (`human`, `quadruped`, `bird`)
```bash
forge-ultimate rig-template IN.glb OUT.glb [--archetype human|quadruped|bird|auto] [--guides guides.json] \
  [--no-fingers] [--no-twist] [--no-jaw] [--no-heat] [--pictures dir] [--report template.json]
```
- **`human`:** Fits full humanoid skeleton plus **`Jaw`**, **`SpineTwist` / `NeckTwist` / `LeftForeArmTwist` / `RightForeArmTwist`** helper twist-share bones (with `copy_rotation` constraints), and **`LeftThumb1..3` / `RightThumb1..3` oblique CMC roll axes** (`45°` palmar-abduction frame), generating `trial_walk`, `trial_jaw_thumb`, and `trial_each_joint` clips.
- **`quadruped`:** Fits full 4-limb `Pelvis -> Spine1..2 -> Neck1..2 -> Head -> Jaw + LeftEar/RightEar`, `Tail1..3`, forelimbs (`Scapula -> Humerus -> Radius -> Carpus -> FrontHoof`), and hindlimbs (`Femur -> Tibia -> Hock -> HindHoof`), automatically aligning to `+Z` or `+X` facing meshes and synthesizing a 4-beat lateral `trial_walk` + `trial_each_joint`.
- **`bird`:** Fits bipedal legs + 3-segment folding wings (`Humerus -> Ulna -> Carpometacarpus`) + `Tail1..2` + `Jaw`.
- **Recipe op:** `rigged = rig_template("donkey.glb", archetype: "quadruped")` or `rigged = rig_template(mesh_node, archetype: "human")`
- **Session verb:** `rig_template`

### 23. `skeleton` — Armature Roll, Subdivision, Symmetry & Side-Naming Edits
```bash
forge-ultimate skeleton IN.glb OUT.glb --op roll|subdivide|symmetrize|align|rename_sides \
  [--bone LeftArm] [--cuts 1] [--bend-axis x|y|z] [--pictures dir] [--report skeleton.json]
```
- Recomputes orthonormal bone roll frames (`+Y` along bone, consistent hinge axis), splits bones into multi-segment twist/bend chains while linearly partitioning vertex weights (`0` unweighted vertices), mirrors `+X -> -X` joints & skin weights, and normalizes `.L`/`.R` or `_L`/`_R` names to `Left*`/`Right*` while updating `inverseBindMatrices`.
- **Recipe op:** `sk = skeleton_edit(rigged, mode: "roll", axis: "x")`
- **Session verb:** `skeleton`

---

## Phase 4 — Motion & Simulation: F-Curves, Clip Filtering, NLA Layers, Mirror Clip + Pose Library, XPBD Cloth, Hair Rods & Simulation Baker

### 24. `curves` — Cubic Hermite/Bezier F-Curve Fitting, Key Edits & Lossless-Within-Tolerance Re-Bake
```bash
forge-ultimate curves IN.glb OUT.glb [--clip NAME] [--rot-deg 0.75] [--pos-mm 1.5] \
  [--hold-at 0.4 --hold-s 0.12] [--scale-time 1.0] [--export-curves walk.curves.json] \
  [--max-error-deg 1.0] [--pictures dir] [--report curves.json]
```
- Fits recursive cubic Hermite/Bezier F-curves (Schneider 1990) in `SO(3)` log-quaternion space and root translation within `--rot-deg` / `--pos-mm`, supports declarative timing edits (`hold`, `scale_time`, `offset`), exports `.curves.json`, and re-bakes uniform glTF frames as playback truth.
- **Recipe op & `require` gate:**
  ```forge
  crv = clip_curves(walk, degrees: 0.75deg, pos_tol: 1.5mm, hold_at: 0.4s, hold_duration: 0.1s)
  require sim_decode_error(crv) <= 2mm
  ```
- **Session verb:** `curves`

### 25. `clip-filter` — Euler/Hemisphere Flip Fix, Zero-Phase Butterworth, Decimate, Clean, Relax/Push & Breakdown
```bash
forge-ultimate clip-filter IN.glb OUT.glb --op butterworth|euler_filter|decimate|clean|relax|push|breakdown \
  [--clip NAME] [--group all|upper_body|lower_body|arms|hands|spine|CSV] [--cutoff-hz 6.5] \
  [--tolerance-deg 0.8] [--factor 0.5] [--frame IDX] [--no-lock-feet] [--max-pop-deg 25] \
  [--pictures dir] [--report filter.json]
```
- Fixes raw glTF quaternion hemisphere (`-q`) flips and single-frame Euler spikes (`euler_filter`), runs zero-phase forward-backward 2nd-order Butterworth low-pass filtering (`butterworth`, Butterworth 1930) in `SO(3)` tangent space without phase lag while locking stiff dorsal shells and planted feet, and provides `decimate`, `clean`, `relax`, `push`, and `breakdown`.
- **Recipe op & `require` gate:**
  ```forge
  flt = clip_filter(walk, mode: "butterworth", group: "arms", cutoff_hz: 6.0)
  require clip_pop_deg(flt) <= 25deg
  ```
- **Session verb:** `clip_filter`

### 26. `layers` — Non-Linear Animation (NLA) Clip Layering, Joint Masks, Shell Lock & Foot Preservation
```bash
forge-ultimate layers IN.glb OUT.glb [--base WALK_CLIP] [--add OVERLAY.glb_OR_CLIP] [--add-clip SLASH_CLIP] \
  [--out-clip walk_sword_attack] [--mask upper_body|arms|head|lower_body|all|CSV] [--mode replace|add] \
  [--weight 1.0] [--start-s 0.0] [--time-scale 1.0] [--blend-s 0.12] [--max-slip-mm 10.0] \
  [--pictures dir] [--report layers.json]
```
- Layers upper-body actions (such as a sword slash) over locomotion (`walk_forward`) with ease-in/out blending, time-warping, stiff dorsal-shell preservation (`Spine`/`Spine1`), helper-bone refresh (`*Twist*`/`*Half`), and planted-foot contact preservation (`foot_slip_after_mm < 10 mm`).
- **Recipe op & `require` gate:**
  ```forge
  atk = nla_layer(walk, target: slash, mask: "upper_body", mode: "replace", blend: 0.12s)
  require foot_slip(atk) <= 10mm
  ```
- **Session verb:** `layers`

### 27. `mirror-clip` & `pose-library` — Sagittal-Plane Clip Reflection & Named Pose Catalog
```bash
forge-ultimate mirror-clip IN.glb OUT.glb [--clip NAME] [--out-clip NAME] [--replace] [--pictures dir] [--report mirror.json]

forge-ultimate pose-library IN.glb [OUT.glb] --op save|apply|blend|list [--library poses.json] \
  [--pose hero_pose] [--clip NAME] [--time-s 0.0] [--weight 1.0] [--mask all|upper_body] \
  [--mirrored] [--export-key key.json] [--pictures dir] [--report pose.json]
```
- **`mirror-clip`:** Reflects world-space rest-delta rotations (`M_x * delta_W * M_x`) and root trajectories across `X = 0` independent of `Left*`/`Right*` bone-roll conventions, refreshes twist/half helper bones, and validates every mirrored clip with `auditGLBMotion` (`motion-check`).
- **`pose-library`:** Stores, lists, applies, and blends named poses (with optional X-mirroring and anatomical masks) and exports `animate`-compatible `PoseKey` JSON files.
- **Recipe ops:** `mir = mirror_clip(atk)` and `pl = pose_library(mir, mode: "save", name: "guard_pose", path: "poses.json")`
- **Session verbs:** `mirror_clip`, `pose_library`

### 28. `xpbd` — Graph-Colored Full-Mesh XPBD Cloth Over Clips (`0` Body Penetrations)
```bash
forge-ultimate xpbd IN.glb OUT.glb [--clip walk_forward] [--cloth skirt_front] \
  [--compliance 1e-5] [--bend 3e-3] [--damping 0.16] [--margin-mm 7.5] [--wind wx,wy,wz] \
  [--substeps 8] [--iterations 8] [--vertex-cache DIR] [--video walk.mp4] \
  [--max-penetrations 0] [--pictures dir] [--report xpbd.json]
```
- Runs Welsh-Powell graph-colored Extended Position-Based Dynamics (Macklin, Müller & Chentanez 2016: stretch, shear, isometric bending, top-waist goal pinning) strictly on free-hanging cloth (`skirt_front`, `cape*`, `Cloth_*` layers) while keeping resting cloth (`mantle`, `hood`, `wraps`) and rigid dorsal shells (`Spine`/`Spine1`) completely still (`shell_drift_mm: 0.0`, `mantle_drift_mm: 0.0`).
- Collides every substep against a live skinned-body triangle BVH + 5-ray parity inside-body detector, bakes onto a `3x4` `ClothXPBD_*` bone grid with post-skinning clearance projection (`body_penetrations: 0`), and writes H.264 `.mp4` walk videos and 6-frame review strips.
- **Recipe op & `require` gate:**
  ```forge
  sim = xpbd_cloth("character_walk.glb", clip: "walk_forward", cloth_mesh: "skirt_front", margin: 7.5mm)
  require cloth_penetrations(sim) <= 0
  ```
- **Session verb:** `xpbd`

### 29. `hair` — Guide Strands, Clumped Children, Grooming Goals & Cosserat Rod Cards
```bash
forge-ultimate hair IN.glb OUT.glb [--bone Head] [--region scalp] [--guides 18] [--children 4] \
  [--segments 6] [--length-m 0.22] [--width-mm 9.0] [--clump 0.45] [--puff 0.18] [--curl-mm 0.0] \
  [--comb 0,-0.75,-0.65] [--stiffness 0.55] [--strands-out hair.strands.json] [--pictures dir] [--report hair.json]
```
- Places Poisson-disk guide roots on the scalp/mane, interpolates clumped child strands with puff/curl/comb grooming, relaxes strands as Position-Based Cosserat/elastic rods against the head BVH collider (`head_penetrations: 0`), and exports UV-mapped double-sided ribbon cards (`hair_cards`) in GLB plus optional `.strands.json`.
- **Recipe op & `require` gate:**
  ```forge
  haired = hair_strands(rigged, joint: "Head", count: 18, children: 4, height: 22cm, width: 9mm)
  require cloth_penetrations(haired) <= 0
  ```
- **Session verb:** `hair`

### 30. `bake-sim` — Simulation Baker to Uniform Bone Keys or GPU Vertex Animation Textures (VAT)
```bash
forge-ultimate bake-sim IN.glb OUT.glb --mode bones [--clip NAME] [--fps 30] [--cache-dir DIR] \
  [--max-decode-mm 5.0] [--pictures dir] [--report bake_sim.json]

forge-ultimate bake-sim IN.glb OUT_DIR --mode vat [--clip NAME] [--fps 30] [--triangles 4000] \
  [--cache-dir DIR] [--max-decode-mm 15.0] [--pictures dir] [--report bake_vat.json]
```
- Bakes simulated animations either onto uniform `LINEAR` glTF bone tracks (`--mode bones`) or GPU Vertex Animation Textures (`--mode vat` reusing `CrowdBake`), measuring `max_decode_error_mm` and caching artifacts by content fingerprint (`--cache-dir`).
- **Recipe op & `require` gate:**
  ```forge
  baked = bake_sim(sim, mode: "bones", fps: 30)
  require sim_decode_error(baked) <= 5mm
  ```
- **Session verb:** `bake_sim`

---

## Phase 5 — Scatter + GPU Instancing, Smooth SDF Grid Ops, FBX / USD / SVG / OBJ / PLY / STL Scene IO & Metal Path-Traced Render + OpenEXR

### 31. `scatter` — Poisson-Disk Surface & Volume Scatter + `EXT_mesh_gpu_instancing`
```bash
forge-ultimate scatter SURFACE.glb OUT.glb --proto PROTO.glb [--mode surface|volume] \
  [--spacing-mm 45] [--count 400] [--scale-min 0.85 --scale-max 1.15] \
  [--tilt-deg 8] [--slope-max-deg 45] [--region NAME] [--density-attr NAME] \
  [--proximity AVOID.glb --prox-falloff-mm 120] [--blur-iters 2] [--realize] \
  [--seed 1337] [--max-overlaps 0] [--pictures dir] [--report scatter.json]
```
- Distributes non-overlapping instances via Bridson (2007) / Bowers et al. (2010) parallel dart-throwing weighted by density regions, vertex attributes (with optional ring blur), slope limits, and proximity falloff, aligns `+Y -> N` with random yaw/tilt/scale, and writes glTF 2.0 `EXT_mesh_gpu_instancing` (storing the prototype mesh once) or `--realize` merged geometry.
- **Recipe op & `require` gate:**
  ```forge
  inst = scatter_instances(ground, target: pebble, step: 45mm, count: 200, degrees: 35deg)
  require scatter_overlaps(inst) <= 0
  ```
- **Session verb:** `scatter`

### 32. `sdf` — Smooth $C^2$ Polynomial SDF Booleans, Fillet, Shell Offset & Curvature Smooth
```bash
forge-ultimate sdf A.glb OUT.glb --op union|subtract|intersect|fillet|offset|smooth \
  [--target B.glb] [--voxel-mm 3.0] [--smooth-mm 4.0] [--offset-mm 2.0] \
  [--smooth-iters 3] [--max-volume-drift-pct 25] [--pictures dir] [--report sdf.json]
```
- Evaluates exact BVH + 5-ray parity signed distance fields with Quílez $C^2$ cubic smooth min/max blending (`smooth_mm`), morphological opening/closing `fillet`, signed shell `offset`, and mean-curvature `smooth`, extracting watertight Dual Surface-Nets quad meshes (Gibson 1998) with thin-feature loss tracking.
- **Recipe ops & `require` gate:**
  ```forge
  merged = sdf_union(base, crest, smooth_radius: 4mm, voxel_size: 2.5mm)
  filleted = sdf_fillet(merged, smooth_radius: 2mm, voxel_size: 2mm)
  require sdf_volume_drift(filleted) <= 25
  ```
- **Session verb:** `sdf`

### 33. `export-mesh` (FBX 7500 / Pixar USDA) & `import-mesh` / `import-svg` (SVG / OBJ / PLY / STL)
```bash
forge-ultimate export-mesh IN.glb OUT.fbx|OUT.usda [--format fbx|usda] [--fps 30] \
  [--no-animations] [--max-joint-error-mm 1.0] [--pictures dir] [--report export.json]

forge-ultimate import-svg PROFILE.svg OUT.glb [--width-m 0.35] [--depth-m 0.04] \
  [--tolerance-mm 0.35] [--export-profile out.profile.json] [--pictures dir] [--report svg.json]

forge-ultimate import-mesh IN.obj|IN.ply|IN.stl|IN.svg OUT.glb [--scale 1.0] [--flip-yz] \
  [--pictures dir] [--report import.json]
```
- **`export-mesh` (`.fbx` / `.usda`):** Clean-room Binary FBX 7500 writer (`Definitions`, `LimbNode` hierarchy, `Skin` + `Cluster` deformers, `BindPose`, `AnimationStack` / `AnimationLayer` / `AnimationCurveNode` / `AnimationCurve`, `Takes`, and canonical 16-byte-aligned binary footer) with built-in `ufbx` round-trip verification of every joint rest position, skin weight, and animation pose — ready for direct import into Unity (`engine/unity/Editor/ForgeFbxDemo.cs`) and Unreal Engine (`engine/unreal/forge_unreal_fbx_check.py`). Also writes Pixar ASCII USD 1.0 (`UsdGeomMesh` + `UsdSkel`).
- **`import-svg` & `.forge` `extrude(profile: "...svg")`:** Parses W3C / Illustrator `<path d="M L H V C S Q T A Z">`, `<polygon>`, `<polyline>`, `<rect>`, `<circle>`, `<ellipse>`, nested `<g transform="...">`, `<defs>`/`<mask>` cutouts, and `stroke-width` ribbons into `manifold::CrossSection` `EvenOdd` outer/hole contours and extrudes crisp watertight 3D solids.
- **`import-mesh`:** Imports quad/n-gon Wavefront `.obj` (with UVs & normals), ASCII/binary Stanford `.ply` (with vertex colors), and ASCII/binary `.stl`.
- **Recipe ops & `require` gate:**
  ```forge
  plaque = extrude(profile: "emblem.svg", width: 36cm, height: 3.6cm)
  fbx_out = export_scene(rigged, out_path: "character.fbx", mode: "fbx")
  require fbx_roundtrip_error(fbx_out) <= 1mm
  ```
- **Session verbs:** `export_mesh`, `import_mesh`, `import_svg`

### 34. `render --path-trace` — Apple Silicon Metal Multi-Bounce Path Tracer, AOV Denoiser & OpenEXR
```bash
forge-ultimate render IN.glb OUT.png --path-trace [--samples 64] [--bounces 4] \
  [--width 1024 --height 1024] [--yaw 28 --pitch 10 --fov 30] [--clip 0 --time 0.4] \
  [--no-ground] [--no-denoise] [--exr OUT.exr --exr-bits 16|32] [--max-noise 0.05] \
  [--pictures dir] [--report pathtrace.json]
```
- Hardware-accelerated `<metal_raytracing>` progressive Monte Carlo path tracer (GGX VNDF microfacet + cosine hemisphere + Next-Event Estimation soft area lights + Russian Roulette + full glTF UV texture atlas & `EXT_mesh_gpu_instancing` expansion).
- Measures unbiased two-buffer (`even`/`odd` sample buffers) relative convergence (`noise_2spp_estimate -> raw_noise_estimate -> noise_estimate`), runs runtime `libOpenImageDenoise.dylib` if present or a 5-scale Albedo+Normal+Depth demodulated Edge-Avoiding À-Trous Wavelet Denoiser (Dammertz et al. 2010) that preserves painted texture lines, and writes verified 16-bit `HALF` or 32-bit `FLOAT` scanline OpenEXR (`.exr`) + ACES sRGB `.png`.
- **Recipe op & `require` gate:**
  ```forge
  beauty = path_trace_render(rigged, samples: 64, bounces: 4, out_path: "beauty.png", exr_path: "beauty.exr")
  require render_noise(beauty) <= 0.03
  ```
- **Session verb:** `path_trace`

