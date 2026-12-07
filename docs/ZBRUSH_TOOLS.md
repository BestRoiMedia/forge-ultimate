# ZBrush-plan tools (for agents)

ZBrush 2027.1 was taken apart with REA on 29 Nov 2026 (plan and evidence: `Games/_research/zbrush_teardown/`,
page https://claude.ai/artifact/V2BWxS7bj8FwWFxEHzBQu5). What ZBrush does well sits in four engines under its
brushes: density-driven quad remeshing (ZRemesher), voxel remeshing (DynaMesh), one split/collapse engine shared by
live tessellation and decimation (Sculptris Pro / Decimate, `Tessimate`), and subdivision levels that carry detail.
Forge rebuilds the ideas from published papers, as commands that write measured JSON reports. ZBrush code is never
copied; ZRemesher is a licensed third-party engine (Exoside Quad-Remesher) and is never called.

Status: P0, P1 and P2 built (below). P3 (stroke/brush engine), P4 (masks, region algebra, find-similar),
P5 (hard surface) are planned.

## P0: keep what you sculpt

- **`NAME.forgemesh`** side file next to every GLB that `ForgeScene::saveGLB` writes: quads, n-gons, creases, masks,
  `density`, multires layer and every other attribute survive between commands. See BLENDER_TOOLS.md section 1a.
  `forge-ultimate mesh-file IN.glb` shows what it holds. `FORGE_MESH_FILE=0` turns it off.
- **Voxel grid** no longer clamps at 260 cells (it cut tall layers off); reports `voxel_grid`.
- **`forge/Parallel.hpp`**: `parallelFor` for CPU mesh tools. `FORGE_THREADS=1` runs serially with identical output.

## P1: topology engines

### `density`: say where you want more or fewer polygons
```bash
forge-ultimate density IN.glb OUT.glb [--mesh LAYER] [--region NAME=MULT ...] [--curvature K --edge-mm MM] \
  [--from-color] [--min 0.25] [--max 4] [--smooth 3] [--attr density] [--pictures DIR]
```
Writes the point attribute `density` (1 = normal, 4 = four times the quads per area, 0.25 = a quarter).
- `--region face=3`: multiply inside a point region. Make regions with `select` (box, sphere, outline in a view,
  material, joint distance, ...). Typical: face and hands 2–4, elbows and knees 2 (rig loops), back of a cloak 0.5.
- `--curvature 1 --edge-mm 12`: up to 2x where one 12 mm edge turns 45 degrees (ZRemesher's "adaptive size").
- `--from-color`: ZBrush's paint rule (decompiled): red raises up to `--max`, green+blue lower to `--min`, white 1.
- Report: `area_weighted_mean`, area shares denser/sparser, `quads_per_10mm_edge_estimate` (quads at E mm is about
  that times (10/E)^2). Picture `density.png` (heat = log density).

### `tessimate`: adaptive triangles to a size field (Sculptris Pro / Decimate engine)
```bash
forge-ultimate tessimate IN.glb OUT.glb --edge-mm MM [--density density] [--region NAME] [--mesh LAYER] \
  [--feature-angle 40] [--min-ridge-mm MM] [--max-error-mm MM] [--iterations 6] [--no-group-borders] [--pictures DIR]
```
Botsch & Kobbelt (2004) split / collapse / flip / relax, with edge length `MM / sqrt(density)`, projection back onto
the source, plus Delaunay angle flips. Kept as edge chains: open borders, non-manifold edges, material and
face-region borders, and hard edges over `--feature-angle` whose chain is at least two target edges long (shorter
ridges are sculpt noise). A collapse may not move the surface more than `--max-error-mm` (default 20% of the local
edge). `--region NAME` = local mode: only faces fully inside the region change; quads outside stay quads, the border
stays exactly where it was (live-detail use, like Sculptris Pro). Output marks kept edges in edge attribute `feature`.
Report: `edge_length_vs_target` (p10/median/p90), `min_angle_deg`, `valence6_share`, `folded_face_share`, two-sided
`max/mean_deviation_mm`, op counts, `seconds`. Global mode welds UV seams, so run `unwrap` before texturing.

### `density-remesh`: all-quad remesh following the density field (ZRemesher's controls)
```bash
forge-ultimate density-remesh IN.glb OUT.glb (--edge-mm MM | --quads N) [--density density] [--mesh LAYER] \
  [--method auto|field|match|split] [--guides CURVES.json] [--symmetry x] [--feature-angle 40] [--no-group-borders] \
  [--max-error-mm MM] [--relax 4] [--pictures DIR]
```
- `auto` (default since 29 Nov 2026): runs `field` and `match`. When their fold shares differ by over 1 point, the
  one that folds less wins unless it loses over 3x the other's mean shape + 0.5 mm; otherwise `field` wins unless
  it loses over 1.5x + 0.2 mm. `auto_choice` gives both results and the reason.
- `field`: Instant Meshes style (Jakob et al. 2015, clean-room): a four-way direction field and a position field on a
  pairing hierarchy (coarse to fine) over dense `tessimate` triangles; points on the same lattice spot merge (only
  when their lattice positions agree), points one step apart join, faces are traced around each point, stray
  diagonals and two-/three-quad faces are re-split, holes filled, then one split pass makes all quads. Lattice
  spacing follows the density field. Kept edges and `--guides` curves fix the directions and put a lattice line
  through them, so edge loops follow them. Report `field`: singularities (a sphere has exactly 8), lattice face sides,
  merges refused, holes filled, guided points.
- `match`: `tessimate` at the quad size, triangles paired into the squarest quads (greedy), then Edmonds
  blossom augmenting paths pair the rest (first over good unkept edges, then any edge). A leftover triangle on an
  open border becomes a quad by splitting its border edge; others stay triangles (`leftover_triangles`).
- `split`: triangles at twice the size, paired, every face split (quad to 4, triangle to 3): 100% quads and fewer
  odd points, but the coarse triangle stage loses detail (ReferenceCharacter strap shredded at 12k quads).
- `--quads N` reruns up to twice to land within 5% of N (`count_passes`).
- Kept edges (borders, hard edges, material borders) come out as edge loops (edge attribute `feature`).
- Report: `quads`, `quad_count_vs_target`, `quad_share`, `irregular_vertex_share`, `folded_face_share`,
  `corner_angle_off_90_deg`, `edge_length_vs_target`, two-sided deviation, `pairs_across_kept_edges`.

ReferenceCharacter body layer, 60k-triangle source, `density --region head=4 --curvature 0.5`, `--quads 12000`, 0.6 s:

| method | quads vs asked | quad share | irregular points | folded faces | edge length p10–p90 | max / mean deviation |
|---|---|---|---|---|---|---|
| match | 1.005 | 0.997 | 41% | 2.2% | 0.72–1.21 | 18.5 / 0.96 mm |
| split | 1.036 | 1.0 | 26% | 8.8% | 0.12–1.09 | 35.6 / 1.58 mm |
| old `remesh --quad 14 --quads 12000` | 1.36 | 1.0 | about 46% | not measured | not measured | one-sided only |

- `--symmetry x` (any method): cuts the source at x = 0, remeshes the +x half (target count halved), snaps the cut
  loop onto the plane, mirrors and welds; attributes (skin too) are read again from the full source so each side
  gets its own side's values. Report `symmetry`: mirror error (0 by construction), points on the plane, and
  `source_asymmetry_max_mm` with a note when the source is not symmetric (then the result follows the +x side;
  the an armored character's chest strap is one-sided, so its symmetric remesh turns the strap into a V and drops the -x sheaths).
- `--guides CURVES.json` (field): `[[[x,y,z], ...], ...]` in metres. Test: edges near a tilted ring guide on a tube
  line up with it at 0.995 (0.93 without).

Field steps added 29 Nov (evening): direction field started from a seam-free spread on the coarsest level; lattice
"tears" counted (`lattice_tears`); defect cancellation (a lattice triangle walks across quads to the nearest other
triangle or pentagon and the pair becomes quads; `defects_cancelled`, `defect_walk_stops`).

Current ReferenceCharacter build ("First Run - Current Forge"), each layer on its own:

| layer | method | quads | irregular | corner off 90 | folded | mean deviation |
|---|---|---|---|---|---|---|
| Waist_pouch_right (400) | match | 402 | 44% | 18.8 | 2.4% | 1.8 mm |
| Waist_pouch_right (400) | field | 460 | 24% | 14.0 | 2.6% | 2.9 mm |
| body (12k) | match | 12,178 | 47% | 19.3 | 6.8% | 1.3 mm |
| body (12k) | field | 11,886 | 15% | 9.9 | 2.3% | 3.4 mm |

`auto` picks field for both. The body's folds come from its resting cloth fused into the skin (509 non-manifold
edges after welding); a clean body would fold far less.

Measured (contract test, 2,000 quads):

| shape | method | irregular points | corner off 90 deg (median) | folded faces | mean deviation |
|---|---|---|---|---|---|
| torus | match | 29.2% | 11.5 | 0 | 0.43 mm |
| torus | field | 6.7% | 4.7 | 0.05% | 0.50 mm |
| sphere | match | 29.2% | 12.1 | 0 | 0.20 mm |
| sphere | field | 11.4% | 8.1 | 0.15% | 0.24 mm |

ReferenceCharacter body at 12k quads: field 15% irregular, 0.6% folded, but mean deviation 2.2 mm against match's 0.95 (the
lattice works at twice the quad size, so parts narrower than about two quads, such as the knife sheaths, break);
`auto` keeps match there. For a base that will get levels, `--method field` and put the detail back with
`levels --add` + `project --all-levels`.

**Gap to ZRemesher (honest).** ZRemesher reaches near 0% irregular on a torus and only the necessary turning points
elsewhere, with edge loops that follow the forms. We are at 6.7% (torus) and 11% (sphere). What closes it: (1) a
global integer solve that removes the position-field tears (QuadriFlow, Huang et al. 2018, min-cost flow), which
cause most leftover triangles/pentagons; (2) a direction field that follows principal curvature, not only smoothness,
so loops follow forms; (3) the field at the quad size rather than twice it, so narrow parts survive. `folded_face_share` above 0.5%
means details are finer than the quads, or extraction trouble: raise density there or lower `--edge-mm`.

**QuadriFlow-style integer solve (30 Nov 2026).** Every dense edge gets the whole number of lattice steps between its
ends; a triangle whose offsets do not sum to zero (away from a direction singularity) is a tear. Tears are cancelled in
pairs, cheapest first over the whole mesh: moving a tear across an edge changes that edge's offset, and costs how much
further the integer then sits from the field's own fractional value (QuadriFlow's flow cost), so moves cross edges
whose rounding was nearly a coin toss. Only single-step tears pair, only when they cancel exactly, and paths keep off
direction singularities; then the lattice positions are re-solved to agree. `--method field` extracts both ways and
keeps the integer result only where it is better (fewer irregular points, no more folds, shape within 10%);
`--integer-offsets` forces it, `--no-integer-offsets` skips it (half the time). Report: `integer_offsets` (both
measures), `tears_before`/`tears_after`.

Measured (field, ReferenceCharacter parts; plain -> with the solve): body 8.7k-size base irregular 12.8% -> 12.6%, folds 3.6% ->
3.4%; body 12 mm 10.1% -> 9.7%; scabbard 4.6% -> 4.5%, folds 0.16% -> 0; tears cut by about a third. On the pouches,
torus and sphere it adds folds, so the plain result is kept there. Still short of QuadriFlow: a true min-cost flow
(this pairs greedily), singularities as sinks, and a joint position solve.

**Extraction clean-up (all field results, 30 Nov 2026):** faces that repeat a point are dropped, an edge shared by
three or more faces keeps the two that face along the surface, borders are walked without relying on their direction
(a flipped face reverses it), loops through one point twice are split, and drop + fill repeat until clean. ReferenceCharacter body:
non-manifold edges 19 -> 0, folded faces 5.3% -> 3.6%, holes 0.

## P2: subdivision levels that hold detail

### `levels`: ZBrush-style subdivision levels
```bash
forge-ultimate levels IN.glb OUT.glb --mesh LAYER --add N [--crease-kept]   # add N levels (makes the base on first use)
forge-ultimate levels IN.glb OUT.glb --mesh LAYER --go K                    # show level K (0 = base cage)
forge-ultimate levels IN.glb OUT.glb --mesh LAYER --delete-lower | --delete-higher | --info
```
The layer keeps a welded base cage and, per level, a displacement stored in each point's local frame on the smooth
Catmull-Clark surface. Level k = CatmullClark(level k-1) + frame x detail[k], so sculpting a low level moves the
broad form and the finer detail rides along at its own height (test: base scaled 1.25x, 8 mm bumps stay 8 mm).
The layer mesh always shows the current level, split at UV seams like any GLB layer; any tool that only moves points
(sculpt goals, `smooth`, `deform`, `project`) can work on it, and the next level command takes its positions in.
A tool that changes topology (remesh, `--detail-mm` edge splits, `unwrap` that re-cuts faces) makes the levels
inapplicable: `levels --info` says so (`layer_matches_stack: false`) and level commands refuse instead of guessing.
`--crease-kept` keeps edges marked `feature` (from `density-remesh`) sharp at every level. Edge `crease` values on
the base are DeRose semi-sharp creases (in levels). Point attributes on levels come from the base (painted values at
a high level do not move to other levels). Max 6 levels per call.

### `project`: put detail from another mesh onto this one (ZBrush Project / ProjectAll)
```bash
forge-ultimate project IN.glb OUT.glb --from SRC.glb [--from-mesh LAYER] [--mesh LAYER] \
  [--mode normal|outer|inner|farthest|closest] [--max-mm 30] [--smooth 1] [--all-levels] [--region NAME]
```
Each point moves along its normal to the source surface (`normal` = nearest hit either way; `outer`/`inner` one way;
`farthest`; `closest` = nearest surface facing the same way), falling back to the closest aligned surface within
`--max-mm`; `--smooth` relaxes and re-projects against noise. `--all-levels` projects level 1, 2, ... top in turn so
broad forms go to low levels and fine detail to high ones. Use it after `remesh --voxel` or `density-remesh` to put
the old surface back on the new topology. Report: ray hits, fallbacks, `missed_share`, moved and remaining distance.

### `sculpt-layer`: record a pass, then dial it, drop it or keep it (ZBrush Layers)
```bash
forge-ultimate sculpt-layer IN.glb OUT.glb --mesh LAYER --begin NAME   # snapshot
# ... any sculpt / smooth / project commands on the same layer ...
forge-ultimate sculpt-layer IN.glb OUT.glb --mesh LAYER --end NAME     # store the change at intensity 1
forge-ultimate sculpt-layer IN.glb OUT.glb --mesh LAYER --set NAME=0.5 | --delete NAME | --bake NAME | --list
```
`--set NAME=0` puts every point back exactly. Grade a pass on its own: write one file with the layer at 1 and one at 0,
run `reference-agreement` on both, keep the layer only if it raised the grade. Layers belong to the level they were
recorded at; `levels --go` refuses while layers exist (bake or delete first).

### `bake-levels`: maps from the levels, no cage
```bash
forge-ultimate bake-levels IN.glb OUT_DIR [--mesh LAYER] [--low 0] [--high TOP] [--maps normal,displacement,vector] \
  [--size 2048] [--format png16|png8|exr] [--padding 8]
```
Both the low and the high level are rasterised in UV space (same parameterisation, because the high level is the
low level subdivided), so every texel pairs a low-level point with its high-level point exactly. Tangent-space normal
map (+Y up, glTF), scalar displacement along the low normal (16-bit PNG with `scale_mm`, or float EXR in metres),
vector displacement in tangent space. Needs UVs on the base: `unwrap` before `levels --add`. ReferenceCharacter body, 2048^2,
three maps: 1.2 s. Report: `high_covers_low_share` (should be 1.0), displacement range, mean normal tilt.

### Freezing levels (ZBrush Freeze Subdivision Levels), as a chain
```bash
forge-ultimate levels   a.glb top.glb --mesh body --go 3                  # the detailed surface
forge-ultimate density-remesh top.glb base.glb --mesh body --quads 4000   # new, cleaner base
forge-ultimate levels   base.glb l3.glb --mesh body --add 3
forge-ultimate project  l3.glb frozen.glb --mesh body --from top.glb --from-mesh body --all-levels
```

## Imperfect sources (applies to every model and environment)

Fixed 29 Nov 2026 after the armored test character chain showed them; every tool now does this on any input:
- **`unwrap` keeps polygons.** Folded charts used to be re-unwrapped by xatlas and written back as triangles (ReferenceCharacter:
  621 of 3,138 quads left). Now, in order: LSCM, then planar, then a Tutte embedding (cannot flip on a disk-shaped
  chart) polished by SLIM; a chart that still flips or stretches past `maxChartStretch` (4) is split in two and each
  half unwrapped again; xatlas is the last resort, and its UVs are traced back onto the original polygons (a polygon
  only becomes triangles where a seam really cuts through it). `--method xatlas` also keeps polygons and no longer
  writes disconnected faces. ReferenceCharacter body: 3,138 / 3,138 quads kept, 0 flips, max stretch 3.85, 0 xatlas fallbacks.
- **Small UV islands merge** into their neighbour (`--min-island-faces`, default 12). Report: `small_islands_merged`,
  `tutte_charts`, `folded_charts_split`, `xatlas_fallback_charts`, `stretch_p99_by_area`; `islands` lists the 24
  largest and the 8 worst-stretched islands.
- **`bake-levels` fills bad texels** (high surface facing away from the low one, or offset beyond 4x the 95th
  percentile): they come from folds, not detail. Report: `bad_texel_share`; above 1% the hint says to check the model.
- **`tessimate` repairs degenerate faces**: collapses were refused next to zero-area triangles (no normal to check);
  now those collapses go ahead, so collapsed edges and zero-area faces in a source are removed.
- **`density-remesh` never pairs two triangles that share their third point** (a fold) into a quad.
- **Reports name the source's own problems**: `source_warnings` in `tessimate` and `density-remesh` (non-manifold
  edges, loose points). Before remeshing a model, run `forge-ultimate mesh-analyze IN.glb` and look at
  `self_intersecting_faces`: parts sunk into each other (pouches fused into a body) should be separate layers. The
  ReferenceCharacter body layer has 454 self-intersecting faces and 104 non-manifold edges from the way it was built; remeshes
  keep those folds, which is what leaves small UV islands in those spots.
- **`separate-parts IN OUT --mesh LAYER [--min-area-share 0.002]`** puts parts that were fused into one layer
  (touching only at non-manifold edges, or just overlapping) on layers of their own (`LAYER.partN`, same material,
  skin and transform; `ForgeScene::saveGLB` now writes new layers). Crumbs stay on the layer. Old ReferenceCharacter build: the
  two knife sheaths came out; its pouches were relief raised out of the body's own surface, not separate pieces. The
  current build ("First Run - Current Forge") already makes every pouch a `prop` layer of its own (clean: 0
  non-manifold edges); its body layer still carries the resting cloth fused into the skin (509 non-manifold edges
  after welding), which is the model builder's to fix.
Test: `source_robustness_contract`.

## Wiring into model-from-sheet: sculpting at levels (wired 30 Nov 2026)

Mitch (30 Nov): Forge is also for 3D modelling and animation, so the grader stays geometry-only (the top level is real
geometry and the deliverable; games bake down), sculpting goes "the ZBrush way", and the remesher should be
QuadriFlow-style.

`model-from-sheet` now (default; `--no-levels` gives the old route) does, for the main part (`body`):

1. `1b-levels.glb`: `density-remesh` the hull to a clean quad base (edge = 8 x the top-level edge; top edge =
   min(3 mm, half the emboss detail)), `levels --add 3`, `project` the hull into every level, take the hull's colour
   at full resolution (`project --attributes-only --take color`). If the base would open holes in a closed hull it
   retries with `match`; if that also opens holes the step is skipped and the hull is sculpted directly.
2. `reference-emboss` and every `reference-raise` sculpt the top level (2-embossed, 2-raised), as before.
3. `2-levels.glb` (+ `.forgemesh`): the sculpt projected back into every level (broad forms low, detail high), the
   modelling/animation deliverable: `levels --go K` to work at any level, `bake-levels` for maps.
4. game-weight, paint, rig continue from the detailed top level.

The step is reached through `forge/SculptLevelsHook.hpp` (the blender library registers it at start-up; the
reference-review library cannot link it directly).

ReferenceCharacter, same sheet and plan, same binary:

| route | 2-raised sculpted_score | final (rigged) | sculpted | missing | painted_only |
|---|---|---|---|---|---|
| `--no-levels` (hull sculpted directly, 1.64M tris) | 0.255 | 0.228 | 0.660 | 0.087 | 0.252 |
| levels (8.7k-quad base, 3 levels, 554k top faces) | **0.288** | **0.254** | 0.675 | 0.087 | 0.238 |

Earlier probe (by hand): emboss depth 5 mm instead of 3.5 mm scored 0.406 vs 0.276 on the levels route (0.358 vs 0.25
without); not changed in the pipeline (a look decision, not only a score).

Robustness found on the way (all models): `density-remesh` never returns a result with holes the source did not have
(`auto` drops the method that opens them; field hole filling handles loops that touch at a point); `--method field`
fills holes on closed sources whatever their size. Pipeline fixes outside these tools: the underarm warp scales its rise
instead of stopping when a finer body would fold it (`underarm_rise_scaled_sides`), and joint-closure shading repair
always runs (it saw 11-26 inverted px on its two arm poses while the final six-view check counted 578).

Still a draft on ReferenceCharacter either route: `torso_shelf` 1,206 cm2 comes from the hull (1-hull already has 1,180-1,260 cm2;
resting cloth ledges), builder lane.

### Earlier: lighter game body from the new tools (29 Nov 2026), not used

Question: does the new chain make a better light game body than `game-weight` (meshoptimizer decimation)? ReferenceCharacter
"First Run - Current Forge", body layer only, same budget (~50k triangles), graded by `reference-agreement`
(geometry only, by design; it ignores normal maps):

| body from | sculpted_score | sculpted | missing |
|---|---|---|---|
| full detail (2-raised, 1.64M triangles) | 0.250 | 0.678 | 0.089 |
| `game-weight` (pipeline today) | **0.211** | 0.641 | 0.214 |
| remesh 24k quads + levels + projected detail + 4K normal map | 0.058 | 0.416 | 0.368 |
| `density --curvature 3` + `density-remesh` match / field | 0.054 / 0.065 | 0.42 | 0.37–0.41 |
| same + `--source-shading` (match / field) | 0.124 / 0.142 | 0.57 | 0.29–0.31 |

Decimation keeps original points, so their exact shading normals, and the grader reads crisp drawn edges from those.
A remesh places new points and interpolates. So `game-weight` stays the pipeline's light-model step. What the new
tools are for in the pipeline: clean quads for rigging and further sculpting (`--method field`), sculpting at
levels, and game maps (`bake-levels` + `attach-map`) that a game engine shows but this grader does not count.
Two levers for the score, both decisions: grade game deliverables with normal maps (as `review-picture
--normal-maps` already renders), or emboss the drawing's detail at a high level and bake it down.

- `density-remesh --source-shading`: keep the detailed source's shading normals on the result (locked; for a
  deliverable that will not be sculpted further).
- `attach-map IN OUT --mesh LAYER --normal N.png [--occlusion AO.png] [--normal-scale 1]`: put baked maps on a
  layer's own copy of its material (other layers keep theirs).
- `bake` (selected-to-active) now runs on all cores: ReferenceCharacter body, 4 maps at 1024, 2.22 s to 0.80 s, same bytes.

## Typical chain
```bash
forge-ultimate select IN.glb a.glb --spec face.json --mesh body          # region "face"
forge-ultimate density a.glb b.glb --mesh body --region face=3 --curvature 0.5 --edge-mm 15
forge-ultimate density-remesh b.glb c.glb --mesh body --quads 12000 --pictures review/
forge-ultimate mesh-file c.glb                                            # quads + density kept for the next step
```
