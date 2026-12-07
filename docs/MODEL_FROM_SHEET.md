# Any model from drawings: plan first, then build, then look again

This is the standing process for every model Forge makes from drawings: characters, creatures,
props, vehicles, buildings. It is written for AI agents. Read it before starting; follow it in order.

## The rules

1. **Plan before building.** Run `model-plan`, open every picture it writes under `look/`, and fill
   in `plan.json` before any geometry exists. Go through the model from top to bottom and decide,
   for each separate thing: plain body, cloth resting on the body, cloth hanging free, a hard
   plate, or an object of its own. Write `instructions_to_self`: your build order for this model
   and what is most likely to go wrong on it. `model-from-sheet --plan` refuses a plan that still
   says `looked_at_every_view: false`. A build without a plan is a blind pass and says so.
2. **Things that are separate in the drawing are separate in the model.** A weapon, a pouch, a
   shell, a door, a sign: trace it in the plan and it is built as its own part. Nothing carried or
   worn is left fused into the body.
3. **What touches is not what is joined.** A hand beside a pouch, an arm against the torso, a sword
   lying on a shell: list these under `kept_clear`. Drawings only show daylight under an arm part
   of the way up; trace the line where each upper arm meets the torso so the carve parts them to
   the shoulder. Check the arms-out frame of the trial stretch: a web under the arm means a
   missing line.
4. **Only cloth that hangs may swing.** Cloth lying on the body (a mantle, wraps, a hood) is
   `resting_cloth`: it stays with the body and is never given to `layer-rig --cloth`.
5. **Hard things do not bend, and a hard plate across the back holds the spine still.** Mark them
   `prop` or `plate`. `hard_parts_move_when_only_the_arms_move_mm` must be 0.
6. **No holes and no blank paint.** Run `surface-check` after every step that changes shape or
   colour. `open_edges_added` from `layer-rig` must be 0.
7. **Look again after every build.** Run `reference-critique`, open the tiles, and write findings:
   what the drawing shows that the shape lacks. Fix by authoring the missing thing (a panel, a
   prop, an embossed region), not by re-running the tool that missed it. A finding stays open until
   its tile's measure drops and you have looked at the new picture.
8. **Make the tool you need.** If no command can author what the drawing shows, write one, test it,
   document it here, and add it to the plan's `toolbox`. Tools are for agents, not people.
9. **Report what is still wrong.** Numbers are checks, not approval. Say what you looked at.
10. **Purchased animation stays out of git.** Files made with `layer-motion` from the clip library
    go under `Games/_library/forge_trials/`.

## The commands, in order

```sh
F=build/forge-ultimate
# Option A (coordinate-free AI Set-of-Mark workflow — recommended for AI agents):
$F propose-plan sheet.png --roles front,profile,rear,three-quarter --height 1.78 --out work
#   inspect work/som/regions-*.png, work/som/parting-candidates.png, work/som/crossings/*.png, work/som/hardware/*.png
#   assign candidate region IDs, material classes, and parting IDs in work/labels.json (zero pixel coordinates needed!)
$F compile-plan work --labels work/labels.json --out work/plan.json
$F model-from-sheet sheet.png --roles front,profile,rear,three-quarter --height 1.78 --plan work/plan.json --out work

# Option B (direct ruled-grid pixel authoring):
$F model-plan sheet.png --roles front,profile,rear,three-quarter --height 1.78 --out work [--propose]
#   look at work/look/*.png, fill in work/plan.json
$F model-from-sheet sheet.png --roles front,profile,rear,three-quarter --height 1.78 --plan work/plan.json --out work

# Critique & motion:
#   for a prop or a building add: --kind object   (square corners kept, no skeleton)
#   look at work/critique/round-1/tile-*.png, write work/findings.json, author what is missing, then:
$F reference-critique work/2-embossed.glb --views work/views.json --out work/critique/round-2 \
    --previous work/critique/round-1/critique.json --findings work/findings.json
$F layer-motion work/5-rigged.glb ../../_library/forge_trials/NAME/with-motion.glb --clip walk.fbx=walk --pictures DIR
```

**Check for a mirrored view first (30 Nov 2026).** Sheets are sometimes drawn with one view flipped: on the Last
ReferenceCharacter sheet the rear view shows the sword and staff over the shoulder that the profile and three-quarter views put
them on the other side of. Before planning, compare every one-sided item (weapons, a strap's buckle, a pouch, a
holster) across all views: in a true rear view, the model's left is on the image's left. If a view disagrees with the
others, run `$F sheet-unmirror sheet.png sheet-fixed.png --roles ... --mirrored rear` and use `sheet-fixed.png` for
every later step. A mirrored view built as drawn puts its gear on the wrong side of the model (ReferenceCharacter run-08: the back
weapons came out on the right shoulder) and paints the other views' colours onto the wrong side.

`--roles` names the figures on the sheet from left to right: `front`, `profile` (the model's left
side, facing left on the page), `rear`, `three-quarter`, `right`, or a yaw in degrees.

**Form from the drawing (native GPU, zero Python).** Run `forge-ultimate sheet-normals work/views.json
work/sheet-normals --weights MARIGOLD_DIR` (native C++20/Metal/CUDA Marigold Normals v1.1, CreativeML Open RAIL++-M,
zero Python or remote SSH — or pass `--normals-weights MARIGOLD_DIR` directly to `tiled-shape` to run it automatically
in one command!). Pass `--sheet-normals work/sheet-normals` (to `model-from-sheet`) or `--normals` / `--normals-weights`
(to `tiled-shape`): the sculpted surface is shaped so every view sees the drawing's own forms (face in the hood, folds,
straps, plates, wraps), coarse to fine (`normals-fit`, tools/sheet_normals/README.md). Without it the body is only as
detailed as the outlines and emboss make it. `--sculpt-levels 4` and `--triangles 1900000` give a model at Tripo's
density; compare any build with a control model using `tools/compare_control` (Blender renders on the sheet's cameras,
scores for colour, sharpness, grain, speckle, holes, winding).

`model-from-sheet` runs, in order: `reference-hull` (carve from every outline, round the limbs,
build each traced prop and plate, colour from the drawings), sculpting levels for the main part
(`1b-levels.glb`: a clean quad base with 3 subdivision levels whose top level carries the hull; emboss and raise
then sculpt that level, and `2-levels.glb` keeps the result in every level for modelling and animation work; see
`ZBRUSH_TOOLS.md`; `--no-levels` sculpts the hull directly), `reference-emboss` (drawn seams and
folds into the surface), `reference-raise` for each raised form, `reference-panel` for each piece
of hanging cloth, `game-weight`, `reference-paint` (colour, roughness and metal maps from the
drawings, and a normal map baked from the full-detail model, so the lighter copy keeps its look),
`surface-check`, `layer-rig` (characters only), and a first `reference-critique`. Every step is a
new file, and `first-pass.json` lists them with their measures and the tiles to look at next.

## The plan file

| Field | What goes in it |
|---|---|
| `looked_at_every_view` | `true` only once every picture has been opened and the plan filled in |
| `instructions_to_self` | the build order for this model, and what to watch for |
| `parts[]` | each separate thing: `name`, `kind`, `where`, and `outlines` (one per view that shows it clearly; points in the sheet's pixels, read off the ruled pictures) |
| `kept_clear` | pairs that touch or overlap in a drawing but are separate things. Where two parts of the body itself lie together (upper arm against chest, thighs together), add `view` and a traced `line` along where they meet: the body is parted along it. Without that the limb is fused to the body and webs when it lifts |
| `one_side_only` | anything on one side only, so it is not mirrored |
| `unseen` | what no drawing shows and what is expected there |
| `toolbox` | every Forge tool that applies and when to use it; add new tools here |

Kinds: `prop` (a hard object of its own, built as a separate part; trace it in two views that look
across each other whenever you can), `plate` (a hard area of the body's own surface, such as a
shell: it stays part of the body, does not bend, and a wide one holds the spine still), `raised` (something
that stands proud of the body but is not worth a part of its own: a pouch, a chest plate, a belt;
give `height_mm`, lowest first, later ones stack on earlier ones), `hanging_cloth` (cut out as its
own part and allowed to swing), `resting_cloth` (stays part of the body).

Any part may name a `material`: metal, wood, leather, cloth, skin or bone. It sets how rough and
how metallic the part is painted. Parts with no material are judged texel by texel from colour.

A prop traced in two views that look across each other (rear and profile) gets its depth and its
thickness from the second. Traced in one view it lies on the body behind it.

Three things the builder does with what the plan says, learned the hard way:

- **A prop's pixels are about that prop only.** Colour and engraving for every other part skip
  them, in every view, so a staff is not painted onto the shell beside it or engraved into the body
  behind it. Props are never coloured from a mirror image: they are on one side.
- **A big domed thing is a plate, not a prop.** Building a shell by blowing up its outline gives a
  lens buried in the body. As a plate it keeps the carved shape and the drawing's colour, and the
  rig keeps it rigid.
- **A limb no drawing sees squarely takes its shape from its twin.** If one hand comes out bulkier
  than the other, the bulky one is the unseen one.

- **Trace a prop to its very end.** Whatever part of it the outline leaves out is painted onto the
  thing behind it and stays there when the prop swings (half a nunchaku left on a skirt).
- **A prop is on top in the drawing it was traced on.** Cloth or a bulge of the body that would
  cover it there is pressed back to lie under it; the prop stays where its two tracings put it.
- **The parting lines in the plan are also the rig's.** Where a line is traced between an arm and
  the body, outside the line follows the arm and inside does not, all the way up to the shoulder.
- **Beside the edge of something nearer, a drawing is not trusted.** The model never lines up to
  the pixel, so a point just behind a hand takes its colour from another view, not from the hand.

- **A plate is a dome with a rim.** Outlines alone give the whole width of the body the plate's
  depth: a slab, with lumps beside it that move with the arms. The carve lets the plate keep its
  depth in the middle and fall away to its rim (a quarter of its width deep unless the plan gives
  `dome_mm`), and nothing beside it stands out further than the rim.
- **A prop is strapped on, not sunk in.** The body under it is made to carry on as it does either
  side (no ridge the shape of the prop), and the prop stands a little off it (25 mm at most).
- **Look at one moment of a motion up close** with `review-picture MODEL.glb OUT.png --clip NAME
  --at 0..1`. A fault seen in a video is found by looking at the frame, not by guessing.

## Built for rigging

Rules taken from how riggers prepare a model (3DTotal's *Introduction to Rigging*) and from
putting Forge's skeleton beside Cascadeur's on the same model. `layer-rig` applies them itself.

- **Arms out beats arms down.** A model drawn with its arms held away from the body needs nothing
  parted from the body afterwards. Ask for an arms-out sheet when one can be had; write `pose` in
  the plan. With arms down, trace a parting line down each arm.
- **Checklist first: `rig-ready MODEL.glb [--fix FIXED.glb]`.** Real size, no transform left on a
  part, standing on the floor in the middle, facing +Z, every part named once and plainly,
  triangles only, nothing in the file but the model. `layer-rig` runs it, refuses two parts with
  one name, and reports the rest under `rig_ready`. Run `--fix` before handing a model to any other
  program: Cascadeur silently drops a transform left on a mesh.
- **One side is the mirror of the other.** Paired joints measured nearly alike are made exactly
  alike, and a hanging arm that measures longer than its twin (it took in a skirt's fringe) is cut
  to its twin's length. Sides that really differ are left alone and listed.
- **Joints sit where the body bends.** The hip joint is above where the legs part, more so on a
  thick leg. The wrist is where the arm is narrowest above the hand. A knee sits ahead of the line
  from hip to ankle, never behind. The spine runs nearer the back. No bone points exactly straight
  up (rig builders refuse one).
- **Plain skin first.** A point follows the bone it mostly belongs to and shares with one more,
  rarely two, near the joint between them.
- **Test one joint at a time.** The third trial motion, `trial_each_joint`, turns each joint alone.
  The report lists the stretch each one causes (`each_joint_alone`) and names the worst
  (`joint_that_stretches_the_body_most`). A number well above 2 on one joint is a fault at that
  joint: look at that moment with `review-picture --clip trial_each_joint --at ...`.
- **Joints for other programs** are written as move and turn, never as a matrix, with standard
  names (`Hips`, `Spine`, `LeftArm` ...), which Cascadeur's quick rig maps without help.

- **Helper bones stop limbs pinching.** `layer-rig` adds three twist bones along each upper arm,
  forearm, thigh and calf, and a half-way bone at each elbow, knee and hip. A twist bone carries a
  share of the limb's turn about its own length, so the turn is spread along the limb and does not
  wring one spot. A half-way bone makes half its joint's turn, and skin at the bend follows it, so
  the bend keeps its thickness. No clip drives them: Forge works them out from the main joints for
  every frame of every motion it writes (`layer-rig` trial motions, `layer-motion` clips). How each
  one is worked out is in the skeleton's extras (`forge_helper_bones`) for an engine that wants to
  drive them live. The report gives `thickness_kept_at_the_joint` for each joint turned alone (1 is
  nothing lost) and names `joint_that_pinches_the_body_most`. `--no-helper-bones` leaves them out.
- **Fingers bend in three places, toes in two.** The first finger bone is the longest (bends at
  0, 42% and 72% of the finger). Each joint sits at the middle of the finger's width but a quarter
  of its thickness toward the back of the finger (the top of a toe), so skin folds on the palm
  side and keeps its shape over the knuckle. Which face is the palm is read from the hand's flat
  shape and reported (`left_palm_faces`); look at the fist in `trial_stretch` to check it.
- **Block motion on a stand-in: `stand-in RIGGED.glb STAND_IN.glb [--triangles N]`.** The stand-in
  has no skin: the surface is cut where one bone's hold gives way to the next, each piece is capped,
  reduced (3,000 triangles in all by default) and hung on its joint as a rigid part, coloured from
  the model. Skeleton, joint names and motions are the same as the full model's, so a motion
  blocked on the stand-in plays on the full model unchanged. Pieces overlap or part a little at a
  bend; that is expected. Small pieces (fingers, toes) join the piece they hang from.

- **Jaw, neck/spine twist share, oblique thumb axis, and volume-preserving muscle/PSD deformers (`rig-template`, `constraints`, `corrective-shapes`).** `rig-template --archetype human` adds a dedicated `Jaw` bone, `SpineTwist`/`NeckTwist`/`LeftForeArmTwist`/`RightForeArmTwist` twist-share bones driven by `copy_rotation` constraints, and `LeftThumb1..3`/`RightThumb1..3` oblique CMC roll axes; `constraints --type stretch_to` provides volume-preserving (`1 / sqrt(s)`) muscle/bulge bones; and `corrective-shapes` builds Pose-Space Deformation blendshapes at extreme joint bends.

## Animals and creatures (`reference-loft` + `creature-rig`)

`reference-hull` and `layer-rig` assume an upright two-legged figure. On a four-legged animal, outline carving cuts away the neck, head, and hind legs because front and rear views cannot see neck width and forelegs line up in front of hind legs. Build four-legged animals, birds, winged monsters, and crawlers with `reference-loft` and rig them with `creature-rig`:

    forge-ultimate reference-loft SPEC.json 1-loft-full.glb [--views views.json]

Each part sweeps a centripetal Catmull-Rom spine with parallel-transport Bishop frames, monotone PCHIP radii, and FANA `FourierSectionKnot` cross-section harmonics (`belly_drop`, `pinch`, `squareness`, `ak`/`bk`), blended via `C2` polynomial `fieldSmoothUnion` / `fieldSmoothSubtract`. `side` gives `origin_px` and `pixels_per_meter` of the side drawing (facing left unless `"faces": "right"` is set); `front` gives `pixels_per_meter` (or omit `side`/`front` to pass direct 3D `[x_m, y_m, z_m, side_m, deep_m]` stations). Each part has `name`, `stations`, and optional `mirror`, `blend_mm`, `cut` (hollows such as nostrils, mouth, or inner ear cup), `separate` (separate glTF mesh such as a saddle or collar), and `colour` (sRGB 0–255, kept with `grain` where no drawing looks; when omitted, `reference-paint` propagates linear-light colour harmonically across unseen inner-leg and dorsal surfaces). `reference-loft` also embeds world-space station landmarks in `asset.extras.forge_loft_skeleton`, which survive `game-weight`, `reference-paint`, `paint-gaps`, and `reference-emboss`.

Finish with `game-weight`, `reference-paint --detail-from 1-loft-full.glb`, `paint-gaps`, and `surface-check`, then rig as a creature:

    forge-ultimate creature-rig 4-filled.glb 5-rigged.glb --archetype auto --pictures rig-pictures

(`layer-rig --archetype quadruped|winged|arachnid` forwards to `creature-rig` as well.) `creature-rig` preserves 100% of UVs, colour textures, normal maps, and `--rigid` parts, uses embedded loft landmarks (or medial cross-sections on external models) with geodesic surface-distance skinning, embeds `trial_walk`, `trial_trot`, `trial_idle_look`, and `trial_each_joint`, and works directly with `stand-in`.

## Vehicles and hard-surface craft (`reference-loft` with planform parts)

A ship, plane or similar is drawn as top / side / front views, and the outline carver only
understands views taken around an upright figure. Build it with `reference-loft` and 3D metre
stations (`[x, y, z, side, deep]`, nose toward +Z), measured off the top view (widths) and the side
view (heights). Lift the whole craft above the floor: the loft clips below y = 0 unless
`"floor_clip": false`, and other tools treat y = 0 as the floor.

- **Bodies, prongs, horns: tubes whose spine runs nose to tail.** Then the cross-section stays
  level: `side` is the half-width seen from above, `deep` the half-height seen from the side.
- **Wings, fins, blades: `planform` parts, never tubes.** A tube whose spine runs sideways twists
  its cross-section, and strips laid side by side never join into one sheet. A planform is the
  outline traced in one view, given thickness and bent:

      {"name": "wing", "mirror": true, "blend_mm": 140,
       "planform": {"axis": "y", "outline_m": [[u, v], ...], "bend_along": "u",
                    "bend_m": [[u, offset], ...], "half_thickness_m": [[u, t], ...],
                    "edge_taper_m": 0.35, "edge_ratio": 0.3}}

  `axis` is the sheet's normal (`y` for a wing seen from above, `x` for a fin seen from the side);
  `(u, v)` are the other two axes in x, y, z order. `bend_m` (smooth through its knots) moves the
  sheet along its normal, e.g. a wing drooping toward its tip; thickness is measured square to the
  bent sheet. `edge_taper_m` thins the sheet toward its outline. Start the outline inside the body
  and let a wing's leading edge grow from zero width, or the root shows as a step.
- **Views for grading and paint may look straight down.** In `views.json` give a top view
  `"toward_camera": [0, 1, 0], "up": [0, 0, 1]`; `reference-paint`, `reference-agreement` and
  `review-picture` honour it. Give each view its own image with everything but that drawing blanked,
  when drawings on a sheet overlap in rows or columns.
- **Concept sheets disagree with themselves.** Front views are often drawn at another scale or in
  perspective. Take lengths and widths from the top, heights from the side, and say which view lost.

Worked example: `Forge Characters/White Star/` (`tools/make_loft.py`, `tools/build.sh`).

## What the first pass can and cannot do

On the reference armored character sheet, with a plan naming the shell, sword, staff, nunchaku and front skirt
panel: outline match 95 to 98% in all four views; drawn detail that is real shape 0.36 at full
detail; 60,000 triangles with a 2048 colour map; shell, sword, staff and nunchaku hard and separate,
the shell holding the spine still; the skirt panel swinging; no holes; about 20 seconds.

It cannot yet: separate resting cloth into layers; find depth no outline shows (how far an arm
stands off the body is taken from its twin on the other side); see the side no drawing shows (it
is coloured from the mirror image of the other, limb by limb); make fingers where the drawing only
gives a mitten outline. Those are what the critique rounds and new tools are for.

## What a generated model has that the first pass does not

A Tripo model of the same character (1.9 million triangles, one fused closed surface, 632 charts on
4096 maps) was graded with the same tools, 2026-11-28:

| | Tripo | Forge first pass |
|---|---|---|
| Outline match to the drawings | 0.88 to 0.96 | 0.95 to 0.98 |
| Drawn detail that is real shape (`sculpted_score`) | 0.55 | 0.36 (0.58 with `--ignore-below 0.08 --contrast 0.2 --depth-mm 4`) |
| Drawn detail left as paint only | 3.5% | 21% |
| `surface_relief_mm`, front view | 7.4 | 5.2 |
| Colour darker than real materials | 9% | 4% |
| Separate parts | none: weapons, shell and cloth are one surface | what the plan names |

What to take from it:

- **Its form has real depth.** Pouches stand centimetres proud, the hood overhangs, arms are clear
  of the torso. Forge's first pass is a carved outline with a few millimetres of engraving. The
  edge score does not see this: a flat engraving in the right places scores well. Look at the bare
  shape (`review-picture`), and watch `surface_relief_mm`, before believing the score.
- **It keeps detail in the surface, not in a normal map** (its normal map is almost flat), at edges
  of about 2.6 mm. A game copy then needs that detail baked into a normal map: `reference-paint
  --detail-from FULL.glb` now does that.
- **Its roughness varies across the model** and its metal channel is near zero. `reference-paint`
  now writes a roughness and metal map, from the plan's materials or from colour.
- **Raised forms.** `reference-raise` and the plan's `raised` kind push a pouch, plate or belt out
  as a solid form. Still behind: the edges of raised forms are ragged, and the heights are the
  agent's judgement.
- **Its colour map is padded right to the edges.** `reference-paint` now pads 32 texels.
- It does not match the drawings as closely, bakes more shadow into its colour, and fuses everything.

## Where each tool is documented

- Building and finishing: `CHARACTER_FINISH.md`
- Grading: `REFERENCE_REVIEW.md`
- Recipes, cloth layers, relief, garments: `LANGUAGE.md`
- Polygonal radial-edge editing, retopology, smooth subdivision, bevels, cages, Delta Mush, and all-quad skeleton skinning: `BLENDER_TOOLS.md`
  - **Editable mesh & audit:** `mesh-roundtrip`, `select`, `mesh-ops` (`extrude_faces`, `inset`, `loop_cut`, `bridge`, `fill_hole`, `grid_fill`, `dissolve`, `tris_to_quads`, `edge_collapse`, `knife`, `bisect`, `symmetrize`), `mesh-clean`, `mesh-analyze`
  - **Shape quality & retopology:** `remesh` (`--voxel` Surface Nets, `--quad` joint-aligned 4-RoSy retopology), `subdivide --smooth` (Catmull-Clark / Loop + creases & multires), `bevel` (superellipse miters + hardened normals)
  - **Shells, smoothing, cages & quadruped skinning:** `solidify`, `shrinkwrap`, `weld`, `smooth` (Taubin), `corrective-smooth` (Direct Delta Mush joint-pinch relief), `deform` (`lattice`, `surface`, `mesh`, `laplacian`), `skin-mesh` (100% quad skeleton-graph & `reference-loft` skin builder with auto-rigged skeleton)
  - **Surface sculpting, SLIM UVs, cage baking, custom normals, data transfer & line-art:** `sculpt` (`--from-sheet` drawn-line sculpting on rigged/unrigged GLBs + 10 goal ops including Kelvinlet `move`), `uv-seams` + `unwrap --method slim` + `uv-pack` (hidden-camera seams, flip-free SLIM/LSCM, per-part texel density & UDIMs), `bake` (selected-to-active smooth cage ray-caster across 8 map types in full $90^\circ$ MikkTSpace with no $60^\circ$ cap), `normals` ($\text{area}^2 \times \text{angle}$ split normals), `data-transfer`, `dirt` (pointiness + AO wear), and `line-art` (3D silhouette/crease/border/intersection strokes + exact EDT Chamfer sheet grading)
  - **Bone-heat skinning, constraints, PSD corrective shapes, modular metarigs & skeleton edits:** `weights` (`--heat` Baran & Popović cotangent-Laplacian bone heat with BVH visibility & parting-seam guard + `--op normalize|limit|clean|smooth|mirror|proximity|gradient`), `constraints` (8 constraint families including DLS `ik` & `spline_ik`, persisted in `asset.extras.forge_constraints` and `CharacterPackage` `manifest["constraints"]` for `ForgeCharacterImporter.cs` / `ForgeRigConstraints.cs` in Unity), `corrective-shapes` (PSD Dual-Quaternion + Delta-Mush joint blendshapes & pose-angle morph weight tracks), `rig-template` (`human` with `Jaw` + `SpineTwist`/`NeckTwist`/`ForeArmTwist` + oblique `Thumb1..3` CMC roll, `quadruped` with 4-beat lateral walk, `bird` with 3-segment wings), and `skeleton` (`roll`, `subdivide`, `symmetrize`, `align`, `rename_sides`)
  - **F-curves, clip filtering, NLA layering, clip mirroring, XPBD cloth, hair rods & sim baking:** `curves` (Schneider cubic Hermite/Bezier fitting + `hold`/`scale_time` edits), `clip-filter` (`euler_filter` flip/spike fix, zero-phase `butterworth` in $SO(3)$ by joint group, `decimate`, `clean`, `relax`, `push`, `breakdown`), `layers` (upper-body NLA layering over walks with dorsal shell lock & `< 10 mm` foot slip), `mirror-clip` + `pose-library` (world-space $X=0$ clip reflection passing `motion-check` + named pose catalog), `xpbd` (Welsh-Powell graph-colored XPBD cloth on hanging panels only with live skinned-body BVH + 5-ray parity collision and `0` body penetrations), `hair` (guide strands, clumped children, Cosserat rod relaxation & ribbon cards), and `bake-sim` (`bones` glTF tracks or `vat` GPU Vertex Animation Textures with content-hash caching)
  - **Poisson scatter + GPU instancing, smooth SDF booleans, FBX/USD/SVG/OBJ/PLY/STL IO & Metal path-tracing:** `scatter` (Bridson Poisson-disk surface/volume scatter + `EXT_mesh_gpu_instancing`), `sdf` ($C^2$ smooth `union`/`subtract`/`intersect`, `fillet`, `offset`, `smooth` via Dual Surface Nets), `export-mesh` (clean-room Binary FBX 7500 with `BindPose` + `Skin` + `AnimationStack` + `ufbx` round-trip verification for Unity & Unreal, plus Pixar `.usda`), `import-svg` / `extrude(profile: "...svg")` & `import-mesh` (`.svg` Bezier/mask/stroke extruder + `.obj`/`.ply`/`.stl`), and `render --path-trace` (Apple Silicon `<metal_raytracing>` multi-bounce path tracer with two-buffer convergence measurement, Albedo+Normal AOV denoising, and 16/32-bit OpenEXR output)

## Reconstructing layered subjects from an overlapping turnaround

Use these plan fields when the drawings justify them. They are optional. They describe authoring decisions for *this* sheet. Author new coordinates and dimensions for each new subject.

| What you can see | What to enter | What to inspect after the build |
| --- | --- | --- |
| A profile arm, hand, shell or carried item hides the torso | Add `body_sections` with calibrated `front_view`, `profile_view` and named `parts`. Each part has `rings` of five full-sheet pixel coordinates, ordered as height in the front drawing, left and right in the front drawing, then first and last horizontal coordinate in the profile. Add stations where the part changes shape. A named plate can own its own volume. Record the source of hidden extents in the plan. | Render the bare body and the equipped body in oblique clay. Sample depth change on broad smooth areas. Check the silhouette of each input view, real finger gaps and the border under the arm. |
| A pouch has a visible side seam, or a mount has an observable thickness | On that prop add `mount_profile` with a perpendicular `view` and `bands`. Each row is the side-view full-sheet height, leading edge and trailing edge. Outline the separate item in its owning view. | Compare the exported near and far seams to the trace. Hide the item and inspect the supporting torso from both sides. |
| A belt or loop supports several objects | Give `attachment_bands` unique names. Use `body_belt` with its `support`, `carries`, `height_m`, `width_mm` and `thickness_mm`. Supply `support_limits_x_m` where touching limbs make a body cross-section ambiguous. A rear `retainer` uses two `socket_x_m` values on its support. Record the visible wraps and which return path is inferred. Assign the band’s `material` and, when its carried objects share a bone, their common `rigid_joint`. Separate props accept the same explicit joint. | Slice through the actual exported mesh above, at and below the mount centre. Inspect contact with each carried piece and its support. Inspect the belt in profile for a loop around an arm. |
| A cloth edge crosses the shoulder in profile and finishes at different heights front and back | Trace the edge under `hanging_cloth`. Use `placement.support_mesh` and, where needed, `depth_rails` from another view. The rails accept `clear_support` and corroborating `silhouette_views`. Document any `mirror_x` inference and trace asymmetric visible endpoints separately. | Rotate around both caps and the shell. Check the inner and outer faces and move each shoulder independently. |
| The garment follows the hips or thighs, with a free hem spanning between them | Use `hugs`, `offset_mm`, `thickness_mm` and `placement.support_mesh`. Set `support_follow` in 0–1 as supported by the construction. For cloth spanning a concavity, supply `span_width_mm` and `span_max_slope`. | Check the attached seam and free end separately. Sample the knee lift, walk and joint test on the skinned export. Check penetration and edge elongation. |
| A lip, buckle rim or similar form has an observable border | Give a `raised` region a signed `height_mm` and a `shoulder_mm` transition. Trace narrow rims separately from their centres. Treat sub-profile-scale relief as inferred. | Inspect under raking light and compare the original front and profile at native resolution. |

For an equipment-free control, omit both `attachment_bands` and the prop tracings they reference. For a fitted body, adding a mark for an independent prop must preserve the independently authored support underneath. The old silhouette carve remains available for plans without an independent body volume.

Use `--paint-size 768` for a quick comparison. The normal default is 2048. The build saves the original paint inspection, repairs detected blank patches, checks the surface again and names the exported asset under `delivered_model`. A character also gets a final check after rigging. Inspect the `final-surface-check.json` report and verify the exported rest pose and embedded motions. A clean surface report alone cannot detect an implausible fold, floating accessory or incorrect finger count.

Keep the native model separate from comparison assets. Preserve the first-run export, record the sheet and plan digests, and photograph all products with a shared camera, size normalization, fixed lights and the same rotation speed. A cross-view fit uses the input views again and measures consistency with the supplied drawings. Other angles reveal unobserved geometry and benefit from independent visual review.

For a rigged character with traced arm-to-trunk partings, exercise each arm. The native binder preserves a reviewed upper-arm side and vertical extent before its waist-proximity fallback. Inspect the closure faces, the apparent thickness of both moving upper arms and the sealed torso. A short edge can still belong to the wrong part.

Inspect rig-created closure triangles in the textured export as well as in clay. When a cut crosses an atlas seam, each new closure face takes UV coordinates within one nearby painted triangle. Preserve the original image bytes and all skin and vertex streams. Rotate the finished material under filtering and compare the arms-out pose; sampling unused atlas space can show up as a few bright flecks even when the surface checker reports complete coverage.

For several materials sharing one mesh, add `material_regions` to the plan. Each entry specifies `name`, `mesh`, a `material` such as `skin`, and `views` containing a camera name under `view` and a source-sheet polygon under `polygon_px`. Review visible regions in more than one view. Explicit `roughness` and `metallic` values use the 0–1 interval. Use this when colour is ambiguous, for example an ochre muzzle beside a brass buckle. The first pass applies these assignments after gap filling and names the resulting asset `4-materials.glb`. Inspect the material on the textured surface under studio lighting and retain the pre-assignment audit. An existing painted model can take the same correction with `reference-material-regions MODEL.glb OUTPUT.glb --views VIEWS.json`.

## Depth, overlaps, carried gear visibility, and matched-light diagnostics

Three checks separate a clean first-run game character from a flat silhouette carve. `model-from-sheet` runs all three automatically when present in `plan.json` (and writes `visibility-check.json`, `overlap-check.json`, and `light-check.json`), and each is also a standalone command for iterative critique:

1. **Verify what is actually visible (`part-visibility` / `visibility_checks`).**
   A sword or staff can exist in the GLB and still be buried inside a rear shell or shoulder mantle. Name carried parts and their axial segments (such as `grip`, `guard`, `upper_sheath`, `lower_sheath`, `ferrule`) under `visibility_checks.parts`. `part-visibility` compares isolated vs assembled pixel coverage across calibrated views (`front`, `profile`, `rear`, `three-quarter`) and oblique turntable angles (`0..315°`), names the exact occluding meshes (`occluded_by`), reports median depth clearance over the body, and slices every `attachment_bands` / retainer band across three elevations to verify physical mount contact (`largest_mount_gap_mm <= 4 mm`). When a back-carried weapon leans across views, fit its multi-station profile and retainer loops under `carried_assemblies`.

2. **Build the overlaps that create physical depth (`overlap-check` / `overlap_checks`).**
   Author overlapping gear in physical back-to-front order so every crossing casts real contact shadows under changing light:
   - `scute_relief`: subdivide along plate/carapace seams and carve rounded channels + crowned scutes while guarding foreground occluders (`exclude`).
   - `layered_straps` & `buckles`: sweep closed rounded-rectangle leather rails (`torso_strap: true` for baldrics that bridge `Hips -> Spine -> Spine1` without arm pull, or `rigid_joint` for belt tongues) and closed open-centered rounded-rectangle hardware frames + prongs (`visibility`: `0` full, `1` upper/lower rail revealed, `2` prong end revealed), synthesizing clean inpainted leather and patina metal tiles directly from the sheet.
   - `pouch_flaps`: build closed two-sided rolled leather closures over `owner` + optional `co_support`.
   - `hood_openings`, `limb_wraps`, `conforming_folds`, `carrier_faces`, `plate_facets`: rig-aware conforming edge refinement and Jacobian-transported normal/tangent sculpting that preserve skeleton, skin weights, and animations. `carrier_faces` seats a crossing diagonal strap *above* a horizontal chest belt while tucking the horizontal belt *behind* foreground pouches (`body < horizontal_belt < diagonal_strap < pouches`), and `plate_facets` / `conforming_folds` honor foreground `occluders` so cloth folds and plate rims never bulge through belts or pouches. Verify the resulting ray order with `overlap_checks` (`forge-ultimate overlap-check`).

3. **Diagnose colour and shadow under matched and reversed lights (`light-check` / `review-picture --direct-pbr --key`).**
   - When skin, scutes, or cloth look metallic or washed out, inspect the actual glTF PBR maps rather than guessing from unlit colour: `forge-ultimate light-check MODEL.glb --out DIR` audits per-part effective roughness, metalness (`false_metallic_warning` when non-metal regions carry `metal > 0.10`), and `KHR_materials_specular` dielectric weight, and writes matched `unlit`, `clay`, and `--direct-pbr` renders. Use `surface_calibration`, `post_flap_calibration`, `material_depth`, and `post_surface_calibration` to zero false metallic stippling on organic surfaces, bound dielectric F0, and separate palette tone ranges without creating neutral unpainted texels.
   - Reverse the key light (`review-picture MODEL.glb left.png --direct-pbr --key -0.62,0.38,0.68` vs `--key 0.62,0.38,0.68`, or `--key` in clay mode) to verify that plate rims, hood welts, belt crossings, and cloth folds reverse their lit/shadow flanks from real 3D geometry rather than baked drawing shadow.

4. **Separate projection seams from joint-sealing closures and track cloth clipping (`seam-check`, `cheek-repair`, `closure-repair`).**
   - `model-from-sheet` automatically runs registered 3-pass inspection (`direct-pbr` lit | `unlit` base colour | uniform neutral-gray `clay`) across oblique turntable views (`seam-and-closure-check.json` and `seam-check/three-pass-yaw-*.png`).
   - **Projection seams on an unseen side (`projection_seam_repairs` / `cheek-repair`):** A jagged dark stripe that persists in unlit base colour and disappears in uniform neutral gray is a baked projection seam. When the turnaround sheet leaves one profile unseen, `projection_seam_repairs` (or automatic unseen-side transfer) samples clean skin from the observed side using 2D harmonic relaxation over excluded donor markings (`donor_marks_profile_px`), protects intentional features on the target side (`observed_scar_profile_px`, `eye_mask`), pads 3 texels into empty UV gutters, and marks the region as inferred in `asset.extras`.
   - **Joint-sealing closures (`joint_closure_repairs` / `closure-repair`):** `layer-rig` records every triangle and boundary loop it creates when sealing a cut arm-to-rib bridge under `meshes[body].extras.forge_joint_closures` (preserved across post-rig subdivision passes). During `model-from-sheet`, `applyJointClosureRepair` inspects closure visibility with the arm lowered and raised, automatically derives lateral upper-arm skin volume restoration (`lateral_m`, `height_m`, `front_m`, `rise_m`) and torso carrier contact pins (`protected_slice_top_m`) from each model's geometry so curved skin stays outside the flat seal without disturbing belt mounts, and splits/corrects opposing closure shading normals and tangents while preserving joint weights.
   - **Posed cloth clipping & internal sheet tracking:** `seam-check` measures 5-ray-parity confirmed cloth-inside-body intersections (`confirmed_over_3mm` frequency and `max_mm` depth across embedded clips, plus `vs_baseline` deltas against the pre-closure model) and slices closure sheets above the belt line so any cloth clipping tradeoff or remaining internal closure overlap is reported explicitly.

See `examples/character-plan.json` for a complete worked example recipe containing hand-reviewed outlines, multi-view cross-sections, thickness estimates, overlap stacks, carried weapon segments, unseen-cheek scar/donor guards, and material calibrations for a four-view turnaround sheet.

## Coordinate-free AI planning (`propose-plan` + `compile-plan`)

AI agents make clean semantic decisions (`hanging_cloth` vs `torso_strap` vs `rigid_pouch`, `leather` vs `brass_hardware`) when looking at numbered Set-of-Mark overlays, whereas guessing raw sheet pixel coordinates or millimeter amplitudes in text is brittle. `propose-plan` and `compile-plan` split perception/geometry from semantic labeling:

1. **Set-of-Mark closed region decomposition (`som/regions-<view>.png` + `proposal.json`).**
   `propose-plan` carves a fast coarse reference hull (`0-coarse-hull.glb`), partitions every calibrated view into edge-snapped closed regions with `[1]..[N]` pill badges, and emits `96x96` zoomed micro-crops for hardware buckles (`som/hardware/*.png`) and contour crossings (`som/crossings/*.png`). In `labels.json`, the AI assigns region IDs (e.g. `{"view": "rear", "ids": [5, 16, 19, 26, 27]}`) instead of tracing polygon coordinates; when foreground straps split an underlying belt or scabbard into several segments, listing all segment IDs in `ids` bridges them automatically.
2. **Front + three-quarter stereo triangulation for profile-occluded gear (`depth_mm`).**
   When a `90°` profile view is blocked by an arm or shell, `propose-plan` matches `front` regions along the exact epipolar ray in any oblique (`three-quarter`, `~20..65°`) view relative to the coarse 3D hull, solving out-of-plane `depth_mm` from horizontal disparity (blending gracefully into height-normalized equipment priors when self-occluded in the oblique view as well). `reference-hull` honors `depth_mm` directly on single-view `prop` outlines so wide pouches stay flat-backed rather than turning spherical.
3. **Hull-tangent inclined back-carry & blocked-retainer solver.**
   For `inclined_weapon` and `retainer_loop` assignments, `compile-plan` fits a rigid straight 3D centerline `axis_rear_z_m: [top_z_m, bottom_z_m]` connecting exposed profile tip observations while enforcing `>= 3.5 mm` clearance outside the mid-back body/carapace hull, and places crossing rear retainer loops (even when completely blocked in profile) tangent to both the hull and weapon axis.
4. **T-junction overlap graph, Dijkstra arm-parting seams, and automatic clean texture donors.**
   `propose-plan` detects contour T-junctions and double-T amodal continuations to propose `order_back_to_front`, and when `arms_down` is detected on the front silhouette, traces Dijkstra shortest-valley `keep_clear` parting seams (`P1`, `P2` in `som/parting-candidates.png`) from the armpit crease to the lower wrist/hip concavity notch. During `compile-plan` and `ReferenceGearPasses`, foreground layers automatically populate `occluders` / `exclude` guards on `plate_facets` and `scute_relief`, tuck horizontal `carrier_faces` behind foreground pouches, and mask crossed spans (`+4 px` dilated) so synthesized strap, belt, and scabbard textures sample clean unoccluded sheet hide.
5. **Height-normalized relief priors & semantic dielectric lockout.**
   `compile-plan` derives sub-silhouette millimeter relief (`carapace_scute`, `armor_plate`, `torso_strap`, `carrier_belt`, `pouch_flap`, `limb_wrap`, `hood_opening`) from character height `height_m` modulated by local 2D shading contrast and optional `relief_scale`, locks all dielectric classes (`skin`, `eye_mask`, `cloth`, `leather`, `wood`, `keratin_shell`, `painted_plate`) to `metallic: 0.0` with calibrated roughness and `KHR_materials_specular`, restricts `light_checks.metallic_parts` strictly to `*_hardware` / `*_metal` assignments, and registers `facial_marking` polygons (`eye_mask`, `scar`) as `protect_polygons` in `projection_seam_repairs`.


## Learned detail pass: `tiled-shape` (Forge's own TripoSG engine, CUDA or Metal)

After a model is built (`6-finished.glb`), Forge can re-sculpt its surface with a learned shape model, region by
region, guided by the model itself:

```sh
$F tiled-shape work/6-finished.glb work/views.json detail/shape.glb --weights TRIPOSG_DIR --debug detail/plan
```

- Bands of 0.5 m, whole width (a left/right split runs a seam down the middle: it cut the face and the chest strap in
  two; bands split only past 1.2 m). Each band is sculpted twice, from the front and from the rear drawing, and the two
  cross-fade through the body's depth, so the back (shell, weapons) comes from the drawing that shows it.
- Detail regions are found automatically: hands and head from the rig (vertices led by a `*hand*` or `head` bone,
  stray far vertices dropped), weapons from long thin rigid parts (25 cm+, 3x longer than wide; overlapping ones
  merge). Each is sculpted only by the views that see it and outweighs the bands inside its box (`--detail-boost 8`).
- Output: `shape.full.glb` (full detail, about 5M triangles) and `shape.glb`, the game copy (`--triangles`, default
  1.93M) painted from the drawing (`reference-paint`, normal map baked from the full copy). `--paint off` keeps grey.
- Look at it like any build: face and hands up close (finger count against the drawing), weapons in profile, seams.

## Eyes on the finished product: 24-corner self-inspection & multi-pass repair (`complete-audit`)

Never hand a finished model to the user after inspecting only the 4 orthographic views. Hidden pockets (under-chin, hood crown, inner armpits, crotch/inner thighs, dorsal shell flanks, palms/fingers, inner ankles/toes) are where flat color-filled mush, cross-material bleed, multi-view ghosting, missing AO, pinched fingers, and spiky clay artifacts hide.

Run Forge's native pure-C++20 24-corner completeness auditor directly (or inline inside `tiled-shape` via `--complete-passes 2 --complete-audit DIR`):

```sh
$F complete-audit out/model.glb --out out/complete_audit --passes 2 --fix-out out/model.completed.glb
```

1. **Read all four 24-corner contact sheets visually before approving:**
   - `sheet_A_top_head.png` — front, ±45°, under-chin/overhang, top crown, rear hood
   - `sheet_B_extremities.png` — left & right hands/fingers/extremities (front/palm, dorsal, side)
   - `sheet_C_core_pockets.png` — ±45° chest, left & right inner armpits, crotch/inner thighs, rear hem
   - `sheet_D_rear_base.png` — rear overhang flanks, bottom lip, rear lower limbs, front & inner base/feet
   Each row renders **Clay | Lit Normal-Mapped PBR | Defect Confidence Heatmap** (`RED` = flat textureless color fill, `MAGENTA` = cross-material color bleed / ghosting, `YELLOW` = spiky/rough clay dihedral chatter).
2. **Verify all 7 objective completeness gates in `completeness-report.json`:**
   - `flat_fill_fraction <= 0.08` (real harvested material-swatch 3D triplanar texture + micro-normals everywhere, no dead color-filled pockets)
   - `color_bleed_seams <= 0.05` and `ghosting_score <= 0.06` (chromaticity-consensus blending & guide-part material barriers hold across every boundary)
   - `clay_roughness_artifacts <= 0.06` AND `mesh.clean == true` (`0` holes, `0` open/non-manifold/flipped edges, `0` zero-area faces, `1` piece)
   - `extremity_finger_health >= 0.85` (natural plump separated fingers/toes, zero collapsed spikes)
   - `overhang_hem_separation >= 0.75` (crisp overhanging carapace/garment separation, minimal pinholes)
   - `ao_and_material_coherence >= 0.75` (real non-constant 3D BVH AO baked into `ORM.R` + `occlusionTexture` and active normal-map micro-relief)
3. **Follow `agent_walkthrough` until `ready_for_user == true`:**
   When `--passes 2` (up to `4`) is set, Forge automatically runs targeted multi-pass repair (localized Bilateral Face-Normal Polish-by-Features on flagged clay spikes, material-swatch 3D triplanar texture re-synthesis on flagged flat UV regions, and 16-ray Fibonacci BVH AO baking into `ORM.R`), then re-renders all 24 corners and re-scores. Do not present the finished model to the user until `ready_for_user == true` AND all four contact sheets pass visual inspection.
