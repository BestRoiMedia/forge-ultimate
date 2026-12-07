# Character finishing: emboss, shadow-lift, layer-rig

Three commands take a character Forge built from drawings and get it ready to move in a game.
Each reads a self-contained GLB and writes a new one; the source file is never changed. Every part
keeps its node, name, material and texture layout. They are meant to run in this order:

```sh
build/forge-ultimate reference-emboss model.glb 1-embossed.glb --views views.json --mesh body --region "lower legs and feet"
build/forge-ultimate shadow-lift      1-embossed.glb 2-lifted.glb
build/forge-ultimate game-weight      2-lifted.glb 3-light.glb --triangles 60000
build/forge-ultimate layer-rig        3-light.glb 4-rigged.glb --rigid shell --pictures rig-pictures
```

Grade each step with `reference-agreement` (see `REFERENCE_REVIEW.md`). `review-picture MODEL.glb
PICTURE.png [--yaw DEG] [--pitch DEG] [--centre X,Y,Z] [--width-m M] [--size WxH] [--colour]` draws
a model from any side in grey clay or its own colour, for a close look.

## reference-emboss: painted detail becomes shape

`reference-agreement` reports drawn edges as `painted_only` when wraps, seams and folds exist in
the colour but the surface under them is smooth. `reference-emboss` refines the surface there and
moves it in and out by a few millimetres, following the calibrated drawings:

- A thin dark line (a seam, the gap between two wraps) is cut in as a groove.
- A band lighter or darker than its surroundings stands a little proud or sits a little back.
- Brightness is compared with its own surroundings inside the figure, so the page and broad
  lighting do not count. Faint mottling (weave, dirt) is left as paint (`--ignore-below`).
- Every drawing that faces a spot contributes, weighted by how squarely it faces it. A spot no
  drawing faces borrows from its mirror image (x to -x) unless `--no-mirror` is given; the report
  counts those points.
- `--mesh NAME` and `--region NAME` (a named region of the views file) limit the work. Points on the
  border of a region do not move, so no step opens.
- Triangle edges in the chosen area are split to `--detail-mm` (default 3). Texture layout, vertex
  colours and seams are carried through the split. `--depth-mm` (default 3.5) is the furthest any
  point moves.

On the fresh reference armored character rebuild, lower legs only: `sculpted_score` for that region 0.03 to 0.67
(whole character 0.22 to 0.30); the body part grew from 57,198 to 894,182 triangles; typical
movement 0.8 mm, largest 3.5 mm. After `game-weight` to 60,000 triangles the region still scores 0.63.

Limits: depth is inferred from light and dark, not measured. A printed pattern or a stain is
embossed like a seam. The agreement score confirms shape now sits where the drawn edges are; it
does not confirm the depth is the right way round. Tangents are not recomputed.

## shadow-lift: painted-in shadow comes out of the colour

A colour map made from lit drawings carries their shadows, and a game engine then adds its own on
top. `shadow-lift` finds areas darker than the same material around them over a wide stretch and
brightens them towards it. Nothing is darkened. Materials are told apart by hue, which shadow does
not change. Only base-colour images change.

`--strength` (default 1) scales the correction; `--max-gain` (default 2.5) caps it, so a shadow
painted nearly black is only partly recovered. The report gives the average brightening per image
and `colour_darker_than_real_materials` before and after, measured from four sides.

On the armored test character that share fell from 3.7% to 1.2%.

Limits: a truly darker patch of the same hue (a stain, a darker cloth of the same colour) is lifted
too. Fine dark lines are untouched by design. Normal, roughness and occlusion maps are not changed.

## layer-rig: a skeleton that keeps the layers together

Skinning every part of a layered character on its own makes straps and cloth tear away from the
body. `layer-rig` binds only the body to the skeleton:

- **Joints come from the body's outline**: where the legs part, where the gap under each arm
  closes, how far the hands hang, where the line of the arm meets the top of the shoulder. Arms
  held straight out are handled by a simpler rule. The 21 joints use the common humanoid names
  (`Hips`, `Spine`, `LeftUpLeg`, ...).
- **Cloth takes the weights of the body surface beneath it**, then is smoothed along itself, so it
  follows the limb it lies on.
- **Hard parts follow one bone as a rigid piece**: nodes marked with `extras.forge_kind`, and parts
  named with `--rigid NAME` or `--rigid NAME=JOINT`. A hard part hung on another hard part moves
  with it.
- **A hand resting against the hip does not drag the hip along.** Forearm and hand keep only what
  can be reached from the fingertips along the surface. Cloth at the hip that was built fused to
  the hand stays with the waist, and the few triangles joining them are removed
  (`fused_hand_to_hip_triangles_removed`).
- What sits above the neck turns with the head.

Two short test motions are added unless `--no-trial-motions` is given: a walk on the spot and a
stretch (one knee up, arms out, a twist, a bow). The report measures, through both, how much each
layer's distance to the body beneath it changes and how much its edges stretch. With `--pictures
DIR` it reads the written file back as a viewer would and writes pose sheets (colour and clay) and
a short video of each motion.

On the armored test character (60,000-triangle copy): cloth on the torso and arms stays within 5 mm of the body
(99th percentile); the cowl and face reach about 30 mm when the head turns, which is why
`layers_stay_on_the_body` reads false there; 71 fused triangles were removed.

Limits: joint placement is a starting point read from the outline, not anatomy. Cloth swings only
for parts given with `--cloth`; cloth that was built as part of the body's own surface cannot. The test motions are there to show
the skinning, not for use in a game; real motion comes from `retarget` or `motion_match`. The jaw has no joint. Emboss before rigging: `reference-emboss` refuses a skinned part.

## reference-raise: a region stands proud as a solid form

Embossing engraves edges a few millimetres deep. A pouch, a plate or a belt is not an engraved
outline: the whole thing stands out from what is behind it.

```sh
build/forge-ultimate reference-raise model.glb raised.glb --views views.json --view front \
    --outline "142,296 212,278 212,321 142,338" --height-mm 22
```

The surface the named drawing sees inside the outline is refined and pushed out along its own
direction by `--height-mm`, with a rounded shoulder `--shoulder-mm` wide. A negative height presses
a region in. Calls stack: raise a chest plate, then the pouches on it. `surface_relief_mm` in
`reference-agreement` rises as forms gain depth.

Limits: the height is the agent's judgement; nothing measures it. Steep sides stretch the
triangles there and can look ragged. Only what that one drawing sees is moved.

## reference-paint: colour, roughness, metal and normal maps

```sh
build/forge-ultimate reference-paint light.glb painted.glb --views views.json \
    --detail-from full-detail.glb --material sword=metal --material staff=wood
```

Every part without a colour map is unwrapped and painted from the drawings (the drawing that faces
each texel most squarely and can see it; the unseen side from the mirror image, limb by limb).
Each part also gets:

- a **roughness and metal map**: from `--material PART=metal|wood|leather|cloth|skin|bone`, or texel
  by texel from colour (brassy yellow reads as metal; the rest is rougher the duller and darker it
  is; bright spots read as worn smooth);
- with `--detail-from`, a **normal map** holding the surface directions of the fuller-detail copy,
  so the lighter model is lit as if it still had that detail. `review-picture --normal-maps` shows it.

Paint before rigging. Maps are padded 32 texels past each chart.

Limits: roughness from colour is a guess; name materials in the plan where you can. The bake takes
directions from the nearest points of the fuller copy, not by casting rays, and is capped at about
60 degrees off the surface.

## reference-critique: "it is in the drawing and not in the model"

A tracer only builds what it detects. Detail it never picks up stays missing however often the
build runs. `reference-critique` is the look that catches it, written for an agent to run on its
own work:

```sh
build/forge-ultimate reference-critique model.glb --views views.json --out critique/round-1
# look at critique/round-1/tile-N.png, write findings.json, change the build, then:
build/forge-ultimate reference-critique new.glb --views views.json --out critique/round-2 \
    --previous critique/round-1/critique.json --findings findings.json
```

- Every drawing is cut into tiles (`--tile-m`, default 0.22 m). Each is graded for how much of its
  drawn detail is not real shape. The worst from each drawing are enlarged four times as
  `tile-N.png`: drawing, model colour, model shape alone.
- The agent looks and writes what the drawing shows that the shape lacks, in plain words, to a
  findings file: `[{"tile": "...", "shows": "...", "plan": "...", "not_real_shape_when_noted": 0.8}]`.
  This is a statement about the drawing. It does not depend on a tracer having found anything.
- On the next round each finding is marked `still open`, `improved, not finished`, or ready to be
  looked at again, from its tile's own measure. A finding is never dropped because a build ran.
- `how_to_use` in the report repeats these steps for an agent that has not read this file.

The fix for a finding is to author the missing thing directly, not to run the same tracer again.

## reference-panel: cut a piece of cloth out of the drawing

For cloth the drawing shows as a separate piece but the model only has as paint:

```sh
build/forge-ultimate reference-panel model.glb with-panel.glb --views views.json --view front \
    --outline "227,423 305,423 306,557 270,577 237,603 228,560" --name skirt_front
```

- `--outline` is the cloth's outline as the agent sees it, in the sheet's pixels. A rough trace is
  enough: each stretch is pulled onto the strongest drawn edge within `--snap-px` (default 5).
- Patches much darker than the cloth, where what is behind shows through, are cut as holes.
- The panel is a thin closed sheet, one cell per drawn pixel, coloured from the drawing. It hangs
  plumb from its top, a set gap in front of the surface already there (`--offset-mm`), standing
  further out only where the body bulges; `--hugs` makes it follow the surface instead.
- It is its own named part, marked as cloth, so `layer-rig --cloth NAME` lets it swing.
- Where the cloth's colour differs clearly from what is behind it, `--seed X,Y --within X0,Y0,X1,Y1`
  finds it by colour instead of an outline.

On the armored test character the front skirt panel was found this way: the critique's tiles for it went from 0.82
and 0.68 "not real shape" to 0.34 and 0.27.

Limits: one drawing gives the outline and the colour; depth is "hanging in front of what is there".
The old painted cloth is still on the surface behind the panel. Threads thinner than a pixel are lost.

## surface-check and paint-gaps: no holes, no blank patches

```sh
build/forge-ultimate surface-check model.glb          # exit code 2 when it finds a fault
build/forge-ultimate paint-gaps model.glb painted.glb
```

`surface-check` reports, per part, rims of open surface and which of them are holes (a rim that a
patch much smaller than the part would close), and how much of the surface has no paint. Blank
paint is the colour map's own background showing on the surface, or, on a map packed full, bright
colourless texels where such texels are rare. Repeating materials are not judged.

`paint-gaps` gives every blank texel the colour of the painted surface nearest to it across the
model, so the fill crosses the map's seams. It has the right colour and no detail.

Run `surface-check` after every step that changes shape or paint. `layer-rig` also counts open
edges before and after its own work and reports `open_edges_added`, which must be 0.

On the armored test character: no holes in any part. The body had 1.4% of its surface blank, between the legs and
beside the shell where no drawing looked; after `paint-gaps` 0%. Two harness bands still read 27%
blank; their maps are mostly pale and this is probably a false alarm.

## layer-rig additions: fingers, toes, hanging cloth

- **Fingers and toes.** Found by sweeping back from the tips of each hand and foot: each tip is its
  own island of surface, and where two islands meet is the web between two digits. Each digit gets
  two joints (`LeftHandFinger1`, `LeftHandFinger1Mid`, `LeftToe1`, ...). A mitten hand gives none.
  `--no-fingers-and-toes` skips this. The reference character has three per hand and two per foot.
- **Hanging cloth.** `--cloth NAME` gives a soft part columns of joints (`Cloth_NAME_3_2`) round the
  spine: a ring for a skirt that goes all the way round, a strip for a panel. The top stays with
  the body. For every motion the columns are swung with weight, drag and the body's limbs to rest
  against, and the result is written into the motion, so it plays in any engine with no cloth
  solver. The rest pose is taken as how the cloth hangs.
- **Arms and what is beside them.** Below the armpit, what belongs to the arm is decided from the
  outline (the stretch the arm takes up at each height), not from closeness. A scrap joined only
  to the arm goes with the arm. Where a hand really is fused to cloth at the hip, the joining
  triangles are written twice, once for each side, each closed with a flat cap, so nothing
  stretches and no hole opens.
- **Cloth that rests on the body stays on it.** Where a layer lies on top of the body (a mantle over
  the shoulders) it takes exactly the weights of the surface under it, so the body cannot show
  through; only cloth hanging clear, or in front of an upright surface, is free to differ. Give
  `--cloth` only to pieces that hang. `body_shows_through_by_mm_99th` per part says how far a layer
  sinks behind the body in the trial motions and must stay near 0.
- **A hard plate holds the spine still.** A wide rigid part across the back (a shell, a cuirass)
  cannot bend, so the spine joints it lies across are kept still in the trial motions and, through
  a note stored in the file, in every clip `layer-motion` adds. Without this each twist of the
  chest in a walk slides the plate against the waist. The report names them under `spine_held_still`.
- **Hard parts and arms.** `hard_parts_move_when_only_the_arms_move_mm` must be 0. In the trial
  stretch the arms now move on their own, and the twist of the torso (which a shell does follow)
  comes afterwards as its own beat.

## stand-in: a rigid low-detail copy for blocking

```
build/forge-ultimate stand-in RIGGED.glb STAND_IN.glb [--triangles N] [--smallest-piece SHARE_OF_HEIGHT] [--report REPORT.json]
```

Takes a model rigged by `layer-rig` and writes a copy with no skin: one rigid, capped, reduced
piece per main joint, coloured from the model, on the same skeleton with the same motions. Helper
bones carry no piece; a piece smaller than 8% of the model's height joins the one it hangs from.
The report lists the pieces and the triangle counts. Use it to block motion quickly; the same
motion then plays on the full model.

Helper bones and finger joints made by `layer-rig` are described in `MODEL_FROM_SHEET.md` under
"Built for rigging".

## rig-ready: the checklist before rigging

```
build/forge-ultimate rig-ready MODEL.glb [--fix FIXED.glb] [--report REPORT.json]
```

Checks real size, no transform left on a part, on the floor, centred, facing front, every part
named once (including shared instanced meshes), plain names, triangles only, and nothing in the
file but the model. Exit code 2 when a `must_fix` check fails. `--fix` unshares instanced meshes,
bakes transforms into the points (orthonormalising tangents against inverse-transpose normals under
uneven scale), centres off-centre models, sets the model on the floor, makes names plain and unique,
and removes cameras and lights; it will not bake a model that already has a skeleton. `layer-rig`
runs the checklist and adds a third trial motion, `trial_each_joint`, with the stretch each joint
causes on its own and a 6-pose clay sheet (`trial_each_joint-clay.png`) of the strongest single-joint bends.
See "Built for rigging" in `MODEL_FROM_SHEET.md`.

## layer-motion: motion from a clip library

```sh
build/forge-ultimate layer-motion rigged.glb with-motion.glb --clip walk.fbx=walk --clip idle.fbx=idle --pictures DIR
```

Each clip (FBX or GLB) is carried onto the skeleton by Forge's `retarget` and added to the file as
one more motion. Before that, the skeleton's arms are laid along the clip's own rest directions and
elbow-flexion planes, and the result is carried back top-down with Swing-Twist conditioning along
each arm segment: without this, a clip whose bind pose has the arms held out or split across twist
bones either drives hanging arms through the body or twists the humerus and wrist like a candy
wrapper. When spine joints are held still under a hard shell, `Neck` and `Head` preserve their
world horizon gaze instead of tipping back, and clavicles stay seated in the shell opening. Legs
keep the character's own stance. Cloth joints are swung afresh for each clip. The report gives foot
slide, foot sink and the largest jump between frames.

A file with purchased motion in it is derived from the purchased library: keep it in
`Games/_library`, outside git.

On the armored test character, a walk and an idle from the library play cleanly with arms swinging naturally at the
sides, gaze level, and feet planted.

## Tests

`character_finish_contract` embosses a flat panel from a drawing of three bars and checks the
agreement score rises, the outline holds and a region limit is exact; rigs a blocky figure with a
sleeve, a pack and a sword and checks the joints, that the sleeve goes up with the arm when the
written file is read back, and that hard parts keep their shape; and lifts a dark blot of the same
hue while leaving another material alone. It also rigs a figure with a skirt and checks the skirt hangs when a knee lifts, adds motion from another file, finds a hole and a blank patch and fills the patch, cuts a traced flap out of a drawing with its hole, and runs two critique rounds with a finding.
