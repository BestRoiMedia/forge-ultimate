# Forge Ultimate validation

Implemented and exercised on Mitch's Apple Silicon Mac (Apple M5 Max), 2026-11-26. Forge's runtime uses C++20, Jolt Physics (including XPBD `SoftBodySharedSettings`), `meshoptimizer`, `xatlas`, `cgltf`, Manifold, plus native Metal (including `<metal_raytracing>` hardware BVH acceleration structures and polygon-free `AnatomyFields.metal` compute raymarching) and Apple image/video API bridges. No Blender, Python subprocess, or human GUI appears in the Forge sources or build targets.

## Layered garment panels, occluded underbody separation & knee-lift gate, 2026-11-28

`ReferenceGarment` (`reference-garment`, `reference-garment-check`, and `.forge` `garment_panels(...)`) separates fused lower-tunic/pelvis blocks into independent bloused trouser legs and two-sided hanging cloth panels (`reference_garment_and_knee_lift_contract`):
- **Occluded underbody & trouser continuation:** excises fused skirt-pelvis geometry (`8,832` triangles on the reference armored character, eliminating the `Z = +0.251 m` horizontal ledge at `Y = 0.55 m` and opening the crotch arch up to `Y = 0.785 m`) while preserving `1,878` detached belt-accessory vertices (nunchaku handles & chain links) and hip pouches, and auto-fitting watertight bloused trouser thigh solids (`gather_above_knee_mm = 14.5 mm`) seamlessly into the knee wraps.
- **Two-sided semantic panels (`attached`, `slit`, `free_hem`):** constructs independent watertight manifold shells (`center_tunic_flap` at `3.2 mm` thickness with off-center ragged point, and `left_hip_panel` at `3.0 mm` thickness) with rest-vs-curl drape offset over the thigh colliders, belt-pinch vertical flutes, thigh-catch diagonal folds, and inline `"cloth_cut_edge"` hem fray strands.
- **Untextured Metal gray-clay parallax & 42° knee-lift check (`reference-garment-check`):** verifies topological independence (`independent_panel_components: true`), slit parallax across views (`revealed_trouser_rays` rising from `3,147` in front to `4,079` at ¾ turn), and pinned-belt XPBD cloth deflection over a `42°` lifted left knee (`272.4 mm` knee advance, `> 60 mm` free-corner lift, `0.0 mm` belt-seam drift, and `0.0 mm` thigh penetration).

Limits: `reference-garment-check` uses a kinematic hip/knee test articulation with quasi-static XPBD cloth settle for untextured clay verification rather than authoring full skeletal skin weights on unrigged meshes.

## Universal cross-section & surface relief (characters, props & architecture), 2026-11-28

`ReferenceRelief` (`schema: "forge.reference-relief/2"`, declarative `.forge` `contour_relief(...)` / `surface_relief(...)`, `reference-relief --mesh auto`, `reference-relief-auto`, and `reference-light-sweep` on `.glb`, `.obj`, and `.forge`) generalizes cross-section sculpting across multi-mesh characters, props, and coarse architectural primitives:
- **10 cross-section families & Voronoi/max tiled-plate combiner:** closed plates (`scute_plate` / `armor_plate`, `ashlar_masonry` with recessed mortar + drafted margin + pitched stone boss, `chamfer_panel` / `timber_joinery` 45° bevels, `lap_course` stepped roof tiles / lamellar courses, `quilted_pad`) share clean single-trough channels via `adjacent_bolster: "auto"` without double-stacking outward lift; open curves cover `cloth_fold` (asymmetric roll over tucked crease), `ogee_molding` (cyma recta S-curve), `cove_flute` (concave fluting), `v_carve`, `leather_welt`, and `seam_channel`.
- **Adaptive flat-wall corridor subdivision:** 10-pass 2D segment-to-corridor edge refinement (`subdivideReliefCorridor`) refines 12-triangle architectural `box(...)` walls solely along active mortar/molding/chamfer corridors while preserving `0` boundary cracks (`spatial_pass: true`, watertight Manifold CSG `union(...)`).
- **Architectural Temple Gate façade (`temple_gate_facade.forge`):** built entirely from seven 12-triangle `box(...)` primitives with `contour_relief(...)` (`PHI` running-bond `ashlar_masonry` walls, `cove_flute` pilasters, `YAMATO` $\sqrt{2}$ `chamfer_panel` cedar doors, `ogee_molding` lintel cornice, and `lap_course` roof-tile eaves -> `1,190,140` watertight triangles, `spatial_pass: true`). Under 72-frame Metal gray-clay raking light (`reference-light-sweep`), mortar-to-boss contrast reached `100.5` mean / `145.4` peak luminance with `28 px` vertical highlight travel.
- **Scene-wide multi-mesh the reference armored character back (`--mesh auto`):** one `reference-relief` pass across `character-equipped.glb` sculpted 6 carapace scutes + 3 asymmetric hood/cowl drapery folds simultaneously across 6 scene meshes (`shell_crown`, `body`, `hood`, `cowl`, `throat_fold`, `mantle`) with `5,640` backing-clearance vertices tucked behind `shell_crown`, leaving foreground weapons & retaining bands untouched (`exclude_meshes` + occluder cliff masking), passing all 11 `surface-contract.json` checks, raising the 53-ray seam recess from `3.46 mm` to **`18.73 mm`** (`IQR [18.34, 19.13] mm`), and achieving `129.6` mean / `172.7` peak luminance contrast (`21 px` highlight travel) in Metal raking light.
- **Automatic cell discovery (`reference-relief-auto` / `--auto-from`):** extracts closed interior stone/panel/scute cells from reference/clay images (`discoverReferenceReliefGuide`, verified on synthetic 6-block masonry in `reference_relief_and_light_sweep_contract`).

Limits: displacement acts along outer-surface/camera normals rather than cutting deep undercut overhangs, and `estimated_depth` remains strictly barred as a metric millimeter amplitude source.

## Reference Tracer V2 and standalone rigid-prop reconstruction, 2026-11-28

`reference-trace` (`traceReferenceContourV2`, `reviewReferenceBoardV2`) replaces 1D normal-ray displacement on closed regions with a narrow-band 4-cluster K-Means appearance + depth region relaxation, genus-0 mask projection and Marching-Squares Jordan curve extraction, plus an 8-connected Dijkstra geodesic livewire on open edges. On the 56-mark the reference armored character decomposed board (`radius = 8 px`), proposed marks rose from 12/56 (V1 `reference-lines`, where 43 marks failed with `path_crosses_itself` or `competing_edges`) to 56/56 with zero self-intersections (`front_hood` checkpoint mean error 1.71 px vs 2.49 px baseline; `profile_mantle` 1.85 px; `front_feet` 1.45 px; `rear_shell_rim` 4.96 px).

`reference-props` (`reconstructReferenceProps3D`) triangulates standalone 3D axial props and conformal retaining bands across calibrated orthographic views into independent watertight named GLB nodes:
- **Rear-view chirality audit:** detects horizontal mirror flips on rear turnarounds (`X_rear -> 2 * origin_px.x - X_rear`), resolving the reference character's raw back-gear horizontal leave-one-out contradiction from 210.4 px to 37.6 px on `katana_grip_and_scabbard` and 272.1 px to 24.0 px on `wood_bo_staff` (residual error reflects vertical drawing drift between views).
- **Occlusion bridging and conformal straps:** masks crossing `retaining_band` intervals when sampling prop widths, preserves sharp collar/pommel step features without smooth-union blending, wraps straps in front of wrapped props with explicit clearance (`overlapVolume < 1e-9` in `reference_tracer_v2_contract`), and rejects `estimated_depth` as a strap thickness source.

Limits: `reference-props` currently models rigid axial lofts and conformal harness bands rather than arbitrary freeform sculpted accessories, and untextured clay captures verify geometric separation, collar protrusion and band overlap rather than final wrapped-cloth or wood-grain textures.

## Environment package, 2026-11-27

The dojo approach site (186 x 222 m; hall, gate, cart road, a 16.7 m cedar, 12 groves, 5 grass patches).

| | `land bundle` (everything as geometry) | `land package` |
|---|---:|---:|
| File size | 654 MB | 192 MB model + 0.8 MB placements |
| Triangles stored | 11.2 million | 3.4 million unique |
| Trees | baked into grove meshes | 327 placed from 44 models, each with two lower-detail versions |
| Grass | baked | 34,587 clumps placed from 162 models |
| Light, fog, wind, cameras, routes, ground height | none | in the manifest |

Forge itself is unchanged: `land bundle` gives a byte-identical file before and after this work (same SHA-256),
its saved-camera picture is the same size to the byte, and the land render tests pass.

Unity 6000.6.4f1, `engine/unity` importer: 291 meshes, 327 trees and 34,587 clumps in 162 fields built with no
errors. [Forge's picture above, Unity's below, same camera](review/environment/dojo-approach-forge-above-unity-below.jpg);
[Unity from above](review/environment/dojo-approach-unity-overview.jpg). The ground, road, rocks, hall, gate,
cedar and tree lines sit in the same places and shadows fall the same way. Differences: Unity has a flat sky with
no clouds, sun glow or mist; its grass is a little brighter and more speckled; some low foreground leaves are
absent. An earlier attempt came out mirrored left to right, because the land frame is left-handed and I had
flipped it; the comparison caught it.

Unreal 5.8, built-in glTF import, headless: 0 errors, 162 warnings, all "EXT_mesh_gpu_instancing is not
supported". It made 498 static meshes, 10 materials and 4 textures in 49 s: the models arrive, but every tree is a
separate asset and no grass is placed. Not rendered.

Not measured: frame rate in either engine; memory; a phone. 3.4 million unique triangles is still heavy for a
phone: the single cedar is 1.08 million of them at full detail, and the far-distance models are plain
simplifications, not flat cards. Tests package a hand-built site (8 trees become 3 models, 10 clumps, placements
and counts checked) and a generated one (every tree and clump recorded, no shared geometry, groves fully owned).

## Character package, 2026-11-27

The Tripo samurai, sword in his right hand, with five library clips (idle, walk, jog, sword combo, death) packaged
at 178 cm: 29,069 vertices, 66 joints, base colour, normal and metallic-roughness maps, 24 MB in all (12 MB of it
the GLB, which repeats the textures). Every clip stays inside joint ranges. Idle, walk, jog and attack were marked
loops; walk and jog had 6 cm and 11 cm gaps after retargeting, now closed.

| Where | Result |
|---|---|
| Unity 6000.6.4f1, `engine/unity` importer | Prefab built with no errors. In the middle of each of the 5 clips, all 66 joints are within 0.0004 mm of the positions Forge recorded. [Five clips](review/package/samurai-package-unity-clips.jpg), [close](review/package/samurai-package-unity-close.jpg). |
| Unreal 5.8, native glTF import, headless | 0 errors, 0 warnings: 1 skeletal mesh 178 cm tall, 66 bones, 2 materials, 4 textures, 5 animation sequences of 6.13, 1.20, 0.80, 2.33 and 4.63 s. Not rendered, so only counts and sizes are confirmed there. |
| Forge | The GLB loads back with `import(..., clip: "attack")`. [Playback of the package](review/package/samurai-package-forge-playback.mp4). |

Not checked: motion between key frames in Unity beyond the one sampled moment per clip; how the materials look in
Unreal or in URP; a build on a device. The Unity clips are Generic, so they will not retarget to other characters
through Unity's Humanoid system.

Tests package two made-up clips on the mannequin at twice its size and read the raw file back: the rest pose
stands on y = 0 at the asked height, the recorded joint positions match the source within 0.1 mm, a stored rotation
is where the layout says, a drifting loop closes exactly, a clip made on a 1.5x copy of the rig packages to the same
result, `in_place` removes and reports travel, and duplicate names or a foreign skeleton are refused.

## Crowd baking, 2026-11-27

The Tripo samurai with five library clips (idle, walk, jog, sword combo, death) baked at 15 frames per second:

| | |
|---|---|
| Model | 22,676 triangles reduced to 2,326 (975 vertices) |
| Frames | 227 across 5 clips, in a 975 x 227 texture |
| Largest decoding error | 0.03 mm |
| Files | 5.6 MB in total (3.5 MB raw float positions, 1.5 MB 16-bit image, 0.4 MB normals, 80 KB model) |
| Colour | on the vertices: his texture is 17,492 split vertices over 11,531 positions and would not reduce below 10,399 triangles with texture coordinates kept |

Checked in Unity 6000.6.4f1 with `engine/unity/`: the importer built the unit with no errors and 384 copies were
drawn, each in its own clip and moment. [The field](review/crowd/samurai-crowd-unity-384.jpg),
[each clip at three moments, close](review/crowd/samurai-crowd-unity-clips.jpg),
[the bake played back inside Forge](review/crowd/samurai-crowd-bake-playback.mp4).

What it does not show: frame rate (one still was rendered in batch mode, nothing was timed); a build on a phone;
Unreal or Three.js (only the manifest describes the decoding for them). Close up the vertex colours are blotchy
and the face is a smear; this is a distant-unit asset. Rebuilding a small texture for the reduced model would fix
that and is not built. Walk and jog had 6 cm and 8 cm gaps between their last and first poses after retargeting;
the bake spreads that across the loop so copies do not twitch.

Tests bake two made-up clips on the mannequin and compare the raw float texture, read back from its bytes through
the model's second texture coordinate, with the character skinned directly: agreement within 0.2 mm.

## Arms through the body, 2026-11-27

Mitch saw the samurai's hand pass through his robe in the matched walk. Measured: a hand or wrist was inside the
body in all 212 frames, 17 cm at worst (0.3 s); the walk was performed by a slim mannequin and the samurai wears
a flared robe and hip armour. `keep_clear` moves the arms out by up to 18 cm and leaves no frame overlapping.
[Before and after at the same moments](review/motion/samurai-arms-clear-before-after.jpg). The arms now hang a
little wide of the body, which is the cost of the robe's width. The walk videos above were re-rendered with it.

Tests: a clear pose is reported clear and left bit-identical; an arm swung into the mannequin's body is measured,
moved out to within the margin, the other arm is untouched, and a second pass moves nothing. Sleeves and props are
not tested against the body, and legs against each other are not checked.

## Limb handling, 2026-11-27

Tests on the block mannequin: a crouch authored facing 0°, 90° and 180° bends both knees past 40° and passes
`pose_limits` each way (the old rule aimed knees at world -Z); an up hint and a down hint put the elbow more than
5 cm above and below the shoulder with the hand within 2 mm of the same target; at 98.5% of arm's length a soft
stretch of 0.1 keeps at least 8° more elbow bend than without and moves the body further toward the target, hand
still on target; an 80° hand twist is reported as 80°, halved to 40°, with the hand's world transform unchanged
to 1e-4.

On the Tripo samurai's sword combo, `twist_spread` halves the largest wrist twist: right hand 107° to 54° (at
0.3 s), left 70° to 35° (at 1.4 s). [Before and after at 0.3 s](review/motion/samurai-wrist-twist-before-after.jpg):
the hand and sword are identical; the change at the wrist is hard to see on this character because his sleeve
covers the forearm. It should show more on bare arms; that has not been tried.

The approach follows Unity's humanoid limb pipeline (soften near full stretch, aim the middle joint, spread twist)
as read from its call structure; the arithmetic is Forge's own.

## Motion matching, 2026-11-27

`motion-index` read 6,424 humanoid clips (427,586 moments, 3 hours 57 minutes) from the purchased library in
3.2 s and wrote a 50 MB index; 2,029 clips were marked as stepping on the spot and 3,260 as loops.

On the Tripo samurai at 178 cm, `motion_match` then `foot_fix`:

| Route | Clips allowed | Ended from goal | Off route | Clip changes | Foot slide before / after fix | Joint ranges |
|---|---|---:|---:|---:|---:|---|
| 4 m, left turn, 3 m at 1.4 m/s | Mobility pack (143) | 12 cm | 20 cm | 9 in 7.0 s | 14 cm / 0 | pass |
| 17 m square-ish at 3.4 m/s | Mobility pack (143) | 13 cm | 31 cm | 12 in 7.4 s | 17 cm / 0 | ankle 5° over |
| 5 m straight at 1.4 m/s | every walk and idle (786) | 0 cm | 14 cm | 12 in 5.7 s | not run | pass |
| 4 m, left turn, 3 m at 1.6 m/s | sword-and-shield pack (34) | 33 cm, **fails** | 81 cm | 12 | not run | pass |

The sword pack fails honestly: its walk loops exist only as on-the-spot versions, so the matcher is left with
starts, stops and strafes. Recovering travel from on-the-spot loops is not built.
[Close view](review/motion/samurai-route-walk-follow.mp4), [whole path](review/motion/samurai-route-walk-path.mp4),
[frames](review/motion/samurai-route-walk-contact.jpg).

Known limits: the jog route changes clip more often than looks natural at corners; idles at the end can be
fidgets unless excluded by word; no mirroring; scoring weights follow Unreal's defaults with a stronger
preference for staying in the current clip, tuned on these four routes only. Tests use four made-up clips
(stand, walk, run, walk on the spot), so no purchased animation is needed to run them.

The pose-limit hip range was widened from 20° to 35° behind after ordinary walking and jogging strides measured
26° to 33°.

## Joint ranges and hinged ragdoll, 2026-11-27

`pose_limits` on the block mannequin: the rest pose has no findings over 90 measurements per frame; a knee
turned 40° is accepted one way and reported as "knee bent backwards", 40° over, the other way; an elbow
folded to 167° is 7° over; a hip turned 150° is reported both ways with different ranges.

On the Tripo samurai, three library clips:

| Clip | Worst over | Finding |
|---|---:|---|
| Kubold `KB_WalkFwd2` | 0° | none |
| Kubold `Sword_Attack_Combo_LL` | 14° | trailing hip 34° behind (range 20°) for 4 of 71 frames |
| 9CG `Combo_Attack_01_01_Seq` | 86° | hip 106° behind and 88° out: the near-splits lunge, 24 of 49 frames |

The check singles out the clip that tore the robe as anatomically extreme and passes the walk. The 14° on the
Kubold combo is a deep lunge and looks right in the capture, so the default range for hip extension may be
tight for combat; it is reported, not corrected.

The ragdoll now hinges four joints on the mannequin. The knockdown example falls, settles and has no
`pose_limits` finding at any frame; [its capture](review/motion/knockdown-contact.jpg) shows the knees folding
with the shins back. Ranges came from Unity's documented humanoid defaults, read through its public API; see
`Games/_research/engine_studies/unity_humanoid.md`.

## Textured previews and grip close-ups, 2026-11-27

Imported characters now carry their base colour texture as one colour per vertex, and the preview shades with
it. The samurai (29,023 vertices) shows his robe, armour, sash, skin and hair in
[the attack capture](review/motion/samurai-sword-hold.jpg). `inspect grip` renders
[five lit views framed on the held sword](review/motion/samurai-grip-closeups.jpg).

Seen in those close-ups at 1.9 s into `Sword_Attack_Combo_LL`: the right hand is wrapped around the handle
with the blade leaving on the thumb side and the edge forward; the fingers close around the grip without
passing through it, loosely at the little finger. With the default placement the hand sat mid-handle, so the
samurai's recipe moves the sword 5 cm (`offset: [0m, 0m, -5cm]`) to seat the hand by the guard. The left hand
is open and empty, as this is a one-handed attack. Texture detail is limited to vertex density, the thumb's
wrap is not clearly visible in any of the five views, and only this one moment was inspected.

`native_gpu_video_contract` checks that vertex colours reach the rendered pixels and that `grip` renders for
a hand and refuses a scene without one.

## Sword in the samurai's hand, 2026-11-27

`hold` placed the Dojo sword (94.5 cm, grip radius 1.5 cm) in the relaxed samurai's right hand for Kubold
`Sword_Attack_Combo_LL`. [Ten frames](review/motion/samurai-sword-hold.jpg): the blade follows the hand
through the overhead cut, the thrust and the recovery and reads as a sword attack at full-body scale.

A fixed curl of 0.85 put the last finger bones 1 to 9 mm from the grip's axis, inside the handle. Fitting the
curl gave 0.525 with those bones 2.0 to 3.6 cm from the axis, on the surface; the little finger is loosest.
The blade's closest pass to the head joint is 12 cm. The grip has not been seen close up: the review
close-ups are too dark and do not frame the sword hand, so finger placement rests on those measurements.
The pack's attacks are one-handed, so the two-hand lock was exercised only on the test mannequin (gap cut by
more than half). The preview is untextured, and textures are not carried into the held copy.

## Torn robe on the Tripo samurai, 2026-11-27

The deformation report now lists each torn edge. On the samurai every tear in the two refused Kubold attacks
was on a flank at waist height, between a point carrying 20 to 24% upper-arm weight and a neighbour carrying
none: his arms rest against his sides in the rest pose, the mesh is one fused shell there, and the four-bone
limit cut the arm off one side of an edge. Two earlier guesses were wrong (points following both an arm and
a leg; separating by distance across the surface, which is only 7 cm because the arm is fused to the flank).

`skin-relax` at its defaults changed 3,196 of 11,531 surface points and cut cliff edges from 954 to 72.
The same seven library clips before and after:

| Clip | Original | Relaxed |
|---|---|---|
| Kubold `Sword_Attack_Ld` | refused, 5 tears | published |
| Kubold `Sword_Attack_Combo_LL` | refused, 3 tears | published |
| 9CG `Combo_Attack_01_01_Seq` (diving lunge) | refused, 1 tear | published |
| 9CG `Combo_Attack_02_01_Seq`, `Combo_Attack_03_01_Seq` | published | published |
| Kubold `KB_WalkFwd2`, RamsterZ ledge hang | published | published |

`Sword_Attack_Combo_LL` was captured on the relaxed copy and shows no tearing in an untextured preview at
330 px per frame; it has not been inspected close up or textured. The share of edges stretched beyond three
times rises slightly (0.51% to 0.62% on the worst clip), still under the 1% limit. The repaired copy is in
`Games/_library/characters/samurai/`; the Dojo original is untouched.

## Pose network with 100STYLE added, 2026-11-27

`models/pose-open.fpm` replaces the CMU-only network. Two networks were trained with the same 8% of clips
held out (81,366 poses): one on CMU alone (490,372 poses) and one on CMU plus 100STYLE thinned to 6 poses
per second (931,137 poses, 71 s). Error on the joints each had to supply, in cm for an 85 cm leg:

| Given | CMU clips, CMU only | CMU clips, both | 100STYLE clips, CMU only | 100STYLE clips, both |
|---|---:|---:|---:|---:|
| feet | 11.3 | 11.6 | 14.8 | 9.7 |
| feet and hands | 6.1 | 6.2 | 12.1 | 5.2 |
| feet, hands, head | 4.2 | 4.2 | 9.1 | 2.7 |
| feet and hips | 8.5 | 8.5 | 17.5 | 8.0 |
| hands only | 10.9 | 12.1 | 15.4 | 10.3 |

Adding 100STYLE leaves general motion about where it was (hands-only is 1.2 cm worse) and halves the error
on stylised walking and running. The held-out 100STYLE clips are other takes of styles the network trained
on, so that column flatters it. The reach example and all contract tests pass unchanged with the new file.

## FBX motion input, 2026-11-27

The reader takes each bone's world position and rotation from the FBX, where units and axes are already
resolved, and rebuilds parent-relative transforms from those. A purchased sword clip gives 71 bones and 49
frames, the pelvis 0.97 m above the floor and the left hand on +X at rest.

On the Tripo samurai (`Dojo/art/models/samurai_rigged/model.glb`), five library clips were retargeted with
`forge retarget`. All mapped 21 of 21 humanoid bones with no measured foot slide. Three were published and
two were refused by the existing deformation gate:

| Clip | Result |
|---|---|
| 9CG `Combo_Attack_02_01_Seq` | published |
| 9CG `Combo_Attack_03_01_Seq` | published |
| Kubold `KB_WalkFwd2` | published |
| Kubold `Sword_Attack_Ld` | refused: 5 torn edges in one pose |
| Kubold `Sword_Attack_Combo_LL` | refused: 3 torn edges in one pose |

[Combo 03 above, guard walk below](review/motion/samurai-fbx-retarget.jpg): the lunge, the wide low stance
and the recovery read correctly and the feet stay on the floor. The preview is untextured and no sword is
attached, so grip and blade path are unchecked. A sixth clip, `Combo_Attack_01_01_Seq`, is a diving leap into
a near-splits lunge (confirmed by drawing the source skeleton); the gate refuses it on this robed mesh, and
`run` still shows such a clip in a capture, where the tears are visible. The test suite covers bad and
missing files everywhere and a real clip only when `FORGE_TEST_FBX` names one.

## Trained pose network, 2026-11-27

The first network, CMU only (since replaced, see above; 5 MB, three hidden layers of 768), was trained on the Windows GPU machine in 38 s on
490,372 poses from 2,546 CMU clips sampled at 15 fps, with 43,777 poses from 8% of the clips held out.
Held-out error on the joints it had to supply, for an 85 cm leg: 16.6 cm for a fixed average pose, 11.3 cm
given the feet, 6.1 cm given feet and hands, 4.2 cm with the head as well, 3.4 cm given hips, head, hands and
feet. The C++ forward pass reproduces four training-side outputs to 0.2 mm (`animation_authoring_contract`).

[Reach to the floor, rules above and network below](review/motion/reach-rules-vs-learned.jpg): with the
network the free arm hangs instead of staying in the T-pose, the knees bend and the trunk folds toward the
hand; both versions meet the hand and foot targets exactly. Seen on the block mannequin only. The network
returns one average answer per set of targets, so it cannot offer alternatives, and it knows nothing about
props, fingers or balance (the `balance` key option still handles that).

CMU's terms allow use in commercial products but not reselling the data; cite the database when publishing.
Purchased Fab packs were not used: their listings say "Allows usage with AI: No".

## Authored clips, foot holds, paths and ragdoll, 2026-11-27

`animation_authoring_contract` uses the auto-rigged block mannequin. Keys: feet reached by neighbouring keys
stay within 1 mm on all 46 frames, a hand meets its target, a balanced crouch has its weight within 2 mm of
the feet, a target beyond the arm pulls the hips, and tweens at 0.25 and 1.2 land where expected. Foot hold:
3 cm of slide becomes under 1 mm with the hips unmoved; on the spot the feet glide at one speed. Path: jerk
on a jittered hand falls by more than 60% with both ends kept. Ragdoll: 19 boxes and 18 joints, repeatable,
ends under 0.9 m high with under 6 cm of skin below the floor.

Native captures: [hop](review/motion/hop-contact.jpg) (seven keys, then `motion_physics` and `foot_fix`:
11 airborne frames moved from 20 cm off their arc to under 0.1 mm, feet held) and
[knockdown](review/motion/knockdown-contact.jpg) (two keys, then 2.2 s of ragdoll that settles on the floor).

Limits seen: the mannequin's box limbs crease at bent knees; the hop's mid-air spin variation falls from
627% to 113%, so it is steadier but not constant; the ragdoll's first run left a 1.5%-mass neck link
vibrating at 4.5 m/s until light links were given a minimum mass and the solver more steps. Neither clip has
been tried on a textured game character.

## Motion physics, 2026-11-27

`motion_physics_contract` builds a three-joint figure and checks: a tent-shaped hop of 12 frames is found
between frames 4 and 16, leaves its gravity arc by more than 5 cm as authored and by less than 0.1 mm after
correction, and then accelerates at 9.81 m/s² with uniform drift; a torso that winds up in mid-air has its
spin variation at least halved by a whole-body turn within the 35° limit while the torso keys are unchanged;
a grounded clip is returned unedited with its slip and imbalance measured; follow-through trails and
overshoots a four-frame turn, stays within its limit, and leaves the supporting leg and both end poses alone.

`examples/motion_physics_stride.forge` ran in the native renderer (14 frames, 12 fps). The walk stays in
contact for all 37 keys after the gait change that rests a walk on its lowest point; before it, both feet
hovered for 12 frames of every step. Follow-through at 0.6 moved joints by at most 3.5°. The mesh stayed
intact in every captured frame. The procedural walk itself is still a stiff T-pose swing.

Not yet exercised: a real mocap jump retargeted onto a textured character. The spin correction is a blend of
a forward and a backward pass, so it reduces spin variation without removing it (26% left on a 140% case).

## Dojo road, grass and cedar geometry, 2026-11-27

The before and after images use the same approach camera, `less` weather, sun, and wind time. All reference pins stayed inside tolerance. The previous recipe replayed its 1,600 × 900 frame byte for byte. [Full approach](review/land-detail/approach-comparison.jpg) · [Shoulder, bank and skyline detail](review/land-detail/detail-comparison.jpg) · [14-second walk to the gate](review/land-detail/approach-walk.mp4)

- **Road.** The cart road has paired wheel impressions, the shortcut has foot hollows, and the margins collect lobed leaves, embedded pebbles and grass that leans over the dirt. The renderer and walkers use the same locally refined terrain. On a 38 m test road, the wheel indentation measured 73 mm in soft ground and less than 1 mm at a packed section. The foot-trail fixture reached 35 mm.
- **Foreground repetition.** A mirrored patch of the original road swatch repeated a diagonal line of stones. Disabling that swatch removed the pattern. Disabling just the new rut geometry preserved it. The shipped recipe selects gravel from a different part of the same reference. Irregular stretches of compaction follow each wheel track and damp both the deformation and surface ridges. For two fixed 112 × 76 px crops in the 2,560 × 1,440 frame, the band-pass luminance correlation against the mirrored counterpart fell from 0.402 to 0.062. [Matched roadbed close-up](review/land-detail/roadbed-comparison.jpg)
- **Grass.** The two right-hand patches contain 28,228 instances of a nine-blade tuft, or 254,052 folded blades. Wind moves the tips around their roots. Native tests compare the Metal and expanded rest shapes, check the same wind pose after a backward seek, pick a blade and decode its exported position.
- **Evergreens.** The 25 cedars in the gate and east groves gained 385,372 triangles for branching twigs and closed needle sprays. On a fixed 220 × 112 px skyline sample in the 1,600 px view, crown coverage was about 31% in both versions. The finer silhouette crossed the same brightness threshold 22% more often. The foreground cedar kept its exact mesh fingerprint.
- **Performance and gameplay.** On the M5 Max, three alternating runs at 1,280 × 720 measured 11.41 ms before and 13.85 ms after for the median frame. The corresponding 95th-percentile times were 13.78 and 16.83 ms. Each run timed 60 moving-wind frames after eight warmups, with CPU readback and without encoding. The final GLB contained all 27 named parts and 11,155,054 triangles, matching the native geometry totals. All 17 Forge suites and seven Dojo suites passed. The cedar take reproduced the earlier motion and impact report. [Playable cedar capture](review/land-detail/cedar.mp4)

## Morning mist at the Dojo, 2026-11-27

The Dojo approach and the Ultimate cedar player open with `less`. The default and `clear` replayed their respective approved 1,600 × 900 landscape frames byte for byte. Each named mist uses a 5 m density scale height above world elevation zero and forward scattering of 0.65. The sun, exposure, camera and terrain are identical across all four. [Compare the weather presets](review/morning-mist/dojo-comparison.jpg)

| Preset | Visibility at base height | Start along sightline |
|---|---:|---:|
| `clear` | Fair-weather atmosphere | — |
| `less` | 360 m | 0 m |
| `mist` | 240 m | 22 m |
| `more` | 145 m | 22 m |

With `more`, shifting the start from 0 to 22 m lowered the median display luminance on the foreground boulder from 57 to 42 and on the gate from 100 to 71. The sunlit woods across the valley stayed bright, moving from 172 to 175. The three samples lie roughly 6, 30 and 72 m from the camera. These are fixed-region measurements using Rec. 709 luminance weights on the 0–255 display RGB channels. [Compare the dense setting before and after](review/morning-mist/dense-before-after.jpg)

In a controlled chart with incident lighting held fixed, the 22 m start preserved the near target's contrast at 12 m. Scattering increased continuously across 22 m and reduced contrast on the 34 m target. An opaque roof blocked the sunbeam visible through the open mist. Disabling sunlight made all 1,440,000 pixels of the Dojo view black. A level camera 1,000 m above a thin layer retained its clear horizon color.

The native renderer integrates extinction through the height profile analytically and uses six deterministic lighting samples for single scattering. Incoming sunlight and diffuse sky light lose energy through the world-space layer, including inside the 22 m camera offset. The cedar player produced the same motion and contact measurements for all four states. The dense-weather movie contains 214 frames at 60 fps with audio. All 17 Forge suites and seven Dojo suites passed. [Watch the cedar scene in dense mist](review/morning-mist/cedar-in-mist.mp4)

## Outdoor lighting and surface transitions, 2026-11-27

The Dojo approach, its original ImageGen reference and material swatches ship together under `examples/land`. The native camera, exposure, sun direction, terrain seed and wind time are fixed across the comparisons. [Original and Ultimate](review/land-lighting/approach-comparison.jpg) · [Road shoulder detail](review/land-lighting/road-edge-comparison.jpg) · [Clear and overcast](review/land-lighting/weather-comparison.jpg) · [Cedar scene video](review/land-lighting/dojo-cedar.mp4)

- **Sunlight and clouds.** A sun ray and a camera ray sample the same world-space cloud layer. The atmosphere splits solar energy into direct and diffuse light. From one camera, a wall reduced a test floor's display brightness by 63% under clear sky and 1.2% under full cloud. Turning off the sun made every RGB channel zero across the 1,600 × 900 Dojo render. An enclosed 57 m test corridor also blocked haze visible over the same distance in open air. [Sun disabled](review/land-lighting/sun-off.png)
- **Cedar shade and ground reflection.** Nine directional visibility views cover the upper sky and low openings around the cedar. Nearby lit ground contributes one diffuse reflection. The eastern shoulder includes an irregular patch of pale gravel with embedded granite. The patch raised 4,340 of 23,040 sampled bark pixels. Display luminance rose 0.21 on average on a 0–255 scale. With ground reflection disabled its contribution to that bark sample disappeared. The trunk remains visibly shaded. In a separate controlled render, red and blue ground lit a neutral wall with their corresponding colors.
- **Surface transitions and foliage.** Native Metal tests changed only material height while holding diffuse color fixed, reversed road/ground triangle IDs within a graded shoulder, and checked matched sampling after perspective rectification. Backlit grass transmits direct sun. A blocker cuts that transmission. Roadside weeds and small stones gather in seeded pockets. A crossing test checks that both travelled lanes stay clear.
- **Contact occlusion.** Half-resolution camera depth drives local occlusion of indirect light, including character overlays and plants in their wind pose. Setting `contact_occlusion 0` skips the pass. Open ground outside the 64 cm radius and unobstructed direct sun passed the control tests.
- **Performance.** Three interleaved runs on the M5 Max measured 5.29 ms per native frame in the original Forge, 8.59 ms in Ultimate and 6.83 ms in Ultimate with contact occlusion off. Each run used 60 measured 1,280 × 720 wind frames after eight warmups, camera fixed, with CPU readback and without encoding. These figures cover this landscape and machine.
- **Integration.** All 17 Forge Ultimate suites, all seven Dojo suites, and all 40 assertions across the 11 shipped asset recipes passed. Eight automated Dojo playthroughs completed 489 steps without a reported bug. The 214-frame cedar clip retained the original motion and cut measurements. This pass used the existing concept with zero new image-generation or paid vision calls.

The reflected-light cache covers static terrain donors within 12 m. Moving actors receive it. Moving shadows affect direct light, while the cached diffuse reflection uses the static scene. The cloud layer is procedural. Exported GLBs carry geometry, material textures and vertex color. These runtime lighting effects and the per-pixel terrain blend require the native renderer.

## Landscape wind and feature pass, 2026-11-27

The Release build passed all 17 Forge suites and the 11 shipped asset recipes passed all 40 declared assertions. The Dojo passed all seven game suites. The native review clips use the original Dojo countryside, its material samples and a fixed camera. Each clip contains 120 frames at 1280 × 720 and 24 fps.

| Area | Observed result |
|---|---|
| Landscape and capture | With wind strength 0 and 0.86, the opening PNGs matched in all 921,600 pixels. At 1.5 seconds, 375,673 pixels changed by more than eight channel levels, with zero differences in the 450 × 120 sky sample. Native render tests checked pinned roots, rigid scenery and repeatability after seeking backwards. Wind moves grass, herbs and seed heads. Trees and exported GLBs retain the rest pose. |
| Modeling, destruction and physics | A tangential cut preserves the six original bark faces. A rigid body at X = 500 m stays on the floor, and debris at that offset settles on the floor. Cloth uses the supplied solid colliders when measuring penetration. A deliberately embedded swatch that previously reported zero now fails the 4 mm check at 237.5 mm. The pedestal swatch still has visible facets. |
| Lighting, characters and anatomy | Quick PBR inspection displays emissive surfaces. In the shrine comparison all 507 changed pixels were on the lamp, and the zero-emission control matched exactly. Individual character reference plates use their own matched cameras. Editing the requested height or replacing a plate invalidates the fit in an existing AI session. Two FANA revisions with cranial widths of 150 and 170 mm now coexist and identify the changed subject. Sculpt likeness still needs visual review. |
| Assets, rigs and animation | Import, bounds, rig selection, retargeting and animation publishing follow the selected GLB scene. A two-metre asset with an inactive alternate at 100 m previously measured 102 m and now measures two. The five native views of the diagnostic rig matched when the alternate was added. Texture projection samples the same pose as the mesh. |
| AI sessions and delivery | Saved-frame comparison reports mean absolute and RMS channel differences over the selected region. Failed provider stages preserve the task ID and manifest in compact responses. The offline provider tests executed zero paid calls. The registry rejects malformed and incompatible indexes before changing them. Game compilation rejects output paths that alias source recipes or referenced assets. |
| Dojo integration | The cedar sample passes its take clock to the landscape renderer. The accepted calm cut matched all 214 decoded video frames and all 168 decoded audio blocks. Eight automated playthroughs completed 489 steps without a reported bug. |

To reproduce the meadow view, copy the Dojo's `game/land/approach.forge` to `meadow.forge` beside its original reference image and add these declarations before the closing brace. The meadow camera gives a close view of the animation. The original approach camera carries the painting's alignment pins.

```text
wind meadow_breeze direction 1 0.28 strength 0.86
camera meadow_eye from -5 1.14 -14 to -1.5 1.40 -4 fov 58
reference meadow camera meadow_eye image "approach-reference.png"
```

Run `forge land capture meadow.forge --reference meadow --width 1280 --stationary --seconds 5 --fps 24 --out wind-review`. Change the strength to zero and use a separate output directory for the still-air control.

## First feature pass, 2026-11-27

The Release CLI passed all 40 declared assertions across the 11 top-level
`examples/*.forge` recipes. These examples exercise modeling, joinery, socket
placement, destruction, physical stability, door articulation, playability,
humanoid and creature rigs, grip, morphs, cloth, procedural materials,
lighting and spectral detail. The shrine also rendered its cinematic and
perception views, and the armored warlord exported its baked PBR bundle.

| Area | What the pass demonstrated |
|---|---|
| Recipes, variants and assemblies | A misspelled override raises an error. A failing child or variant reports the assertion and source location. An included walking mannequin retains its rig and produces the same six frames as the directly rendered character. |
| Character references and animation | The same test silhouette on white and alpha scored 0.851 in both native overlays. Duplicate or backwards animation times are rejected before sampling. These checks measure segmentation and clip structure. Sculpt likeness and pose quality need visual review. |
| Land and anatomy | The landscape report distinguishes unmeasured views from passing pins. A head-only atlas fails a requested full-body coverage audit. |
| Sculpting and material baking | Invalid numeric settings are rejected before output is created. UV packing and texture baking use the same effective resolution, including automatic sizing. Rebaking refuses an output that points back to the source model. |
| Game packages and agent workflows | An invalid attachment reports the offending source token. Concurrent registry updates retain distinct assets, and simultaneous review notes survive. Provider budget, resume and ambiguous-submission handling were tested offline. |
| Saved frame comparison | The accepted 960 × 540 cedar portrait matched its repeat across all 518,400 pixels. In a matched pair of 1280 × 720 captures from the earlier hair repair, a 422 × 492 head region contained 31,120 pixels differing by more than eight channel levels. A 250 × 140 background region had zero at that threshold. |

The geometry, physics, cloth, shading and export examples above provide regression
coverage for existing output. The frame comparison highlights visible changes.
Whether an intended edit improves the artwork is an artistic judgment.

## Earlier automated contracts (`ctest --test-dir build` & `build-asan`)

All **seven** CTest suites pass in both Release (`build`) and AddressSanitizer + UndefinedBehaviorSanitizer (`build-asan`, `ASAN_OPTIONS=detect_leaks=0`):

0. **`dojo_scene_codec` (`forge_dojo_adapter_tests`)**: Dojo scene assembly & binary/JSON codec round-trip contract.

1. **`geometry_contract` (`forge_tests`)**: physical joinery subtraction; closed plane cuts and volume conservation; tapered/twisted extrusion; hollow revolution; union/intersection volumes; mirror orientation; invalid-plane rejection.
2. **`language_pipeline_contract` (`forge_language_tests`)**: dimensional conversion and errors; unknown/missing parameters; immutable bindings; named socket position/orientation; flush overlap; material and face provenance through repeated carves/cuts; dependency cycles; persistent cache hits and selective invalidation; native GLB skin animation/normalization fixtures; native provider planning and paid-stage budget guards.
3. **`systems_physics_bundle_contract` (`forge_systems_tests`)**:
   - **Jolt Physics, Playability & XPBD Soft-Body Cloth Draping**: rigid-body gravity stability pass vs tip-over rejection; hinge articulation sweep pass vs obstructed-door collision rejection; `CharacterVirtual` human capsule doorway navigation; compile-time 60 Hz Jolt XPBD soft-body cloth draping (`drape`) over rigid colliders with cross-thickness struts and `require drape_quality() <= 4mm`.
   - **Convex Decomposition & Analytical Mass/Acoustics**: concave L-shape multi-hull decomposition; analytical box volume/mass/$I_{xx}$ inertia verification; open-top hollow crate cavity detection (`hollow_cavity_detected: true` → hollow foley tag).
   - **Ergonomics, Profiles, Joinery & Style/Budget Linting**: `human.*`, `joinery.*`, `profiles.*`, `mortise` & `tenon`, `use_style`, `role`, `require budget(triangles)` and `require style_compliance()` (including custom layered `material` substrate inheritance).
   - **Weathering, Voronoi Destruction & Variants**: `weather(age: 0.72)`, 100% volume-conserving anisotropic wood-grain Voronoi `fracture`, and `variants` + `select_state`.
   - **Automatic UV Unwrapping & MikkTSpace Tangents (`xatlas`)**: crease/material-aware UV charting, 6px gutter padding, orthogonal `VEC4` tangents (`nanTangents == 0`), chart-overlap raster verification, and `require uv_valid(node) <= 0`.
   - **Multi-Archetype Auto-Rigging, Articulated 5-Finger Grasp & Procedural Gaits**: automatic 3D occupancy/ground-cluster archetype classification (`humanoid` 21/51 joints, `quadruped` 25 joints, `winged` 19 joints, `arachnid` 35 joints), interior-voxel Dijkstra geodesic weight binding (verified zero cross-limb bleed), 5-pose calisthenics gate (`require rig_integrity(node) <= 0`), contact-driven 5-finger raycast grasp (`grip` + `require grip_quality(node) <= 2mm`), and cyclic procedural gaits (`walk`, `trot`, `gallop`, `crawl`, `flap` with zero floor penetration).
   - **Sparse Facial Morph Targets (`Morphs.cpp`)**: $C^2$ Wendland RBF anatomical fields (`expressions`, `visemes`, `arkit`, `combat`), strict rigid armor/visor/eyeball isolation (`rigidLeakVertices == 0`), `require morph_integrity(node) <= 0`, and sparse glTF 2.0 `accessor.sparse` export validated via `cgltf`.
   - **XPBD Secondary Bone Chains & Humanoid Retargeting + IK**: `secondary_motion` XPBD spring chains + character-limb capsule collision baked directly into standard glTF 2.0 skeletal keyframes; Mixamo/Unreal/Unity/Tripo humanoid retargeting + analytical 2-bone foot-locking and two-handed weapon-grip IK (`require motion_quality(node)`).
   - **Composable Layered PBR Calibration, Inverse Lighting Solver & $1/f^\beta$ Detail Spectrum Gates**: `material NAME { ... }` (`require pbr_valid() <= 0`), continuous watertight-preserving `displace` (`reaction_diffusion`, `strata_erosion`, `fluted`, `tsuka_wrap`, `cellular_cracks`), `solveInverseLightingRig` (`require lighting_quality() <= 0` + adversarial whiteout/blackout rejection), and 3-octave dihedral/material `analyzeDetailSpectrum` (`require detail_spectrum() <= 0` rejecting raw un-beveled 90° CG boxes).
   - **4D Living Entity & Inverse Character Reconstruction (`BioEntity.cpp`, `CharacterVision.cpp`)**: `bio_entity` coupled 38-volume isochoric ($\Delta V=0$) musculo-skeletal anatomy, **100% invariant canonical vertex & triangle topology across poses/frames**, `anatomy { ... }` $C^2$ Wendland facial sculpting + 10 articulated fingers + `protected_regions`, stitched garment `seam_relief` welts + `obi_tension` folds, `hair_density`/`hair_direction` clumps, reference landmark & uncertainty analysis, multi-view visual-hull consistency (`require view_consistency()` pass + adversarial contradiction rejection), inverse silhouette shape fitting (`fit_reference` + `require reference_fit()`), intrinsic shadow/specular delighting (`appearance_from`), and `.fent.json` export.
   - **Multi-Panel Studio Gray-Clay Sheet-to-Sculpt Reconstruction (`SheetReconstruct.cpp`)**: native `1x4` turnaround & `1x4` macro detail sheet auto-splitting, vignette-compensated studio clay silhouette segmentation, 3D craniofacial/pinna SDF + Screened-Poisson SfS + NCC macro eye/ear fusion (`watertight == true`, `frontSilhouetteIoU > 0.94`, `sideSilhouetteIoU > 0.95`), `require sheet_fidelity(node)` contract gate, and `bio_entity(..., head_sheet: ..., detail_sheet: ...)` head-sculpt grafting.
4. **`native_gpu_video_contract` (`forge_preview_tests`)**: actual Metal five-view PNG contact sheets (`clay`, hardware-raytraced 3D GGX `pbr`, **volumetric path-traced `cinematic`**, **`inspect sheet_compare` matched studio-clay turnaround & macro detail comparison sheets**, **`inspect review` macro face/hand/seam closeups + 4-pose deformation strip + `review_diagnostics.json`**, **4-panel `perceive` Machine Perception Tensor** + `perception.json`, X-ray `sockets`, concept `overlay` IoU), `diffVisual` heatmaps, $4\times 4$ octahedral `impostor_atlas.png`, Jolt `fracture` MP4 video + H.264 exact rational timestamps, and hardware-raytraced `bakeRaytracedPBR`.
5. **`anatomy_math_gates_g0_g5` (`forge_anatomy_gate_tests`)**: `FANA 0.1` polygon-free mathematical contract (`1,312`-feature `registry.fana` parser, `206`-bone adult blueprint, `22` `FAMILIES.tsv` contracts, dimensional SI unit typechecker, `UNBOUND` instantiation rejection, 8-panel `rear_missing` flag & spoofed `"back"` camera rejection, $\det(R)=+1$ bilateral frames, $d_{\text{clear}}=d_{\text{body}}-c$ sign, $C^2$ Bishop Fourier lofts, $G^1$ trimmed bicubic seam stitching, spherical globe/lid contact & blink seal, coupled TMJ oral/nostril/ear cavities, held-out `three-quarter` silhouette IoU $\ge 0.78$, 20 digits + 20 nails, 3D Gauss-quadrature muscle $\det(F)>0$ volume conservation, obstacle pulley tendons, multi-pose samurai cloth clearances, and immutable `diff` transactions).
6. **`anatomy_gpu_video_g1_g6` (`forge_anatomy_gpu_tests`)**: Apple Metal `AnatomyFields.metal` CPU/GPU field & gradient parity ($\max|\Delta d| < 5\times 10^{-8}\,\text{m}$), 6-view clay/normal/region/uncertainty diagnostic sheets, 2D sagittal/axial signed-field slices, macro close-up crops, and native `AVFoundation` H.264 `.mp4` turntable/pose captures with decoupled fixed `sim_dt`.

## Actual CLI & visual assets inspected

- `examples/living_warrior_entity.forge`: `1.78m` 4D `bio_entity` swordmaster in `guard` pose on a `cellular_cracks` granite stage with a folded-Damascus `tamahagane_steel` katana (`tsuka_wrap` hilt) mounted flush to `warrior.node.RightHand`, binocular eyeballs converged onto `[-0.30m, 1.68m, -2.40m]`, pleated `gi_hakama` garment, and `windswept` strand hair; verified via `require bio_plausibility`, `cinematic`, `perceive`, `sockets`, `warrior.fent.json`, and 4D `animation.mp4`.
- `examples/volumetric_shrine_sanctum.forge`: Colonnaded sanctuary with `fluted` cedar pillars, `cellular_cracks` granite plinth, Swift-Hohenberg `reaction_diffusion` bronze relic monolith + glowing `spirit_ember`, rendered through `shrine_incense` curl-advected participating mist (`density 0.095`, `anisotropy 0.82`, `gi_bounces 1`, `sun_kelvin 3600`); visually inspected in both 5-view `cinematic` god-ray sheet and 4-panel `perceive` Machine Perception Tensor.
- `examples/armored_warlord.forge`: 56-joint warlord (`21` humanoid + `30` articulated finger phalanges + `5` XPBD secondary cape bones), `combat` sparse facial morph (`battleCry`) with rigid `forged_steel` visor isolation, right-hand contact power-grip around a `folded_tamahagane` Damascus katana, exported via `forge bundle` and visually inspected in Metal `pbr` and X-ray `sockets` sheets.
- `examples/quadruped_wolf_shrine.forge`: 25-bone quadruped wolf (`archetype: "auto"`) in a procedural diagonal `trot` gait alongside a Jolt XPBD `drape`d cloth over a granite altar; visually inspected in Metal `pbr` and X-ray `sockets` sheets.
- `examples/playable_hall.forge`, `examples/rigged_samurai_mannequin.forge`, and `examples/weathered_pillar.forge`: verified backward-compatible.

## Cost

- **Paid image, vision-judge, or Tripo calls used: 0.**

## Textured surface audit

Run `build/forge-ultimate surface-audit asset.glb` to measure the active scene in its default pose. The process returns 0 on a pass and 2 on a failed gate or an input error. JSON is the default output. Agents can use the JSON-lines command `{"cmd":"surface_audit","path":"asset.glb","contract":"surface-contract.json"}`. The native API is `forge::auditSurface` in `forge/SurfaceAudit.hpp`.

Forge measures the two principal texel densities per triangle in world space using each referenced color, metallic/roughness, normal, occlusion and emissive texture, its image dimensions, UV set and `KHR_texture_transform`. The ratio between those densities measures directional stretch. The camera sweep tests each triangle's worst material channel. Rest-pose node, skin and morph transforms are included. Images can be embedded PNG/JPEG, local relative files or base64 data URIs.

The default orbit uses sixteen azimuths, including ±25° and ±50°, at a 4° elevation. The camera looks from +Z at yaw zero, with +Y up. Each orthographic view rasterizes depth at 384 × 384 and treats triangles as opaque and two-sided. A connected region of pixels at or above 12:1 stretch fails if it covers more than 0.6% of the visible textured surface. A fully collapsed UV triangle counts as high stretch. Untextured primitives still occlude other geometry. An asset with no visible textured surface receives an explicit failing UV verdict. Review transparent materials separately because alpha cutouts and blending change visibility.

Each view reports the four largest connected regions, including screen bounds, a world-space witness point and its node, primitive, triangle and material channel. The percentage denominator includes the visible textured pixels in that view. A pass applies to the sampled views. For example, an underside view can reveal stretched soles that an eye-level orbit never exposes.

A version 1 contract can set thresholds and camera elevations, add physical measurements, or do both. Plane points and regions below use the remaining world axes in X, Y, Z order. The sample dimensions are illustrative and should be measured on the intended asset.

```json
{
  "version": 1,
  "uv": {
    "stretch_ratio": 12,
    "max_patch_fraction": 0.006,
    "pitches_deg": [-45, 4, 45]
  },
  "geometry": {
    "checks": [
      {"id": "raised_buckle", "type": "depth_difference", "axis": "+z",
       "feature_m": [0.04, 0.96], "neighbor_m": [0.08, 0.96], "min_m": 0.01},
      {"id": "separate_fingers", "type": "section_loops", "axis": "y",
       "at_m": 0.73, "roi_m": [[0.35, 0.02], [0.48, 0.13]],
       "count": 2, "min_area_m2": 0.0001, "min_gap_m": 0.003}
    ]
  }
}
```

`depth_difference` compares the outermost ray hits along a signed axis. `section_loops` counts closed outlines entirely inside the plane region, can filter small loops by area, and can require clearance between outlines. Use `--contract surface-contract.json` to apply the measurements alongside the UV check.

For layered meshes, add a `layer_clearance` check on a ray through the cloth and the covered surface. For example, `{"id":"cheek_gap","type":"layer_clearance","axis":"+x","point_m":[1.58,0.04],"min_gap_m":0.004,"max_wall_m":0.012}` looks inward from +X at the given Y,Z coordinates in metres. It measures the first wall and the space behind it up to the next front-facing surface. Both lengths are measured along the ray. Use a near-perpendicular ray on each area that must stay open. Touching surfaces, ambiguous edge hits and missing backing fail the check. This probes the specified rays only.

Use a `layer_order` check to specify which named surfaces overlap from a particular camera. Layer 1 is the first item in `layers` and lies closest to that camera. Pick a point inside each overlap you want to prove.

```json
{"id":"scarf_over_strap","type":"layer_order",
 "layers":["scarf","chest_strap"],"toward_camera":[0.5,0,0.866],
 "points_m":[[0.08,1.38,0],[0.09,1.39,0]],"require_frontmost":true}
```

Each world-space point anchors an orthographic line parallel to `toward_camera`. The direction points **from the model to the camera**. Its length is normalized. A ray records the closest hit on each named part in `depths_m`, in the order requested. Depth is the signed distance along the camera direction from the world origin. Larger values are closer. A missing hit gives `null` and fails that ray. Equal depths within 0.0000001 m cannot establish an order. Set `min_separation_m` for a larger required difference between neighboring depths.

Names select one mesh-bearing node of the active glTF scene by its exact node or mesh name. Use unique node names for instances of one shared mesh. Unknown or ambiguous names return candidate identities. Each part must remain separately named in the exported asset for the audit to distinguish it. Regular glTF node instances, parent transforms and default skin and morph poses follow the native importer. Expand GPU-instanced glTF extensions before using the surface audit.

By default the test compares the listed layers. Set `require_frontmost` to `true` when the first part must cover every other mesh at the sample. A single-entry `layers` array with `require_frontmost: true` checks that the chosen landmark remains visible, for example an uncovered buckle. Extra foreground geometry is reported with its node, mesh and depth. With that setting, `ignore_parts` can list named mesh instances to leave out of the foreground check, for example an intentionally hidden proxy. The test treats triangle surfaces as opaque. Author separate probes for the front and three-quarter view, and sample only where the listed parts should actually overlap.

For drawings, name the orthographic camera once in `geometry.reference_views` and place probes directly in original sheet pixels. `origin_px` is the pixel image of world (0,0,0), `pixels_per_meter` is the scale, and `up` is the preferred world-space direction for the top of the drawing. Screen-right follows `up × toward_camera` and screen Y increases downwards. Cropped and full-sheet coordinates need their own calibrated origins.

```json
{"version":1,"geometry":{
  "reference_views":{"front":{"origin_px":[250,865],"pixels_per_meter":470,
                               "toward_camera":[0,0,1],"up":[0,1,0]}},
  "checks":[{"id":"front_fold","type":"layer_order","view":"front",
             "points_px":[[270,218],[273,214]],"layers":["scarf","chest_strap"],
             "require_frontmost":true}]
}}
```

A check uses either `view` plus `points_px` or `toward_camera` plus `points_m`. Pixel-mode results include both the authored pixel and its calculated world-space ray anchor.

### Surface integrity

Use a surface contract when an asset has an intentional tear beside a panel that must stay intact. A single watertight hood can still have a tunnel through its back. A solid shell can also be hidden by the wrong garment.

- `mesh_integrity` checks a named part across its primitives in the active rest scene. It welds exactly coincident positions across UV and normal seams, counts face components joined by edges, and rejects degenerate faces, nonmanifold edges and inconsistent winding. Set `expected_components` for the intended number of pieces (default 1). Set `require_closed: true` for a garment with modeled thickness. Failed component and edge checks include example world positions in metres.
- `visible_path` traces a polyline in calibrated reference pixels, including both ends and every corner. The named `part` must be the first opaque surface along every ray. An unintended hole, a foreground part or a depth tie fails. Set `max_step_px` to the smallest feature you want to probe (default 1 pixel). Set `max_depth_step_m` to catch abrupt changes in depth within the same part. Set `min_clearance_m` for a required depth margin from other parts. Optional names in `optional_surface_parts` may share coverage with the required part, for example when two exports use different mesh splits for one shell. Model variants may omit these alternates. The report includes failure counts, up to 16 pixel locations, competing part names and observed depths.
- `body_distance` measures the true shortest 3D distance from a material point on `part` to any triangle of the named `body` in the assembled rest pose. Give inclusive `min_m` and `max_m` bounds, `max_offset_m`, and one or more `samples`. Each sample has a zero-based `face` in the part's exported triangle order across primitives, three `barycentric` weights summing to one, and its expected world location `reference_m`. The same material point follows a topology-preserving edit. A missing face or a point outside its allowed offset fails. For a retopologized part, register the samples on the replacement topology.
- `visible_edge` preserves an intentional tear or hem in the assembled model. Select the `part`, calibrated `view`, traced `edge_px`, scan region and `max_mean_error_px`. It uses the same visibility measurement as a cloth-cut guide and includes all other active scene parts as occluders. To reuse a guide check, copy its fields into the surface contract and set `id`, `type: "visible_edge"` and `part` on it. Optional `sample_ranges_px` gives sorted, disjoint, inclusive intervals on the sampling axis (x for a top or bottom edge, y for a left or right edge). They pool the measured errors on the portions of a trace that apply. The view in this contract uses the world-space calibration described above. [Edge and scan-region options](LANGUAGE.md#reference-guided-cloth-cuts)

```json
{"version":1,"geometry":{
  "reference_views":{"rear":{"origin_px":[160,340],"pixels_per_meter":1000,
                             "toward_camera":[0,0,-1],"up":[0,1,0]}},
  "checks":[
    {"id":"hood_is_one_piece","type":"mesh_integrity","part":"hood","require_closed":true},
    {"id":"hood_center_seam","type":"visible_path","part":"hood","view":"rear",
     "path_px":[[160,90],[160,108]],"max_step_px":0.25,"max_depth_step_m":0.01},
    {"id":"shell_rim_stays_visible","type":"visible_path","part":"shell","view":"rear",
     "path_px":[[119,152],[146,138],[167,136],[192,145]],"min_clearance_m":0.001}
  ]}}
```

Place the traces on material that should be visible in that view. Use separate traces around intended cutouts, straps or tools that interrupt the surface. Add views for opposite shoulders and the rear quarter to cover those angles. Visibility is sampled in the exported rest pose. Transparent materials, changes outside those paths and motion require their own review.

Run `forge-ultimate surface-audit model.glb --contract integrity.json` to check an existing asset. To enforce the geometry checks while editing, pass `--integrity integrity.json` to `cloth-cut`, or set the `integrity` path on a JSON-lines `cloth_cut` request. Forge checks the serialized candidate in its complete scene before publishing it. A failure returns `ok: false`, withholds the new file and preserves any existing output.


## Reference Decomposition & Original-Reference Finisher

`forge-ultimate reference-decompose` translates finished, colored, or weathered reference art into registered geometric passes for tracing while preserving strict metrological provenance:

```sh
# Single finished image -> clay, albedo, 16-bit camera normals, 16-bit relative depth, structural lines, and Stage-3 micro-normals
./build/forge-ultimate reference-decompose views/front.png --out-dir passes --prefix front

# Full reference board -> upgrades every view without overwriting existing rendered/captured ground-truth passes
./build/forge-ultimate reference-decompose board.json --out board-decomposed.json --passes-dir passes
```

- **Chromaticity vs. 3D Fold Disentanglement (`passes.clay`, `passes.albedo`):** Scale-invariant RGB chromaticity gating suppresses painted surface stripes where ordinal depth is flat while Weber-stabilized Screened-Poisson integration lifts dark cloth folds (`sRGB < 32`) into sustained matte-clay contrast.
- **Provenance Honesty (`passes.depth`, `passes.normal`):** Decomposed depth is always recorded as `"provenance": "estimated"`, `"encoding": "relative"`, `"near": "bright"` and never promoted to `linear_meters`. Pre-existing `"rendered"` or `"captured"` passes on a board are preserved untouched.
- **Two-Face Rim Thickness Upper Bound (`reference_rim_thickness`):** Apparent pixel width across resolved `outer_face_px` and `inner_face_px` on a calibrated orthographic view reports `calibrated_two_face_rim_upper_bound` (`normal_thickness_upper_bound_mm`) unless edge-on orientation is verified (`edge_on_verified: true`), and rejects `"estimated"` depth as a millimeter thickness source.
- **Stage-3 Original-Reference Finisher (`original_reference_finisher`):** Compares the full-resolution source reference against the smooth clay/albedo decomposition to recover sub-millimeter surface micro-relief (`*-detail-normal.png`, 16-bit camera-space RGB) and specular sheen cues (`*-roughness.png`).

## Reference review (inside-the-outline agreement and undrawn surface), 2026-11-28

`reference_review_contract` covers `reference-agreement` and `reference-coverage`; the cases are listed in [REFERENCE_REVIEW.md](REFERENCE_REVIEW.md#tests). On the fresh reference armored character rebuild (783,244 triangles, four drawings) the outline scores reproduced the earlier independent check exactly (0.965, 0.900, 0.943, 0.894), while the inside-the-outline `sculpted_score` was 0.22 overall: head and hood 0.49, shoulders and chest 0.29, waist and skirt 0.14, lower legs and feet 0.03 (64% of drawn edges there exist only as paint). 34% of the outside surface is in no drawing or only edge-on; six requested views would bring that to 10%. Each command ran in about two seconds. These scores compare edge positions only; they do not approve likeness.

`game-weight` (same contract) reduced the fresh reference armored character rebuild from 783,244 to 59,984 triangles and 84.5 to 11.4 MB with every layer, material and texture layout kept: outline match 99.4% from eight sides, mean surface movement 2.5 mm, inside-the-outline `sculpted_score` 0.219 to 0.212. A trial of the existing `auto_rig` + `motion_match` on that lighter copy ran in 67 s and the legs stride, but each layer was skinned on its own, so straps and cloth tear away from the body and the arms fold in; layered models need skinning that takes cloth and gear weights from the body beneath. Not fixed here.

## Character finishing

`character_finish_contract` covers `reference-emboss`, `shadow-lift` and `layer-rig` on small made-up models; see `CHARACTER_FINISH.md` for what it checks and for the measured results on a real character.
