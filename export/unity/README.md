# Forge characters in Unity

## Character packages

`character_package` in a Forge recipe writes `NODE.character/`: the textured, skinned model with any held prop,
every clip, and a manifest. To bring it into a Unity project:

1. Copy `Editor/ForgeCharacterImporter.cs` into the project's `Assets` (any `Editor` folder).
2. Copy the package folder into `Assets`. The `.glb` is not needed by this importer and can be left out.
3. **Forge > Import Character Package...** and pick the `.character.json`.

It makes a prefab with a `SkinnedMeshRenderer`, the skeleton, materials (URP Lit when the project uses URP,
otherwise Standard) with base colour, normal and metallic-smoothness maps, one `AnimationClip` per packaged clip
(`NAME@clip.anim`) and an Animator Controller with a state for each. Clips are Generic, not Humanoid: they play on
this character as packaged, and Unity's own retargeting to other characters is not set up. Clips marked
`travel_in_clip` move the hips through the world; either let them, or package with `in_place: true` and move the
character yourself by `travel_m_per_s`.

`Editor/ForgeCharacterDemo.cs` is the check Forge's validation uses: it imports a package, poses a copy in the
middle of every clip, compares every joint's position with the one Forge recorded in the manifest, and saves
pictures. Checked on Unity 6000.6.4f1 (macOS, built-in pipeline).

Unreal needs no importer: drag the package's `.glb` into the Content Browser.

## Environment packages

`forge land package SITE.forge --out DIR` writes a site as unique pieces plus placements for its trees and grass.

1. Copy `ForgeEnvironment.shader`, `ForgeInstancedField.cs` and `Editor/ForgeEnvironmentImporter.cs` into `Assets`.
2. Copy the package folder into `Assets`.
3. **Forge > Import Environment Package...** and pick the `.environment.json`.

It builds one object holding the fixed pieces, every tree with a `LODGroup` using the package's lower-detail
models, a `ForgeInstancedField` per grass model (drawn with GPU instancing, no object per clump, skipped beyond
its draw distance), a sun, sky light and fog set from the package's numbers, and its saved camera. The shader is
for the built-in render pipeline: vertex colour times texture, lit on both faces, with shadows, wind sway and
root shading on grass. URP needs its own shader, not written. Colliders are not added; the package's height map
gives ground height.

The light, sky and fog are set to resemble Forge's, not reproduce it: there are no clouds, sun glow or mist rays.
`Editor/ForgeEnvironmentDemo.cs` renders from the saved camera for comparison with Forge's own picture.

## Crowd bakes

`crowd_bake` in a Forge recipe writes `NODE.crowd/` with a manifest, a raw mesh, a float position texture and a
normal image. These three files turn that into something a Unity game can draw in the hundreds.

1. Copy `ForgeCrowd.shader`, `ForgeCrowdUnit.cs` and `Editor/` into the project's `Assets`.
2. Copy the bake folder into `Assets`.
3. **Forge > Import Crowd Bake...** and pick the `.crowd.json`. It makes one `ForgeCrowdUnit` asset holding the
   mesh, the textures, the material and the clip list.
4. Give each copy a `MeshFilter` and `MeshRenderer` with the unit's mesh and material, then pick its clip:

```csharp
var block = new MaterialPropertyBlock();
unit.Apply(block, unit.Find("walk"), startedAt: crowdTime);
renderer.SetPropertyBlock(block);
// once per frame, for every crowd:
ForgeCrowdUnit.SetTime(crowdTime);
// clips play on the spot; move the unit yourself:
transform.position += transform.rotation * unit.clips[i].travelPerSecond * Time.deltaTime;
```

The shader is one unlit pass with its own simple light, so it works in the built-in pipeline and in URP. It has no
shadows; add a shadow-caster pass that repeats the vertex lookup if the game needs them.

`Editor/ForgeCrowdDemo.cs` is the check Forge's own validation uses: it imports a bake, stands 384 copies in a
field and saves two pictures. Checked on Unity 6000.6.4f1 (macOS, Metal). Frame rate was not measured.
