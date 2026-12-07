"""
Headless Unreal Engine 5.x Interchange Import Verification Script.

Run via:
    UnrealEditor-Cmd.exe <YourProject>.uproject -NullRHI -unattended -nop4 -nosplash \
      -ExecutePythonScript=benchmarks/verify_unreal_import.py
Environment variables:
    FORGE_UE_INPUT_GLB : path to exported *_unreal.glb
    FORGE_UE_INPUT_FBX : optional path to exported *.fbx
    FORGE_UE_REPORT    : output JSON report path (default: ue_verify_report.json)
"""
import json, os, traceback
import unreal


def inspect_path(dest_path):
    ar = unreal.AssetRegistryHelpers.get_asset_registry()
    assets = ar.get_assets_by_path(dest_path, recursive=True)
    info = {"dest_path": dest_path, "total_assets": len(assets), "asset_classes": {}, "skeletal_meshes": [], "anim_sequences": []}
    for ad in assets:
        cls = str(ad.asset_class_path.asset_name)
        info["asset_classes"][cls] = info["asset_classes"].get(cls, 0) + 1
        obj = ad.get_asset()
        if isinstance(obj, unreal.SkeletalMesh):
            morphs = [str(m.get_name()) for m in obj.get_editor_property("morph_targets")]
            info["skeletal_meshes"].append({"name": obj.get_name(), "morph_target_count": len(morphs)})
        elif isinstance(obj, unreal.AnimSequence):
            info["anim_sequences"].append({"name": obj.get_name(), "play_length_s": round(float(obj.get_play_length()), 3)})
    return info


def import_file(src, dest):
    task = unreal.AssetImportTask()
    task.filename = src
    task.destination_path = dest
    task.automated = True
    task.replace_existing = True
    task.save = False
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    return inspect_path(dest)


def main():
    glb = os.environ.get("FORGE_UE_INPUT_GLB", "")
    fbx = os.environ.get("FORGE_UE_INPUT_FBX", "")
    out = os.environ.get("FORGE_UE_REPORT", "ue_verify_report.json")
    rep = {"engine_version": unreal.SystemLibrary.get_engine_version()}
    if glb and os.path.exists(glb):
        rep["glb_import"] = import_file(glb, "/Game/ForgeVerify/GLB")
    if fbx and os.path.exists(fbx):
        rep["fbx_import"] = import_file(fbx, "/Game/ForgeVerify/FBX")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    unreal.log("FORGE_UE_VERIFY_DONE: " + json.dumps(rep))


if __name__ == "__main__":
    main()
