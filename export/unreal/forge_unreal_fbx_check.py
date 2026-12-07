"""
Unreal Engine 5 headless FBX import & skeleton verification script for Forge binary FBX 7500 exports.

Usage (UnrealEditor-Cmd headless Python):
  UnrealEditor-Cmd PROJECT.uproject -run=pythonscript -script=".../forge_unreal_fbx_check.py" \
    -fbx="/path/to/character.fbx" -expected="/path/to/expected_joints.json" -out="/path/to/ue_check.json"
"""
import json
import os
import sys
import unreal


def _arg(flag: str, default: str = "") -> str:
    prefix = f"-{flag}="
    for a in sys.argv:
        if a.startswith(prefix):
            return a[len(prefix):].strip('"')
    return default


def main() -> None:
    fbx_path = _arg("fbx")
    expected_path = _arg("expected")
    out_path = _arg("out", "ue_fbx_check.json")

    options = unreal.FbxImportUI()
    options.import_mesh = True
    options.import_as_skeletal = True
    options.import_animations = True
    options.automated_import_should_detect_type = False
    options.mesh_type_to_import = unreal.FBXImportType.FBXIT_SKELETAL_MESH

    task = unreal.AssetImportTask()
    task.filename = fbx_path
    task.destination_path = "/Game/ForgeFbxVerify"
    task.destination_name = os.path.splitext(os.path.basename(fbx_path))[0]
    task.replace_existing = True
    task.automated = True
    task.save = False
    task.options = options

    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])

    skel_mesh = None
    anim_count = 0
    for p in task.imported_object_paths:
        obj = unreal.EditorAssetLibrary.load_asset(p)
        if isinstance(obj, unreal.SkeletalMesh):
            skel_mesh = obj
        elif isinstance(obj, unreal.AnimSequence):
            anim_count += 1

    if skel_mesh is None:
        raise RuntimeError(f"Unreal failed to import SkeletalMesh from {fbx_path}")

    skeleton = skel_mesh.skeleton
    ref_pose = skeleton.get_reference_pose()
    bone_names = {str(n) for n in ref_pose.get_bone_names()}

    expected = []
    if expected_path and os.path.exists(expected_path):
        with open(expected_path, "r", encoding="utf-8") as f:
            expected = [j["name"] for j in json.load(f).get("joints", [])]

    matched = sum(1 for n in expected if n in bone_names)
    report = {
        "ok": (len(expected) == 0 or matched == len(expected)),
        "unreal_bones_count": len(bone_names),
        "expected_joints": len(expected),
        "matched_joints": matched,
        "animation_sequences": anim_count,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
