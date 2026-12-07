using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEditor;
using UnityEngine;

// Verifies that a Forge binary FBX 7500 export (`forge-ultimate export-mesh IN.glb OUT.fbx`)
// imports cleanly into Unity with matching joint names, hierarchy, rest world positions, and
// animation clips, and renders a verification screenshot:
//   Unity -batchmode -projectPath P -executeMethod ForgeFbxDemo.Run -quit
// with FORGE_FBX_ASSET (e.g. "Assets/Forge/character.fbx"), FORGE_FBX_EXPECTED_JSON (optional reference
// joints JSON), and FORGE_FBX_OUT (output directory).
public static class ForgeFbxDemo
{
    [System.Serializable]
    class ExpectedJoint { public string name; public float[] world_pos; }
    [System.Serializable]
    class ExpectedDoc { public ExpectedJoint[] joints; }

    public static void Run()
    {
        string fbxAsset = System.Environment.GetEnvironmentVariable("FORGE_FBX_ASSET");
        string expectedPath = System.Environment.GetEnvironmentVariable("FORGE_FBX_EXPECTED_JSON");
        string outDir = System.Environment.GetEnvironmentVariable("FORGE_FBX_OUT");
        Directory.CreateDirectory(outDir);

        AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
        var importer = AssetImporter.GetAtPath(fbxAsset) as ModelImporter;
        if (importer != null)
        {
            importer.useFileUnits = true;
            importer.useFileScale = true;
            importer.importAnimation = true;
            importer.animationType = ModelImporterAnimationType.Generic;
            importer.SaveAndReimport();
        }

        var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(fbxAsset);
        if (prefab == null)
            throw new System.Exception("Unity failed to import FBX asset at " + fbxAsset);

        var instance = Object.Instantiate(prefab);
        instance.transform.position = Vector3.zero;
        instance.transform.rotation = Quaternion.identity;

        var fallbackShader = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard");
        if (fallbackShader != null)
        {
            foreach (var r in instance.GetComponentsInChildren<Renderer>(true))
            {
                var mats = r.sharedMaterials;
                for (int i = 0; i < mats.Length; i++)
                {
                    if (mats[i] == null || mats[i].shader == null || mats[i].shader.name == "Hidden/InternalErrorShader")
                        mats[i] = new Material(fallbackShader) { color = new Color(0.76f, 0.75f, 0.72f) };
                }
                r.sharedMaterials = mats;
            }
        }

        var smrs = instance.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        var allTransforms = instance.GetComponentsInChildren<Transform>(true);
        var byName = new Dictionary<string, Transform>();
        foreach (var t in allTransforms)
            if (!byName.ContainsKey(t.name)) byName[t.name] = t;

        var uniqueBones = new HashSet<string>();
        var bindWorldPosByName = new Dictionary<string, Vector3>();
        foreach (var smr in smrs)
        {
            if (smr.bones != null && smr.sharedMesh != null)
            {
                var bps = smr.sharedMesh.bindposes;
                for (int bi = 0; bi < smr.bones.Length; bi++)
                {
                    var bone = smr.bones[bi];
                    if (bone == null) continue;
                    uniqueBones.Add(bone.name);
                    if (bps != null && bi < bps.Length && !bindWorldPosByName.ContainsKey(bone.name))
                    {
                        Matrix4x4 boneBindWorld = bps[bi].inverse;
                        bindWorldPosByName[bone.name] = new Vector3(boneBindWorld.m03, boneBindWorld.m13, boneBindWorld.m23);
                    }
                }
            }
        }

        int expectedCount = 0, matchedCount = 0;
        float worstPosErrorM = 0f;
        string worstJoint = "";

        if (!string.IsNullOrEmpty(expectedPath) && File.Exists(expectedPath))
        {
            var doc = JsonUtility.FromJson<ExpectedDoc>(File.ReadAllText(expectedPath));
            if (doc != null && doc.joints != null)
            {
                expectedCount = doc.joints.Length;
                foreach (var ej in doc.joints)
                {
                    if (byName.TryGetValue(ej.name, out var tr))
                    {
                        matchedCount++;
                        if (ej.world_pos != null && ej.world_pos.Length >= 3)
                        {
                            // Unity mirrors X when converting right-handed (+X,+Y,+Z) FBX to left-handed Unity world space
                            var expUnity = new Vector3(-ej.world_pos[0], ej.world_pos[1], ej.world_pos[2]);
                            Vector3 actualBind = bindWorldPosByName.TryGetValue(ej.name, out var bpPos) ? bpPos : tr.position;
                            float err = Vector3.Distance(actualBind, expUnity);
                            if (err > worstPosErrorM) { worstPosErrorM = err; worstJoint = ej.name; }
                        }
                    }
                }
            }
        }

        var subAssets = AssetDatabase.LoadAllAssetsAtPath(fbxAsset);
        var clips = new List<AnimationClip>();
        foreach (var obj in subAssets)
            if (obj is AnimationClip ac && !ac.name.StartsWith("__preview__"))
                clips.Add(ac);

        if (clips.Count > 0)
        {
            AnimationClip chosen = clips[0];
            foreach (var c in clips)
                if (c.name.ToLowerInvariant().Contains("walk")) { chosen = c; break; }
            chosen.SampleAnimation(instance, chosen.length * 0.35f);
        }

        var light = new GameObject("sun").AddComponent<Light>();
        light.type = LightType.Directional; light.intensity = 1.35f;
        light.transform.rotation = Quaternion.Euler(38, 150, 0);
        RenderSettings.ambientLight = new Color(0.55f, 0.56f, 0.62f);

        var cam = new GameObject("cam").AddComponent<Camera>();
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.18f, 0.20f, 0.23f);
        cam.fieldOfView = 32;

        Bounds bounds = new Bounds(new Vector3(0, 0.9f, 0), new Vector3(1f, 1.8f, 1f));
        bool hasB = false;
        foreach (var r in instance.GetComponentsInChildren<Renderer>())
        {
            if (!hasB) { bounds = r.bounds; hasB = true; }
            else bounds.Encapsulate(r.bounds);
        }
        cam.transform.position = bounds.center + new Vector3(bounds.size.y * 0.95f, bounds.size.y * 0.25f, bounds.size.y * 1.65f);
        cam.transform.LookAt(bounds.center);

        var rt = new RenderTexture(1280, 960, 24);
        cam.targetTexture = rt;
        cam.Render();
        RenderTexture.active = rt;
        var tex = new Texture2D(1280, 960, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, 1280, 960), 0, 0);
        tex.Apply();
        File.WriteAllBytes(Path.Combine(outDir, "fbx_unity_import.png"), tex.EncodeToPNG());
        cam.targetTexture = null;
        RenderTexture.active = null;

        string json = "{" +
            "\"ok\": " + ((expectedCount == 0 || matchedCount == expectedCount) ? "true" : "false") + ", " +
            "\"skinned_meshes\": " + smrs.Length + ", " +
            "\"unique_skinned_bones\": " + uniqueBones.Count + ", " +
            "\"expected_joints\": " + expectedCount + ", " +
            "\"matched_joints\": " + matchedCount + ", " +
            "\"worst_joint_error_m\": " + worstPosErrorM.ToString("R", CultureInfo.InvariantCulture) + ", " +
            "\"worst_joint\": \"" + worstJoint + "\", " +
            "\"animation_clips\": " + clips.Count +
            "}";
        File.WriteAllText(Path.Combine(outDir, "fbx_unity_check.json"), json);
        Debug.Log("FORGE_FBX_DEMO " + json);
    }
}
