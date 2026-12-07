using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Animations;
using UnityEngine;

// Turns a Forge character package (NAME.character.json and the files beside it, anywhere
// under Assets) into a prefab: skinned mesh, skeleton, materials, one AnimationClip per
// packaged clip and an Animator Controller with a state for each.
public static class ForgeCharacterImporter
{
    [Serializable] public class Section { public int offset, count; }
    [Serializable] public class Layout { public Section positions, normals, uv0, skin_joints, skin_weights, indices_body, indices_prop, inverse_bind, joint_rest; }
    [Serializable] public class JointJson { public string name; public int parent; }
    [Serializable] public class Files { public string raw, base_color, normal, metallic_roughness, painted_palette; }
    [Serializable] public class ClipJson
    {
        public string name; public int frames; public float seconds; public bool loop, travel_in_clip;
        public float[] travel_m_per_s; public int times_offset, root_offset, rotations_offset;
    }
    [Serializable] public class Check { public string clip; public float time_s; public float[] joint_positions_xyz; }
    [Serializable] public class ConstraintJson
    {
        public string type, bone, target, pole_target, axes, track_axis;
        public float[] target_pos, pole_pos, min_deg, max_deg;
        public float influence = 1f, scale = 1f, rest_length_m = 0f, damping = 0.08f;
        public bool volume_preserve = true;
        public int chain_length = 2, iterations = 16;
    }
    [Serializable] public class Manifest
    {
        public string name, root_joint; public int vertices; public float height_m; public bool double_sided;
        public JointJson[] joints; public ClipJson[] clips; public Check[] verify;
        public ConstraintJson[] constraints;
        public Files files; public Layout raw_layout;
    }

    public class Result
    {
        public GameObject prefab; public AnimationClip[] clips; public Manifest manifest; public string[] jointPaths;
    }

    [MenuItem("Forge/Import Character Package...")]
    static void Pick()
    {
        string path = EditorUtility.OpenFilePanel("Forge character package", Application.dataPath, "json");
        if (string.IsNullOrEmpty(path)) return;
        if (!path.StartsWith(Application.dataPath)) { Debug.LogError("Copy the package folder into Assets first."); return; }
        Selection.activeObject = Import("Assets" + path.Substring(Application.dataPath.Length)).prefab;
    }

    public static Result Import(string manifestAssetPath)
    {
        string folder = Path.GetDirectoryName(manifestAssetPath).Replace('\\', '/');
        var m = JsonUtility.FromJson<Manifest>(File.ReadAllText(manifestAssetPath));
        if (m == null || m.joints == null || m.vertices <= 0) throw new Exception("Not a Forge character package: " + manifestAssetPath);
        byte[] raw = File.ReadAllBytes(folder + "/" + m.files.raw);
        var layout = m.raw_layout;
        int n = m.vertices, jointCount = m.joints.Length;

        // Forge is right-handed with +Y up; Unity is left-handed. Mirror X everywhere and reverse each triangle.
        var positions = new Vector3[n]; var normals = new Vector3[n]; var uv = new Vector2[n]; var weights = new BoneWeight[n];
        for (int i = 0; i < n; i++)
        {
            positions[i] = new Vector3(-F(raw, layout.positions.offset + i * 12), F(raw, layout.positions.offset + i * 12 + 4), F(raw, layout.positions.offset + i * 12 + 8));
            normals[i] = new Vector3(-F(raw, layout.normals.offset + i * 12), F(raw, layout.normals.offset + i * 12 + 4), F(raw, layout.normals.offset + i * 12 + 8));
            uv[i] = new Vector2(F(raw, layout.uv0.offset + i * 8), 1f - F(raw, layout.uv0.offset + i * 8 + 4));
            int j = layout.skin_joints.offset + i * 8, w = layout.skin_weights.offset + i * 16;
            weights[i] = new BoneWeight
            {
                boneIndex0 = BitConverter.ToUInt16(raw, j), boneIndex1 = BitConverter.ToUInt16(raw, j + 2),
                boneIndex2 = BitConverter.ToUInt16(raw, j + 4), boneIndex3 = BitConverter.ToUInt16(raw, j + 6),
                weight0 = F(raw, w), weight1 = F(raw, w + 4), weight2 = F(raw, w + 8), weight3 = F(raw, w + 12)
            };
        }
        int[] body = Triangles(raw, layout.indices_body), prop = Triangles(raw, layout.indices_prop);

        var root = new GameObject(m.name);
        var bones = new Transform[jointCount];
        var bindPoses = new Matrix4x4[jointCount];
        for (int j = 0; j < jointCount; j++) bones[j] = new GameObject(m.joints[j].name).transform;
        for (int j = 0; j < jointCount; j++)
        {
            bones[j].SetParent(m.joints[j].parent >= 0 ? bones[m.joints[j].parent] : root.transform, false);
            int r = layout.joint_rest.offset + j * 40;
            bones[j].localPosition = new Vector3(-F(raw, r), F(raw, r + 4), F(raw, r + 8));
            bones[j].localRotation = new Quaternion(F(raw, r + 12), -F(raw, r + 16), -F(raw, r + 20), F(raw, r + 24));
            bones[j].localScale = new Vector3(F(raw, r + 28), F(raw, r + 32), F(raw, r + 36));
            var bind = new Matrix4x4();
            for (int k = 0; k < 16; k++) bind[k] = F(raw, layout.inverse_bind.offset + j * 64 + k * 4); // both are column major
            // Mirroring X on both sides of the matrix flips the sign of every entry with exactly one X index.
            bind.m01 = -bind.m01; bind.m02 = -bind.m02; bind.m03 = -bind.m03; bind.m10 = -bind.m10; bind.m20 = -bind.m20; bind.m30 = -bind.m30;
            bindPoses[j] = bind;
        }

        var mesh = new Mesh { name = m.name };
        mesh.indexFormat = n > 65535 ? UnityEngine.Rendering.IndexFormat.UInt32 : UnityEngine.Rendering.IndexFormat.UInt16;
        mesh.vertices = positions; mesh.normals = normals; mesh.uv = uv; mesh.boneWeights = weights; mesh.bindposes = bindPoses;
        bool hasBody = body.Length > 0, hasProp = prop.Length > 0;
        mesh.subMeshCount = (hasBody ? 1 : 0) + (hasProp ? 1 : 0);
        int sub = 0;
        if (hasBody) mesh.SetTriangles(body, sub++);
        if (hasProp) mesh.SetTriangles(prop, sub++);
        mesh.RecalculateTangents();
        mesh.RecalculateBounds();

        AssetDatabase.Refresh();
        var materials = new List<Material>();
        if (hasBody) materials.Add(BodyMaterial(m, folder));
        if (hasProp) materials.Add(Lit(m.name + " painted", Texture(folder, m.files.painted_palette, false, true), null, null, 0.4f, false));

        var meshObject = new GameObject("mesh");
        meshObject.transform.SetParent(root.transform, false);
        var skin = meshObject.AddComponent<SkinnedMeshRenderer>();
        skin.sharedMesh = mesh; skin.bones = bones; skin.sharedMaterials = materials.ToArray();
        int rootIndex = Array.FindIndex(m.joints, j => j.name == m.root_joint);
        skin.rootBone = bones[Mathf.Max(0, rootIndex)];
        skin.updateWhenOffscreen = true; // clips can travel well away from the rest pose

        var paths = new string[jointCount];
        for (int j = 0; j < jointCount; j++) paths[j] = AnimationUtility.CalculateTransformPath(bones[j], root.transform);
        var clips = new AnimationClip[m.clips.Length];
        var controllerPath = folder + "/" + m.name + ".controller";
        AssetDatabase.DeleteAsset(controllerPath);
        var controller = AnimatorController.CreateAnimatorControllerAtPath(controllerPath);
        for (int c = 0; c < m.clips.Length; c++)
        {
            var source = m.clips[c];
            var clip = new AnimationClip { name = source.name, frameRate = 30 };
            int frames = source.frames;
            var times = new float[frames];
            for (int f = 0; f < frames; f++) times[f] = F(raw, source.times_offset + f * 4);
            for (int j = 0; j < jointCount; j++)
            {
                var x = new Keyframe[frames]; var y = new Keyframe[frames]; var z = new Keyframe[frames]; var w = new Keyframe[frames];
                int at = source.rotations_offset + j * frames * 16;
                for (int f = 0; f < frames; f++)
                {
                    x[f] = new Keyframe(times[f], F(raw, at + f * 16));
                    y[f] = new Keyframe(times[f], -F(raw, at + f * 16 + 4));
                    z[f] = new Keyframe(times[f], -F(raw, at + f * 16 + 8));
                    w[f] = new Keyframe(times[f], F(raw, at + f * 16 + 12));
                }
                clip.SetCurve(paths[j], typeof(Transform), "localRotation.x", Smooth(x));
                clip.SetCurve(paths[j], typeof(Transform), "localRotation.y", Smooth(y));
                clip.SetCurve(paths[j], typeof(Transform), "localRotation.z", Smooth(z));
                clip.SetCurve(paths[j], typeof(Transform), "localRotation.w", Smooth(w));
            }
            {
                var x = new Keyframe[frames]; var y = new Keyframe[frames]; var z = new Keyframe[frames];
                for (int f = 0; f < frames; f++)
                {
                    x[f] = new Keyframe(times[f], -F(raw, source.root_offset + f * 12));
                    y[f] = new Keyframe(times[f], F(raw, source.root_offset + f * 12 + 4));
                    z[f] = new Keyframe(times[f], F(raw, source.root_offset + f * 12 + 8));
                }
                string rootPath = paths[Mathf.Max(0, rootIndex)];
                clip.SetCurve(rootPath, typeof(Transform), "localPosition.x", Smooth(x));
                clip.SetCurve(rootPath, typeof(Transform), "localPosition.y", Smooth(y));
                clip.SetCurve(rootPath, typeof(Transform), "localPosition.z", Smooth(z));
            }
            clip.EnsureQuaternionContinuity();
            var settings = AnimationUtility.GetAnimationClipSettings(clip);
            settings.loopTime = source.loop;
            AnimationUtility.SetAnimationClipSettings(clip, settings);
            string clipPath = folder + "/" + m.name + "@" + source.name + ".anim";
            AssetDatabase.DeleteAsset(clipPath);
            AssetDatabase.CreateAsset(clip, clipPath);
            controller.AddMotion(clip); // the first clip becomes the default state
            clips[c] = clip;
        }
        root.AddComponent<Animator>().runtimeAnimatorController = controller;

        if (m.constraints != null && m.constraints.Length > 0)
        {
            var solver = root.AddComponent<ForgeRigConstraints>();
            var rules = new List<ForgeRigConstraints.ConstraintRule>();
            for (int ci = 0; ci < m.constraints.Length; ci++)
            {
                var srcC = m.constraints[ci];
                int bi = Array.FindIndex(m.joints, j => j.name == srcC.bone);
                if (bi < 0) continue;
                int ti = string.IsNullOrEmpty(srcC.target) ? -1 : Array.FindIndex(m.joints, j => j.name == srcC.target);
                int pi = string.IsNullOrEmpty(srcC.pole_target) ? -1 : Array.FindIndex(m.joints, j => j.name == srcC.pole_target);
                var r = new ForgeRigConstraints.ConstraintRule
                {
                    type = srcC.type,
                    bone = bones[bi],
                    target = ti >= 0 ? bones[ti] : null,
                    poleTarget = pi >= 0 ? bones[pi] : null,
                    axes = string.IsNullOrEmpty(srcC.axes) ? "xyz" : srcC.axes,
                    trackAxis = string.IsNullOrEmpty(srcC.track_axis) ? "+Y" : srcC.track_axis,
                    influence = srcC.influence > 0f ? srcC.influence : 1f,
                    scale = srcC.scale != 0f ? srcC.scale : 1f,
                    restLength = srcC.rest_length_m,
                    volumePreserve = srcC.volume_preserve,
                    chainLength = srcC.chain_length > 0 ? srcC.chain_length : 2,
                    iterations = srcC.iterations > 0 ? srcC.iterations : 16,
                    damping = srcC.damping > 0f ? srcC.damping : 0.08f
                };
                if (srcC.target_pos != null && srcC.target_pos.Length >= 3)
                {
                    r.hasTargetPos = true;
                    r.targetPos = new Vector3(-srcC.target_pos[0], srcC.target_pos[1], srcC.target_pos[2]);
                }
                if (srcC.pole_pos != null && srcC.pole_pos.Length >= 3)
                {
                    r.hasPolePos = true;
                    r.polePos = new Vector3(-srcC.pole_pos[0], srcC.pole_pos[1], srcC.pole_pos[2]);
                }
                if (srcC.min_deg != null && srcC.min_deg.Length >= 3) r.minDeg = new Vector3(srcC.min_deg[0], -srcC.max_deg[1], -srcC.max_deg[2]);
                if (srcC.max_deg != null && srcC.max_deg.Length >= 3) r.maxDeg = new Vector3(srcC.max_deg[0], -srcC.min_deg[1], -srcC.min_deg[2]);
                rules.Add(r);
            }
            solver.constraints = rules.ToArray();
        }

        string meshPath = folder + "/" + m.name + ".mesh.asset";
        AssetDatabase.DeleteAsset(meshPath);
        AssetDatabase.CreateAsset(mesh, meshPath);
        for (int i = 0; i < materials.Count; i++)
        {
            string materialPath = folder + "/" + materials[i].name + ".mat";
            AssetDatabase.DeleteAsset(materialPath);
            AssetDatabase.CreateAsset(materials[i], materialPath);
        }
        string prefabPath = folder + "/" + m.name + ".prefab";
        var prefab = PrefabUtility.SaveAsPrefabAsset(root, prefabPath);
        UnityEngine.Object.DestroyImmediate(root);
        AssetDatabase.SaveAssets();
        Debug.Log($"Forge character '{m.name}': {n} vertices, {jointCount} joints, {clips.Length} clips, prefab {prefabPath}");
        return new Result { prefab = prefab, clips = clips, manifest = m, jointPaths = paths };
    }

    static Material BodyMaterial(Manifest m, string folder)
    {
        // glTF keeps roughness in green and metalness in blue; Unity wants metalness in red and smoothness in alpha.
        Texture2D packed = null;
        if (!string.IsNullOrEmpty(m.files.metallic_roughness))
        {
            var source = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);
            source.LoadImage(File.ReadAllBytes(folder + "/" + m.files.metallic_roughness));
            var pixels = source.GetPixels32();
            for (int i = 0; i < pixels.Length; i++)
                pixels[i] = new Color32(pixels[i].b, pixels[i].b, pixels[i].b, (byte)(255 - pixels[i].g));
            var output = new Texture2D(source.width, source.height, TextureFormat.RGBA32, false, true);
            output.SetPixels32(pixels);
            string path = folder + "/" + m.name + ".unity_metallic_smoothness.png";
            File.WriteAllBytes(path, output.EncodeToPNG());
            AssetDatabase.ImportAsset(path);
            packed = Texture(folder, m.name + ".unity_metallic_smoothness.png", false, false);
        }
        return Lit(m.name, Texture(folder, m.files.base_color, false, false), Texture(folder, m.files.normal, true, false), packed, 0.3f, m.double_sided);
    }

    static Texture2D Texture(string folder, string file, bool normalMap, bool point)
    {
        if (string.IsNullOrEmpty(file)) return null;
        string path = folder + "/" + file;
        var importer = AssetImporter.GetAtPath(path) as TextureImporter;
        if (importer != null)
        {
            importer.textureType = normalMap ? TextureImporterType.NormalMap : TextureImporterType.Default;
            importer.sRGBTexture = !normalMap && !file.Contains("metallic");
            if (point) { importer.filterMode = FilterMode.Point; importer.mipmapEnabled = false; importer.textureCompression = TextureImporterCompression.Uncompressed; }
            importer.SaveAndReimport();
        }
        return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
    }

    static Material Lit(string name, Texture2D baseColour, Texture2D normal, Texture2D metallicSmoothness, float smoothness, bool doubleSided)
    {
        var urp = Shader.Find("Universal Render Pipeline/Lit");
        var material = new Material(urp != null ? urp : Shader.Find("Standard")) { name = name };
        material.SetTexture(urp != null ? "_BaseMap" : "_MainTex", baseColour);
        if (normal != null) { material.SetTexture("_BumpMap", normal); material.EnableKeyword("_NORMALMAP"); }
        if (metallicSmoothness != null)
        {
            material.SetTexture("_MetallicGlossMap", metallicSmoothness);
            material.EnableKeyword(urp != null ? "_METALLICSPECGLOSSMAP" : "_METALLICGLOSSMAP");
            material.SetFloat(urp != null ? "_Smoothness" : "_GlossMapScale", 1f);
        }
        else
        {
            material.SetFloat("_Metallic", 0f);
            material.SetFloat(urp != null ? "_Smoothness" : "_Glossiness", smoothness);
        }
        if (doubleSided && urp != null) material.SetFloat("_Cull", 0f);
        return material;
    }

    static AnimationCurve Smooth(Keyframe[] keys)
    {
        var curve = new AnimationCurve(keys);
        for (int i = 0; i < keys.Length; i++) curve.SmoothTangents(i, 0f);
        return curve;
    }

    static int[] Triangles(byte[] raw, Section section)
    {
        if (section == null) return new int[0];
        var triangles = new int[section.count];
        for (int i = 0; i + 2 < triangles.Length; i += 3)
        {
            triangles[i] = (int)BitConverter.ToUInt32(raw, section.offset + i * 4);
            triangles[i + 1] = (int)BitConverter.ToUInt32(raw, section.offset + (i + 2) * 4);
            triangles[i + 2] = (int)BitConverter.ToUInt32(raw, section.offset + (i + 1) * 4);
        }
        return triangles;
    }

    static float F(byte[] bytes, int offset) => BitConverter.ToSingle(bytes, offset);
}
