using System;
using System.IO;
using UnityEditor;
using UnityEngine;

// Turns a Forge crowd bake (NAME.crowd.json and the files beside it, anywhere under Assets)
// into a mesh, textures, a material and a ForgeCrowdUnit asset.
public static class ForgeCrowdImporter
{
    [Serializable] class Section { public int offset, count; }
    [Serializable] class Layout { public Section positions, normals, uv0, uv1, colors, indices; }
    [Serializable] class Tex { public int width, height, rows_per_frame; }
    [Serializable] class Files { public string mesh_raw, positions_float, normals_png, base_color; }
    [Serializable] class Box { public float[] min, max; }
    [Serializable] class ClipJson { public string name; public int start_frame, frames; public float seconds; public bool loop; public float[] travel_m_per_s; }
    [Serializable] class Manifest
    {
        public string name; public int vertices, triangles, total_frames; public float fps;
        public ClipJson[] clips; public Tex texture; public Box bounds; public Files files; public Layout mesh_raw_layout;
    }

    [MenuItem("Forge/Import Crowd Bake...")]
    static void Pick()
    {
        string path = EditorUtility.OpenFilePanel("Forge crowd bake", Application.dataPath, "json");
        if (string.IsNullOrEmpty(path)) return;
        if (!path.StartsWith(Application.dataPath)) { Debug.LogError("Copy the bake folder into Assets first."); return; }
        Selection.activeObject = Import("Assets" + path.Substring(Application.dataPath.Length));
    }

    public static ForgeCrowdUnit Import(string manifestAssetPath)
    {
        string folder = Path.GetDirectoryName(manifestAssetPath).Replace('\\', '/');
        var m = JsonUtility.FromJson<Manifest>(File.ReadAllText(manifestAssetPath));
        if (m == null || m.texture == null || m.vertices <= 0) throw new Exception("Not a Forge crowd bake: " + manifestAssetPath);
        byte[] raw = File.ReadAllBytes(folder + "/" + m.files.mesh_raw);
        int n = m.vertices;
        var layout = m.mesh_raw_layout;

        // Forge is right-handed with +Y up; Unity is left-handed. Mirror X and reverse each triangle.
        var positions = new Vector3[n]; var normals = new Vector3[n]; var uv0 = new Vector2[n]; var uv1 = new Vector2[n];
        for (int i = 0; i < n; i++)
        {
            positions[i] = new Vector3(-F(raw, layout.positions.offset + i * 12), F(raw, layout.positions.offset + i * 12 + 4), F(raw, layout.positions.offset + i * 12 + 8));
            normals[i] = new Vector3(-F(raw, layout.normals.offset + i * 12), F(raw, layout.normals.offset + i * 12 + 4), F(raw, layout.normals.offset + i * 12 + 8));
            uv0[i] = new Vector2(F(raw, layout.uv0.offset + i * 8), 1f - F(raw, layout.uv0.offset + i * 8 + 4)); // glTF has v = 0 at the top
            uv1[i] = new Vector2(F(raw, layout.uv1.offset + i * 8), F(raw, layout.uv1.offset + i * 8 + 4));     // rows as stored
        }
        var triangles = new int[layout.indices.count];
        for (int i = 0; i < triangles.Length; i += 3)
        {
            triangles[i] = (int)BitConverter.ToUInt32(raw, layout.indices.offset + i * 4);
            triangles[i + 1] = (int)BitConverter.ToUInt32(raw, layout.indices.offset + (i + 2) * 4);
            triangles[i + 2] = (int)BitConverter.ToUInt32(raw, layout.indices.offset + (i + 1) * 4);
        }
        var mesh = new Mesh { name = m.name };
        mesh.indexFormat = n > 65535 ? UnityEngine.Rendering.IndexFormat.UInt32 : UnityEngine.Rendering.IndexFormat.UInt16;
        mesh.vertices = positions; mesh.normals = normals; mesh.uv = uv0; mesh.uv2 = uv1;
        bool vertexColours = layout.colors != null && layout.colors.count == n;
        if (vertexColours)
        {
            var colours = new Color[n];
            for (int i = 0; i < n; i++)
            {
                var linear = new Color(F(raw, layout.colors.offset + i * 12), F(raw, layout.colors.offset + i * 12 + 4), F(raw, layout.colors.offset + i * 12 + 8), 1f);
                // The shader multiplies and outputs directly, so store what the project's colour space expects.
                colours[i] = PlayerSettings.colorSpace == ColorSpace.Linear ? linear : linear.gamma;
            }
            mesh.colors = colours;
        }
        mesh.triangles = triangles;
        // The shader moves every vertex, so the bounds must cover the whole bake.
        var lo = new Vector3(-m.bounds.max[0], m.bounds.min[1], m.bounds.min[2]);
        var hi = new Vector3(-m.bounds.min[0], m.bounds.max[1], m.bounds.max[2]);
        mesh.bounds = new Bounds((lo + hi) * 0.5f, hi - lo);

        // Positions: the raw float file, rows in stored order, X mirrored.
        byte[] floats = File.ReadAllBytes(folder + "/" + m.files.positions_float);
        var data = new float[floats.Length / 4];
        Buffer.BlockCopy(floats, 0, data, 0, floats.Length);
        for (int i = 0; i < data.Length; i += 4) data[i] = -data[i];
        var positionTexture = new Texture2D(m.texture.width, m.texture.height, TextureFormat.RGBAFloat, false, true)
        { name = m.name + " positions", filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        positionTexture.SetPixelData(data, 0);
        positionTexture.Apply(false, true);

        var normalTexture = new Texture2D(2, 2, TextureFormat.RGB24, false, true)
        { name = m.name + " normals", filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        normalTexture.LoadImage(File.ReadAllBytes(folder + "/" + m.files.normals_png), false);
        normalTexture.filterMode = FilterMode.Point;
        normalTexture.Apply(false, true);

        var shader = Shader.Find("Forge/Crowd");
        if (shader == null) throw new Exception("Add ForgeCrowd.shader to the project first.");
        var material = new Material(shader) { name = m.name, enableInstancing = true };
        material.SetTexture("_PosTex", positionTexture);
        material.SetTexture("_NormTex", normalTexture);
        material.SetFloat("_Rows", m.texture.rows_per_frame);
        material.SetFloat("_UseVertexColor", vertexColours && string.IsNullOrEmpty(m.files.base_color) ? 1f : 0f);
        if (!string.IsNullOrEmpty(m.files.base_color))
            material.SetTexture("_MainTex", AssetDatabase.LoadAssetAtPath<Texture2D>(folder + "/" + m.files.base_color));

        var unit = ScriptableObject.CreateInstance<ForgeCrowdUnit>();
        unit.name = m.name; unit.mesh = mesh; unit.material = material; unit.fps = m.fps;
        unit.clips = new ForgeCrowdUnit.Clip[m.clips.Length];
        for (int i = 0; i < m.clips.Length; i++)
        {
            var c = m.clips[i];
            unit.clips[i] = new ForgeCrowdUnit.Clip
            {
                name = c.name, startFrame = c.start_frame, frames = c.frames, loop = c.loop, seconds = c.seconds,
                travelPerSecond = new Vector3(-c.travel_m_per_s[0], c.travel_m_per_s[1], c.travel_m_per_s[2])
            };
        }
        string assetPath = folder + "/" + m.name + ".asset";
        AssetDatabase.DeleteAsset(assetPath);
        AssetDatabase.CreateAsset(unit, assetPath);
        AssetDatabase.AddObjectToAsset(mesh, unit);
        AssetDatabase.AddObjectToAsset(positionTexture, unit);
        AssetDatabase.AddObjectToAsset(normalTexture, unit);
        AssetDatabase.AddObjectToAsset(material, unit);
        AssetDatabase.SaveAssets();
        Debug.Log($"Forge crowd unit '{m.name}': {m.triangles} triangles, {m.clips.Length} clips, {m.total_frames} frames.");
        return unit;
    }

    static float F(byte[] bytes, int offset) => BitConverter.ToSingle(bytes, offset);
}
