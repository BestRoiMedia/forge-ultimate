using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

// Builds a Forge environment package (NAME.environment.json with NAME.glb, NAME.instances.bin
// and NAME.height.f32 beside it, anywhere under Assets) into a scene object: fixed pieces,
// trees with lower-detail versions, grass fields, and a sun, sky light, fog and camera set
// from the package's look sheet. Reads the package's own glTF; no glTF package is needed.
public static class ForgeEnvironmentImporter
{
    [Serializable] public class Attr { public int POSITION = -1, NORMAL = -1, COLOR_0 = -1, TEXCOORD_0 = -1; }
    [Serializable] public class Prim { public Attr attributes; public int indices = -1, material = -1; }
    [Serializable] public class MeshJ { public string name; public Prim[] primitives; }
    [Serializable] public class Accessor { public int bufferView, byteOffset, componentType, count; public string type; }
    [Serializable] public class View { public int buffer, byteOffset, byteLength, byteStride; }
    [Serializable] public class TexRef { public int index = -1; }
    [Serializable] public class Pbr { public TexRef baseColorTexture; }
    [Serializable] public class MatJ { public string name; public Pbr pbrMetallicRoughness; }
    [Serializable] public class TexJ { public int source; }
    [Serializable] public class ImgJ { public int bufferView; }
    [Serializable] public class InstAttr { public int TRANSLATION = -1, SCALE = -1; }
    [Serializable] public class Inst { public InstAttr attributes; }
    [Serializable] public class Ext { public Inst EXT_mesh_gpu_instancing; }
    [Serializable] public class NodeJ { public string name; public int mesh = -1; public int[] children; public float[] translation, rotation, scale; public Ext extensions; }
    [Serializable] public class SceneJ { public int[] nodes; }
    [Serializable] public class Gltf { public NodeJ[] nodes; public MeshJ[] meshes; public Accessor[] accessors; public View[] bufferViews; public MatJ[] materials; public TexJ[] textures; public ImgJ[] images; public SceneJ[] scenes; }

    [Serializable] public class Sun { public float[] direction_to_sun; public float sunlight, sky_fill, bounce, cloud_cover; }
    [Serializable] public class FogJ { public float visibility_m, density_per_m; }
    [Serializable] public class WindJ { public float[] direction_xz; public float strength; }
    [Serializable] public class Look { public Sun sun; public FogJ fog; public WindJ wind; }
    [Serializable] public class Cam { public string name; public float[] eye, target; public float vertical_fov_deg; }
    [Serializable] public class ModelJ { public string mesh; public string[] lower_detail; public float height_m; public int count; }
    [Serializable] public class Planted { public string part, kind; public ModelJ[] models; }
    [Serializable] public class Files { public string model, placements, height_map; }
    [Serializable] public class Manifest { public string name; public Files files; public Look look; public Cam[] cameras; public Planted[] planted; }

    public class Result { public GameObject root; public Manifest manifest; public Camera camera; public Light sun; public List<ForgeInstancedField> fields = new List<ForgeInstancedField>(); public int trees, clumps, meshes; }

    [MenuItem("Forge/Import Environment Package...")]
    static void Pick()
    {
        string path = EditorUtility.OpenFilePanel("Forge environment package", Application.dataPath, "json");
        if (string.IsNullOrEmpty(path)) return;
        if (!path.StartsWith(Application.dataPath)) { Debug.LogError("Copy the package folder into Assets first."); return; }
        Selection.activeObject = Import("Assets" + path.Substring(Application.dataPath.Length), true).root;
    }

    // saveAssets writes meshes, textures and materials into NAME_assets/ so the result survives as a prefab.
    public static Result Import(string manifestAssetPath, bool saveAssets)
    {
        string folder = Path.GetDirectoryName(manifestAssetPath).Replace('\\', '/');
        var m = JsonUtility.FromJson<Manifest>(File.ReadAllText(manifestAssetPath));
        if (m == null || m.files == null || string.IsNullOrEmpty(m.files.model)) throw new Exception("Not a Forge environment package: " + manifestAssetPath);
        byte[] glb = File.ReadAllBytes(folder + "/" + m.files.model);
        int jsonLength = BitConverter.ToInt32(glb, 12);
        var g = JsonUtility.FromJson<Gltf>(System.Text.Encoding.UTF8.GetString(glb, 20, jsonLength));
        int bin = 20 + jsonLength + 8;
        byte[] placements = File.Exists(folder + "/" + m.files.placements) ? File.ReadAllBytes(folder + "/" + m.files.placements) : new byte[0];
        string assetFolder = folder + "/" + m.name + "_assets";
        if (saveAssets && !AssetDatabase.IsValidFolder(assetFolder)) AssetDatabase.CreateFolder(folder, m.name + "_assets");
        bool linear = PlayerSettings.colorSpace == ColorSpace.Linear;

        // Materials: vertex colour, times the package's texture where it has one.
        var shader = Shader.Find("Forge/Environment");
        if (shader == null) throw new Exception("Add ForgeEnvironment.shader to the project first.");
        var materials = new Material[g.materials.Length];
        for (int i = 0; i < materials.Length; i++)
        {
            var material = new Material(shader) { name = m.name + " " + g.materials[i].name, enableInstancing = true };
            var pbr = g.materials[i].pbrMetallicRoughness;
            if (pbr != null && pbr.baseColorTexture != null && pbr.baseColorTexture.index >= 0 && g.textures != null && g.textures.Length > 0)
            {
                var view = g.bufferViews[g.images[g.textures[pbr.baseColorTexture.index].source].bufferView];
                var bytes = new byte[view.byteLength];
                Buffer.BlockCopy(glb, bin + view.byteOffset, bytes, 0, view.byteLength);
                var texture = new Texture2D(2, 2, TextureFormat.RGBA32, true, false) { name = material.name };
                texture.LoadImage(bytes);
                texture.wrapMode = TextureWrapMode.Mirror; // the package's materials repeat mirrored
                texture.anisoLevel = 8;
                if (saveAssets) AssetDatabase.CreateAsset(texture, assetFolder + "/" + g.materials[i].name + ".texture.asset");
                material.SetTexture("_MainTex", texture);
                material.SetFloat("_UseTex", 1f);
            }
            if (g.materials[i].name == "grass") material.SetFloat("_RootShade", 0.6f);
            if (g.materials[i].name == "grass" && m.look != null && m.look.wind != null && m.look.wind.strength > 0)
                material.SetVector("_Wind", new Vector4(m.look.wind.direction_xz[0], m.look.wind.direction_xz[1], m.look.wind.strength, 0));
            if (saveAssets) AssetDatabase.CreateAsset(material, assetFolder + "/" + g.materials[i].name + ".mat");
            materials[i] = material;
        }

        var meshes = new Mesh[g.meshes.Length];
        var meshMaterials = new Material[g.meshes.Length][];
        Func<int, int, float> read = (accessor, element) => 0f;
        for (int i = 0; i < meshes.Length; i++)
        {
            var source = g.meshes[i];
            var positions = new List<Vector3>(); var normals = new List<Vector3>(); var colours = new List<Color>(); var uvs = new List<Vector2>();
            var submeshes = new List<int[]>(); var used = new List<Material>();
            foreach (var prim in source.primitives)
            {
                int first = positions.Count;
                var p = g.accessors[prim.attributes.POSITION];
                var pv = g.bufferViews[p.bufferView];
                int stride = pv.byteStride > 0 ? pv.byteStride : 12;
                int at = bin + pv.byteOffset + p.byteOffset;
                bool hasUV = prim.attributes.TEXCOORD_0 > 0 && g.accessors[prim.attributes.TEXCOORD_0].type == "VEC2";
                // Position, normal, colour and texture coordinate are interleaved in one vertex record.
                for (int v = 0; v < p.count; v++)
                {
                    int o = at + v * stride;
                    positions.Add(new Vector3(BitConverter.ToSingle(glb, o), BitConverter.ToSingle(glb, o + 4), BitConverter.ToSingle(glb, o + 8)));
                    normals.Add(new Vector3(BitConverter.ToSingle(glb, o + 12), BitConverter.ToSingle(glb, o + 16), BitConverter.ToSingle(glb, o + 20)));
                    var c = new Color(BitConverter.ToSingle(glb, o + 24), BitConverter.ToSingle(glb, o + 28), BitConverter.ToSingle(glb, o + 32), 1f);
                    colours.Add(linear ? c : c.gamma);
                    uvs.Add(hasUV ? new Vector2(BitConverter.ToSingle(glb, o + 36), 1f - BitConverter.ToSingle(glb, o + 40)) : Vector2.zero);
                }
                var ia = g.accessors[prim.indices];
                int ib = bin + g.bufferViews[ia.bufferView].byteOffset + ia.byteOffset;
                var triangles = new int[ia.count];
                for (int t = 0; t + 2 < ia.count; t += 3)
                {
                    triangles[t] = first + (int)BitConverter.ToUInt32(glb, ib + t * 4);
                    triangles[t + 1] = first + (int)BitConverter.ToUInt32(glb, ib + (t + 1) * 4);
                    triangles[t + 2] = first + (int)BitConverter.ToUInt32(glb, ib + (t + 2) * 4);
                }
                submeshes.Add(triangles);
                used.Add(materials[prim.material]);
            }
            var mesh = new Mesh { name = source.name, indexFormat = positions.Count > 65535 ? UnityEngine.Rendering.IndexFormat.UInt32 : UnityEngine.Rendering.IndexFormat.UInt16 };
            mesh.SetVertices(positions); mesh.SetNormals(normals); mesh.SetColors(colours); mesh.SetUVs(0, uvs);
            mesh.subMeshCount = submeshes.Count;
            for (int s = 0; s < submeshes.Count; s++) mesh.SetTriangles(submeshes[s], s);
            mesh.RecalculateBounds();
            if (saveAssets) AssetDatabase.CreateAsset(mesh, assetFolder + "/" + source.name.Replace('#', '_') + ".mesh.asset");
            meshes[i] = mesh; meshMaterials[i] = used.ToArray();
        }
        var meshByName = new Dictionary<string, int>();
        for (int i = 0; i < g.meshes.Length; i++) meshByName[g.meshes[i].name] = i;
        var lowerDetail = new Dictionary<string, string[]>();
        if (m.planted != null)
            foreach (var group in m.planted)
                foreach (var model in group.models)
                    lowerDetail[model.mesh] = model.lower_detail ?? new string[0];

        var result = new Result { manifest = m, meshes = meshes.Length };
        var root = new GameObject(m.name);
        result.root = root;
        Func<Transform, string, int, GameObject> part = (parent, name, mesh) =>
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.AddComponent<MeshFilter>().sharedMesh = meshes[mesh];
            go.AddComponent<MeshRenderer>().sharedMaterials = meshMaterials[mesh];
            return go;
        };
        // The file's single root node only flips Z for right-handed readers. Forge's land frame is
        // already Unity's, so step past it and use the data as stored.
        int[] top = g.scenes[0].nodes;
        if (top.Length == 1 && g.nodes[top[0]].name == "site") top = g.nodes[top[0]].children;
        foreach (int n in top)
        {
            var node = g.nodes[n];
            bool isGroup = node.children != null && node.children.Length > 0;
            if (!isGroup)
            {
                if (node.mesh >= 0 && node.mesh < meshes.Length) part(root.transform, node.name, node.mesh).isStatic = true;
                continue;
            }
            var groupObject = new GameObject(node.name);
            groupObject.transform.SetParent(root.transform, false);
            foreach (int c in node.children)
            {
                var child = g.nodes[c];
                string model = g.meshes[child.mesh].name;
                var instancing = child.extensions != null && child.extensions.EXT_mesh_gpu_instancing != null ? child.extensions.EXT_mesh_gpu_instancing.attributes : null;
                if (instancing != null && instancing.TRANSLATION >= 0 && (child.translation == null || child.translation.Length == 0))
                {
                    // A grass field: every placement is three floats of position and three of scale.
                    var t = g.accessors[instancing.TRANSLATION]; var s = g.accessors[instancing.SCALE];
                    var field = new GameObject(child.name).AddComponent<ForgeInstancedField>();
                    field.transform.SetParent(groupObject.transform, false);
                    field.mesh = meshes[child.mesh]; field.material = meshMaterials[child.mesh][0];
                    field.positions = new Vector3[t.count]; field.scales = new float[t.count];
                    for (int i = 0; i < t.count; i++)
                    {
                        field.positions[i] = new Vector3(BitConverter.ToSingle(placements, t.byteOffset + i * 12), BitConverter.ToSingle(placements, t.byteOffset + i * 12 + 4), BitConverter.ToSingle(placements, t.byteOffset + i * 12 + 8));
                        field.scales[i] = BitConverter.ToSingle(placements, s.byteOffset + i * 12);
                    }
                    result.fields.Add(field); result.clumps += t.count;
                    continue;
                }
                // A tree: full detail close up, the package's lower-detail meshes further away.
                var tree = part(groupObject.transform, child.name, child.mesh);
                tree.transform.localPosition = new Vector3(child.translation[0], child.translation[1], child.translation[2]);
                tree.transform.localRotation = new Quaternion(child.rotation[0], child.rotation[1], child.rotation[2], child.rotation[3]);
                tree.transform.localScale = new Vector3(child.scale[0], child.scale[1], child.scale[2]);
                tree.isStatic = true;
                string[] lower;
                if (lowerDetail.TryGetValue(model, out lower) && lower.Length > 0)
                {
                    var levels = new List<LOD> { new LOD(0.35f, new Renderer[] { tree.GetComponent<Renderer>() }) };
                    for (int l = 0; l < lower.Length; l++)
                    {
                        var far = part(tree.transform, lower[l], meshByName[lower[l]]);
                        levels.Add(new LOD(l + 1 < lower.Length ? 0.12f : 0.01f, new Renderer[] { far.GetComponent<Renderer>() }));
                    }
                    var lodGroup = tree.AddComponent<LODGroup>();
                    lodGroup.SetLODs(levels.ToArray());
                    lodGroup.RecalculateBounds();
                }
                result.trees++;
            }
        }

        // The look sheet: a sun, sky light and fog that resemble Forge's, and its saved camera.
        if (m.look != null && m.look.sun != null)
        {
            var d = m.look.sun.direction_to_sun;
            var toSun = new Vector3(d[0], d[1], d[2]).normalized;
            var sun = new GameObject("sun").AddComponent<Light>();
            sun.transform.SetParent(root.transform, false);
            sun.type = LightType.Directional;
            sun.transform.rotation = Quaternion.LookRotation(-toSun);
            sun.color = new Color(1f, 0.93f, 0.82f);
            sun.intensity = 1.25f * m.look.sun.sunlight;
            sun.shadows = LightShadows.Soft;
            sun.shadowStrength = 0.75f;
            result.sun = sun;
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Trilight;
            float fill = 0.13f * m.look.sun.sky_fill;
            RenderSettings.ambientSkyColor = new Color(0.62f, 0.72f, 0.86f) * fill;
            RenderSettings.ambientEquatorColor = new Color(0.60f, 0.62f, 0.60f) * fill * 0.8f;
            RenderSettings.ambientGroundColor = new Color(0.42f, 0.36f, 0.26f) * fill * 0.6f * (m.look.sun.bounce / 3f);
            QualitySettings.shadowDistance = 140f;
        }
        var sky = new Color(0.70f, 0.78f, 0.86f);
        if (m.look != null && m.look.fog != null && m.look.fog.density_per_m > 0)
        {
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.Exponential;
            RenderSettings.fogDensity = m.look.fog.density_per_m;
            RenderSettings.fogColor = sky;
        }
        if (m.cameras != null && m.cameras.Length > 0)
        {
            var c = m.cameras[0];
            var camera = new GameObject("camera " + c.name).AddComponent<Camera>();
            camera.transform.SetParent(root.transform, false);
            camera.transform.position = new Vector3(c.eye[0], c.eye[1], c.eye[2]);
            camera.transform.LookAt(new Vector3(c.target[0], c.target[1], c.target[2]));
            camera.fieldOfView = c.vertical_fov_deg;
            camera.nearClipPlane = 0.1f; camera.farClipPlane = 600f;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = sky;
            result.camera = camera;
        }
        if (saveAssets)
        {
            AssetDatabase.SaveAssets();
            PrefabUtility.SaveAsPrefabAssetAndConnect(root, folder + "/" + m.name + ".prefab", InteractionMode.AutomatedAction);
        }
        Debug.Log($"Forge environment '{m.name}': {result.meshes} meshes, {result.trees} trees, {result.clumps} grass clumps in {result.fields.Count} fields.");
        return result;
    }
}
