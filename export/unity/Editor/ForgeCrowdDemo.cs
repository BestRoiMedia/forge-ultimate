using System.IO;
using UnityEditor;
using UnityEngine;

// A check that a bake plays in Unity: imports it, stands a field of copies in different
// clips and moments, and saves pictures. Run in batch mode:
//   Unity -batchmode -projectPath P -executeMethod ForgeCrowdDemo.Run -quit
// with FORGE_CROWD_MANIFEST (asset path of the .crowd.json) and FORGE_CROWD_OUT (a folder).
public static class ForgeCrowdDemo
{
    public static void Run()
    {
        string manifest = System.Environment.GetEnvironmentVariable("FORGE_CROWD_MANIFEST");
        string outDir = System.Environment.GetEnvironmentVariable("FORGE_CROWD_OUT");
        AssetDatabase.Refresh();
        var unit = ForgeCrowdImporter.Import(manifest);
        var random = new System.Random(7);
        var block = new MaterialPropertyBlock();
        int columns = 24, rows = 16;
        for (int z = 0; z < rows; z++)
            for (int x = 0; x < columns; x++)
            {
                var go = new GameObject("unit");
                go.transform.position = new Vector3((x - columns / 2f) * 1.6f + (float)random.NextDouble() * 0.5f, 0, z * 1.6f + (float)random.NextDouble() * 0.5f);
                go.transform.rotation = Quaternion.Euler(0, 180 + (float)random.NextDouble() * 40 - 20, 0);
                go.AddComponent<MeshFilter>().sharedMesh = unit.mesh;
                var renderer = go.AddComponent<MeshRenderer>();
                renderer.sharedMaterial = unit.material;
                unit.Apply(block, random.Next(unit.clips.Length), -(float)random.NextDouble() * 8f);
                renderer.SetPropertyBlock(block);
            }
        var ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
        ground.transform.localScale = new Vector3(20, 1, 20);
        ground.transform.position = new Vector3(0, 0, 10);
        var groundMaterial = new Material(Shader.Find("Unlit/Color")) { color = new Color(0.36f, 0.38f, 0.36f) };
        ground.GetComponent<Renderer>().sharedMaterial = groundMaterial;
        ForgeCrowdUnit.SetTime(0.4f);
        var cameraObject = new GameObject("camera");
        var camera = cameraObject.AddComponent<Camera>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.62f, 0.7f, 0.78f);
        camera.fieldOfView = 40;
        Shot(camera, new Vector3(0, 9, -16), new Vector3(0, 0.5f, 9), outDir + "/crowd.png");

        // One of each clip, close, at three moments, to judge the decoding itself.
        foreach (var go in Object.FindObjectsByType<MeshFilter>(FindObjectsSortMode.None))
            if (go.name == "unit") Object.DestroyImmediate(go.gameObject);
        for (int moment = 0; moment < 3; moment++)
            for (int c = 0; c < unit.clips.Length; c++)
            {
                var go = new GameObject("unit");
                go.transform.position = new Vector3((c - (unit.clips.Length - 1) / 2f) * 1.7f, 0, moment * 3.2f);
                go.transform.rotation = Quaternion.Euler(0, 150, 0);
                go.AddComponent<MeshFilter>().sharedMesh = unit.mesh;
                var renderer = go.AddComponent<MeshRenderer>();
                renderer.sharedMaterial = unit.material;
                unit.Apply(block, c, -unit.clips[c].seconds * (0.15f + 0.3f * moment) + 0.4f);
                renderer.SetPropertyBlock(block);
            }
        Shot(camera, new Vector3(0, 2.4f, -6.5f), new Vector3(0, 0.9f, 2.5f), outDir + "/clips.png");
        Debug.Log("FORGE_CROWD_DEMO_OK " + unit.mesh.vertexCount + " vertices, " + unit.clips.Length + " clips");
    }

    static void Shot(Camera camera, Vector3 from, Vector3 at, string path)
    {
        camera.transform.position = from;
        camera.transform.LookAt(at);
        var target = new RenderTexture(1600, 900, 24);
        camera.targetTexture = target;
        camera.Render();
        RenderTexture.active = target;
        var image = new Texture2D(1600, 900, TextureFormat.RGB24, false);
        image.ReadPixels(new Rect(0, 0, 1600, 900), 0, 0);
        image.Apply();
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        File.WriteAllBytes(path, image.EncodeToPNG());
        camera.targetTexture = null;
        RenderTexture.active = null;
    }
}
