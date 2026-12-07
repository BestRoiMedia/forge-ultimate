using System.IO;
using UnityEditor;
using UnityEngine;

// A check that an environment package arrives: imports it, renders from the package's saved
// camera, and saves the picture for comparison with Forge's own.
//   Unity -batchmode -projectPath P -executeMethod ForgeEnvironmentDemo.Run -quit
// with FORGE_ENVIRONMENT_MANIFEST (asset path), FORGE_ENVIRONMENT_OUT (a folder) and
// optionally FORGE_ENVIRONMENT_SIZE as WIDTHxHEIGHT.
public static class ForgeEnvironmentDemo
{
    public static void Run()
    {
        string manifest = System.Environment.GetEnvironmentVariable("FORGE_ENVIRONMENT_MANIFEST");
        string outDir = System.Environment.GetEnvironmentVariable("FORGE_ENVIRONMENT_OUT");
        string size = System.Environment.GetEnvironmentVariable("FORGE_ENVIRONMENT_SIZE") ?? "1600x900";
        int width = int.Parse(size.Split('x')[0]), height = int.Parse(size.Split('x')[1]);
        AssetDatabase.Refresh();
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var result = ForgeEnvironmentImporter.Import(manifest, false);
        double importSeconds = watch.Elapsed.TotalSeconds;
        Directory.CreateDirectory(outDir);
        Shot(result, width, height, outDir + "/unity.png");
        // A second view from above and behind, to show the placements across the whole site.
        result.camera.transform.position += new Vector3(6, 16, -22);
        result.camera.transform.LookAt(new Vector3(4, 2, 12));
        Shot(result, width, height, outDir + "/unity_overview.png");
        File.WriteAllText(outDir + "/check.json", "{\"meshes\": " + result.meshes + ", \"trees\": " + result.trees + ", \"grass_clumps\": " + result.clumps +
                                                  ", \"fields\": " + result.fields.Count + ", \"import_seconds\": " + importSeconds.ToString("F1", System.Globalization.CultureInfo.InvariantCulture) + "}");
        Debug.Log("FORGE_ENVIRONMENT_DEMO_OK");
    }

    static void Shot(ForgeEnvironmentImporter.Result result, int width, int height, string path)
    {
        var camera = result.camera;
        foreach (var field in result.fields) field.Draw(camera);
        var target = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB) { antiAliasing = 4 };
        camera.targetTexture = target;
        camera.Render();
        RenderTexture.active = target;
        var image = new Texture2D(width, height, TextureFormat.RGB24, false);
        image.ReadPixels(new Rect(0, 0, width, height), 0, 0);
        image.Apply();
        File.WriteAllBytes(path, image.EncodeToPNG());
        camera.targetTexture = null;
        RenderTexture.active = null;
    }
}
