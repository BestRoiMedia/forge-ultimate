using System.IO;
using UnityEditor;
using UnityEngine;

// A check that a character package arrives intact: imports it, poses a copy in the middle of
// every clip, compares each joint's position with the one Forge recorded, and saves a picture.
//   Unity -batchmode -projectPath P -executeMethod ForgeCharacterDemo.Run -quit
// with FORGE_CHARACTER_MANIFEST (asset path of the .character.json) and FORGE_CHARACTER_OUT (a folder).
public static class ForgeCharacterDemo
{
    public static void Run()
    {
        string manifestPath = System.Environment.GetEnvironmentVariable("FORGE_CHARACTER_MANIFEST");
        string outDir = System.Environment.GetEnvironmentVariable("FORGE_CHARACTER_OUT");
        AssetDatabase.Refresh();
        var result = ForgeCharacterImporter.Import(manifestPath);
        var m = result.manifest;
        float worst = 0f; string worstWhere = "";
        for (int c = 0; c < m.verify.Length; c++)
        {
            var check = m.verify[c];
            int clipIndex = System.Array.FindIndex(m.clips, x => x.name == check.clip);
            var instance = (GameObject)PrefabUtility.InstantiatePrefab(result.prefab);
            instance.name = "check " + check.clip;
            instance.transform.position = Vector3.zero;
            result.clips[clipIndex].SampleAnimation(instance, check.time_s);
            var rigConstraints = instance.GetComponent<ForgeRigConstraints>();
            if (rigConstraints != null) rigConstraints.EvaluateNow();
            for (int j = 0; j < m.joints.Length; j++)
            {
                var joint = instance.transform.Find(result.jointPaths[j]);
                var expected = new Vector3(-check.joint_positions_xyz[j * 3], check.joint_positions_xyz[j * 3 + 1], check.joint_positions_xyz[j * 3 + 2]);
                float error = Vector3.Distance(joint.position, expected);
                if (error > worst) { worst = error; worstWhere = check.clip + " / " + m.joints[j].name; }
            }
            // Line the copies up for the picture, keeping whatever travel the clip has out of it.
            var hips = instance.transform.Find(result.jointPaths[System.Array.FindIndex(m.joints, x => x.name == m.root_joint)]);
            instance.transform.position = new Vector3((c - (m.verify.Length - 1) / 2f) * 1.9f - hips.position.x, 0, -hips.position.z);
        }
        var light = new GameObject("sun").AddComponent<Light>();
        light.type = LightType.Directional; light.intensity = 1.3f;
        light.transform.rotation = Quaternion.Euler(40, 150, 0);
        RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.6f);
        var ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
        ground.transform.localScale = new Vector3(4, 1, 4);
        ground.GetComponent<Renderer>().sharedMaterial = new Material(Shader.Find("Unlit/Color")) { color = new Color(0.36f, 0.38f, 0.36f) };
        var camera = new GameObject("camera").AddComponent<Camera>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.62f, 0.7f, 0.78f);
        camera.fieldOfView = 34;
        Shot(camera, new Vector3(0, 1.5f, 8.6f), new Vector3(0, 0.95f, 0), outDir + "/character.png");
        Shot(camera, new Vector3(1.6f, 1.5f, 2.6f), new Vector3(0, 1.15f, 0), outDir + "/character_close.png");
        var prefabSolver = result.prefab.GetComponent<ForgeRigConstraints>();
        int importedConstraints = prefabSolver != null && prefabSolver.constraints != null ? prefabSolver.constraints.Length : 0;
        File.WriteAllText(outDir + "/check.json", "{\"worst_joint_error_m\": " + worst.ToString("R", System.Globalization.CultureInfo.InvariantCulture) +
                                                  ", \"where\": \"" + worstWhere + "\", \"clips\": " + m.clips.Length + ", \"joints\": " + m.joints.Length +
                                                  ", \"constraints_imported\": " + importedConstraints + "}");
        Debug.Log("FORGE_CHARACTER_DEMO worst joint error " + worst + " m at " + worstWhere);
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
