using System;
using UnityEngine;

// One baked crowd character: its reduced mesh, its material and the clips in the bake.
// Made by Forge > Import Crowd Bake. To show a copy, give a MeshRenderer this mesh and
// material and call Apply with the clip you want.
public class ForgeCrowdUnit : ScriptableObject
{
    [Serializable]
    public struct Clip
    {
        public string name;
        public int startFrame, frames;
        public bool loop;
        public float seconds;
        public Vector3 travelPerSecond; // the clip plays on the spot; move the unit by this, in its own facing
    }

    public Mesh mesh;
    public Material material;
    public float fps = 15f;
    public Clip[] clips;

    static readonly int ClipId = Shader.PropertyToID("_Clip"), OffsetId = Shader.PropertyToID("_TimeOffset");

    public int Find(string clipName)
    {
        for (int i = 0; i < clips.Length; i++)
            if (clips[i].name == clipName) return i;
        return -1;
    }

    // startedAt is the crowd time when the clip began; pass a random value to spread a loop's phase.
    public void Apply(MaterialPropertyBlock block, int clip, float startedAt)
    {
        var c = clips[clip];
        block.SetVector(ClipId, new Vector4(c.startFrame, c.frames, fps, c.loop ? 1f : 0f));
        block.SetFloat(OffsetId, -startedAt);
    }

    // Call once per frame, for all crowds.
    public static void SetTime(float seconds) => Shader.SetGlobalFloat("_ForgeCrowdTime", seconds);
}
