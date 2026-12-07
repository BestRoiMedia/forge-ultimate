using UnityEngine;

// Draws many copies of one small model (a grass clump) without a GameObject for each.
// Made by Forge > Import Environment Package. Copies beyond `drawDistance` from the camera
// are skipped in whole blocks.
public class ForgeInstancedField : MonoBehaviour
{
    public Mesh mesh;
    public Material material;
    public float drawDistance = 90f;
    [HideInInspector] public Vector3[] positions;
    [HideInInspector] public float[] scales;

    const int Block = 1023;
    Matrix4x4[][] blocks;
    Bounds[] blockBounds;

    void Build()
    {
        if (positions == null || mesh == null) { blocks = new Matrix4x4[0][]; blockBounds = new Bounds[0]; return; }
        // Sort into ground cells so each block is a compact patch that can be skipped together.
        var order = new int[positions.Length];
        for (int i = 0; i < order.Length; i++) order[i] = i;
        System.Array.Sort(order, (a, b) =>
        {
            int ca = Mathf.FloorToInt(positions[a].x / 12f) * 4096 + Mathf.FloorToInt(positions[a].z / 12f);
            int cb = Mathf.FloorToInt(positions[b].x / 12f) * 4096 + Mathf.FloorToInt(positions[b].z / 12f);
            return ca.CompareTo(cb);
        });
        int count = (order.Length + Block - 1) / Block;
        blocks = new Matrix4x4[count][];
        blockBounds = new Bounds[count];
        var parent = transform.localToWorldMatrix;
        for (int b = 0; b < count; b++)
        {
            int n = Mathf.Min(Block, order.Length - b * Block);
            blocks[b] = new Matrix4x4[n];
            for (int i = 0; i < n; i++)
            {
                int k = order[b * Block + i];
                blocks[b][i] = parent * Matrix4x4.TRS(positions[k], Quaternion.identity, Vector3.one * scales[k]);
                var p = blocks[b][i].GetColumn(3);
                if (i == 0) blockBounds[b] = new Bounds(p, Vector3.one); else blockBounds[b].Encapsulate(p);
            }
        }
    }

    public void Draw(Camera camera)
    {
        if (blocks == null) Build();
        var parameters = new RenderParams(material) { shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off, receiveShadows = true, camera = camera };
        Vector3 eye = camera != null ? camera.transform.position : Vector3.zero;
        for (int b = 0; b < blocks.Length; b++)
        {
            if (camera != null && blockBounds[b].SqrDistance(eye) > drawDistance * drawDistance) continue;
            Graphics.RenderMeshInstanced(parameters, mesh, 0, blocks[b]);
        }
    }

    void LateUpdate() { Draw(null); }
    void OnValidate() { blocks = null; }
}
