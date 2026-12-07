using System;
using UnityEngine;

// Runtime rig constraint evaluator attached by ForgeCharacterImporter when a Forge
// character package carries declarative Phase 3 rig constraints (twist-share helper bones,
// look-at damped_track, stretch_to muscles, copy/limit transforms, child_of, and DLS IK).
[ExecuteAlways]
public class ForgeRigConstraints : MonoBehaviour
{
    [Serializable]
    public class ConstraintRule
    {
        public string type;          // copy_rotation, copy_location, limit_rotation, damped_track, stretch_to, ik, child_of, transform_remap
        public Transform bone;
        public Transform target;
        public Transform poleTarget;
        public Vector3 targetPos;    // already converted to Unity left-handed (-x, y, z)
        public Vector3 polePos;
        public bool hasTargetPos;
        public bool hasPolePos;
        public string axes = "xyz";
        public string trackAxis = "+Y";
        public Vector3 minDeg = new Vector3(-180f, -180f, -180f);
        public Vector3 maxDeg = new Vector3(180f, 180f, 180f);
        public float influence = 1f;
        public float scale = 0.5f;
        public float restLength = 0f;
        public bool volumePreserve = true;
        public int chainLength = 2;
        public int iterations = 16;
        public float damping = 0.08f;
    }

    public ConstraintRule[] constraints = new ConstraintRule[0];

    void LateUpdate()
    {
        EvaluateNow();
    }

    public void EvaluateNow()
    {
        if (constraints == null) return;
        for (int i = 0; i < constraints.Length; i++)
        {
            var c = constraints[i];
            if (c == null || c.bone == null || c.influence <= 0f) continue;
            float w = Mathf.Clamp01(c.influence);

            if (c.type == "copy_rotation" && c.target != null)
            {
                Vector3 srcE = NormalizeSignedEuler(c.target.localEulerAngles);
                Vector3 dstE = NormalizeSignedEuler(c.bone.localEulerAngles);
                float sc = c.scale != 0f ? c.scale : 1f;
                if (c.axes.IndexOf('x') >= 0) dstE.x = Mathf.LerpAngle(dstE.x, srcE.x * sc, w);
                if (c.axes.IndexOf('y') >= 0) dstE.y = Mathf.LerpAngle(dstE.y, srcE.y * sc, w);
                if (c.axes.IndexOf('z') >= 0) dstE.z = Mathf.LerpAngle(dstE.z, srcE.z * sc, w);
                c.bone.localRotation = Quaternion.Euler(dstE);
            }
            else if (c.type == "copy_location")
            {
                Vector3 tgt = c.target != null ? c.target.position : (c.hasTargetPos ? transform.TransformPoint(c.targetPos) : c.bone.position);
                Vector3 p = c.bone.position;
                if (c.axes.IndexOf('x') >= 0) p.x = Mathf.Lerp(p.x, tgt.x, w);
                if (c.axes.IndexOf('y') >= 0) p.y = Mathf.Lerp(p.y, tgt.y, w);
                if (c.axes.IndexOf('z') >= 0) p.z = Mathf.Lerp(p.z, tgt.z, w);
                c.bone.position = p;
            }
            else if (c.type == "limit_rotation")
            {
                Vector3 e = NormalizeSignedEuler(c.bone.localEulerAngles);
                Vector3 clamped = new Vector3(
                    Mathf.Clamp(e.x, c.minDeg.x, c.maxDeg.x),
                    Mathf.Clamp(e.y, c.minDeg.y, c.maxDeg.y),
                    Mathf.Clamp(e.z, c.minDeg.z, c.maxDeg.z));
                c.bone.localRotation = Quaternion.Slerp(c.bone.localRotation, Quaternion.Euler(clamped), w);
            }
            else if (c.type == "damped_track")
            {
                Vector3 tgt = c.target != null ? c.target.position : (c.hasTargetPos ? transform.TransformPoint(c.targetPos) : c.bone.position + Vector3.forward);
                Vector3 toTarget = tgt - c.bone.position;
                if (toTarget.sqrMagnitude > 1e-8f)
                {
                    Vector3 axisWorld = TrackAxisWorld(c.bone, c.trackAxis);
                    Quaternion swing = Quaternion.FromToRotation(axisWorld, toTarget.normalized);
                    c.bone.rotation = Quaternion.Slerp(c.bone.rotation, swing * c.bone.rotation, w);
                }
            }
            else if (c.type == "stretch_to")
            {
                Vector3 tgt = c.target != null ? c.target.position : (c.hasTargetPos ? transform.TransformPoint(c.targetPos) : c.bone.position);
                Vector3 diff = tgt - c.bone.position;
                float dist = diff.magnitude;
                float rest = c.restLength > 1e-5f ? c.restLength : Mathf.Max(1e-4f, dist);
                if (dist > 1e-6f)
                {
                    Quaternion swing = Quaternion.FromToRotation(c.bone.up, diff / dist);
                    c.bone.rotation = Quaternion.Slerp(c.bone.rotation, swing * c.bone.rotation, w);
                    float sy = Mathf.Lerp(1f, dist / rest, w);
                    float sxz = c.volumePreserve ? (1f / Mathf.Sqrt(Mathf.Max(0.1f, sy))) : 1f;
                    c.bone.localScale = new Vector3(sxz, sy, sxz);
                }
            }
            else if (c.type == "child_of" && c.target != null)
            {
                c.bone.position = Vector3.Lerp(c.bone.position, c.target.position, w);
                c.bone.rotation = Quaternion.Slerp(c.bone.rotation, c.target.rotation, w);
            }
            else if (c.type == "transform_remap" && c.target != null)
            {
                Vector3 srcE = NormalizeSignedEuler(c.target.localEulerAngles);
                Vector3 dstE = NormalizeSignedEuler(c.bone.localEulerAngles);
                dstE.y += srcE.y * c.scale * w;
                c.bone.localRotation = Quaternion.Euler(dstE);
            }
            else if (c.type == "ik")
            {
                SolveDlsIK(c, w);
            }
        }
    }

    void SolveDlsIK(ConstraintRule c, float w)
    {
        Vector3 goal = c.target != null ? c.target.position : (c.hasTargetPos ? transform.TransformPoint(c.targetPos) : c.bone.position);
        int len = Mathf.Clamp(c.chainLength, 1, 8);
        var chain = new Transform[len + 1];
        chain[len] = c.bone; // effector tip joint
        for (int k = len - 1; k >= 0; k--)
        {
            chain[k] = chain[k + 1] != null && chain[k + 1].parent != null ? chain[k + 1].parent : chain[k + 1];
        }
        var startRots = new Quaternion[len];
        for (int k = 0; k < len; k++) startRots[k] = chain[k].rotation;

        int iters = Mathf.Max(4, c.iterations);
        for (int it = 0; it < iters; it++)
        {
            Vector3 eff = chain[len].position;
            if ((goal - eff).sqrMagnitude < 1e-8f) break;
            for (int k = len - 1; k >= 0; k--)
            {
                Transform j = chain[k];
                Vector3 rEff = chain[len].position - j.position;
                Vector3 rGoal = goal - j.position;
                if (rEff.sqrMagnitude < 1e-8f || rGoal.sqrMagnitude < 1e-8f) continue;
                Quaternion delta = Quaternion.FromToRotation(rEff.normalized, rGoal.normalized);
                float damp = 1f / (1f + c.damping * 4f);
                j.rotation = Quaternion.Slerp(Quaternion.identity, delta, damp) * j.rotation;
            }
        }
        if (w < 0.999f)
        {
            for (int k = 0; k < len; k++) chain[k].rotation = Quaternion.Slerp(startRots[k], chain[k].rotation, w);
        }
    }

    static Vector3 TrackAxisWorld(Transform t, string axis)
    {
        // Forge right-handed +X mirrors to Unity left-handed -X (-t.right)
        if (axis == "+X") return -t.right;
        if (axis == "-X") return t.right;
        if (axis == "-Y") return -t.up;
        if (axis == "+Z") return t.forward;
        if (axis == "-Z") return -t.forward;
        return t.up;
    }

    static Vector3 NormalizeSignedEuler(Vector3 e)
    {
        return new Vector3(
            e.x > 180f ? e.x - 360f : e.x,
            e.y > 180f ? e.y - 360f : e.y,
            e.z > 180f ? e.z - 360f : e.z);
    }
}
