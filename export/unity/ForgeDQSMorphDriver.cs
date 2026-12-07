// Drop-in Unity C# runtime driver for Forge baked DQS-matching PSD corrective BlendShapes.
using UnityEngine;
public class ForgeDQSMorphDriver : MonoBehaviour {
    public SkinnedMeshRenderer smr;
    public Animator animator;
    void LateUpdate() {
        if (!smr || !animator || !smr.sharedMesh) return;
        Drive(HumanBodyBones.LeftLowerArm,  "psd_elbow_l_90", 90f);
        Drive(HumanBodyBones.RightLowerArm, "psd_elbow_r_90", 90f);
        Drive(HumanBodyBones.LeftLowerLeg,  "psd_knee_l_90",  90f);
        Drive(HumanBodyBones.RightLowerLeg, "psd_knee_r_90",  90f);
        Drive(HumanBodyBones.LeftUpperLeg,  "psd_hip_l_flex", 72f);
        Drive(HumanBodyBones.RightUpperLeg, "psd_hip_r_flex", 72f);
    }
    void Drive(HumanBodyBones bone, string shape, float refDeg) {
        int idx = smr.sharedMesh.GetBlendShapeIndex(shape);
        Transform t = animator.GetBoneTransform(bone);
        if (idx < 0 || !t) return;
        float ang = Quaternion.Angle(Quaternion.identity, t.localRotation);
        smr.SetBlendShapeWeight(idx, Mathf.Clamp(ang / refDeg, 0f, 1.15f) * 100f);
    }
}
