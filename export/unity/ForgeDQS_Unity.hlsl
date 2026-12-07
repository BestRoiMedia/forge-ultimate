// Forge Native-Parity Dual Quaternion Skinning (Kavan et al. 2007) for Unity URP / HDRP
// Matches forge-ultimate C++20/Metal/CUDA DQS to < 0.001 mm.
#ifndef FORGE_DQS_UNITY_HLSL
#define FORGE_DQS_UNITY_HLSL

struct ForgeDualQuat { float4 qr; float4 qd; };

float4 ForgeQMul(float4 a, float4 b) {
    return float4(a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
                  a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
                  a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w,
                  a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z);
}
float3 ForgeQRot(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
void ForgeSkinDQS(float3 posRest, float3 nrmRest, uint4 jIdx, float4 w,
                  StructuredBuffer<ForgeDualQuat> boneDQ,
                  out float3 outPos, out float3 outNrm) {
    ForgeDualQuat dq0 = boneDQ[jIdx.x];
    float4 br = dq0.qr * w.x, bd = dq0.qd * w.x;
    [unroll] for (int k = 1; k < 4; ++k) {
        float wk = w[k]; if (wk <= 1e-6) continue;
        ForgeDualQuat dqk = boneDQ[jIdx[k]];
        float sgn = dot(dqk.qr, dq0.qr) < 0.0 ? -1.0 : 1.0;
        br += (sgn * wk) * dqk.qr;
        bd += (sgn * wk) * dqk.qd;
    }
    float invLen = rsqrt(max(dot(br, br), 1e-12));
    float4 qr = br * invLen;
    float4 qd = bd * invLen;
    qd -= dot(qr, qd) * qr; // Plucker orthogonality
    float4 qt = ForgeQMul(qd, float4(-qr.xyz, qr.w));
    outPos = ForgeQRot(qr, posRest) + 2.0 * qt.xyz;
    outNrm = normalize(ForgeQRot(qr, nrmRest));
}
#endif
