#include <metal_stdlib>
using namespace metal;

struct GPUSegment {
    float4 a_rA;       // xyz = a, w = rA
    float4 b_rB;       // xyz = b, w = rB
    float4 e1_c2;      // xyz = e1, w = c2Cos
    float4 e2_c1;      // xyz = e2, w = c1Sin
    float4 meta;       // x = blendRadiusM, y = regionCode, z = materialCode, w = evidenceCode
};

struct GPUEye {
    float4 origin_Rg;     // xyz = orbital origin, w = globeRadius
    float4 rotQuat;       // xyzw = orbital world rotation quaternion
    float4 gaze_Rc_cz;    // x = gazeYaw, y = gazePitch, z = corneaR, w = corneaOffsetZ
    float4 iris_pup_lid;  // x = irisR, y = pupilR, z = lidThickness, w = blink
    float4 canthusIn_uY;  // xyz = innerCanthusDir, w = restUpperApexY
    float4 canthusOut_lY; // xyz = outerCanthusDir, w = restLowerApexY
    uint4 codes;          // x = regionBaseCode
};

struct GPUEar {
    float4 origin_H;      // xyz = earRoot origin, w = heightM
    float4 rotQuat;       // xyzw = earRoot rotation
    float4 dims;          // x = widthM, y = protrusionM, z = cartilageThickM, w = sideSign (+1 L, -1 R)
    float4 canal;         // x = canalRadiusM, y = canalDepthM, z = regionCode, w = rearEvCode
};

struct GPUNail {
    float4 origin_L;      // xyz = bed origin, w = lengthM
    float4 rotQuat;       // xyzw = bed rotation
    float4 dims;          // x = widthM, y = thicknessM, z = archCurv, w = regionCode
};

struct GPURenderParams {
    uint width;
    uint height;
    uint numTissue;
    uint numCavities;
    uint numEyes;
    uint numEars;
    uint numNails;
    uint numGarments;
    uint mode;            // 0=beauty, 1=clay, 2=normal, 3=regions, 4=materials, 5=curvature, 6=thickness, 7=uncertainty
    uint includeGarments;
    uint samplesPerPixel;
    uint pad0;
    float4 camEye_tanHalf;
    float4 camRight_aspect;
    float4 camUp_maxDist;
    float4 camForward_orthoScale; // w > 0 => orthographic half-height; w == 0 => perspective
    float4 boundsLo;
    float4 boundsHi;
    float4 volumeLo; // xyz bounds, w conservative trilinear-field Lipschitz bound
    float4 volumeHi;
    float4 volumeOrigin;
    float4 volumeQuat;
    uint4 volumeDims;
    float4 detailMap;
    uint4 detailDims;

};

struct GPUProbePoint {
    float4 pos_includeGarments;
};

struct GPUProbeResult {
    float4 val_grad;      // x = value, yzw = gradient
    float4 lip_reg_mat;   // x = lipschitz, y = regionCode, z = materialCode, w = 0
};

static inline float clamp01f(float x) { return clamp(x, 0.0f, 1.0f); }
static inline float smooth01f(float x) {
    x = clamp01f(x);
    return x * x * (3.0f - 2.0f * x);
}

static inline float3 quatRotate(float4 q, float3 v) {
    float3 u = q.xyz;
    float3 t = 2.0f * cross(u, v);
    return v + q.w * t + cross(u, t);
}

static inline float3 quatInvRotate(float4 q, float3 v) {
    float4 qc = float4(-q.xyz, q.w);
    return quatRotate(qc, v);
}

static inline float4 quatFromSwingTwist(float sx, float sy, float tz) {
    float3 w = float3(sx, sy, 0.0f);
    float th = length(w);
    float4 qs = (th < 1e-5f) ? normalize(float4(0.5f * w, 1.0f))
                             : float4((w / th) * sin(0.5f * th), cos(0.5f * th));
    float4 qt = float4(0.0f, 0.0f, sin(0.5f * tz), cos(0.5f * tz));
    return normalize(float4(qs.w * qt.x + qs.x * qt.w + qs.y * qt.z - qs.z * qt.y,
                            qs.w * qt.y - qs.x * qt.z + qs.y * qt.w + qs.z * qt.x,
                            qs.w * qt.z + qs.x * qt.y - qs.y * qt.x + qs.z * qt.w,
                            qs.w * qt.w - qs.x * qt.x - qs.y * qt.y - qs.z * qt.z));
}

struct SampleHit {
    float val;
    float lip;
    uint reg;
    uint mat;
};

static inline SampleHit smoothUnionHit(SampleHit a, SampleHit b, float k) {
    if (k <= 1e-6f) {
        return (a.val <= b.val) ? a : b;
    }
    float h = clamp01f(0.5f + 0.5f * (b.val - a.val) / k);
    SampleHit out;
    out.val = b.val * (1.0f - h) + a.val * h - k * h * (1.0f - h);
    out.lip = max(a.lip, b.lip);
    SampleHit dom = (h >= 0.5f) ? a : b;
    out.reg = dom.reg;
    out.mat = dom.mat;
    return out;
}

static inline SampleHit smoothSubtractHit(SampleHit base, SampleHit cav, float k) {
    float nv = -cav.val;
    if (k <= 1e-6f) {
        if (base.val >= nv) return base;
        return {nv, cav.lip, cav.reg, cav.mat};
    }
    float h = clamp01f(0.5f - 0.5f * (nv - base.val) / k);
    SampleHit out;
    out.val = nv * (1.0f - h) + base.val * h + k * h * (1.0f - h);
    out.lip = max(base.lip, cav.lip);
    out.reg = (h < 0.45f) ? cav.reg : base.reg;
    out.mat = (h < 0.45f) ? cav.mat : base.mat;
    return out;
}

static inline SampleHit evalSegmentGPU(const GPUSegment seg, float3 p) {
    float3 a = seg.a_rA.xyz;
    float3 b = seg.b_rB.xyz;
    float3 ab = b - a;
    float ab2 = dot(ab, ab);
    float t = (ab2 > 1e-10f) ? clamp01f(dot(p - a, ab) / ab2) : 0.0f;
    float3 c = a + ab * t;
    float3 rel = p - c;

    float x1 = dot(rel, seg.e1_c2.xyz);
    float x2 = dot(rel, seg.e2_c1.xyz);
    float rho = sqrt(x1 * x1 + x2 * x2);
    float rBase = seg.a_rA.w * (1.0f - t) + seg.b_rB.w * t;
    float c2 = seg.e1_c2.w;
    float c1 = seg.e2_c1.w;

    float dist = length(rel);
    float shapeMod = 1.0f;
    if (rho > 1e-6f && dist > 1e-6f && (abs(c2) > 1e-5f || abs(c1) > 1e-5f)) {
        float cosTh = x1 / rho;
        float sinTh = x2 / rho;
        float cos2Th = cosTh * cosTh - sinTh * sinTh;
        float sin2Polar = (rho * rho) / (dist * dist);
        shapeMod = max(0.45f, 1.0f + sin2Polar * (c2 * cos2Th + c1 * sinTh));
    }
    float lip = 1.0f + 2.2f * (abs(c2) + abs(c1)) +
                ((ab2 > 1e-8f) ? abs(seg.b_rB.w - seg.a_rA.w) / sqrt(ab2) : 0.0f);
    float value=dist-rBase*shapeMod;
    if((uint(seg.meta.w+.5f)&256u)&&ab2>1e-10f){float3 axis=ab*rsqrt(ab2);value=max(value,max(-dot(p-a,axis),dot(p-b,axis)));}
    return {value, lip, uint(seg.meta.y + 0.5f), uint(seg.meta.z + 0.5f)};
}

static inline float eyeSurfRadiusGPU(const GPUEye e, float3 uGaze) {
    float3 c = float3(0.0f, 0.0f, e.gaze_Rc_cz.w);
    float uc = dot(uGaze, c);
    float c2 = dot(c, c);
    float disc = uc * uc - (c2 - e.gaze_Rc_cz.z * e.gaze_Rc_cz.z);
    float rSurf = e.origin_Rg.w;
    if (uGaze.z < -0.5f && disc > 0.0f) {
        rSurf = max(rSurf, uc + sqrt(disc));
    }
    return rSurf;
}

static inline float3 lidArcDirGPU(const GPUEye e, float t, bool isUpper) {
    t = clamp01f(t);
    float3 cIn = normalize(e.canthusIn_uY.xyz);
    float3 cOut = normalize(e.canthusOut_lY.xyz);
    float restU = e.canthusIn_uY.w;
    float restL = e.canthusOut_lY.w;
    float closedY = 0.20f * restU + 0.80f * restL;
    float beta = clamp01f(e.iris_pup_lid.w);
    float apexY = isUpper ? mix(restU, closedY, beta) : mix(restL, closedY, beta);
    float3 chord = mix(cIn, cOut, t);
    float archW = sin(3.14159265f * t);
    chord.y += (apexY - 0.5f * (cIn.y + cOut.y)) * archW;
    chord.z -= 0.16f * archW;
    return normalize(chord);
}

static inline void evalEyeGPU(const GPUEye e, float3 worldP, thread SampleHit& acc) {
    float3 lp = quatInvRotate(e.rotQuat, worldP - e.origin_Rg.xyz);
    float4 gazeQ = quatFromSwingTwist(-e.gaze_Rc_cz.y, e.gaze_Rc_cz.x, 0.0f);
    float rP = length(lp);
    float3 uDir = (rP > 1e-6f) ? (lp / rP) : float3(0.0f, 0.0f, -1.0f);
    float rGlobe = eyeSurfRadiusGPU(e, quatInvRotate(gazeQ, uDir));

    float3 cIn = normalize(e.canthusIn_uY.xyz);
    float3 cOut = normalize(e.canthusOut_lY.xyz);
    float3 span = cOut - cIn;
    float span2 = max(1e-6f, dot(span, span));
    float tProj = clamp01f(dot(uDir - cIn, span) / span2);
    float3 uUp = lidArcDirGPU(e, tProj, true);
    float3 uLo = lidArcDirGPU(e, tProj, false);

    float lidT = e.iris_pup_lid.z;
    float dShell = max(rGlobe - rP, rP - (rGlobe + lidT));
    float3 spanDir = normalize(span);
    float inAp = min(min((uUp.y - uDir.y) * rGlobe, (uDir.y - uLo.y) * rGlobe),
                     min(dot(uDir - cIn, spanDir) * rGlobe, dot(cOut - uDir, spanDir) * rGlobe));
    float dSolidLid = max(max(dShell, inAp), lp.z - 0.002f);

    float3 pUp = uUp * eyeSurfRadiusGPU(e, quatInvRotate(gazeQ, uUp));
    float3 pLo = uLo * eyeSurfRadiusGPU(e, quatInvRotate(gazeQ, uLo));
    float dBeadU = length(lp - pUp * (1.0f + 0.45f * lidT / rGlobe)) - 0.62f * lidT;
    float dBeadL = length(lp - pLo * (1.0f + 0.40f * lidT / rGlobe)) - 0.54f * lidT;
    float dBead = min(dBeadU, dBeadL);
    float hh = clamp01f(0.5f + 0.5f * (dBead - dSolidLid) / 0.0012f);
    float lidVal = dBead * (1.0f - hh) + dSolidLid * hh - 0.0012f * hh * (1.0f - hh);

    uint baseC = e.codes.x;
    uint lidMat = (dBead < 0.0008f) ? 9u : 1u;
    uint lidReg = (uDir.y >= 0.5f * (uUp.y + uLo.y)) ? (baseC + 5u) : (baseC + 6u);
    acc = smoothUnionHit(acc, {lidVal, 1.25f, lidReg, lidMat}, 0.0030f);

    // Globe + Cornea + Iris + Open Pupil Aperture
    float3 gp = quatInvRotate(gazeQ, lp);
    float dSclera = length(gp) - e.origin_Rg.w;
    float dCornea = length(gp - float3(0.0f, 0.0f, e.gaze_Rc_cz.w)) - e.gaze_Rc_cz.z;
    float dGlobe = (gp.z < -0.004f) ? min(dSclera, dCornea) : dSclera;
    if (dGlobe < acc.val) {
        float optR = length(gp.xy);
        uint gMat = 5u;
        uint gReg = baseC + 1u;
        if (gp.z < -0.0085f && optR < e.iris_pup_lid.x) {
            if (optR < e.iris_pup_lid.y) {
                gMat = 8u; // PupilAperture
                gReg = baseC + 4u;
            } else {
                gMat = 7u; // IrisOptical
                gReg = baseC + 3u;
            }
        } else if (dCornea < dSclera && gp.z < -0.004f) {
            gMat = 6u;
            gReg = baseC + 2u;
        }
        acc = {dGlobe, 1.02f, gReg, gMat};
    }
}

static inline SampleHit evalEarPinnaGPU(const GPUEar ear, float3 worldP) {
    float3 lp = quatInvRotate(ear.rotQuat, worldP - ear.origin_H.xyz);
    float lx = lp.x * ear.dims.w;
    float ly = lp.y;
    float lz = lp.z;

    float H = ear.origin_H.w;
    float W = ear.dims.x;
    float P = ear.dims.y;
    float T = ear.dims.z;

    float ry = 0.50f * H;
    float rz = 0.50f * W;
    float ca = 0.9816f, sa = 0.1908f;
    float py = ca * ly - sa * lz;
    float pz = sa * ly + ca * lz;
    float pzClamp = pz / sqrt(1.0f + (pz * pz) / (0.030f * 0.030f));
    float pySmoothAbs = sqrt(py * py + 1e-6f);
    float pyAbsClamp = pySmoothAbs / sqrt(1.0f + (py * py) / (0.045f * 0.045f));
    float flareX = 0.28f * max(0.0f, pzClamp + 0.35f * W) + 0.12f * max(0.0f, pyAbsClamp - 0.15f * H);
    float px = lx - flareX;

    float v = py / max(1e-4f, ry);
    float vClamp = v / sqrt(1.0f + 0.35f * v * v);
    float wScale = 0.80f + 0.22f * smooth01f((vClamp + 1.0f) * 0.55f);
    float effRz = rz * wScale;
    float u = pz / max(1e-4f, effRz);

    float rho = sqrt(u * u + v * v);
    float dInPlane = (rho - 1.0f) * min(effRz, ry);
    float dThick = abs(px - 0.32f * P) - 0.5f * T;
    float2 ext = max(float2(dInPlane, dThick), float2(0.0f));
    float dPlate = min(max(dInPlane, dThick), 0.0f) + length(ext);

    float postRho = length(float2((u + 0.22f) / 0.52f, v / 0.68f));
    float dPostRoot = max((postRho - 1.0f) * 0.45f * rz, abs(lx - 0.16f * P) - 0.22f * P);
    float hR = clamp01f(0.5f + 0.5f * (dPostRoot - dPlate) / 0.0035f);
    float dEar = dPostRoot * (1.0f - hR) + dPlate * hR - 0.0035f * hR * (1.0f - hR);

    float ang = atan2(v, u);
    float gate = smooth01f(1.35f - rho);
    float helixW = smooth01f((ang + 1.15f) / 0.48f) * (1.0f - smooth01f((ang - 2.78f) / 0.40f)) * gate;
    if (helixW > 0.02f) {
        float dHelix = length(float2(dInPlane + 0.13f * effRz, px - 0.52f * P)) - 0.0034f * helixW;
        float hh = clamp01f(0.5f + 0.5f * (dHelix - dEar) / 0.0025f);
        dEar = dHelix * (1.0f - hh) + dEar * hh - 0.0025f * hh * (1.0f - hh);
    }

    float antiRho = length(float2(u - 0.05f, (v - 0.04f) * 0.90f));
    float antiW = smooth01f((ang + 1.25f) / 0.45f) * (1.0f - smooth01f((ang - 2.25f) / 0.50f)) * gate;
    if (antiW > 0.02f) {
        float dAnti = length(float2((antiRho - 0.50f) * effRz, px - 0.48f * P)) - 0.0028f * antiW;
        float ha = clamp01f(0.5f + 0.5f * (dAnti - dEar) / 0.0025f);
        dEar = dAnti * (1.0f - ha) + dEar * ha - 0.0025f * ha * (1.0f - ha);
    }

    float tragusR = length(float2((u + 0.62f) / 0.24f, (v + 0.16f) / 0.22f));
    if (tragusR < 1.2f && gate > 0.01f) {
        float dTragus = length(float2(max(0.0f, tragusR - 0.5f) * 0.004f, px - 0.36f * P)) -
                        0.0028f * (1.0f - smooth01f(tragusR / 1.2f));
        float ht = clamp01f(0.5f + 0.5f * (dTragus - dEar) / 0.0020f);
        dEar = dTragus * (1.0f - ht) + dEar * ht - 0.0020f * ht * (1.0f - ht);
    }
    float lobeD = length(float2((u + 0.08f) / 0.58f, (v + 0.78f) / 0.28f));
    if (lobeD < 1.2f && gate > 0.01f) {
        float dLobe = length(float2(max(0.0f, lobeD - 0.55f) * 0.005f, px - 0.28f * P)) -
                      0.0034f * (1.0f - smooth01f(lobeD / 1.2f));
        float hl = clamp01f(0.5f + 0.5f * (dLobe - dEar) / 0.0025f);
        dEar = dLobe * (1.0f - hl) + dEar * hl - 0.0025f * hl * (1.0f - hl);
    }
    float conchaR = length(float2((u + 0.18f) / 0.36f, (v + 0.06f) / 0.38f));
    if (conchaR < 1.2f) {
        float dxP = (px - 0.36f * P) / 0.0065f;
        dEar += (1.0f - smooth01f(conchaR / 1.2f)) * 0.0052f * exp(-dxP * dxP);
    }
    float distCenter = length(float3(lx - 0.30f * P, ly, lz));
    float dFarSphere = distCenter + 0.020f;
    float farBlend = smooth01f((distCenter - 0.042f) / 0.020f);
    dEar = dEar * (1.0f - farBlend) + dFarSphere * farBlend;
    return {dEar, 1.35f, uint(ear.canal.z + 0.5f), 1u};
}

static inline SampleHit evalEarCanalGPU(const GPUEar ear, float3 worldP) {
    float3 lp = quatInvRotate(ear.rotQuat, worldP - ear.origin_H.xyz);
    float3 p = float3(lp.x * ear.dims.w, lp.y, lp.z);
    float3 a = float3(0.005f, -0.005f, -0.003f);
    float3 b = float3(-ear.canal.y, -0.003f, -0.001f);
    float3 ab = b - a;
    float t = clamp01f(dot(p - a, ab) / max(1e-8f, dot(ab, ab)));
    float d = length(p - (a + ab * t)) - ear.canal.x;
    return {d, 1.02f, uint(ear.canal.z + 1.5f), 3u};
}

static inline SampleHit evalNailGPU(const GPUNail nail, float3 worldP) {
    float3 lp = quatInvRotate(nail.rotQuat, worldP - nail.origin_L.xyz);
    float halfW = 0.5f * nail.dims.x;
    float halfL = 0.5f * nail.origin_L.w;
    float zNorm = lp.z / max(1e-5f, halfL);
    float wAtZ = halfW * sqrt(max(0.15f, 1.0f - 0.32f * zNorm * zNorm));
    float cx = clamp(lp.x, -wAtZ, wAtZ);
    float cz = clamp(lp.z, -halfL, halfL);
    float yArch = 0.5f * nail.dims.z * (halfW * halfW - cx * cx);
    float3 surfP = float3(cx, yArch + 0.5f * nail.dims.y, cz);
    return {length(lp - surfP) - 0.5f * nail.dims.y, 1.06f, uint(nail.dims.w + 0.5f), 10u};
}

static SampleHit evalReferenceVolume(float3 worldP,constant GPURenderParams& P,const device float* values){
 float3 p=quatInvRotate(P.volumeQuat,worldP-P.volumeOrigin.xyz),q=clamp(p,P.volumeLo.xyz,P.volumeHi.xyz);
 float3 u=(q-P.volumeLo.xyz)/(P.volumeHi.xyz-P.volumeLo.xyz)*float3(P.volumeDims.xyz-1);
 int3 base=clamp(int3(floor(u)),int3(0),int3(P.volumeDims.xyz)-2);float3 f=u-float3(base);float v=0;
 for(int dy=0;dy<2;dy++)for(int dz=0;dz<2;dz++)for(int dx=0;dx<2;dx++){
  uint i=((base.y+dy)*P.volumeDims.z+base.z+dz)*P.volumeDims.x+base.x+dx;
  float3 w=mix(1-f,f,float3(dx,dy,dz));v+=values[i]*w.x*w.y*w.z;
 }
 if(P.detailDims.x>1){
  float mask=(1-smoothstep(.055f,.088f,abs(p.x)))*smoothstep(.070f,.11f,p.y)*(1-smoothstep(.245f,.290f,p.y))*(1-smoothstep(-.035f,.005f,p.z));
  if(mask>0){float2 uv=clamp(p.xy*P.detailMap.xy+P.detailMap.zw,0.f,1.f)*float2(P.detailDims.xy-1);uint2 i=min(uint2(uv),P.detailDims.xy-2);float2 f=uv-float2(i);uint offset=P.volumeDims.x*P.volumeDims.y*P.volumeDims.z;float h=mix(mix(values[offset+i.y*P.detailDims.x+i.x],values[offset+i.y*P.detailDims.x+i.x+1],f.x),mix(values[offset+(i.y+1)*P.detailDims.x+i.x],values[offset+(i.y+1)*P.detailDims.x+i.x+1],f.x),f.y);v-=mask*h;}
 }
 return {v+length(p-q),P.volumeLo.w,1u,1u};

}

static SampleHit evalSceneGPU(float3 worldP,
                              constant GPURenderParams& P,
                              const device GPUSegment* tissue,
                              const device GPUSegment* cavities,
                              const device GPUEye* eyes,
                              const device GPUEar* ears,
                              const device GPUNail* nails,
                              const device GPUSegment* garments,
                              bool includeGarments,
                              float neckCutY, const device float* referenceVolume) {
    SampleHit acc = {1e6f, 1.0f, 0u, 1u};
    if(P.volumeDims.x>0)acc=evalReferenceVolume(worldP,P,referenceVolume);
    for (uint i = 0; i < P.numTissue; i++) {
        SampleHit s = evalSegmentGPU(tissue[i], worldP);
        acc = (i == 0 && P.volumeDims.x==0) ? s : smoothUnionHit(acc, s, tissue[i].meta.x);
    }
    for (uint i = 0; i < P.numEars; i++) {
        acc = smoothUnionHit(acc, evalEarPinnaGPU(ears[i], worldP), 0.006f);
    }
    for (uint i = 0; i < P.numCavities; i++) {
        acc = smoothSubtractHit(acc, evalSegmentGPU(cavities[i], worldP), cavities[i].meta.x);
    }
    for (uint i = 0; i < P.numEars; i++) {
        acc = smoothSubtractHit(acc, evalEarCanalGPU(ears[i], worldP), 0.0018f);
    }
    for (uint i = 0; i < P.numEyes; i++) {
        evalEyeGPU(eyes[i], worldP, acc);
    }
    for (uint i = 0; i < P.numNails; i++) {
        SampleHit ns = evalNailGPU(nails[i], worldP);
        if (ns.val < acc.val) acc = ns;
    }

    if (includeGarments && P.numGarments > 0) {
        SampleHit cloth = {1e6f, 1.0f, 70u, 15u};
        for (uint i = 0; i < P.numGarments; i++) {
            SampleHit gs = evalSegmentGPU(garments[i], worldP);
            cloth = (i == 0) ? gs : smoothUnionHit(cloth, gs, garments[i].meta.x);
        }
        float deflected = max(cloth.val, -acc.val + 0.0049f);
        float dCollarCyl = max(length(worldP.xz) - 0.13f, neckCutY - worldP.y);
        float dShell = max(abs(deflected) - 0.0014f, -dCollarCyl);
        if (dShell < acc.val) {
            acc = {dShell, max(1.35f, cloth.lip), cloth.reg, cloth.mat};
        }
    }
    return acc;
}

static float3 paletteByCode(uint code) {
    float h = fract(float(code) * 0.61803398875f + 0.13f);
    float s = 0.68f;
    float v = 0.88f;
    float3 k = float3(1.0f, 2.0f / 3.0f, 1.0f / 3.0f);
    float3 p = abs(fract(float3(h) + k) * 6.0f - 3.0f);
    return v * mix(float3(1.0f), clamp(p - 1.0f, 0.0f, 1.0f), s);
}

static float3 srgbEncode(float3 lin) {
    lin = clamp(lin, 0.0f, 1.0f);
    return pow(lin, float3(1.0f / 2.2f));
}

// Direct CPU/GPU mathematical parity probe kernel (G1 contract!)
kernel void anatomy_field_probe_kernel(
    const device GPUProbePoint* probes [[buffer(0)]],
    device GPUProbeResult* results [[buffer(1)]],
    constant GPURenderParams& P [[buffer(2)]],
    const device GPUSegment* tissue [[buffer(3)]],
    const device GPUSegment* cavities [[buffer(4)]],
    const device GPUEye* eyes [[buffer(5)]],
    const device GPUEar* ears [[buffer(6)]],
    const device GPUNail* nails [[buffer(7)]],
    const device GPUSegment* garments [[buffer(8)]],
    constant float& neckCutY [[buffer(9)]],
    const device float* referenceVolume [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    float3 p = probes[gid].pos_includeGarments.xyz;
    bool incG = probes[gid].pos_includeGarments.w > 0.5f;
    SampleHit c = evalSceneGPU(p, P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume);
    const float eps = 1.5e-4f;
    float gx = evalSceneGPU(p + float3(eps,0,0), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val -
               evalSceneGPU(p - float3(eps,0,0), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
    float gy = evalSceneGPU(p + float3(0,eps,0), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val -
               evalSceneGPU(p - float3(0,eps,0), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
    float gz = evalSceneGPU(p + float3(0,0,eps), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val -
               evalSceneGPU(p - float3(0,0,eps), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
    float3 g = float3(gx, gy, gz) / (2.0f * eps);
    results[gid].val_grad = float4(c.val, g);
    results[gid].lip_reg_mat = float4(c.lip, float(c.reg), float(c.mat), 0.0f);
}

// Polygon-Free Continuous Field Raymarching & Diagnostic Inspection Kernel!
kernel void anatomy_raymarch_kernel(
    texture2d<float, access::write> outTex [[texture(0)]],
    constant GPURenderParams& P [[buffer(0)]],
    const device GPUSegment* tissue [[buffer(1)]],
    const device GPUSegment* cavities [[buffer(2)]],
    const device GPUEye* eyes [[buffer(3)]],
    const device GPUEar* ears [[buffer(4)]],
    const device GPUNail* nails [[buffer(5)]],
    const device GPUSegment* garments [[buffer(6)]],
    constant float& neckCutY [[buffer(7)]],
    constant uint& hasRearCov [[buffer(8)]],
    const device float* referenceVolume [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= P.width || gid.y >= P.height) return;

    const float2 subOffsets[4] = {
        float2(0.25f, 0.25f), float2(0.75f, 0.25f),
        float2(0.25f, 0.75f), float2(0.75f, 0.75f)
    };
    uint spp = clamp(P.samplesPerPixel, 1u, 4u);
    bool incG = (P.includeGarments != 0u);

    float3 accumRGB = float3(0.0f);

    for (uint s = 0; s < spp; s++) {
        float2 jit = (spp == 1u) ? float2(0.5f, 0.5f) : subOffsets[s];
        float2 uv = (float2(gid) + jit) / float2(float(P.width), float(P.height));
        float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);

        float3 ro, rd;
        if (P.camForward_orthoScale.w > 1e-5f) {
            float orthoHalfH = P.camForward_orthoScale.w;
            ro = P.camEye_tanHalf.xyz +
                 P.camRight_aspect.xyz * (ndc.x * P.camRight_aspect.w * orthoHalfH) +
                 P.camUp_maxDist.xyz * (ndc.y * orthoHalfH);
            rd = normalize(P.camForward_orthoScale.xyz);
        } else {
            ro = P.camEye_tanHalf.xyz;
            rd = normalize(P.camForward_orthoScale.xyz +
                           P.camRight_aspect.xyz * (ndc.x * P.camRight_aspect.w * P.camEye_tanHalf.w) +
                           P.camUp_maxDist.xyz * (ndc.y * P.camEye_tanHalf.w));
        }

        // Ray-AABB entry slab
        float3 invD = 1.0f / select(rd, copysign(float3(1e-7f), rd), abs(rd) < 1e-7f);
        float3 t0s = (P.boundsLo.xyz - ro) * invD;
        float3 t1s = (P.boundsHi.xyz - ro) * invD;
        float3 tsmaller = min(t0s, t1s);
        float3 tbigger = max(t0s, t1s);
        float tMin = max(0.0f, max(tsmaller.x, max(tsmaller.y, tsmaller.z)));
        float tMax = min(P.camUp_maxDist.w, min(tbigger.x, min(tbigger.y, tbigger.z)));

        float3 bgCol = (P.mode == 1u) ? float3(0.425f) : float3(0.055f, 0.062f, 0.075f);
        if (tMin > tMax) {
            accumRGB += bgCol;
            continue;
        }

        float t = tMin;
        bool hit = false;
        SampleHit hitS = {1e6f, 1.0f, 0u, 1u};
        for (int step = 0; step < 768 && t <= tMax; step++) {
            float3 pos = ro + rd * t;
            SampleHit sh = evalSceneGPU(pos, P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume);
            if (sh.val < 1.1e-4f) {
                float a = max(tMin, t - 0.003f), b = t;
                for (int bi = 0; bi < 4; bi++) {
                    float mid = 0.5f * (a + b);
                    if (evalSceneGPU(ro + rd * mid, P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val > 0.0f) {
                        a = mid;
                    } else {
                        b = mid;
                    }
                }
                t = 0.5f * (a + b);
                hitS = evalSceneGPU(ro + rd * t, P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume);
                hit = true;
                break;
            }
            float dt = max(P.volumeDims.x>0?0.000015f:0.00032f, 0.76f * (sh.val / max(1.0f, sh.lip)));
            t += dt;
        }

        if (!hit) {
            accumRGB += bgCol;
            continue;
        }

        float3 hitP = ro + rd * t;
        const float eps = 1.6e-4f;
        float vxP = evalSceneGPU(hitP + float3(eps,0,0), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
        float vxM = evalSceneGPU(hitP - float3(eps,0,0), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
        float vyP = evalSceneGPU(hitP + float3(0,eps,0), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
        float vyM = evalSceneGPU(hitP - float3(0,eps,0), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
        float vzP = evalSceneGPU(hitP + float3(0,0,eps), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
        float vzM = evalSceneGPU(hitP - float3(0,0,eps), P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
        float3 N = normalize(float3(vxP - vxM, vyP - vyM, vzP - vzM));

        float3 col = float3(0.5f);
        if (P.mode == 2u) {
            // Mode 2: True Object-Space Normal (+X=R subject left, +Y=G crown, +Z=B occiput!)
            accumRGB += pow(clamp(N * 0.5f + 0.5f, 0.0f, 1.0f), 2.2f);
            continue;
        } else if (P.mode == 3u) {
            // Mode 3: Categorical RegionID + subtle normal shading so anatomy stays readable
            float shade = 0.72f + 0.28f * max(0.0f, dot(N, normalize(-P.camForward_orthoScale.xyz + float3(0,0.5f,0))));
            col = pow(paletteByCode(hitS.reg), 2.2f) * shade;
            accumRGB += col;
            continue;
        } else if (P.mode == 4u) {
            // Mode 4: Material Role ID
            float shade = 0.72f + 0.28f * max(0.0f, dot(N, normalize(-P.camForward_orthoScale.xyz + float3(0,0.5f,0))));
            col = pow(paletteByCode(hitS.mat * 7u + 3u), 2.2f) * shade;
            accumRGB += col;
            continue;
        } else if (P.mode == 5u) {
            // Mode 5: Mean Curvature H ~ Laplacian(S) / (2 * eps^2)
            float lap = (vxP + vxM + vyP + vyM + vzP + vzM - 6.0f * hitS.val) / (eps * eps);
            float curv = clamp(lap * 0.008f, -1.0f, 1.0f);
            float3 cCol = (curv >= 0.0f) ? mix(float3(0.18f), float3(0.95f, 0.55f, 0.12f), curv)
                                         : mix(float3(0.18f), float3(0.10f, 0.52f, 0.95f), -curv);
            accumRGB += cCol;
            continue;
        } else if (P.mode == 6u) {
            // Mode 6: Physical Ray-Cast Tissue Thickness Probe
            float thick = 0.0f;
            for (int k = 1; k <= 36; k++) {
                float dProbe = float(k) * 0.005f;
                float sv = evalSceneGPU(hitP - N * dProbe, P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
                if (sv <= 0.0f) thick = dProbe;
                else break;
            }
            float tn = clamp(thick / 0.16f, 0.0f, 1.0f);
            accumRGB += mix(float3(0.95f, 0.25f, 0.18f), float3(0.08f, 0.75f, 0.92f), tn);
            continue;
        } else if (P.mode == 7u) {
            // Mode 7: Explicit Evidence Provenance & Uncertainty Map!
            float shade = 0.68f + 0.32f * max(0.0f, dot(N, -rd));
            float3 evCol = float3(0.52f, 0.22f, 0.86f); // DESIGN_PRIOR (body/hands/feet)
            if (hitS.reg == 9u || hitS.reg == 11u) {
                evCol = (hasRearCov != 0u) ? float3(0.92f, 0.62f, 0.12f)  // INFERRED_GENERATED_LATER (posterior design)
                                           : float3(0.92f, 0.12f, 0.18f); // MISSING REAR!
            } else if (hitS.reg >= 1u && hitS.reg <= 23u) {
                evCol = float3(0.12f, 0.82f, 0.52f); // INFERRED_GENERATED (9-panel head refs)
            }
            accumRGB += evCol * shade;
            continue;
        }

        // Studio Key/Fill/Rim + 5-step Field Ambient Occlusion + Soft Shadow!
        float3 V = -rd;
        float3 keyDir = normalize(-P.camForward_orthoScale.xyz * 0.48f + P.camUp_maxDist.xyz * 0.76f - P.camRight_aspect.xyz * 0.38f);
        float3 fillDir = normalize(-P.camForward_orthoScale.xyz * 0.55f + P.camRight_aspect.xyz * 0.70f - P.camUp_maxDist.xyz * 0.12f);

        // Multi-scale field AO along outward normal
        float ao = 0.0f;
        float aoW = 0.5f;
        for (int a = 1; a <= 5; a++) {
            float distA = 0.004f * float(a * a);
            float dA = evalSceneGPU(hitP + N * distA, P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
            ao += aoW * clamp01f((distA - max(0.0f, dA)) / distA);
            aoW *= 0.55f;
        }
        float aoVis = clamp(1.0f - 1.15f * ao, 0.14f, 1.0f);

        // Raymarched soft key shadow
        float shVis = 1.0f;
        float st = 0.004f;
        for (int sk = 0; sk < 28 && st < 0.35f; sk++) {
            float sd = evalSceneGPU(hitP + N * 0.0015f + keyDir * st, P, tissue, cavities, eyes, ears, nails, garments, incG, neckCutY, referenceVolume).val;
            if (sd < 1e-4f) {
                shVis = 0.22f;
                break;
            }
            shVis = min(shVis, 0.22f + 0.78f * clamp01f(8.0f * sd / st));
            st += max(0.003f, 0.75f * sd);
        }

        if (P.mode == 1u) {
            // Mode 1: Pure Neutral Sculptor's Clay (zero texture / zero normal map!)
            float3 clayAlbedo = float3(0.46f);
            if (hitS.mat == 8u) clayAlbedo = float3(0.10f); // Open pupil aperture depth cue
            float kDiff = max(0.0f, dot(N, keyDir)) * shVis;
            float fDiff = max(0.0f, dot(N, fillDir));
            float3 Hk = normalize(keyDir + V);
            float spec = pow(max(0.0f, dot(N, Hk)), 18.0f) * 0.06f * shVis;
            float3 lit = clayAlbedo * (1.28f * kDiff + 0.34f * fDiff + 0.36f * aoVis) + float3(spec);
            accumRGB += lit;
        } else {
            // Mode 0: Anatomical Beauty Shading (Subsurface Skin, Wet Cornea, Open Pupil, Kimono/Hakama/Obi)
            float3 baseCol = float3(0.44f, 0.31f, 0.24f);
            float rough = 0.52f;
            if (hitS.mat == 2u) { baseCol = float3(0.38f, 0.19f, 0.17f); rough = 0.38f; }
            else if (hitS.mat == 3u) { baseCol = float3(0.14f, 0.04f, 0.04f); rough = 0.7f; }
            else if (hitS.mat == 4u) { baseCol = float3(0.78f, 0.75f, 0.68f); rough = 0.22f; }
            else if (hitS.mat == 5u) { baseCol = float3(0.76f, 0.74f, 0.72f); rough = 0.14f; }
            else if (hitS.mat == 6u) { baseCol = float3(0.76f, 0.74f, 0.72f); rough = 0.04f; }
            else if (hitS.mat == 7u) { baseCol = float3(0.12f, 0.08f, 0.05f); rough = 0.05f; }
            else if (hitS.mat == 8u) { baseCol = float3(0.008f, 0.008f, 0.01f); rough = 0.03f; }
            else if (hitS.mat == 10u) { baseCol = float3(0.58f, 0.44f, 0.38f); rough = 0.24f; }
            else if (hitS.mat == 15u) { baseCol = float3(0.14f, 0.16f, 0.20f); rough = 0.78f; } // Dark indigo kimono gi
            else if (hitS.mat == 16u) { baseCol = float3(0.08f, 0.09f, 0.12f); rough = 0.82f; } // Charcoal pleated hakama
            else if (hitS.mat == 17u) { baseCol = float3(0.32f, 0.26f, 0.16f); rough = 0.65f; } // Woven bronze/ochre obi
            else if (hitS.mat == 18u) { baseCol = float3(0.18f, 0.04f, 0.03f); rough = 0.18f; } // Lacquered urushi sode armor

            float NoL = max(0.0f, dot(N, keyDir));
            float wrap = max(0.0f, (dot(N, keyDir) + 0.30f) / 1.30f);
            float3 sss = (hitS.mat == 1u || hitS.mat == 2u)
                             ? baseCol * float3(1.25f, 0.48f, 0.34f) * wrap * 0.22f
                             : float3(0.0f);
            float3 Hk = normalize(keyDir + V);
            float specPow = mix(180.0f, 12.0f, rough);
            float specAmp = (hitS.mat >= 5u && hitS.mat <= 8u) ? 0.85f : mix(0.28f, 0.04f, rough);
            float spec = pow(max(0.0f, dot(N, Hk)), specPow) * specAmp * shVis;
            float fDiff = max(0.0f, dot(N, fillDir));
            float3 lit = baseCol * (1.30f * NoL * shVis + 0.36f * fDiff + 0.34f * aoVis) + sss + float3(spec);
            accumRGB += lit;
        }
    }

    float3 finalSRGB = srgbEncode(accumRGB / float(spp));
    outTex.write(float4(finalSRGB, 1.0f), gid);
}
