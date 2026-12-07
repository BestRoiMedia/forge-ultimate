#pragma once
// Device code shared by the CUDA path tracers (PathTraceCuda.cu: software BVH; PathTraceOptix.cu: RT cores through
// OptiX). The shading is the Metal kernel (PathTraceMetal.mm) ported line for line; only how a ray finds its hit
// differs, through the Tracer passed to tracePixel(): closest(o, d, tMin, tMax, t, u, v) -> triangle or -1, and
// occluded(o, d, tMin, tMax) -> bool.
#include "PathTraceBackend.hpp"
#include <cuda_runtime.h>

namespace forge::blender::pt {

// ---- small float3 maths ---------------------------------------------------------------------------------------
__host__ __device__ inline float3 f3(float x, float y, float z) { return make_float3(x, y, z); }
__host__ __device__ inline float3 f3(float s) { return make_float3(s, s, s); }
__host__ __device__ inline float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
__host__ __device__ inline float3 operator-(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
__host__ __device__ inline float3 operator-(float3 a) { return f3(-a.x, -a.y, -a.z); }
__host__ __device__ inline float3 operator*(float3 a, float3 b) { return f3(a.x * b.x, a.y * b.y, a.z * b.z); }
__host__ __device__ inline float3 operator*(float3 a, float s) { return f3(a.x * s, a.y * s, a.z * s); }
__host__ __device__ inline float3 operator*(float s, float3 a) { return a * s; }
__host__ __device__ inline float3 operator/(float3 a, float s) { return a * (1.0f / s); }
__host__ __device__ inline float3& operator+=(float3& a, float3 b) { return a = a + b; }
__host__ __device__ inline float3& operator*=(float3& a, float3 b) { return a = a * b; }
__host__ __device__ inline float3& operator/=(float3& a, float s) { return a = a / s; }
__host__ __device__ inline float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline float3 cross(float3 a, float3 b) { return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__host__ __device__ inline float length(float3 a) { return sqrtf(dot(a, a)); }
__host__ __device__ inline float3 normalize(float3 a) { return a * (1.0f / sqrtf(fmaxf(dot(a, a), 1e-30f))); }
__host__ __device__ inline float3 fmin3(float3 a, float3 b) { return f3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
__host__ __device__ inline float3 fmax3(float3 a, float3 b) { return f3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
__host__ __device__ inline float3 clamp3(float3 a, float lo, float hi) { return fmin3(fmax3(a, f3(lo)), f3(hi)); }
__host__ __device__ inline float3 mix3(float3 a, float3 b, float t) { return a + (b - a) * t; }
__host__ __device__ inline float3 mix3(float3 a, float3 b, float3 t) { return a + (b - a) * t; }
__host__ __device__ inline float clampf(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }
__device__ inline float3 reflect3(float3 i, float3 n) { return i - n * (2.0f * dot(n, i)); }
__host__ __device__ inline float3 ld3(const float* p) { return f3(p[0], p[1], p[2]); }

struct Geometry {
    const float* v;
    const uint32_t* idx;
};

// ---- shading: the Metal kernel, ported -------------------------------------------------------------------------
__device__ inline unsigned pcgHash(unsigned v) {
    unsigned state = v * 747796405u + 2891336453u;
    unsigned word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
__device__ inline float rand01(unsigned& rng) {
    rng = pcgHash(rng);
    return float(rng) * (1.0f / 4294967296.0f);
}
__device__ inline float4 sampleAtlasBilinear(int texIdx, float2 uv, bool srgbToLinear, const TexMeta* metas, const uchar4* texels) {
    const TexMeta m = metas[texIdx];
    if (m.width <= 0 || m.height <= 0) return make_float4(1, 1, 1, 1);
    const float u = uv.x - floorf(uv.x), v = uv.y - floorf(uv.y);
    const float fx = u * float(m.width) - 0.5f, fy = v * float(m.height) - 0.5f;
    const int x0 = min(max(int(floorf(fx)), 0), m.width - 1), y0 = min(max(int(floorf(fy)), 0), m.height - 1);
    const int x1 = min(x0 + 1, m.width - 1), y1 = min(y0 + 1, m.height - 1);
    const float tx = clampf(fx - floorf(fx), 0.0f, 1.0f), ty = clampf(fy - floorf(fy), 0.0f, 1.0f);
    auto fetch = [&](int x, int y) {
        const uchar4 c = texels[m.offset + y * m.width + x];
        float4 f = make_float4(c.x / 255.0f, c.y / 255.0f, c.z / 255.0f, c.w / 255.0f);
        if (srgbToLinear) f.x = powf(fmaxf(f.x, 0.0f), 2.2f), f.y = powf(fmaxf(f.y, 0.0f), 2.2f), f.z = powf(fmaxf(f.z, 0.0f), 2.2f);
        return f;
    };
    const float4 c00 = fetch(x0, y0), c10 = fetch(x1, y0), c01 = fetch(x0, y1), c11 = fetch(x1, y1);
    auto lerp4 = [](float4 a, float4 b, float t) { return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t); };
    return lerp4(lerp4(c00, c10, tx), lerp4(c01, c11, tx), ty);
}
__device__ inline float3 xyz(float4 a) { return f3(a.x, a.y, a.z); }
__device__ inline float3 skyEnvironment(float3 dir) {
    const float up = clampf(dir.y * 0.5f + 0.5f, 0.0f, 1.0f);
    const float3 studioSky = mix3(f3(0.045f, 0.045f, 0.052f), f3(0.28f, 0.33f, 0.42f), powf(up, 1.25f));
    const float fillCard = powf(fmaxf(0.0f, dot(dir, normalize(f3(0.65f, 0.35f, -0.65f)))), 6.0f);
    return studioSky + f3(0.35f, 0.38f, 0.45f) * fillCard;
}
__device__ inline void buildOrthonormalBasis(float3 n, float3& T, float3& B) {
    const float3 up = fabsf(n.z) < 0.999f ? f3(0.0f, 0.0f, 1.0f) : f3(1.0f, 0.0f, 0.0f);
    T = normalize(cross(up, n));
    B = cross(n, T);
}
__device__ inline float3 cosineSampleHemisphere(float u1, float u2, float3 N) {
    const float r = sqrtf(u1), phi = 6.2831853f * u2;
    float3 T, B;
    buildOrthonormalBasis(N, T, B);
    return normalize(T * (r * cosf(phi)) + B * (r * sinf(phi)) + N * sqrtf(fmaxf(0.0f, 1.0f - u1)));
}
__device__ inline float3 evalGGXDirect(float3 N, float3 V, float3 L, float3 albedo, float rough, float metallic) {
    const float NoL = fmaxf(0.0f, dot(N, L)), NoV = fmaxf(1e-4f, dot(N, V));
    if (NoL <= 0.0f) return f3(0.0f);
    const float3 H = normalize(V + L);
    const float NoH = fmaxf(0.0f, dot(N, H)), VoH = fmaxf(0.0f, dot(V, H));
    const float a = fmaxf(0.045f, rough * rough), a2 = a * a;
    const float denom = NoH * NoH * (a2 - 1.0f) + 1.0f;
    const float D = a2 / (3.14159265f * denom * denom + 1e-6f);
    const float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
    const float G = (NoV / (NoV * (1.0f - k) + k)) * (NoL / (NoL * (1.0f - k) + k));
    const float3 F0 = mix3(f3(0.04f), albedo, metallic);
    const float3 F = F0 + (f3(1.0f) - F0) * powf(1.0f - VoH, 5.0f);
    const float3 spec = (F * (D * G)) / fmaxf(1e-4f, 4.0f * NoV * NoL);
    const float3 kd = (f3(1.0f) - F) * (1.0f - metallic);
    return (kd * albedo * (1.0f / 3.14159265f) + spec) * NoL;
}

template <class Tracer>
__device__ inline void tracePixel(unsigned gx, unsigned gy, const CamUniforms& cam, const Geometry& geo, const Tracer& tracer, const TriAttr* triAttrs,
                           const MatData* mats, const TexMeta* texMetas, const uchar4* texPixels, float4* accumEven, float4* accumOdd,
                           float4* outAlbedo, float4* outNormalDepth) {
    if (int(gx) >= cam.width || int(gy) >= cam.height) return;
    const unsigned pixIdx = gy * unsigned(cam.width) + gx;
    unsigned rng = pcgHash(pixIdx * 1973u + unsigned(cam.sampleIndex + 1) * 9277u + 89173u);
    const float jx = rand01(rng) - 0.5f, jy = rand01(rng) - 0.5f;
    const float ndcX = ((float(gx) + 0.5f + jx) / float(cam.width)) * 2.0f - 1.0f;
    const float ndcY = 1.0f - ((float(gy) + 0.5f + jy) / float(cam.height)) * 2.0f;
    float3 rayOrig = ld3(cam.eye);
    float3 rayDir;
    if (cam.orthoHalfH > 0.0f) {
        rayOrig = ld3(cam.eye) + ld3(cam.right) * (ndcX * cam.aspect * cam.orthoHalfH) + ld3(cam.up) * (ndcY * cam.orthoHalfH);
        rayDir = normalize(ld3(cam.fwd));
    } else {
        rayDir = normalize(ld3(cam.fwd) + ld3(cam.right) * (ndcX * cam.aspect * cam.fovTanHalf) + ld3(cam.up) * (ndcY * cam.fovTanHalf));
    }
    float3 radiance = f3(0.0f), throughput = f3(1.0f);
    const float eps = fmaxf(1e-4f, cam.sceneDiag * 4e-4f);
    const float3 keyDirBase = normalize(f3(-0.52f, 0.72f, 0.62f)), rimDirBase = normalize(f3(0.62f, 0.48f, -0.62f));

    for (int bounce = 0; bounce <= cam.maxBounces; ++bounce) {
        float tHit, bu, bv;
        const int triId = tracer.closest(rayOrig, rayDir, eps, cam.sceneDiag * 12.0f, tHit, bu, bv);
        if (triId < 0) {
            if (bounce == 0) {
                radiance += f3(0.032f, 0.033f, 0.036f);
                if (cam.sampleIndex == 0) {
                    outAlbedo[pixIdx] = make_float4(0.032f, 0.033f, 0.036f, 1.0f);
                    outNormalDepth[pixIdx] = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
                }
            } else {
                radiance += throughput * skyEnvironment(rayDir);
            }
            break;
        }
        const float w0 = 1.0f - bu - bv, w1 = bu, w2 = bv;
        const unsigned i0 = geo.idx[triId * 3], i1 = geo.idx[triId * 3 + 1], i2 = geo.idx[triId * 3 + 2];
        const float3 p0 = ld3(geo.v + size_t(i0) * 3), p1 = ld3(geo.v + size_t(i1) * 3), p2 = ld3(geo.v + size_t(i2) * 3);
        const float3 hitPos = p0 * w0 + p1 * w1 + p2 * w2;
        const TriAttr ta = triAttrs[triId];
        const float3 geomN = normalize(cross(p1 - p0, p2 - p0));
        float3 N = normalize(ld3(ta.n0) * w0 + ld3(ta.n1) * w1 + ld3(ta.n2) * w2);
        if (!isfinite(N.x) || length(N) < 1e-4f) N = geomN;
        const bool frontFace = (dot(N, rayDir) < 0.0f);
        if (!frontFace) N = -N;
        const float2 uv = make_float2(ta.uv0[0] * w0 + ta.uv1[0] * w1 + ta.uv2[0] * w2, ta.uv0[1] * w0 + ta.uv1[1] * w1 + ta.uv2[1] * w2);
        const float3 vcol = ld3(ta.c0) * w0 + ld3(ta.c1) * w1 + ld3(ta.c2) * w2;
        float3 albedo = vcol;
        float rough = 0.62f, metallic = 0.0f;
        float3 emissive = f3(0.0f);
        float transmission = 0.0f, ior = 1.5f;
        if (ta.matIdx >= 0 && ta.matIdx < cam.numMats) {
            const MatData md = mats[ta.matIdx];
            albedo *= f3(md.baseFactor[0], md.baseFactor[1], md.baseFactor[2]);
            rough = clampf(md.roughness, 0.02f, 1.0f);
            metallic = clampf(md.metallic, 0.0f, 1.0f);
            emissive = f3(md.emissive[0], md.emissive[1], md.emissive[2]);
            transmission = clampf(md.transmission, 0.0f, 1.0f);
            ior = md.ior > 1.01f ? md.ior : 1.5f;
            if (md.baseTexIdx >= 0) albedo *= xyz(sampleAtlasBilinear(md.baseTexIdx, uv, true, texMetas, texPixels));
            if (md.rmTexIdx >= 0) {
                const float4 rm = sampleAtlasBilinear(md.rmTexIdx, uv, false, texMetas, texPixels);
                rough = clampf(rough * rm.y, 0.02f, 1.0f);
                metallic = clampf(metallic * rm.z, 0.0f, 1.0f);
            }
            if (md.normTexIdx >= 0) {
                const float3 tNorm = xyz(sampleAtlasBilinear(md.normTexIdx, uv, false, texMetas, texPixels)) * 2.0f - f3(1.0f);
                float3 T, B;
                buildOrthonormalBasis(N, T, B);
                N = normalize(T * tNorm.x + B * tNorm.y + N * fmaxf(0.2f, tNorm.z));
            }
        }
        albedo = clamp3(albedo, 0.01f, 0.98f);
        if (bounce == 0 && cam.sampleIndex == 0) {
            float3 aovAlb = fmax3(albedo, fmin3(emissive, f3(1.0f)));
            if (transmission > 0.01f) aovAlb = fmax3(aovAlb, f3(0.30f));
            aovAlb = clamp3(aovAlb, 0.04f, 1.0f);
            outAlbedo[pixIdx] = make_float4(aovAlb.x, aovAlb.y, aovAlb.z, 1.0f);
            outNormalDepth[pixIdx] = make_float4(N.x, N.y, N.z, tHit);
        }
        const float maxEm = fmaxf(emissive.x, fmaxf(emissive.y, emissive.z));
        if (maxEm > 1e-4f) {
            radiance += throughput * emissive;
            if (bounce > 0 && maxEm > 0.5f) break;
        }
        const float3 V = -rayDir;
        if (transmission > 0.01f && rand01(rng) < transmission) {
            if (frontFace) {
                const float glassRough = clampf(rough, 0.045f, 0.65f);
                float3 lT, lB;
                buildOrthonormalBasis(keyDirBase, lT, lB);
                const float rDisk = 0.095f * sqrtf(rand01(rng)), aDisk = 6.2831853f * rand01(rng);
                const float3 L = normalize(keyDirBase + lT * (rDisk * cosf(aDisk)) + lB * (rDisk * sinf(aDisk)));
                if (dot(N, L) > 0.0f && !tracer.occluded(hitPos + N * eps, L, eps * 0.5f, cam.sceneDiag * 6.0f)) {
                    radiance += throughput * evalGGXDirect(N, V, L, f3(0.04f), glassRough, 0.0f) * f3(2.8f, 2.7f, 2.55f);
                }
            }
            if (bounce == cam.maxBounces) break;
            float3 H = N;
            if (rough > 0.05f) {
                const float a = fmaxf(0.02f, rough * rough);
                const float u1 = rand01(rng), u2 = rand01(rng);
                const float phi = 6.2831853f * u1;
                const float cosTheta = sqrtf((1.0f - u2) / fmaxf(1e-6f, 1.0f + (a * a - 1.0f) * u2));
                const float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
                float3 T, B;
                buildOrthonormalBasis(N, T, B);
                H = normalize(T * (sinTheta * cosf(phi)) + B * (sinTheta * sinf(phi)) + N * cosTheta);
                if (dot(H, V) <= 0.0f) H = N;
            }
            const float eta = frontFace ? (1.0f / ior) : ior;
            const float cosI = clampf(dot(V, H), 0.0f, 1.0f);
            const float sin2T = eta * eta * fmaxf(0.0f, 1.0f - cosI * cosI);
            float r0 = (1.0f - ior) / (1.0f + ior);
            r0 = r0 * r0;
            const float fresnel = r0 + (1.0f - r0) * powf(1.0f - cosI, 5.0f);
            if (sin2T > 1.0f || rand01(rng) < fresnel) {
                float3 refl = normalize(reflect3(-V, H));
                if (dot(refl, N) <= 0.0f) refl = normalize(reflect3(-V, N));
                rayOrig = hitPos + N * eps;
                rayDir = refl;
            } else {
                const float cosT = sqrtf(fmaxf(0.0f, 1.0f - sin2T));
                const float3 refr = normalize(eta * (-V) + (eta * cosI - cosT) * H);
                const float3 tint = mix3(f3(1.0f), f3(sqrtf(fmaxf(albedo.x, 0.08f)), sqrtf(fmaxf(albedo.y, 0.08f)), sqrtf(fmaxf(albedo.z, 0.08f))), frontFace ? 0.60f : 0.40f);
                throughput *= tint;
                rayOrig = hitPos - N * (eps * 1.5f);
                rayDir = refr;
            }
            continue;
        }
        auto lightNEE = [&](float3 base, float radius, float3 color) {
            float3 lT, lB;
            buildOrthonormalBasis(base, lT, lB);
            const float rDisk = radius * sqrtf(rand01(rng)), aDisk = 6.2831853f * rand01(rng);
            const float3 L = normalize(base + lT * (rDisk * cosf(aDisk)) + lB * (rDisk * sinf(aDisk)));
            if (dot(N, L) > 0.0f) {
                if (!tracer.occluded(hitPos + N * eps, L, eps * 0.5f, cam.sceneDiag * 6.0f))
                    radiance += throughput * evalGGXDirect(N, V, L, albedo, rough, metallic) * color;
            }
        };
        lightNEE(keyDirBase, 0.095f, f3(3.15f, 3.02f, 2.85f));
        lightNEE(rimDirBase, 0.14f, f3(1.15f, 1.25f, 1.48f));
        if (bounce == cam.maxBounces) break;

        const float3 F0 = mix3(f3(0.04f), albedo, metallic);
        float specProb = clampf(0.15f + 0.75f * metallic + 0.35f * (1.0f - rough), 0.12f, 0.88f);
        if (ta.isGround != 0) specProb = 0.08f;
        float3 nextDir;
        if (rand01(rng) < specProb) {
            const float a = fmaxf(0.045f, rough * rough);
            const float u1 = rand01(rng), u2 = rand01(rng);
            const float phi = 6.2831853f * u1;
            const float cosTheta = sqrtf((1.0f - u2) / fmaxf(1e-6f, 1.0f + (a * a - 1.0f) * u2));
            const float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - cosTheta * cosTheta));
            float3 T, B;
            buildOrthonormalBasis(N, T, B);
            const float3 H = normalize(T * (sinTheta * cosf(phi)) + B * (sinTheta * sinf(phi)) + N * cosTheta);
            nextDir = reflect3(-V, H);
            if (dot(N, nextDir) <= 0.0f) break;
            const float VoH = fmaxf(0.0f, dot(V, H)), NoH = fmaxf(1e-4f, dot(N, H)), NoV = fmaxf(1e-4f, dot(N, V)), NoL = fmaxf(1e-4f, dot(N, nextDir));
            const float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
            const float G = (NoV / (NoV * (1.0f - k) + k)) * (NoL / (NoL * (1.0f - k) + k));
            const float3 F = F0 + (f3(1.0f) - F0) * powf(1.0f - VoH, 5.0f);
            const float3 specWeight = F * (G * VoH / fmaxf(1e-4f, NoV * NoH * specProb));
            throughput *= fmin3(specWeight, f3(6.0f));
        } else {
            nextDir = cosineSampleHemisphere(rand01(rng), rand01(rng), N);
            const float3 kd = (f3(1.0f) - F0) * (1.0f - metallic);
            throughput *= kd * albedo / fmaxf(1e-4f, 1.0f - specProb);
        }
        throughput = fmin3(throughput, f3(8.0f));
        if (bounce >= 2) {
            const float pSurvive = clampf(fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)), 0.08f, 0.95f);
            if (rand01(rng) > pSurvive) break;
            throughput /= pSurvive;
        }
        rayOrig = hitPos + N * eps;
        rayDir = nextDir;
    }
    radiance = fmin3(radiance, f3(28.0f));
    float4* acc = (cam.sampleIndex % 2) == 0 ? accumEven : accumOdd;
    acc[pixIdx] = make_float4(acc[pixIdx].x + radiance.x, acc[pixIdx].y + radiance.y, acc[pixIdx].z + radiance.z, acc[pixIdx].w + 1.0f);
}

} // namespace forge::blender::pt
