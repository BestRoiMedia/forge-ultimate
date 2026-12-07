#include "forge/Atmosphere.hpp"
#include "forge/BioEntity.hpp"
#include "forge/CharacterVision.hpp"
#include "forge/Materials.hpp"
#include "forge/SheetReconstruct.hpp"
#include "forge/StdLib.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <simd/simd.h>
#include <sstream>
#include <stdexcept>

namespace forge {
namespace fs = std::filesystem;
using J = nlohmann::json;

namespace {

struct GPUTriAttr {
    simd_float4 normalRough;  // xyz = face normal, w = roughness
    simd_float4 albedoMetal;  // xyz = linear albedo, w = metallic
    simd_float4 emissiveKind; // xyz = emissive, w = patternKind
    simd_float4 scaleBump;    // x = patternScale, y = bumpAmp, z = seamWear, w = cavityPatina
};

struct VolumetricParamsGPU {
    uint32_t width;
    uint32_t height;
    uint32_t giBounces;
    uint32_t marchSteps;
    simd_float4 camEye;        // xyz = eye, w = fovTanHalf
    simd_float4 camRight;      // xyz = right, w = aspect
    simd_float4 camUp;         // xyz = up, w = floorY
    simd_float4 camForward;    // xyz = forward, w = sceneDiag
    simd_float4 keyDirExp;     // xyz = keyDir, w = exposureScale
    simd_float4 keyRadiance;   // xyz = keyRadiance, w = density
    simd_float4 rimDirFalloff; // xyz = rimDir, w = heightFalloff
    simd_float4 rimRadiance;   // xyz = rimRadiance, w = anisotropyG
    simd_float4 skyZenith;     // xyz = skyZenith, w = plumeAmp
    simd_float4 groundBounce;  // xyz = groundBounce, w = plumeScale
    simd_float4 fogColor;      // xyz = fogColor, w = maxFogDist
};

static NSString* kVolumetricShader = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct TriAttr {
    float4 normalRough;
    float4 albedoMetal;
    float4 emissiveKind;
    float4 scaleBump;
};

struct VolParams {
    uint width;
    uint height;
    uint giBounces;
    uint marchSteps;
    float4 camEye;
    float4 camRight;
    float4 camUp;
    float4 camForward;
    float4 keyDirExp;
    float4 keyRadiance;
    float4 rimDirFalloff;
    float4 rimRadiance;
    float4 skyZenith;
    float4 groundBounce;
    float4 fogColor;
};

static float h31(float3 p) {
    p = fract(p * float3(443.897f, 441.423f, 437.195f));
    p += dot(p, p.yzx + 19.19f);
    return fract((p.x + p.y) * p.z);
}

static float3 h33(float3 p) {
    p = fract(p * float3(443.897f, 441.423f, 437.195f));
    p += dot(p, p.yxz + 19.19f);
    return fract((p.xxy + p.yxx) * p.zyx);
}

static float n3(float3 p) {
    float3 i = floor(p), f = fract(p);
    f = f * f * (3.0f - 2.0f * f);
    return mix(mix(mix(h31(i), h31(i + float3(1,0,0)), f.x),
                   mix(h31(i + float3(0,1,0)), h31(i + float3(1,1,0)), f.x), f.y),
               mix(mix(h31(i + float3(0,0,1)), h31(i + float3(1,0,1)), f.x),
                   mix(h31(i + float3(0,1,1)), h31(i + float3(1,1,1)), f.x), f.y), f.z);
}

static float fbm3(float3 p) {
    float v = 0.0f, a = 0.5f;
    for (int i = 0; i < 4; i++) {
        v += a * n3(p);
        p = p * 2.03f + float3(11.7f, 7.3f, 5.1f);
        a *= 0.5f;
    }
    return v;
}

static float voronoi3(float3 p) {
    float3 b = floor(p), f = fract(p);
    float best = 8.0f;
    for (int k = -1; k <= 1; k++)
        for (int j = -1; j <= 1; j++)
            for (int i = -1; i <= 1; i++) {
                float3 o = float3(float(i), float(j), float(k));
                float3 r = o - f + h33(b + o);
                best = min(best, dot(r, r));
            }
    return sqrt(best);
}

// Multi-octave anisotropic Gabor/procedural micro-surface height
static float microSurfaceHeight(float3 wp, int kind, float scale) {
    float3 q = wp * scale;
    float finePores = (n3(wp * 85.0f) - 0.5f) * 0.14f;
    if (kind == 1) {
        float radial = length(q.xz + 0.35f * fbm3(q * 0.8f));
        return mix(0.5f + 0.5f * sin(radial * 18.0f), n3(float3(q.x * 26.0f, q.y * 3.0f, q.z * 26.0f)), 0.48f) + finePores;
    }
    if (kind == 2) {
        return mix(fbm3(q * 3.5f), n3(float3(q.x * 42.0f, q.y * 6.0f, q.z * 42.0f)), 0.55f) + finePores * 0.5f;
    }
    if (kind == 3) {
        return mix(fbm3(float3(q.x * 2.0f, q.y * 6.0f, q.z * 2.0f)), n3(q * 18.0f), 0.42f) + finePores;
    }
    if (kind == 4) {
        float wx = abs(fract(q.x * 28.0f) - 0.5f) * 2.0f;
        float wz = sin(q.z * 90.0f) * 0.5f + 0.5f;
        return mix(wx, wz, 0.65f) + (n3(wp * 110.0f) - 0.5f) * 0.08f;
    }
    if (kind == 7) {
        float warp = fbm3(q * 2.2f) * 4.5f;
        return smoothstep(0.18f, 0.82f, 0.5f + 0.5f * sin(q.y * 26.0f + q.x * 12.0f + warp * 6.2831f));
    }
    if (kind == 8) {
        float row = floor(q.y * 8.0f);
        float2 st = float2(q.x * 8.0f + fract(row * 0.5f), fract(q.y * 8.0f));
        float d = length(float2(fract(st.x) - 0.5f, st.y) * float2(1.1f, 0.85f));
        return clamp(1.0f - smoothstep(0.25f, 0.62f, d), 0.0f, 1.0f);
    }
    if (kind == 9) {
        return clamp(1.0f - voronoi3(q * 4.5f) * 0.85f, 0.0f, 1.0f);
    }
    if (kind == 10) {
        float row = floor(q.y * 3.0f);
        float bx = fract(q.x * 1.6f + fract(row * 0.5f)), by = fract(q.y * 3.0f), bz = fract(q.z * 1.6f + fract(row * 0.5f));
        return smoothstep(0.0f, 0.06f, min(min(bx, 1.0f - bx), min(bz, 1.0f - bz))) * smoothstep(0.0f, 0.08f, min(by, 1.0f - by));
    }
    if (kind == 12) {
        // Epidermal Langer pores (1mm human pore scale) + subtle dermal micro-relief
        float pores = 1.0f - voronoi3(wp * 880.0f);
        return 0.5f + (pores - 0.5f) * 0.25f + (fbm3(wp * 65.0f) - 0.5f) * 0.12f;
    }
    if (kind == 13) {
        // Wet corneal tear film: mirror-smooth meniscus
        return 0.5f;
    }
    if (kind == 14) {
        // Anisotropic longitudinal hair cuticle striations
        return 0.5f + 0.42f * sin(wp.x * 420.0f + wp.z * 420.0f + fbm3(wp * 18.0f) * 4.0f);
    }
    if (kind == 15) {
        return clamp(1.0f - voronoi3(q * 6.0f), 0.0f, 1.0f);
    }
    if (kind == 16) {
        float w = fbm3(q * 2.5f) * 2.4f;
        return 0.5f + 0.5f * sin((q.x + q.y * 1.4f + q.z * 0.7f) * 16.0f + w * 6.2831f);
    }
    if (kind == 17) {
        float row = floor(q.y * 6.0f);
        float bx = fract(q.x * 3.0f + fract(row * 0.5f)), by = fract(q.y * 6.0f), bz = fract(q.z * 3.0f + fract(row * 0.5f));
        return smoothstep(0.0f, 0.08f, min(min(bx, 1.0f - bx), min(bz, 1.0f - bz))) * smoothstep(0.0f, 0.10f, min(by, 1.0f - by));
    }
    if (kind == 18) {
        return fbm3(q * 5.0f) + finePores * 0.5f;
    }
    if (kind == 19) {
        float sum = 0.0f, amp = 0.5f, freq = 3.5f;
        for (int o = 0; o < 4; o++) {
            float r = 1.0f - abs(n3(q * freq) * 2.0f - 1.0f);
            sum += amp * r * r;
            freq *= 2.07f;
            amp *= 0.5f;
        }
        return clamp(sum, 0.0f, 1.0f);
    }
    if (kind == 20) {
        return clamp(0.5f + 0.5f * tanh(q.y * 1.5f), 0.0f, 1.0f);
    }
    return fbm3(q * 4.0f) + finePores;
}

// Henyey-Greenstein anisotropic Mie phase function
static float phaseHG(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1e-4f, 1.0f + g2 - 2.0f * g * cosTheta);
    return (1.0f - g2) / (12.5663706f * denom * sqrt(denom));
}

// 3D Curl-warped heterogeneous participating medium density sigma_t(x)
static float sampleMediumDensity(float3 pos, constant VolParams& p) {
    float baseDensity = p.keyRadiance.w;
    if (baseDensity <= 1e-5f) return 0.0f;
    float hAbove = max(0.0f, pos.y - p.camUp.w);
    float heightAtten = exp(-hAbove * p.rimDirFalloff.w);

    float plumeAmp = p.skyZenith.w;
    float plumeScale = p.groundBounce.w;
    float plume = 1.0f;
    if (plumeAmp > 1e-4f) {
        float3 q = pos * plumeScale;
        // Curl-like domain advection for organic swirling mist/incense wisps
        float3 warp = float3(fbm3(q * 0.55f + float3(3.1f, 1.7f, 8.9f)),
                             fbm3(q * 0.55f + float3(9.2f, 4.5f, 2.3f)),
                             fbm3(q * 0.55f + float3(5.4f, 8.1f, 6.7f))) - 0.5f;
        float wisps = fbm3(q + warp * 1.6f);
        plume = max(0.0f, 1.0f + plumeAmp * (wisps * 2.2f - 0.92f));
    }
        // Collimated local sanctuary volume envelope so foreground/sky around open stages doesn't whiteout
        float radialEnv = exp(-max(0.0f, length(pos.xz) - p.camForward.w * 0.55f) / max(0.3f, p.camForward.w * 0.40f));
        return baseDensity * heightAtten * plume * radialEnv;
}

static float3 evalSkyBackground(float3 rayDir, constant VolParams& p) {
    if (p.marchSteps == 1u) {
        return p.fogColor.xyz;
    }
    float upT = clamp(rayDir.y * 0.5f + 0.5f, 0.0f, 1.0f);
    float3 deepNight = float3(0.015f, 0.020f, 0.032f);
    float3 zenith = p.skyZenith.xyz * 0.38f + deepNight;
    float3 horizon = p.fogColor.xyz * length(p.skyZenith.xyz) * 0.24f + deepNight;
    float3 sky = mix(deepNight * 0.8f, mix(horizon, zenith, pow(upT, 0.75f)), smoothstep(0.30f, 0.68f, upT));
    // Solar aureole glow when looking toward backlight sun
    float sunCos = max(0.0f, dot(rayDir, p.keyDirExp.xyz));
    sky += p.keyRadiance.xyz * pow(sunCos, 42.0f) * 0.28f;
    return sky;
}

static float3 evalCookTorrance(float3 N, float3 V, float3 L, float3 radiance, float3 albedo, float rough, float metallic) {
    float NoL = max(0.0f, dot(N, L));
    if (NoL <= 1e-5f) return float3(0.0f);
    float NoV = max(1e-4f, dot(N, V));
    float3 H = normalize(L + V);
    float NoH = max(0.0f, dot(N, H));
    float VoH = max(0.0f, dot(V, H));

    float a = rough * rough;
    float a2 = a * a;
    float denom = NoH * NoH * (a2 - 1.0f) + 1.0f;
    float D = a2 / (3.14159265f * denom * denom + 1e-6f);
    float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
    float G = (NoV / (NoV * (1.0f - k) + k)) * (NoL / (NoL * (1.0f - k) + k));
    float3 F0 = mix(float3(0.04f), albedo, metallic);
    float3 F = F0 + (1.0f - F0) * pow(1.0f - VoH, 5.0f);

    float3 spec = (D * G * F) / max(1e-4f, 4.0f * NoV * NoL);
    float3 kd = (1.0f - F) * (1.0f - metallic);
    return (kd * albedo * 0.31830988f + spec) * radiance * NoL;
}

kernel void volumetric_pathtrace_kernel(
    texture2d<float, access::write> outHDR [[texture(0)]],
    texture2d<float, access::write> outAux [[texture(1)]],
    primitive_acceleration_structure accel [[buffer(0)]],
    const device TriAttr* triAttrs [[buffer(1)]],
    constant VolParams& p [[buffer(2)]],
    const device uint* triIndices [[buffer(3)]],
    const device packed_float3* vertNormals [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;

    intersector<triangle_data> closestInter;
    closestInter.accept_any_intersection(false);
    intersector<triangle_data> shadowInter;
    shadowInter.accept_any_intersection(true);

    float diag = p.camForward.w;
    float bias = max(1e-4f, diag * 9e-4f);
    float maxFogDist = p.fogColor.w;
    float3 keyDir = normalize(p.keyDirExp.xyz);
    float3 rimDir = normalize(p.rimDirFalloff.xyz);

    // 4x stratified supersampling for anti-aliased silhouettes, soft GI & smooth volumetric god-rays
    const float2 subOffsets[4] = {
        float2(0.25f, 0.25f), float2(0.75f, 0.25f),
        float2(0.25f, 0.75f), float2(0.75f, 0.75f)
    };

    float3 accumRadiance = float3(0.0f);
    float accumTau = 0.0f;
    float accumHit = 0.0f;
    float accumMicro = 0.0f;

    for (uint s = 0u; s < 4u; s++) {
        float2 uv = (float2(gid) + subOffsets[s]) / float2(float(p.width), float(p.height));
        float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        float fovTan = p.camEye.w;
        float aspect = p.camRight.w;
        float3 rayDir = normalize(p.camForward.xyz + p.camRight.xyz * (ndc.x * aspect * fovTan) +
                                  p.camUp.xyz * (ndc.y * fovTan));

        ray camRay;
        camRay.origin = p.camEye.xyz;
        camRay.direction = rayDir;
        camRay.min_distance = 1e-3f;
        camRay.max_distance = diag * 12.0f;

        auto hit = closestInter.intersect(camRay, accel);
        float marchDist = maxFogDist;
        float3 surfRadiance = evalSkyBackground(rayDir, p);

        // Also intersect analytic ground receiver plane (y = floorY) for grounded contact shadows & god-ray pool!
        // Disabled in studioClayOverride (marchSteps == 1u) for seamless infinite cyclorama backdrop.
        float floorY = p.camUp.w;
        bool hitGroundPlane = false;
        float groundT = 1e9f;
        if (p.marchSteps > 1u && rayDir.y < -1e-4f) {
            float gt = (floorY - p.camEye.y) / rayDir.y;
            if (gt > 1e-3f && gt < diag * 4.2f) {
                groundT = gt;
            }
        }

        if (hit.type != intersection_type::none && hit.distance <= groundT) {
            accumHit += 0.25f;
            marchDist = min(hit.distance, maxFogDist);
            float3 hitP = p.camEye.xyz + rayDir * hit.distance;
            TriAttr ta = triAttrs[hit.primitive_id];
            uint i0 = triIndices[hit.primitive_id * 3u + 0u];
            uint i1 = triIndices[hit.primitive_id * 3u + 1u];
            uint i2 = triIndices[hit.primitive_id * 3u + 2u];
            float2 bc = hit.triangle_barycentric_coord;
            float w0 = 1.0f - bc.x - bc.y;
            float3 smoothN = float3(vertNormals[i0]) * w0 + float3(vertNormals[i1]) * bc.x +
                             float3(vertNormals[i2]) * bc.y;
            float3 geomN = length(smoothN) > 1e-4f ? normalize(smoothN) : normalize(ta.normalRough.xyz);
            float3 faceN = normalize(ta.normalRough.xyz);
            if (dot(faceN, rayDir) > 0.0f) faceN = -faceN;
            if (dot(geomN, faceN) < 0.0f) geomN = -geomN;

            // Perturb normal with multi-octave Gabor/procedural micro-surface detail
            float3 up = abs(geomN.x) > 0.9f ? float3(0,0,1) : float3(1,0,0);
            float3 T = normalize(cross(up, geomN));
            float3 B = cross(geomN, T);
            int kind = int(ta.emissiveKind.w + 0.5f);
            float gScale = ta.scaleBump.x;
            float bump = ta.scaleBump.y;
            float eps = 0.002f;
            float h0 = microSurfaceHeight(hitP, kind, gScale);
            float hT = microSurfaceHeight(hitP + T * eps, kind, gScale);
            float hB = microSurfaceHeight(hitP + B * eps, kind, gScale);
            float3 N = normalize(geomN - T * ((hT - h0) / eps * bump) - B * ((hB - h0) / eps * bump));
            accumMicro += abs(hT - h0) + abs(hB - h0);

            float3 V = -rayDir;
            float3 albedo = (p.marchSteps == 1u)
                                ? clamp(ta.albedoMetal.xyz * (0.985f + 0.03f * h0), 0.02f, 0.96f)
                                : clamp(ta.albedoMetal.xyz * (0.86f + 0.28f * h0), 0.02f, 0.96f);
            float rough = clamp(ta.normalRough.w + (h0 - 0.5f) * 0.04f, 0.05f, 1.0f);
            float metallic = clamp(ta.albedoMetal.w, 0.0f, 1.0f);
            if (kind == 13) {
                N = geomN;
                albedo = clamp(ta.albedoMetal.xyz, 0.01f, 0.96f);
                rough = 0.032f;
            }

            // Key light hardware BVH shadow ray (softbox 4-tap area light jitter in studio clay mode!)
            float3 kRight = normalize(cross(abs(keyDir.y) > 0.9f ? float3(1,0,0) : float3(0,1,0), keyDir));
            float3 kUp = cross(keyDir, kRight);
            float2 softJit = (p.marchSteps == 1u) ? ((subOffsets[s] - float2(0.5f)) * 0.28f) : float2(0.0f);
            float3 sampleKeyDir = normalize(keyDir + kRight * softJit.x + kUp * softJit.y);

            ray sKey;
            sKey.origin = hitP + faceN * (bias * 1.5f);
            sKey.direction = sampleKeyDir;
            sKey.min_distance = bias * 0.5f;
            sKey.max_distance = diag * 5.0f;
            float keyVis = shadowInter.intersect(sKey, accel).type == intersection_type::none
                               ? 1.0f
                               : ((p.marchSteps == 1u) ? 0.18f : 0.0f);

            // Rim/kicker light hardware BVH shadow ray
            ray sRim;
            sRim.origin = hitP + faceN * (bias * 1.5f);
            sRim.direction = rimDir;
            sRim.min_distance = bias * 0.5f;
            sRim.max_distance = diag * 5.0f;
            float rimVis = shadowInter.intersect(sRim, accel).type == intersection_type::none ? 1.0f : 0.15f;

            float3 direct = evalCookTorrance(N, V, keyDir, p.keyRadiance.xyz, albedo, rough, metallic) * keyVis +
                            evalCookTorrance(N, V, rimDir, p.rimRadiance.xyz, albedo, max(0.18f, rough), metallic) * rimVis;

            if (kind == 12) {
                // Dermal hemoglobin subsurface wrap scatter + sebaceous dual specular lobe
                float wrapNoL = max(0.0f, (dot(N, keyDir) + 0.34f) / 1.34f);
                float terminator = smoothstep(0.0f, 0.28f, wrapNoL) *
                                   (1.0f - smoothstep(0.16f, 0.56f, max(0.0f, dot(N, keyDir))));
                float3 hemoglobin = float3(1.25f, 0.44f, 0.30f);
                direct += albedo * hemoglobin * p.keyRadiance.xyz *
                          (wrapNoL * 0.16f + terminator * 0.22f) * (0.28f + 0.72f * keyVis);
                direct += evalCookTorrance(N, V, keyDir, p.keyRadiance.xyz, albedo, 0.24f, 0.0f) *
                          0.20f * keyVis;
            } else if (kind == 13) {
                // Wet corneal tear-film clearcoat catchlight
                direct += evalCookTorrance(geomN, V, keyDir, p.keyRadiance.xyz, float3(1.0f), 0.024f, 0.0f) *
                          1.35f * keyVis;
                direct += evalCookTorrance(geomN, V, rimDir, p.rimRadiance.xyz, float3(1.0f), 0.045f, 0.0f) *
                          0.85f * rimVis;
            } else if (kind == 14) {
                // Anisotropic Marschner / Kajiya-Kay dual-lobe hair fiber specular
                float3 hairT = normalize(float3(0.0f, 1.0f, 0.0f) - geomN * geomN.y + T * 1e-3f);
                float3 Hk = normalize(keyDir + V);
                float tdH1 = clamp(dot(hairT, normalize(Hk + geomN * 0.08f)), -1.0f, 1.0f);
                float tdH2 = clamp(dot(hairT, normalize(Hk - geomN * 0.14f)), -1.0f, 1.0f);
                float sinTH1 = sqrt(max(0.0f, 1.0f - tdH1 * tdH1));
                float sinTH2 = sqrt(max(0.0f, 1.0f - tdH2 * tdH2));
                float strandGate = max(0.0f, dot(geomN, keyDir) + 0.25f) * keyVis;
                direct += p.keyRadiance.xyz * (float3(0.14f) * pow(sinTH1, 56.0f) +
                          albedo * float3(1.55f, 1.18f, 0.88f) * pow(sinTH2, 20.0f) * 0.38f) * strandGate;
            }

            // Fresnel grazing silhouette boost
            float fresnelRim = pow(1.0f - max(0.0f, dot(N, V)), 4.0f);
            direct += p.rimRadiance.xyz * fresnelRim * 0.12f * rimVis;

            // 1-Bounce Path-Traced Indirect Diffuse GI + AO (4 cosine hemisphere rays across the 4 pixel samples!)
            float2 xi = float2(h31(float3(float(gid.x), float(gid.y), float(s * 7u + 1u))),
                               h31(float3(float(gid.y), float(gid.x), float(s * 13u + 3u))));
            float phi = 6.2831853f * xi.x;
            float cosT = sqrt(max(0.0f, 1.0f - xi.y));
            float sinT = sqrt(xi.y);
            float3 giDir = normalize(T * (cos(phi) * sinT) + B * (sin(phi) * sinT) + N * cosT);

            ray giRay;
            giRay.origin = hitP + geomN * bias;
            giRay.direction = giDir;
            giRay.min_distance = bias * 0.5f;
            giRay.max_distance = diag * 2.2f;

            float3 indirectIrradiance = mix(p.groundBounce.xyz, p.skyZenith.xyz, N.y * 0.5f + 0.5f);
            if (p.marchSteps == 1u) {
                // Noise-free deterministic 8-direction short-range sculptor's cavity AO (2 golden-angle rays x 4 subpixels)
                float aoVis = 0.0f;
                for (uint a = 0u; a < 2u; a++) {
                    uint idx = s * 2u + a;
                    float u1 = (float(idx) + 0.5f) / 8.0f;
                    float phiA = float(idx) * 2.3999632f;
                    float sinTA = sqrt(u1 * 0.78f);
                    float cosTA = sqrt(max(0.0f, 1.0f - u1 * 0.78f));
                    float3 aoDir = normalize(T * (cos(phiA) * sinTA) + B * (sin(phiA) * sinTA) + N * cosTA);
                    ray aoRay;
                    aoRay.origin = hitP + faceN * (bias * 1.4f);
                    aoRay.direction = aoDir;
                    aoRay.min_distance = bias * 0.5f;
                    aoRay.max_distance = diag * 0.14f;
                    aoVis += shadowInter.intersect(aoRay, accel).type == intersection_type::none ? 0.5f : 0.08f;
                }
                indirectIrradiance *= aoVis;
                direct *= (0.45f + 0.55f * aoVis);
            } else if (p.giBounces > 0u) {
                auto giHit = closestInter.intersect(giRay, accel);
                if (giHit.type != intersection_type::none) {
                    TriAttr bAttr = triAttrs[giHit.primitive_id];
                    float3 bPos = giRay.origin + giDir * giHit.distance;
                    float3 bNorm = normalize(bAttr.normalRough.xyz);
                    if (dot(bNorm, giDir) > 0.0f) bNorm = -bNorm;
                    ray bSun;
                    bSun.origin = bPos + bNorm * bias;
                    bSun.direction = keyDir;
                    bSun.min_distance = bias * 0.5f;
                    bSun.max_distance = diag * 5.0f;
                    float bVis = shadowInter.intersect(bSun, accel).type == intersection_type::none ? 1.0f : 0.0f;
                    float3 bDirect = bAttr.albedoMetal.xyz * p.keyRadiance.xyz * max(0.0f, dot(bNorm, keyDir)) * bVis * 0.3183f;
                    indirectIrradiance = bDirect + bAttr.emissiveKind.xyz + bAttr.albedoMetal.xyz * p.skyZenith.xyz * 0.25f;
                } else {
                    indirectIrradiance = evalSkyBackground(giDir, p);
                }
            }
            float3 F0 = mix(float3(0.04f), albedo, metallic);
            float3 kd = (1.0f - F0) * (1.0f - metallic);
            float3 indirect = kd * albedo * indirectIrradiance + F0 * p.skyZenith.xyz * (1.0f - rough * 0.72f);

            surfRadiance = direct + indirect + ta.emissiveKind.xyz * 2.5f;
        } else if (groundT < 1e8f) {
            // Subtle matte studio/earth shadow-catcher ground plane fading smoothly with radial distance
            hitGroundPlane = true;
            marchDist = min(groundT, maxFogDist);
            float3 gp = p.camEye.xyz + rayDir * groundT;
            float radialFade = exp(-length(gp.xz) / max(0.5f, diag * 1.4f));
            ray gsRay;
            gsRay.origin = gp + float3(0.0f, bias * 2.0f, 0.0f);
            gsRay.direction = keyDir;
            gsRay.min_distance = bias;
            gsRay.max_distance = diag * 5.0f;
            float gVis = shadowInter.intersect(gsRay, accel).type == intersection_type::none ? 1.0f : 0.12f;
            float3 floorAlbedo = float3(0.09f, 0.095f, 0.105f);
            float3 floorLit = floorAlbedo * (p.keyRadiance.xyz * max(0.0f, keyDir.y) * gVis * 0.3183f + p.skyZenith.xyz * 0.45f);
            surfRadiance = mix(evalSkyBackground(rayDir, p), floorLit, radialFade * 0.85f);
            (void)hitGroundPlane;
        }

        // Heterogeneous Ray-Marched Participating Media & Hardware BVH Volumetric God-Rays!
        uint nSteps = p.marchSteps;
        float dt = marchDist / float(max(1u, nSteps));
        float jitter = h31(float3(float(gid.x), float(gid.y), float(s * 19u + 5u)));
        float cosSun = dot(rayDir, keyDir);
        float cosRim = dot(rayDir, rimDir);
        float hgKey = phaseHG(cosSun, p.rimRadiance.w);
        float hgRim = phaseHG(cosRim, p.rimRadiance.w * 0.65f);

        float transmittance = 1.0f;
        float3 inScatter = float3(0.0f);

        if (p.keyRadiance.w > 1e-5f) {
            for (uint m = 0u; m < nSteps; m++) {
                float t = (float(m) + jitter) * dt;
                float3 mp = p.camEye.xyz + rayDir * t;
                float sigmaT = sampleMediumDensity(mp, p);
                if (sigmaT > 1e-5f) {
                    // Cast hardware BVH volumetric shadow ray to carve crisp crepuscular god-ray shafts!
                    ray vSun;
                    vSun.origin = mp;
                    vSun.direction = keyDir;
                    vSun.min_distance = bias;
                    vSun.max_distance = diag * 4.5f;
                    float sunVis = shadowInter.intersect(vSun, accel).type == intersection_type::none ? 1.0f : 0.0f;

                    float3 stepScatter = p.fogColor.xyz * (p.keyRadiance.xyz * hgKey * sunVis * 7.8f +
                                                           p.rimRadiance.xyz * hgRim * 0.32f +
                                                           p.skyZenith.xyz * 0.045f);
                    float stepTrans = exp(-sigmaT * dt);
                    // Exact analytic step integration over constant-density segment: (1 - exp(-sigmaT*dt)) / sigmaT
                    float stepWeight = (1.0f - stepTrans) / max(1e-6f, sigmaT);
                    inScatter += transmittance * sigmaT * stepScatter * stepWeight;
                    transmittance *= stepTrans;
                    if (transmittance < 0.01f) break;
                }
            }
        }

        float3 sampleColor = (surfRadiance * transmittance + inScatter) * p.keyDirExp.w;
        accumRadiance += sampleColor * 0.25f;
        accumTau += (-log(max(1e-5f, transmittance))) * 0.25f;
    }

    outHDR.write(float4(max(accumRadiance, float3(0.0f)), accumTau), gid);
    float lum = dot(accumRadiance, float3(0.2126f, 0.7152f, 0.0722f));
    outAux.write(float4(accumHit, lum, accumTau, accumMicro * 0.25f), gid);
}
)MSL";

// AgX-inspired chroma-preserving cinematic display transform (linear HDR -> sRGB [0,1])
static std::array<uint8_t, 3> agxTonemapToSRGB(float r, float g, float b) {
    // 1. AgX inset matrix (graceful highlight path-to-white without hue skew)
    float ir = 0.84247906f * r + 0.0784336f * g + 0.07922375f * b;
    float ig = 0.04232824f * r + 0.87846864f * g + 0.07916613f * b;
    float ib = 0.04237565f * r + 0.0784336f * g + 0.87914297f * b;

    // 2. Cinema Punchy AgX S-curve over [-6.2 EV, +3.8 EV] (rich darks + smooth highlight roll-off)
    auto sigmoidChannel = [](float x) -> float {
        x = std::max(1e-6f, x);
        float ev = std::clamp((std::log2(x) + 6.2f) / 10.0f, 0.0f, 1.0f);
        float s = ev * ev * (3.0f - 2.0f * ev);
        return std::pow(s, 1.85f);
    };

    float sr = sigmoidChannel(ir);
    float sg = sigmoidChannel(ig);
    float sb = sigmoidChannel(ib);

    // 3. Chroma restoration outset
    float luma = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb;
    sr = std::clamp(luma + (sr - luma) * 1.24f, 0.0f, 1.0f);
    sg = std::clamp(luma + (sg - luma) * 1.24f, 0.0f, 1.0f);
    sb = std::clamp(luma + (sb - luma) * 1.24f, 0.0f, 1.0f);

    return {uint8_t(std::clamp(sr * 255.0f + 0.5f, 0.0f, 255.0f)),
            uint8_t(std::clamp(sg * 255.0f + 0.5f, 0.0f, 255.0f)),
            uint8_t(std::clamp(sb * 255.0f + 0.5f, 0.0f, 255.0f))};
}

// Ansel Adams 11-Zone Exposure False-Color Palette (Zone 0 .. Zone X)
static std::array<uint8_t, 3> anselZoneColor(int zone) {
    static const std::array<std::array<uint8_t, 3>, 11> palette = {{
        {165, 20, 195},  // Zone 0: Crushed pure black (< -5 EV) - Magenta warning
        {45, 35, 130},   // Zone I: Near-black toneless shadow (-4 EV)
        {35, 85, 190},   // Zone II: Deep textured shadow (-3 EV)
        {30, 150, 195},  // Zone III: Average dark materials (-2 EV)
        {45, 185, 135},  // Zone IV: Dark foliage / open shadow (-1 EV)
        {95, 205, 75},   // Zone V: 18% Middle Grey (0 EV) - Balanced Green
        {185, 215, 65},  // Zone VI: Lit skin / bright stone (+1 EV)
        {240, 190, 50},  // Zone VII: Pale lit surfaces (+2 EV)
        {245, 125, 40},  // Zone VIII: Textured specular / god-ray glow (+3 EV)
        {235, 55, 45},   // Zone IX: Glaring highlights (+4 EV)
        {255, 250, 255}, // Zone X: Clipped specular white (>= +5 EV)
    }};
    return palette[size_t(std::clamp(zone, 0, 10))];
}

static std::vector<float> boxBlur2D(const std::vector<float>& img, int w, int h, int radius) {
    if (radius <= 0) {
        return img;
    }
    std::vector<float> tmp(size_t(w * h), 0.0f), out(size_t(w * h), 0.0f);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float sum = 0.0f;
            int cnt = 0;
            for (int k = -radius; k <= radius; k++) {
                int nx = std::clamp(x + k, 0, w - 1);
                sum += img[size_t(y * w + nx)];
                cnt++;
            }
            tmp[size_t(y * w + x)] = sum / float(cnt);
        }
    }
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float sum = 0.0f;
            int cnt = 0;
            for (int k = -radius; k <= radius; k++) {
                int ny = std::clamp(y + k, 0, h - 1);
                sum += tmp[size_t(ny * w + x)];
                cnt++;
            }
            out[size_t(y * w + x)] = sum / float(cnt);
        }
    }
    return out;
}

static void saveBGRAasPNG(const fs::path& path, const uint8_t* bytes, int width, int height) {
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    auto space = CGColorSpaceCreateDeviceRGB();
    auto context = CGBitmapContextCreate(
        const_cast<uint8_t*>(bytes), size_t(width), size_t(height), 8, size_t(width * 4), space,
        CGBitmapInfo(kCGBitmapByteOrder32Little) | CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
    CGColorSpaceRelease(space);
    auto image = CGBitmapContextCreateImage(context);
    auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.string().size(), false);
    auto out = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    CGImageDestinationAddImage(out, image, nullptr);
    bool ok = CGImageDestinationFinalize(out);
    CFRelease(out);
    CFRelease(url);
    CGImageRelease(image);
    CGContextRelease(context);
    if (!ok) {
        throw std::runtime_error("failed saving cinematic PNG: " + path.string());
    }
}

static void drawLabel(CGContextRef context, float x, float y, const std::string& s) {
    CFStringRef string = CFStringCreateWithCString(nullptr, s.c_str(), kCFStringEncodingUTF8);
    auto font = CTFontCreateWithName(CFSTR("Menlo"), 12, nullptr);
    const void* keys[] = {kCTFontAttributeName, kCTForegroundColorFromContextAttributeName};
    const void* vals[] = {font, kCFBooleanTrue};
    auto attrs = CFDictionaryCreate(nullptr, keys, vals, 2, &kCFTypeDictionaryKeyCallBacks,
                                    &kCFTypeDictionaryValueCallBacks);
    auto attributed = CFAttributedStringCreate(nullptr, string, attrs);
    auto line = CTLineCreateWithAttributedString(attributed);
    CGContextSetRGBFillColor(context, 0.80, 0.84, 0.90, 1.0);
    CGContextSetTextPosition(context, x, y);
    CTLineDraw(line, context);
    CFRelease(line);
    CFRelease(attributed);
    CFRelease(attrs);
    CFRelease(font);
    CFRelease(string);
}

static AtmosphereSpec extractSceneAtmosphere(const RecipeResult& scene) {
    if (scene.recipe.is_object() && scene.recipe.contains("atmosphere")) {
        return atmosphereFromJSON(scene.recipe["atmosphere"]);
    }
    AtmosphereSpec def;
    def.preset = "chiaroscuro";
    return applyAtmospherePreset(def);
}

static std::map<std::string, LayeredMaterialDef> extractCustomMats(const RecipeResult& scene) {
    std::map<std::string, LayeredMaterialDef> m;
    if (scene.recipe.is_object() && scene.recipe.contains("materials") &&
        scene.recipe["materials"].is_object()) {
        for (auto& [k, v] : scene.recipe["materials"].items()) {
            m[k] = layeredMaterialFromJSON(v);
        }
    }
    return m;
}

} // namespace

CinematicRenderOutput renderVolumetricFrame(const RecipeResult& scene, int width, int height,
                                            Vec3 cameraOffsetDir, bool computePerceptionMaps,
                                            std::optional<std::pair<Vec3, Vec3>> customFocusBounds,
                                            bool studioClayOverride) {
    @autoreleasepool {
        std::vector<Mesh> parts;
        for (const auto& outName : scene.outputs) {
            parts.push_back(scene.assets.at(outName).mesh);
        }
        Mesh merged = combineDisjointMeshes(parts);
        if (merged.positions.empty() || merged.triangles.empty()) {
            throw std::runtime_error("cannot render volumetric frame on empty geometry");
        }

        AtmosphereSpec atmos = extractSceneAtmosphere(scene);
        auto customMats = extractCustomMats(scene);

        Metrics bounds = inspect(merged);
        simd_float3 lo{float(bounds.minimum.x), float(bounds.minimum.y), float(bounds.minimum.z)};
        simd_float3 hi{float(bounds.maximum.x), float(bounds.maximum.y), float(bounds.maximum.z)};
        float diag = std::max(0.4f, simd_length(hi - lo));

        simd_float3 focusLo = lo, focusHi = hi;
        if (customFocusBounds.has_value()) {
            focusLo = {float(customFocusBounds->first.x), float(customFocusBounds->first.y),
                       float(customFocusBounds->first.z)};
            focusHi = {float(customFocusBounds->second.x), float(customFocusBounds->second.y),
                       float(customFocusBounds->second.z)};
        }
        simd_float3 center = (focusLo + focusHi) * 0.5f;
        float focusDiag = std::max(0.08f, simd_length(focusHi - focusLo));

        // 16-deg portrait/macro telephoto lens in studioClayOverride (~105mm portrait lens), 38-deg
        // cinema lens otherwise
        float fovDeg = studioClayOverride ? 16.0f : 38.0f;
        float fovRad = fovDeg * 3.14159265f / 180.0f;
        float tanHalf = std::tan(fovRad * 0.5f);
        float aspect = float(width) / std::max(1.0f, float(height));
        simd_float3 offsetNorm = simd_normalize(simd_float3{
            float(cameraOffsetDir.x), float(cameraOffsetDir.y), float(cameraOffsetDir.z)});
        float camDist = 0.0f;
        if (studioClayOverride) {
            float spanY = std::max(0.02f, focusHi.y - focusLo.y);
            float spanXZ = std::max(0.02f, std::max(focusHi.x - focusLo.x, focusHi.z - focusLo.z));
            float marginMul = customFocusBounds.has_value() ? 0.50f : 0.562f;
            float distV = (marginMul * spanY) / tanHalf;
            float distH = (marginMul * 1.04f * spanXZ) / std::max(1e-3f, aspect * tanHalf);
            camDist = std::max(distV, distH) + 0.52f * spanXZ;
        } else {
            camDist = (focusDiag * 0.62f) / tanHalf;
        }
        simd_float3 eye = center + offsetNorm * camDist;
        simd_float3 forward = simd_normalize(center - eye);
        simd_float3 worldUp =
            std::abs(forward.y) > 0.98f ? simd_float3{0, 0, -1} : simd_float3{0, 1, 0};
        simd_float3 right = simd_normalize(simd_cross(forward, worldUp));
        simd_float3 up = simd_cross(right, forward);

        SolvedLightRig rig = solveInverseLightingRig(
            merged, atmos, customMats, {double(forward.x), double(forward.y), double(forward.z)});

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !device.supportsRaytracing) {
            throw std::runtime_error(
                "Metal hardware raytracing is required for volumetric rendering");
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];

        NSError* error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kVolumetricShader
                                                  options:nil
                                                    error:&error];
        if (!lib) {
            throw std::runtime_error(std::string("Volumetric shader compile failed: ") +
                                     ((error && error.localizedDescription.UTF8String)
                                          ? error.localizedDescription.UTF8String
                                          : "unknown"));
        }
        id<MTLComputePipelineState> pipe =
            [device newComputePipelineStateWithFunction:
                        [lib newFunctionWithName:@"volumetric_pathtrace_kernel"]
                                                  error:&error];
        if (!pipe) {
            throw std::runtime_error("Volumetric compute pipeline creation failed");
        }

        // Build scene BVH + crease-aware smooth vertex normals (65-deg sharp edge preservation!) +
        // per-triangle PBR attributes
        std::vector<simd_float3> bvhPos(merged.positions.size());
        for (size_t i = 0; i < merged.positions.size(); i++) {
            bvhPos[i] = {float(merged.positions[i].x), float(merged.positions[i].y),
                         float(merged.positions[i].z)};
        }
        size_t nf = merged.triangles.size() / 3;
        std::vector<simd_float3> faceNormals(nf);
        std::vector<GPUTriAttr> triAttrs(nf);
        // Spatial vertex welding for crease-aware normal smoothing across curved/displaced surfaces
        std::map<std::tuple<int64_t, int64_t, int64_t>, std::vector<size_t>> posFaces;
        auto qKey = [](simd_float3 p) -> std::tuple<int64_t, int64_t, int64_t> {
            return {int64_t(std::llround(double(p.x) * 20000.0)),
                    int64_t(std::llround(double(p.y) * 20000.0)),
                    int64_t(std::llround(double(p.z) * 20000.0))};
        };

        for (size_t f = 0; f < nf; f++) {
            simd_float3 a = bvhPos[merged.triangles[f * 3]];
            simd_float3 b = bvhPos[merged.triangles[f * 3 + 1]];
            simd_float3 c = bvhPos[merged.triangles[f * 3 + 2]];
            simd_float3 cr = simd_cross(b - a, c - a);
            simd_float3 n = simd_length(cr) > 1e-9f ? simd_normalize(cr) : simd_float3{0, 1, 0};
            faceNormals[f] = n;
            posFaces[qKey(a)].push_back(f);
            posFaces[qKey(b)].push_back(f);
            posFaces[qKey(c)].push_back(f);

            std::string mName = f < merged.faceMaterials.size() ? merged.faceMaterials[f] : "stone";
            MaterialSpec ms = resolveEffectiveMaterial(mName, customMats);
            float kind = float(patternKindCode("auto", ms.surfaceCategory));
            float scale = 5.0f, bump = 0.015f, wear = 0.1f, patina = 0.1f;
            if (int(kind + 0.5f) == 12) {
                bump = 0.0014f;
            } else if (int(kind + 0.5f) == 13) {
                bump = 0.0f;
            } else if (int(kind + 0.5f) == 14) {
                bump = 0.010f;
            }
            simd_float3 em{0, 0, 0};
            if (auto it = customMats.find(mName); it != customMats.end()) {
                kind = float(patternKindCode(it->second.pattern, ms.surfaceCategory));
                scale = it->second.scale;
                bump = it->second.bump;
                wear = it->second.seamWear;
                patina = it->second.cavityPatina;
                em = {it->second.emissive[0], it->second.emissive[1], it->second.emissive[2]};
            }
            if (studioClayOverride) {
                // Pure neutral monochrome sculptor's grey clay (kind=0 -> zero hemoglobin pink
                // tint!)
                triAttrs[f] = {{n.x, n.y, n.z, 0.74f},
                               {0.42f, 0.42f, 0.42f, 0.0f},
                               {0.0f, 0.0f, 0.0f, 0.0f},
                               {44.0f, 0.00032f, 0.0f, 0.0f}};
            } else {
                triAttrs[f] = {{n.x, n.y, n.z, ms.roughness},
                               {ms.albedo[0], ms.albedo[1], ms.albedo[2], ms.metallic},
                               {em.x, em.y, em.z, kind},
                               {scale, bump, wear, patina}};
            }
        }

        // Unroll indexed triangles to per-corner smooth normals with 62-degree crease threshold
        std::vector<uint32_t> unrolledIdx(nf * 3);
        std::vector<simd_float3> unrolledPos(nf * 3);
        std::vector<float> unrolledNormPacked(nf * 9);
        const float creaseCos = std::cos(62.0f * 3.14159265f / 180.0f);
        for (size_t f = 0; f < nf; f++) {
            simd_float3 fn = faceNormals[f];
            for (int k = 0; k < 3; k++) {
                size_t corner = f * 3 + size_t(k);
                simd_float3 vp = bvhPos[merged.triangles[corner]];
                unrolledPos[corner] = vp;
                unrolledIdx[corner] = uint32_t(corner);
                simd_float3 sumN{0, 0, 0};
                auto it = posFaces.find(qKey(vp));
                if (it != posFaces.end()) {
                    for (size_t adjF : it->second) {
                        if (simd_dot(fn, faceNormals[adjF]) >= creaseCos) {
                            sumN += faceNormals[adjF];
                        }
                    }
                }
                simd_float3 sn = simd_length(sumN) > 1e-6f ? simd_normalize(sumN) : fn;
                unrolledNormPacked[corner * 3 + 0] = sn.x;
                unrolledNormPacked[corner * 3 + 1] = sn.y;
                unrolledNormPacked[corner * 3 + 2] = sn.z;
            }
        }

        id<MTLBuffer> vertBuf = [device newBufferWithBytes:unrolledPos.data()
                                                    length:unrolledPos.size() * sizeof(simd_float3)
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> idxBuf = [device newBufferWithBytes:unrolledIdx.data()
                                                   length:unrolledIdx.size() * sizeof(uint32_t)
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> vnormBuf =
            [device newBufferWithBytes:unrolledNormPacked.data()
                                length:unrolledNormPacked.size() * sizeof(float)
                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> attrBuf = [device newBufferWithBytes:triAttrs.data()
                                                    length:triAttrs.size() * sizeof(GPUTriAttr)
                                                   options:MTLResourceStorageModeShared];

        auto* gDesc = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        gDesc.vertexBuffer = vertBuf;
        gDesc.vertexStride = sizeof(simd_float3);
        gDesc.vertexFormat = MTLAttributeFormatFloat3;
        gDesc.indexBuffer = idxBuf;
        gDesc.indexType = MTLIndexTypeUInt32;
        gDesc.triangleCount = nf;
        gDesc.opaque = YES;
        auto* aDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        aDesc.geometryDescriptors = @[ gDesc ];
        auto aSizes = [device accelerationStructureSizesWithDescriptor:aDesc];
        id<MTLAccelerationStructure> accel =
            [device newAccelerationStructureWithSize:aSizes.accelerationStructureSize];
        id<MTLBuffer> scratch =
            [device newBufferWithLength:std::max<NSUInteger>(1, aSizes.buildScratchBufferSize)
                                options:MTLResourceStorageModePrivate];

        auto makeFloatTex = [&]() -> id<MTLTexture> {
            auto* td =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                   width:NSUInteger(width)
                                                                  height:NSUInteger(height)
                                                               mipmapped:NO];
            td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
            td.storageMode = MTLStorageModeShared;
            return [device newTextureWithDescriptor:td];
        };
        id<MTLTexture> hdrTex = makeFloatTex();
        id<MTLTexture> auxTex = makeFloatTex();

        VolumetricParamsGPU vp{};
        vp.width = uint32_t(width);
        vp.height = uint32_t(height);
        vp.giBounces = uint32_t(std::clamp(atmos.giBounces, 0, 2));
        vp.marchSteps = 44u;
        vp.camEye = {eye.x, eye.y, eye.z, tanHalf};
        vp.camRight = {right.x, right.y, right.z, float(width) / float(height)};
        vp.camUp = {up.x, up.y, up.z, lo.y};
        vp.camForward = {forward.x, forward.y, forward.z, diag};
        vp.keyDirExp = {float(rig.keyDir.x), float(rig.keyDir.y), float(rig.keyDir.z),
                        rig.exposureScale};
        vp.keyRadiance = {rig.keyRadiance[0], rig.keyRadiance[1], rig.keyRadiance[2],
                          std::max(0.0f, atmos.density)};
        vp.rimDirFalloff = {float(rig.rimDir.x), float(rig.rimDir.y), float(rig.rimDir.z),
                            std::max(0.01f, atmos.heightFalloff)};
        vp.rimRadiance = {rig.rimRadiance[0], rig.rimRadiance[1], rig.rimRadiance[2],
                          std::clamp(atmos.anisotropy, -0.92f, 0.92f)};
        vp.skyZenith = {rig.skyZenith[0], rig.skyZenith[1], rig.skyZenith[2], atmos.plumeAmplitude};
        vp.groundBounce = {rig.groundBounce[0], rig.groundBounce[1], rig.groundBounce[2],
                           std::max(0.1f, atmos.plumeScale)};
        vp.fogColor = {atmos.fogColor[0], atmos.fogColor[1], atmos.fogColor[2],
                       std::min(camDist * 1.65f, diag * 2.4f)};
        if (studioClayOverride) {
            // Classic sculptor's overhead-left softbox clay rig on seamless ~174/255 grey cyclorama
            simd_float3 camKey = simd_normalize(-forward * 0.46f + up * 0.78f - right * 0.38f);
            simd_float3 camFill = simd_normalize(-forward * 0.56f + right * 0.70f - up * 0.12f);
            vp.marchSteps = 1u;
            vp.giBounces = 0u;
            vp.keyDirExp = {camKey.x, camKey.y, camKey.z, 1.0f};
            vp.keyRadiance = {5.25f, 5.25f, 5.25f, 0.0f};
            vp.rimDirFalloff = {camFill.x, camFill.y, camFill.z, 0.5f};
            vp.rimRadiance = {1.05f, 1.05f, 1.05f, 0.0f};
            vp.skyZenith = {0.88f, 0.88f, 0.88f, 0.0f};
            vp.groundBounce = {0.48f, 0.48f, 0.48f, 1.0f};
            vp.fogColor = {2.06f, 2.06f, 2.06f, 100.0f};
        }

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        auto asEnc = [cmd accelerationStructureCommandEncoder];
        [asEnc buildAccelerationStructure:accel
                               descriptor:aDesc
                            scratchBuffer:scratch
                      scratchBufferOffset:0];
        [asEnc endEncoding];

        auto cEnc = [cmd computeCommandEncoder];
        [cEnc useResource:vertBuf usage:MTLResourceUsageRead];
        [cEnc useResource:idxBuf usage:MTLResourceUsageRead];
        [cEnc setComputePipelineState:pipe];
        [cEnc setTexture:hdrTex atIndex:0];
        [cEnc setTexture:auxTex atIndex:1];
        [cEnc setAccelerationStructure:accel atBufferIndex:0];
        [cEnc setBuffer:attrBuf offset:0 atIndex:1];
        [cEnc setBytes:&vp length:sizeof(vp) atIndex:2];
        [cEnc setBuffer:idxBuf offset:0 atIndex:3];
        [cEnc setBuffer:vnormBuf offset:0 atIndex:4];
        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize groups =
            MTLSizeMake((NSUInteger(width) + 15) / 16, (NSUInteger(height) + 15) / 16, 1);
        [cEnc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
        [cEnc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status == MTLCommandBufferStatusError) {
            throw std::runtime_error("Metal volumetric path-tracing command buffer failed");
        }

        size_t nPix = size_t(width) * size_t(height);
        std::vector<simd_float4> rawHDR(nPix), rawAux(nPix);
        MTLRegion reg = MTLRegionMake2D(0, 0, NSUInteger(width), NSUInteger(height));
        [hdrTex getBytes:rawHDR.data()
             bytesPerRow:NSUInteger(width) * sizeof(simd_float4)
              fromRegion:reg
             mipmapLevel:0];
        [auxTex getBytes:rawAux.data()
             bytesPerRow:NSUInteger(width) * sizeof(simd_float4)
              fromRegion:reg
             mipmapLevel:0];

        // HDR Bloom pass + AgX Cinematic Beauty buffer
        std::vector<float> brightR(nPix, 0), brightG(nPix, 0), brightB(nPix, 0);
        for (size_t i = 0; i < nPix; i++) {
            float r = rawHDR[i].x, g = rawHDR[i].y, b = rawHDR[i].z;
            float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
            if (lum > 0.85f) {
                float w = (lum - 0.85f) / lum;
                brightR[i] = r * w;
                brightG[i] = g * w;
                brightB[i] = b * w;
            }
        }
        int bloomRad = std::max(3, width / 36);
        auto glowR =
            boxBlur2D(boxBlur2D(brightR, width, height, bloomRad), width, height, bloomRad);
        auto glowG =
            boxBlur2D(boxBlur2D(brightG, width, height, bloomRad), width, height, bloomRad);
        auto glowB =
            boxBlur2D(boxBlur2D(brightB, width, height, bloomRad), width, height, bloomRad);
        float bloomAmt = std::clamp(atmos.bloom, 0.0f, 1.0f);

        CinematicRenderOutput out;
        out.gpu = device.name.UTF8String;
        out.solvedRig = rig;
        out.beautyBGRA.resize(nPix * 4, 255);

        double sumLum = 0.0, sumTau = 0.0;
        double minPosLum = 1e9, maxPosLum = 1e-6;
        std::vector<float> logLumImg(nPix, 0.0f);

        for (size_t i = 0; i < nPix; i++) {
            float r = rawHDR[i].x + glowR[i] * bloomAmt;
            float g = rawHDR[i].y + glowG[i] * bloomAmt;
            float b = rawHDR[i].z + glowB[i] * bloomAmt;
            auto srgb = agxTonemapToSRGB(r, g, b);
            out.beautyBGRA[i * 4 + 0] = srgb[2];
            out.beautyBGRA[i * 4 + 1] = srgb[1];
            out.beautyBGRA[i * 4 + 2] = srgb[0];
            out.beautyBGRA[i * 4 + 3] = 255;

            float lum = std::max(1e-5f, rawAux[i].y);
            sumLum += double(lum);
            sumTau += double(rawHDR[i].w);
            minPosLum = std::min(minPosLum, double(lum));
            maxPosLum = std::max(maxPosLum, double(lum));
            logLumImg[i] = std::log2(lum / 0.18f);

            int zone = std::clamp(int(std::round(logLumImg[i] + 5.0f)), 0, 10);
            out.anselZoneFractions[size_t(zone)] += 1.0 / double(nPix);
        }

        out.meanLuminance = sumLum / double(nPix);
        out.meanOpticalDepthTau = sumTau / double(nPix);
        out.dynamicRangeStops = std::log2(std::max(1.01, maxPosLum / std::max(1e-5, minPosLum)));

        if (computePerceptionMaps) {
            out.exposureZonesBGRA.resize(nPix * 4, 255);
            out.opticalSilhouetteBGRA.resize(nPix * 4, 255);
            out.frequencySpectrumBGRA.resize(nPix * 4, 255);

            // Panel 2: Ansel Adams 11-Zone Radiometric Exposure Map
            for (size_t i = 0; i < nPix; i++) {
                int zone = std::clamp(int(std::round(logLumImg[i] + 5.0f)), 0, 10);
                auto zc = anselZoneColor(zone);
                out.exposureZonesBGRA[i * 4 + 0] = zc[2];
                out.exposureZonesBGRA[i * 4 + 1] = zc[1];
                out.exposureZonesBGRA[i * 4 + 2] = zc[0];
                out.exposureZonesBGRA[i * 4 + 3] = 255;
            }

            // Panel 3: Optical Depth tau + Silhouette Figure-Ground Readability Edge Map
            size_t boundaryPixels = 0;
            double readableBoundarySum = 0.0;
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    size_t i = size_t(y * width + x);
                    float tau = rawHDR[i].w;
                    float normTau = 1.0f - std::exp(-tau * 1.4f);

                    // Detect foreground-to-background silhouette boundary via hitMask gradient
                    float hC = rawAux[i].x;
                    float hL = rawAux[size_t(y * width + std::max(0, x - 1))].x;
                    float hR = rawAux[size_t(y * width + std::min(width - 1, x + 1))].x;
                    float hU = rawAux[size_t(std::max(0, y - 1) * width + x)].x;
                    float hD = rawAux[size_t(std::min(height - 1, y + 1) * width + x)].x;
                    float maskGrad = std::hypot(hR - hL, hD - hU);

                    float lL = rawAux[size_t(y * width + std::max(0, x - 2))].y;
                    float lR = rawAux[size_t(y * width + std::min(width - 1, x + 2))].y;
                    float lU = rawAux[size_t(std::max(0, y - 2) * width + x)].y;
                    float lD = rawAux[size_t(std::min(height - 1, y + 2) * width + x)].y;
                    float weber = std::max(std::abs(lR - lL) / std::max({1e-3f, lR, lL}),
                                           std::abs(lD - lU) / std::max({1e-3f, lD, lU}));

                    float r = normTau * 0.14f;
                    float g = normTau * 0.58f + hC * 0.12f;
                    float b = normTau * 0.85f + hC * 0.18f;

                    if (maskGrad > 0.35f) {
                        boundaryPixels++;
                        bool readable = weber >= atmos.minRimSeparation * 0.75f;
                        if (readable) {
                            readableBoundarySum += 1.0;
                            // Crisp Gold for high-readability figure-ground separation
                            r = 1.0f;
                            g = 0.86f;
                            b = 0.20f;
                        } else {
                            // Warning Crimson where silhouette merges into background
                            r = 0.96f;
                            g = 0.18f;
                            b = 0.24f;
                        }
                    }

                    out.opticalSilhouetteBGRA[i * 4 + 0] =
                        uint8_t(std::clamp(b * 255.0f, 0.0f, 255.0f));
                    out.opticalSilhouetteBGRA[i * 4 + 1] =
                        uint8_t(std::clamp(g * 255.0f, 0.0f, 255.0f));
                    out.opticalSilhouetteBGRA[i * 4 + 2] =
                        uint8_t(std::clamp(r * 255.0f, 0.0f, 255.0f));
                    out.opticalSilhouetteBGRA[i * 4 + 3] = 255;
                }
            }
            out.silhouetteReadability =
                boundaryPixels > 0 ? readableBoundarySum / double(boundaryPixels) : 1.0;

            // Panel 4: 2D Multi-Scale Laplacian Pyramid (Macro=Blue, Meso=Green, Micro=Red/Gold)
            auto blurFine = boxBlur2D(logLumImg, width, height, 2);
            auto blurMid = boxBlur2D(blurFine, width, height, 7);
            auto blurCoarse = boxBlur2D(blurMid, width, height, 20);

            double eMicro = 0.0, eMeso = 0.0, eMacro = 0.0;
            for (size_t i = 0; i < nPix; i++) {
                float dMicro = std::abs(logLumImg[i] - blurFine[i]);
                float dMeso = std::abs(blurFine[i] - blurMid[i]);
                float dMacro = std::abs(blurMid[i] - blurCoarse[i]);
                if (rawAux[i].x > 0.1f) {
                    eMicro += double(dMicro * dMicro);
                    eMeso += double(dMeso * dMeso);
                    eMacro += double(dMacro * dMacro);
                }
                float r = std::clamp(dMicro * 3.8f, 0.0f, 1.0f);
                float g = std::clamp(dMeso * 2.6f, 0.0f, 1.0f);
                float b = std::clamp(dMacro * 2.0f, 0.0f, 1.0f);
                out.frequencySpectrumBGRA[i * 4 + 0] = uint8_t(b * 255.0f);
                out.frequencySpectrumBGRA[i * 4 + 1] = uint8_t(g * 255.0f);
                out.frequencySpectrumBGRA[i * 4 + 2] = uint8_t(r * 255.0f);
                out.frequencySpectrumBGRA[i * 4 + 3] = 255;
            }
            out.imageSpectralSlopeBeta =
                std::log2(std::max(1e-6, eMacro) / std::max(1e-6, eMicro)) / 2.0;
        }

        return out;
    }
}

J renderCinematicSheet(const RecipeResult& scene, const std::string& outDirectory) {
    @autoreleasepool {
        auto start = std::chrono::steady_clock::now();
        fs::path out = fs::absolute(outDirectory);
        fs::create_directories(out);

        const std::array<std::pair<const char*, Vec3>, 5> views = {
            {{"front", {0, 0.18, -1}},
             {"side", {1, 0.18, 0}},
             {"back", {0, 0.18, 1}},
             {"top", {0, 1, -0.05}},
             {"three_quarter", {0.82, 0.44, -0.86}}}};

        int sheetW = 2560, sheetH = 560;
        std::vector<uint8_t> sheet(size_t(sheetW * sheetH * 4), 255);
        auto space = CGColorSpaceCreateDeviceRGB();
        auto ctx = CGBitmapContextCreate(sheet.data(), size_t(sheetW), size_t(sheetH), 8,
                                         size_t(sheetW * 4), space,
                                         CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                             CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
        CGColorSpaceRelease(space);
        CGContextSetRGBFillColor(ctx, 0.020, 0.025, 0.035, 1.0);
        CGContextFillRect(ctx, CGRectMake(0, 0, sheetW, sheetH));

        J files = J::array();
        CinematicRenderOutput heroOut;
        int col = 0;
        for (const auto& [name, dir] : views) {
            auto frame = renderVolumetricFrame(scene, 512, 512, dir, false);
            if (std::string(name) == "three_quarter") {
                heroOut = frame;
            }
            fs::path vPath = out / (std::string("cinematic_") + name + ".png");
            saveBGRAasPNG(vPath, frame.beautyBGRA.data(), 512, 512);
            files.push_back(vPath.string());
            for (int r = 0; r < 512; r++) {
                std::copy_n(frame.beautyBGRA.data() + r * 512 * 4, 512 * 4,
                            sheet.data() + ((r + 32) * sheetW + col * 512) * 4);
            }
            drawLabel(ctx, float(col * 512 + 12), float(sheetH - 22),
                      std::string("cinematic / ") + name);
            col++;
        }

        std::ostringstream footer;
        footer << std::fixed << std::setprecision(2)
               << "Forge 0.5 Volumetric Path-Tracer | HG God-Rays + 1-Bounce GI + AgX | Solved "
                  "Contrast="
               << heroOut.solvedRig.achievedContrastRatio
               << ":1 | Rim Weber=" << heroOut.solvedRig.achievedRimSeparation
               << " | Mean Optical Depth tau=" << heroOut.meanOpticalDepthTau;
        drawLabel(ctx, 12, 6, footer.str());
        CGContextRelease(ctx);

        fs::path sheetPath = out / "cinematic_contact_sheet.png";
        saveBGRAasPNG(sheetPath, sheet.data(), sheetW, sheetH);
        files.push_back(sheetPath.string());

        double elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        return {{"mode", "cinematic"},
                {"gpu", heroOut.gpu},
                {"files", files},
                {"sheet", sheetPath.string()},
                {"achieved_contrast_ratio", heroOut.solvedRig.achievedContrastRatio},
                {"achieved_rim_separation", heroOut.solvedRig.achievedRimSeparation},
                {"mean_optical_depth_tau", heroOut.meanOpticalDepthTau},
                {"dynamic_range_stops", heroOut.dynamicRangeStops},
                {"elapsed_ms", elapsed}};
    }
}

J renderPerceptionTensor(const RecipeResult& scene, const std::string& outDirectory) {
    @autoreleasepool {
        auto start = std::chrono::steady_clock::now();
        fs::path out = fs::absolute(outDirectory);
        fs::create_directories(out);

        auto res = renderVolumetricFrame(scene, 512, 512, {0.82, 0.44, -0.86}, true);

        fs::path pBeauty = out / "perceive_beauty.png";
        fs::path pZones = out / "perceive_exposure_zones.png";
        fs::path pSil = out / "perceive_optical_silhouette.png";
        fs::path pFreq = out / "perceive_frequency_spectrum.png";
        saveBGRAasPNG(pBeauty, res.beautyBGRA.data(), 512, 512);
        saveBGRAasPNG(pZones, res.exposureZonesBGRA.data(), 512, 512);
        saveBGRAasPNG(pSil, res.opticalSilhouetteBGRA.data(), 512, 512);
        saveBGRAasPNG(pFreq, res.frequencySpectrumBGRA.data(), 512, 512);

        int sheetW = 2048, sheetH = 560;
        std::vector<uint8_t> sheet(size_t(sheetW * sheetH * 4), 255);
        auto space = CGColorSpaceCreateDeviceRGB();
        auto ctx = CGBitmapContextCreate(sheet.data(), size_t(sheetW), size_t(sheetH), 8,
                                         size_t(sheetW * 4), space,
                                         CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                             CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
        CGColorSpaceRelease(space);
        CGContextSetRGBFillColor(ctx, 0.020, 0.025, 0.035, 1.0);
        CGContextFillRect(ctx, CGRectMake(0, 0, sheetW, sheetH));

        const std::array<std::pair<const char*, const std::vector<uint8_t>*>, 4> panels = {{
            {"1. volumetric_agx_beauty", &res.beautyBGRA},
            {"2. ansel_zones_0_to_X", &res.exposureZonesBGRA},
            {"3. optical_tau_&_silhouette_edges", &res.opticalSilhouetteBGRA},
            {"4. laplacian_1_over_f_octaves (R=micro G=meso B=macro)", &res.frequencySpectrumBGRA},
        }};

        for (size_t c = 0; c < panels.size(); c++) {
            const auto* buf = panels[c].second;
            for (int r = 0; r < 512; r++) {
                std::copy_n(buf->data() + r * 512 * 4, 512 * 4,
                            sheet.data() + ((r + 32) * sheetW + int(c) * 512) * 4);
            }
            drawLabel(ctx, float(c * 512 + 12), float(sheetH - 22), panels[c].first);
        }

        std::ostringstream footer;
        footer << std::fixed << std::setprecision(2)
               << "Forge 0.5 Machine Perception Tensor | DynamicRange=" << res.dynamicRangeStops
               << " stops | SilhouetteReadability=" << (res.silhouetteReadability * 100.0)
               << "% | OpticalDepth tau=" << res.meanOpticalDepthTau
               << " | 2D Spectral Slope beta=" << res.imageSpectralSlopeBeta;
        drawLabel(ctx, 12, 6, footer.str());
        CGContextRelease(ctx);

        fs::path sheetPath = out / "perceive_contact_sheet.png";
        saveBGRAasPNG(sheetPath, sheet.data(), sheetW, sheetH);

        double elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        J report = {
            {"schema", "forge.perceive/1"},
            {"gpu", res.gpu},
            {"sheet", sheetPath.string()},
            {"files",
             {pBeauty.string(), pZones.string(), pSil.string(), pFreq.string(),
              sheetPath.string()}},
            {"mean_luminance", res.meanLuminance},
            {"dynamic_range_stops", res.dynamicRangeStops},
            {"mean_optical_depth_tau", res.meanOpticalDepthTau},
            {"silhouette_readability_ratio", res.silhouetteReadability},
            {"image_spectral_slope_beta", res.imageSpectralSlopeBeta},
            {"ansel_zone_histogram", res.anselZoneFractions},
            {"solved_rig",
             {{"key_dir", {res.solvedRig.keyDir.x, res.solvedRig.keyDir.y, res.solvedRig.keyDir.z}},
              {"rim_dir", {res.solvedRig.rimDir.x, res.solvedRig.rimDir.y, res.solvedRig.rimDir.z}},
              {"achieved_contrast_ratio", res.solvedRig.achievedContrastRatio},
              {"achieved_rim_separation", res.solvedRig.achievedRimSeparation},
              {"exposure_scale", res.solvedRig.exposureScale}}},
            {"elapsed_ms", elapsed}};
        std::ofstream f(out / "perception.json");
        f << report.dump(2) << '\n';
        return report;
    }
}

J renderCharacterReviewSuite(const RecipeResult& scene, const std::string& outDirectory) {
    @autoreleasepool {
        auto start = std::chrono::steady_clock::now();
        fs::path out = fs::absolute(outDirectory);
        fs::create_directories(out);

        J files = J::array();
        J revisions = J::array();

        // Locate primary character sockets (Head, RightHand, Hips/Thorax) or fallback to bounds
        std::vector<Mesh> mergedParts;
        Vec3 headFocus{0, 1.55, 0}, handFocus{0, 1.0, -0.25}, waistFocus{0, 0.95, 0};
        bool foundHead = false, foundHand = false, foundWaist = false;
        const Asset* primaryBioAsset = nullptr;
        for (const auto& outName : scene.outputs) {
            const auto& a = scene.assets.at(outName);
            mergedParts.push_back(a.mesh);
            if (!primaryBioAsset && a.bioReport) {
                primaryBioAsset = &a;
            }
            if (!foundHead && a.sockets.contains("node.Head")) {
                headFocus = a.sockets.at("node.Head").position;
                foundHead = true;
            }
            if (!foundHand && a.sockets.contains("node.RightHand")) {
                handFocus = a.sockets.at("node.RightHand").position;
                foundHand = true;
            }
            if (!foundWaist && a.sockets.contains("node.Hips")) {
                waistFocus = a.sockets.at("node.Hips").position;
                foundWaist = true;
            }
        }
        Mesh merged = combineDisjointMeshes(mergedParts);
        Metrics mb = inspect(merged);
        double spanY = std::max(0.2, mb.maximum.y - mb.minimum.y);
        if (!foundHead) {
            headFocus = {(mb.minimum.x + mb.maximum.x) * 0.5, mb.minimum.y + 0.88 * spanY,
                         (mb.minimum.z + mb.maximum.z) * 0.5};
        }
        if (!foundHand) {
            handFocus = {(mb.minimum.x + mb.maximum.x) * 0.5, mb.minimum.y + 0.55 * spanY,
                         mb.minimum.z + 0.25 * (mb.maximum.z - mb.minimum.z)};
        }
        if (!foundWaist) {
            waistFocus = {(mb.minimum.x + mb.maximum.x) * 0.5, mb.minimum.y + 0.52 * spanY,
                          (mb.minimum.z + mb.maximum.z) * 0.5};
        }

        auto makeBox = [](Vec3 c, double r) -> std::pair<Vec3, Vec3> {
            return {{c.x - r, c.y - r, c.z - r}, {c.x + r, c.y + r, c.z + r}};
        };

        // ---------------------------------------------------------------------
        // 1. Macro Close-Ups Sheet (Face Front, Face 3/4, Hand/Grip, Garment Seams)
        // ---------------------------------------------------------------------
        auto faceFront = renderVolumetricFrame(scene, 512, 512, {0.0, 0.08, -1.0}, false,
                                               makeBox(headFocus, 0.145));
        auto faceTQ = renderVolumetricFrame(scene, 512, 512, {0.72, 0.12, -0.78}, false,
                                            makeBox(headFocus, 0.150));
        auto handMacro = renderVolumetricFrame(scene, 512, 512, {0.65, 0.28, -0.76}, false,
                                               makeBox(handFocus, 0.135));
        auto seamMacro = renderVolumetricFrame(scene, 512, 512, {0.35, 0.10, -0.92}, false,
                                               makeBox(waistFocus, 0.260));

        auto composeFourPanel =
            [&](const fs::path& dst,
                const std::array<std::pair<std::string, const std::vector<uint8_t>*>, 4>& cols,
                const std::string& footerText) {
                int sw = 2048, sh = 560;
                std::vector<uint8_t> buf(size_t(sw * sh * 4), 255);
                auto sp = CGColorSpaceCreateDeviceRGB();
                auto ctx =
                    CGBitmapContextCreate(buf.data(), size_t(sw), size_t(sh), 8, size_t(sw * 4), sp,
                                          CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                              CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
                CGColorSpaceRelease(sp);
                CGContextSetRGBFillColor(ctx, 0.020, 0.026, 0.036, 1.0);
                CGContextFillRect(ctx, CGRectMake(0, 0, sw, sh));
                for (size_t c = 0; c < 4; c++) {
                    const auto* src = cols[c].second;
                    for (int r = 0; r < 512; r++) {
                        std::copy_n(src->data() + r * 512 * 4, 512 * 4,
                                    buf.data() + ((r + 32) * sw + int(c) * 512) * 4);
                    }
                    drawLabel(ctx, float(c * 512 + 12), float(sh - 22), cols[c].first);
                }
                drawLabel(ctx, 12, 6, footerText);
                CGContextRelease(ctx);
                saveBGRAasPNG(dst, buf.data(), sw, sh);
                files.push_back(dst.string());
            };

        fs::path closeupsPath = out / "review_closeups.png";
        composeFourPanel(
            closeupsPath,
            {{{"1. face_macro / front (eyes, nose, lips)", &faceFront.beautyBGRA},
              {"2. face_macro / 3-4 (cheekbones, jaw, ears)", &faceTQ.beautyBGRA},
              {"3. hand_grip_macro (5 articulated fingers)", &handMacro.beautyBGRA},
              {"4. garment_seams_&_obi_folds", &seamMacro.beautyBGRA}}},
            "Forge 0.7 Automatic Macro Review | Locked onto node.Head, node.RightHand & node.Hips");

        // ---------------------------------------------------------------------
        // 2. Deformation & Performance Stability Strip (4 Poses or 4-Angle Turntable)
        // ---------------------------------------------------------------------
        bool hasBioNode = false;
        BioEntitySpec baseBioSpec;
        if (scene.recipe.is_object() && scene.recipe.contains("nodes")) {
            for (const auto& nd : scene.recipe["nodes"]) {
                if (nd.value("op", "") == "bio_entity") {
                    hasBioNode = true;
                    baseBioSpec.heightM = nd.value("height", 1.78);
                    baseBioSpec.build = nd.value("build", 0.52);
                    baseBioSpec.garment = nd.value("garment", "gi_hakama");
                    baseBioSpec.garmentMaterial = nd.value("garment_material", "indigo_linen");
                    baseBioSpec.hair = nd.value("hair", "windswept");
                    baseBioSpec.hairMaterial = nd.value("hair_material", "hair_melanin");
                    baseBioSpec.skinMaterial = nd.value("skin_material", "bio_skin");
                    if (nd.contains("anatomy") && scene.recipe.contains("anatomies")) {
                        std::string an = nd.at("anatomy").get<std::string>();
                        if (scene.recipe["anatomies"].contains(an)) {
                            baseBioSpec.sculpt = bioSculptFromJSON(scene.recipe["anatomies"][an]);
                        }
                    }
                    break;
                }
            }
        }

        bool topoLockedAcrossPoses = true;
        size_t canonV = 0, canonT = 0;
        double maxPoseClothPen = 0.0, maxPoseHairPen = 0.0;
        fs::path motionStripPath = out / "review_motion_strip.png";

        if (hasBioNode) {
            const std::array<std::pair<const char*, double>, 4> poseTests = {
                {{"stance", 0.0}, {"guard", 0.25}, {"strike", 0.50}, {"stride", 0.75}}};
            std::array<CinematicRenderOutput, 4> poseRenders;
            for (size_t i = 0; i < 4; i++) {
                BioEntitySpec ps = baseBioSpec;
                ps.pose = poseTests[i].first;
                ps.timeSeconds = poseTests[i].second;
                auto bRes = synthesizeBioEntity(ps);
                if (i == 0) {
                    canonV = bRes.report.canonicalVertexCount;
                    canonT = bRes.report.canonicalTriangleCount;
                } else if (bRes.report.canonicalVertexCount != canonV ||
                           bRes.report.canonicalTriangleCount != canonT) {
                    topoLockedAcrossPoses = false;
                }
                maxPoseClothPen = std::max(maxPoseClothPen, bRes.report.garmentSkinPenetrationM);
                maxPoseHairPen = std::max(maxPoseHairPen, bRes.report.hairSkinPenetrationM);

                RecipeResult tmpScene;
                tmpScene.outputs = {"entity"};
                tmpScene.assets["entity"] = std::move(bRes.asset);
                tmpScene.recipe = scene.recipe;
                poseRenders[i] =
                    renderVolumetricFrame(tmpScene, 512, 512, {0.62, 0.28, -0.85}, false);
            }
            composeFourPanel(motionStripPath,
                             {{{"1. pose: stance (t=0.00s)", &poseRenders[0].beautyBGRA},
                               {"2. pose: guard (t=0.25s)", &poseRenders[1].beautyBGRA},
                               {"3. pose: strike (t=0.50s)", &poseRenders[2].beautyBGRA},
                               {"4. pose: stride (t=0.75s)", &poseRenders[3].beautyBGRA}}},
                             "Forge 0.7 Performance & Deformation Strip | TopologyLocked=" +
                                 std::string(topoLockedAcrossPoses ? "true" : "false") + " (V=" +
                                 std::to_string(canonV) + ", T=" + std::to_string(canonT) + ")");
        } else {
            auto t0 = renderVolumetricFrame(scene, 512, 512, {0.0, 0.25, -1.0}, false);
            auto t1 = renderVolumetricFrame(scene, 512, 512, {1.0, 0.25, 0.0}, false);
            auto t2 = renderVolumetricFrame(scene, 512, 512, {0.0, 0.25, 1.0}, false);
            auto t3 = renderVolumetricFrame(scene, 512, 512, {-1.0, 0.25, 0.0}, false);
            composeFourPanel(motionStripPath,
                             {{{"1. turntable / 0 deg", &t0.beautyBGRA},
                               {"2. turntable / 90 deg", &t1.beautyBGRA},
                               {"3. turntable / 180 deg", &t2.beautyBGRA},
                               {"4. turntable / 270 deg", &t3.beautyBGRA}}},
                             "Forge 0.7 Multi-Angle Turntable Review");
        }

        // ---------------------------------------------------------------------
        // 3. Matched Reference vs. Render Comparison + Actionable Revisions
        // ---------------------------------------------------------------------
        J refSection = J::object();
        auto concepts =
            scene.recipe.is_object() ? scene.recipe.value("concepts", J::array()) : J::array();
        if (!concepts.empty()) {
            std::string refPath =
                concepts[0].value("resolved_path", concepts[0].at("path").get<std::string>());
            std::string refId = concepts[0].value("id", "ref");
            auto refImg = loadReferenceImage(refPath, refId, concepts[0].value("prompt", ""), 512);
            auto refAna = analyzeReference(refImg);

            double yawRad = refAna.estimatedYawDeg * 3.141592653589793 / 180.0;
            double elRad = refAna.estimatedElevationDeg * 3.141592653589793 / 180.0;
            Vec3 matchedCamDir{std::cos(elRad) * std::sin(yawRad), std::sin(elRad),
                               -std::cos(elRad) * std::cos(yawRad)};
            auto matchedRender = renderVolumetricFrame(scene, 512, 512, matchedCamDir, false);

            // Rasterize aligned silhouette for pixel-accurate residual map & landmark revision
            // deltas
            Mesh evalMesh = primaryBioAsset ? primaryBioAsset->mesh : merged;
            std::vector<uint8_t> alignedMask;
            rasterizeMeshSilhouetteAligned(evalMesh, refAna.estimatedYawDeg,
                                           refAna.estimatedElevationDeg, refAna.estimatedFovDeg,
                                           512, 512, refAna.bboxMinX, refAna.bboxMinY,
                                           refAna.bboxMaxX, refAna.bboxMaxY, alignedMask);

            size_t inter = 0, uni = 0;
            for (size_t i = 0; i < alignedMask.size(); i++) {
                bool r0 = refImg.fgMask[i] != 0, r1 = alignedMask[i] != 0;
                if (r0 && r1) {
                    inter++;
                }
                if (r0 || r1) {
                    uni++;
                }
            }
            double matchIoU = uni > 0 ? double(inter) / double(uni) : 0.0;

            // Measure shoulder & hem width discrepancies for actionable AI revision instructions!
            auto measureSpanRatioAtNormY = [&](const std::vector<uint8_t>& m, double normY) {
                int y = std::clamp(
                    int(std::round(refAna.bboxMinY + normY * (refAna.bboxMaxY - refAna.bboxMinY))),
                    0, 511);
                int lx = 512, rx = -1;
                for (int x = 0; x < 512; x++) {
                    if (m[size_t(y * 512 + x)]) {
                        lx = std::min(lx, x);
                        rx = std::max(rx, x);
                    }
                }
                double bh = std::max(1.0, double(refAna.bboxMaxY - refAna.bboxMinY));
                return rx >= lx ? double(rx - lx + 1) / bh : 0.0;
            };
            double refShW = measureSpanRatioAtNormY(refImg.fgMask, refAna.shouldersY);
            double renShW = measureSpanRatioAtNormY(alignedMask, refAna.shouldersY);
            if (std::abs(refShW - renShW) > 0.03) {
                revisions.push_back(
                    {{"parameter", "anatomy.shoulder_scale"},
                     {"suggested_delta", (refShW - renShW) * 1.8},
                     {"reason",
                      "shoulder silhouette width differs from reference at acromion landmark"}});
            }
            double refHemW = measureSpanRatioAtNormY(refImg.fgMask, 0.80);
            double renHemW = measureSpanRatioAtNormY(alignedMask, 0.80);
            if (std::abs(refHemW - renHemW) > 0.04) {
                revisions.push_back(
                    {{"parameter", "garment_flare"},
                     {"suggested_delta", (refHemW - renHemW) * 2.0},
                     {"reason", "lower garment hem flare differs from reference silhouette"}});
            }

            // Compose 3-panel Reference vs Matched Render vs Residual Heatmap
            int mw = 1536, mh = 560;
            std::vector<uint8_t> mSheet(size_t(mw * mh * 4), 255);
            auto sp = CGColorSpaceCreateDeviceRGB();
            auto ctx =
                CGBitmapContextCreate(mSheet.data(), size_t(mw), size_t(mh), 8, size_t(mw * 4), sp,
                                      CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                          CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
            CGColorSpaceRelease(sp);
            CGContextSetRGBFillColor(ctx, 0.020, 0.026, 0.036, 1.0);
            CGContextFillRect(ctx, CGRectMake(0, 0, mw, mh));

            std::set<int> landmarkRows = {
                int(refAna.bboxMinY + refAna.eyesY * (refAna.bboxMaxY - refAna.bboxMinY)),
                int(refAna.bboxMinY + refAna.chinNeckY * (refAna.bboxMaxY - refAna.bboxMinY)),
                int(refAna.bboxMinY + refAna.shouldersY * (refAna.bboxMaxY - refAna.bboxMinY)),
                int(refAna.bboxMinY + refAna.waistObiY * (refAna.bboxMaxY - refAna.bboxMinY)),
                int(refAna.bboxMinY + refAna.kneesY * (refAna.bboxMaxY - refAna.bboxMinY))};

            for (int y = 0; y < 512; y++) {
                bool isLandmarkRow = landmarkRows.contains(y);
                for (int x = 0; x < 512; x++) {
                    size_t i = size_t(y * 512 + x);
                    // Panel 0: Reference + cyan anatomical landmark lines
                    size_t p0 = size_t(((y + 32) * mw + x) * 4);
                    if (isLandmarkRow && x >= refAna.bboxMinX && x <= refAna.bboxMaxX) {
                        mSheet[p0] = 240;
                        mSheet[p0 + 1] = 220;
                        mSheet[p0 + 2] = 60;
                        mSheet[p0 + 3] = 255;
                    } else if (refImg.rgba[i * 4 + 3] > 20) {
                        mSheet[p0] = refImg.rgba[i * 4 + 2];
                        mSheet[p0 + 1] = refImg.rgba[i * 4 + 1];
                        mSheet[p0 + 2] = refImg.rgba[i * 4 + 0];
                        mSheet[p0 + 3] = 255;
                    }
                    // Panel 1: Matched volumetric render
                    size_t p1 = size_t(((y + 32) * mw + 512 + x) * 4);
                    mSheet[p1] = matchedRender.beautyBGRA[i * 4];
                    mSheet[p1 + 1] = matchedRender.beautyBGRA[i * 4 + 1];
                    mSheet[p1 + 2] = matchedRender.beautyBGRA[i * 4 + 2];
                    mSheet[p1 + 3] = 255;
                    // Panel 2: Residual heatmap (green=aligned, red=missing, blue=excess)
                    size_t p2 = size_t(((y + 32) * mw + 1024 + x) * 4);
                    bool c0 = refImg.fgMask[i] != 0, c1 = alignedMask[i] != 0;
                    if (c0 && c1) {
                        mSheet[p2] = 85;
                        mSheet[p2 + 1] = 205;
                        mSheet[p2 + 2] = 70;
                        mSheet[p2 + 3] = 255;
                    } else if (c0 && !c1) {
                        mSheet[p2] = 60;
                        mSheet[p2 + 1] = 65;
                        mSheet[p2 + 2] = 230;
                        mSheet[p2 + 3] = 255;
                    } else if (!c0 && c1) {
                        mSheet[p2] = 235;
                        mSheet[p2 + 1] = 135;
                        mSheet[p2 + 2] = 50;
                        mSheet[p2 + 3] = 255;
                    }
                }
            }
            drawLabel(ctx, 12, float(mh - 22),
                      "1. reference + anatomical landmarks (" + refId + ")");
            drawLabel(ctx, 524, float(mh - 22), "2. matched-perspective volumetric render");
            drawLabel(ctx, 1036, float(mh - 22),
                      "3. silhouette residual (IoU=" + std::to_string(matchIoU).substr(0, 5) + ")");
            drawLabel(ctx, 12, 6,
                      "Forge 0.7 Matched Reference Review | Confidence=" +
                          std::to_string(refAna.overallConfidence).substr(0, 4));
            CGContextRelease(ctx);

            fs::path matchPath = out / "review_reference_match.png";
            saveBGRAasPNG(matchPath, mSheet.data(), mw, mh);
            files.push_back(matchPath.string());

            refSection = {{"reference_id", refId},
                          {"aligned_silhouette_iou", matchIoU},
                          {"analysis", referenceAnalysisToJSON(refAna)},
                          {"sheet", matchPath.string()}};
        }

        if (maxPoseClothPen > 0.001) {
            revisions.push_back({{"parameter", "cloth_thickness"},
                                 {"suggested_delta", +0.001},
                                 {"reason", "garment clearance tightened during strike/stride"}});
        }
        if (revisions.empty()) {
            revisions.push_back(
                {{"status", "clean"},
                 {"note", "no anatomical, silhouette, or deformation failures detected"}});
        }

        double elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        J diag = {{"schema", "forge.review/1"},
                  {"mode", "review"},
                  {"gpu", faceFront.gpu},
                  {"files", files},
                  {"closeups_sheet", closeupsPath.string()},
                  {"motion_strip_sheet", motionStripPath.string()},
                  {"deformation_test",
                   {{"has_bio_entity", hasBioNode},
                    {"topology_locked_across_poses", topoLockedAcrossPoses},
                    {"canonical_vertices", canonV},
                    {"canonical_triangles", canonT},
                    {"max_pose_garment_penetration_m", maxPoseClothPen},
                    {"max_pose_hair_penetration_m", maxPoseHairPen}}},
                  {"actionable_revisions", revisions},
                  {"elapsed_ms", elapsed}};
        if (!refSection.empty()) {
            diag["reference_comparison"] = refSection;
        }
        std::ofstream df(out / "review_diagnostics.json");
        df << diag.dump(2) << '\n';
        return diag;
    }
}

J renderSheetCompareSuite(const RecipeResult& scene, const std::string& outDirectory) {
    @autoreleasepool {
        auto start = std::chrono::steady_clock::now();
        fs::path out = fs::absolute(outDirectory);
        fs::create_directories(out);

        std::string turnaroundPath, detailPath;
        const SheetFidelityReport* fidPtr = nullptr;
        for (const auto& outName : scene.outputs) {
            const auto& a = scene.assets.at(outName);
            if (!a.sheetTurnaroundPath.empty()) {
                turnaroundPath = a.sheetTurnaroundPath;
                detailPath = a.sheetDetailPath;
                fidPtr = a.sheetReport.get();
                break;
            }
        }

        std::vector<Mesh> parts;
        for (const auto& outName : scene.outputs) {
            parts.push_back(scene.assets.at(outName).mesh);
        }
        Metrics mb = inspect(combineDisjointMeshes(parts));
        double H = std::max(0.08, mb.maximum.y - mb.minimum.y);

        const int PW = 256, PH = 341;
        J files = J::array();

        // 1. Render 4-panel Studio Clay Turnaround matching ImageGen [Front | Left Profile | 3/4 |
        // Low-Angle 3/4] (Note: camera at {-1, 0, 0} puts forward -Z nose on LEFT of screen!)
        auto rFront =
            renderVolumetricFrame(scene, PW, PH, {0.0, 0.02, -1.0}, false, std::nullopt, true);
        auto rSideL =
            renderVolumetricFrame(scene, PW, PH, {-1.0, 0.02, 0.0}, false, std::nullopt, true);
        auto rTQ =
            renderVolumetricFrame(scene, PW, PH, {-0.55, 0.03, -0.83}, false, std::nullopt, true);
        auto rLow =
            renderVolumetricFrame(scene, PW, PH, {-0.50, -0.26, -0.82}, false, std::nullopt, true);

        auto blitRefSheetRow = [](CGContextRef ctx, const std::string& imgPath, int dstY, int w,
                                  int h) {
            if (imgPath.empty() || !fs::is_regular_file(imgPath)) {
                return;
            }
            auto url = CFURLCreateFromFileSystemRepresentation(
                nullptr, reinterpret_cast<const UInt8*>(imgPath.c_str()), imgPath.size(), false);
            auto src = CGImageSourceCreateWithURL(url, nullptr);
            CFRelease(url);
            if (!src) {
                return;
            }
            auto cg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
            CFRelease(src);
            if (!cg) {
                return;
            }
            CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
            // Note: CGBitmapContext origin is bottom-left!
            CGContextDrawImage(ctx, CGRectMake(0, dstY, w, h), cg);
            CGImageRelease(cg);
        };

        int sheetW = PW * 4;
        int sheetH = turnaroundPath.empty() ? (PH + 48) : (PH * 2 + 64);
        std::vector<uint8_t> turnBuf(size_t(sheetW * sheetH * 4), 255);
        auto sp = CGColorSpaceCreateDeviceRGB();
        auto ctx = CGBitmapContextCreate(turnBuf.data(), size_t(sheetW), size_t(sheetH), 8,
                                         size_t(sheetW * 4), sp,
                                         CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                             CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
        CGColorSpaceRelease(sp);
        CGContextSetRGBFillColor(ctx, 0.08, 0.09, 0.11, 1.0);
        CGContextFillRect(ctx, CGRectMake(0, 0, sheetW, sheetH));

        int renderRowTop = turnaroundPath.empty() ? 24 : (PH + 40);
        const std::array<const CinematicRenderOutput*, 4> turnCols = {&rFront, &rSideL, &rTQ,
                                                                      &rLow};
        for (int c = 0; c < 4; c++) {
            for (int r = 0; r < PH; r++) {
                std::copy_n(turnCols[size_t(c)]->beautyBGRA.data() + r * PW * 4, PW * 4,
                            turnBuf.data() + ((renderRowTop + r) * sheetW + c * PW) * 4);
            }
            // Thin dark divider matching ImageGen contact sheet aesthetic
            if (c > 0) {
                for (int r = 0; r < PH; r++) {
                    size_t di = size_t(((renderRowTop + r) * sheetW + c * PW) * 4);
                    turnBuf[di] = turnBuf[di + 1] = turnBuf[di + 2] = 75;
                }
            }
        }
        if (!turnaroundPath.empty()) {
            // Top strip in image space corresponds to CG Y = sheetH - 20 - PH
            blitRefSheetRow(ctx, turnaroundPath, sheetH - 20 - PH, sheetW, PH);
            drawLabel(ctx, 12, float(sheetH - 16),
                      "TOP: ImageGen Turnaround Reference Sheet | BOTTOM: Forge Reconstructed "
                      "Watertight 3D Sculpt (C++20 + Metal)");
        }
        std::ostringstream tFoot;
        tFoot << "Forge 0.8 Sheet-to-Sculpt Reconstruction";
        if (fidPtr) {
            tFoot << std::fixed << std::setprecision(3)
                  << " | FrontIoU=" << fidPtr->frontSilhouetteIoU
                  << " | SideIoU=" << fidPtr->sideSilhouetteIoU
                  << " | Watertight=" << (fidPtr->watertight ? "true" : "false")
                  << " | Tris=" << fidPtr->triangles;
        }
        drawLabel(ctx, 12, 6, tFoot.str());
        CGContextRelease(ctx);

        fs::path turnPath = out / "sheet_turnaround_compare.png";
        saveBGRAasPNG(turnPath, turnBuf.data(), sheetW, sheetH);
        files.push_back(turnPath.string());

        // 2. Render 4-panel Macro Details Comparison [Eyes | Profile Nose/Lips | 3/4 Jaw/Neck |
        // Ear]
        if (!detailPath.empty()) {
            Vec3 mid{(mb.minimum.x + mb.maximum.x) * 0.5, mb.minimum.y,
                     (mb.minimum.z + mb.maximum.z) * 0.5};
            auto boxAt = [](Vec3 c, double rx, double ry, double rz) -> std::pair<Vec3, Vec3> {
                return {{c.x - rx, c.y - ry, c.z - rz}, {c.x + rx, c.y + ry, c.z + rz}};
            };
            double depthZ = mb.maximum.z - mb.minimum.z;
            Vec3 eyesC{mid.x, mb.minimum.y + 0.645 * H, mb.minimum.z + 0.18 * depthZ};
            Vec3 noseC{mid.x, mb.minimum.y + 0.525 * H, mb.minimum.z + 0.24 * depthZ};
            Vec3 jawC{mid.x - 0.02 * H, mb.minimum.y + 0.365 * H, mb.minimum.z + 0.36 * depthZ};
            Vec3 earC{mb.minimum.x * 0.78, mb.minimum.y + 0.525 * H, mid.z + 0.025 * H};

            auto mEyes = renderVolumetricFrame(scene, PW, PH, {0.0, 0.0, -1.0}, false,
                                               boxAt(eyesC, 0.130 * H, 0.172 * H, 0.11 * H), true);
            auto mProf = renderVolumetricFrame(scene, PW, PH, {-1.0, 0.0, 0.0}, false,
                                               boxAt(noseC, 0.12 * H, 0.235 * H, 0.175 * H), true);
            auto mJaw = renderVolumetricFrame(scene, PW, PH, {-0.54, -0.04, -0.84}, false,
                                              boxAt(jawC, 0.165 * H, 0.220 * H, 0.165 * H), true);
            auto mEar = renderVolumetricFrame(scene, PW, PH, {-0.97, 0.01, 0.22}, false,
                                              boxAt(earC, 0.095 * H, 0.155 * H, 0.115 * H), true);

            int dH = PH * 2 + 64;
            std::vector<uint8_t> detBuf(size_t(sheetW * dH * 4), 255);
            auto sp2 = CGColorSpaceCreateDeviceRGB();
            auto ctx2 = CGBitmapContextCreate(detBuf.data(), size_t(sheetW), size_t(dH), 8,
                                              size_t(sheetW * 4), sp2,
                                              CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                                  CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
            CGColorSpaceRelease(sp2);
            CGContextSetRGBFillColor(ctx2, 0.08, 0.09, 0.11, 1.0);
            CGContextFillRect(ctx2, CGRectMake(0, 0, sheetW, dH));

            const std::array<const CinematicRenderOutput*, 4> detCols = {&mEyes, &mProf, &mJaw,
                                                                         &mEar};
            for (int c = 0; c < 4; c++) {
                for (int r = 0; r < PH; r++) {
                    std::copy_n(detCols[size_t(c)]->beautyBGRA.data() + r * PW * 4, PW * 4,
                                detBuf.data() + ((PH + 40 + r) * sheetW + c * PW) * 4);
                }
                if (c > 0) {
                    for (int r = 0; r < PH; r++) {
                        size_t di = size_t(((PH + 40 + r) * sheetW + c * PW) * 4);
                        detBuf[di] = detBuf[di + 1] = detBuf[di + 2] = 75;
                    }
                }
            }
            blitRefSheetRow(ctx2, detailPath, dH - 20 - PH, sheetW, PH);
            drawLabel(ctx2, 12, float(dH - 16),
                      "TOP: ImageGen Macro Detail Reference Sheet | BOTTOM: Forge Reconstructed 3D "
                      "Macro Geometry [Eyes | Nose/Lips | Jaw/Neck | Ear]");
            drawLabel(ctx2, 12, 6,
                      "Forge 0.8 Pure 3D Geometry Macro Inspection (Zero Normal Maps / Zero Baked "
                      "Textures)");
            CGContextRelease(ctx2);

            fs::path detOutPath = out / "sheet_details_compare.png";
            saveBGRAasPNG(detOutPath, detBuf.data(), sheetW, dH);
            files.push_back(detOutPath.string());
        }

        double elapsed =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        J outRep = {{"schema", "forge.sheet_compare/1"},
                    {"mode", "sheet_compare"},
                    {"gpu", rFront.gpu},
                    {"files", files},
                    {"turnaround_compare", turnPath.string()},
                    {"elapsed_ms", elapsed}};
        if (fidPtr) {
            outRep["fidelity"] = sheetFidelityToJSON(*fidPtr);
        }
        std::ofstream scf(out / "sheet_compare.json");
        scf << outRep.dump(2) << '\n';
        return outRep;
    }
}

} // namespace forge
