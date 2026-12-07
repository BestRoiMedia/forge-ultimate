#include "forge/Portable.hpp"
#include "forge/Baker.hpp"
#include "forge/StdLib.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <simd/simd.h>
#include <stdexcept>

namespace forge {
namespace fs = std::filesystem;
using J = nlohmann::json;

namespace {
struct UVBakeVertex {
    simd_float4 worldPos;
    simd_float4 worldNormalMat;
    simd_float4 worldTangent;
    simd_float2 uv;
    simd_float2 pad;
};

struct BakeMaterialGPU {
    simd_float4 albedoRough;  // rgb = albedo, w = roughness
    simd_float4 metalStyle;   // x = metallic, y = kind, z = grainScale, w = bumpAmp
    simd_float4 patinaWear;   // rgb = patinaColor, w = cavityPatina
    simd_float4 emissiveWear; // rgb = emissive, w = seamWear
};

struct BakeParamsGPU {
    uint32_t resolution;
    uint32_t aoSamples;
    float sceneDiag;
    uint32_t materialCount;
    uint32_t hasReprojectSource;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

static NSString* kBakeShaderSource = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct UVVert {
    float4 worldPos;
    float4 worldNormalMat;
    float4 worldTangent;
    float2 uv;
    float2 pad;
};

struct GBufferOut {
    float4 clipPos [[position]];
    float4 worldPos;
    float4 worldNormalMat;
    float4 worldTangent;
};

struct FragGBuffer {
    float4 pos [[color(0)]];
    float4 normMat [[color(1)]];
    float4 tanSign [[color(2)]];
};

vertex GBufferOut uv_gbuffer_vs(uint vid [[vertex_id]], const device UVVert* verts [[buffer(0)]]) {
    UVVert v = verts[vid];
    GBufferOut o;
    o.clipPos = float4(v.uv.x * 2.0f - 1.0f, 1.0f - v.uv.y * 2.0f, 0.5f, 1.0f);
    o.worldPos = float4(v.worldPos.xyz, 1.0f);
    o.worldNormalMat = v.worldNormalMat;
    o.worldTangent = v.worldTangent;
    return o;
}

fragment FragGBuffer uv_gbuffer_fs(GBufferOut in [[stage_in]]) {
    FragGBuffer f;
    f.pos = float4(in.worldPos.xyz, 1.0f);
    float3 n = normalize(in.worldNormalMat.xyz);
    if (!isfinite(n.x)) n = float3(0.0f, 1.0f, 0.0f);
    f.normMat = float4(n, in.worldNormalMat.w);
    float3 t = normalize(in.worldTangent.xyz);
    if (!isfinite(t.x)) t = float3(1.0f, 0.0f, 0.0f);
    f.tanSign = float4(t, in.worldTangent.w);
    return f;
}

struct BakeMat {
    float4 albedoRough;
    float4 metalStyle;
    float4 patinaWear;
    float4 emissiveWear;
};

struct BakeParams {
    uint resolution;
    uint aoSamples;
    float sceneDiag;
    uint materialCount;
    uint hasReprojectSource;
    uint pad0;
    uint pad1;
    uint pad2;
};

static float hash31(float3 p) {
    p = fract(p * float3(443.897f, 441.423f, 437.195f));
    p += dot(p, p.yzx + 19.19f);
    return fract((p.x + p.y) * p.z);
}

static float3 hash33(float3 p) {
    p = fract(p * float3(443.897f, 441.423f, 437.195f));
    p += dot(p, p.yxz + 19.19f);
    return fract((p.xxy + p.yxx) * p.zyx);
}

static float noise3D(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    f = f * f * (3.0f - 2.0f * f);
    float n000 = hash31(i + float3(0,0,0));
    float n100 = hash31(i + float3(1,0,0));
    float n010 = hash31(i + float3(0,1,0));
    float n110 = hash31(i + float3(1,1,0));
    float n001 = hash31(i + float3(0,0,1));
    float n101 = hash31(i + float3(1,0,1));
    float n011 = hash31(i + float3(0,1,1));
    float n111 = hash31(i + float3(1,1,1));
    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    float nxy0 = mix(nx00, nx10, f.y);
    float nxy1 = mix(nx01, nx11, f.y);
    return mix(nxy0, nxy1, f.z);
}

static float fbm3D(float3 p) {
    float v = 0.0f, amp = 0.5f;
    for (int i = 0; i < 4; i++) {
        v += amp * noise3D(p);
        p = p * 2.03f + float3(13.1f, 7.7f, 5.3f);
        amp *= 0.5f;
    }
    return v;
}

static float voronoi3D(float3 p) {
    float3 b = floor(p), f = fract(p);
    float best = 8.0f;
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float3 off = float3(float(i), float(j), float(k));
                float3 r = off - f + hash33(b + off);
                best = min(best, dot(r, r));
            }
        }
    }
    return sqrt(best);
}

static float proceduralHeight(float3 worldPos, int kind, float scale) {
    float3 q = worldPos * scale;
    if (kind == 1) {
        // Wood growth rings + longitudinal fibers along Y
        float radial = length(q.xz + 0.35f * fbm3D(q * 0.8f));
        float rings = 0.5f + 0.5f * sin(radial * 18.0f);
        float fibers = noise3D(float3(q.x * 24.0f, q.y * 3.0f, q.z * 24.0f));
        return mix(rings, fibers, 0.45f);
    }
    if (kind == 2) {
        // Brushed forged metal anisotropy + subtle hammer dimples
        float brush = noise3D(float3(q.x * 40.0f, q.y * 6.0f, q.z * 40.0f));
        float hammer = fbm3D(q * 3.5f);
        return mix(hammer, brush, 0.55f);
    }
    if (kind == 3) {
        // Stone strata + granular pitting
        float strata = fbm3D(float3(q.x * 2.0f, q.y * 6.0f, q.z * 2.0f));
        float grit = noise3D(q * 18.0f);
        return mix(strata, grit, 0.40f);
    }
    if (kind == 4) {
        // Woven silk / tatami warp & weft
        float wx = abs(fract(q.x * 28.0f) - 0.5f) * 2.0f;
        float wz = sin(q.z * 90.0f) * 0.5f + 0.5f;
        return mix(wx, wz, 0.65f);
    }
    if (kind == 7) {
        // Folded Damascus tamahagane wave layers
        float warp = fbm3D(q * 2.2f) * 4.5f;
        float waves = 0.5f + 0.5f * sin(q.y * 26.0f + q.x * 12.0f + warp * 6.2831f);
        return smoothstep(0.18f, 0.82f, waves);
    }
    if (kind == 8) {
        // Overlapping lamellar / dragon armor scales
        float row = floor(q.y * 8.0f);
        float2 st = float2(q.x * 8.0f + fract(row * 0.5f), fract(q.y * 8.0f));
        float2 cellUv = float2(fract(st.x) - 0.5f, st.y);
        float d = length(cellUv * float2(1.1f, 0.85f));
        return clamp(1.0f - smoothstep(0.25f, 0.62f, d), 0.0f, 1.0f) * (0.5f + 0.5f * st.y);
    }
    if (kind == 9) {
        // Hand-hammered Voronoi metal facets
        float cell = voronoi3D(q * 4.5f);
        return clamp(1.0f - cell * 0.85f, 0.0f, 1.0f);
    }
    if (kind == 10) {
        // Coursed ashlar stone blocks + recessed mortar joints
        float row = floor(q.y * 3.0f);
        float bx = fract(q.x * 1.6f + fract(row * 0.5f));
        float by = fract(q.y * 3.0f);
        float bz = fract(q.z * 1.6f + fract(row * 0.5f));
        float mortar = smoothstep(0.0f, 0.06f, min(min(bx, 1.0f - bx), min(bz, 1.0f - bz))) *
                       smoothstep(0.0f, 0.08f, min(by, 1.0f - by));
        return mortar * (0.72f + 0.28f * fbm3D(q * 6.0f));
    }
    if (kind == 11) {
        // Polished urushi lacquer (ultra-subtle micro-ripple)
        return 0.5f + 0.08f * fbm3D(q * 2.0f);
    }
    if (kind == 12) {
        // Epidermal Langer pores + subtle dermal micro-relief
        float pores = 1.0f - voronoi3D(worldPos * 880.0f);
        return 0.5f + (pores - 0.5f) * 0.25f + (fbm3D(worldPos * 65.0f) - 0.5f) * 0.12f;
    }
    if (kind == 13) {
        // Wet corneal tear film
        return 0.5f;
    }
    if (kind == 14) {
        // Anisotropic longitudinal hair cuticle striations
        return 0.5f + 0.42f * sin(worldPos.x * 420.0f + worldPos.z * 420.0f + fbm3D(worldPos * 18.0f) * 4.0f);
    }
    if (kind == 15) {
        // Worley cellular Voronoi F1 distance field
        return clamp(1.0f - voronoi3D(q * 6.0f), 0.0f, 1.0f);
    }
    if (kind == 16) {
        // Domain-warped directional wave bands
        float w = fbm3D(q * 2.5f) * 2.4f;
        return 0.5f + 0.5f * sin((q.x + q.y * 1.4f + q.z * 0.7f) * 16.0f + w * 6.2831f);
    }
    if (kind == 17) {
        // Staggered brick courses with bevelled mortar seams
        float row = floor(q.y * 6.0f);
        float bx = fract(q.x * 3.0f + fract(row * 0.5f));
        float by = fract(q.y * 6.0f);
        float bz = fract(q.z * 3.0f + fract(row * 0.5f));
        float mortar = smoothstep(0.0f, 0.08f, min(min(bx, 1.0f - bx), min(bz, 1.0f - bz))) *
                       smoothstep(0.0f, 0.10f, min(by, 1.0f - by));
        return mortar * (0.78f + 0.22f * noise3D(q * 12.0f));
    }
    if (kind == 18) {
        // Multi-octave fractional Brownian motion
        return fbm3D(q * 5.0f);
    }
    if (kind == 19) {
        // Musgrave ridged multifractal creases
        float sum = 0.0f, amp = 0.5f, freq = 3.5f;
        for (int o = 0; o < 4; o++) {
            float r = 1.0f - abs(noise3D(q * freq) * 2.0f - 1.0f);
            sum += amp * r * r;
            freq *= 2.07f;
            amp *= 0.5f;
        }
        return clamp(sum, 0.0f, 1.0f);
    }
    if (kind == 20) {
        // Smooth vertical + radial gradient ramp
        return clamp(0.5f + 0.5f * tanh(q.y * 1.5f), 0.0f, 1.0f);
    }
    if (kind == 21 || kind == 22) {
        // AO / pointiness micro-grain carrier (macro AO & curvature applied in kernel)
        return 0.5f + 0.18f * (fbm3D(q * 6.0f) - 0.5f);
    }
    return fbm3D(q * 4.0f);
}

static float2 hammersley(uint i, uint N) {
    uint bits = i;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    float rdi = float(bits) * 2.3283064365386963e-10f;
    return float2(float(i) / float(max(1u, N)), rdi);
}

kernel void raytrace_bake_kernel(
    texture2d<float, access::read> gPos [[texture(0)]],
    texture2d<float, access::read> gNorm [[texture(1)]],
    texture2d<float, access::read> gTan [[texture(2)]],
    texture2d<float, access::write> outAlbedo [[texture(3)]],
    texture2d<float, access::write> outNormal [[texture(4)]],
    texture2d<float, access::write> outORM [[texture(5)]],
    texture2d<uint, access::write> outMask [[texture(6)]],
    texture2d<float, access::write> outEmissive [[texture(7)]],
    texture2d<float, access::sample> srcAlbedoTex [[texture(8)]],
    primitive_acceleration_structure accel [[buffer(0)]],
    const device BakeMat* mats [[buffer(1)]],
    constant BakeParams& params [[buffer(2)]],
    primitive_acceleration_structure reprojAccel [[buffer(3)]],
    const device uint* reprojIdx [[buffer(4)]],
    const device float2* reprojUV [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= params.resolution || gid.y >= params.resolution) return;
    float4 posSample = gPos.read(gid);
    if (posSample.w < 0.5f) {
        outAlbedo.write(float4(0.0f), gid);
        outNormal.write(float4(0.5f, 0.5f, 1.0f, 0.0f), gid);
        outORM.write(float4(1.0f, 0.7f, 0.0f, 0.0f), gid);
        outMask.write(uint4(0u), gid);
        outEmissive.write(float4(0.0f, 0.0f, 0.0f, 1.0f), gid);
        return;
    }

    float3 P = posSample.xyz;
    float4 normSample = gNorm.read(gid);
    float3 N = normalize(normSample.xyz);
    uint matIdx = min(uint(normSample.w + 0.5f), max(1u, params.materialCount) - 1u);
    BakeMat mat = mats[matIdx];

    float4 tanSample = gTan.read(gid);
    float3 T = normalize(tanSample.xyz - N * dot(N, tanSample.xyz));
    if (!isfinite(T.x) || length(T) < 1e-4f) {
        float3 up = abs(N.x) > 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
        T = normalize(cross(up, N));
    }
    float3 B = cross(N, T) * (tanSample.w < 0.0f ? -1.0f : 1.0f);

    // Hardware-raytraced cosine-weighted Ambient Occlusion
    intersector<triangle_data> inter;
    inter.accept_any_intersection(true);
    float bias = max(1e-4f, params.sceneDiag * 8e-4f);
    float maxAoDist = max(0.08f, params.sceneDiag * 0.45f);
    float rotJitter = hash31(float3(float(gid.x), float(gid.y), 1.0f)) * 6.2831853f;

    uint occluded = 0u;
    for (uint s = 0u; s < params.aoSamples; s++) {
        float2 xi = hammersley(s, params.aoSamples);
        float phi = 6.2831853f * xi.x + rotJitter;
        float cosTheta = sqrt(max(0.0f, 1.0f - xi.y));
        float sinTheta = sqrt(xi.y);
        float3 localDir = float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
        float3 worldDir = normalize(T * localDir.x + B * localDir.y + N * localDir.z);

        ray r;
        r.origin = P + N * bias;
        r.direction = worldDir;
        r.min_distance = bias * 0.5f;
        r.max_distance = maxAoDist;
        auto hit = inter.intersect(r, accel);
        if (hit.type != intersection_type::none) {
            occluded++;
        }
    }
    float ao = 1.0f - (float(occluded) / float(max(1u, params.aoSamples)));

    // Raytraced convex bevel / seam wear probe (4 grazing rays slightly behind tangent plane)
    float wearMask = 0.0f;
    float seamStrength = mat.emissiveWear.w;
    if (seamStrength > 0.001f) {
        float stepR = max(0.003f, params.sceneDiag * 0.012f);
        const float2 dirs[4] = {float2(1, 0), float2(-1, 0), float2(0, 1), float2(0, -1)};
        uint misses = 0u;
        for (int k = 0; k < 4; k++) {
            float3 probeOrigin = P + (T * dirs[k].x + B * dirs[k].y) * stepR + N * (stepR * 0.6f);
            ray pr;
            pr.origin = probeOrigin;
            pr.direction = -N;
            pr.min_distance = 1e-4f;
            pr.max_distance = stepR * 1.15f;
            if (inter.intersect(pr, accel).type == intersection_type::none) {
                misses++;
            }
        }
        wearMask = (float(misses) * 0.25f) * seamStrength;
    }

    // 3D seamless procedural grain & MikkTSpace normal perturbation
    int kind = int(mat.metalStyle.y + 0.5f);
    float gScale = mat.metalStyle.z;
    float bumpAmp = mat.metalStyle.w;
    float eps = 0.0025f;
    float h0 = proceduralHeight(P, kind, gScale);
    float hT = proceduralHeight(P + T * eps, kind, gScale);
    float hB = proceduralHeight(P + B * eps, kind, gScale);
    float dHdU = (hT - h0) / eps;
    float dHdV = (hB - h0) / eps;
    float3 tsNorm = normalize(float3(-dHdU * bumpAmp, -dHdV * bumpAmp, 1.0f));

    // Base linear albedo (procedural substrate OR closest-hit GPU re-projection from external GLB)
    if (kind == 21) {
        h0 = clamp(ao * (0.85f + 0.30f * h0), 0.0f, 1.0f);
    } else if (kind == 22) {
        h0 = clamp(0.5f + 0.5f * (wearMask - (1.0f - ao) * 0.65f), 0.0f, 1.0f);
    }
    float3 linearAlbedo = mat.albedoRough.xyz * (0.84f + 0.30f * h0);
    if (params.hasReprojectSource != 0u) {
        intersector<triangle_data> closestInter;
        closestInter.accept_any_intersection(false);
        float maxSnap = max(0.02f, params.sceneDiag * 0.08f);
        ray rIn;
        rIn.origin = P + N * (maxSnap * 0.5f);
        rIn.direction = -N;
        rIn.min_distance = 0.0f;
        rIn.max_distance = maxSnap;
        auto hit = closestInter.intersect(rIn, reprojAccel);
        if (hit.type == intersection_type::none) {
            ray rOut;
            rOut.origin = P - N * (maxSnap * 0.5f);
            rOut.direction = N;
            rOut.min_distance = 0.0f;
            rOut.max_distance = maxSnap;
            hit = closestInter.intersect(rOut, reprojAccel);
        }
        if (hit.type != intersection_type::none) {
            uint tri = hit.primitive_id;
            uint i0 = reprojIdx[tri * 3u + 0u];
            uint i1 = reprojIdx[tri * 3u + 1u];
            uint i2 = reprojIdx[tri * 3u + 2u];
            float2 bc = hit.triangle_barycentric_coord;
            float w0 = 1.0f - bc.x - bc.y;
            float2 srcUv = reprojUV[i0] * w0 + reprojUV[i1] * bc.x + reprojUV[i2] * bc.y;
            constexpr sampler linSamp(coord::normalized, address::repeat, filter::linear);
            float3 srgbSample = srcAlbedoTex.sample(linSamp, srcUv).xyz;
            // Convert sRGB to linear and calibrate PBR dielectric range [0.03, 0.88]
            linearAlbedo = clamp(pow(max(srgbSample, float3(0.0f)), float3(2.2f)), 0.03f, 0.88f);
        }
    }

    // Apply cavity patina (crevice moss/soot/verdigris) and convex edge seam wear
    float patinaFactor = clamp((1.0f - ao) * mat.patinaWear.w * 1.45f, 0.0f, 0.85f);
    linearAlbedo = mix(linearAlbedo, mat.patinaWear.xyz, patinaFactor);
    linearAlbedo = mix(linearAlbedo, clamp(linearAlbedo * 1.38f + 0.05f, 0.0f, 0.92f),
                       clamp(wearMask, 0.0f, 0.75f));

    float3 baseCol = clamp(linearAlbedo * mix(0.68f, 1.0f, ao), 0.0f, 1.0f);
    float3 srgbCol = pow(baseCol, float3(1.0f / 2.2f));
    float rough = clamp(mat.albedoRough.w + (h0 - 0.5f) * 0.10f + (1.0f - ao) * 0.14f +
                        patinaFactor * 0.22f - wearMask * 0.16f, 0.04f, 1.0f);
    if (kind == 7) {
        // Damascus differential acid-etch contrast in roughness
        rough = clamp(rough + (h0 - 0.5f) * 0.18f, 0.06f, 0.95f);
    }
    float metal = clamp(mat.metalStyle.x * (1.0f - patinaFactor * 0.7f), 0.0f, 1.0f);

    outAlbedo.write(float4(srgbCol, 1.0f), gid);
    outNormal.write(float4(tsNorm * 0.5f + 0.5f, 1.0f), gid);
    outORM.write(float4(ao, rough, metal, 1.0f), gid);
    outMask.write(uint4(1u), gid);
    float3 srgbEmissive = pow(clamp(mat.emissiveWear.xyz, 0.0f, 1.0f), float3(1.0f / 2.2f));
    outEmissive.write(float4(srgbEmissive, 1.0f), gid);
}

kernel void dilate_gutter_kernel(
    texture2d<float, access::read> inAlbedo [[texture(0)]],
    texture2d<float, access::read> inNormal [[texture(1)]],
    texture2d<float, access::read> inORM [[texture(2)]],
    texture2d<uint, access::read> inMask [[texture(3)]],
    texture2d<float, access::write> outAlbedo [[texture(4)]],
    texture2d<float, access::write> outNormal [[texture(5)]],
    texture2d<float, access::write> outORM [[texture(6)]],
    texture2d<uint, access::write> outMask [[texture(7)]],
    texture2d<float, access::read> inEmissive [[texture(8)]],
    texture2d<float, access::write> outEmissive [[texture(9)]],
    constant uint& res [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= res || gid.y >= res) return;
    if (inMask.read(gid).x != 0u) {
        outAlbedo.write(inAlbedo.read(gid), gid);
        outNormal.write(inNormal.read(gid), gid);
        outORM.write(inORM.read(gid), gid);
        outMask.write(uint4(1u), gid);
        outEmissive.write(inEmissive.read(gid), gid);
        return;
    }
    float4 sumA = float4(0.0f), sumN = float4(0.0f), sumO = float4(0.0f), sumE = float4(0.0f);
    float count = 0.0f;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            int nx = int(gid.x) + dx, ny = int(gid.y) + dy;
            if (nx < 0 || ny < 0 || nx >= int(res) || ny >= int(res)) continue;
            uint2 np = uint2(uint(nx), uint(ny));
            if (inMask.read(np).x != 0u) {
                float w = (dx == 0 || dy == 0) ? 1.0f : 0.7f;
                sumA += inAlbedo.read(np) * w;
                sumN += inNormal.read(np) * w;
                sumO += inORM.read(np) * w;
                sumE += inEmissive.read(np) * w;
                count += w;
            }
        }
    }
    if (count > 0.0f) {
        outAlbedo.write(float4((sumA / count).xyz, 1.0f), gid);
        float3 nn = normalize((sumN / count).xyz * 2.0f - 1.0f) * 0.5f + 0.5f;
        outNormal.write(float4(nn, 1.0f), gid);
        outORM.write(float4((sumO / count).xyz, 1.0f), gid);
        outMask.write(uint4(1u), gid);
        outEmissive.write(float4((sumE / count).xyz, 1.0f), gid);
    } else {
        outAlbedo.write(inAlbedo.read(gid), gid);
        outNormal.write(inNormal.read(gid), gid);
        outORM.write(inORM.read(gid), gid);
        outMask.write(uint4(0u), gid);
        outEmissive.write(inEmissive.read(gid), gid);
    }
}
)MSL";

static std::vector<uint8_t> encodeBGRAtoPNGBytes(const uint8_t* bgra, int width, int height,
                                                 const fs::path& savePath) {
    auto space = CGColorSpaceCreateDeviceRGB();
    auto context = CGBitmapContextCreate(
        const_cast<uint8_t*>(bgra), size_t(width), size_t(height), 8, size_t(width * 4), space,
        CGBitmapInfo(kCGBitmapByteOrder32Little) | CGBitmapInfo(kCGImageAlphaNoneSkipFirst));
    CGColorSpaceRelease(space);
    if (!context) {
        throw std::runtime_error("cannot create baker PNG context");
    }
    auto image = CGBitmapContextCreateImage(context);
    CFMutableDataRef data = CFDataCreateMutable(nullptr, 0);
    auto memDest = CGImageDestinationCreateWithData(data, CFSTR("public.png"), 1, nullptr);
    CGImageDestinationAddImage(memDest, image, nullptr);
    bool ok = CGImageDestinationFinalize(memDest);
    CFRelease(memDest);
    if (!ok) {
        CFRelease(data);
        CGImageRelease(image);
        CGContextRelease(context);
        throw std::runtime_error("baker PNG encode failed");
    }
    const UInt8* ptr = CFDataGetBytePtr(data);
    CFIndex len = CFDataGetLength(data);
    std::vector<uint8_t> pngBytes(ptr, ptr + len);
    CFRelease(data);
    CGImageRelease(image);
    CGContextRelease(context);

    if (!savePath.empty()) {
        if (savePath.has_parent_path()) {
            fs::create_directories(savePath.parent_path());
        }
        auto tmp = savePath;
        tmp += ".pending";
        std::ofstream f(tmp, std::ios::binary);
        f.write(reinterpret_cast<const char*>(pngBytes.data()), std::streamsize(pngBytes.size()));
        f.close();
        if (!f) {
            throw std::runtime_error("failed writing baked PNG: " + savePath.string());
        }
        forge::renameReplacing(tmp, savePath);
    }
    return pngBytes;
}

static id<MTLTexture> decodeSourceImageToTexture(id<MTLDevice> device,
                                                 const std::vector<uint8_t>& encodedBytes) {
    if (!encodedBytes.empty()) {
        CFDataRef cfData = CFDataCreate(nullptr, encodedBytes.data(), CFIndex(encodedBytes.size()));
        CGImageSourceRef src = CGImageSourceCreateWithData(cfData, nullptr);
        CFRelease(cfData);
        if (src) {
            CGImageRef cgImg = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
            CFRelease(src);
            if (cgImg) {
                size_t w = std::max<size_t>(1, CGImageGetWidth(cgImg));
                size_t h = std::max<size_t>(1, CGImageGetHeight(cgImg));
                std::vector<uint8_t> rgba(w * h * 4, 255);
                auto space = CGColorSpaceCreateDeviceRGB();
                auto ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, space,
                                                 CGBitmapInfo(kCGImageAlphaPremultipliedLast) |
                                                     CGBitmapInfo(kCGBitmapByteOrder32Big));
                CGColorSpaceRelease(space);
                // Flip vertically to match glTF top-left UV origin (v = 0 at top)
                CGContextTranslateCTM(ctx, 0, CGFloat(h));
                CGContextScaleCTM(ctx, 1.0, -1.0);
                CGContextDrawImage(ctx, CGRectMake(0, 0, CGFloat(w), CGFloat(h)), cgImg);
                CGContextRelease(ctx);
                CGImageRelease(cgImg);

                auto* td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:w
                                                height:h
                                             mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModeShared;
                id<MTLTexture> tex = [device newTextureWithDescriptor:td];
                [tex replaceRegion:MTLRegionMake2D(0, 0, w, h)
                       mipmapLevel:0
                         withBytes:rgba.data()
                       bytesPerRow:w * 4];
                return tex;
            }
        }
    }
    // 1x1 neutral fallback texture
    auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                  width:1
                                                                 height:1
                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [device newTextureWithDescriptor:td];
    const uint8_t white[4] = {200, 200, 200, 255};
    [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:white bytesPerRow:4];
    return tex;
}

static BakeMaterialGPU
materialToGPU(const std::string& matName,
              const std::map<std::string, LayeredMaterialDef>& customMaterials,
              bool& outHasEmissive) {
    MaterialSpec spec = resolveEffectiveMaterial(matName, customMaterials);
    float kind = float(patternKindCode("auto", spec.surfaceCategory));
    float scale = 5.0f, bump = 0.014f;
    if (spec.surfaceCategory == "wood") {
        scale = 6.0f;
        bump = 0.018f;
    } else if (spec.surfaceCategory == "metal") {
        scale = 8.0f;
        bump = 0.008f;
    } else if (spec.surfaceCategory == "stone" || spec.surfaceCategory == "mineral") {
        scale = 5.0f;
        bump = 0.024f;
    } else if (spec.surfaceCategory == "woven") {
        scale = 4.0f;
        bump = 0.020f;
    }
    simd_float3 patinaCol{0.12f, 0.14f, 0.11f};
    float cavityPatina = 0.08f;
    float seamWear = 0.05f;
    simd_float3 emissive{0.0f, 0.0f, 0.0f};

    if (auto it = customMaterials.find(matName); it != customMaterials.end()) {
        const auto& d = it->second;
        kind = float(patternKindCode(d.pattern, spec.surfaceCategory));
        scale = d.scale;
        bump = d.bump;
        seamWear = d.seamWear;
        cavityPatina = d.cavityPatina;
        patinaCol = {d.patinaColor[0], d.patinaColor[1], d.patinaColor[2]};
        emissive = {d.emissive[0], d.emissive[1], d.emissive[2]};
        if (d.emissive[0] > 1e-4f || d.emissive[1] > 1e-4f || d.emissive[2] > 1e-4f) {
            outHasEmissive = true;
        }
    }
    return {{spec.albedo[0], spec.albedo[1], spec.albedo[2], spec.roughness},
            {spec.metallic, kind, scale, bump},
            {patinaCol.x, patinaCol.y, patinaCol.z, cavityPatina},
            {emissive.x, emissive.y, emissive.z, seamWear}};
}
} // namespace

uint32_t effectiveBakeResolution(const Mesh& mesh, uint32_t requested, double texelDensityPxPerM) {
    if (requested == 0)
        return computeAutoBakeResolution(mesh, texelDensityPxPerM, 512, 4096);
    return std::clamp<uint32_t>(requested, 128, 4096);
}

BakedTextures bakeRaytracedPBR(const UnwrappedMesh& unwrapped, const Mesh& occluderScene,
                               const std::string& outDirectory, uint32_t resolution, int aoSamples,
                               const std::map<std::string, LayeredMaterialDef>& customMaterials,
                               const SourceTexturedMesh* reprojectSource,
                               double texelDensityPxPerM) {
    @autoreleasepool {
        auto startTime = std::chrono::steady_clock::now();
        if (unwrapped.positions.empty() || unwrapped.triangles.empty() ||
            occluderScene.positions.empty() || occluderScene.triangles.empty()) {
            throw std::invalid_argument("cannot bake empty geometry");
        }
        bool autoSized = (resolution == 0);
        resolution = effectiveBakeResolution(occluderScene, resolution, texelDensityPxPerM);
        aoSamples = std::clamp(aoSamples, 8, 256);

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !device.supportsRaytracing) {
            throw std::runtime_error("Metal hardware raytracing is required for PBR baking");
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];

        NSError* error = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [device newLibraryWithSource:kBakeShaderSource
                                                  options:opts
                                                    error:&error];
        if (!lib) {
            throw std::runtime_error(std::string("Metal baker shader compile failed: ") +
                                     ((error && error.localizedDescription.UTF8String)
                                          ? error.localizedDescription.UTF8String
                                          : "unknown error"));
        }

        // 1. Build hardware raytracing BVH over occluderScene
        std::vector<simd_float3> bvhVerts(occluderScene.positions.size());
        simd_float3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
        for (size_t i = 0; i < occluderScene.positions.size(); i++) {
            const auto& p = occluderScene.positions[i];
            simd_float3 gp{float(p.x), float(p.y), float(p.z)};
            bvhVerts[i] = gp;
            lo = simd_min(lo, gp);
            hi = simd_max(hi, gp);
        }
        float sceneDiag = std::max(0.2f, simd_length(hi - lo));

        id<MTLBuffer> bvhVertBuf = [device newBufferWithBytes:bvhVerts.data()
                                                       length:bvhVerts.size() * sizeof(simd_float3)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bvhIdxBuf =
            [device newBufferWithBytes:occluderScene.triangles.data()
                                length:occluderScene.triangles.size() * sizeof(uint32_t)
                               options:MTLResourceStorageModeShared];

        auto* geomDesc = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geomDesc.vertexBuffer = bvhVertBuf;
        geomDesc.vertexStride = sizeof(simd_float3);
        geomDesc.vertexFormat = MTLAttributeFormatFloat3;
        geomDesc.indexBuffer = bvhIdxBuf;
        geomDesc.indexType = MTLIndexTypeUInt32;
        geomDesc.triangleCount = occluderScene.triangles.size() / 3;
        geomDesc.opaque = YES;

        auto* accelDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        accelDesc.geometryDescriptors = @[ geomDesc ];

        MTLAccelerationStructureSizes accelSizes =
            [device accelerationStructureSizesWithDescriptor:accelDesc];
        id<MTLAccelerationStructure> accel =
            [device newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
        id<MTLBuffer> scratch =
            [device newBufferWithLength:std::max<NSUInteger>(1, accelSizes.buildScratchBufferSize)
                                options:MTLResourceStorageModePrivate];

        // Optional external GLB source BVH + texture for GPU UV re-projection
        bool useReproj = (reprojectSource != nullptr && reprojectSource->hasTexture());
        std::vector<simd_float3> repPos;
        std::vector<uint32_t> repIdx;
        std::vector<simd_float2> repUV;
        if (useReproj) {
            repPos.resize(reprojectSource->positions.size());
            for (size_t i = 0; i < reprojectSource->positions.size(); i++) {
                const auto& p = reprojectSource->positions[i];
                repPos[i] = {float(p.x), float(p.y), float(p.z)};
            }
            repIdx = reprojectSource->indices;
            repUV.resize(reprojectSource->uvs.size());
            for (size_t i = 0; i < reprojectSource->uvs.size(); i++) {
                repUV[i] = {reprojectSource->uvs[i][0], reprojectSource->uvs[i][1]};
            }
        } else {
            repPos = {simd_float3{0, -1000, 0}, simd_float3{0.01f, -1000, 0},
                      simd_float3{0, -1000, 0.01f}};
            repIdx = {0, 1, 2};
            repUV = {simd_float2{0, 0}, simd_float2{1, 0}, simd_float2{0, 1}};
        }

        id<MTLBuffer> repVertBuf = [device newBufferWithBytes:repPos.data()
                                                       length:repPos.size() * sizeof(simd_float3)
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> repIdxBuf = [device newBufferWithBytes:repIdx.data()
                                                      length:repIdx.size() * sizeof(uint32_t)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> repUVBuf = [device newBufferWithBytes:repUV.data()
                                                     length:repUV.size() * sizeof(simd_float2)
                                                    options:MTLResourceStorageModeShared];
        auto* repGeomDesc = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        repGeomDesc.vertexBuffer = repVertBuf;
        repGeomDesc.vertexStride = sizeof(simd_float3);
        repGeomDesc.vertexFormat = MTLAttributeFormatFloat3;
        repGeomDesc.indexBuffer = repIdxBuf;
        repGeomDesc.indexType = MTLIndexTypeUInt32;
        repGeomDesc.triangleCount = repIdx.size() / 3;
        repGeomDesc.opaque = YES;
        auto* repAccelDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        repAccelDesc.geometryDescriptors = @[ repGeomDesc ];
        auto repSizes = [device accelerationStructureSizesWithDescriptor:repAccelDesc];
        id<MTLAccelerationStructure> repAccel =
            [device newAccelerationStructureWithSize:repSizes.accelerationStructureSize];
        id<MTLBuffer> repScratch =
            [device newBufferWithLength:std::max<NSUInteger>(1, repSizes.buildScratchBufferSize)
                                options:MTLResourceStorageModePrivate];
        id<MTLTexture> srcAlbedoTex = decodeSourceImageToTexture(
            device, useReproj ? reprojectSource->encodedImageBytes : std::vector<uint8_t>{});

        // 2. Prepare UV-space G-Buffer vertex buffer & material palette
        std::map<std::string, uint32_t> matIndexMap;
        std::vector<BakeMaterialGPU> gpuMats;
        bool hasAnyEmissive = false;
        auto getMatId = [&](const std::string& name) -> uint32_t {
            auto it = matIndexMap.find(name);
            if (it != matIndexMap.end()) {
                return it->second;
            }
            uint32_t idx = uint32_t(gpuMats.size());
            matIndexMap[name] = idx;
            gpuMats.push_back(materialToGPU(name, customMaterials, hasAnyEmissive));
            return idx;
        };

        size_t numFaces = unwrapped.triangles.size() / 3;
        std::vector<UVBakeVertex> uvVerts;
        uvVerts.reserve(unwrapped.triangles.size());
        for (size_t f = 0; f < numFaces; f++) {
            std::string matName =
                f < unwrapped.faceMaterials.size() ? unwrapped.faceMaterials[f] : "unassigned";
            float matIdF = float(getMatId(matName));
            for (int k = 0; k < 3; k++) {
                uint32_t vi = unwrapped.triangles[f * 3 + k];
                const auto& pos = unwrapped.positions[vi];
                const auto& nrm = unwrapped.normals[vi];
                const auto& tan = unwrapped.tangents[vi];
                const auto& uv = unwrapped.uvs[vi];
                uvVerts.push_back({{float(pos.x), float(pos.y), float(pos.z), 1.0f},
                                   {float(nrm.x), float(nrm.y), float(nrm.z), matIdF},
                                   {tan[0], tan[1], tan[2], tan[3]},
                                   {uv[0], uv[1]},
                                   {0.0f, 0.0f}});
            }
        }
        if (gpuMats.empty()) {
            gpuMats.push_back(materialToGPU("unassigned", customMaterials, hasAnyEmissive));
        }

        id<MTLBuffer> uvVertBuf = [device newBufferWithBytes:uvVerts.data()
                                                      length:uvVerts.size() * sizeof(UVBakeVertex)
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> matBuf = [device newBufferWithBytes:gpuMats.data()
                                                   length:gpuMats.size() * sizeof(BakeMaterialGPU)
                                                  options:MTLResourceStorageModeShared];

        auto makeTex = [&](MTLPixelFormat fmt, MTLTextureUsage usage) -> id<MTLTexture> {
            auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                          width:resolution
                                                                         height:resolution
                                                                      mipmapped:NO];
            td.usage = usage;
            td.storageMode = MTLStorageModeShared;
            return [device newTextureWithDescriptor:td];
        };

        MTLTextureUsage gbufUsage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> gPos = makeTex(MTLPixelFormatRGBA32Float, gbufUsage);
        id<MTLTexture> gNorm = makeTex(MTLPixelFormatRGBA32Float, gbufUsage);
        id<MTLTexture> gTan = makeTex(MTLPixelFormatRGBA32Float, gbufUsage);

        MTLTextureUsage pingPongUsage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        id<MTLTexture> albedoA = makeTex(MTLPixelFormatBGRA8Unorm, pingPongUsage);
        id<MTLTexture> normalA = makeTex(MTLPixelFormatBGRA8Unorm, pingPongUsage);
        id<MTLTexture> ormA = makeTex(MTLPixelFormatBGRA8Unorm, pingPongUsage);
        id<MTLTexture> maskA = makeTex(MTLPixelFormatR32Uint, pingPongUsage);
        id<MTLTexture> emissiveA = makeTex(MTLPixelFormatBGRA8Unorm, pingPongUsage);

        id<MTLTexture> albedoB = makeTex(MTLPixelFormatBGRA8Unorm, pingPongUsage);
        id<MTLTexture> normalB = makeTex(MTLPixelFormatBGRA8Unorm, pingPongUsage);
        id<MTLTexture> ormB = makeTex(MTLPixelFormatBGRA8Unorm, pingPongUsage);
        id<MTLTexture> maskB = makeTex(MTLPixelFormatR32Uint, pingPongUsage);
        id<MTLTexture> emissiveB = makeTex(MTLPixelFormatBGRA8Unorm, pingPongUsage);

        auto* rpDesc = [MTLRenderPipelineDescriptor new];
        rpDesc.vertexFunction = [lib newFunctionWithName:@"uv_gbuffer_vs"];
        rpDesc.fragmentFunction = [lib newFunctionWithName:@"uv_gbuffer_fs"];
        rpDesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
        rpDesc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Float;
        rpDesc.colorAttachments[2].pixelFormat = MTLPixelFormatRGBA32Float;
        id<MTLRenderPipelineState> gbufPipe = [device newRenderPipelineStateWithDescriptor:rpDesc
                                                                                     error:&error];
        if (!gbufPipe) {
            throw std::runtime_error("failed creating UV G-Buffer pipeline");
        }

        id<MTLComputePipelineState> bakePipe = [device
            newComputePipelineStateWithFunction:[lib newFunctionWithName:@"raytrace_bake_kernel"]
                                          error:&error];
        id<MTLComputePipelineState> dilatePipe = [device
            newComputePipelineStateWithFunction:[lib newFunctionWithName:@"dilate_gutter_kernel"]
                                          error:&error];
        if (!bakePipe || !dilatePipe) {
            throw std::runtime_error("failed creating Metal raytracing bake compute pipeline");
        }

        id<MTLCommandBuffer> cmd = [queue commandBuffer];

        id<MTLAccelerationStructureCommandEncoder> asEnc =
            [cmd accelerationStructureCommandEncoder];
        [asEnc buildAccelerationStructure:accel
                               descriptor:accelDesc
                            scratchBuffer:scratch
                      scratchBufferOffset:0];
        [asEnc buildAccelerationStructure:repAccel
                               descriptor:repAccelDesc
                            scratchBuffer:repScratch
                      scratchBufferOffset:0];
        [asEnc endEncoding];

        auto* pass = [MTLRenderPassDescriptor new];
        id<MTLTexture> gTargets[3] = {gPos, gNorm, gTan};
        for (int i = 0; i < 3; i++) {
            pass.colorAttachments[i].texture = gTargets[i];
            pass.colorAttachments[i].loadAction = MTLLoadActionClear;
            pass.colorAttachments[i].storeAction = MTLStoreActionStore;
            pass.colorAttachments[i].clearColor = MTLClearColorMake(0, 0, 0, 0);
        }
        id<MTLRenderCommandEncoder> rEnc = [cmd renderCommandEncoderWithDescriptor:pass];
        [rEnc setCullMode:MTLCullModeNone];
        [rEnc setRenderPipelineState:gbufPipe];
        [rEnc setVertexBuffer:uvVertBuf offset:0 atIndex:0];
        [rEnc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:uvVerts.size()];
        [rEnc endEncoding];

        BakeParamsGPU params{resolution,
                             uint32_t(aoSamples),
                             sceneDiag,
                             uint32_t(gpuMats.size()),
                             useReproj ? 1u : 0u,
                             0u,
                             0u,
                             0u};
        MTLSize group = MTLSizeMake(16, 16, 1);
        MTLSize groups = MTLSizeMake((resolution + 15) / 16, (resolution + 15) / 16, 1);

        id<MTLComputeCommandEncoder> cEnc = [cmd computeCommandEncoder];
        [cEnc useResource:bvhVertBuf usage:MTLResourceUsageRead];
        [cEnc useResource:bvhIdxBuf usage:MTLResourceUsageRead];
        [cEnc useResource:repVertBuf usage:MTLResourceUsageRead];
        [cEnc useResource:repIdxBuf usage:MTLResourceUsageRead];
        [cEnc setComputePipelineState:bakePipe];
        [cEnc setTexture:gPos atIndex:0];
        [cEnc setTexture:gNorm atIndex:1];
        [cEnc setTexture:gTan atIndex:2];
        [cEnc setTexture:albedoA atIndex:3];
        [cEnc setTexture:normalA atIndex:4];
        [cEnc setTexture:ormA atIndex:5];
        [cEnc setTexture:maskA atIndex:6];
        [cEnc setTexture:emissiveA atIndex:7];
        [cEnc setTexture:srcAlbedoTex atIndex:8];
        [cEnc setAccelerationStructure:accel atBufferIndex:0];
        [cEnc setBuffer:matBuf offset:0 atIndex:1];
        [cEnc setBytes:&params length:sizeof(params) atIndex:2];
        [cEnc setAccelerationStructure:repAccel atBufferIndex:3];
        [cEnc setBuffer:repIdxBuf offset:0 atIndex:4];
        [cEnc setBuffer:repUVBuf offset:0 atIndex:5];
        [cEnc dispatchThreadgroups:groups threadsPerThreadgroup:group];

        // 8 iterations of gutter dilation (even count -> final result lands in *A textures)
        [cEnc setComputePipelineState:dilatePipe];
        [cEnc setBytes:&resolution length:sizeof(resolution) atIndex:0];
        for (int iter = 0; iter < 8; iter++) {
            bool even = (iter % 2 == 0);
            [cEnc setTexture:even ? albedoA : albedoB atIndex:0];
            [cEnc setTexture:even ? normalA : normalB atIndex:1];
            [cEnc setTexture:even ? ormA : ormB atIndex:2];
            [cEnc setTexture:even ? maskA : maskB atIndex:3];
            [cEnc setTexture:even ? albedoB : albedoA atIndex:4];
            [cEnc setTexture:even ? normalB : normalA atIndex:5];
            [cEnc setTexture:even ? ormB : ormA atIndex:6];
            [cEnc setTexture:even ? maskB : maskA atIndex:7];
            [cEnc setTexture:even ? emissiveA : emissiveB atIndex:8];
            [cEnc setTexture:even ? emissiveB : emissiveA atIndex:9];
            [cEnc dispatchThreadgroups:groups threadsPerThreadgroup:group];
        }
        [cEnc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status == MTLCommandBufferStatusError) {
            throw std::runtime_error("Metal hardware raytracing PBR bake execution failed");
        }

        size_t byteCount = size_t(resolution) * size_t(resolution) * 4;
        std::vector<uint8_t> rawAlbedo(byteCount), rawNormal(byteCount), rawORM(byteCount);
        MTLRegion region = MTLRegionMake2D(0, 0, resolution, resolution);
        [albedoA getBytes:rawAlbedo.data()
              bytesPerRow:resolution * 4
               fromRegion:region
              mipmapLevel:0];
        [normalA getBytes:rawNormal.data()
              bytesPerRow:resolution * 4
               fromRegion:region
              mipmapLevel:0];
        [ormA getBytes:rawORM.data() bytesPerRow:resolution * 4 fromRegion:region mipmapLevel:0];

        std::vector<uint32_t> rawMask(size_t(resolution) * size_t(resolution));
        [maskA getBytes:rawMask.data()
            bytesPerRow:resolution * sizeof(uint32_t)
             fromRegion:region
            mipmapLevel:0];
        double aoAccum = 0.0;
        size_t activeCount = 0;
        for (size_t i = 0; i < rawMask.size(); i++) {
            if (rawMask[i] != 0u) {
                aoAccum += double(rawORM[i * 4 + 2]) / 255.0;
                activeCount++;
            }
        }
        double meanAO = activeCount > 0 ? aoAccum / double(activeCount) : 1.0;

        fs::path outDir = outDirectory.empty() ? fs::path{} : fs::absolute(outDirectory);
        fs::path albedoFile = outDir.empty() ? fs::path{} : (outDir / "baseColor.png");
        fs::path normalFile = outDir.empty() ? fs::path{} : (outDir / "normal.png");
        fs::path ormFile = outDir.empty() ? fs::path{} : (outDir / "orm.png");

        BakedTextures out;
        out.resolution = resolution;
        out.baseColorPath = albedoFile.string();
        out.normalPath = normalFile.string();
        out.ormPath = ormFile.string();
        out.baseColorPNG =
            encodeBGRAtoPNGBytes(rawAlbedo.data(), int(resolution), int(resolution), albedoFile);
        out.normalPNG =
            encodeBGRAtoPNGBytes(rawNormal.data(), int(resolution), int(resolution), normalFile);
        out.ormPNG = encodeBGRAtoPNGBytes(rawORM.data(), int(resolution), int(resolution), ormFile);

        if (hasAnyEmissive) {
            std::vector<uint8_t> rawEmissive(byteCount);
            [emissiveA getBytes:rawEmissive.data()
                    bytesPerRow:resolution * 4
                     fromRegion:region
                    mipmapLevel:0];
            fs::path emFile = outDir.empty() ? fs::path{} : (outDir / "emissive.png");
            out.emissivePath = emFile.string();
            out.emissivePNG =
                encodeBGRAtoPNGBytes(rawEmissive.data(), int(resolution), int(resolution), emFile);
        }

        out.meanAO = meanAO;
        out.gpu = device.name.UTF8String;
        out.elapsedMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - startTime)
                .count();
        out.report = {{"schema", "forge.bake/2"},
                      {"backend", "Metal hardware raytracing"},
                      {"gpu", out.gpu},
                      {"resolution", resolution},
                      {"auto_sized_from_texel_density", autoSized},
                      {"reprojected_external_albedo", useReproj},
                      {"ao_samples", aoSamples},
                      {"gutter_dilation_px", 8},
                      {"mean_ao", meanAO},
                      {"elapsed_ms", out.elapsedMs},
                      {"base_color_png", out.baseColorPath},
                      {"normal_png", out.normalPath},
                      {"orm_png", out.ormPath}};
        if (!out.emissivePNG.empty()) {
            out.report["emissive_png"] = out.emissivePath;
        }
        if (!outDir.empty()) {
            std::ofstream f(outDir / "bake.json");
            f << out.report.dump(2) << '\n';
        }
        return out;
    }
}
} // namespace forge
