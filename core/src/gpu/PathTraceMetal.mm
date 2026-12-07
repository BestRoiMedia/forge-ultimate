// Metal back end of the path tracer (hardware ray tracing). See PathTraceBackend.hpp.
#include "PathTraceBackend.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace forge::blender::pt {
namespace {
NSString* const kPathTraceMSL = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct TriAttr {
    packed_float3 n0, n1, n2;
    packed_float2 uv0, uv1, uv2;
    packed_float3 c0, c1, c2;
    int matIdx;
    int isGround;
};

struct MatData {
    float4 baseFactor; // rgb linear, a
    float roughness;
    float metallic;
    int baseTexIdx;
    int normTexIdx;
    int rmTexIdx;
    float emR, emG, emB;
    float transmission;
    float ior;
    float pad0, pad1;
};

struct TexMeta {
    int offset; // texel offset into `texAtlasRGBA`
    int width;
    int height;
    int pad;
};

struct CamUniforms {
    packed_float3 eye; float fovTanHalf;
    packed_float3 fwd; float aspect;
    packed_float3 right; int width;
    packed_float3 up; int height;
    int sampleIndex;
    int maxBounces;
    float sceneDiag;
    int numMats;
    float orthoHalfH;
    int padCam0, padCam1, padCam2;
};

static uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static float rand01(thread uint& rng) {
    rng = pcgHash(rng);
    return float(rng) * (1.0f / 4294967296.0f);
}

static float4 sampleAtlasBilinear(int texIdx,
                                  float2 uv,
                                  bool srgbToLinear,
                                  device const TexMeta* metas,
                                  device const uchar4* texels) {
    TexMeta m = metas[texIdx];
    if (m.width <= 0 || m.height <= 0) return float4(1.0f);
    float u = uv.x - floor(uv.x);
    float v = uv.y - floor(uv.y);
    float fx = u * float(m.width) - 0.5f;
    float fy = v * float(m.height) - 0.5f;
    int x0 = clamp(int(floor(fx)), 0, m.width - 1);
    int y0 = clamp(int(floor(fy)), 0, m.height - 1);
    int x1 = min(x0 + 1, m.width - 1);
    int y1 = min(y0 + 1, m.height - 1);
    float tx = clamp(fx - floor(fx), 0.0f, 1.0f);
    float ty = clamp(fy - floor(fy), 0.0f, 1.0f);

    auto fetch = [&](int x, int y) -> float4 {
        uchar4 c = texels[m.offset + y * m.width + x];
        float4 f = float4(c) / 255.0f;
        if (srgbToLinear) {
            f.xyz = pow(max(f.xyz, float3(0.0f)), float3(2.2f));
        }
        return f;
    };
    float4 c00 = fetch(x0, y0), c10 = fetch(x1, y0);
    float4 c01 = fetch(x0, y1), c11 = fetch(x1, y1);
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

static float3 skyEnvironment(float3 dir) {
    float up = clamp(dir.y * 0.5f + 0.5f, 0.0f, 1.0f);
    float3 studioSky = mix(float3(0.045f, 0.045f, 0.052f), float3(0.28f, 0.33f, 0.42f), pow(up, 1.25f));
    // Soft fill card on right-rear
    float fillCard = pow(max(0.0f, dot(dir, normalize(float3(0.65f, 0.35f, -0.65f)))), 6.0f);
    return studioSky + float3(0.35f, 0.38f, 0.45f) * fillCard;
}

static void buildOrthonormalBasis(float3 n, thread float3& T, thread float3& B) {
    float3 up = abs(n.z) < 0.999f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    T = normalize(cross(up, n));
    B = cross(n, T);
}

static float3 cosineSampleHemisphere(float u1, float u2, float3 N) {
    float r = sqrt(u1);
    float phi = 6.2831853f * u2;
    float3 T, B;
    buildOrthonormalBasis(N, T, B);
    return normalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * sqrt(max(0.0f, 1.0f - u1)));
}

static float3 evalGGXDirect(float3 N, float3 V, float3 L, float3 albedo, float rough, float metallic) {
    float NoL = max(0.0f, dot(N, L));
    float NoV = max(1e-4f, dot(N, V));
    if (NoL <= 0.0f) return float3(0.0f);
    float3 H = normalize(V + L);
    float NoH = max(0.0f, dot(N, H));
    float VoH = max(0.0f, dot(V, H));
    float a = max(0.045f, rough * rough);
    float a2 = a * a;
    float denom = NoH * NoH * (a2 - 1.0f) + 1.0f;
    float D = a2 / (3.14159265f * denom * denom + 1e-6f);
    float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
    float G = (NoV / (NoV * (1.0f - k) + k)) * (NoL / (NoL * (1.0f - k) + k));
    float3 F0 = mix(float3(0.04f), albedo, metallic);
    float3 F = F0 + (1.0f - F0) * pow(1.0f - VoH, 5.0f);
    float3 spec = (D * G * F) / max(1e-4f, 4.0f * NoV * NoL);
    float3 kd = (1.0f - F) * (1.0f - metallic);
    return (kd * albedo * (1.0f / 3.14159265f) + spec) * NoL;
}

kernel void ptKernel(uint2 gid [[thread_position_in_grid]],
                     constant CamUniforms& cam [[buffer(0)]],
                     primitive_acceleration_structure accel [[buffer(1)]],
                     device const packed_float3* vertices [[buffer(2)]],
                     device const uint* indices [[buffer(3)]],
                     device const TriAttr* triAttrs [[buffer(4)]],
                     device const MatData* mats [[buffer(5)]],
                     device const TexMeta* texMetas [[buffer(6)]],
                     device const uchar4* texPixels [[buffer(7)]],
                     device float4* accumEven [[buffer(8)]],
                     device float4* accumOdd [[buffer(9)]],
                     device float4* outAlbedo [[buffer(10)]],
                     device float4* outNormalDepth [[buffer(11)]]) {
    if (int(gid.x) >= cam.width || int(gid.y) >= cam.height) return;
    uint pixIdx = gid.y * uint(cam.width) + gid.x;
    uint rng = pcgHash(pixIdx * 1973u + uint(cam.sampleIndex + 1) * 9277u + 89173u);

    // Stratified subpixel jitter
    float jx = rand01(rng) - 0.5f;
    float jy = rand01(rng) - 0.5f;
    float ndcX = ((float(gid.x) + 0.5f + jx) / float(cam.width)) * 2.0f - 1.0f;
    float ndcY = 1.0f - ((float(gid.y) + 0.5f + jy) / float(cam.height)) * 2.0f;

    float3 rayOrig = float3(cam.eye);
    float3 rayDir;
    if (cam.orthoHalfH > 0.0f) {
        rayOrig = float3(cam.eye) + float3(cam.right) * (ndcX * cam.aspect * cam.orthoHalfH) + float3(cam.up) * (ndcY * cam.orthoHalfH);
        rayDir = normalize(float3(cam.fwd));
    } else {
        rayDir = normalize(float3(cam.fwd) + float3(cam.right) * (ndcX * cam.aspect * cam.fovTanHalf) + float3(cam.up) * (ndcY * cam.fovTanHalf));
    }

    intersector<triangle_data> inter;
    inter.accept_any_intersection(false);

    intersector<triangle_data> shadowInter;
    shadowInter.accept_any_intersection(true);

    float3 radiance = float3(0.0f);
    float3 throughput = float3(1.0f);
    float eps = max(1e-4f, cam.sceneDiag * 4e-4f);

    // Key & rim studio soft area light centers
    float3 keyDirBase = normalize(float3(-0.52f, 0.72f, 0.62f));
    float3 rimDirBase = normalize(float3(0.62f, 0.48f, -0.62f));

    for (int bounce = 0; bounce <= cam.maxBounces; ++bounce) {
        ray r;
        r.origin = rayOrig;
        r.direction = rayDir;
        r.min_distance = eps;
        r.max_distance = cam.sceneDiag * 12.0f;

        auto hit = inter.intersect(r, accel);
        if (hit.type == intersection_type::none) {
            if (bounce == 0) {
                // Dark neutral look-dev backdrop on primary miss; full studio environment on GI bounces!
                radiance += float3(0.032f, 0.033f, 0.036f);
                if (cam.sampleIndex == 0) {
                    outAlbedo[pixIdx] = float4(0.032f, 0.033f, 0.036f, 1.0f);
                    outNormalDepth[pixIdx] = float4(0.0f, 0.0f, 1.0f, 0.0f);
                }
            } else {
                radiance += throughput * skyEnvironment(rayDir);
            }
            break;
        }

        uint triId = hit.primitive_id;
        float2 bary = hit.triangle_barycentric_coord;
        float w0 = 1.0f - bary.x - bary.y;
        float w1 = bary.x;
        float w2 = bary.y;

        uint i0 = indices[triId * 3 + 0];
        uint i1 = indices[triId * 3 + 1];
        uint i2 = indices[triId * 3 + 2];
        float3 p0 = float3(vertices[i0]), p1 = float3(vertices[i1]), p2 = float3(vertices[i2]);
        float3 hitPos = p0 * w0 + p1 * w1 + p2 * w2;

        TriAttr ta = triAttrs[triId];
        float3 geomN = normalize(cross(p1 - p0, p2 - p0));
        float3 N = normalize(float3(ta.n0) * w0 + float3(ta.n1) * w1 + float3(ta.n2) * w2);
        if (!isfinite(N.x) || length(N) < 1e-4f) N = geomN;
        bool frontFace = (dot(N, rayDir) < 0.0f);
        if (!frontFace) N = -N;

        float2 uv = float2(ta.uv0) * w0 + float2(ta.uv1) * w1 + float2(ta.uv2) * w2;
        float3 vcol = float3(ta.c0) * w0 + float3(ta.c1) * w1 + float3(ta.c2) * w2;

        float3 albedo = vcol;
        float rough = 0.62f;
        float metallic = 0.0f;
        float3 emissive = float3(0.0f);
        float transmission = 0.0f;
        float ior = 1.5f;
        if (ta.matIdx >= 0 && ta.matIdx < cam.numMats) {
            MatData md = mats[ta.matIdx];
            albedo *= md.baseFactor.xyz;
            rough = clamp(md.roughness, 0.02f, 1.0f);
            metallic = clamp(md.metallic, 0.0f, 1.0f);
            emissive = float3(md.emR, md.emG, md.emB);
            transmission = clamp(md.transmission, 0.0f, 1.0f);
            ior = md.ior > 1.01f ? md.ior : 1.5f;
            if (md.baseTexIdx >= 0) {
                albedo *= sampleAtlasBilinear(md.baseTexIdx, uv, true, texMetas, texPixels).xyz;
            }
            if (md.rmTexIdx >= 0) {
                float4 rm = sampleAtlasBilinear(md.rmTexIdx, uv, false, texMetas, texPixels);
                rough = clamp(rough * rm.y, 0.02f, 1.0f);
                metallic = clamp(metallic * rm.z, 0.0f, 1.0f);
            }
            if (md.normTexIdx >= 0) {
                float3 tNorm = sampleAtlasBilinear(md.normTexIdx, uv, false, texMetas, texPixels).xyz * 2.0f - 1.0f;
                float3 T, B;
                buildOrthonormalBasis(N, T, B);
                N = normalize(T * tNorm.x + B * tNorm.y + N * max(0.2f, tNorm.z));
            }
        }
        albedo = clamp(albedo, float3(0.01f), float3(0.98f));

        if (bounce == 0 && cam.sampleIndex == 0) {
            float3 aovAlb = max(albedo, min(emissive, float3(1.0f)));
            if (transmission > 0.01f) aovAlb = max(aovAlb, float3(0.30f));
            outAlbedo[pixIdx] = float4(clamp(aovAlb, float3(0.04f), float3(1.0f)), 1.0f);
            outNormalDepth[pixIdx] = float4(N, hit.distance);
        }

        // Self-emission (emissive voxel / neon / lantern surfaces)
        float maxEm = max(emissive.x, max(emissive.y, emissive.z));
        if (maxEm > 1e-4f) {
            radiance += throughput * emissive;
            if (bounce > 0 && maxEm > 0.5f) break;
        }

        float3 V = -rayDir;

        // Dielectric Glass / Water Refraction + Fresnel Reflection (`transmission > 0.01`)
        if (transmission > 0.01f && rand01(rng) < transmission) {
            // Subtle crisp studio specular highlight on outer glass faces
            if (frontFace) {
                float glassRough = clamp(rough, 0.045f, 0.65f);
                float3 kT, kB;
                buildOrthonormalBasis(keyDirBase, kT, kB);
                float rDisk = 0.095f * sqrt(rand01(rng));
                float aDisk = 6.2831853f * rand01(rng);
                float3 Lkey = normalize(keyDirBase + kT * (rDisk * cos(aDisk)) + kB * (rDisk * sin(aDisk)));
                if (dot(N, Lkey) > 0.0f) {
                    ray sr;
                    sr.origin = hitPos + N * eps;
                    sr.direction = Lkey;
                    sr.min_distance = eps * 0.5f;
                    sr.max_distance = cam.sceneDiag * 6.0f;
                    if (shadowInter.intersect(sr, accel).type == intersection_type::none) {
                        radiance += throughput * evalGGXDirect(N, V, Lkey, float3(0.04f), glassRough, 0.0f) * float3(2.8f, 2.7f, 2.55f);
                    }
                }
            }
            if (bounce == cam.maxBounces) break;

            float3 H = N;
            if (rough > 0.05f) {
                float a = max(0.02f, rough * rough);
                float u1 = rand01(rng), u2 = rand01(rng);
                float phi = 6.2831853f * u1;
                float cosTheta = sqrt((1.0f - u2) / max(1e-6f, 1.0f + (a * a - 1.0f) * u2));
                float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
                float3 T, B;
                buildOrthonormalBasis(N, T, B);
                H = normalize(T * (sinTheta * cos(phi)) + B * (sinTheta * sin(phi)) + N * cosTheta);
                if (dot(H, V) <= 0.0f) H = N;
            }
            float eta = frontFace ? (1.0f / ior) : ior;
            float cosI = clamp(dot(V, H), 0.0f, 1.0f);
            float sin2T = eta * eta * max(0.0f, 1.0f - cosI * cosI);
            float r0 = (1.0f - ior) / (1.0f + ior);
            r0 = r0 * r0;
            float fresnel = r0 + (1.0f - r0) * pow(1.0f - cosI, 5.0f);
            if (sin2T > 1.0f || rand01(rng) < fresnel) {
                float3 refl = normalize(reflect(-V, H));
                if (dot(refl, N) <= 0.0f) refl = normalize(reflect(-V, N));
                rayOrig = hitPos + N * eps;
                rayDir = refl;
            } else {
                float cosT = sqrt(max(0.0f, 1.0f - sin2T));
                float3 refr = normalize(eta * (-V) + (eta * cosI - cosT) * H);
                float3 tint = mix(float3(1.0f), sqrt(max(albedo, float3(0.08f))), frontFace ? 0.60f : 0.40f);
                throughput *= tint;
                rayOrig = hitPos - N * (eps * 1.5f);
                rayDir = refr;
            }
            continue;
        }

        // 1. Next-Event Estimation (NEE): Soft Area Key Light (`angularRadius = 0.09 rad`)
        {
            float3 kT, kB;
            buildOrthonormalBasis(keyDirBase, kT, kB);
            float rDisk = 0.095f * sqrt(rand01(rng));
            float aDisk = 6.2831853f * rand01(rng);
            float3 Lkey = normalize(keyDirBase + kT * (rDisk * cos(aDisk)) + kB * (rDisk * sin(aDisk)));
            if (dot(N, Lkey) > 0.0f) {
                ray sr;
                sr.origin = hitPos + N * eps;
                sr.direction = Lkey;
                sr.min_distance = eps * 0.5f;
                sr.max_distance = cam.sceneDiag * 6.0f;
                if (shadowInter.intersect(sr, accel).type == intersection_type::none) {
                    radiance += throughput * evalGGXDirect(N, V, Lkey, albedo, rough, metallic) * float3(3.15f, 3.02f, 2.85f);
                }
            }
        }

        // 2. NEE: Soft Rim / Backlight (`angularRadius = 0.14 rad`)
        {
            float3 rT, rB;
            buildOrthonormalBasis(rimDirBase, rT, rB);
            float rDisk = 0.14f * sqrt(rand01(rng));
            float aDisk = 6.2831853f * rand01(rng);
            float3 Lrim = normalize(rimDirBase + rT * (rDisk * cos(aDisk)) + rB * (rDisk * sin(aDisk)));
            if (dot(N, Lrim) > 0.0f) {
                ray sr;
                sr.origin = hitPos + N * eps;
                sr.direction = Lrim;
                sr.min_distance = eps * 0.5f;
                sr.max_distance = cam.sceneDiag * 6.0f;
                if (shadowInter.intersect(sr, accel).type == intersection_type::none) {
                    radiance += throughput * evalGGXDirect(N, V, Lrim, albedo, rough, metallic) * float3(1.15f, 1.25f, 1.48f);
                }
            }
        }

        if (bounce == cam.maxBounces) break;

        // 3. Indirect Bounce Sampling (Specular GGX vs Cosine Diffuse lobe selection)
        float3 F0 = mix(float3(0.04f), albedo, metallic);
        float specProb = clamp(0.15f + 0.75f * metallic + 0.35f * (1.0f - rough), 0.12f, 0.88f);
        if (ta.isGround != 0) specProb = 0.08f;

        float3 nextDir;
        if (rand01(rng) < specProb) {
            // Importance sample GGX microfacet half-vector `H`
            float a = max(0.045f, rough * rough);
            float u1 = rand01(rng), u2 = rand01(rng);
            float phi = 6.2831853f * u1;
            float cosTheta = sqrt((1.0f - u2) / max(1e-6f, 1.0f + (a * a - 1.0f) * u2));
            float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
            float3 T, B;
            buildOrthonormalBasis(N, T, B);
            float3 H = normalize(T * (sinTheta * cos(phi)) + B * (sinTheta * sin(phi)) + N * cosTheta);
            nextDir = reflect(-V, H);
            if (dot(N, nextDir) <= 0.0f) break;
            float VoH = max(0.0f, dot(V, H));
            float NoH = max(1e-4f, dot(N, H));
            float NoV = max(1e-4f, dot(N, V));
            float NoL = max(1e-4f, dot(N, nextDir));
            float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
            float G = (NoV / (NoV * (1.0f - k) + k)) * (NoL / (NoL * (1.0f - k) + k));
            float3 F = F0 + (1.0f - F0) * pow(1.0f - VoH, 5.0f);
            float3 specWeight = F * G * VoH / max(1e-4f, NoV * NoH * specProb);
            throughput *= min(specWeight, float3(6.0f));
        } else {
            nextDir = cosineSampleHemisphere(rand01(rng), rand01(rng), N);
            float3 kd = (1.0f - F0) * (1.0f - metallic);
            throughput *= kd * albedo / max(1e-4f, 1.0f - specProb);
        }

        // Fireflies clamp & Russian Roulette termination (`bounce >= 2`)
        throughput = min(throughput, float3(8.0f));
        if (bounce >= 2) {
            float pSurvive = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.08f, 0.95f);
            if (rand01(rng) > pSurvive) break;
            throughput /= pSurvive;
        }

        rayOrig = hitPos + N * eps;
        rayDir = nextDir;
    }

    // Clamp single-sample radiance fireflies gracefully (high ceiling preserves emissive glow)
    radiance = min(radiance, float3(28.0f));
    if ((cam.sampleIndex % 2) == 0) {
        accumEven[pixIdx] += float4(radiance, 1.0f);
    } else {
        accumOdd[pixIdx] += float4(radiance, 1.0f);
    }
}
)MSL";
} // namespace

std::string backendName() { return "metal"; }

bool available() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device && device.supportsRaytracing;
    }
}

Outputs trace(const Inputs& in) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !device.supportsRaytracing) throw std::runtime_error("Metal hardware ray tracing is unavailable on this GPU");
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kPathTraceMSL options:nil error:&err];
        if (!lib) throw std::runtime_error(std::string("PathTrace MSL compile error: ") + (err ? err.localizedDescription.UTF8String : "unknown"));
        id<MTLFunction> fn = [lib newFunctionWithName:@"ptKernel"];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) throw std::runtime_error("Failed to create Metal compute pipeline for path tracer");

        const size_t nt = in.indices.size() / 3;
        id<MTLBuffer> vBuf = [device newBufferWithBytes:in.vertices.data() length:in.vertices.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> iBuf = [device newBufferWithBytes:in.indices.data() length:in.indices.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> taBuf = [device newBufferWithBytes:in.triAttrs.data() length:in.triAttrs.size() * sizeof(TriAttr) options:MTLResourceStorageModeShared];
        id<MTLBuffer> mBuf = [device newBufferWithBytes:in.materials.data() length:in.materials.size() * sizeof(MatData) options:MTLResourceStorageModeShared];
        id<MTLBuffer> tmBuf = [device newBufferWithBytes:in.texMetas.data() length:in.texMetas.size() * sizeof(TexMeta) options:MTLResourceStorageModeShared];
        id<MTLBuffer> tpBuf = [device newBufferWithBytes:in.atlasRGBA.data() length:in.atlasRGBA.size() options:MTLResourceStorageModeShared];

        const auto t0 = std::chrono::steady_clock::now();
        MTLAccelerationStructureTriangleGeometryDescriptor* geomDesc = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geomDesc.vertexBuffer = vBuf;
        geomDesc.vertexStride = 3 * sizeof(float);
        geomDesc.vertexFormat = MTLAttributeFormatFloat3;
        geomDesc.indexBuffer = iBuf;
        geomDesc.indexType = MTLIndexTypeUInt32;
        geomDesc.triangleCount = nt;
        MTLPrimitiveAccelerationStructureDescriptor* accelDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        accelDesc.geometryDescriptors = @[ geomDesc ];
        MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:accelDesc];
        id<MTLAccelerationStructure> accel = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        id<MTLBuffer> scratch = [device newBufferWithLength:sizes.buildScratchBufferSize options:MTLResourceStorageModePrivate];
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
            [enc buildAccelerationStructure:accel descriptor:accelDesc scratchBuffer:scratch scratchBufferOffset:0];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        const auto t1 = std::chrono::steady_clock::now();
        const int W = in.camera.width, H = in.camera.height;
        const size_t nPix = size_t(W) * size_t(H);
        const size_t bytes = nPix * 4 * sizeof(float);
        id<MTLBuffer> evenBuf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> oddBuf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> albBuf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ndBuf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        std::memset(evenBuf.contents, 0, bytes);
        std::memset(oddBuf.contents, 0, bytes);

        Outputs out;
        out.backend = "metal";
        out.device = device.name.UTF8String;
        out.twoSppPreview.resize(nPix);
        const MTLSize gridSize = MTLSizeMake(NSUInteger(W), NSUInteger(H), 1), tgSize = MTLSizeMake(16, 16, 1);
        for (int s = 0; s < in.samples; ++s) {
            CamUniforms u = in.camera;
            u.sampleIndex = s;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBytes:&u length:sizeof(CamUniforms) atIndex:0];
            [enc setAccelerationStructure:accel atBufferIndex:1];
            [enc setBuffer:vBuf offset:0 atIndex:2];
            [enc setBuffer:iBuf offset:0 atIndex:3];
            [enc setBuffer:taBuf offset:0 atIndex:4];
            [enc setBuffer:mBuf offset:0 atIndex:5];
            [enc setBuffer:tmBuf offset:0 atIndex:6];
            [enc setBuffer:tpBuf offset:0 atIndex:7];
            [enc setBuffer:evenBuf offset:0 atIndex:8];
            [enc setBuffer:oddBuf offset:0 atIndex:9];
            [enc setBuffer:albBuf offset:0 atIndex:10];
            [enc setBuffer:ndBuf offset:0 atIndex:11];
            [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
            [enc endEncoding];
            [cb commit];
            if (s == 1 || ((s + 1) % 8 == 0) || (s + 1 == in.samples)) [cb waitUntilCompleted];
            if (s == 1) {
                const float* ev = static_cast<const float*>(evenBuf.contents);
                const float* od = static_cast<const float*>(oddBuf.contents);
                for (size_t i = 0; i < nPix; ++i)
                    out.twoSppPreview[i] = {0.5f * (ev[i * 4] + od[i * 4]), 0.5f * (ev[i * 4 + 1] + od[i * 4 + 1]), 0.5f * (ev[i * 4 + 2] + od[i * 4 + 2])};
            }
        }
        out.buildMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.gpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        auto copyOut = [&](id<MTLBuffer> b, std::vector<std::array<float, 4>>& dst) {
            dst.resize(nPix);
            std::memcpy(dst.data(), b.contents, bytes);
        };
        copyOut(evenBuf, out.even);
        copyOut(oddBuf, out.odd);
        copyOut(albBuf, out.albedo);
        copyOut(ndBuf, out.normalDepth);
        return out;
    }
}

} // namespace forge::blender::pt
