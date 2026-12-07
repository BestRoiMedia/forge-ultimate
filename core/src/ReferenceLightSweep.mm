#include "forge/Portable.hpp"
#include "forge/ReferenceLightSweep.hpp"
#include "forge/GLB.hpp"
#include "forge/Recipe.hpp"
#include "forge/StdLib.hpp"
#include "forge/Video.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <numbers>
#include <simd/simd.h>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

struct ClayVertex {
    simd_float4 position;
    simd_float4 normal;
};

struct SweepUniforms {
    simd_float4x4 vp;
    simd_float4 eye;
    simd_float4 keyDir;
    simd_float4 fillDir;
    simd_float4 params; // x = sceneDiag, y = roughness, z = aoRadiusM, w = unused
};

simd_float4x4 makeLookAt(simd_float3 eye, simd_float3 center, simd_float3 up) {
    const simd_float3 z = simd_normalize(eye - center);
    const simd_float3 x = simd_normalize(simd_cross(up, z));
    const simd_float3 y = simd_cross(z, x);
    return simd_float4x4{
        {simd_float4{x.x, y.x, z.x, 0.f}, simd_float4{x.y, y.y, z.y, 0.f},
         simd_float4{x.z, y.z, z.z, 0.f},
         simd_float4{-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1.f}}};
}

simd_float4x4 makeOrtho(float width, float height, float farDist) {
    return simd_float4x4{{simd_float4{2.f / width, 0.f, 0.f, 0.f},
                          simd_float4{0.f, 2.f, 0.f, 0.f} * (1.f / height),
                          simd_float4{0.f, 0.f, -1.f / farDist, 0.f},
                          simd_float4{0.f, 0.f, 0.f, 1.f}}};
}

static NSString* kClaySweepShader = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct ClayV {
    float4 position;
    float4 normal;
};

struct SweepU {
    float4x4 vp;
    float4 eye;
    float4 keyDir;
    float4 fillDir;
    float4 params;
};

struct Varyings {
    float4 position [[position]];
    float3 world;
    float3 normal;
};

vertex Varyings clay_vs(uint vid [[vertex_id]],
                        const device ClayV* verts [[buffer(0)]],
                        constant SweepU& u [[buffer(1)]]) {
    ClayV v = verts[vid];
    Varyings o;
    o.world = v.position.xyz;
    o.position = u.vp * float4(v.position.xyz, 1.0f);
    o.normal = v.normal.xyz;
    return o;
}

fragment float4 clay_fs(Varyings in [[stage_in]],
                        constant SweepU& u [[buffer(1)]],
                        primitive_acceleration_structure accel [[buffer(2)]]) {
    float3 n = normalize(in.normal);
    if (!isfinite(n.x)) n = float3(0.0f, 1.0f, 0.0f);

    float3 Vdir = normalize(u.eye.xyz - in.world);
    if (dot(n, Vdir) < -0.15f) n = -n;

    float diag = max(0.35f, u.params.x);
    float rough = clamp(u.params.y, 0.18f, 0.92f);
    float aoRadius = max(0.03f, u.params.z);
    float bias = max(0.00045f, diag * 5.0e-4f);

    intersector<triangle_data> inter;
    inter.accept_any_intersection(true);

    float3 L = normalize(u.keyDir.xyz);
    // 4-ray soft directional key shadow cone so lip bevels cast crisp yet natural penumbra into grooves
    float3 lUp = abs(L.y) > 0.9f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
    float3 LT = normalize(cross(lUp, L));
    float3 LB = cross(L, LT);
    float shadowAcc = 0.0f;
    const float2 offsets[4] = {float2(-0.025f, -0.015f), float2(0.025f, -0.015f),
                               float2(-0.015f,  0.025f), float2(0.015f,  0.025f)};
    for (uint s = 0u; s < 4u; ++s) {
        ray sray;
        sray.origin = in.world + n * bias;
        sray.direction = normalize(L + LT * offsets[s].x + LB * offsets[s].y);
        sray.min_distance = bias * 0.5f;
        sray.max_distance = diag * 2.5f;
        shadowAcc += (inter.intersect(sray, accel).type == intersection_type::none) ? 1.0f : 0.12f;
    }
    float shadow = 0.25f * shadowAcc;

    // 16-ray cosine-weighted cavity AO (short 6.5 cm radius emphasizes 10-18 mm shell seams & hood folds!)
    float3 upRef = abs(n.x) > 0.9f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T = normalize(cross(upRef, n));
    float3 B = cross(n, T);
    float occ = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
        float phi = float(i) * 2.3999632f;
        float zc = sqrt((float(i) + 0.5f) / 16.0f);
        float sr = sqrt(max(0.0f, 1.0f - zc * zc));
        float3 d = normalize(T * (cos(phi) * sr) + B * (sin(phi) * sr) + n * zc);
        ray aray;
        aray.origin = in.world + n * bias;
        aray.direction = d;
        aray.min_distance = bias * 0.4f;
        aray.max_distance = aoRadius;
        if (inter.intersect(aray, accel).type != intersection_type::none)
            occ += 1.0f;
    }
    float ao = 1.0f - (occ / 16.0f) * 0.85f;

    // Neutral sculptural gray clay with satin-matte GGX microfacet sheen so traveling lip highlights pop!
    float3 albedo = float3(0.56f, 0.565f, 0.575f);
    float NoV = max(1e-4f, dot(n, Vdir));
    float NoL = max(0.0f, dot(n, L));
    float3 H = normalize(L + Vdir);
    float NoH = max(0.0f, dot(n, H));
    float VoH = max(0.0f, dot(Vdir, H));

    float a2 = rough * rough * rough * rough;
    float denom = NoH * NoH * (a2 - 1.0f) + 1.0f;
    float D = a2 / (3.14159265f * denom * denom + 1e-6f);
    float k = (rough + 1.0f) * (rough + 1.0f) / 8.0f;
    float G = (NoV / (NoV * (1.0f - k) + k)) * (NoL / (NoL * (1.0f - k) + k));
    float3 F0 = float3(0.045f);
    float3 F = F0 + (1.0f - F0) * pow(1.0f - VoH, 5.0f);
    float3 spec = (D * G * F) / max(1e-4f, 4.0f * NoV * NoL);

    float3 keyRadiance = float3(2.85f, 2.82f, 2.78f);
    float3 direct = ((1.0f - F) * albedo / 3.14159265f + spec * 1.35f) * keyRadiance * NoL * shadow;

    float3 fill = normalize(u.fillDir.xyz);
    float3 fillContrib = albedo * max(0.0f, dot(n, fill)) * 0.14f * ao;
    float3 hemi = albedo * mix(0.11f, 0.24f, 0.5f * n.y + 0.5f) * ao;

    float3 col = direct + fillContrib + hemi;
    col = (col * (2.51f * col + 0.03f)) / (col * (2.43f * col + 0.59f) + 0.14f);
    return float4(pow(clamp(col, 0.0f, 1.0f), float3(1.0f / 2.2f)), 1.0f);
}
)MSL";

void saveBGRA8PNG(const fs::path& dest, const uint8_t* bgra, int width, int height) {
    if (dest.has_parent_path())
        fs::create_directories(dest.parent_path());
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        const_cast<uint8_t*>(bgra), width, height, 8, size_t(width) * 4, cs,
        CGBitmapInfo(kCGBitmapByteOrder32Little) | CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
    CGColorSpaceRelease(cs);
    if (!ctx)
        throw std::runtime_error("Cannot create PNG context for light sweep");
    CGImageRef image = CGBitmapContextCreateImage(ctx);
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(dest.c_str()), dest.string().size(), false);
    CGImageDestinationRef out = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    if (!out) {
        CFRelease(url);
        CGImageRelease(image);
        CGContextRelease(ctx);
        throw std::runtime_error("Cannot create PNG destination: " + dest.string());
    }
    CGImageDestinationAddImage(out, image, nullptr);
    const bool ok = CGImageDestinationFinalize(out);
    CFRelease(out);
    CFRelease(url);
    CGImageRelease(image);
    CGContextRelease(ctx);
    if (!ok)
        throw std::runtime_error("Failed finalizing PNG: " + dest.string());
}

void drawCaptionOnBGRA(std::vector<uint8_t>& bgra, int width, int height, const std::string& label,
                       int x, int yFromTop) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        bgra.data(), width, height, 8, size_t(width) * 4, cs,
        CGBitmapInfo(kCGBitmapByteOrder32Little) | CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
    CGColorSpaceRelease(cs);
    if (!ctx)
        return;
    CGContextSetRGBFillColor(ctx, 0.08, 0.09, 0.11, 0.78);
    CGContextFillRect(ctx, CGRectMake(x - 6, height - yFromTop - 8, 220, 24));
    CGContextSetRGBFillColor(ctx, 0.94, 0.95, 0.97, 1.0);

    CFStringRef cfStr = CFStringCreateWithCString(nullptr, label.c_str(), kCFStringEncodingUTF8);
    CTFontRef font = CTFontCreateWithName(CFSTR("Menlo-Bold"), 12.0, nullptr);
    const void* keys[] = {kCTFontAttributeName, kCTForegroundColorFromContextAttributeName};
    const void* vals[] = {font, kCFBooleanTrue};
    CFDictionaryRef dict = CFDictionaryCreate(nullptr, keys, vals, 2,
                                              &kCFTypeDictionaryKeyCallBacks,
                                              &kCFTypeDictionaryValueCallBacks);
    CFAttributedStringRef attr = CFAttributedStringCreate(nullptr, cfStr, dict);
    CTLineRef line = CTLineCreateWithAttributedString(attr);
    CGContextSetTextPosition(ctx, x, height - yFromTop - 2);
    CTLineDraw(line, ctx);
    CFRelease(line);
    CFRelease(attr);
    CFRelease(dict);
    CFRelease(font);
    CFRelease(cfStr);
    CGContextRelease(ctx);
}

void writeJSONAtomically(const fs::path& dest, const J& doc) {
    if (dest.has_parent_path())
        fs::create_directories(dest.parent_path());
    std::string stage = dest.string() + ".XXXXXX";
    const int fd = mkstemp(stage.data());
    if (fd < 0)
        throw std::runtime_error("Cannot stage light sweep JSON beside " + dest.string());
    close(fd);
    try {
        std::ofstream out(stage);
        out << doc.dump(2) << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("Failed writing light sweep JSON " + dest.string());
        forge::renameReplacing(stage, dest);
    } catch (...) {
        std::error_code ignored;
        fs::remove(stage, ignored);
        throw;
    }
}

} // namespace

nlohmann::json renderRakingLightClaySweep(const RakingLightSweepOptions& options) {
    if (options.glbPath.empty() || !fs::exists(options.glbPath))
        throw std::invalid_argument("reference-light-sweep requires an existing GLB, OBJ, or .forge path");
    if (options.width < 64 || options.height < 64 || options.width > 4096 || options.height > 4096)
        throw std::invalid_argument("reference-light-sweep dimensions must be in 64..4096");
    if (options.frames < 5 || options.frames > 600)
        throw std::invalid_argument("reference-light-sweep frames must be in 5..600");

    Mesh loadedMesh;
    std::string ext = fs::path(options.glbPath).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == ".forge") {
        const auto built = buildRecipe(options.glbPath);
        std::vector<Mesh> shown;
        for (const auto& name : built.outputs) {
            if (auto it = built.assets.find(name); it != built.assets.end())
                shown.push_back(it->second.mesh);
        }
        loadedMesh = combineDisjointMeshes(shown);
    } else if (ext == ".obj") {
        std::ifstream in(options.glbPath);
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("v ", 0) == 0) {
                std::istringstream ss(line.substr(2));
                Vec3 p{};
                if (ss >> p.x >> p.y >> p.z)
                    loadedMesh.positions.push_back(p);
            } else if (line.rfind("f ", 0) == 0) {
                std::istringstream ss(line.substr(2));
                std::vector<uint32_t> face;
                std::string tok;
                while (ss >> tok) {
                    const long vi = std::stol(tok.substr(0, tok.find('/')));
                    if (vi > 0)
                        face.push_back(uint32_t(vi - 1));
                }
                for (size_t k = 1; k + 1 < face.size(); ++k) {
                    loadedMesh.triangles.push_back(face[0]);
                    loadedMesh.triangles.push_back(face[k]);
                    loadedMesh.triangles.push_back(face[k + 1]);
                }
            }
        }
    } else {
        loadedMesh = importGLB(options.glbPath).mesh;
    }
    const Mesh& mesh = loadedMesh;
    if (mesh.positions.empty() || mesh.triangles.empty())
        throw std::runtime_error("Model contains no renderable triangles: " + options.glbPath);

    // Build crease-aware smooth welded normals (cos >= 0.45 ~ 63 deg) so curved scute bolsters
    // shade smoothly while sharp weapon collars stay crisp!
    using PosKey = std::tuple<int64_t, int64_t, int64_t>;
    std::map<PosKey, size_t> posToWeld;
    std::vector<size_t> vertWeld(mesh.positions.size());
    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        const auto& p = mesh.positions[i];
        const PosKey k{int64_t(std::llround(p.x * 1e6)), int64_t(std::llround(p.y * 1e6)),
                       int64_t(std::llround(p.z * 1e6))};
        auto [it, ins] = posToWeld.emplace(k, posToWeld.size());
        (void)ins;
        vertWeld[i] = it->second;
    }

    const size_t nf = mesh.triangles.size() / 3;
    std::vector<simd_float3> faceNormals(nf);
    std::vector<std::vector<size_t>> weldFaces(posToWeld.size());
    simd_float3 bLo{INFINITY, INFINITY, INFINITY}, bHi{-INFINITY, -INFINITY, -INFINITY};

    for (size_t f = 0; f < nf; ++f) {
        const uint32_t i0 = mesh.triangles[3 * f], i1 = mesh.triangles[3 * f + 1],
                       i2 = mesh.triangles[3 * f + 2];
        const auto toF = [&](uint32_t idx) {
            const auto& v = mesh.positions[idx];
            return simd_float3{float(v.x), float(v.y), float(v.z)};
        };
        const simd_float3 p0 = toF(i0), p1 = toF(i1), p2 = toF(i2);
        bLo = simd_min(bLo, simd_min(p0, simd_min(p1, p2)));
        bHi = simd_max(bHi, simd_max(p0, simd_max(p1, p2)));
        const simd_float3 c = simd_cross(p1 - p0, p2 - p0);
        const float cl = simd_length(c);
        faceNormals[f] = cl > 1e-11f ? (c / cl) : simd_float3{0.f, 1.f, 0.f};
        weldFaces[vertWeld[i0]].push_back(f);
        weldFaces[vertWeld[i1]].push_back(f);
        weldFaces[vertWeld[i2]].push_back(f);
    }

    constexpr float kCreaseCos = 0.45f;
    std::vector<ClayVertex> gpuVerts;
    gpuVerts.reserve(nf * 3);
    for (size_t f = 0; f < nf; ++f) {
        const simd_float3 fn = faceNormals[f];
        if (simd_length(fn) < 0.5f)
            continue;
        for (int k = 0; k < 3; ++k) {
            const uint32_t vi = mesh.triangles[3 * f + size_t(k)];
            const auto& p = mesh.positions[vi];
            simd_float3 acc{0.f, 0.f, 0.f};
            const auto& adj = weldFaces[vertWeld[vi]];
            // Cap per-vertex adjacency scan on ultra-dense hubs
            const size_t lim = std::min<size_t>(adj.size(), 32);
            for (size_t j = 0; j < lim; ++j) {
                const simd_float3 afn = faceNormals[adj[j]];
                if (simd_dot(fn, afn) >= kCreaseCos)
                    acc += afn;
            }
            const simd_float3 vn = simd_length(acc) > 1e-6f ? simd_normalize(acc) : fn;
            gpuVerts.push_back(
                {{float(p.x), float(p.y), float(p.z), 1.f}, {vn.x, vn.y, vn.z, 1.f}});
        }
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !device.supportsRaytracing)
            throw std::runtime_error("Metal raytracing device unavailable for light sweep");
        id<MTLCommandQueue> queue = [device newCommandQueue];

        NSError* err = nil;
        MTLCompileOptions* compOpts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [device newLibraryWithSource:kClaySweepShader
                                                  options:compOpts
                                                    error:&err];
        if (!lib) {
            const std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown";
            throw std::runtime_error("Failed compiling Metal clay sweep shader: " + msg);
        }

        MTLRenderPipelineDescriptor* pDesc = [MTLRenderPipelineDescriptor new];
        pDesc.vertexFunction = [lib newFunctionWithName:@"clay_vs"];
        pDesc.fragmentFunction = [lib newFunctionWithName:@"clay_fs"];
        pDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        pDesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> pipe = [device newRenderPipelineStateWithDescriptor:pDesc
                                                                                 error:&err];
        if (!pipe)
            throw std::runtime_error("Failed creating Metal render pipeline for light sweep");

        MTLDepthStencilDescriptor* dDesc = [MTLDepthStencilDescriptor new];
        dDesc.depthCompareFunction = MTLCompareFunctionLess;
        dDesc.depthWriteEnabled = YES;
        id<MTLDepthStencilState> depthState = [device newDepthStencilStateWithDescriptor:dDesc];

        const int W = options.width, H = options.height;
        MTLTextureDescriptor* tDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:NSUInteger(W)
                                                              height:NSUInteger(H)
                                                           mipmapped:NO];
        tDesc.usage = MTLTextureUsageRenderTarget;
        tDesc.storageMode = MTLStorageModeShared;
        id<MTLTexture> colorTex = [device newTextureWithDescriptor:tDesc];

        tDesc.pixelFormat = MTLPixelFormatDepth32Float;
        tDesc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> depthTex = [device newTextureWithDescriptor:tDesc];

        id<MTLBuffer> vBuf = [device newBufferWithBytes:gpuVerts.data()
                                                 length:gpuVerts.size() * sizeof(ClayVertex)
                                                options:MTLResourceStorageModeShared];

        // Build hardware BVH once for the static posed geometry!
        auto* gDesc = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        gDesc.vertexBuffer = vBuf;
        gDesc.vertexStride = sizeof(ClayVertex);
        gDesc.vertexFormat = MTLAttributeFormatFloat3;
        gDesc.triangleCount = gpuVerts.size() / 3;
        gDesc.opaque = YES;
        auto* aDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        aDesc.geometryDescriptors = @[ gDesc ];
        const auto aSizes = [device accelerationStructureSizesWithDescriptor:aDesc];
        id<MTLAccelerationStructure> accel =
            [device newAccelerationStructureWithSize:aSizes.accelerationStructureSize];
        id<MTLBuffer> scratch =
            [device newBufferWithLength:std::max<NSUInteger>(1, aSizes.buildScratchBufferSize)
                                options:MTLResourceStorageModePrivate];
        {
            id<MTLCommandBuffer> buildCmd = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> asEnc =
                [buildCmd accelerationStructureCommandEncoder];
            [asEnc buildAccelerationStructure:accel
                                   descriptor:aDesc
                                scratchBuffer:scratch
                          scratchBufferOffset:0];
            [asEnc endEncoding];
            [buildCmd commit];
            [buildCmd waitUntilCompleted];
        }

        const simd_float3 center{float(options.centerM[0]), float(options.centerM[1]),
                                 float(options.centerM[2])};
        const simd_float3 tw = simd_normalize(simd_float3{float(options.towardCamera[0]),
                                                          float(options.towardCamera[1]),
                                                          float(options.towardCamera[2])});
        const simd_float3 upIn = simd_normalize(
            simd_float3{float(options.up[0]), float(options.up[1]), float(options.up[2])});
        const simd_float3 camRight = simd_normalize(simd_cross(upIn, tw));
        const simd_float3 camUp = simd_cross(tw, camRight);

        const float sceneDiag = std::max(0.5f, simd_length(bHi - bLo));
        const simd_float3 eye = center + tw * (sceneDiag * 2.2f);
        const float orthoW = float(options.orthoWidthM);
        const float orthoH = orthoW * float(H) / float(W);
        const simd_float4x4 vp = simd_mul(makeOrtho(orthoW, orthoH, sceneDiag * 6.0f),
                                          makeLookAt(eye, center, camUp));

        std::unique_ptr<VideoRecorder> recorder;
        if (!options.outVideoPath.empty()) {
            fs::create_directories(fs::path(options.outVideoPath).parent_path());
            recorder = std::make_unique<VideoRecorder>(
                VideoSpec{options.outVideoPath, W, H, options.fps, false});
        }

        // Capture 5 canonical raking angles for the contact strip:
        // 0: High Overhead (+66 deg), 1: Left Grazing, 2: Studio 3/4 Key, 3: Right Grazing, 4: Low Upward Grazing (-38 deg)
        const std::array<int, 5> stripFrames = {
            0, int(options.frames * 0.25), int(options.frames * 0.50), int(options.frames * 0.75),
            std::min(options.frames - 1, int(options.frames * 0.88))};
        const std::array<std::string, 5> stripLabels = {
            "1. Overhead (+66 deg)", "2. Left Raking (-68 deg)", "3. Studio Key (+46 deg)",
            "4. Right Raking (+68 deg)", "5. Upward Grazing (-38 deg)"};
        std::array<std::vector<uint8_t>, 5> stripBuffers;

        int minPeakRow = H, maxPeakRow = 0;
        double sumContrast = 0.0, maxContrast = 0.0;
        int validProbeFrames = 0;

        std::vector<uint8_t> frameBGRA(size_t(W) * H * 4, 0);

        for (int f = 0; f < options.frames; ++f) {
            const double u = double(f) / double(options.frames);
            const double ang = 2.0 * std::numbers::pi * u;
            // Smooth closed 3D raking-light trajectory in camera space:
            // sweeps overhead (+66 deg) -> left raking -> studio 3/4 -> right raking -> upward grazing (-38 deg)!
            const double elevDeg = 14.0 + 52.0 * std::cos(ang);
            const double azimDeg = -68.0 * std::sin(ang);
            const double er = elevDeg * std::numbers::pi / 180.0;
            const double ar = azimDeg * std::numbers::pi / 180.0;

            const simd_float3 keyWorld = simd_normalize(
                camRight * float(std::cos(er) * std::sin(ar)) + camUp * float(std::sin(er)) +
                tw * float(std::max(0.28, std::cos(er) * std::cos(ar))));
            const simd_float3 fillWorld =
                simd_normalize(-camRight * 0.45f + camUp * 0.25f + tw * 0.85f);

            SweepUniforms uni{vp,
                              {eye.x, eye.y, eye.z, 1.f},
                              {keyWorld.x, keyWorld.y, keyWorld.z, 0.f},
                              {fillWorld.x, fillWorld.y, fillWorld.z, 0.f},
                              {sceneDiag, 0.46f, 0.065f, 0.f}};

            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
            pass.colorAttachments[0].texture = colorTex;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            // Match neutral dark-slate studio backdrop (RGB ~ 43, 47, 51)
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.024, 0.028, 0.033, 1.0);
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.depthAttachment.texture = depthTex;
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.clearDepth = 1.0;
            pass.depthAttachment.storeAction = MTLStoreActionDontCare;

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];
            [enc setRenderPipelineState:pipe];
            [enc setDepthStencilState:depthState];
            [enc setVertexBuffer:vBuf offset:0 atIndex:0];
            [enc setVertexBytes:&uni length:sizeof(uni) atIndex:1];
            [enc setFragmentBytes:&uni length:sizeof(uni) atIndex:1];
            [enc setFragmentAccelerationStructure:accel atBufferIndex:2];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle
                    vertexStart:0
                    vertexCount:gpuVerts.size()];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            [colorTex getBytes:frameBGRA.data()
                   bytesPerRow:size_t(W) * 4
                    fromRegion:MTLRegionMake2D(0, 0, NSUInteger(W), NSUInteger(H))
                   mipmapLevel:0];

            // Measure traveling highlight row & groove contrast inside probe ROI
            if (options.hasProbeROI) {
                const int x0 = std::clamp(options.probeROIPx[0], 0, W - 1);
                const int y0 = std::clamp(options.probeROIPx[1], 0, H - 1);
                const int x1 = std::clamp(options.probeROIPx[2], x0, W - 1);
                const int y1 = std::clamp(options.probeROIPx[3], y0 + 1, H - 1);
                double rowMinLum = 255.0, rowMaxLum = 0.0;
                int bestRow = y0;
                for (int ry = y0; ry <= y1; ++ry) {
                    double rSum = 0.0;
                    for (int rx = x0; rx <= x1; ++rx) {
                        const size_t off = (size_t(ry) * W + rx) * 4;
                        // BGRA layout
                        const double lum = 0.0722 * frameBGRA[off + 0] +
                                           0.7152 * frameBGRA[off + 1] +
                                           0.2126 * frameBGRA[off + 2];
                        rSum += lum;
                    }
                    const double rMean = rSum / double(x1 - x0 + 1);
                    if (rMean < rowMinLum)
                        rowMinLum = rMean;
                    if (rMean > rowMaxLum) {
                        rowMaxLum = rMean;
                        bestRow = ry;
                    }
                }
                minPeakRow = std::min(minPeakRow, bestRow);
                maxPeakRow = std::max(maxPeakRow, bestRow);
                const double c = rowMaxLum - rowMinLum;
                sumContrast += c;
                maxContrast = std::max(maxContrast, c);
                ++validProbeFrames;
            }

            for (size_t si = 0; si < stripFrames.size(); ++si) {
                if (f == stripFrames[si]) {
                    stripBuffers[si] = frameBGRA;
                    drawCaptionOnBGRA(stripBuffers[si], W, H, stripLabels[si], 16, 26);
                }
            }

            if (recorder) {
                if (!recorder->pushBGRA(frameBGRA.data(), size_t(W) * 4))
                    throw std::runtime_error("VideoRecorder pushBGRA failed: " + recorder->error());
            }
        }

        if (recorder && !recorder->finish())
            throw std::runtime_error("VideoRecorder finish failed: " + recorder->error());

        if (!options.outStripPath.empty()) {
            const int stripW = W * 5;
            std::vector<uint8_t> stripBGRA(size_t(stripW) * H * 4, 0);
            for (size_t si = 0; si < 5; ++si) {
                const auto& panel =
                    stripBuffers[si].empty() ? frameBGRA : stripBuffers[si];
                for (int ry = 0; ry < H; ++ry) {
                    std::copy_n(panel.data() + size_t(ry) * W * 4, size_t(W) * 4,
                                stripBGRA.data() + (size_t(ry) * stripW + si * W) * 4);
                }
            }
            saveBGRA8PNG(fs::path(options.outStripPath), stripBGRA.data(), stripW, H);
        }

        J report = {{"ok", true},
                    {"schema", "forge.reference-light-sweep/1"},
                    {"glb_path", fs::absolute(options.glbPath).string()},
                    {"frames", options.frames},
                    {"fps", options.fps},
                    {"resolution", {W, H}},
                    {"ortho_width_m", options.orthoWidthM},
                    {"gpu", [[device name] UTF8String]}};
        if (!options.outVideoPath.empty())
            report["video_path"] = fs::absolute(options.outVideoPath).string();
        if (!options.outStripPath.empty())
            report["strip_path"] = fs::absolute(options.outStripPath).string();
        if (options.hasProbeROI && validProbeFrames > 0) {
            report["probe_roi_px"] = {options.probeROIPx[0], options.probeROIPx[1],
                                      options.probeROIPx[2], options.probeROIPx[3]};
            report["highlight_row_span_px"] = {minPeakRow, maxPeakRow};
            report["highlight_vertical_travel_px"] = maxPeakRow - minPeakRow;
            report["mean_lip_to_groove_contrast_lum"] = sumContrast / double(validProbeFrames);
            report["peak_lip_to_groove_contrast_lum"] = maxContrast;
        }
        if (!options.outReportPath.empty())
            writeJSONAtomically(fs::absolute(options.outReportPath), report);
        return report;
    }
}

nlohmann::json renderRakingLightClaySweepJSON(const nlohmann::json& req,
                                              const std::string& baseDir) {
    const fs::path dir = baseDir.empty() ? fs::current_path() : fs::path(baseDir);
    auto resolve = [&](const std::string& p) {
        return p.empty() ? std::string{} : (dir / p).lexically_normal().string();
    };
    RakingLightSweepOptions opts;
    opts.glbPath = resolve(req.at("path").get<std::string>());
    opts.outVideoPath = resolve(req.value("out_video", req.value("out", std::string{})));
    opts.outStripPath = resolve(req.value("out_strip", std::string{}));
    opts.outReportPath = resolve(req.value("report", std::string{}));
    if (req.contains("center_m"))
        opts.centerM = {req.at("center_m")[0].get<double>(), req.at("center_m")[1].get<double>(),
                        req.at("center_m")[2].get<double>()};
    if (req.contains("toward_camera"))
        opts.towardCamera = {req.at("toward_camera")[0].get<double>(),
                             req.at("toward_camera")[1].get<double>(),
                             req.at("toward_camera")[2].get<double>()};
    if (req.contains("up"))
        opts.up = {req.at("up")[0].get<double>(), req.at("up")[1].get<double>(),
                   req.at("up")[2].get<double>()};
    opts.orthoWidthM = req.value("ortho_width_m", opts.orthoWidthM);
    opts.width = req.value("width", opts.width);
    opts.height = req.value("height", opts.height);
    opts.frames = req.value("frames", opts.frames);
    opts.fps = req.value("fps", opts.fps);
    if (req.contains("probe_roi_px")) {
        opts.hasProbeROI = true;
        opts.probeROIPx = {req.at("probe_roi_px")[0].get<int>(),
                           req.at("probe_roi_px")[1].get<int>(),
                           req.at("probe_roi_px")[2].get<int>(),
                           req.at("probe_roi_px")[3].get<int>()};
    }
    return renderRakingLightClaySweep(opts);
}

} // namespace forge
