#include "forge/Preview.hpp"
#include "forge/Atmosphere.hpp"
#include "forge/CharacterVision.hpp"
#include "forge/Materials.hpp"
#include "forge/Physics.hpp"
#include "forge/Rigging.hpp"
#include "forge/StdLib.hpp"
#include "forge/Video.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <simd/simd.h>
#include <sstream>
namespace forge {
using J = nlohmann::json;
namespace fs = std::filesystem;

struct GPUVertex {
    simd_float4 position, normal, color;
    simd_float4 emission{};
};
struct Uniforms {
    simd_float4x4 vp;
    simd_float4 eye;
    simd_float4 options;
};

static simd_float3 toGPU(Vec3 p) { return {float(p.x), float(p.y), float(p.z)}; }

static simd_float4x4 look(simd_float3 eye, simd_float3 center, simd_float3 up) {
    auto z = simd_normalize(eye - center), x = simd_normalize(simd_cross(up, z)),
         y = simd_cross(z, x);
    return simd_float4x4{{simd_float4{x.x, y.x, z.x, 0}, simd_float4{x.y, y.y, z.y, 0},
                          simd_float4{x.z, y.z, z.z, 0},
                          simd_float4{-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1}}};
}

static simd_float4x4 ortho(float width, float height, float far) {
    return simd_float4x4{{simd_float4{2 / width, 0, 0, 0}, simd_float4{0, 2 / height, 0, 0},
                          simd_float4{0, 0, -1 / far, 0}, simd_float4{0, 0, 0, 1}}};
}

static NSString* source = @R"MSL(
#include <metal_stdlib>
#if FORGE_METAL_RT
#include <metal_raytracing>
#endif
using namespace metal;
#if FORGE_METAL_RT
using namespace metal::raytracing;
#endif
struct V {float4 position,normal,color,emission;};
struct U {float4x4 vp;float4 eye,options;};
struct O {float4 position [[position]];float3 world;float4 normalRough;float4 colorMetal;float3 emission;};
static float h31(float3 p){p=fract(p*float3(443.897f,441.423f,437.195f));p+=dot(p,p.yzx+19.19f);return fract((p.x+p.y)*p.z);}
static float n3(float3 p){float3 i=floor(p),f=fract(p);f=f*f*(3.f-2.f*f);return mix(mix(mix(h31(i),h31(i+float3(1,0,0)),f.x),mix(h31(i+float3(0,1,0)),h31(i+float3(1,1,0)),f.x),f.y),mix(mix(h31(i+float3(0,0,1)),h31(i+float3(1,0,1)),f.x),mix(h31(i+float3(0,1,1)),h31(i+float3(1,1,1)),f.x),f.y),f.z);}
vertex O vs(uint id [[vertex_id]],const device V* data [[buffer(0)]],constant U& u [[buffer(1)]]){
    V v=data[id];O o;o.world=v.position.xyz;o.position=u.vp*float4(v.position.xyz,1.f);o.normalRough=v.normal;o.colorMetal=v.color;o.emission=v.emission.xyz;return o;
}
#if FORGE_METAL_RT
fragment float4 fs(O in [[stage_in]],constant U& u [[buffer(1)]],primitive_acceleration_structure accel [[buffer(2)]]){
#else
fragment float4 fs(O in [[stage_in]],constant U& u [[buffer(1)]]){
#endif
    if(u.options.x>.5&&in.world.y>u.options.y)discard_fragment();
    float3 n=normalize(in.normalRough.xyz);
    if(length(in.normalRough.xyz)<.1)return float4(in.colorMetal.xyz,1);
    if(!isfinite(n.x))n=float3(0,1,0);
    float3 key=normalize(float3(-3,6,4)),fill=normalize(float3(4,2,-2));
    if(u.options.z<.5){
        float nl=max(0.f,dot(n,key)),nf=max(0.f,dot(n,fill));
        float rim=pow(1-max(0.f,dot(n,normalize(u.eye.xyz-in.world))),3);
        float3 c=in.colorMetal.xyz*(.22+.62*nl+.18*nf)+.05*rim;
        return float4(pow(clamp(c,0.f,1.f),float3(1.f/2.2f)),1);
    }
    // Instant 3D UV-free GGX PBR (hardware raytraced shadows + AO when supported; raster fallback otherwise)
#if FORGE_METAL_RT
    float diag=max(0.3f,u.options.w);
    float bias=diag*1.2e-3f;
    intersector<triangle_data> inter;
    inter.accept_any_intersection(true);
    ray sray;sray.origin=in.world+n*bias;sray.direction=key;sray.min_distance=bias*.5f;sray.max_distance=diag*3.f;
    float shadow=inter.intersect(sray,accel).type==intersection_type::none?1.f:0.18f;
    float3 up=abs(n.x)>.9f?float3(0,0,1):float3(1,0,0);
    float3 T=normalize(cross(up,n)),B=cross(n,T);
    uint occ=0u;
    for(uint i=0u;i<12u;i++){
        float phi=float(i)*2.3999632f;
        float zc=sqrt((float(i)+.5f)/12.f),sr=sqrt(max(0.f,1.f-zc*zc));
        float3 d=normalize(T*(cos(phi)*sr)+B*(sin(phi)*sr)+n*zc);
        ray aray;aray.origin=in.world+n*bias;aray.direction=d;aray.min_distance=bias*.5f;aray.max_distance=diag*.45f;
        if(inter.intersect(aray,accel).type!=intersection_type::none)occ++;
    }
    float ao=1.f-float(occ)/12.f;
#else
    float shadow=1.f;
    float ao=1.f;
#endif
    float grain=0.88f+0.24f*n3(in.world*10.f);
    float3 albedo=clamp(in.colorMetal.xyz*grain,0.f,1.f);
    float rough=clamp(in.normalRough.w+(1.f-ao)*.1f,0.06f,1.f);
    float metallic=clamp(in.colorMetal.w,0.f,1.f);
    float3 Vdir=normalize(u.eye.xyz-in.world);
    float3 H=normalize(key+Vdir);
    float NoV=max(1e-4f,dot(n,Vdir)),NoL=max(0.f,dot(n,key)),NoH=max(0.f,dot(n,H)),VoH=max(0.f,dot(Vdir,H));
    float a2=rough*rough*rough*rough;
    float denom=(NoH*NoH*(a2-1.f)+1.f);
    float D=a2/(3.14159265f*denom*denom+1e-6f);
    float k=(rough+1.f)*(rough+1.f)/8.f;
    float G=(NoV/(NoV*(1.f-k)+k))*(NoL/(NoL*(1.f-k)+k));
    float3 F0=mix(float3(0.04f),albedo,metallic);
    float3 F=F0+(1.f-F0)*pow(1.f-VoH,5.f);
    float3 spec=(D*G*F)/max(1e-4f,4.f*NoV*NoL);
    float3 kd=(1.f-F)*(1.f-metallic);
    float3 sunRadiance=float3(2.5f,2.38f,2.2f);
    float3 direct=(kd*albedo/3.14159265f+spec)*sunRadiance*NoL*shadow;
    float3 sky=mix(float3(0.10f,0.09f,0.08f),float3(0.32f,0.38f,0.48f),n.y*.5f+.5f);
    float3 ambient=(kd*albedo*sky + F0*sky*(1.f-rough*.7f))*ao;
    float3 col=direct+ambient+kd*albedo*max(0.f,dot(n,fill))*0.16f*ao+in.emission;
    // ACES filmic tonemap + gamma
    col=(col*(2.51f*col+0.03f))/(col*(2.43f*col+0.59f)+0.14f);
    return float4(pow(clamp(col,0.f,1.f),float3(1.f/2.2f)),1.f);
}
)MSL";

namespace gpu {
bool supportsRaytracing() {
    @autoreleasepool {
        if (const char* env = std::getenv("FORGE_DISABLE_METAL_RAYTRACING");
            env && env[0] != '\0' && std::string(env) != "0") {
            return false;
        }
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device && device.supportsRaytracing;
    }
}
} // namespace gpu

static void png(const fs::path& path, const uint8_t* bytes, int width, int height) {
    auto space = CGColorSpaceCreateDeviceRGB();
    auto context = CGBitmapContextCreate(
        const_cast<uint8_t*>(bytes), width, height, 8, width * 4, space,
        CGBitmapInfo(kCGBitmapByteOrder32Little) | CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
    CGColorSpaceRelease(space);
    if (!context) {
        throw std::runtime_error("cannot create PNG context");
    }
    auto image = CGBitmapContextCreateImage(context);
    auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.string().size(), false);
    auto out = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    if (!out) {
        CFRelease(url);
        CGImageRelease(image);
        CGContextRelease(context);
        throw std::runtime_error("cannot create PNG destination");
    }
    CGImageDestinationAddImage(out, image, nullptr);
    bool ok = CGImageDestinationFinalize(out);
    CFRelease(out);
    CFRelease(url);
    CGImageRelease(image);
    CGContextRelease(context);
    if (!ok) {
        throw std::runtime_error("PNG save failed");
    }
}

static void text(CGContextRef context, float x, float y, const std::string& s) {
    CFStringRef string = CFStringCreateWithCString(nullptr, s.c_str(), kCFStringEncodingUTF8);
    auto font = CTFontCreateWithName(CFSTR("Menlo"), 12, nullptr);
    const void* keys[] = {kCTFontAttributeName, kCTForegroundColorFromContextAttributeName};
    const void* vals[] = {font, kCFBooleanTrue};
    auto attrs = CFDictionaryCreate(nullptr, keys, vals, 2, &kCFTypeDictionaryKeyCallBacks,
                                    &kCFTypeDictionaryValueCallBacks);
    auto attributed = CFAttributedStringCreate(nullptr, string, attrs);
    auto line = CTLineCreateWithAttributedString(attributed);
    CGContextSetRGBFillColor(context, .78, .82, .87, 1);
    CGContextSetTextPosition(context, x, y);
    CTLineDraw(line, context);
    CFRelease(line);
    CFRelease(attributed);
    CFRelease(attrs);
    CFRelease(font);
    CFRelease(string);
}

class Renderer {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLRenderPipelineState> pipelineRaster;
    id<MTLRenderPipelineState> pipelineRT;
    id<MTLDepthStencilState> depth;
    id<MTLDepthStencilState> depthXray;
    id<MTLTexture> color, z;
    bool supportsRT{false};
    int width, height;

    id<MTLRenderPipelineState> buildPipeline(bool enableRT) {
        NSError* error = nil;
        auto* opts = [MTLCompileOptions new];
        opts.preprocessorMacros = @{@"FORGE_METAL_RT" : enableRT ? @1 : @0};
        auto lib = [device newLibraryWithSource:source options:opts error:&error];
        if (!lib) {
            throw std::runtime_error(std::string("Forge preview shader: ") +
                                     ((error && error.localizedDescription.UTF8String)
                                          ? error.localizedDescription.UTF8String
                                          : "compile failed"));
        }
        auto p = [MTLRenderPipelineDescriptor new];
        p.vertexFunction = [lib newFunctionWithName:@"vs"];
        p.fragmentFunction = [lib newFunctionWithName:@"fs"];
        p.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        p.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        auto pso = [device newRenderPipelineStateWithDescriptor:p error:&error];
        if (!pso) {
            throw std::runtime_error("Forge preview pipeline failed");
        }
        return pso;
    }

  public:
    std::string gpu;
    std::vector<uint8_t> pixels;
    simd_float4x4 matrix;
    Renderer(int w, int h) : width(w), height(h), pixels(w * h * 4) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            throw std::runtime_error("Metal GPU is unavailable");
        }
        gpu = device.name.UTF8String;
        supportsRT = gpu::supportsRaytracing();
        queue = [device newCommandQueue];
        pipelineRaster = buildPipeline(false);
        if (supportsRT) {
            pipelineRT = buildPipeline(true);
        }
        auto d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = MTLCompareFunctionLessEqual;
        d.depthWriteEnabled = YES;
        depth = [device newDepthStencilStateWithDescriptor:d];
        auto dx = [MTLDepthStencilDescriptor new];
        dx.depthCompareFunction = MTLCompareFunctionAlways;
        dx.depthWriteEnabled = NO;
        depthXray = [device newDepthStencilStateWithDescriptor:dx];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                     width:w
                                                                    height:h
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        color = [device newTextureWithDescriptor:td];
        td.pixelFormat = MTLPixelFormatDepth32Float;
        td.storageMode = MTLStorageModePrivate;
        z = [device newTextureWithDescriptor:td];
    }

    void renderMeshes(const std::vector<Mesh>& meshes,
                      const std::vector<std::map<std::string, Socket>>& socketSets, simd_float3 lo,
                      simd_float3 hi, simd_float3 direction, bool wire, bool sockets, bool slice,
                      bool transparentCutout = false, bool pbr = false,
                      const std::vector<std::pair<Vec3, Vec3>>& boneSegments = {},
                      const std::map<std::string, LayeredMaterialDef>& customMats = {}) {
        auto center = (lo + hi) * .5f;
        float diameter = std::max(.5f, simd_length(hi - lo)), scale = diameter * 1.14f;
        auto eye = center + simd_normalize(direction) * diameter * 2.2f;
        auto up = std::abs(direction.y) > .99f ? simd_float3{0, 0, -1} : simd_float3{0, 1, 0};
        matrix = simd_mul(ortho(scale * float(width) / height, scale, diameter * 6),
                          look(eye, center, up));
        Uniforms u{matrix,
                   {eye.x, eye.y, eye.z, 1},
                   {slice ? 1.f : 0.f, center.y, pbr ? 1.f : 0.f, diameter}};
        std::vector<GPUVertex> triangles, lines, xrayLines;
        auto line = [&](simd_float3 a, simd_float3 b, simd_float3 c) {
            for (auto p : {a, b}) {
                lines.push_back({{p.x, p.y, p.z, 1}, {0, 0, 0, 0}, {c.x, c.y, c.z, 1}});
            }
        };
        auto xrayLine = [&](simd_float3 a, simd_float3 b, simd_float3 c) {
            for (auto p : {a, b}) {
                xrayLines.push_back({{p.x, p.y, p.z, 1}, {0, 0, 0, 0}, {c.x, c.y, c.z, 1}});
            }
        };

        for (size_t idx = 0; idx < meshes.size(); idx++) {
            const auto& m = meshes[idx];
            for (size_t i = 0; i < m.triangles.size(); i += 3) {
                simd_float3 points[3];
                for (int k = 0; k < 3; k++) {
                    points[k] = toGPU(m.positions.at(m.triangles[i + k]));
                }
                auto normal = simd_cross(points[1] - points[0], points[2] - points[0]);
                float length = simd_length(normal);
                if (length < 1e-10) {
                    continue;
                }
                normal /= length;
                simd_float3 shade{.47f, .49f, .52f};
                simd_float4 emission{};
                float rough = 0.70f, metallic = 0.0f;
                if (!wire && i / 3 < m.faceMaterials.size()) {
                    const auto& material = m.faceMaterials[i / 3];
                    if (material != "unassigned") {
                        auto spec = resolveEffectiveMaterial(material, customMats);
                        shade = {spec.albedo[0], spec.albedo[1], spec.albedo[2]};
                        rough = spec.roughness;
                        metallic = spec.metallic;
                        if (pbr) {
                            if (auto it = customMats.find(material); it != customMats.end()) {
                                const auto& e = it->second.emissive;
                                emission = {e[0], e[1], e[2], 0};
                            }
                        }
                    }
                }
                const bool textured = !wire && m.vertexColors.size() == m.positions.size();
                for (int k = 0; k < 3; k++) {
                    auto p = points[k];
                    simd_float3 colour = shade;
                    if (textured) {
                        const auto& c = m.vertexColors[m.triangles[i + size_t(k)]];
                        colour = {c[0], c[1], c[2]};
                    }
                    triangles.push_back({{p.x, p.y, p.z, 1},
                                         {normal.x, normal.y, normal.z, textured ? 0.78f : rough},
                                         {colour.x, colour.y, colour.z, textured ? 0.f : metallic},
                                         emission});
                }
            }
            if (sockets && idx < socketSets.size()) {
                size_t count = 0;
                for (const auto& [label, s] : socketSets[idx]) {
                    if (label.rfind("node.", 0) == 0) {
                        continue;
                    }
                    if (++count > 24) {
                        break;
                    }
                    auto p = toGPU(s.position);
                    auto ax = socketAxes(s);
                    float size = diameter * .045f;
                    xrayLine(p, p + toGPU(ax[0]) * size, simd_float3{1, .15, .12});
                    xrayLine(p, p + toGPU(ax[1]) * size, simd_float3{.1, 1, .25});
                    xrayLine(p, p + toGPU(ax[2]) * size, simd_float3{.1, .4, 1});
                }
            }
        }
        if (sockets) {
            for (const auto& [ba, bb] : boneSegments) {
                xrayLine(toGPU(ba), toGPU(bb), simd_float3{0.98f, 0.82f, 0.18f});
            }
        }

        if (!transparentCutout) {
            int radius = std::min(30, int(std::ceil(diameter)));
            for (int i = -radius; i <= radius; i++) {
                float base = std::floor(lo.y * 100) / 100 - .002f;
                line(simd_float3{float(i), base, float(-radius)},
                     simd_float3{float(i), base, float(radius)}, simd_float3{.12, .15, .18});
                line(simd_float3{float(-radius), base, float(i)},
                     simd_float3{float(radius), base, float(i)}, simd_float3{.12, .15, .18});
            }
            auto base = simd_float3{lo.x - .15f, lo.y, center.z};
            line(base, base + simd_float3{0, 1.75f, 0}, simd_float3{.55, .63, .70});
        }

        auto cmd = [queue commandBuffer];
        const bool useRT = supportsRT && pbr;
        id<MTLAccelerationStructure> accel = nil;
        id<MTLBuffer> vertexBuffer = nil;
        if (!triangles.empty() || useRT) {
            // The raster and ray-tracing passes consume the same triangle soup. Positions
            // begin each interleaved vertex, so the BVH needs no additional vertex/index copy.
            const GPUVertex emptyGeometry[3] = {{{0, -1000, 0, 1}, {}, {}},
                                                {{.01f, -1000, 0, 1}, {}, {}},
                                                {{0, -1000, .01f, 1}, {}, {}}};
            vertexBuffer =
                [device newBufferWithBytes:triangles.empty() ? emptyGeometry : triangles.data()
                                    length:std::max<size_t>(3, triangles.size()) * sizeof(GPUVertex)
                                   options:MTLResourceStorageModeShared];
        }
        if (useRT) {
            auto* gDesc = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            gDesc.vertexBuffer = vertexBuffer;
            gDesc.vertexStride = sizeof(GPUVertex);
            gDesc.vertexFormat = MTLAttributeFormatFloat3;
            gDesc.triangleCount = std::max<size_t>(1, triangles.size() / 3);
            gDesc.opaque = YES;
            auto* aDesc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            aDesc.geometryDescriptors = @[ gDesc ];
            auto aSizes = [device accelerationStructureSizesWithDescriptor:aDesc];
            accel = [device newAccelerationStructureWithSize:aSizes.accelerationStructureSize];
            auto aScratch =
                [device newBufferWithLength:std::max<NSUInteger>(1, aSizes.buildScratchBufferSize)
                                    options:MTLResourceStorageModePrivate];
            auto asEnc = [cmd accelerationStructureCommandEncoder];
            [asEnc buildAccelerationStructure:accel
                                   descriptor:aDesc
                                scratchBuffer:aScratch
                          scratchBufferOffset:0];
            [asEnc endEncoding];
        }

        auto pass = [MTLRenderPassDescriptor new];
        pass.colorAttachments[0].texture = color;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = transparentCutout
                                                  ? MTLClearColorMake(0, 0, 0, 0)
                                                  : MTLClearColorMake(.028, .038, .052, 1);
        pass.depthAttachment.texture = z;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionDontCare;
        pass.depthAttachment.clearDepth = 1;
        auto encoder = [cmd renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:(useRT ? pipelineRT : pipelineRaster)];
        [encoder setDepthStencilState:depth];
        [encoder setVertexBytes:&u length:sizeof(u) atIndex:1];
        [encoder setFragmentBytes:&u length:sizeof(u) atIndex:1];
        if (useRT) {
            [encoder useResource:vertexBuffer
                           usage:MTLResourceUsageRead
                          stages:MTLRenderStageFragment];
            [encoder setFragmentAccelerationStructure:accel atBufferIndex:2];
        }
        if (!triangles.empty()) {
            [encoder setVertexBuffer:vertexBuffer offset:0 atIndex:0];
            if (wire) {
                [encoder setTriangleFillMode:MTLTriangleFillModeLines];
            }
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:triangles.size()];
            [encoder setTriangleFillMode:MTLTriangleFillModeFill];
        }
        if (!lines.empty()) {
            auto buffer = [device newBufferWithBytes:lines.data()
                                              length:lines.size() * sizeof(GPUVertex)
                                             options:MTLResourceStorageModeShared];
            [encoder setVertexBuffer:buffer offset:0 atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:lines.size()];
        }
        if (!xrayLines.empty()) {
            [encoder setDepthStencilState:depthXray];
            auto buffer = [device newBufferWithBytes:xrayLines.data()
                                              length:xrayLines.size() * sizeof(GPUVertex)
                                             options:MTLResourceStorageModeShared];
            [encoder setVertexBuffer:buffer offset:0 atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeLine
                        vertexStart:0
                        vertexCount:xrayLines.size()];
            [encoder setDepthStencilState:depth];
        }
        [encoder endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status == MTLCommandBufferStatusError) {
            throw std::runtime_error("Metal inspection render failed");
        }
        [color getBytes:pixels.data()
            bytesPerRow:width * 4
             fromRegion:MTLRegionMake2D(0, 0, width, height)
            mipmapLevel:0];
    }

    void render(const RecipeResult& scene, simd_float3 lo, simd_float3 hi, simd_float3 direction,
                bool wire, bool sockets, bool slice, bool transparentCutout = false,
                bool pbr = false) {
        std::vector<Mesh> meshes;
        std::vector<std::map<std::string, Socket>> socks;
        std::vector<std::pair<Vec3, Vec3>> bones;
        for (const auto& name : scene.outputs) {
            const auto& a = scene.assets.at(name);
            meshes.push_back(a.mesh);
            socks.push_back(a.sockets);
            if (sockets && a.rig) {
                for (const auto& j : a.rig->joints) {
                    if (j.parent >= 0) {
                        auto itChild = a.sockets.find("node." + j.name);
                        auto itPar = a.sockets.find("node." + a.rig->joints[size_t(j.parent)].name);
                        if (itChild != a.sockets.end() && itPar != a.sockets.end()) {
                            bones.push_back({itPar->second.position, itChild->second.position});
                        }
                    }
                }
            }
        }
        std::map<std::string, LayeredMaterialDef> customMats;
        if (scene.recipe.is_object() && scene.recipe.contains("materials") &&
            scene.recipe["materials"].is_object()) {
            for (auto& [mName, mJson] : scene.recipe["materials"].items()) {
                customMats[mName] = layeredMaterialFromJSON(mJson);
            }
        }
        renderMeshes(meshes, socks, lo, hi, direction, wire, sockets, slice, transparentCutout, pbr,
                     bones, customMats);
    }
};

static std::pair<simd_float3, simd_float3> bounds(const RecipeResult& r) {
    simd_float3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    for (auto& name : r.outputs) {
        for (auto p : r.assets.at(name).mesh.positions) {
            lo = simd_min(lo, toGPU(p));
            hi = simd_max(hi, toGPU(p));
        }
    }
    if (!std::isfinite(lo.x + hi.x)) {
        throw std::runtime_error("no visible preview geometry");
    }
    return {lo, hi};
}

static void saveJSON(const fs::path& path, const J& value) {
    std::ofstream f(path);
    f << value.dump(2);
    if (!f) {
        throw std::runtime_error("preview report write failed");
    }
}

J inspectVisual(const RecipeResult& result, const std::string& directory,
                const std::vector<std::string>& modes) {
    @autoreleasepool {
        auto start = std::chrono::steady_clock::now();
        fs::path out = fs::absolute(directory);
        fs::create_directories(out);
        Renderer renderer(512, 512);
        auto [lo, hi] = bounds(result);
        std::vector<std::string> passes =
            modes.empty() ? std::vector<std::string>{"clay", "sockets"} : modes;
        J files = J::array();
        J overlayMetrics = J::array();
        const std::array<std::pair<const char*, simd_float3>, 5> views = {
            {{"front", simd_float3{0, 0, -1}},
             {"side", simd_float3{1, 0, 0}},
             {"back", simd_float3{0, 0, 1}},
             {"top", simd_float3{0, 1, 0}},
             {"three_quarter", simd_float3{1, .65f, -1}}}};
        for (auto& mode : passes) {
            if (mode == "overlay") {
                auto concepts = result.recipe.value("concepts", J::array());
                if (concepts.empty()) {
                    throw std::invalid_argument(
                        "inspect overlay requires at least one 'concept' image in the recipe");
                }
                for (size_t plateIndex = 0; plateIndex < concepts.size(); ++plateIndex) {
                    const auto& plate = concepts.at(plateIndex);
                    fs::path conceptPath =
                        plate.value("resolved_path", plate.at("path").get<std::string>());
                    std::string conceptId = plate.value("id", "concept");
                    auto ref = loadReferenceImage(conceptPath.string(), conceptId,
                                                  plate.value("prompt", ""), 512, .88);
                    const auto analysis = analyzeReference(ref);
                    const auto& camera = ref.viewRole == "side"   ? views[1]
                                         : ref.viewRole == "back" ? views[2]
                                                                  : views[0];
                    renderer.render(result, lo, hi, camera.second, false, false, false, true);

                    size_t inter = 0, uni = 0;
                    int sheetW = 1536, sheetH = 560;
                    std::vector<uint8_t> sheet(size_t(sheetW * sheetH * 4), 255);
                    auto space = CGColorSpaceCreateDeviceRGB();
                    auto ctx = CGBitmapContextCreate(
                        sheet.data(), size_t(sheetW), size_t(sheetH), 8, size_t(sheetW * 4), space,
                        CGBitmapInfo(kCGBitmapByteOrder32Little) |
                            CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
                    CGColorSpaceRelease(space);
                    CGContextSetRGBFillColor(ctx, .028, .038, .052, 1);
                    CGContextFillRect(ctx, CGRectMake(0, 0, sheetW, sheetH));

                    for (int y = 0; y < 512; y++) {
                        for (int x = 0; x < 512; x++) {
                            size_t srcIdx = size_t((y * 512 + x) * 4);
                            bool cBit = ref.fgMask[size_t(y * 512 + x)];
                            bool rBit = renderer.pixels[srcIdx + 3] > 32;
                            if (cBit && rBit) {
                                inter++;
                            }
                            if (cBit || rBit) {
                                uni++;
                            }
                            // Panel 0: concept reference over dark slate
                            size_t p0 = size_t(((y + 32) * sheetW + x) * 4);
                            uint8_t ca = ref.rgba[srcIdx + 3];
                            if (ca > 10) {
                                sheet[p0] = ref.rgba[srcIdx + 2];
                                sheet[p0 + 1] = ref.rgba[srcIdx + 1];
                                sheet[p0 + 2] = ref.rgba[srcIdx];
                                sheet[p0 + 3] = 255;
                            }
                            // Panel 1: 50/50 ghosted concept + 3D render overlay
                            size_t p1 = size_t(((y + 32) * sheetW + 512 + x) * 4);
                            int b =
                                (int(sheet[p0]) + int(rBit ? renderer.pixels[srcIdx] : sheet[p0])) /
                                2;
                            int g = (int(sheet[p0 + 1]) +
                                     int(rBit ? renderer.pixels[srcIdx + 1] : sheet[p0 + 1])) /
                                    2;
                            int r = (int(sheet[p0 + 2]) +
                                     int(rBit ? renderer.pixels[srcIdx + 2] : sheet[p0 + 2])) /
                                    2;
                            sheet[p1] = uint8_t(b);
                            sheet[p1 + 1] = uint8_t(g);
                            sheet[p1 + 2] = uint8_t(r);
                            sheet[p1 + 3] = 255;
                            // Panel 2: silhouette drift map (green=match, red=missing concept,
                            // blue=excess 3D)
                            size_t p2 = size_t(((y + 32) * sheetW + 1024 + x) * 4);
                            if (cBit && rBit) {
                                sheet[p2] = 75;
                                sheet[p2 + 1] = 205;
                                sheet[p2 + 2] = 65;
                                sheet[p2 + 3] = 255;
                            } else if (cBit && !rBit) {
                                sheet[p2] = 55;
                                sheet[p2 + 1] = 60;
                                sheet[p2 + 2] = 225;
                                sheet[p2 + 3] = 255;
                            } else if (!cBit && rBit) {
                                sheet[p2] = 235;
                                sheet[p2 + 1] = 130;
                                sheet[p2 + 2] = 45;
                                sheet[p2 + 3] = 255;
                            }
                        }
                    }
                    double iou = uni > 0 ? double(inter) / double(uni) : 0.0;
                    std::ostringstream iouStr;
                    iouStr << std::fixed << std::setprecision(3) << iou;
                    text(ctx, 12, sheetH - 22, "concept / " + conceptId);
                    text(ctx, 524, sheetH - 22,
                         std::string("50-50 reference overlay / ") + camera.first);
                    text(ctx, 1036, sheetH - 22,
                         "silhouette drift (green=match, red=missing, blue=excess) IoU=" +
                             iouStr.str());
                    text(ctx, 12, 4,
                         "Forge concept-overlay diagnostic | quantitative silhouette IoU=" +
                             iouStr.str());
                    CGContextRelease(ctx);
                    auto overlayFile =
                        out / (plateIndex == 0 ? "overlay_contact_sheet.png"
                                               : "overlay_" + std::to_string(plateIndex + 1) +
                                                     "_contact_sheet.png");
                    png(overlayFile, sheet.data(), sheetW, sheetH);
                    files.push_back(overlayFile.string());
                    overlayMetrics.push_back(
                        {{"concept_id", conceptId},
                         {"concept_path", conceptPath.string()},
                         {"reference_role", ref.viewRole},
                         {"camera_view", camera.first},
                         {"silhouette_iou", iou},
                         {"reference_foreground_fraction", analysis.foregroundCoverage},
                         {"sheet", overlayFile.string()}});
                }
                continue;
            }
            if (mode == "cinematic") {
                auto cinRep = renderCinematicSheet(result, out.string());
                for (const auto& f : cinRep["files"]) {
                    files.push_back(f.get<std::string>());
                }
                overlayMetrics.push_back(cinRep);
                continue;
            }
            if (mode == "perceive") {
                auto perRep = renderPerceptionTensor(result, out.string());
                for (const auto& f : perRep["files"]) {
                    files.push_back(f.get<std::string>());
                }
                overlayMetrics.push_back(perRep);
                continue;
            }
            if (mode == "review") {
                auto revRep = renderCharacterReviewSuite(result, out.string());
                for (const auto& f : revRep["files"]) {
                    files.push_back(f.get<std::string>());
                }
                overlayMetrics.push_back(revRep);
                continue;
            }
            if (mode == "sheet_compare") {
                auto scRep = renderSheetCompareSuite(result, out.string());
                for (const auto& f : scRep["files"]) {
                    files.push_back(f.get<std::string>());
                }
                overlayMetrics.push_back(scRep);
                continue;
            }
            if (mode != "clay" && mode != "pbr" && mode != "wireframe" && mode != "sockets" &&
                mode != "slice" && mode != "grip") {
                throw std::invalid_argument(
                    "inspection mode must be clay, pbr, grip, cinematic, perceive, review, "
                    "sheet_compare, wireframe, sockets, slice or overlay");
            }
            // grip: the same lit views, framed tightly on a held prop or else the right hand.
            simd_float3 viewLo = lo, viewHi = hi;
            std::string focusName;
            if (mode == "grip") {
                for (const auto& name : result.outputs) {
                    const auto& sockets = result.assets.at(name).sockets;
                    for (const char* candidate : {"node.HeldProp", "node.RightHand", "node.mixamorig:RightHand",
                                                  "node.LeftHand", "node.mixamorig:LeftHand"}) {
                        auto found = sockets.find(candidate);
                        if (found == sockets.end() || !focusName.empty())
                            continue;
                        focusName = candidate;
                        const simd_float3 focus = toGPU(found->second.position);
                        const float reach = std::max(0.12f, 0.115f * (hi.y - lo.y));
                        viewLo = focus - simd_float3{reach, reach, reach};
                        viewHi = focus + simd_float3{reach, reach, reach};
                    }
                }
                if (focusName.empty())
                    throw std::invalid_argument(
                        "inspect grip needs a shown character with a held prop or a hand joint");
            }
            int sheetWidth = 2560, sheetHeight = 560;
            std::vector<uint8_t> sheet(sheetWidth * sheetHeight * 4, 255);
            auto space = CGColorSpaceCreateDeviceRGB();
            auto context = CGBitmapContextCreate(sheet.data(), sheetWidth, sheetHeight, 8,
                                                 sheetWidth * 4, space,
                                                 CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                                     CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
            CGColorSpaceRelease(space);
            CGContextSetRGBFillColor(context, .028, .038, .052, 1);
            CGContextFillRect(context, CGRectMake(0, 0, sheetWidth, sheetHeight));
            int column = 0;
            for (auto& [name, direction] : views) {
                renderer.render(result, viewLo, viewHi, direction, mode == "wireframe",
                                mode == "sockets", mode == "slice", false, mode == "pbr");
                auto path = out / (mode + "_" + name + ".png");
                png(path, renderer.pixels.data(), 512, 512);
                for (int row = 0; row < 512; row++) {
                    std::copy_n(renderer.pixels.data() + row * 512 * 4, 512 * 4,
                                sheet.data() + ((row + 32) * sheetWidth + column * 512) * 4);
                }
                text(context, float(column * 512 + 12), sheetHeight - 22, mode + " / " + name);
                column++;
                files.push_back(path.string());
            }
            text(context, 12, 4,
                 "Forge native Metal | 1m grid | 1.75m scale bar | geometry diagnostic; visual "
                 "approval pending");
            CGContextRelease(context);
            auto path = out / (mode + "_contact_sheet.png");
            png(path, sheet.data(), sheetWidth, sheetHeight);
            files.push_back(path.string());
        }
        J report = {{"backend", "native Metal"},
                    {"gpu", renderer.gpu},
                    {"files", files},
                    {"elapsed_ms", std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - start)
                                       .count()},
                    {"visual_approval", false},
                    {"notes",
                     {"clay materials are diagnostic; texture and final lighting fidelity are not "
                      "evaluated here",
                      "slice is a clipped view, not a newly capped physical boolean"}}};
        if (!overlayMetrics.empty()) {
            report["overlay_metrics"] = overlayMetrics;
        }
        saveJSON(out / "inspection.json", report);
        return report;
    }
}

J capturePreview(const RecipeResult& result, const std::string& path, int frames, int fps,
                 const std::string& mode, std::function<RecipeResult(double)> frameSource, bool follow) {
    @autoreleasepool {
        if (frames < 1 || frames > 3600 || fps < 1 || fps > 120) {
            throw std::invalid_argument("preview capture requires 1-3600 frames and 1-120 fps");
        }
        if (mode != "turntable" && mode != "animation" && mode != "fracture") {
            throw std::invalid_argument("capture mode must be turntable, animation or fracture");
        }
        if (fs::path(path).has_parent_path()) {
            fs::create_directories(fs::path(path).parent_path());
        }
        Renderer renderer(960, 720);
        auto [lo, hi] = bounds(result);
        if (mode == "animation" && frameSource && frames > 1 && !follow) {
            // A character that travels must stay in view: frame everywhere it goes.
            for (int probe = 0; probe <= 12; ++probe) {
                auto [a, b] = bounds(frameSource(double(frames - 1) * probe / 12.0 / fps));
                lo = {std::min(lo.x, a.x), std::min(lo.y, a.y), std::min(lo.z, a.z)};
                hi = {std::max(hi.x, b.x), std::max(hi.y, b.y), std::max(hi.z, b.z)};
            }
        }
        VideoRecorder video({path, 960, 720, fps, fs::path(path).extension() == ".mov"});
        if (!video.error().empty()) {
            throw std::runtime_error(video.error());
        }

        std::vector<Mesh> fractureBaseShards;
        std::vector<std::vector<RigidPose>> fracturePoses;
        if (mode == "fracture") {
            for (const auto& outName : result.outputs) {
                const auto& asset = result.assets.at(outName);
                if (!asset.shards.empty()) {
                    for (const auto& sh : asset.shards) {
                        fractureBaseShards.push_back(sh);
                    }
                } else {
                    fractureBaseShards.push_back(asset.mesh);
                }
            }
            fracturePoses =
                simulateFractureRigidBodies(fractureBaseShards, frames, fps, double(lo.y), 0.65);
        }

        J timeline = J::array();
        for (int frame = 0; frame < frames; frame++) {
            @autoreleasepool {
                double t = double(frame) / fps;
                double angle =
                    mode == "turntable" ? double(frame) * 6.283185307179586 / frames : .65;
                if (mode == "fracture") {
                    std::vector<Mesh> posedMeshes;
                    posedMeshes.reserve(fractureBaseShards.size());
                    for (size_t i = 0; i < fractureBaseShards.size(); i++) {
                        posedMeshes.push_back(
                            applyRigidPose(fractureBaseShards[i], fracturePoses[size_t(frame)][i]));
                    }
                    renderer.renderMeshes(posedMeshes, {}, lo, hi,
                                          {float(std::sin(angle)), .45f, float(-std::cos(angle))},
                                          false, false, false, false);
                } else {
                    auto current = frameSource ? frameSource(t) : result;
                    if (follow && frameSource) { // keep the camera on the character, at a steady distance
                        auto [a, b] = bounds(current);
                        const simd_float3 middle = (a + b) * 0.5f, half = (hi - lo) * 0.5f;
                        lo = simd_float3{middle.x - half.x, lo.y, middle.z - half.z};
                        hi = simd_float3{middle.x + half.x, hi.y, middle.z + half.z};
                    }
                    renderer.render(current, lo, hi,
                                    {float(std::sin(angle)), .45f, float(-std::cos(angle))}, false,
                                    false, false, false);
                }
                if (!video.pushBGRA(renderer.pixels.data(), 960 * 4)) {
                    throw std::runtime_error(video.error());
                }
                timeline.push_back(
                    {{"frame", frame}, {"time_seconds", t}, {"camera_orbit_radians", angle}});
            }
        }
        if (!video.finish()) {
            throw std::runtime_error(video.error());
        }
        J report = {{"source", "Forge native Metal offscreen"},
                    {"gpu", renderer.gpu},
                    {"mode", mode},
                    {"path", fs::absolute(path).string()},
                    {"frames", frames},
                    {"fps", fps},
                    {"duration_seconds", double(frames) / fps},
                    {"timeline", timeline},
                    {"visual_approval", false},
                    {"fracture_motion",
                     mode == "fracture" ? "deterministic Jolt rigid-body simulation" : "none"}};
        saveJSON(path + ".json", report);
        return report;
    }
}

J diffVisual(const RecipeResult& before, const RecipeResult& after, const std::string& directory) {
    @autoreleasepool {
        fs::path out = fs::absolute(directory);
        fs::create_directories(out);
        J report = diffRecipes(before, after);
        auto [loA, hiA] = bounds(before);
        auto [loB, hiB] = bounds(after);
        simd_float3 sharedLo = simd_min(loA, loB);
        simd_float3 sharedHi = simd_max(hiA, hiB);

        Renderer renderer(512, 512);
        const std::array<std::pair<const char*, simd_float3>, 3> views = {
            {{"front", simd_float3{0, 0, -1}},
             {"side", simd_float3{1, 0, 0}},
             {"three_quarter", simd_float3{1, .65f, -1}}}};

        int sheetW = 1536, rowH = 544, sheetH = rowH * int(views.size()) + 24;
        std::vector<uint8_t> sheet(size_t(sheetW * sheetH * 4), 255);
        auto space = CGColorSpaceCreateDeviceRGB();
        auto ctx = CGBitmapContextCreate(sheet.data(), size_t(sheetW), size_t(sheetH), 8,
                                         size_t(sheetW * 4), space,
                                         CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                             CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
        CGColorSpaceRelease(space);
        CGContextSetRGBFillColor(ctx, .028, .038, .052, 1);
        CGContextFillRect(ctx, CGRectMake(0, 0, sheetW, sheetH));

        size_t changedPixelsTotal = 0, totalPixels = size_t(512 * 512) * views.size();
        for (size_t vIdx = 0; vIdx < views.size(); vIdx++) {
            const auto& [vName, dir] = views[vIdx];
            renderer.render(before, sharedLo, sharedHi, dir, false, false, false, false);
            std::vector<uint8_t> bufA = renderer.pixels;
            renderer.render(after, sharedLo, sharedHi, dir, false, false, false, false);
            std::vector<uint8_t> bufB = renderer.pixels;

            int yBase = int(vIdx) * rowH + 24;
            for (int y = 0; y < 512; y++) {
                for (int x = 0; x < 512; x++) {
                    size_t si = size_t((y * 512 + x) * 4);
                    size_t d0 = size_t(((yBase + y) * sheetW + x) * 4);
                    size_t d1 = size_t(((yBase + y) * sheetW + 512 + x) * 4);
                    size_t d2 = size_t(((yBase + y) * sheetW + 1024 + x) * 4);
                    std::copy_n(bufA.data() + si, 4, sheet.data() + d0);
                    std::copy_n(bufB.data() + si, 4, sheet.data() + d1);
                    int diff = std::abs(int(bufA[si]) - int(bufB[si])) +
                               std::abs(int(bufA[si + 1]) - int(bufB[si + 1])) +
                               std::abs(int(bufA[si + 2]) - int(bufB[si + 2]));
                    if (diff > 18) {
                        changedPixelsTotal++;
                        uint8_t heat = uint8_t(std::min(255, 80 + diff));
                        sheet[d2] = 40;
                        sheet[d2 + 1] = uint8_t(heat / 3);
                        sheet[d2 + 2] = heat;
                        sheet[d2 + 3] = 255;
                    } else {
                        sheet[d2] = uint8_t(bufB[si] / 3);
                        sheet[d2 + 1] = uint8_t(bufB[si + 1] / 3);
                        sheet[d2 + 2] = uint8_t(bufB[si + 2] / 3);
                        sheet[d2 + 3] = 255;
                    }
                }
            }
            int labelY = sheetH - (yBase - 4);
            text(ctx, 12, float(labelY), std::string("before / ") + vName);
            text(ctx, 524, float(labelY), std::string("after / ") + vName);
            text(ctx, 1036, float(labelY), std::string("pixel delta heatmap / ") + vName);
        }
        double changedRatio = double(changedPixelsTotal) / double(totalPixels);
        text(ctx, 12, 6,
             "Forge visual + metric diff | shared union framing | tris delta=" +
                 std::to_string(report["deltas"]["triangles"].get<int64_t>()));
        CGContextRelease(ctx);

        auto sheetPath = out / "diff_contact_sheet.png";
        png(sheetPath, sheet.data(), sheetW, sheetH);
        report["visual"] = {{"backend", "native Metal"},
                            {"gpu", renderer.gpu},
                            {"contact_sheet", sheetPath.string()},
                            {"changed_pixel_ratio", changedRatio}};
        saveJSON(out / "diff.json", report);
        return report;
    }
}

J renderImpostorAtlas(const RecipeResult& result, const std::string& directory, int grid,
                      int cellSize) {
    @autoreleasepool {
        if (grid < 2 || grid > 8 || cellSize < 64 || cellSize > 1024) {
            throw std::invalid_argument("impostor atlas requires grid 2-8 and cellSize 64-1024");
        }
        fs::path out = fs::absolute(directory);
        fs::create_directories(out);
        Renderer renderer(cellSize, cellSize);
        auto [lo, hi] = bounds(result);
        int atlasW = grid * cellSize, atlasH = grid * cellSize;
        std::vector<uint8_t> atlas(size_t(atlasW * atlasH * 4), 0);
        J cells = J::array();

        for (int r = 0; r < grid; r++) {
            for (int c = 0; c < grid; c++) {
                // Upper-hemisphere octahedral mapping in [-1, 1]^2
                double u = (double(c) + 0.5) / double(grid) * 2.0 - 1.0;
                double v = (double(r) + 0.5) / double(grid) * 2.0 - 1.0;
                double y = 1.0 - std::abs(u) - std::abs(v);
                double x = u, z = v;
                if (y < 0.0) {
                    double ox = (1.0 - std::abs(v)) * (u >= 0.0 ? 1.0 : -1.0);
                    double oz = (1.0 - std::abs(u)) * (v >= 0.0 ? 1.0 : -1.0);
                    x = ox;
                    z = oz;
                    y = 0.05; // Clamp slightly above horizon for distant ground-level billboards
                }
                simd_float3 dir = simd_normalize(simd_float3{float(x), float(y), float(z)});
                renderer.render(result, lo, hi, dir, false, false, false, true);
                for (int py = 0; py < cellSize; py++) {
                    std::copy_n(renderer.pixels.data() + py * cellSize * 4, cellSize * 4,
                                atlas.data() + ((r * cellSize + py) * atlasW + c * cellSize) * 4);
                }
                cells.push_back({{"row", r},
                                 {"col", c},
                                 {"uv_min", {double(c) / grid, double(r) / grid}},
                                 {"uv_max", {double(c + 1) / grid, double(r + 1) / grid}},
                                 {"direction", {float(dir.x), float(dir.y), float(dir.z)}}});
            }
        }
        auto atlasPath = out / "impostor_atlas.png";
        png(atlasPath, atlas.data(), atlasW, atlasH);
        J meta = {
            {"schema", "forge.impostor/1"},
            {"encoding", "hemisphere_octahedral"},
            {"atlas_png", atlasPath.string()},
            {"width", atlasW},
            {"height", atlasH},
            {"grid", grid},
            {"cell_size", cellSize},
            {"world_bounds_m",
             {{float(lo.x), float(lo.y), float(lo.z)}, {float(hi.x), float(hi.y), float(hi.z)}}},
            {"cells", cells}};
        saveJSON(out / "impostor.json", meta);
        return meta;
    }
}
} // namespace forge
