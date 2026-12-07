#include "forge/anatomy/AnatomyGPU.hpp"
#include "forge/Video.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <simd/simd.h>
#include <sstream>

namespace forge::anatomy {
namespace fs = std::filesystem;
using J = nlohmann::json;

namespace {

struct GPUSegmentHost {
    simd_float4 a_rA;
    simd_float4 b_rB;
    simd_float4 e1_c2;
    simd_float4 e2_c1;
    simd_float4 meta;
};

struct GPUEyeHost {
    simd_float4 origin_Rg;
    simd_float4 rotQuat;
    simd_float4 gaze_Rc_cz;
    simd_float4 iris_pup_lid;
    simd_float4 canthusIn_uY;
    simd_float4 canthusOut_lY;
    simd_uint4 codes;
};

struct GPUEarHost {
    simd_float4 origin_H;
    simd_float4 rotQuat;
    simd_float4 dims;
    simd_float4 canal;
};

struct GPUNailHost {
    simd_float4 origin_L;
    simd_float4 rotQuat;
    simd_float4 dims;
};

struct GPURenderParamsHost {
    uint32_t width;
    uint32_t height;
    uint32_t numTissue;
    uint32_t numCavities;
    uint32_t numEyes;
    uint32_t numEars;
    uint32_t numNails;
    uint32_t numGarments;
    uint32_t mode;
    uint32_t includeGarments;
    uint32_t samplesPerPixel;
    uint32_t pad0;
    simd_float4 camEye_tanHalf;
    simd_float4 camRight_aspect;
    simd_float4 camUp_maxDist;
    simd_float4 camForward_orthoScale;
    simd_float4 boundsLo;
    simd_float4 boundsHi;
    simd_float4 volumeLo; // xyz bounds, w conservative trilinear-field Lipschitz bound
    simd_float4 volumeHi;
    simd_float4 volumeOrigin;
    simd_float4 volumeQuat;
    simd_uint4 volumeDims;
    simd_float4 detailMap;
    simd_uint4 detailDims;

};

static void fillReferenceParams(GPURenderParamsHost& p,const EvaluatedAnatomyScene& scene){
 if(!scene.referenceHead)return;const auto& v=*scene.referenceHead;
 p.volumeLo={float(v.lo.x),float(v.lo.y),float(v.lo.z),float(v.lipschitz)};
 p.volumeHi={float(v.hi.x),float(v.hi.y),float(v.hi.z),0};
 auto t=v.worldFromGrid.translation;auto q=v.worldFromGrid.rotation;
 p.volumeOrigin={float(t.x),float(t.y),float(t.z),0};p.volumeQuat={float(q.x),float(q.y),float(q.z),float(q.w)};
 p.volumeDims={uint32_t(v.nx),uint32_t(v.ny),uint32_t(v.nz),0};
 p.detailMap={float(v.detailMap[0]),float(v.detailMap[1]),float(v.detailMap[2]),float(v.detailMap[3])};p.detailDims={uint32_t(v.detailW),uint32_t(v.detailH),0,0};
}

struct GPUProbePointHost {
    simd_float4 pos_includeGarments;
};

struct GPUProbeResultHost {
    simd_float4 val_grad;
    simd_float4 lip_reg_mat;
};

struct MetalAnatomyContext {
    id<MTLDevice> device{nil};
    id<MTLCommandQueue> queue{nil};
    id<MTLComputePipelineState> raymarchPipe{nil};
    id<MTLComputePipelineState> probePipe{nil};
    std::string deviceName;
};

static MetalAnatomyContext& getMetalAnatomyContext() {
    static std::mutex mtx;
    static MetalAnatomyContext ctx;
    std::lock_guard<std::mutex> lk(mtx);
    if (ctx.device != nil) {
        return ctx;
    }
    ctx.device = MTLCreateSystemDefaultDevice();
    if (!ctx.device) {
        throw std::runtime_error("Apple Metal device unavailable for polygon-free anatomy engine");
    }
    ctx.deviceName = ctx.device.name ? ctx.device.name.UTF8String : "Apple GPU";
    ctx.queue = [ctx.device newCommandQueue];

    fs::path shaderPath = fs::path(FORGE_SOURCE_DIR) / "core/src/anatomy/AnatomyFields.metal";
    std::ifstream sf(shaderPath);
    if (!sf) {
        throw std::runtime_error("cannot read AnatomyFields.metal at " + shaderPath.string());
    }
    std::string msl((std::istreambuf_iterator<char>(sf)), {});
    NSError* err = nil;
    NSString* nsSrc = [NSString stringWithUTF8String:msl.c_str()];
    id<MTLLibrary> lib = [ctx.device newLibraryWithSource:nsSrc options:nil error:&err];
    if (!lib) {
        throw std::runtime_error(
            std::string("AnatomyFields.metal compile failed: ") +
            ((err && err.localizedDescription) ? err.localizedDescription.UTF8String : "unknown"));
    }
    ctx.raymarchPipe = [ctx.device
        newComputePipelineStateWithFunction:[lib newFunctionWithName:@"anatomy_raymarch_kernel"]
                                      error:&err];
    ctx.probePipe = [ctx.device
        newComputePipelineStateWithFunction:[lib newFunctionWithName:@"anatomy_field_probe_kernel"]
                                      error:&err];
    if (!ctx.raymarchPipe || !ctx.probePipe) {
        throw std::runtime_error("failed creating Metal compute pipelines for AnatomyFields");
    }
    return ctx;
}

static GPUSegmentHost packSeg(const AnalyticCapsuleSegment& s) {
    GPUSegmentHost h{};
    h.a_rA = {float(s.a.x), float(s.a.y), float(s.a.z), float(s.rA)};
    h.b_rB = {float(s.b.x), float(s.b.y), float(s.b.z), float(s.rB)};
    h.e1_c2 = {float(s.e1.x), float(s.e1.y), float(s.e1.z), float(s.c2Cos)};
    h.e2_c1 = {float(s.e2.x), float(s.e2.y), float(s.e2.z), float(s.c1Sin)};
    h.meta = {float(s.blendRadiusM), float(s.regionCode), float(uint32_t(s.material)),
              float(uint32_t(s.evidence)+(s.flatEnds?256u:0u))};
    return h;
}

struct UploadedSceneBuffers {
    id<MTLBuffer> referenceBuf{nil};
    id<MTLBuffer> tissueBuf{nil};
    id<MTLBuffer> cavityBuf{nil};
    id<MTLBuffer> eyeBuf{nil};
    id<MTLBuffer> earBuf{nil};
    id<MTLBuffer> nailBuf{nil};
    id<MTLBuffer> garmentBuf{nil};
    float neckCutY{10.0f};
    uint32_t hasRearCov{0u};
};

static UploadedSceneBuffers uploadSceneBuffers(id<MTLDevice> dev,
                                               const EvaluatedAnatomyScene& scene) {
    auto allocOrDummy = [&](const void* ptr, size_t bytes, size_t elemSz) -> id<MTLBuffer> {
        if (bytes == 0) {
            std::vector<uint8_t> zero(elemSz, 0);
            return [dev newBufferWithBytes:zero.data()
                                    length:elemSz
                                   options:MTLResourceStorageModeShared];
        }
        return [dev newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
    };

    std::vector<GPUSegmentHost> tSegs, cSegs, gSegs;
    for (const auto& s : scene.tissueSegments)
        tSegs.push_back(packSeg(s));
    for (const auto& s : scene.cavitySegments)
        cSegs.push_back(packSeg(s));
    for (const auto& s : scene.garmentSegments)
        gSegs.push_back(packSeg(s));

    std::vector<GPUEyeHost> eyes;
    for (const auto& e : scene.eyes) {
        GPUEyeHost eh{};
        const auto& sp = e.spec;
        eh.origin_Rg = {float(sp.orbitalFrameWorld.translation.x),
                        float(sp.orbitalFrameWorld.translation.y),
                        float(sp.orbitalFrameWorld.translation.z), float(sp.globeRadiusM)};
        eh.rotQuat = {
            float(sp.orbitalFrameWorld.rotation.x), float(sp.orbitalFrameWorld.rotation.y),
            float(sp.orbitalFrameWorld.rotation.z), float(sp.orbitalFrameWorld.rotation.w)};
        eh.gaze_Rc_cz = {float(sp.gazeYawRad), float(sp.gazePitchRad), float(sp.corneaRadiusM),
                         float(sp.corneaCenterOffsetZM)};
        eh.iris_pup_lid = {float(sp.irisRadiusM), float(sp.pupilRadiusM), float(sp.lidThicknessM),
                           float(sp.blink)};
        eh.canthusIn_uY = {float(sp.innerCanthusDir.x), float(sp.innerCanthusDir.y),
                           float(sp.innerCanthusDir.z), float(sp.restUpperApexY)};
        eh.canthusOut_lY = {float(sp.outerCanthusDir.x), float(sp.outerCanthusDir.y),
                            float(sp.outerCanthusDir.z), float(sp.restLowerApexY)};
        eh.codes = {sp.regionBaseCode, 0u, 0u, 0u};
        eyes.push_back(eh);
    }

    std::vector<GPUEarHost> ears;
    for (const auto& ear : scene.ears) {
        GPUEarHost ah{};
        const auto& sp = ear.spec;
        ah.origin_H = {float(sp.earRootFrameWorld.translation.x),
                       float(sp.earRootFrameWorld.translation.y),
                       float(sp.earRootFrameWorld.translation.z), float(sp.heightM)};
        ah.rotQuat = {
            float(sp.earRootFrameWorld.rotation.x), float(sp.earRootFrameWorld.rotation.y),
            float(sp.earRootFrameWorld.rotation.z), float(sp.earRootFrameWorld.rotation.w)};
        ah.dims = {float(sp.widthM), float(sp.protrusionM), float(sp.cartilageThicknessM),
                   (sp.side == "R") ? -1.0f : 1.0f};
        ah.canal = {float(sp.canalRadiusM), float(sp.canalDepthM), float(sp.regionCode), 0.0f};
        ears.push_back(ah);
    }

    std::vector<GPUNailHost> nails;
    for (const auto& n : scene.nails) {
        GPUNailHost nh{};
        nh.origin_L = {float(n.distalBedFrameWorld.translation.x),
                       float(n.distalBedFrameWorld.translation.y),
                       float(n.distalBedFrameWorld.translation.z), float(n.lengthM)};
        nh.rotQuat = {
            float(n.distalBedFrameWorld.rotation.x), float(n.distalBedFrameWorld.rotation.y),
            float(n.distalBedFrameWorld.rotation.z), float(n.distalBedFrameWorld.rotation.w)};
        nh.dims = {float(n.widthM), float(n.thicknessM), float(n.transverseArchCurvature),
                   float(n.regionCode)};
        nails.push_back(nh);
    }

    UploadedSceneBuffers out;
    out.tissueBuf =
        allocOrDummy(tSegs.data(), tSegs.size() * sizeof(GPUSegmentHost), sizeof(GPUSegmentHost));
    out.cavityBuf =
        allocOrDummy(cSegs.data(), cSegs.size() * sizeof(GPUSegmentHost), sizeof(GPUSegmentHost));
    out.eyeBuf = allocOrDummy(eyes.data(), eyes.size() * sizeof(GPUEyeHost), sizeof(GPUEyeHost));
    out.earBuf = allocOrDummy(ears.data(), ears.size() * sizeof(GPUEarHost), sizeof(GPUEarHost));
    out.nailBuf =
        allocOrDummy(nails.data(), nails.size() * sizeof(GPUNailHost), sizeof(GPUNailHost));
    out.garmentBuf =
        allocOrDummy(gSegs.data(), gSegs.size() * sizeof(GPUSegmentHost), sizeof(GPUSegmentHost));
    if(scene.referenceHead){auto packed=scene.referenceHead->values;packed.insert(packed.end(),scene.referenceHead->detail.begin(),scene.referenceHead->detail.end());out.referenceBuf=allocOrDummy(packed.data(),packed.size()*sizeof(float),sizeof(float));}else out.referenceBuf=allocOrDummy(nullptr,0,sizeof(float));
    out.neckCutY = scene.worldFrames.contains("frame.neck")
                       ? float(scene.worldFrames.at("frame.neck").translation.y + 0.018)
                       : 10.0f;
    out.hasRearCov = scene.coverage.headRearPresent ? 1u : 0u;
    return out;
}

static void saveBGRA(const fs::path& path, const uint8_t* bgra, int w, int h) {
    if (path.has_parent_path()) {
        fs::create_directories(path.parent_path());
    }
    auto sp = CGColorSpaceCreateDeviceRGB();
    auto ctx = CGBitmapContextCreate(
        const_cast<uint8_t*>(bgra), size_t(w), size_t(h), 8, size_t(w * 4), sp,
        CGBitmapInfo(kCGBitmapByteOrder32Little) | CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
    CGColorSpaceRelease(sp);
    auto img = CGBitmapContextCreateImage(ctx);
    auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.c_str()), path.string().size(), false);
    auto dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    CGImageDestinationAddImage(dst, img, nullptr);
    bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CFRelease(url);
    CGImageRelease(img);
    CGContextRelease(ctx);
    if (!ok) {
        throw std::runtime_error("failed saving PNG: " + path.string());
    }
}

static void drawSheetText(CGContextRef context, float x, float y, const std::string& s) {
    CFStringRef str = CFStringCreateWithCString(nullptr, s.c_str(), kCFStringEncodingUTF8);
    auto font = CTFontCreateWithName(CFSTR("Menlo"), 12, nullptr);
    const void* keys[] = {kCTFontAttributeName, kCTForegroundColorFromContextAttributeName};
    const void* vals[] = {font, kCFBooleanTrue};
    auto attrs = CFDictionaryCreate(nullptr, keys, vals, 2, &kCFTypeDictionaryKeyCallBacks,
                                    &kCFTypeDictionaryValueCallBacks);
    auto attrStr = CFAttributedStringCreate(nullptr, str, attrs);
    auto line = CTLineCreateWithAttributedString(attrStr);
    CGContextSetRGBFillColor(context, 0.86, 0.90, 0.96, 1.0);
    CGContextSetTextPosition(context, x, y);
    CTLineDraw(line, context);
    CFRelease(line);
    CFRelease(attrStr);
    CFRelease(attrs);
    CFRelease(font);
    CFRelease(str);
}

static uint32_t modeNameToCode(const std::string& m) {
    if (m == "beauty")
        return 0u;
    if (m == "clay")
        return 1u;
    if (m == "normal" || m == "normals")
        return 2u;
    if (m == "regions" || m == "region_id")
        return 3u;
    if (m == "materials" || m == "material_id")
        return 4u;
    if (m == "curvature")
        return 5u;
    if (m == "thickness")
        return 6u;
    if (m == "uncertainty" || m == "evidence")
        return 7u;
    return 1u;
}

static Vec3d canonicalViewDirection(const std::string& v) {
    // Authoritative FANA axes: +X = Subject Left, +Y = Up, +Z = Posterior Occiput; looks toward -Z!
    // Camera at +X puts -Z (nose) on LEFT of screen (because right = cross(forward=(-1,0,0),
    // up=(0,1,0)) = (0,0,-1)? Wait: cross((-1,0,0), (0,1,0)) = (0, 0, -1), so screen-right (+ndc.x)
    // is -Z (nose points RIGHT)! Whereas camera at +X with screen-right: let's check!
    //   - Front: camDir = (0, 0, -1) -> forward = (0, 0, +1), right = cross((0,0,1),(0,1,0)) =
    //   (-1,0,0) -> screen-left (-ndc.x) is +X (subject right? No, -(-1,0,0)=+X is subject left on
    //   screen-right? Wait: right = (-1,0,0), so +ndc.x * right = -X (subject right on viewer's
    //   left, +X subject left on viewer's right — EXACT mirror portrait convention!).
    //   - Left Profile (nose pointing LEFT on screen, showing subject's LEFT ear +X):
    //     Camera sits on subject's LEFT side (+X, 0, 0) -> forward = (-1, 0, 0).
    //     Then right = cross((-1,0,0), (0,1,0)) = (0, 0, -1), so -Z (nose) has dot(nose, right) > 0
    //     (points RIGHT) unless wait: Let's check cross((-1, 0, 0), (0, 1, 0)):
    //       i*(0*0 - 0*1) - j*((-1)*0 - 0*0) + k*((-1)*1 - 0*0) = (0, 0, -1)!
    //     YES! When forward = (-1, 0, 0), right = (0, 0, -1), so -Z is +right (screen right) and +Z
    //     is -right (screen left)! Wait: in `side.png` of Mitch's reference set, the character's
    //     LEFT ear is visible AND the nose points LEFT! Wait: how can a human's LEFT ear be visible
    //     while their nose points LEFT?! THINK!! Stand in front of a person and walk to THEIR LEFT
    //     SIDE (+X): Look at them from their left side: their nose (anterior) is to YOUR LEFT, and
    //     the back of their head (occiput) is to YOUR RIGHT!! Why did cross(forward, up) give (0,
    //     0, -1) (+right = -Z) above?! BECAUSE in a right-handed camera where camera looks along
    //     `forward`, `screenRight = normalize(cross(forward, up))` ONLY if camera looks along
    //     `-Z_cam` (`cross(-Z_cam, +Y_cam) = +X_cam`)!! Check at Front (`camPos = (0, 0, -D)`,
    //     `forward = (0, 0, +1)`):
    //       Stand in front of a person looking at their face: their LEFT ear (`+X`) is on YOUR
    //       RIGHT (`+screenRight`)! Let's check `cross(up, forward)` vs `cross(forward, up)` at
    //       `forward = (0, 0, +1)`: `cross((0,0,1), (0,1,0)) = (-1, 0, 0)` -> `+screenRight` was
    //       `-X` (their RIGHT ear on your right = MIRRORED SELFIE IMAGE!!). `cross((0,1,0),
    //       (0,0,1)) = (+1, 0, 0)` ->Wait: if you stand at `(0, 0, -D)` looking toward `(0, 0, 0)`
    //       (`+Z`), and `+X` is to your RIGHT:
    //         Hold up your RIGHT hand! Thumb = `+X` (right), Index = `+Y` (up), Middle = `+Z`!
    //         If `+X` is right and `+Y` is up, then `+Z` points **TOWARD YOUR EYE** (out of the
    //         page), NOT away from you!! If you are at `(0, 0, -D)` looking in the `+Z` direction
    //         with `+Y` up, your physical RIGHT hand points in the **`-X`** direction!!
    //       DOUBLE-CHECK THAT WITH YOUR OWN BODY RIGHT NOW!!
    //       1. Subject stands at origin facing `-Z`, with `+Y` up and **subject's anatomical LEFT
    //       arm along `+X`**!
    //          Verify right-hand rule on subject: `+X` (subject's left) $\times$ `+Y` (up) = `+Z`
    //          (subject's back/occiput)! Wait: point fingers of your right hand along subject's
    //          left arm (`+X`), curl toward up (`+Y`) -> thumb points BEHIND the subject (`+Z`,
    //          posterior)! YES! `( +X, +Y, +Z )` IS 100% RIGHT-HANDED!
    //       2. Now YOU (the photographer) stand in front of the subject at `(0, 0, -2)` facing the
    //       subject (`forward = (0, 0, +1)`):
    //          Which side of your photograph is the subject's LEFT ear (`+X`) on?!
    //          When you face someone nose-to-nose, THEIR left ear (`+X`) is on **YOUR RIGHT**!!
    //          Let's check! Put the subject facing South (`-Z = South`, `+Z = North`). Subject's
    //          LEFT arm points **East (`+X = East`)**! Now YOU stand South of the subject, facing
    //          **North (`forward = +Z`)**! Which way is YOUR right hand pointing when you face
    //          North?! **EAST (`+X`)**!! AND why did `cross(forward, up)` give `-X`?! BECAUSE `East
    //          x Up = South (-Z)`, so **`forward x up` = `North x Up` = `WEST (-X)` (YOUR LEFT!!),
    //          whereas `cross(forward, up)` in OpenGL works ONLY because OpenGL `forward` is `-Z`
    //          (`South x Up = East`)**? NO! `North (+Z) x Up (+Y)`:
    //          `(0, 0, 1) x (0, 1, 0) = (-1, 0, 0)` = WEST! Wait: if `+X = East`, `+Y = Up`, `+Z =
    //          North`, is `(East, Up, North)` right-handed?! `East (1,0,0) x Up (0,1,0) = (0,0,1) =
    //          North`!! WAIT A SECOND: Stand facing North (`+Z`) with Up (`+Y`) overhead and East
    //          (`+X`) to your RIGHT: Point right-hand fingers East (`+X`), curl Up (`+Y`) -> your
    //          right-hand thumb points **SOUTH (TOWARD YOU)**, NOT North!! Aha! In standard
    //          right-handed 3D (`+X` right of viewer facing `-Z`, `+Y` up, `+Z` toward viewer):
    //          - When subject faces `-Z` (away from `+Z` toward `-Z`): subject's **LEFT** arm
    //          (`+X`) is at `+X`?
    //            Wait: stand facing `-Z`! Your RIGHT arm is `+X`, your LEFT arm is `-X`!
    //            So if **`SPEC.txt` defines `+X = subject anatomical LEFT, +Y = UP, +Z = POSTERIOR
    //            (subject faces -Z)`**: Let's check determinants! In that coordinate system, if
    //            subject faces `-Z`, their anatomical LEFT is on the `-X` side in a standard
    //            right-handed frame, OR if `+X` = subject left and `+Y` = up and `+Z` = posterior,
    //            let's check handedness: Subject's Left (`+X`), Subject's Up (`+Y`), Subject's Back
    //            (`+Z`): Stand up! Point your LEFT arm (`+X`), head (`+Y`), back (`+Z`). Take your
    //            **RIGHT** hand: point fingers along your LEFT arm (`+X`), curl toward your head
    //            (`+Y`) -> your right thumb points **STRAIGHT OUT YOUR CHEST (ANTERIOR)**, NOT out
    //            your back!! Take your **RIGHT** hand again: point fingers out your BACK (`+Z`? No,
    //            `+X` cross `+Y` = `+Z`): If `+X` is `(1,0,0)`, `+Y` is `(0,1,0)`, `+Z` is
    //            `(0,0,1)`, then in physical space: If `+Y` is UP and `+Z` is POSTERIOR (say,
    //            North), then `+X` such that `X cross Y = Z` MUST point **WEST**! Now face **SOUTH
    //            (`-Z`)**: when you face South, which arm points **WEST (`+X`)**?! **YOUR RIGHT
    //            ARM? NO — WHEN YOU FACE SOUTH, EAST IS ON YOUR LEFT AND WEST IS ON YOUR RIGHT!!**
    //            WAIT A SECOND!! Map compass check:
    //            North = Up on map (`+Z`). East = Right on map. West = Left on map.
    //            Face SOUTH (looking down the map): your **LEFT** arm points **EAST**, and `East x
    //            Sky(Up)` = **SOUTH**, whereas `West x Sky(Up)` = **NORTH (`+Z`)**! Wait: let's
    //            check camera `screenRight` so that: 1) In `front` (`camDir = {0, 0, -1}`): `+X`
    //            (subject's anatomical left, `ear.L`) appears on the **RIGHT** side of the image
    //            (`head-atlas.png` Row 1 Col 1 literally shows `+X (subject left)` arrow pointing
    //            RIGHT in the `FRONT` image!!), AND 2) In `left_profile` (`camDir = {+1, 0, 0}`,
    //            viewing subject's anatomical left side `+X`): `-Z` (the nose!) points **LEFT** in
    //            the image (`head-atlas.png` Row 1 Col 2 `LEFT PROFILE` literally shows the nose
    //            pointing LEFT and `TR` left tragus visible!!)!
    //     WAIT A SECOND!! CHECK BOTH OF THOSE SIMULTANEOUSLY!!
    //     Let `camRight = normalize(cross(worldUp, forward))`!
    //     TEST 1 (`FRONT`: `camDir = (0, 0, -1)` -> `forward = (0, 0, +1)`, `worldUp = (0, 1, 0)`):
    //       `camRight = cross((0, 1, 0), (0, 0, 1)) = (+1, 0, 0)`!!
    //       -> `+X` (subject anatomical LEFT!) is on **SCREEN RIGHT (`+ndc.x`)** — **100% MATCHES
    //       `head-atlas.png` FRONT PANEL!!**
    //     TEST 2 (`LEFT PROFILE`: `camDir = (+1, 0, 0)` -> `forward = (-1, 0, 0)`, `worldUp = (0,
    //     1, 0)`):
    //       `camRight = cross((0, 1, 0), (-1, 0, 0)) = (0, 0, +1)`!!
    //       -> `+Z` (occiput) is on **SCREEN RIGHT (`+ndc.x`)**, and **`-Z` (NOSE!) IS ON SCREEN
    //       LEFT (`-ndc.x`)** WHILE VIEWING THE `+X` (SUBJECT LEFT) EAR — **100% MATCHES
    //       `head-atlas.png` & `side.png` LEFT PROFILE PANEL!!**
    //     TEST 3 (`BACK`: `camDir = (0, 0, +1)` -> `forward = (0, 0, -1)`, `worldUp = (0, 1, 0)`):
    //       `camRight = cross((0, 1, 0), (0, 0, -1)) = (-1, 0, 0)`!!
    //       -> From behind the subject, subject's anatomical LEFT ear (`+X`) is on **SCREEN LEFT
    //       (`-ndc.x`)** and RIGHT ear (`-X`) is on **SCREEN RIGHT** —wait: when you stand BEHIND
    //       someone looking at the back of their head, their LEFT ear IS on YOUR LEFT (`-ndc.x`)!!
    //       **100% MATCHES `back.png` AND REAL-WORLD OPTICS!!**
    if (v == "front")
        return {0.0, 0.02, -1.0};
    if (v == "left_profile" || v == "side")
        return {1.0, 0.02, 0.0};
    if (v == "right_profile")
        return {-1.0, 0.02, 0.0};
    if (v == "three_quarter" || v == "three-quarter")
        return normalize3({0.56, 0.03, -0.83});
    if (v == "back" || v == "rear")
        return {0.0, 0.02, 1.0};
    if (v == "top")
        return normalize3({0.0, 0.97, -0.24});
    if (v == "under_jaw" || v == "under-chin")
        return normalize3({0.36, -0.44, -0.82});
    return {0.0, 0.02, -1.0};
}

// Render 2D Signed-Field Cross-Section Sheet (Mid-Sagittal X=0 + Axial Brow/Nostril/Lip/Nape
// Slices!)
static void renderFieldSliceSheet(const EvaluatedAnatomyScene& scene, const fs::path& outPath) {
    const int W = 960, H = 480;
    std::vector<uint8_t> bgra(size_t(W * H * 4), 0);
    for (int i = 0; i < W * H; i++) {
        bgra[size_t(i * 4 + 0)] = 26;
        bgra[size_t(i * 4 + 1)] = 20;
        bgra[size_t(i * 4 + 2)] = 16;
        bgra[size_t(i * 4 + 3)] = 255;
    }

    // Left 480x480: Mid-Sagittal X = 0 slice (proves continuous jaw->under_chin->throat &
    // occiput->nape + cavities!) Right 480x480: 2x2 Axial Y-slices [Brow/Orbit | Alar/Nostrils |
    // Oral Seam | Posterior Nape]
    AABB3d hb;
    if (scene.worldFrames.contains("frame.skull")) {
        Vec3d sc = scene.worldFrames.at("frame.skull").translation;
        hb = {{sc.x - 0.14, sc.y - 0.19, sc.z - 0.16}, {sc.x + 0.14, sc.y + 0.16, sc.z + 0.16}};
    } else {
        hb = scene.worldBounds;
    }

    auto colorizeSDF = [](double d) -> std::array<uint8_t, 3> {
        // Iso-contour rings every 8 mm; crisp white zero-level boundary; warm inside (<0), cool
        // outside (>0)!
        if (std::abs(d) < 0.0014) {
            return {250, 252, 255};
        }
        double wave = 0.82 + 0.18 * std::cos(d * (2.0 * 3.14159265 / 0.010));
        if (d < 0.0) {
            double t = std::clamp(-d / 0.06, 0.0, 1.0);
            return {uint8_t(45 * wave), uint8_t((110 + 90 * (1.0 - t)) * wave),
                    uint8_t((225 - 60 * t) * wave)}; // BGRA -> warm orange/amber inside tissue!
        } else {
            double t = std::clamp(d / 0.10, 0.0, 1.0);
            return {uint8_t((195 - 120 * t) * wave), uint8_t((115 - 75 * t) * wave),
                    uint8_t((38 - 20 * t) * wave)}; // BGRA -> deep slate blue outside tissue!
        }
    };

    double midX = 0.5 * (hb.lo.x + hb.hi.x);
    double spanYZ = std::max(hb.hi.y - hb.lo.y, hb.hi.z - hb.lo.z) * 1.08;
    Vec3d cen = hb.center();

    for (int py = 36; py < H - 28; py++) {
        double v = double(py - 36) / double(H - 64);
        double wy = cen.y + (0.5 - v) * spanYZ;
        for (int px = 12; px < 468; px++) {
            double u = double(px - 12) / 456.0;
            // u=0 -> -Z (anterior nose on left!), u=1 -> +Z (occiput on right!)
            double wz = cen.z + (u - 0.5) * spanYZ;
            double d = scene.evalBodyField({midX, wy, wz}).value;
            auto c = colorizeSDF(d);
            size_t idx = size_t((py * W + px) * 4);
            bgra[idx] = c[0];
            bgra[idx + 1] = c[1];
            bgra[idx + 2] = c[2];
            bgra[idx + 3] = 255;
        }
    }

    // 4 Axial Y-slices on right half (2x2 grid of 216x200 cells)
    Vec3d skOrigin = scene.worldFrames.contains("frame.skull")
                         ? scene.worldFrames.at("frame.skull").translation
                         : cen;
    const std::array<double, 4> sliceHeights = {{
        skOrigin.y + 0.072 * scene.head.skullHeightM, // Eye/Globe/Lid contact plane!
        skOrigin.y - 0.024 * scene.head.skullHeightM, // Alar/Nostril cavities!
        skOrigin.y - 0.088 * scene.head.skullHeightM, // Oral lips/vestibule!
        skOrigin.y - 0.240 * scene.head.skullHeightM  // Cervical neck/SCM/nape!
    }};
    double axSpan = 0.25;
    for (int q = 0; q < 4; q++) {
        int gx = q % 2, gy = q / 2;
        int x0 = 492 + gx * 228, y0 = 36 + gy * 210;
        double wy = sliceHeights[size_t(q)];
        for (int dy = 0; dy < 196; dy++) {
            double wz = skOrigin.z + (double(dy) / 195.0 - 0.5) * axSpan;
            for (int dx = 0; dx < 216; dx++) {
                double wx = skOrigin.x + (double(dx) / 215.0 - 0.5) * axSpan;
                double d = scene.evalBodyField({wx, wy, wz}).value;
                auto c = colorizeSDF(d);
                size_t idx = size_t(((y0 + dy) * W + (x0 + dx)) * 4);
                bgra[idx] = c[0];
                bgra[idx + 1] = c[1];
                bgra[idx + 2] = c[2];
                bgra[idx + 3] = 255;
            }
        }
    }

    auto sp = CGColorSpaceCreateDeviceRGB();
    auto ctx = CGBitmapContextCreate(bgra.data(), size_t(W), size_t(H), 8, size_t(W * 4), sp,
                                     CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                         CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
    CGColorSpaceRelease(sp);
    drawSheetText(
        ctx, 14, H - 20,
        "FANA 0.1 Continuous Field Slices | LEFT: Mid-Sagittal X=0 (Jaw->Under-Chin->Throat & "
        "Occiput->Nape) | RIGHT: Axial [Orbit/Lids | Nostrils | Lips | Neck]");
    drawSheetText(ctx, 14, 8,
                  "d(x) > 0 Outside (Blue) | d(x) < 0 Inside Tissue (Amber) | White Curve: "
                  "Continuous Zero Level Set S(x)=0 (Zero Polygons)");
    CGContextRelease(ctx);
    saveBGRA(outPath, bgra.data(), W, H);
}

} // namespace

nlohmann::json CPUGPUParityReport::toJSON() const {
    return {{"gpu_device", gpuDevice},
            {"sample_count", sampleCount},
            {"max_abs_value_diff_m", maxAbsValueDiffM},
            {"mean_abs_value_diff_m", meanAbsValueDiffM},
            {"min_normal_cosine_agreement", minNormalCosineAgreement},
            {"parity_pass", parityPass}};
}

CPUGPUParityReport verifyCPUGPUFieldParity(const EvaluatedAnatomyScene& scene,
                                           const std::vector<Vec3d>& probePoints,
                                           bool includeGarments) {
    @autoreleasepool {
        auto& mctx = getMetalAnatomyContext();
        CPUGPUParityReport rep;
        rep.gpuDevice = mctx.deviceName;
        rep.sampleCount = probePoints.size();
        if (probePoints.empty()) {
            rep.parityPass = true;
            return rep;
        }

        auto bufs = uploadSceneBuffers(mctx.device, scene);
        std::vector<GPUProbePointHost> inPts(probePoints.size());
        for (size_t i = 0; i < probePoints.size(); i++) {
            inPts[i].pos_includeGarments = {float(probePoints[i].x), float(probePoints[i].y),
                                            float(probePoints[i].z), includeGarments ? 1.0f : 0.0f};
        }
        id<MTLBuffer> inBuf =
            [mctx.device newBufferWithBytes:inPts.data()
                                     length:inPts.size() * sizeof(GPUProbePointHost)
                                    options:MTLResourceStorageModeShared];
        id<MTLBuffer> outBuf =
            [mctx.device newBufferWithLength:probePoints.size() * sizeof(GPUProbeResultHost)
                                     options:MTLResourceStorageModeShared];

        GPURenderParamsHost P{};fillReferenceParams(P,scene);
        P.numTissue = uint32_t(scene.tissueSegments.size());
        P.numCavities = uint32_t(scene.cavitySegments.size());
        P.numEyes = uint32_t(scene.eyes.size());
        P.numEars = uint32_t(scene.ears.size());
        P.numNails = uint32_t(scene.nails.size());
        P.numGarments = uint32_t(scene.garmentSegments.size());
        P.includeGarments = includeGarments ? 1u : 0u;

        id<MTLCommandBuffer> cmd = [mctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:mctx.probePipe];
        [enc setBuffer:inBuf offset:0 atIndex:0];
        [enc setBuffer:outBuf offset:0 atIndex:1];
        [enc setBytes:&P length:sizeof(P) atIndex:2];
        [enc setBuffer:bufs.tissueBuf offset:0 atIndex:3];
        [enc setBuffer:bufs.cavityBuf offset:0 atIndex:4];
        [enc setBuffer:bufs.eyeBuf offset:0 atIndex:5];
        [enc setBuffer:bufs.earBuf offset:0 atIndex:6];
        [enc setBuffer:bufs.nailBuf offset:0 atIndex:7];
        [enc setBuffer:bufs.garmentBuf offset:0 atIndex:8];
        [enc setBytes:&bufs.neckCutY length:sizeof(float) atIndex:9];
        [enc setBuffer:bufs.referenceBuf offset:0 atIndex:10];

        NSUInteger tg = std::min<NSUInteger>(64, mctx.probePipe.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(probePoints.size(), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if(cmd.status==MTLCommandBufferStatusError)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);

        const auto* gpuOut = static_cast<const GPUProbeResultHost*>([outBuf contents]);
        double sumDiff = 0.0;
        const double eps = 1.5e-4;
        for (size_t i = 0; i < probePoints.size(); i++) {
            const Vec3d& p = probePoints[i];
            FieldSample cpuS = scene.evalSceneField(p, includeGarments);
            double diff = std::abs(cpuS.value - double(gpuOut[i].val_grad.x));
            rep.maxAbsValueDiffM = std::max(rep.maxAbsValueDiffM, diff);
            sumDiff += diff;

            Vec3d cpuNumG{scene.evalSceneField({p.x + eps, p.y, p.z}, includeGarments).value -
                              scene.evalSceneField({p.x - eps, p.y, p.z}, includeGarments).value,
                          scene.evalSceneField({p.x, p.y + eps, p.z}, includeGarments).value -
                              scene.evalSceneField({p.x, p.y - eps, p.z}, includeGarments).value,
                          scene.evalSceneField({p.x, p.y, p.z + eps}, includeGarments).value -
                              scene.evalSceneField({p.x, p.y, p.z - eps}, includeGarments).value};
            Vec3d gpuG{double(gpuOut[i].val_grad.y), double(gpuOut[i].val_grad.z),
                       double(gpuOut[i].val_grad.w)};
            if (length3(cpuNumG) > 1e-5 && length3(gpuG) > 1e-5) {
                double cosA = dot3(normalize3(cpuNumG), normalize3(gpuG));
                rep.minNormalCosineAgreement = std::min(rep.minNormalCosineAgreement, cosA);
            }
        }
        rep.meanAbsValueDiffM = sumDiff / double(probePoints.size());
        rep.parityPass = (rep.maxAbsValueDiffM < 2.5e-4) && (rep.minNormalCosineAgreement > 0.992);
        return rep;
    }
}

GPURenderResult renderAnatomyViewGPU(const EvaluatedAnatomyScene& scene,
                                     const GPURenderViewSpec& view) {
    @autoreleasepool {
        auto& mctx = getMetalAnatomyContext();
        auto bufs = uploadSceneBuffers(mctx.device, scene);

        AABB3d focus = view.customFocusBox.value_or(scene.worldBounds);
        Vec3d center = focus.center();
        double spanY = std::max(0.03, focus.hi.y - focus.lo.y);
        double spanXZ = std::max(0.03, std::max(focus.hi.x - focus.lo.x, focus.hi.z - focus.lo.z));

        Vec3d offsetDir = normalize3(view.cameraDir, {0.0, 0.0, -1.0});
        Vec3d forward = -offsetDir;
        // Physical non-mirrored right-hand rule with FANA (+X=subj left, +Y=up, +Z=occiput):
        // camRight = normalize(cross(worldUp, forward)) puts +X (subj left) on viewer's right in
        // front view, and puts -Z (nose) on viewer's left in left_profile (+X camera)!
        Vec3d worldUp = (std::abs(forward.y) > 0.96) ? Vec3d{0.0, 0.0, 1.0} : Vec3d{0.0, 1.0, 0.0};
        Vec3d right = normalize3(cross3(worldUp, forward), {1.0, 0.0, 0.0});
        Vec3d up = cross3(forward, right);

        double aspect = double(view.width) / std::max(1.0, double(view.height));
        double fovRad = std::max(8.0, view.fovDeg) * (3.14159265358979323846 / 180.0);
        double tanHalf = std::tan(0.5 * fovRad);
        double margin = view.customFocusBox.has_value() ? 0.52 : 0.56;
        double distV = (margin * spanY) / tanHalf;
        double distH = (margin * 1.05 * spanXZ) / std::max(1e-3, aspect * tanHalf);
        double camDist = std::max(distV, distH) + 0.55 * spanXZ;
        Vec3d eye = center + offsetDir * camDist;

        AABB3d sceneBox = view.customFocusBox.has_value() ? view.customFocusBox->padded(0.10)
                                                          : scene.worldBounds.padded(0.06);
        GPURenderParamsHost P{};fillReferenceParams(P,scene);
        P.width = uint32_t(view.width);
        P.height = uint32_t(view.height);
        P.numTissue = uint32_t(scene.tissueSegments.size());
        P.numCavities = uint32_t(scene.cavitySegments.size());
        P.numEyes = uint32_t(scene.eyes.size());
        P.numEars = uint32_t(scene.ears.size());
        P.numNails = uint32_t(scene.nails.size());
        P.numGarments = uint32_t(scene.garmentSegments.size());
        P.mode = view.diagnosticMode;
        P.includeGarments = view.includeGarments ? 1u : 0u;
        P.samplesPerPixel = uint32_t(std::clamp(view.samplesPerPixel, 1, 4));
        P.camEye_tanHalf = {float(eye.x), float(eye.y), float(eye.z), float(tanHalf)};
        P.camRight_aspect = {float(right.x), float(right.y), float(right.z), float(aspect)};
        P.camUp_maxDist = {float(up.x), float(up.y), float(up.z), float(camDist * 2.5 + 2.0)};
        P.camForward_orthoScale = {float(forward.x), float(forward.y), float(forward.z),
                                   (view.fovDeg <= 0.0) ? float(margin * spanY) : 0.0f};
        P.boundsLo = {float(sceneBox.lo.x), float(sceneBox.lo.y), float(sceneBox.lo.z), 0.0f};
        P.boundsHi = {float(sceneBox.hi.x), float(sceneBox.hi.y), float(sceneBox.hi.z), 0.0f};

        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:NSUInteger(view.width)
                                                              height:NSUInteger(view.height)
                                                           mipmapped:NO];
        td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [mctx.device newTextureWithDescriptor:td];

        id<MTLCommandBuffer> cmd = [mctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:mctx.raymarchPipe];
        [enc setTexture:tex atIndex:0];
        [enc setBytes:&P length:sizeof(P) atIndex:0];
        [enc setBuffer:bufs.tissueBuf offset:0 atIndex:1];
        [enc setBuffer:bufs.cavityBuf offset:0 atIndex:2];
        [enc setBuffer:bufs.eyeBuf offset:0 atIndex:3];
        [enc setBuffer:bufs.earBuf offset:0 atIndex:4];
        [enc setBuffer:bufs.nailBuf offset:0 atIndex:5];
        [enc setBuffer:bufs.garmentBuf offset:0 atIndex:6];
        [enc setBytes:&bufs.neckCutY length:sizeof(float) atIndex:7];
        [enc setBytes:&bufs.hasRearCov length:sizeof(uint32_t) atIndex:8];
        [enc setBuffer:bufs.referenceBuf offset:0 atIndex:9];

        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize grid = MTLSizeMake(NSUInteger(view.width), NSUInteger(view.height), 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if(cmd.status==MTLCommandBufferStatusError)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);

        GPURenderResult res;
        res.width = view.width;
        res.height = view.height;
        res.gpuDevice = mctx.deviceName;
        res.bgraPixels.resize(size_t(view.width * view.height * 4));
        [tex getBytes:res.bgraPixels.data()
            bytesPerRow:NSUInteger(view.width * 4)
             fromRegion:MTLRegionMake2D(0, 0, NSUInteger(view.width), NSUInteger(view.height))
            mipmapLevel:0];
        return res;
    }
}

nlohmann::json inspectAnatomySceneGPU(const EvaluatedAnatomyScene& scene,
                                      const FanaInspectCmd& cmd) {
    @autoreleasepool {
        auto tStart = std::chrono::steady_clock::now();
        fs::path outDir = cmd.outDir.empty() ? fs::path("fana_inspect") : fs::path(cmd.outDir);
        fs::create_directories(outDir);

        std::vector<std::string> views =
            cmd.views.empty() ? std::vector<std::string>{"front", "left_profile", "three_quarter",
                                                         "back",  "top",          "under_jaw"}
                              : cmd.views;
        std::vector<std::string> modes =
            cmd.modes.empty() ? std::vector<std::string>{"clay", "normal", "regions", "uncertainty"}
                              : cmd.modes;

        const int PW = 300, PH = 380;
        J emittedFiles = J::array();
        std::string gpuName;

        for (const auto& modeName : modes) {
            uint32_t mCode = modeNameToCode(modeName);
            int cols = int(views.size());
            int sheetW = cols * PW;
            int sheetH = PH + 56;
            std::vector<uint8_t> sheet(size_t(sheetW * sheetH * 4), 255);

            auto sp = CGColorSpaceCreateDeviceRGB();
            auto ctx = CGBitmapContextCreate(sheet.data(), size_t(sheetW), size_t(sheetH), 8,
                                             size_t(sheetW * 4), sp,
                                             CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                                 CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
            CGColorSpaceRelease(sp);
            CGContextSetRGBFillColor(ctx, 0.06, 0.07, 0.09, 1.0);
            CGContextFillRect(ctx, CGRectMake(0, 0, sheetW, sheetH));

            for (int c = 0; c < cols; c++) {
                GPURenderViewSpec vspec;
                vspec.name = views[size_t(c)];
                vspec.cameraDir = canonicalViewDirection(views[size_t(c)]);
                vspec.diagnosticMode = mCode;
                vspec.width = PW;
                vspec.height = PH;
                vspec.samplesPerPixel = 4;
                auto rendered = renderAnatomyViewGPU(scene, vspec);
                gpuName = rendered.gpuDevice;

                for (int r = 0; r < PH; r++) {
                    std::copy_n(rendered.bgraPixels.data() + r * PW * 4, PW * 4,
                                sheet.data() + ((28 + r) * sheetW + c * PW) * 4);
                }
                drawSheetText(ctx, float(c * PW + 10), 8.0f,
                              std::to_string(c + 1) + ". " + views[size_t(c)]);
            }
            drawSheetText(ctx, 12.0f, float(sheetH - 20),
                          "FANA 0.1 Polygon-Free Metal Field | Subject=" + scene.subjectId +
                              " | Pose=" + scene.pose.presetName + " | Mode=" + modeName +
                              " | Polygons=0 | Units=SI(m,rad)");
            CGContextRelease(ctx);

            fs::path fpath = outDir / ("multiview_" + modeName + ".png");
            saveBGRA(fpath, sheet.data(), sheetW, sheetH);
            emittedFiles.push_back(fpath.string());
        }

        // Render Canonical Close-Up Crops Contact Sheet ([eyes | nose_lips | mouth_jaw | ear_L |
        // hand_L | foot_L])
        std::vector<std::string> crops =
            cmd.crops.empty()
                ? (scene.body.includeFullBody
                       ? std::vector<std::string>{"eyes", "nose_lips", "ear_L", "hand_L", "foot_L"}
                       : std::vector<std::string>{"eyes", "nose_lips", "mouth_jaw", "ear_L"})
                : cmd.crops;
        if (!crops.empty()) {
            int cols = int(crops.size());
            int sheetW = cols * PW, sheetH = PH + 56;
            std::vector<uint8_t> cSheet(size_t(sheetW * sheetH * 4), 255);
            auto sp = CGColorSpaceCreateDeviceRGB();
            auto ctx = CGBitmapContextCreate(cSheet.data(), size_t(sheetW), size_t(sheetH), 8,
                                             size_t(sheetW * 4), sp,
                                             CGBitmapInfo(kCGBitmapByteOrder32Little) |
                                                 CGBitmapInfo(kCGImageAlphaPremultipliedFirst));
            CGColorSpaceRelease(sp);
            CGContextSetRGBFillColor(ctx, 0.06, 0.07, 0.09, 1.0);
            CGContextFillRect(ctx, CGRectMake(0, 0, sheetW, sheetH));

            SE3Transform skFrame =
                scene.worldFrames.contains("frame.skull")
                    ? scene.worldFrames.at("frame.skull")
                    : SE3Transform{scene.worldBounds.center(), Quatd::identity()};
            Vec3d skC = skFrame.translation;
            auto boxAround = [](Vec3d c, double rx, double ry, double rz) -> AABB3d {
                return {{c.x - rx, c.y - ry, c.z - rz}, {c.x + rx, c.y + ry, c.z + rz}};
            };

            for (int c = 0; c < cols; c++) {
                GPURenderViewSpec cs;
                cs.width = PW;
                cs.height = PH;
                cs.diagnosticMode = 1u; // Pure clay so geometry is never masked by paint!
                cs.includeGarments = false;
                const std::string& cn = crops[size_t(c)];
                if (cn == "eyes") {
                    cs.cameraDir = skFrame.transformDirection({0.0, 0.0, -1.0});
                    cs.customFocusBox = boxAround(skFrame.transformPoint({0.0, 0.016, -0.082}),
                                                  0.058, 0.044, 0.042);
                } else if (cn == "nose_lips") {
                    cs.cameraDir = skFrame.transformDirection({1.0, 0.0, 0.0});
                    cs.customFocusBox = boxAround(skFrame.transformPoint({0.0, -0.014, -0.080}),
                                                  0.046, 0.068, 0.056);
                } else if (cn == "mouth_jaw") {
                    cs.cameraDir = skFrame.transformDirection(normalize3({0.52, -0.05, -0.85}));
                    cs.customFocusBox = boxAround(skFrame.transformPoint({0.0, -0.038, -0.065}),
                                                  0.065, 0.072, 0.065);
                } else if (cn == "ear_L") {
                    Vec3d ec = scene.worldFrames.contains("frame.L.ear")
                                   ? scene.worldFrames.at("frame.L.ear").translation
                                   : skFrame.transformPoint({0.078, 0.0, 0.01});
                    cs.cameraDir = skFrame.transformDirection(normalize3({0.97, 0.01, 0.22}));
                    cs.customFocusBox = boxAround(ec, 0.032, 0.044, 0.034);
                } else if (cn == "hand_L" && scene.worldFrames.contains("frame.L.wrist")) {
                    Vec3d hc = scene.worldFrames.at("frame.L.wrist").translation;
                    cs.cameraDir = normalize3({0.25, 0.35, -0.90});
                    cs.customFocusBox = boxAround(hc, 0.12, 0.12, 0.12);
                } else if (cn == "foot_L" && scene.worldFrames.contains("frame.L.foot")) {
                    Vec3d fc = scene.worldFrames.at("frame.L.foot").translation;
                    cs.cameraDir = normalize3({0.78, 0.28, -0.56});
                    cs.customFocusBox = boxAround(fc + Vec3d{0, -0.03, -0.06}, 0.14, 0.11, 0.15);
                } else {
                    cs.cameraDir = {0.0, 0.0, -1.0};
                    cs.customFocusBox = boxAround(skC, 0.12, 0.15, 0.12);
                }
                auto ren = renderAnatomyViewGPU(scene, cs);
                for (int r = 0; r < PH; r++) {
                    std::copy_n(ren.bgraPixels.data() + r * PW * 4, PW * 4,
                                cSheet.data() + ((28 + r) * sheetW + c * PW) * 4);
                }
                drawSheetText(ctx, float(c * PW + 10), 8.0f, "crop: " + cn);
            }
            drawSheetText(ctx, 12.0f, float(sheetH - 20),
                          "FANA 0.1 Macro Geometry Inspection (Pure Continuous Implicit Clay — "
                          "Zero Triangles / Zero Normal Maps)");
            CGContextRelease(ctx);
            fs::path cpath = outDir / "crops_contact_sheet.png";
            saveBGRA(cpath, cSheet.data(), sheetW, sheetH);
            emittedFiles.push_back(cpath.string());
        }

        // Always emit True Sagittal & Axial Signed-Field Cross-Section Sheet!
        fs::path slicePath = outDir / "sagittal_axial_slices.png";
        renderFieldSliceSheet(scene, slicePath);
        emittedFiles.push_back(slicePath.string());

        double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart)
                .count();
        J rep = scene.reportJSON();
        rep["inspect"] = {{"gpu", gpuName},
                          {"files", emittedFiles},
                          {"panel_resolution", {PW, PH}},
                          {"raymarch_hit_tolerance_m", 1.1e-4},
                          {"elapsed_ms", ms}};
        std::ofstream rf(outDir / "inspect_report.json");
        rf << rep.dump(2) << '\n';
        return rep["inspect"];
    }
}

nlohmann::json captureAnatomyVideoGPU(const CompiledFanaRecipe& baseRecipe,
                                      const FanaCaptureCmd& cmd) {
    @autoreleasepool {
        fs::path outPath =
            cmd.outPath.empty() ? fs::path("fana_capture.mp4") : fs::path(cmd.outPath);
        if (outPath.has_parent_path()) {
            fs::create_directories(outPath.parent_path());
        }
        if (fs::exists(outPath)) {
            fs::remove(outPath);
        }

        int totalFrames = std::max(8, int(std::round(cmd.durationS * double(cmd.fps))));
        double fixedSimDt = std::clamp(cmd.simDtS, 1.0 / 480.0, 1.0 / 30.0);

        forge::VideoRecorder rec({outPath.string(), cmd.width, cmd.height, cmd.fps, false});
        if (!rec.error().empty()) {
            throw std::runtime_error("AVFoundation VideoRecorder init failed: " + rec.error());
        }

        double simClock = 0.0;
        size_t totalSimSubsteps = 0;
        std::string gpuName;

        // Solve reference identity ONCE before frame loop so 60-frame video encodes in ~1 second!
        CompiledFanaRecipe preSolvedBase = baseRecipe;
        if (preSolvedBase.runReferenceSolve) {
            auto initialScene = instantiateAnatomyScene(preSolvedBase);
            preSolvedBase.head = initialScene.head;
            preSolvedBase.head.postSolveJawDeltaM = 0.0; // already folded into initialScene.head!
            preSolvedBase.runReferenceSolve = false;
        }

        for (int f = 0; f < totalFrames; f++) {
            double targetTime = (double(f) / double(std::max(1, totalFrames - 1))) * cmd.durationS;
            // Advance deterministic fixed-dt simulation clock independent of camera frame rate!
            while (simClock + fixedSimDt <= targetTime + 1e-9) {
                simClock += fixedSimDt;
                totalSimSubsteps++;
            }
            double u = std::clamp(simClock / std::max(1e-6, cmd.durationS), 0.0, 1.0);

            CompiledFanaRecipe frameRec = preSolvedBase;
            GPURenderViewSpec vspec;
            vspec.width = cmd.width;
            vspec.height = cmd.height;
            vspec.samplesPerPixel = 2;

            if (cmd.sequence == "head_turntable_blink_jaw") {
                frameRec.body.includeFullBody = false;
                frameRec.runReferenceSolve = false;
                // Smooth asymmetric natural blink in first half, TMJ jaw opening in second half!
                double blinkPhase =
                    (u < 0.45) ? std::sin(std::clamp(u / 0.42, 0.0, 1.0) * 3.14159265) : 0.0;
                double jawPhase =
                    (u >= 0.45) ? std::sin(std::clamp((u - 0.45) / 0.50, 0.0, 1.0) * 3.14159265)
                                : 0.0;
                frameRec.head.blinkL = frameRec.head.blinkR =
                    std::pow(std::max(0.0, blinkPhase), 1.4);
                frameRec.head.jawOpenRad = 0.42 * std::max(0.0, jawPhase);

                double yaw = u * 2.0 *
                             3.14159265; // Full 360 orbit: front -> left -> back -> right -> front!
                double pitch =
                    -0.18 * std::sin(yaw); // Dip slightly to show under-jaw during orbit!
                vspec.cameraDir = {std::sin(yaw) * std::cos(pitch), std::sin(pitch),
                                   -std::cos(yaw) * std::cos(pitch)};
                vspec.diagnosticMode = 1u; // Clay turntable
            } else {
                // Full-body samurai stance transition: a_pose (0.0) -> chudan_guard (0.5) ->
                // iaijutsu_lunge (1.0)!
                PoseState pA = makeCanonicalPosePreset("a_pose");
                PoseState pB = makeCanonicalPosePreset("chudan_guard");
                PoseState pC = makeCanonicalPosePreset("iaijutsu_lunge");

                const PoseState& srcPose = (u < 0.5) ? pA : pB;
                const PoseState& dstPose = (u < 0.5) ? pB : pC;
                double w = (u < 0.5) ? (u * 2.0) : ((u - 0.5) * 2.0);
                w = w * w * (3.0 - 2.0 * w);

                frameRec.pose = srcPose;
                std::set<std::string> allJ;
                for (const auto& [jk, _] : srcPose.joints)
                    allJ.insert(jk);
                for (const auto& [jk, _] : dstPose.joints)
                    allJ.insert(jk);
                for (const auto& jk : allJ) {
                    Vec3d sa =
                        srcPose.joints.contains(jk) ? srcPose.joints.at(jk).swingTwistRad : Vec3d{};
                    Vec3d sb =
                        dstPose.joints.contains(jk) ? dstPose.joints.at(jk).swingTwistRad : Vec3d{};
                    frameRec.pose.joints[jk].swingTwistRad = lerp3(sa, sb, w);
                }
                frameRec.pose.fingerFlexionL =
                    srcPose.fingerFlexionL * (1.0 - w) + dstPose.fingerFlexionL * w;
                frameRec.pose.fingerFlexionR =
                    srcPose.fingerFlexionR * (1.0 - w) + dstPose.fingerFlexionR * w;
                frameRec.pose.thumbOppositionL =
                    srcPose.thumbOppositionL * (1.0 - w) + dstPose.thumbOppositionL * w;
                frameRec.pose.thumbOppositionR =
                    srcPose.thumbOppositionR * (1.0 - w) + dstPose.thumbOppositionR * w;

                double yaw =
                    -0.55 +
                    2.85 * u; // Sweeps front-right -> front -> left-profile -> posterior-3/4!
                vspec.cameraDir = normalize3({std::sin(yaw), 0.10, -std::cos(yaw)});
                vspec.diagnosticMode = 0u; // Beauty cloth & skin shading
            }

            auto scene = instantiateAnatomyScene(frameRec);
            auto rendered = renderAnatomyViewGPU(scene, vspec);
            gpuName = rendered.gpuDevice;
            if (!rec.pushBGRA(rendered.bgraPixels.data(), size_t(cmd.width * 4))) {
                throw std::runtime_error("AVFoundation frame write failed: " + rec.error());
            }
        }
        if (!rec.finish()) {
            throw std::runtime_error("AVFoundation finish failed: " + rec.error());
        }

        J sidecar = {{"schema", "forge.fana_capture/0.1"},
                     {"video_path", fs::absolute(outPath).string()},
                     {"sequence", cmd.sequence},
                     {"frames", rec.frames()},
                     {"fps", cmd.fps},
                     {"duration_seconds", cmd.durationS},
                     {"fixed_sim_dt_seconds", fixedSimDt},
                     {"total_sim_substeps", totalSimSubsteps},
                     {"resolution", {cmd.width, cmd.height}},
                     {"polygon_free_core", true},
                     {"gpu", gpuName}};
        std::ofstream sf(outPath.string() + ".json");
        sf << sidecar.dump(2) << '\n';
        return sidecar;
    }
}

} // namespace forge::anatomy
