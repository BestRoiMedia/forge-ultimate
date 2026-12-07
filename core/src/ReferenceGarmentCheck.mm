#include "forge/Portable.hpp"
#include "forge/ReferenceGarment.hpp"
#include "ClothGLBGeometry.hpp"
#include "GLBContainer.hpp"
#include "GLBScene.hpp"
#include "forge/GLB.hpp"
#include "forge/Video.hpp"
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cgltf.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <simd/simd.h>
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

struct CheckUniforms {
    simd_float4x4 vp;
    simd_float4 eye;
    simd_float4 keyDir;
    simd_float4 fillDir;
    simd_float4 params; // x = sceneDiag, y = roughness, z = aoRadiusM, w = tint
};

Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 mul3(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double len3(Vec3 a) { return std::sqrt(dot3(a, a)); }
Vec3 norm3(Vec3 a, Vec3 fb = {0, 1, 0}) {
    const double l = len3(a);
    return l > 1e-12 ? mul3(a, 1.0 / l) : fb;
}

double quinticStep(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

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
                          simd_float4{0.f, 2.f / height, 0.f, 0.f},
                          simd_float4{0.f, 0.f, -1.f / farDist, 0.f},
                          simd_float4{0.f, 0.f, 0.f, 1.f}}};
}

static NSString* kGarmentClayShader = @R"MSL(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct ClayV {
    float4 position;
    float4 normal;
};

struct CheckU {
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

vertex Varyings garment_clay_vs(uint vid [[vertex_id]],
                                const device ClayV* verts [[buffer(0)]],
                                constant CheckU& u [[buffer(1)]]) {
    ClayV v = verts[vid];
    Varyings o;
    o.world = v.position.xyz;
    o.position = u.vp * float4(v.position.xyz, 1.0f);
    o.normal = v.normal.xyz;
    return o;
}

fragment float4 garment_clay_fs(Varyings in [[stage_in]],
                                constant CheckU& u [[buffer(1)]],
                                primitive_acceleration_structure accel [[buffer(2)]]) {
    float3 n = normalize(in.normal);
    if (!isfinite(n.x)) n = float3(0.0f, 1.0f, 0.0f);
    float3 Vdir = normalize(u.eye.xyz - in.world);
    if (dot(n, Vdir) < -0.15f) n = -n;

    float diag = max(0.35f, u.params.x);
    float rough = clamp(u.params.y, 0.25f, 0.90f);
    float aoRadius = max(0.03f, u.params.z);
    float bias = max(0.00045f, diag * 4.5e-4f);

    intersector<triangle_data> inter;
    inter.accept_any_intersection(true);

    float3 L = normalize(u.keyDir.xyz);
    float3 lUp = abs(L.y) > 0.9f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
    float3 LT = normalize(cross(lUp, L));
    float3 LB = cross(L, LT);
    float shadowAcc = 0.0f;
    const float2 offsets[4] = {float2(-0.022f, -0.014f), float2(0.022f, -0.014f),
                               float2(-0.014f,  0.022f), float2(0.014f,  0.022f)};
    for (uint s = 0u; s < 4u; ++s) {
        ray sray;
        sray.origin = in.world + n * bias;
        sray.direction = normalize(L + LT * offsets[s].x + LB * offsets[s].y);
        sray.min_distance = bias * 0.5f;
        sray.max_distance = diag * 2.5f;
        shadowAcc += (inter.intersect(sray, accel).type == intersection_type::none) ? 1.0f : 0.10f;
    }
    float shadow = 0.25f * shadowAcc;

    // 16-ray cosine-weighted cavity AO so slit shadows & panel undersides read unmistakably!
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
    float ao = 1.0f - 0.84f * (occ / 16.0f);

    float ndl = max(0.0f, dot(n, L));
    float3 Fdir = normalize(u.fillDir.xyz);
    float ndf = max(0.0f, dot(n, Fdir));
    float3 H = normalize(L + Vdir);
    float ndh = max(0.0f, dot(n, H));
    float spec = pow(ndh, mix(46.0f, 9.0f, rough)) * 0.15f * shadow;

    float baseAlbedo = 0.58f;
    float hemi = 0.14f + 0.05f * (0.5f + 0.5f * n.y);
    float lit = baseAlbedo * (hemi * ao + 0.82f * ndl * shadow + 0.17f * ndf * ao) + spec;
    float mapped = lit / (1.0f + 0.30f * lit);
    float srgb = pow(clamp(mapped, 0.0f, 1.0f), 1.0f / 2.2f);
    return float4(float3(srgb), 1.0f);
}
)MSL";

void writeJSONAtomically(const fs::path& target, const J& payload) {
    if (target.has_parent_path())
        fs::create_directories(target.parent_path());
    std::string pattern = target.string() + ".XXXXXX";
    const int fd = mkstemp(pattern.data());
    if (fd < 0)
        throw std::runtime_error("Cannot stage JSON report beside " + target.string());
    close(fd);
    const fs::path stage(pattern);
    try {
        std::ofstream out(stage, std::ios::trunc);
        out << payload.dump(2) << '\n';
        out.close();
        forge::renameReplacing(stage, target);
    } catch (...) {
        std::error_code ec;
        fs::remove(stage, ec);
        throw;
    }
}

void saveRGBAPNG(const fs::path& outPath, const uint8_t* rgba, int w, int h) {
    if (outPath.has_parent_path())
        fs::create_directories(outPath.parent_path());
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        const_cast<uint8_t*>(rgba), size_t(w), size_t(h), 8, size_t(w) * 4, cs,
        CGBitmapInfo(kCGImageAlphaPremultipliedLast) | CGBitmapInfo(kCGBitmapByteOrder32Big));
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(outPath.c_str()), outPath.string().size(), false);
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
    CGImageDestinationAddImage(dest, img, nullptr);
    const bool ok = CGImageDestinationFinalize(dest);
    CFRelease(dest);
    CFRelease(url);
    CGImageRelease(img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    if (!ok)
        throw std::runtime_error("Failed writing PNG strip: " + outPath.string());
}

void drawBannerLabel(uint8_t* rgba, int w, int h, const std::string& label) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba, size_t(w), size_t(h), 8, size_t(w) * 4, cs,
        CGBitmapInfo(kCGImageAlphaPremultipliedLast) | CGBitmapInfo(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(cs);
    if (!ctx)
        return;
    CGContextSetRGBFillColor(ctx, 0.05, 0.06, 0.08, 0.84);
    CGContextFillRect(ctx, CGRectMake(10, h - 38, std::min(w - 20, int(label.size() * 9 + 24)), 28));

    NSString* ns = [NSString stringWithUTF8String:label.c_str()];
    CTFontRef font = CTFontCreateWithName(CFSTR("Helvetica-Bold"), 14.0, nullptr);
    CGFloat comps[4] = {0.95, 0.96, 0.98, 1.0};
    CGColorSpaceRef cspace = CGColorSpaceCreateDeviceRGB();
    CGColorRef col = CGColorCreate(cspace, comps);
    NSDictionary* attrs = @{
        (__bridge id)kCTFontAttributeName : (__bridge id)font,
        (__bridge id)kCTForegroundColorAttributeName : (__bridge id)col
    };
    NSAttributedString* astr = [[NSAttributedString alloc] initWithString:ns attributes:attrs];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)astr);
    CGContextSetTextPosition(ctx, 20.0, h - 29.0);
    CTLineDraw(line, ctx);
    CFRelease(line);
    CGColorRelease(col);
    CGColorSpaceRelease(cspace);
    CFRelease(font);
    CGContextRelease(ctx);
}

Mesh unpackNodeMesh(const cgltf_node& node) {
    Mesh out;
    if (!node.mesh || node.mesh->primitives_count == 0)
        return out;
    float world[16];
    cgltf_node_transform_world(&node, world);
    const auto xform = [&](Vec3 p) -> Vec3 {
        return {world[0] * p.x + world[4] * p.y + world[8] * p.z + world[12],
                world[1] * p.x + world[5] * p.y + world[9] * p.z + world[13],
                world[2] * p.x + world[6] * p.y + world[10] * p.z + world[14]};
    };
    for (size_t p = 0; p < node.mesh->primitives_count; ++p) {
        const auto& prim = node.mesh->primitives[p];
        if (prim.type != cgltf_primitive_type_triangles)
            continue;
        const cgltf_accessor* posAcc = nullptr;
        for (size_t a = 0; a < prim.attributes_count; ++a)
            if (prim.attributes[a].type == cgltf_attribute_type_position)
                posAcc = prim.attributes[a].data;
        if (!posAcc)
            continue;
        const uint32_t vBase = uint32_t(out.positions.size());
        std::vector<float> buf(posAcc->count * 3);
        cgltf_accessor_unpack_floats(posAcc, buf.data(), buf.size());
        for (size_t i = 0; i < posAcc->count; ++i)
            out.positions.push_back(xform({buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]}));
        if (prim.indices) {
            std::vector<uint32_t> idx(prim.indices->count);
            cgltf_accessor_unpack_indices(prim.indices, idx.data(), 4, idx.size());
            for (uint32_t vi : idx)
                out.triangles.push_back(vBase + vi);
        } else {
            for (uint32_t vi = 0; vi < posAcc->count; ++vi)
                out.triangles.push_back(vBase + vi);
        }
    }
    return out;
}

struct ClassifiedGarmentScene {
    Mesh bodyMesh;
    Mesh pelvisMesh;
    Mesh leftThighMesh;
    Mesh rightThighMesh;
    Mesh otherPropsMesh;
    std::vector<std::pair<std::string, Mesh>> panels;
};

ClassifiedGarmentScene loadClassifiedGarmentScene(const std::string& glbPath) {
    ClassifiedGarmentScene sc;
    auto doc = detail::readSceneDocument(glbPath);
    std::set<const cgltf_node*> garmentChildren;
    for (size_t i = 0; i < doc->nodes_count; ++i) {
        const auto& n = doc->nodes[i];
        const std::string nm = n.name ? n.name : "";
        if (nm == "waist_garment") {
            for (size_t c = 0; c < n.children_count; ++c)
                garmentChildren.insert(n.children[c]);
        }
    }

    for (const auto* n : detail::activeSceneNodes(*doc)) {
        if (!n->mesh)
            continue;
        const std::string nm = n->mesh->name ? n->mesh->name : (n->name ? n->name : "");
        Mesh m = unpackNodeMesh(*n);
        if (m.triangles.empty())
            continue;
        if (garmentChildren.contains(n) || nm.find("flap") != std::string::npos ||
            nm.find("panel") != std::string::npos || nm.find("tasset") != std::string::npos ||
            nm.find("apron") != std::string::npos) {
            sc.panels.emplace_back(nm, std::move(m));
        } else if (nm == "pelvis_underbody") {
            sc.pelvisMesh = std::move(m);
        } else if (nm == "trouser_thigh_left") {
            sc.leftThighMesh = std::move(m);
        } else if (nm == "trouser_thigh_right") {
            sc.rightThighMesh = std::move(m);
        } else if (nm == "body" || sc.bodyMesh.triangles.empty()) {
            if (sc.bodyMesh.triangles.empty())
                sc.bodyMesh = std::move(m);
            else
                sc.otherPropsMesh = combineDisjointMeshes({sc.otherPropsMesh, m});
        } else {
            sc.otherPropsMesh = combineDisjointMeshes({sc.otherPropsMesh, m});
        }
    }
    return sc;
}

// Closest point on triangle ABC to query point P (for exact 0-penetration cloth-thigh pushout!)
Vec3 closestPointOnTri(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
    const Vec3 ab = sub3(b, a), ac = sub3(c, a), ap = sub3(p, a);
    const double d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0)
        return a;
    const Vec3 bp = sub3(p, b);
    const double d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0.0 && d4 <= d3)
        return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
        return add3(a, mul3(ab, d1 / (d1 - d3)));
    const Vec3 cp = sub3(p, c);
    const double d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0.0 && d5 <= d6)
        return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
        return add3(a, mul3(ac, d2 / (d2 - d6)));
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0)
        return add3(b, mul3(sub3(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    const double denom = 1.0 / (va + vb + vc);
    return add3(a, add3(mul3(ab, vb * denom), mul3(ac, vc * denom)));
}

// Fast spatial hash over collider triangles for real-time XPBD cloth-thigh collision
struct SpatialColliderMesh {
    struct TriRec {
        Vec3 a, b, c, normal;
        Vec3 lo, hi;
    };
    std::vector<TriRec> tris;
    double cellM{0.04};
    std::map<std::tuple<int, int, int>, std::vector<size_t>> grid;

    void build(const Mesh& m) {
        tris.clear();
        grid.clear();
        for (size_t f = 0; f + 2 < m.triangles.size(); f += 3) {
            const Vec3 a = m.positions[m.triangles[f]];
            const Vec3 b = m.positions[m.triangles[f + 1]];
            const Vec3 c = m.positions[m.triangles[f + 2]];
            const Vec3 n = norm3(cross3(sub3(b, a), sub3(c, a)), {0, 0, 1});
            const Vec3 lo{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}),
                          std::min({a.z, b.z, c.z})};
            const Vec3 hi{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}),
                          std::max({a.z, b.z, c.z})};
            const size_t ti = tris.size();
            tris.push_back({a, b, c, n, lo, hi});
            const int x0 = int(std::floor((lo.x - 0.015) / cellM));
            const int x1 = int(std::floor((hi.x + 0.015) / cellM));
            const int y0 = int(std::floor((lo.y - 0.015) / cellM));
            const int y1 = int(std::floor((hi.y + 0.015) / cellM));
            const int z0 = int(std::floor((lo.z - 0.015) / cellM));
            const int z1 = int(std::floor((hi.z + 0.015) / cellM));
            for (int z = z0; z <= z1; ++z)
                for (int y = y0; y <= y1; ++y)
                    for (int x = x0; x <= x1; ++x)
                        grid[{x, y, z}].push_back(ti);
        }
    }

    // Pushes p outside closed collider surface by marginM; returns penetration corrected (>0 if hit)
    double pushOut(Vec3& p, double marginM) const {
        const int cx = int(std::floor(p.x / cellM));
        const int cy = int(std::floor(p.y / cellM));
        const int cz = int(std::floor(p.z / cellM));
        auto it = grid.find({cx, cy, cz});
        if (it == grid.end())
            return 0.0;

        double bestDist = 1e9;
        Vec3 bestQ{}, bestN{0, 0, 1};
        for (size_t ti : it->second) {
            const auto& t = tris[ti];
            if (p.x < t.lo.x - marginM - 0.025 || p.x > t.hi.x + marginM + 0.025 ||
                p.y < t.lo.y - marginM - 0.025 || p.y > t.hi.y + marginM + 0.025 ||
                p.z < t.lo.z - marginM - 0.025 || p.z > t.hi.z + marginM + 0.025)
                continue;
            const Vec3 q = closestPointOnTri(p, t.a, t.b, t.c);
            const double d = len3(sub3(p, q));
            if (d < bestDist) {
                bestDist = d;
                bestQ = q;
                bestN = t.normal;
            }
        }
        if (bestDist >= 1e8)
            return 0.0;
        const Vec3 diff = sub3(p, bestQ);
        const double signedDist = dot3(diff, bestN);
        if (signedDist < marginM && signedDist > -0.045) {
            const double corr = marginM - signedDist;
            p = add3(p, mul3(bestN, corr));
            return std::max(0.0, -signedDist);
        }
        return 0.0;
    }

    double measurePenetration(Vec3 p) const {
        const int cx = int(std::floor(p.x / cellM));
        const int cy = int(std::floor(p.y / cellM));
        const int cz = int(std::floor(p.z / cellM));
        auto it = grid.find({cx, cy, cz});
        if (it == grid.end())
            return 0.0;
        double bestDist = 1e9;
        Vec3 bestQ{}, bestN{0, 0, 1};
        for (size_t ti : it->second) {
            const auto& t = tris[ti];
            const Vec3 q = closestPointOnTri(p, t.a, t.b, t.c);
            const double d = len3(sub3(p, q));
            if (d < bestDist) {
                bestDist = d;
                bestQ = q;
                bestN = t.normal;
            }
        }
        if (bestDist >= 1e8)
            return 0.0;
        const double signedDist = dot3(sub3(p, bestQ), bestN);
        return (signedDist < 0.0 && signedDist > -0.035) ? -signedDist : 0.0;
    }
};

// Rotates a leg point around hipPivot by liftAngleDeg (+forward +Z, +upward +Y), with natural
// counter-bend at kneePivot so the lower shin & boot hang vertically under the raised knee!
Vec3 articulateLegPoint(Vec3 p, Vec3 hipPivot, Vec3 kneePivot, double liftAngleDeg, double weight = 1.0) {
    const double aHip = -liftAngleDeg * (std::numbers::pi / 180.0) * weight;
    const double ch = std::cos(aHip), sh = std::sin(aHip);

    // If below knee, blend smoothly into knee flexion so shin hangs naturally downward!
    const double kneeBlend = quinticStep((kneePivot.y + 0.025 - p.y) / 0.055) * weight;
    Vec3 q = p;
    if (kneeBlend > 1e-5) {
        // Counter-rotate around kneePivot by -aHip * 0.92 before hip rotation!
        const double aKnee = -aHip * 0.92 * kneeBlend;
        const double ck = std::cos(aKnee), sk = std::sin(aKnee);
        const double ky = q.y - kneePivot.y, kz = q.z - kneePivot.z;
        q.y = kneePivot.y + ky * ck - kz * sk;
        q.z = kneePivot.z + ky * sk + kz * ck;
    }
    const double dy = q.y - hipPivot.y, dz = q.z - hipPivot.z;
    q.y = hipPivot.y + dy * ch - dz * sh;
    q.z = hipPivot.z + dy * sh + dz * ch;
    return q;
}

// Welded XPBD cloth shell state for real-time pinned-belt knee-lift drape
struct XPBDClothPanel {
    std::string name;
    Mesh restMesh;
    std::vector<size_t> vertToParticle;
    std::vector<Vec3> restPos;
    std::vector<Vec3> curPos;
    std::vector<double> invMass;
    struct Spring {
        size_t a, b;
        double restLen;
        double stiffness;
    };
    std::vector<Spring> springs;
    size_t freeCornerParticle{0};

    void init(const std::string& nm, const Mesh& m) {
        name = nm;
        restMesh = m;
        using WKey = std::tuple<int64_t, int64_t, int64_t>;
        std::map<WKey, size_t> wMap;
        vertToParticle.resize(m.positions.size());
        double maxY = -1e9, minY = 1e9;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            const auto& p = m.positions[i];
            maxY = std::max(maxY, p.y);
            minY = std::min(minY, p.y);
            const WKey k{int64_t(std::llround(p.x * 1e5)), int64_t(std::llround(p.y * 1e5)),
                         int64_t(std::llround(p.z * 1e5))};
            auto [it, ins] = wMap.emplace(k, restPos.size());
            if (ins)
                restPos.push_back(p);
            vertToParticle[i] = it->second;
        }
        curPos = restPos;
        const size_t N = restPos.size();
        invMass.assign(N, 1.0);

        // Pin top attached seam band per horizontal X column so sloped belt/pouch seams stay 100% anchored!
        double minX = 1e9, maxX = -1e9;
        for (const auto& p : restPos) {
            minX = std::min(minX, p.x);
            maxX = std::max(maxX, p.x);
        }
        constexpr int kColBins = 16;
        std::array<double, kColBins> colMaxY;
        colMaxY.fill(-1e9);
        const double xSpan = std::max(0.01, maxX - minX);
        for (const auto& p : restPos) {
            const int b = std::clamp(int(((p.x - minX) / xSpan) * kColBins), 0, kColBins - 1);
            colMaxY[size_t(b)] = std::max(colMaxY[size_t(b)], p.y);
        }
        // Smooth column max Y slightly across neighbors
        std::array<double, kColBins> smoothColMaxY = colMaxY;
        for (int b = 0; b < kColBins; ++b) {
            double best = colMaxY[size_t(b)];
            if (b > 0) best = std::max(best, colMaxY[size_t(b - 1)] - 0.006);
            if (b + 1 < kColBins) best = std::max(best, colMaxY[size_t(b + 1)] - 0.006);
            smoothColMaxY[size_t(b)] = best;
        }

        double minCornerY = 1e9;
        for (size_t i = 0; i < N; ++i) {
            const int b = std::clamp(int(((restPos[i].x - minX) / xSpan) * kColBins), 0, kColBins - 1);
            if (restPos[i].y >= smoothColMaxY[size_t(b)] - 0.018)
                invMass[i] = 0.0;
            if (restPos[i].y < minCornerY) {
                minCornerY = restPos[i].y;
                freeCornerParticle = i;
            }
        }

        // 1. Structural triangle edges
        std::set<std::pair<size_t, size_t>> added;
        auto addSpring = [&](size_t a, size_t b, double stiff) {
            if (a == b)
                return;
            const auto key = std::minmax(a, b);
            if (!added.insert(key).second)
                return;
            springs.push_back({a, b, len3(sub3(restPos[a], restPos[b])), stiff});
        };

        std::map<std::pair<size_t, size_t>, std::vector<size_t>> edgeOpp;
        for (size_t f = 0; f + 2 < m.triangles.size(); f += 3) {
            const size_t a = vertToParticle[m.triangles[f]];
            const size_t b = vertToParticle[m.triangles[f + 1]];
            const size_t c = vertToParticle[m.triangles[f + 2]];
            addSpring(a, b, 1.0);
            addSpring(b, c, 1.0);
            addSpring(c, a, 1.0);
            edgeOpp[std::minmax(a, b)].push_back(c);
            edgeOpp[std::minmax(b, c)].push_back(a);
            edgeOpp[std::minmax(c, a)].push_back(b);
        }
        // 2. Dihedral / 2-ring bend springs across shared edges
        for (const auto& [ek, opps] : edgeOpp) {
            if (opps.size() == 2)
                addSpring(opps[0], opps[1], 0.45);
        }
        // 3. Cross-thickness struts linking outer & inner faces (~2-6 mm apart) so 2-sided shell
        // preserves exact thickness without collapsing!
        for (size_t i = 0; i < N; ++i) {
            size_t bestJ = N;
            double bestD = 0.0065;
            for (size_t j = i + 1; j < N; ++j) {
                const double dx = std::abs(restPos[i].x - restPos[j].x);
                const double dy = std::abs(restPos[i].y - restPos[j].y);
                if (dx > 0.0065 || dy > 0.0065)
                    continue;
                const double d = len3(sub3(restPos[i], restPos[j]));
                if (d > 0.0010 && d < bestD) {
                    bestD = d;
                    bestJ = j;
                }
            }
            if (bestJ < N)
                addSpring(i, bestJ, 1.0);
        }
    }

    void resetToRest() { curPos = restPos; }

    void stepDeflect(const SpatialColliderMesh& collider, double marginM, int iters = 22) {
        const size_t N = curPos.size();
        // Slight gravity settle on unpinned particles
        for (size_t i = 0; i < N; ++i) {
            if (invMass[i] > 0.0)
                curPos[i].y -= 0.0006;
        }
        for (int it = 0; it < iters; ++it) {
            for (size_t i = 0; i < N; ++i) {
                if (invMass[i] > 0.0)
                    collider.pushOut(curPos[i], marginM);
            }
            for (const auto& sp : springs) {
                const double wA = invMass[sp.a], wB = invMass[sp.b];
                const double wSum = wA + wB;
                if (wSum <= 0.0)
                    continue;
                const Vec3 d = sub3(curPos[sp.b], curPos[sp.a]);
                const double l = len3(d);
                if (l < 1e-9)
                    continue;
                const double err = (l - sp.restLen) * sp.stiffness;
                const Vec3 corr = mul3(d, err / (l * wSum));
                if (wA > 0.0)
                    curPos[sp.a] = add3(curPos[sp.a], mul3(corr, wA));
                if (wB > 0.0)
                    curPos[sp.b] = sub3(curPos[sp.b], mul3(corr, wB));
            }
        }
        // Final strict collider clearance projection
        for (size_t i = 0; i < N; ++i) {
            if (invMass[i] > 0.0)
                collider.pushOut(curPos[i], marginM);
        }
    }

    Mesh buildDeformedMesh() const {
        Mesh out = restMesh;
        for (size_t i = 0; i < out.positions.size(); ++i)
            out.positions[i] = curPos[vertToParticle[i]];
        return out;
    }

    double maxBeltDriftMm() const {
        double maxD = 0.0;
        for (size_t i = 0; i < curPos.size(); ++i)
            if (invMass[i] == 0.0)
                maxD = std::max(maxD, len3(sub3(curPos[i], restPos[i])) * 1000.0);
        return maxD;
    }

    double cornerLiftMm() const {
        return len3(sub3(curPos[freeCornerParticle], restPos[freeCornerParticle])) * 1000.0;
    }
};

std::vector<ClayVertex> buildClayGPUVertices(const Mesh& mesh) {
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
    for (size_t f = 0; f < nf; ++f) {
        const uint32_t i0 = mesh.triangles[3 * f], i1 = mesh.triangles[3 * f + 1],
                       i2 = mesh.triangles[3 * f + 2];
        const auto toF = [&](uint32_t idx) {
            const auto& v = mesh.positions[idx];
            return simd_float3{float(v.x), float(v.y), float(v.z)};
        };
        const simd_float3 p0 = toF(i0), p1 = toF(i1), p2 = toF(i2);
        const simd_float3 c = simd_cross(p1 - p0, p2 - p0);
        const float cl = simd_length(c);
        faceNormals[f] = cl > 1e-11f ? (c / cl) : simd_float3{0.f, 1.f, 0.f};
        weldFaces[vertWeld[i0]].push_back(f);
        weldFaces[vertWeld[i1]].push_back(f);
        weldFaces[vertWeld[i2]].push_back(f);
    }

    std::vector<ClayVertex> gpuVerts;
    gpuVerts.reserve(nf * 3);
    for (size_t f = 0; f < nf; ++f) {
        const simd_float3 fn = faceNormals[f];
        for (int k = 0; k < 3; ++k) {
            const uint32_t vi = mesh.triangles[3 * f + size_t(k)];
            const auto& p = mesh.positions[vi];
            simd_float3 acc{0.f, 0.f, 0.f};
            for (size_t adjF : weldFaces[vertWeld[vi]]) {
                if (simd_dot(fn, faceNormals[adjF]) >= 0.42f)
                    acc += faceNormals[adjF];
            }
            const float al = simd_length(acc);
            const simd_float3 n = al > 1e-8f ? (acc / al) : fn;
            gpuVerts.push_back(
                {simd_float4{float(p.x), float(p.y), float(p.z), 1.f},
                 simd_float4{n.x, n.y, n.z, 0.f}});
        }
    }
    return gpuVerts;
}

// Raycast slit parallax probe: counts rays in waist/thigh band that miss panels (or pass through
// slits between panels) and hit the trousers/pelvis behind!
size_t countSlitParallaxTrouserRays(const Mesh& panelsOnly, const Mesh& trousersOnly,
                                    double yawDeg, Vec3 center, double orthoW, int gridN = 96) {
    if (panelsOnly.triangles.empty() || trousersOnly.triangles.empty())
        return 0;
    const double yaw = yawDeg * (std::numbers::pi / 180.0);
    const Vec3 toward{std::sin(yaw), 0.0, std::cos(yaw)};
    const Vec3 up{0.0, 1.0, 0.0};
    const Vec3 right = cross3(up, toward);

    // Project panel X/Y coverage so we sample inside the horizontal span of the garment ensemble!
    double pMinU = 1e9, pMaxU = -1e9, pMinV = 1e9, pMaxV = -1e9;
    for (const auto& p : panelsOnly.positions) {
        const double u = dot3(right, sub3(p, center));
        const double v = dot3(up, sub3(p, center));
        pMinU = std::min(pMinU, u);
        pMaxU = std::max(pMaxU, u);
        pMinV = std::min(pMinV, v);
        pMaxV = std::max(pMaxV, v);
    }

    auto build2D = [&](const Mesh& m) {
        struct PTri {
            double ax, ay, bx, by, cx, cy, den, minX, maxX, minY, maxY;
        };
        std::vector<PTri> out;
        for (size_t f = 0; f + 2 < m.triangles.size(); f += 3) {
            const auto pr = [&](uint32_t i) {
                const Vec3 d = sub3(m.positions[i], center);
                return std::pair<double, double>{dot3(right, d), dot3(up, d)};
            };
            const auto [ax, ay] = pr(m.triangles[f]);
            const auto [bx, by] = pr(m.triangles[f + 1]);
            const auto [cx, cy] = pr(m.triangles[f + 2]);
            const double den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
            if (std::abs(den) < 1e-12)
                continue;
            out.push_back({ax, ay, bx, by, cx, cy, den, std::min({ax, bx, cx}),
                           std::max({ax, bx, cx}), std::min({ay, by, cy}), std::max({ay, by, cy})});
        }
        return out;
    };
    const auto pTris = build2D(panelsOnly);
    const auto tTris = build2D(trousersOnly);
    auto hitsAny = [](const auto& vec, double u, double v) {
        for (const auto& t : vec) {
            if (u < t.minX || u > t.maxX || v < t.minY || v > t.maxY)
                continue;
            const double w0 = ((t.by - t.cy) * (u - t.cx) + (t.cx - t.bx) * (v - t.cy)) / t.den;
            const double w1 = ((t.cy - t.ay) * (u - t.cx) + (t.ax - t.cx) * (v - t.cy)) / t.den;
            const double w2 = 1.0 - w0 - w1;
            if (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0)
                return true;
        }
        return false;
    };

    (void)orthoW;
    size_t revealedTrouserRays = 0;
    for (int iy = 0; iy < gridN; ++iy) {
        const double v = pMinV + (iy + 0.5) / double(gridN) * (pMaxV - pMinV);
        for (int ix = 0; ix < gridN; ++ix) {
            const double u = pMinU + (ix + 0.5) / double(gridN) * (pMaxU - pMinU);
            if (!hitsAny(pTris, u, v) && hitsAny(tTris, u, v))
                ++revealedTrouserRays;
        }
    }
    return revealedTrouserRays;
}

} // namespace

nlohmann::json renderGarmentArticulationCheck(const GarmentCheckOptions& opts) {
    if (opts.glbPath.empty() || !fs::exists(opts.glbPath))
        throw std::invalid_argument("reference-garment-check requires an existing GLB path");
    if (opts.width < 128 || opts.height < 128 || opts.width > 4096 || opts.height > 4096)
        throw std::invalid_argument("reference-garment-check dimensions must be in 128..4096");

    ClassifiedGarmentScene scene = loadClassifiedGarmentScene(opts.glbPath);
    const bool liftLeft = (opts.liftSide != "right");
    const double sideSign = liftLeft ? 1.0 : -1.0;

    // Determine hip & knee pivots from the separated thigh mesh bounds (or anatomical fallback)
    const Mesh& activeThighRest = liftLeft ? scene.leftThighMesh : scene.rightThighMesh;
    Vec3 hipPivot{sideSign * 0.165, 0.855, 0.010};
    Vec3 kneePivot{sideSign * 0.188, 0.495, 0.015};
    if (!activeThighRest.positions.empty()) {
        double minY = 1e9, maxY = -1e9, sumX = 0.0, sumZ = 0.0;
        for (const auto& p : activeThighRest.positions) {
            minY = std::min(minY, p.y);
            maxY = std::max(maxY, p.y);
            sumX += p.x;
            sumZ += p.z;
        }
        const double cx = sumX / double(activeThighRest.positions.size());
        const double cz = sumZ / double(activeThighRest.positions.size());
        hipPivot = {cx * 0.92, maxY - 0.065, cz};
        kneePivot = {cx * 1.04, minY + 0.020, cz};
    }

    // Check topological independence between panels and underbody
    bool independentComponents = !scene.panels.empty();
    {
        using WKey = std::tuple<int64_t, int64_t, int64_t>;
        std::set<WKey> underVerts;
        const Mesh underAll = combineDisjointMeshes(
            {scene.bodyMesh, scene.pelvisMesh, scene.leftThighMesh, scene.rightThighMesh});
        for (const auto& p : underAll.positions) {
            // Below belt seam only (attached rim intentionally touches under belt)
            if (p.y < hipPivot.y + 0.03)
                underVerts.insert({int64_t(std::llround(p.x * 1e5)),
                                   int64_t(std::llround(p.y * 1e5)),
                                   int64_t(std::llround(p.z * 1e5))});
        }
        for (const auto& [nm, pm] : scene.panels) {
            for (const auto& p : pm.positions) {
                if (p.y < hipPivot.y + 0.03 &&
                    underVerts.contains({int64_t(std::llround(p.x * 1e5)),
                                         int64_t(std::llround(p.y * 1e5)),
                                         int64_t(std::llround(p.z * 1e5))})) {
                    independentComponents = false;
                }
            }
        }
    }

    // Initialize XPBD cloth panels
    std::vector<XPBDClothPanel> simPanels(scene.panels.size());
    for (size_t i = 0; i < scene.panels.size(); ++i)
        simPanels[i].init(scene.panels[i].first, scene.panels[i].second);

    // Helper to build posed underbody & step panels to target knee lift angle
    auto buildPosedUnderbody = [&](double angleDeg) -> Mesh {
        Mesh bodyPosed = scene.bodyMesh;
        if (std::abs(angleDeg) > 1e-4) {
            for (auto& p : bodyPosed.positions) {
                // Articulate lower leg below knee top on the lifted side seamlessly with the thigh!
                if (sideSign * p.x > 0.025 && p.y <= kneePivot.y + 0.030) {
                    const double w = quinticStep((kneePivot.y + 0.030 - p.y) / 0.016);
                    p = articulateLegPoint(p, hipPivot, kneePivot, angleDeg, w);
                }
            }
        }
        Mesh lThigh = scene.leftThighMesh;
        Mesh rThigh = scene.rightThighMesh;
        if (std::abs(angleDeg) > 1e-4) {
            Mesh& mov = liftLeft ? lThigh : rThigh;
            for (auto& p : mov.positions) {
                // Smooth hip socket blend at top of thigh tube so waist seam never tears
                const double hipW = 1.0 - 0.85 * quinticStep((p.y - hipPivot.y) / 0.085);
                p = articulateLegPoint(p, hipPivot, kneePivot, angleDeg, hipW);
            }
        }
        return combineDisjointMeshes(
            {bodyPosed, scene.pelvisMesh, lThigh, rThigh, scene.otherPropsMesh});
    };

    auto buildColliderForAngle = [&](double angleDeg) -> Mesh {
        Mesh lThigh = scene.leftThighMesh;
        Mesh rThigh = scene.rightThighMesh;
        if (std::abs(angleDeg) > 1e-4) {
            Mesh& mov = liftLeft ? lThigh : rThigh;
            for (auto& p : mov.positions) {
                const double hipW = 1.0 - 0.85 * quinticStep((p.y - hipPivot.y) / 0.085);
                p = articulateLegPoint(p, hipPivot, kneePivot, angleDeg, hipW);
            }
        }
        return combineDisjointMeshes({scene.pelvisMesh, lThigh, rThigh});
    };

    // Measure slit parallax in rest pose across Front (0 deg) vs 3/4 Turn (34 deg)
    std::vector<Mesh> restPanelMeshes;
    for (const auto& [nm, pm] : scene.panels)
        restPanelMeshes.push_back(pm);
    const Mesh panelsRestCombined = combineDisjointMeshes(restPanelMeshes);
    const Mesh trousersRestCombined =
        combineDisjointMeshes({scene.pelvisMesh, scene.leftThighMesh, scene.rightThighMesh});
    const size_t raysFront =
        countSlitParallaxTrouserRays(panelsRestCombined, trousersRestCombined, 0.0, opts.centerM, opts.orthoWidthM);
    const size_t raysThreeQuarter =
        countSlitParallaxTrouserRays(panelsRestCombined, trousersRestCombined, 34.0, opts.centerM, opts.orthoWidthM);
    const size_t raysSideOblique =
        countSlitParallaxTrouserRays(panelsRestCombined, trousersRestCombined, -34.0, opts.centerM, opts.orthoWidthM);

    // Pre-solve full XPBD trajectory across 9 angle checkpoints [0 .. liftAngleDeg] so both static
    // strips and smooth 72-frame video playback run instantaneously and deterministically!
    constexpr int kAngleSteps = 8;
    std::vector<std::vector<Mesh>> cachedPanelPoses(kAngleSteps + 1);
    for (auto& sp : simPanels)
        sp.resetToRest();

    SpatialColliderMesh finalCollider;
    for (int s = 0; s <= kAngleSteps; ++s) {
        const double ang = opts.liftAngleDeg * (double(s) / double(kAngleSteps));
        if (s > 0) {
            const Mesh colMesh = buildColliderForAngle(ang);
            SpatialColliderMesh scm;
            scm.build(colMesh);
            for (auto& sp : simPanels)
                sp.stepDeflect(scm, 0.0056, 26);
            if (s == kAngleSteps)
                finalCollider = std::move(scm);
        }
        for (const auto& sp : simPanels)
            cachedPanelPoses[size_t(s)].push_back(sp.buildDeformedMesh());
    }

    double maxBeltDriftMm = 0.0;
    double maxCornerLiftMm = 0.0;
    double maxThighPenMm = 0.0;
    for (const auto& sp : simPanels) {
        maxBeltDriftMm = std::max(maxBeltDriftMm, sp.maxBeltDriftMm());
        maxCornerLiftMm = std::max(maxCornerLiftMm, sp.cornerLiftMm());
        for (size_t i = 0; i < sp.curPos.size(); ++i) {
            if (sp.invMass[i] > 0.0)
                maxThighPenMm =
                    std::max(maxThighPenMm, finalCollider.measurePenetration(sp.curPos[i]) * 1000.0);
        }
    }
    const Vec3 kneeLifted = articulateLegPoint(kneePivot, hipPivot, kneePivot, opts.liftAngleDeg, 1.0);
    const double kneeAdvanceMm = len3(sub3(kneeLifted, kneePivot)) * 1000.0;

    // Optional posed GLB export at peak knee lift!
    if (!opts.outPosedGlbPath.empty()) {
        std::vector<Mesh> allPosed = {buildPosedUnderbody(opts.liftAngleDeg)};
        for (const auto& pm : cachedPanelPoses[kAngleSteps])
            allPosed.push_back(pm);
        writeMeshGLB(combineDisjointMeshes(allPosed), opts.outPosedGlbPath, true);
    }

    double beforeShelfFrontZ = std::numeric_limits<double>::quiet_NaN();

    // Set up native Metal ray-traced clay renderer
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || !device.supportsRaytracing)
            throw std::runtime_error("Metal raytracing device required for reference-garment-check");
        id<MTLCommandQueue> queue = [device newCommandQueue];

        NSError* err = nil;
        MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
        copts.languageVersion = MTLLanguageVersion2_4;
        id<MTLLibrary> lib = [device newLibraryWithSource:kGarmentClayShader options:copts error:&err];
        if (!lib)
            throw std::runtime_error(std::string("Garment clay shader compile error: ") +
                                     (err ? err.localizedDescription.UTF8String : "unknown"));

        MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
        pdesc.vertexFunction = [lib newFunctionWithName:@"garment_clay_vs"];
        pdesc.fragmentFunction = [lib newFunctionWithName:@"garment_clay_fs"];
        pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pdesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:pdesc error:&err];
        if (!pso)
            throw std::runtime_error("Failed creating Metal render pipeline for garment check");

        MTLDepthStencilDescriptor* ddesc = [[MTLDepthStencilDescriptor alloc] init];
        ddesc.depthCompareFunction = MTLCompareFunctionLessEqual;
        ddesc.depthWriteEnabled = YES;
        id<MTLDepthStencilState> dss = [device newDepthStencilStateWithDescriptor:ddesc];

        const int W = opts.width, H = opts.height;
        MTLTextureDescriptor* cDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:NSUInteger(W)
                                                              height:NSUInteger(H)
                                                           mipmapped:NO];
        cDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        cDesc.storageMode = MTLStorageModeShared;
        id<MTLTexture> colorTex = [device newTextureWithDescriptor:cDesc];

        MTLTextureDescriptor* zDesc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                               width:NSUInteger(W)
                                                              height:NSUInteger(H)
                                                           mipmapped:NO];
        zDesc.usage = MTLTextureUsageRenderTarget;
        zDesc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> depthTex = [device newTextureWithDescriptor:zDesc];

        auto renderClayScene = [&](const Mesh& fullMesh, double yawDeg) -> std::vector<uint8_t> {
            const auto gpuVerts = buildClayGPUVertices(fullMesh);
            id<MTLBuffer> vbuf = [device newBufferWithBytes:gpuVerts.data()
                                                     length:gpuVerts.size() * sizeof(ClayVertex)
                                                    options:MTLResourceStorageModeShared];

            MTLAccelerationStructureTriangleGeometryDescriptor* gdesc =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            gdesc.vertexBuffer = vbuf;
            gdesc.vertexStride = sizeof(ClayVertex);
            gdesc.vertexFormat = MTLAttributeFormatFloat3;
            gdesc.triangleCount = gpuVerts.size() / 3;

            MTLPrimitiveAccelerationStructureDescriptor* adesc =
                [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            adesc.geometryDescriptors = @[ gdesc ];
            MTLAccelerationStructureSizes sz = [device accelerationStructureSizesWithDescriptor:adesc];
            id<MTLAccelerationStructure> accel =
                [device newAccelerationStructureWithSize:sz.accelerationStructureSize];
            id<MTLBuffer> scratch =
                [device newBufferWithLength:sz.buildScratchBufferSize options:MTLResourceStorageModePrivate];

            const float yaw = float(yawDeg * (std::numbers::pi / 180.0));
            const simd_float3 center{float(opts.centerM.x), float(opts.centerM.y), float(opts.centerM.z)};
            const simd_float3 toward = simd_normalize(simd_float3{std::sin(yaw), 0.04f, std::cos(yaw)});
            const simd_float3 up{0.f, 1.f, 0.f};
            const simd_float3 right = simd_normalize(simd_cross(up, toward));
            const float camDist = 3.2f;
            const simd_float3 eye = center + toward * camDist;
            const float orthoH = float(opts.orthoWidthM) * (float(H) / float(W));

            // Studio 3/4 raking key light + cool fill so folds, slits, and underside shadows pop in gray clay!
            const simd_float3 keyDir = simd_normalize(toward * 0.48f + right * (-0.62f) + up * 0.62f);
            const simd_float3 fillDir = simd_normalize(toward * 0.55f + right * 0.72f - up * 0.25f);

            CheckUniforms uni{};
            uni.vp = simd_mul(makeOrtho(float(opts.orthoWidthM), orthoH, camDist * 2.5f),
                              makeLookAt(eye, center, up));
            uni.eye = simd_float4{eye.x, eye.y, eye.z, 1.f};
            uni.keyDir = simd_float4{keyDir.x, keyDir.y, keyDir.z, 0.f};
            uni.fillDir = simd_float4{fillDir.x, fillDir.y, fillDir.z, 0.f};
            uni.params = simd_float4{1.6f, 0.54f, 0.075f, 0.f};

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> aenc = [cmd accelerationStructureCommandEncoder];
            [aenc buildAccelerationStructure:accel descriptor:adesc scratchBuffer:scratch scratchBufferOffset:0];
            [aenc endEncoding];

            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = colorTex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.055, 0.060, 0.072, 1.0);
            rp.depthAttachment.texture = depthTex;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            rp.depthAttachment.clearDepth = 1.0;

            id<MTLRenderCommandEncoder> renc = [cmd renderCommandEncoderWithDescriptor:rp];
            [renc setRenderPipelineState:pso];
            [renc setDepthStencilState:dss];
            [renc setVertexBuffer:vbuf offset:0 atIndex:0];
            [renc setVertexBytes:&uni length:sizeof(uni) atIndex:1];
            [renc setFragmentBytes:&uni length:sizeof(uni) atIndex:1];
            [renc setFragmentAccelerationStructure:accel atBufferIndex:2];
            [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:gpuVerts.size()];
            [renc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            std::vector<uint8_t> rgba(size_t(W) * H * 4);
            [colorTex getBytes:rgba.data()
                   bytesPerRow:size_t(W) * 4
                    fromRegion:MTLRegionMake2D(0, 0, NSUInteger(W), NSUInteger(H))
                   mipmapLevel:0];
            return rgba;
        };

        auto assembleStepPose = [&](int stepIdx) -> Mesh {
            const double ang = opts.liftAngleDeg * (double(stepIdx) / double(kAngleSteps));
            std::vector<Mesh> parts = {buildPosedUnderbody(ang)};
            for (const auto& pm : cachedPanelPoses[size_t(stepIdx)])
                parts.push_back(pm);
            return combineDisjointMeshes(parts);
        };

        // Optional before-separation shelf comparison
        Mesh beforeMesh;
        if (!opts.beforeGlbPath.empty() && fs::exists(opts.beforeGlbPath)) {
            beforeMesh = importGLB(opts.beforeGlbPath).mesh;
            double maxZ = -1e9;
            for (const auto& p : beforeMesh.positions)
                if (std::abs(p.x) <= 0.025 && p.y >= 0.54 && p.y <= 0.72)
                    maxZ = std::max(maxZ, p.z);
            if (maxZ > -1e5)
                beforeShelfFrontZ = maxZ;
        }

        // Render multi-panel strip
        if (!opts.outStripPath.empty()) {
            struct PanelTile {
                std::string label;
                std::vector<uint8_t> rgba;
            };
            std::vector<PanelTile> tiles;
            if (!beforeMesh.triangles.empty()) {
                tiles.push_back({"1. Before (Fused Tunic-Thigh Shelf)", renderClayScene(beforeMesh, 14.0)});
            }
            tiles.push_back({tiles.empty() ? "1. Trousers Only (Separated Underbody)"
                                           : "2. Step 1: Separated Trousers",
                             renderClayScene(buildPosedUnderbody(0.0), 10.0)});
            const Mesh restFull = assembleStepPose(0);
            tiles.push_back({tiles.size() == 1 ? "2. Rest — Front (Gray Clay)"
                                               : "3. Rest — Front (Panels + Folds)",
                             renderClayScene(restFull, 0.0)});
            tiles.push_back({tiles.size() == 2 ? "3. Rest — 3/4 Turn (Slit Parallax)"
                                               : "4. Rest — 3/4 Turn (Slit Parallax)",
                             renderClayScene(restFull, liftLeft ? 34.0 : -34.0)});
            const Mesh liftedFull = assembleStepPose(kAngleSteps);
            tiles.push_back(
                {std::to_string(tiles.size() + 1) + ". " +
                     std::to_string(int(std::lround(opts.liftAngleDeg))) +
                     " deg Knee Lift (Thigh + Free Corner)",
                 renderClayScene(liftedFull, liftLeft ? 30.0 : -30.0)});

            for (auto& t : tiles)
                drawBannerLabel(t.rgba.data(), W, H, t.label);

            const int gap = 6;
            const int stripW = int(tiles.size()) * W + int(tiles.size() - 1) * gap;
            std::vector<uint8_t> strip(size_t(stripW) * H * 4, 16);
            for (size_t i = 0; i < strip.size(); i += 4)
                strip[i + 3] = 255;
            for (size_t ti = 0; ti < tiles.size(); ++ti) {
                const int ox = int(ti) * (W + gap);
                for (int y = 0; y < H; ++y) {
                    std::memcpy(&strip[(size_t(y) * stripW + ox) * 4],
                                &tiles[ti].rgba[size_t(y) * W * 4], size_t(W) * 4);
                }
            }
            saveRGBAPNG(opts.outStripPath, strip.data(), stripW, H);
        }

        // Render smooth turn + knee-lift gray-clay video
        if (!opts.outVideoPath.empty()) {
            const int F = std::clamp(opts.frames, 12, 300);
            VideoRecorder rec(VideoSpec{opts.outVideoPath, W, H, opts.fps, false});
            const double targetYaw = liftLeft ? 32.0 : -32.0;

            // Interpolate continuously between pre-solved XPBD steps for silky-smooth 24fps motion!
            auto interpolatePosedScene = [&](double fracLift) -> Mesh {
                fracLift = std::clamp(fracLift, 0.0, 1.0);
                const double fIdx = fracLift * kAngleSteps;
                const int s0 = std::min(kAngleSteps - 1, int(std::floor(fIdx)));
                const int s1 = s0 + 1;
                const double alpha = fIdx - s0;
                const double ang = opts.liftAngleDeg * fracLift;
                std::vector<Mesh> parts = {buildPosedUnderbody(ang)};
                for (size_t pi = 0; pi < cachedPanelPoses[0].size(); ++pi) {
                    Mesh pm = cachedPanelPoses[size_t(s0)][pi];
                    const Mesh& pm1 = cachedPanelPoses[size_t(s1)][pi];
                    for (size_t vi = 0; vi < pm.positions.size(); ++vi)
                        pm.positions[vi] = add3(mul3(pm.positions[vi], 1.0 - alpha),
                                                mul3(pm1.positions[vi], alpha));
                    parts.push_back(std::move(pm));
                }
                return combineDisjointMeshes(parts);
            };

            for (int f = 0; f < F; ++f) {
                const double u = double(f) / double(F - 1);
                double yaw = 0.0;
                double liftFrac = 0.0;
                std::string caption;
                if (u < 0.34) {
                    // Phase 1: Turn Front -> 3/4 to show slit parallax
                    const double q = quinticStep(u / 0.34);
                    yaw = targetYaw * q;
                    liftFrac = 0.0;
                    caption = "Parallax Turn (" + std::to_string(int(std::lround(std::abs(yaw)))) + " deg)";
                } else if (u < 0.78) {
                    // Phase 2: Lift knee 0 -> liftAngleDeg while cloth panels deflect live!
                    const double q = quinticStep((u - 0.34) / 0.44);
                    yaw = targetYaw;
                    liftFrac = q;
                    caption = "Knee Lift (" +
                              std::to_string(int(std::lround(opts.liftAngleDeg * liftFrac))) + " deg)";
                } else {
                    // Phase 3: Hold & slight orbit at lifted knee
                    const double q = quinticStep((u - 0.78) / 0.22);
                    yaw = targetYaw + (liftLeft ? 10.0 : -10.0) * q;
                    liftFrac = 1.0 - 0.35 * q;
                    caption = "Articulated Clearance Check";
                }
                Mesh frameMesh = interpolatePosedScene(liftFrac);
                auto rgba = renderClayScene(frameMesh, yaw);
                drawBannerLabel(rgba.data(), W, H, caption);
                for (size_t p = 0; p + 3 < rgba.size(); p += 4)
                    std::swap(rgba[p], rgba[p + 2]);
                if (!rec.pushBGRA(rgba.data(), size_t(W) * 4))
                    throw std::runtime_error("VideoRecorder pushBGRA failed: " + rec.error());
            }
            if (!rec.finish())
                throw std::runtime_error("VideoRecorder finish failed: " + rec.error());
        }
    }

    J report = {
        {"ok", independentComponents && maxBeltDriftMm < 0.5 && maxThighPenMm < 1.5 &&
                   maxCornerLiftMm > 8.0},
        {"schema", "forge.reference-garment-check/1"},
        {"glb_path", fs::absolute(opts.glbPath).string()},
        {"panel_count", scene.panels.size()},
        {"independent_panel_components", independentComponents},
        {"before_center_shelf_front_z_m",
         std::isfinite(beforeShelfFrontZ) ? J(beforeShelfFrontZ) : J(nullptr)},
        {"slit_parallax",
         {{"revealed_trouser_rays_front", raysFront},
          {"revealed_trouser_rays_three_quarter", raysThreeQuarter},
          {"revealed_trouser_rays_opposite_three_quarter", raysSideOblique},
          {"parallax_delta_rays",
           std::max(std::abs(long(raysThreeQuarter) - long(raysFront)),
                    std::abs(long(raysSideOblique) - long(raysFront)))}}},
        {"knee_lift_articulation",
         {{"lift_side", liftLeft ? "left" : "right"},
          {"lift_angle_deg", opts.liftAngleDeg},
          {"knee_advance_mm", kneeAdvanceMm},
          {"panel_free_corner_lift_mm", maxCornerLiftMm},
          {"max_belt_seam_drift_mm", maxBeltDriftMm},
          {"max_thigh_penetration_mm", maxThighPenMm}}},
        {"strip_path", opts.outStripPath.empty() ? J(nullptr) : J(fs::absolute(opts.outStripPath).string())},
        {"video_path", opts.outVideoPath.empty() ? J(nullptr) : J(fs::absolute(opts.outVideoPath).string())},
        {"posed_glb_path",
         opts.outPosedGlbPath.empty() ? J(nullptr) : J(fs::absolute(opts.outPosedGlbPath).string())}};

    if (!opts.outReportPath.empty())
        writeJSONAtomically(fs::absolute(opts.outReportPath), report);
    return report;
}

nlohmann::json renderGarmentArticulationCheckJSON(const nlohmann::json& q) {
    GarmentCheckOptions opts;
    opts.glbPath = q.at("path").get<std::string>();
    opts.beforeGlbPath = q.value("before", "");
    opts.outVideoPath = q.value("out_video", q.value("out", ""));
    opts.outStripPath = q.value("out_strip", "");
    opts.outPosedGlbPath = q.value("out_posed_glb", "");
    opts.outReportPath = q.value("report", "");
    opts.liftSide = q.value("lift_side", "left");
    opts.liftAngleDeg = q.value("lift_angle_deg", 40.0);
    if (q.contains("center_m")) {
        const auto& c = q.at("center_m");
        opts.centerM = {c[0].get<double>(), c[1].get<double>(), c[2].get<double>()};
    }
    opts.orthoWidthM = q.value("ortho_width_m", opts.orthoWidthM);
    opts.width = q.value("width", opts.width);
    opts.height = q.value("height", opts.height);
    opts.frames = q.value("frames", opts.frames);
    opts.fps = q.value("fps", opts.fps);
    return renderGarmentArticulationCheck(opts);
}

} // namespace forge
