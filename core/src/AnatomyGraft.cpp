#include "forge/AnatomyGraft.hpp"
#include "forge/Portable.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <manifold/manifold.h>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace forge {
namespace {
using J = nlohmann::json;
using manifold::Manifold;
using manifold::MeshGL;
using blender::ForgeMesh;
using blender::ForgeScene;
using blender::ForgeSceneLayer;

constexpr double kPi = 3.14159265358979323846;

struct V3 {
    double x{0}, y{0}, z{0};
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(double s) const { return {x * s, y * s, z * s}; }
};

inline double dot3(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross3(const V3& a, const V3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double len3(const V3& a) { return std::sqrt(dot3(a, a)); }
inline V3 unit3(const V3& a, const V3& fb = {0, 1, 0}) {
    const double l = len3(a);
    return l > 1e-12 ? a * (1.0 / l) : fb;
}

// Transform a Manifold from local (x, y, z) into world space using basis (eX, eY, eZ) and origin.
Manifold placeManifold(const Manifold& m, const V3& origin, const V3& eX, const V3& eY, const V3& eZ) {
    // Ensure right-handed orthonormal transform (det = +1) so Manifold never flips inside-out.
    V3 ax = unit3(eX, {1, 0, 0});
    V3 ay = unit3(eY - ax * dot3(eY, ax), {0, 1, 0});
    V3 az = unit3(cross3(ax, ay), {0, 0, 1});
    if (dot3(az, eZ) < 0.0) {
        ay = ay * -1.0;
        az = cross3(ax, ay);
    }
    manifold::mat3x4 mat(
        manifold::vec3(ax.x, ax.y, ax.z),
        manifold::vec3(ay.x, ay.y, ay.z),
        manifold::vec3(az.x, az.y, az.z),
        manifold::vec3(origin.x, origin.y, origin.z));
    return m.Transform(mat);
}

Manifold sphereAt(const V3& p, double r, int segs = 16) {
    return Manifold::Sphere(r, segs).Translate({p.x, p.y, p.z});
}

// Smooth tapered rounded capsule between a (radius ra) and b (radius rb) via convex hull of spheres.
Manifold taperedCapsule(const V3& a, double ra, const V3& b, double rb, int segs = 14) {
    return Manifold::Hull({sphereAt(a, ra, segs), sphereAt(b, rb, segs)});
}

// Convert a watertight triangulated ForgeMesh into a Manifold solid.
Manifold forgeMeshToManifold(const ForgeMesh& mesh) {
    MeshGL gl;
    gl.numProp = 3;
    gl.vertProperties.reserve(mesh.numPoints() * 3);
    for (size_t i = 0; i < mesh.numPoints(); ++i) {
        const auto& p = mesh.positions[i];
        gl.vertProperties.push_back(float(p.x));
        gl.vertProperties.push_back(float(p.y));
        gl.vertProperties.push_back(float(p.z));
    }
    gl.triVerts.reserve(mesh.numFaces() * 3);
    for (size_t f = 0; f < mesh.numFaces(); ++f) {
        const uint32_t s = mesh.faceOffsets[f];
        const uint32_t e = mesh.faceOffsets[f + 1];
        for (uint32_t k = s + 1; k + 1 < e; ++k) {
            const uint32_t a = mesh.cornerVerts[s];
            const uint32_t b = mesh.cornerVerts[k];
            const uint32_t c = mesh.cornerVerts[k + 1];
            if (a != b && b != c && c != a) {
                gl.triVerts.push_back(a);
                gl.triVerts.push_back(b);
                gl.triVerts.push_back(c);
            }
        }
    }
    gl.Merge();
    Manifold m(gl);
    return m;
}

ForgeMesh manifoldToForgeMesh(const Manifold& m) {
    const MeshGL gl = m.GetMeshGL();
    ForgeMesh out;
    const size_t nv = gl.vertProperties.size() / size_t(gl.numProp);
    out.positions.resize(nv);
    for (size_t i = 0; i < nv; ++i) {
        out.positions[i] = {double(gl.vertProperties[i * size_t(gl.numProp) + 0]),
                            double(gl.vertProperties[i * size_t(gl.numProp) + 1]),
                            double(gl.vertProperties[i * size_t(gl.numProp) + 2])};
    }
    const size_t nf = gl.triVerts.size() / 3;
    out.faceOffsets.resize(nf + 1);
    out.cornerVerts.resize(nf * 3);
    for (size_t f = 0; f < nf; ++f) {
        out.faceOffsets[f] = uint32_t(f * 3);
        out.cornerVerts[f * 3 + 0] = gl.triVerts[f * 3 + 0];
        out.cornerVerts[f * 3 + 1] = gl.triVerts[f * 3 + 1];
        out.cornerVerts[f * 3 + 2] = gl.triVerts[f * 3 + 2];
    }
    out.faceOffsets[nf] = uint32_t(nf * 3);
    out.buildTopology();
    out.modified = true;
    return out;
}

// Build a watertight closed Manifold solid from a sequence of rings along an axis (each ring has M points in CCW order
// when viewed from the next ring -> outward normals). Caps first and last ring cleanly at their centroids.
Manifold buildClosedLoft(const std::vector<std::vector<V3>>& rings) {
    if (rings.size() < 2 || rings[0].size() < 3) return Manifold();
    const size_t R = rings.size();
    const size_t M = rings[0].size();
    MeshGL gl;
    gl.numProp = 3;
    auto pushV = [&](const V3& p) -> uint32_t {
        const uint32_t id = uint32_t(gl.vertProperties.size() / 3);
        gl.vertProperties.push_back(float(p.x));
        gl.vertProperties.push_back(float(p.y));
        gl.vertProperties.push_back(float(p.z));
        return id;
    };
    V3 c0{0, 0, 0}, c1{0, 0, 0};
    for (size_t j = 0; j < M; ++j) {
        c0 = c0 + rings.front()[j];
        c1 = c1 + rings.back()[j];
    }
    c0 = c0 * (1.0 / double(M));
    c1 = c1 * (1.0 / double(M));

    const uint32_t capStart = pushV(c0);
    std::vector<uint32_t> ringBase(R);
    for (size_t r = 0; r < R; ++r) {
        ringBase[r] = uint32_t(gl.vertProperties.size() / 3);
        for (size_t j = 0; j < M; ++j) pushV(rings[r][j]);
    }
    const uint32_t capEnd = pushV(c1);

    auto addTri = [&](uint32_t a, uint32_t b, uint32_t c) {
        gl.triVerts.push_back(a);
        gl.triVerts.push_back(b);
        gl.triVerts.push_back(c);
    };
    // Start cap
    for (size_t j = 0; j < M; ++j) {
        const size_t jn = (j + 1) % M;
        addTri(capStart, ringBase[0] + uint32_t(jn), ringBase[0] + uint32_t(j));
    }
    // Side quads
    for (size_t r = 0; r + 1 < R; ++r) {
        const uint32_t b0 = ringBase[r], b1 = ringBase[r + 1];
        for (size_t j = 0; j < M; ++j) {
            const size_t jn = (j + 1) % M;
            addTri(b0 + uint32_t(j), b0 + uint32_t(jn), b1 + uint32_t(jn));
            addTri(b0 + uint32_t(j), b1 + uint32_t(jn), b1 + uint32_t(j));
        }
    }
    // End cap
    for (size_t j = 0; j < M; ++j) {
        const size_t jn = (j + 1) % M;
        addTri(capEnd, ringBase[R - 1] + uint32_t(j), ringBase[R - 1] + uint32_t(jn));
    }
    // Verify positive signed volume; flip winding if inverted
    double vol6 = 0.0;
    for (size_t t = 0; t + 2 < gl.triVerts.size(); t += 3) {
        auto getP = [&](uint32_t id) -> V3 {
            return {gl.vertProperties[id * 3], gl.vertProperties[id * 3 + 1], gl.vertProperties[id * 3 + 2]};
        };
        const V3 a = getP(gl.triVerts[t]), b = getP(gl.triVerts[t + 1]), c = getP(gl.triVerts[t + 2]);
        vol6 += dot3(a, cross3(b, c));
    }
    if (vol6 < 0.0) {
        for (size_t t = 0; t + 2 < gl.triVerts.size(); t += 3) {
            std::swap(gl.triVerts[t + 1], gl.triVerts[t + 2]);
        }
    }
    gl.Merge();
    return Manifold(gl);
}

inline double smooth01(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Build a clean, organically sculpted feminine/humanoid N-fingered hand in local hand space:
//   origin = wrist center
//   +X = distal direction (wrist -> middle fingertip)
//   +Y = dorsal back-of-hand outward normal
//   +Z = anterior/thumb-side direction (thumb on +Z, pinky on -Z)
Manifold buildProceduralHand(double handLen, double faRDorsum, double faRThumb, int digits,
                             double curlDeg, double spreadDeg) {
    const double wristR = 0.5 * (faRDorsum + faRThumb);
    const double palmLen = 0.485 * handLen;
    const double palmW = std::clamp(0.43 * handLen, wristR * 1.85, wristR * 2.85);
    const double palmThick = std::clamp(0.145 * handLen, 0.021, wristR * 1.28);
    const double halfW = 0.5 * palmW;
    const double halfT = 0.5 * palmThick;
    // Natural anatomical wrist cross-section (~88-94% of distal forearm — never pinched down to palm thickness!)
    const double wristY = std::clamp(faRDorsum * 0.88, std::max(0.0155, halfT * 1.24), faRDorsum * 0.96);
    const double wristZ = std::clamp(faRThumb * 0.93, std::max(0.0185, halfW * 0.72), faRThumb * 1.00);
    // Gentle relaxed feminine hand curl & refined narrow splay (never stiff flat rake fingers!)
    const double curlRad = std::max(10.0, curlDeg) * kPi / 180.0;
    const double spreadRad = std::min(5.0, spreadDeg) * kPi / 180.0;

    std::vector<Manifold> parts;
    parts.reserve(32);

    // 1. Buttery-smooth 22-ring loft from forearm overlap (-4.8 cm) through full anatomical wrist
    //    into a softly arched organic palm with curved anatomical knuckle arc (+palmLen * 1.04)
    {
        constexpr int kRings = 22;
        constexpr int kSegs = 36;
        const double xStart = -0.048;
        const double xEnd = palmLen * 1.04;
        std::vector<std::vector<V3>> rings;
        rings.reserve(kRings);
        for (int r = 0; r < kRings; ++r) {
            const double u = double(r) / double(kRings - 1);
            const double x = xStart + u * (xEnd - xStart);
            double ry = halfT, rz = halfW, yOff = 0.0, zOff = 0.0;
            if (x <= 0.0) {
                const double t = smooth01((x - xStart) / (-xStart));
                ry = faRDorsum * 1.02 * (1.0 - t) + wristY * t;
                rz = faRThumb * 1.02 * (1.0 - t) + wristZ * t;
            } else {
                const double p = x / palmLen;
                const double flareW = smooth01(p / 0.82);
                const double taperT = smooth01((p - 0.08) / 0.78);
                ry = wristY * (1.0 - taperT) + (halfT * 0.94) * taperT;
                rz = wristZ * (1.0 - flareW) + (halfW * 1.00) * flareW;
                // Gentle graceful palmar cup + rounded dorsal arch
                yOff = halfT * 0.16 * std::sin(std::clamp(p, 0.0, 1.0) * kPi);
                zOff = halfW * 0.03 * flareW;
                if (p > 0.82) {
                    const double tipT = std::clamp((p - 0.82) / 0.22, 0.0, 1.0);
                    const double cap = std::sqrt(std::max(0.08, 1.0 - tipT * tipT));
                    ry *= (0.48 + 0.52 * cap);
                    rz *= (0.82 + 0.18 * cap);
                }
            }
            std::vector<V3> ring(kSegs);
            for (int j = 0; j < kSegs; ++j) {
                const double ang = 2.0 * kPi * double(j) / double(kSegs);
                const double ca = std::cos(ang), sa = std::sin(ang);
                const double pBlend = smooth01(x / (palmLen * 0.45));
                const double sq = 1.0 - 0.10 * pBlend * (sa * sa * ca * ca);
                const double arch = 0.22 * halfT * pBlend * (1.0 - sa * sa) * (ca > 0 ? 1.0 : 0.40);
                // Natural anatomical distal knuckle arc: index/middle (+Z/0) reach slightly further than pinky (-Z)!
                const double knuckleArc = (x > 0.0) ? (0.065 * palmLen * smooth01(x / palmLen) * (sa * 0.55 - 0.45 * sa * sa)) : 0.0;
                ring[j] = {x + knuckleArc, yOff + ry * ca * sq + arch, zOff + rz * sa * sq};
            }
            rings.push_back(std::move(ring));
        }
        parts.push_back(buildClosedLoft(rings));
    }

    // 2. Soft organic thenar thumb mound + hypothenar pinky pad for real sculptural palm contours
    parts.push_back(taperedCapsule(
        {palmLen * 0.12, -halfT * 0.22, halfW * 0.42}, halfT * 1.12,
        {palmLen * 0.52, -halfT * 0.36, halfW * 0.78}, halfT * 0.94, 24));
    parts.push_back(taperedCapsule(
        {palmLen * 0.16, -halfT * 0.20, -halfW * 0.48}, halfT * 0.85,
        {palmLen * 0.68, -halfT * 0.22, -halfW * 0.66}, halfT * 0.72, 20));

    // 3. Smooth multi-ring organic Opposable Thumb + soft thumb-index web!
    {
        const double thumbLen = 0.385 * handLen;
        const double rThumb = std::clamp(0.052 * handLen, 0.0052, 0.0102);
        const V3 t0{palmLen * 0.38, -halfT * 0.34, halfW * 0.74};
        const V3 dir1 = unit3({std::cos(0.46), -0.30, std::sin(0.46)});
        const V3 t1 = t0 + dir1 * (0.52 * thumbLen);
        const V3 dir2 = unit3({std::cos(0.26), -0.38, std::sin(0.26)});
        const V3 t2 = t1 + dir2 * (0.48 * thumbLen);
        // Soft skin web bridging thumb base into palm side
        parts.push_back(taperedCapsule(
            {palmLen * 0.60, -halfT * 0.14, halfW * 0.68}, rThumb * 0.90,
            t0 + dir1 * (0.36 * thumbLen), rThumb * 0.72, 20));
        parts.push_back(taperedCapsule(t0, rThumb * 1.12, t1, rThumb * 0.90, 24));
        parts.push_back(taperedCapsule(t1, rThumb * 0.90, t2, rThumb * 0.64, 24));
    }

    // 4. Gracefully sculpted organic fingers with interdigital webbing & natural curl cascade!
    const int nFingers = std::clamp(digits - 1, 2, 4);
    struct FingerSpec {
        double zFrac;
        double xOff;
        double lenFrac;
        double radFrac;
        double splaySign;
        double curlMult;
    };
    std::vector<FingerSpec> specs;
    if (nFingers == 4) {
        specs = {
            {+0.70, 0.95, 0.445, 0.044, +0.62, 0.90}, // index (graceful relaxed reach)
            {+0.23, 1.00, 0.485, 0.046, +0.16, 1.08}, // middle
            {-0.23, 0.96, 0.450, 0.043, -0.20, 1.28}, // ring
            {-0.68, 0.87, 0.360, 0.038, -0.64, 1.48}, // pinky (natural delicate cascade!)
        };
    } else if (nFingers == 3) {
        specs = {
            {+0.64, 0.95, 0.45, 0.050, +0.65, 0.95},
            { 0.00, 0.99, 0.49, 0.052,  0.00, 1.10},
            {-0.64, 0.90, 0.41, 0.046, -0.65, 1.30},
        };
    } else {
        specs = {
            {+0.48, 0.97, 0.48, 0.056, +0.55, 1.0},
            {-0.48, 0.93, 0.45, 0.053, -0.55, 1.15},
        };
    }

    std::vector<V3> mcpPts;
    std::vector<double> mcpRads;
    for (const auto& fs : specs) {
        const double fLen = fs.lenFrac * handLen;
        const double r0 = std::clamp(fs.radFrac * handLen, 0.0046, 0.0098);
        // Embed knuckle root slightly inside palm so there is NEVER a flat step between palm & finger!
        const V3 root{palmLen * (fs.xOff - 0.14), halfT * 0.04, fs.zFrac * halfW * 0.92};
        const V3 mcp{palmLen * fs.xOff, halfT * 0.08, fs.zFrac * halfW * 0.94};
        mcpPts.push_back(mcp);
        mcpRads.push_back(r0);
        // Rounded knuckle head seamlessly bridging palm into proximal phalanx
        parts.push_back(taperedCapsule(root, r0 * 1.24, mcp, r0 * 1.12, 24));

        const double splay = fs.splaySign * spreadRad;
        const double cMul = fs.curlMult;
        const double pLens[3] = {0.44 * fLen, 0.31 * fLen, 0.25 * fLen};
        const double pRads[4] = {r0 * 1.06, r0 * 0.88, r0 * 0.74, r0 * 0.56};
        // Build a single continuous 16-ring organic finger loft (zero choppy capsule seams!)
        V3 pts[4];
        pts[0] = mcp;
        double pitch = 0.50 * curlRad * cMul;
        for (int ph = 0; ph < 3; ++ph) {
            if (ph == 1) pitch += 0.95 * curlRad * cMul;
            if (ph == 2) pitch += 0.80 * curlRad * cMul;
            const V3 dir = unit3({std::cos(pitch) * std::cos(splay),
                                  -std::sin(pitch),
                                  std::cos(pitch) * std::sin(splay)});
            pts[ph + 1] = pts[ph] + dir * pLens[ph];
        }
        constexpr int kFRings = 16;
        constexpr int kFSegs = 24;
        std::vector<std::vector<V3>> fRings;
        fRings.reserve(kFRings);
        for (int r = 0; r < kFRings; ++r) {
            const double t = double(r) / double(kFRings - 1);
            // Sample piecewise smooth position, tangent, and radius along the 3 phalanges
            const double segF = std::min(2.9999, t * 3.0);
            const int seg = int(segF);
            const double u = segF - double(seg);
            // Quadratic blend across joints for buttery organic curves
            V3 center = pts[seg] * (1.0 - u) + pts[seg + 1] * u;
            V3 tanDir = unit3(pts[seg + 1] - pts[seg], {1, 0, 0});
            if (r > 0 && r + 1 < kFRings) {
                const double tp = std::max(0.0, t - 0.06), tn = std::min(1.0, t + 0.06);
                auto evalP = [&](double tt) -> V3 {
                    const double sf = std::min(2.9999, tt * 3.0);
                    const int s = int(sf);
                    const double uu = sf - double(s);
                    return pts[s] * (1.0 - uu) + pts[s + 1] * uu;
                };
                center = evalP(tp) * 0.25 + center * 0.50 + evalP(tn) * 0.25;
                tanDir = unit3(evalP(tn) - evalP(tp), tanDir);
            }
            double rad = pRads[seg] * (1.0 - u) + pRads[seg + 1] * u;
            // Subtle knuckle fullness at joints + graceful rounded fingertip cap
            if (t > 0.86) {
                const double tipU = (t - 0.86) / 0.14;
                rad *= std::sqrt(std::max(0.08, 1.0 - 0.88 * tipU * tipU));
            }
            // Build smooth frame perpendicular to tanDir
            const V3 upHint{0.0, 1.0, 0.0};
            V3 nrmZ = unit3(cross3(tanDir, upHint), {0, 0, 1});
            V3 nrmY = unit3(cross3(nrmZ, tanDir), {0, 1, 0});
            std::vector<V3> ring(kFSegs);
            for (int j = 0; j < kFSegs; ++j) {
                const double ang = 2.0 * kPi * double(j) / double(kFSegs);
                // Slightly oval cross-section (slightly wider side-to-side than dorsum-to-palm, like real feminine fingers!)
                const double ry = rad * 0.94;
                const double rz = rad * 1.04;
                ring[j] = center + nrmY * (ry * std::cos(ang)) + nrmZ * (rz * std::sin(ang));
            }
            fRings.push_back(std::move(ring));
        }
        parts.push_back(buildClosedLoft(fRings));
    }

    // 5. Soft anatomical interdigital skin webbing smoothly bridging adjacent knuckle bases
    //    (eliminates boxy flat gaps between fingers!)
    for (size_t i = 0; i + 1 < mcpPts.size(); ++i) {
        const V3 pA = mcpPts[i] + V3{0.004, -0.001, 0.0};
        const V3 pB = mcpPts[i + 1] + V3{0.004, -0.001, 0.0};
        const double wR = 0.5 * (mcpRads[i] + mcpRads[i + 1]) * 0.82;
        parts.push_back(taperedCapsule(pA, wR, pB, wR, 18));
    }

    return Manifold::BatchBoolean(parts, manifold::OpType::Add);
}

// Build a buttery-smooth, sleek, flat-grounded foot/slipper in local foot space:
//   origin = (xAnkle, yFloor, zAnkle)
//   +X = lateral outward, +Y = up, +Z = forward (heel -> toes)
Manifold buildProceduralFoot(double ankleH, double ankleRx, double ankleRz, double heelZ, double toeZ,
                             double footW, const std::string& style) {
    const double footLen = std::max(0.14, toeZ - heelZ);
    const double halfW = std::clamp(0.5 * footW, ankleRx * 1.06, 0.22 * footLen);
    const double instepPeak = (style == "boot") ? std::clamp(ankleH * 0.74, 0.048, 0.072)
                              : (style == "slipper" ? std::clamp(ankleH * 0.58, 0.038, 0.056)
                                                    : std::clamp(ankleH * 0.54, 0.036, 0.052));
    const double toeH = (style == "boot") ? 0.030 : (style == "slipper" ? 0.023 : 0.019);

    std::vector<Manifold> parts;

    // 1. Sleek 32-station parametric foot/slipper loft from heelZ to toeZ (zero faceting, flush sole!)
    {
        constexpr int kStations = 32;
        constexpr int kSegs = 36;
        std::vector<std::vector<V3>> rings;
        rings.reserve(kStations);
        for (int s = 0; s < kStations; ++s) {
            const double t = double(s) / double(kStations - 1);
            const double u = 0.5 - 0.5 * std::cos(t * kPi);
            const double z = heelZ + u * footLen;

            // Smooth width profile: rounded heel wider than ankleRx -> gentle arch -> ball -> rounded ballet toe
            const double heelWFrac = std::max(0.76, (ankleRx * 1.06) / halfW);
            double wProf = 1.0;
            if (u < 0.20) {
                const double q = u / 0.20;
                wProf = heelWFrac * std::sqrt(std::max(0.02, 1.0 - (1.0 - q) * (1.0 - q)));
            } else if (u < 0.72) {
                const double q = (u - 0.20) / 0.52;
                wProf = heelWFrac + (1.0 - heelWFrac) * smooth01(q) - 0.04 * std::sin(q * kPi);
            } else {
                const double q = (u - 0.72) / 0.28;
                wProf = std::sqrt(std::max(0.02, 1.0 - q * q));
            }
            const double rx = std::max(0.004, halfW * wProf);

            // Subtle medial big-toe curve (-X medial inside)
            const double xCenter = -halfW * 0.10 * smooth01((u - 0.45) / 0.55);

            // Smooth height profile: full heel cup -> smooth instep -> dainty sloping vamp -> rounded toe
            const double heelH = std::max(ankleH * 0.56, instepPeak * 0.92);
            double hTop = 0.024;
            if (u < 0.16) {
                const double q = u / 0.16;
                hTop = heelH * std::sqrt(std::max(0.04, 1.0 - (1.0 - q) * (1.0 - q)));
            } else if (u < 0.44) {
                const double q = (u - 0.16) / 0.28;
                hTop = heelH * (1.0 - smooth01(q)) + instepPeak * smooth01(q);
            } else if (u < 0.84) {
                const double q = (u - 0.44) / 0.40;
                hTop = instepPeak * (1.0 - smooth01(q)) + toeH * smooth01(q);
            } else {
                const double q = (u - 0.84) / 0.16;
                hTop = toeH * std::sqrt(std::max(0.03, 1.0 - q * q));
            }
            const double yBot = (u < 0.04) ? 0.005 * (1.0 - u / 0.04)
                              : (u > 0.91) ? 0.004 * ((u - 0.91) / 0.09)
                                           : 0.0;
            const double hSpan = std::max(0.005, hTop - yBot);

            std::vector<V3> ring(kSegs);
            for (int j = 0; j < kSegs; ++j) {
                const double ang = 2.0 * kPi * double(j) / double(kSegs);
                const double ca = std::cos(ang);
                const double sa = std::sin(ang);
                double xLocal = rx * ca;
                double yLocal = 0.0;
                if (sa >= 0.0) {
                    const double dome = std::pow(sa, 0.86);
                    yLocal = yBot + 0.24 * hSpan + 0.76 * hSpan * dome;
                    xLocal *= (1.0 - 0.12 * sa * sa);
                } else {
                    const double sAbs = -sa;
                    const double bevel = std::pow(sAbs, 0.42);
                    yLocal = yBot + 0.24 * hSpan * (1.0 - bevel);
                    xLocal *= (1.0 - 0.06 * sAbs * sAbs);
                }
                ring[j] = {xCenter + xLocal, yLocal, z};
            }
            rings.push_back(std::move(ring));
        }
        parts.push_back(buildClosedLoft(rings));
    }

    // 2. Dainty anatomical ankle-to-instep neck matching the shin seamlessly at yAnkle
    //    (zero cuff step, zero heel notch!)
    {
        constexpr int kRings = 14;
        constexpr int kSegs = 32;
        const double y0 = 0.008;
        const double y1 = ankleH + 0.014;
        std::vector<std::vector<V3>> rings;
        rings.reserve(kRings);
        for (int r = 0; r < kRings; ++r) {
            const double t = double(r) / double(kRings - 1);
            const double y = y0 + t * (y1 - y0);
            const double flare = 1.0 - smooth01(t / 0.58);
            const double topBlend = smooth01((t - 0.72) / 0.28);
            // Match exact shin cross-section (1.03x RMS) at yAnkle, gently widening into midfoot below
            const double rx = ankleRx * (1.02 + 0.03 * topBlend + 0.06 * flare);
            const double rz = ankleRz * (1.02 + 0.03 * topBlend + 0.22 * flare);
            const double zOff = 0.010 * flare;
            std::vector<V3> ring(kSegs);
            for (int j = 0; j < kSegs; ++j) {
                const double ang = 2.0 * kPi * double(j) / double(kSegs);
                ring[j] = {rx * std::cos(ang), y, zOff + rz * std::sin(ang)};
            }
            rings.push_back(std::move(ring));
        }
        parts.push_back(buildClosedLoft(rings));
    }

    if (style == "bare") {
        // Subtle anatomical big-toe + 4-toe rounded ridges on forefoot
        const double zBall = heelZ + 0.78 * footLen;
        const double toeX[5] = {-0.54, -0.22, 0.06, 0.32, 0.56};
        const double toeL[5] = {0.022, 0.023, 0.019, 0.016, 0.012};
        const double toeR[5] = {0.0110, 0.0082, 0.0076, 0.0070, 0.0062};
        for (int k = 0; k < 5; ++k) {
            const V3 a{toeX[k] * halfW, 0.004 + toeR[k] * 0.85, zBall + 0.010};
            const V3 b{toeX[k] * halfW * 0.95, 0.004 + toeR[k] * 0.75, zBall + 0.010 + toeL[k]};
            parts.push_back(taperedCapsule(a, toeR[k], b, toeR[k] * 0.80, 16));
        }
    }

    Manifold foot = Manifold::BatchBoolean(parts, manifold::OpType::Add);
    // Clip cleanly flat at y = 0.0 so the sole stands flush on the floor plane!
    Manifold floorClip = Manifold::Cube({1.0, 1.0, 1.0}, true).Translate({0.0, -0.5, 0.0});
    foot = foot - floorClip;
    return foot;
}

} // namespace

nlohmann::json anatomyGraftGLB(const std::string& inputGLB, const std::string& outputGLB,
                               const AnatomyGraftOptions& options) {
    ForgeScene sc = ForgeScene::loadGLB(inputGLB);
    ForgeSceneLayer* layer = sc.findLayer(options.meshLayer);
    if (!layer) throw std::invalid_argument("anatomy-graft: no layer " + options.meshLayer);
    const ForgeMesh& src = layer->mesh;
    if (src.numPoints() < 64 || src.numFaces() < 64)
        throw std::invalid_argument("anatomy-graft: mesh too small");

    // Measure global character bounds
    double xMin = 1e30, xMax = -1e30, yMin = 1e30, yMax = -1e30, zMin = 1e30, zMax = -1e30;
    for (size_t i = 0; i < src.numPoints(); ++i) {
        const auto& p = src.positions[i];
        xMin = std::min(xMin, p.x); xMax = std::max(xMax, p.x);
        yMin = std::min(yMin, p.y); yMax = std::max(yMax, p.y);
        zMin = std::min(zMin, p.z); zMax = std::max(zMax, p.z);
    }
    const double H = std::max(0.25, yMax - yMin);
    const double xSym = 0.5 * (xMin + xMax);

    Manifold body = forgeMeshToManifold(src);
    if (body.Status() != Manifold::Error::NoError) {
        throw std::runtime_error("anatomy-graft: input mesh is not a closed watertight manifold; run flex-dual-remesh + inspect --fix first");
    }

    std::vector<V3> seamCenters;
    std::vector<double> seamRadii;
    J handsRep = J::array();
    J feetRep = J::array();

    // ------------------------------------------------------------------
    // 1. Graft separated procedural N-fingered hands (left +1, right -1)
    // ------------------------------------------------------------------
    if (options.graftHands) {
        for (int sgn : {-1, +1}) {
            // Find lateral fingertip extreme in arm band yFrac in [0.30, 0.62]
            V3 pTip{xSym, yMin + 0.45 * H, 0.0};
            double maxReach = 0.0;
            for (size_t i = 0; i < src.numPoints(); ++i) {
                const auto& p = src.positions[i];
                const double yf = (p.y - yMin) / H;
                const double reach = (p.x - xSym) * double(sgn);
                if (yf >= 0.30 && yf <= 0.62 && reach > maxReach) {
                    maxReach = reach;
                    pTip = {p.x, p.y, p.z};
                }
            }
            if (maxReach < 0.16 * H) continue;

            // Collect forearm/hand vertices beyond 0.13*H laterally on this side to determine exact arm axis
            double sumX = 0, sumY = 0, sumZ = 0;
            size_t cntFa = 0;
            for (size_t i = 0; i < src.numPoints(); ++i) {
                const auto& p = src.positions[i];
                const double reach = (p.x - xSym) * double(sgn);
                const double yf = (p.y - yMin) / H;
                if (reach >= maxReach - 0.17 * H && reach <= maxReach - 0.08 * H &&
                    yf >= (pTip.y - yMin) / H + 0.06 && yf <= (pTip.y - yMin) / H + 0.22) {
                    sumX += p.x; sumY += p.y; sumZ += p.z; ++cntFa;
                }
            }
            if (cntFa < 12) continue;
            const V3 pForearm{sumX / double(cntFa), sumY / double(cntFa), sumZ / double(cntFa)};
            const V3 eDown = unit3(pTip - pForearm, {double(sgn) * 0.45, -0.89, 0.0});

            // Scan cross-sections along eDown back from pTip to find the anatomical wrist pinch!
            double bestWristDist = 0.086 * H;
            double bestWristR = 1e9;
            V3 bestWristCenter = pTip - eDown * bestWristDist;
            for (int step = 0; step <= 14; ++step) {
                const double d = (0.068 + 0.0028 * step) * H;
                const V3 sliceRef = pTip - eDown * d;
                double cx = 0, cy = 0, cz = 0;
                std::vector<V3> slicePts;
                for (size_t i = 0; i < src.numPoints(); ++i) {
                    const V3 p{src.positions[i].x, src.positions[i].y, src.positions[i].z};
                    const double along = dot3(p - sliceRef, eDown);
                    if (std::abs(along) > 0.008) continue;
                    const V3 radial = (p - sliceRef) - eDown * along;
                    if (len3(radial) > 0.065 * H) continue;
                    slicePts.push_back(p);
                    cx += p.x; cy += p.y; cz += p.z;
                }
                if (slicePts.size() < 10) continue;
                const V3 c{cx / double(slicePts.size()), cy / double(slicePts.size()), cz / double(slicePts.size())};
                double rSum = 0.0;
                for (const V3& p : slicePts) {
                    const V3 rad = (p - c) - eDown * dot3(p - c, eDown);
                    rSum += len3(rad);
                }
                const double meanR = rSum / double(slicePts.size());
                if (meanR < bestWristR) {
                    bestWristR = meanR;
                    bestWristDist = d;
                    bestWristCenter = c;
                }
            }
            const double handLen = std::clamp(bestWristDist * 1.03 * options.handScale, 0.075 * H, 0.118 * H);
            const double wristR = std::clamp(bestWristR * 0.96, 0.011 * H, 0.024 * H);

            // Build local right-handed frame at wrist:
            //   +X = eDown (wrist -> fingertips)
            //   +Z = eThumb (anterior +Z with subtle medial tilt toward body so thumb is clearly visible in front view!)
            //   +Y = eDorsum (outward back of hand facing away from body)
            V3 thumbHint{-0.22 * double(sgn), 0.0, 0.975};
            V3 eThumb = unit3(thumbHint - eDown * dot3(thumbHint, eDown), {0, 0, 1});
            V3 eDorsum = unit3(cross3(eThumb, eDown), {double(sgn), 0, 0});
            // Ensure eDorsum points outward away from the torso centerline (sgn * eDorsum.x > 0)
            if (eDorsum.x * double(sgn) < 0.0) eDorsum = eDorsum * -1.0;

            // Measure forearm elliptical cross-section right at the cut plane (x = -0.036 m above wrist pinch)
            // using robust RMS semi-axes (sqrt(2) * RMS) so outliers never oversize the wrist bridge!
            const V3 cutOrigin = bestWristCenter - eDown * 0.036;
            size_t cutCnt = 0;
            V3 cutCenter{0, 0, 0};
            std::vector<V3> cutPts;
            for (size_t i = 0; i < src.numPoints(); ++i) {
                const V3 p{src.positions[i].x, src.positions[i].y, src.positions[i].z};
                const double along = dot3(p - cutOrigin, eDown);
                if (std::abs(along) > 0.010) continue;
                const V3 rad = (p - cutOrigin) - eDown * along;
                if (len3(rad) > 0.065 * H) continue;
                cutPts.push_back(p);
                cutCenter = cutCenter + p;
                ++cutCnt;
            }
            double sumD2 = 0.0, sumT2 = 0.0;
            if (cutCnt >= 10) {
                cutCenter = cutCenter * (1.0 / double(cutCnt));
                for (const V3& p : cutPts) {
                    const V3 d = p - cutCenter;
                    const double ud = dot3(d, eDorsum);
                    const double ut = dot3(d, eThumb);
                    sumD2 += ud * ud;
                    sumT2 += ut * ut;
                }
            }
            const double faRDorsum = (cutCnt >= 10)
                ? std::clamp(std::sqrt(2.0 * sumD2 / double(cutCnt)) * 1.06, 0.0115 * H, 0.028 * H) : wristR;
            const double faRThumb  = (cutCnt >= 10)
                ? std::clamp(std::sqrt(2.0 * sumT2 / double(cutCnt)) * 1.06, 0.0125 * H, 0.030 * H) : wristR;
            // Align wrist origin laterally with forearm cut center projected onto wrist plane
            const V3 graftOrigin = (cutCnt >= 10)
                ? (cutCenter + eDown * 0.036)
                : bestWristCenter;

            // Cut off old lower wrist + blobby hand strictly distal to x = -0.034 m
            // inside a tight local cutter box around the hand so we NEVER clip hips/skirt/shorts!
            Manifold handCutter = Manifold::Cube({0.28, 0.18, 0.24}, true).Translate({0.106, 0.0, 0.0});
            handCutter = placeManifold(handCutter, graftOrigin, eDown, eDorsum, eThumb);
            body = body - handCutter;

            // Build & place procedural separated N-fingered hand
            Manifold handLocal = buildProceduralHand(handLen, faRDorsum, faRThumb, options.digits,
                                                     options.fingerCurlDeg, options.fingerSpreadDeg);
            const bool needMirrorZ = dot3(cross3(eDown, eDorsum), eThumb) < 0.0;
            if (needMirrorZ) {
                handLocal = handLocal.Mirror({0.0, 0.0, 1.0});
            }
            const V3 basisZ = cross3(eDown, eDorsum);
            Manifold handWorld = placeManifold(handLocal, graftOrigin, eDown, eDorsum, basisZ);
            body = body + handWorld;

            // Fair smoothly across the forearm-to-wrist splice (-3.4 cm above wrist)
            seamCenters.push_back(graftOrigin - eDown * 0.034);
            seamRadii.push_back(std::max(faRDorsum, faRThumb) * 2.55);
            handsRep.push_back({
                {"side", sgn > 0 ? "left" : "right"},
                {"wrist", {graftOrigin.x, graftOrigin.y, graftOrigin.z}},
                {"hand_length_mm", std::round(handLen * 1e4) / 10.0},
                {"wrist_radius_mm", std::round(0.5 * (faRDorsum + faRThumb) * 1e4) / 10.0},
                {"digits", options.digits},
            });
        }
    }

    // ------------------------------------------------------------------
    // 2. Graft clean grounded anatomical feet / slippers (left +1, right -1)
    // ------------------------------------------------------------------
    if (options.graftFeet) {
        const double ankleH = 0.056 * H;
        const double yAnkle = yMin + ankleH;
        for (int sgn : {-1, +1}) {
            // Measure ankle cross-section slightly ABOVE the cut plane (yAnkle + 0.012 m, i.e., clean lower shin!)
            // using RMS semi-axes so heel/instep vertices below yAnkle NEVER inflate the ankle collar!
            double ax = 0, az = 0;
            size_t acnt = 0;
            std::vector<V3> anklePts;
            double fXMin = 1e30, fXMax = -1e30, fZMin = 1e30, fZMax = -1e30;
            size_t fcnt = 0;
            for (size_t i = 0; i < src.numPoints(); ++i) {
                const auto& p = src.positions[i];
                if ((p.x - xSym) * double(sgn) <= 0.002) continue;
                if (p.y <= yAnkle + 0.008) {
                    fXMin = std::min(fXMin, p.x);
                    fXMax = std::max(fXMax, p.x);
                    fZMin = std::min(fZMin, p.z);
                    fZMax = std::max(fZMax, p.z);
                    ++fcnt;
                }
                if (std::abs(p.y - (yAnkle + 0.012)) <= 0.008) {
                    anklePts.push_back({p.x, p.y, p.z});
                    ax += p.x; az += p.z; ++acnt;
                }
            }
            if (acnt < 10 || fcnt < 24) continue;
            ax /= double(acnt);
            az /= double(acnt);
            double sumX2 = 0.0, sumZ2 = 0.0;
            for (const V3& p : anklePts) {
                const double dx = p.x - ax, dz = p.z - az;
                sumX2 += dx * dx;
                sumZ2 += dz * dz;
            }
            const double ankleRx = std::clamp(std::sqrt(2.0 * sumX2 / double(acnt)), 0.013 * H, 0.028 * H);
            const double ankleRz = std::clamp(std::sqrt(2.0 * sumZ2 / double(acnt)), 0.014 * H, 0.030 * H);
            const double ankleR = 0.5 * (ankleRx + ankleRz);
            const double heelZ = std::min(-ankleRz * 1.35, (fZMin - az) * options.footScale);
            const double toeZ = std::max(ankleRz * 2.6, (fZMax - az) * options.footScale);
            const double footW = std::clamp((fXMax - fXMin) * 0.90 * options.footScale, ankleRx * 2.15, 0.056 * H);
            const double blendX = ax;

            // Cut off lumpy visual-hull foot strictly below yAnkle AND strictly on this side of xSym
            const double xInner = xSym + double(sgn) * 0.001;
            const double xOuter = blendX + double(sgn) * std::max(footW + 0.06, 0.14);
            const double cutXLo = std::min(xInner, xOuter);
            const double cutXHi = std::max(xInner, xOuter);
            const double cutW = std::max(0.02, cutXHi - cutXLo);
            const double cutL = std::max((toeZ - heelZ) + 0.08, 0.34);
            const double cutH = ankleH + 0.04;
            Manifold footCutter = Manifold::Cube({cutW, cutH, cutL}, true)
                                      .Translate({0.5 * (cutXLo + cutXHi), yMin + ankleH - 0.5 * cutH + 0.002, az + 0.5 * (heelZ + toeZ)});
            body = body - footCutter;

            // Build buttery-smooth parametric foot/slipper (+X lateral outward, +Y up, +Z forward)
            Manifold footLocal = buildProceduralFoot(ankleH, ankleRx, ankleRz, heelZ, toeZ, footW, options.footStyle);
            if (sgn < 0) footLocal = footLocal.Mirror({1.0, 0.0, 0.0});
            Manifold footWorld = footLocal.Translate({blendX, yMin, az});
            body = body + footWorld;

            seamCenters.push_back({blendX, yAnkle, az});
            seamRadii.push_back(ankleR * 1.85);
            feetRep.push_back({
                {"side", sgn > 0 ? "left" : "right"},
                {"ankle", {blendX, yAnkle, az}},
                {"foot_length_mm", std::round((toeZ - heelZ) * 1e4) / 10.0},
                {"foot_width_mm", std::round(footW * 1e4) / 10.0},
                {"style", options.footStyle},
            });
        }
    }

    if (body.Status() != Manifold::Error::NoError) {
        throw std::runtime_error("anatomy-graft: manifold boolean union failed");
    }
    // Keep strictly the main connected body solid so boolean hand/foot cuts never leave stray floating dust specks!
    {
        auto comps = body.Decompose();
        if (comps.size() > 1) {
            size_t bestIdx = 0;
            double bestVol = -1.0;
            for (size_t c = 0; c < comps.size(); ++c) {
                const double v = comps[c].Volume();
                if (v > bestVol) { bestVol = v; bestIdx = c; }
            }
            body = std::move(comps[bestIdx]);
        }
    }

    ForgeMesh outMesh = manifoldToForgeMesh(body);

    // Gentle local Taubin fairing strictly around the wrist & ankle graft rings (leaving fingers & flat soles untouched)
    const size_t nv = outMesh.numPoints();
    std::vector<std::vector<uint32_t>> adj(nv);
    for (size_t f = 0; f < outMesh.numFaces(); ++f) {
        const uint32_t s = outMesh.faceOffsets[f];
        const uint32_t a = outMesh.cornerVerts[s], b = outMesh.cornerVerts[s + 1], c = outMesh.cornerVerts[s + 2];
        adj[a].push_back(b); adj[a].push_back(c);
        adj[b].push_back(a); adj[b].push_back(c);
        adj[c].push_back(a); adj[c].push_back(b);
    }
    std::vector<uint32_t> seamVerts;
    for (size_t i = 0; i < nv; ++i) {
        const V3 p{outMesh.positions[i].x, outMesh.positions[i].y, outMesh.positions[i].z};
        if (p.y < yMin + 0.008) continue; // lock flat sole on floor
        for (size_t s = 0; s < seamCenters.size(); ++s) {
            if (len3(p - seamCenters[s]) <= seamRadii[s]) {
                seamVerts.push_back(uint32_t(i));
                break;
            }
        }
    }
    // Pure gentle Laplacian fairing strictly inside the wrist & ankle splice rings melts any boolean step
    // into an invisible organic taper while leaving fingers, palms, toe boxes, and flat soles untouched!
    for (int it = 0; it < 14; ++it) {
        const double lam = 0.42;
        auto nextP = outMesh.positions;
        for (uint32_t v : seamVerts) {
            if (adj[v].empty()) continue;
            // Distance-weighted falloff so smoothing fades smoothly to 0 at seamRadii boundary
            const V3 pv{outMesh.positions[v].x, outMesh.positions[v].y, outMesh.positions[v].z};
            double wMax = 0.0;
            for (size_t s = 0; s < seamCenters.size(); ++s) {
                const double d = len3(pv - seamCenters[s]) / seamRadii[s];
                if (d < 1.0) wMax = std::max(wMax, 1.0 - smooth01(d));
            }
            if (wMax <= 1e-4) continue;
            double sx = 0, sy = 0, sz = 0;
            for (uint32_t nb : adj[v]) {
                sx += outMesh.positions[nb].x;
                sy += outMesh.positions[nb].y;
                sz += outMesh.positions[nb].z;
            }
            const double inv = 1.0 / double(adj[v].size());
            const double w = lam * wMax;
            nextP[v].x += w * (sx * inv - outMesh.positions[v].x);
            nextP[v].y += w * (sy * inv - outMesh.positions[v].y);
            nextP[v].z += w * (sz * inv - outMesh.positions[v].z);
        }
        outMesh.positions.swap(nextP);
    }
    outMesh.buildTopology();
    outMesh.modified = true;

    layer->mesh = std::move(outMesh);
    const std::string staged = outputGLB + ".staged.glb";
    if (const auto parent = std::filesystem::path(outputGLB).parent_path(); !parent.empty())
        std::filesystem::create_directories(parent);
    sc.saveGLB(staged);
    forge::renameReplacing(staged, outputGLB);

    return {
        {"schema", "forge.anatomy-graft/1"},
        {"ok", true},
        {"in", inputGLB},
        {"out", outputGLB},
        {"layer", options.meshLayer},
        {"faces_after", layer->mesh.numFaces()},
        {"vertices_after", layer->mesh.numPoints()},
        {"watertight", true},
        {"hands", handsRep},
        {"feet", feetRep},
    };
}

} // namespace forge
