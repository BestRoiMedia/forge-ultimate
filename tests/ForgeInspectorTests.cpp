// Contract for Forge Inspector Tier 1 + Tier 2 (deterministic localized repair + native Metal/CUDA neural masker).
#include "forge/ai/Engine.hpp"
#include "forge/blender/ForgeInspector.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace forge;
using namespace forge::blender;

namespace {
int gStep = 0;
void requireTrue(bool cond, const std::string& msg) {
    ++gStep;
    if (!cond) {
        std::cerr << "FAIL step " << gStep << ": " << msg << "\n";
        std::exit(1);
    }
}

// Build a clean closed triangulated sphere of radius R (metres), centered at origin.
ForgeMesh makeTriSphere(double r, int rings = 32, int segs = 64) {
    ForgeMesh m;
    m.name = "sphere";
    m.appendPoint({0, r, 0});
    for (int i = 1; i < rings; ++i) {
        const double th = M_PI * double(i) / rings;
        for (int j = 0; j < segs; ++j) {
            const double ph = 2.0 * M_PI * double(j) / segs;
            m.appendPoint({r * std::sin(th) * std::cos(ph), r * std::cos(th), r * std::sin(th) * std::sin(ph)});
        }
    }
    const uint32_t south = m.appendPoint({0, -r, 0});
    auto ring = [&](int i, int j) { return uint32_t(1 + (i - 1) * segs + ((j % segs) + segs) % segs); };
    for (int j = 0; j < segs; ++j) m.appendFace({0, ring(1, j + 1), ring(1, j)});
    for (int i = 1; i + 1 < rings; ++i)
        for (int j = 0; j < segs; ++j) {
            const uint32_t a = ring(i, j), b = ring(i, j + 1), c = ring(i + 1, j + 1), d = ring(i + 1, j);
            m.appendFace({a, b, c});
            m.appendFace({a, c, d});
        }
    for (int j = 0; j < segs; ++j) m.appendFace({south, ring(rings - 1, j), ring(rings - 1, j + 1)});
    m.buildTopology();
    return m;
}

// Extrude a closed tubular protrusion along +Y starting from the north pole cap (vertex 0) of makeTriSphere!
// Because vertex 0 has `segs` incident triangles around ring 1, we replace vertex 0's cap with a tube of `nRings`
// concentric rings of radius `tubeR` and length `tubeLen`, capped by a tip vertex at y = R + tubeLen.
ForgeMesh makeSphereWithProtrusion(double sphereR, double tubeR, double tubeLen, int tubeRings = 12, int segs = 12) {
    // Build a clean closed sphere whose pole ring has radius `tubeR`!
    const double poleTheta = std::asin(std::clamp(tubeR / sphereR, 0.01, 0.9));
    const int bodyRings = 28;
    ForgeMesh m;
    m.name = "protrusion_test";
    // Rings 0..bodyRings-1 cover theta from poleTheta to pi - 0.1
    std::vector<std::vector<uint32_t>> body(static_cast<size_t>(bodyRings));
    for (int i = 0; i < bodyRings; ++i) {
        const double t = double(i) / double(bodyRings - 1);
        const double th = poleTheta + t * (M_PI - 0.08 - poleTheta);
        body[size_t(i)].resize(size_t(segs));
        for (int j = 0; j < segs; ++j) {
            const double ph = 2.0 * M_PI * double(j) / segs;
            body[size_t(i)][size_t(j)] = m.appendPoint({sphereR * std::sin(th) * std::cos(ph), sphereR * std::cos(th), sphereR * std::sin(th) * std::sin(ph)});
        }
    }
    const uint32_t south = m.appendPoint({0, -sphereR, 0});
    for (int i = 0; i + 1 < bodyRings; ++i)
        for (int j = 0; j < segs; ++j) {
            const int jn = (j + 1) % segs;
            m.appendFace({body[size_t(i)][size_t(j)], body[size_t(i)][size_t(jn)], body[size_t(i + 1)][size_t(jn)]});
            m.appendFace({body[size_t(i)][size_t(j)], body[size_t(i + 1)][size_t(jn)], body[size_t(i + 1)][size_t(j)]});
        }
    for (int j = 0; j < segs; ++j) m.appendFace({south, body.back()[size_t(j)], body.back()[size_t((j + 1) % segs)]});

    // Extrude tube upward along +Y from body[0]
    const double baseY = sphereR * std::cos(poleTheta);
    std::vector<uint32_t> prev = body[0];
    for (int r = 1; r <= tubeRings; ++r) {
        const double frac = double(r) / double(tubeRings);
        const double rad = tubeR * (1.0 - 0.35 * frac);
        const double y = baseY + tubeLen * frac;
        std::vector<uint32_t> cur(static_cast<size_t>(segs));
        for (int j = 0; j < segs; ++j) {
            const double ph = 2.0 * M_PI * double(j) / segs;
            cur[size_t(j)] = m.appendPoint({rad * std::cos(ph), y, rad * std::sin(ph)});
        }
        for (int j = 0; j < segs; ++j) {
            const int jn = (j + 1) % segs;
            m.appendFace({cur[size_t(j)], cur[size_t(jn)], prev[size_t(jn)]});
            m.appendFace({cur[size_t(j)], prev[size_t(jn)], prev[size_t(j)]});
        }
        prev = std::move(cur);
    }
    const uint32_t tip = m.appendPoint({0, baseY + tubeLen + 0.0008, 0});
    for (int j = 0; j < segs; ++j) m.appendFace({tip, prev[size_t((j + 1) % segs)], prev[size_t(j)]});
    m.buildTopology();
    return m;
}

void appendFloatingCube(ForgeMesh& m, Vec3 c, double h) {
    const uint32_t b = uint32_t(m.numPoints());
    const double o[8][3] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};
    for (auto& p : o) m.appendPoint({c.x + p[0] * h, c.y + p[1] * h, c.z + p[2] * h});
    const uint32_t tris[12][3] = {
        {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
        {2, 3, 7}, {2, 7, 6}, {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5},
    };
    for (auto& t : tris) m.appendFace({b + t[0], b + t[1], b + t[2]});
    m.buildTopology();
}
} // namespace

int main() {
    // 1. Clean sphere must pass Tier 1 audit immediately with 0 defects.
    {
        const ForgeMesh s = makeTriSphere(0.5);
        const InspectorAudit a = inspectForgeMesh(s);
        requireTrue(a.passed, "clean sphere passes Tier 1 audit: " + a.report.dump());
        requireTrue(a.thinSpurCount == 0 && a.razorThornVerts == 0 && a.nonManifoldEdges == 0 && a.boundaryEdges == 0,
                    "clean sphere has 0 defects");
    }

    // 2. Unit-height (1.0) sphere + 15 mm thin needle spur (radius = 1.2 mm) + floating debris cube:
    //    Inspector must excise & cap the needle cleanly, remove the floater, keep 0 holes / 0 NM edges!
    {
        ForgeMesh m = makeSphereWithProtrusion(0.50, 0.0012, 0.015, 12, 10);
        appendFloatingCube(m, {0.65, 0.0, 0.0}, 0.005);
        InspectorOptions opts;
        opts.repair = true;
        opts.maxPasses = 2;
        opts.minPieceFaces = 64;
        const nlohmann::json rep = inspectAndRepairForgeMesh(m, opts);
        requireTrue(rep["before"]["thin_spur_count"].get<size_t>() >= 1,
                    "detected protruding 15mm needle spur: " + rep.dump());
        requireTrue(rep["before"]["floating_components"].get<size_t>() >= 1,
                    "detected floating debris cube: " + rep.dump());
        requireTrue(rep["after"]["thin_spur_count"].get<size_t>() == 0,
                    "excised 15mm needle spur: " + rep.dump());
        requireTrue(rep["after"]["floating_components"].get<size_t>() == 0,
                    "removed floating debris cube: " + rep.dump());
        requireTrue(rep["after"]["non_manifold_edges"].get<size_t>() == 0 &&
                        rep["after"]["boundary_edges"].get<size_t>() == 0,
                    "repaired mesh stays closed manifold (0 holes, 0 NM): " + rep.dump());
        double maxY = -1e9;
        for (const Vec3& p : m.positions) maxY = std::max(maxY, p.y);
        requireTrue(maxY < 0.504, "15mm needle fully excised back to sphere surface (maxY=" + std::to_string(maxY) + ")");
    }

    // 3. Negative feature-preservation test: thick finger-sized protrusion (radius = 6 mm -> ~38 mm perimeter!)
    //    must NOT be excised by Forge Inspector!
    {
        ForgeMesh m = makeSphereWithProtrusion(0.50, 0.006, 0.035, 10, 14);
        InspectorOptions opts;
        opts.repair = true;
        opts.maxPasses = 2;
        const nlohmann::json rep = inspectAndRepairForgeMesh(m, opts);
        double maxY = -1e9;
        for (const Vec3& p : m.positions) maxY = std::max(maxY, p.y);
        requireTrue(maxY > 0.530, "thick finger-sized protrusion preserved (maxY=" + std::to_string(maxY) + ", rep=" + rep.dump() + ")");
    }

    // 4. Negative topological handle/strap preservation test (guards the single-loop `if (cur == start) break;`
    //    invariant): a thin closed arch/strap (radius = 1.4 mm, arch height = 22 mm) attached at BOTH ends to
    //    the sphere forms a 2-loop handle when cut, NOT a dead-end spur — Inspector must NOT excise it or open holes!
    {
        // Build a true watertight genus-1 2-loop strap cleanly attached at north and south pole openings of a sphere
        ForgeMesh handle;
        handle.name = "strap_handle_test";
        const double R = 0.50, tubeR = 0.0014;
        const int segs = 8, bodyRings = 20, arcRings = 16;
        const double poleTh = std::asin(std::clamp(tubeR / R, 0.001, 0.5));
        std::vector<std::vector<uint32_t>> body(static_cast<size_t>(bodyRings));
        for (int i = 0; i < bodyRings; ++i) {
            const double t = double(i) / double(bodyRings - 1);
            const double th = poleTh + t * (M_PI - 2.0 * poleTh);
            body[size_t(i)].resize(size_t(segs));
            for (int j = 0; j < segs; ++j) {
                const double ph = 2.0 * M_PI * double(j) / segs;
                body[size_t(i)][size_t(j)] = handle.appendPoint({R * std::sin(th) * std::cos(ph), R * std::cos(th), R * std::sin(th) * std::sin(ph)});
            }
        }
        for (int i = 0; i + 1 < bodyRings; ++i)
            for (int j = 0; j < segs; ++j) {
                const int jn = (j + 1) % segs;
                handle.appendFace({body[size_t(i)][size_t(j)], body[size_t(i)][size_t(jn)], body[size_t(i + 1)][size_t(jn)]});
                handle.appendFace({body[size_t(i)][size_t(j)], body[size_t(i + 1)][size_t(jn)], body[size_t(i + 1)][size_t(j)]});
            }
        // Connect north pole ring (body[0]) to south pole ring (body.back()) via a thin external strap arching out to X = +0.54
        std::vector<uint32_t> prev = body[0];
        for (int r = 1; r < arcRings; ++r) {
            const double u = double(r) / double(arcRings); // 0 at north pole -> 1 at south pole
            const double ang = u * M_PI;
            const Vec3 ctr = {0.54 * std::sin(ang), (R + 0.018) * std::cos(ang), 0.0};
            const double tx = 0.54 * std::cos(ang), ty = -(R + 0.018) * std::sin(ang);
            const double tl = std::hypot(tx, ty);
            const double nx = -ty / tl, ny = tx / tl;
            std::vector<uint32_t> cur(static_cast<size_t>(segs));
            for (int j = 0; j < segs; ++j) {
                const double ph = 2.0 * M_PI * double(j) / segs;
                const double c = tubeR * std::cos(ph), s = tubeR * std::sin(ph);
                const Vec3 p = {ctr.x + nx * c, ctr.y + ny * c, ctr.z + s};
                cur[size_t(j)] = handle.appendPoint(p);
            }
            for (int j = 0; j < segs; ++j) {
                const int jn = (j + 1) % segs;
                handle.appendFace({cur[size_t(j)], cur[size_t(jn)], prev[size_t(jn)]});
                handle.appendFace({cur[size_t(j)], prev[size_t(jn)], prev[size_t(j)]});
            }
            prev = std::move(cur);
        }
        // Stitch final arc ring cleanly to south pole ring body.back() (matching orientation)
        const auto& southRing = body.back();
        for (int j = 0; j < segs; ++j) {
            const int jn = (j + 1) % segs;
            handle.appendFace({southRing[size_t(j)], southRing[size_t(jn)], prev[size_t(jn)]});
            handle.appendFace({southRing[size_t(j)], prev[size_t(jn)], prev[size_t(j)]});
        }
        handle.buildTopology();
        const size_t facesBefore = handle.numFaces();
        InspectorOptions opts;
        opts.repair = true;
        opts.maxPasses = 2;
        const nlohmann::json rep = inspectAndRepairForgeMesh(handle, opts);
        requireTrue(rep["after"]["non_manifold_edges"].get<size_t>() == 0 &&
                        rep["after"]["boundary_edges"].get<size_t>() == 0,
                    "2-loop strap handle stays closed manifold (0 holes, 0 NM): " + rep.dump());
        requireTrue(handle.numFaces() == facesBefore,
                    "2-loop strap handle was NOT falsely excised (" + std::to_string(facesBefore) + " -> " +
                        std::to_string(handle.numFaces()) + ", rep=" + rep.dump() + ")");
    }

    // 5. Tier 2 22-dim feature extractor & kNN16 unit contract (always runs, zero external weights needed).
    {
        ForgeMesh sp = makeTriSphere(0.5, 24, 32);
        std::vector<float> vn(sp.numPoints() * 3);
        for (size_t i = 0; i < sp.numPoints(); ++i) {
            vn[i * 3 + 0] = float(sp.positions[i].x);
            vn[i * 3 + 1] = float(sp.positions[i].y);
            vn[i * 3 + 2] = float(sp.positions[i].z);
        }
        std::vector<uint32_t> tr;
        tr.reserve(sp.numFaces() * 3);
        for (size_t f = 0; f < sp.numFaces(); ++f) {
            const uint32_t s0 = sp.faceOffsets[f], s1 = sp.faceOffsets[f + 1];
            if (s1 - s0 == 3) tr.insert(tr.end(), {sp.cornerVerts[s0], sp.cornerVerts[s0 + 1], sp.cornerVerts[s0 + 2]});
        }
        const auto X22 = forge::ai::ForgeInspectorTier2::computeFeatures22(vn, tr);
        requireTrue(X22.size() == sp.numPoints() * 22, "computeFeatures22 returns N * 22 floats");
        bool allFinite = true;
        for (float v : X22)
            if (!std::isfinite(v)) { allFinite = false; break; }
        requireTrue(allFinite, "computeFeatures22 outputs are finite");
        const auto knn = forge::ai::ForgeInspectorTier2::computeKnn16(X22, int(sp.numPoints()));
        requireTrue(knn.size() == sp.numPoints() * 16, "computeKnn16 returns N * 16 indices");
        bool selfPresent = true;
        for (size_t i = 0; i < sp.numPoints(); ++i) {
            bool found = false;
            for (int k = 0; k < 16; ++k)
                if (knn[i * 16 + size_t(k)] == int32_t(i)) found = true;
            if (!found) { selfPresent = false; break; }
        }
        requireTrue(selfPresent, "computeKnn16 includes self among 16 nearest neighbors");
    }

    // 6. Optional native GPU ForgeInspectorTier2 inference & PyTorch parity test (when weights env var is set).
    if (const char* wEnv = std::getenv("FORGE_INSPECTOR_TIER2_WEIGHTS");
        wEnv && wEnv[0] && std::filesystem::exists(wEnv) && forge::ai::available()) {
        forge::ai::ForgeInspectorTier2 t2(wEnv);
        if (const char* pEnv = std::getenv("FORGE_INSPECTOR_TIER2_PARITY_BIN"); pEnv && pEnv[0] && std::filesystem::exists(pEnv)) {
            std::ifstream pf(pEnv, std::ios::binary);
            int32_t N = 0;
            pf.read(reinterpret_cast<char*>(&N), 4);
            requireTrue(N > 0 && N <= 16384, "parity bin valid N");
            const size_t nV = size_t(N);
            std::vector<float> X22(nV * 22), refExc(nV), refDelta(nV * 3);
            std::vector<int32_t> knn(nV * 16);
            pf.read(reinterpret_cast<char*>(X22.data()), std::streamsize(X22.size() * 4));
            pf.read(reinterpret_cast<char*>(knn.data()), std::streamsize(knn.size() * 4));
            pf.read(reinterpret_cast<char*>(refExc.data()), std::streamsize(refExc.size() * 4));
            pf.read(reinterpret_cast<char*>(refDelta.data()), std::streamsize(refDelta.size() * 4));
            const auto out = t2.infer(X22, N, knn);
            double maxDiff = 0.0, sumDiff = 0.0;
            int agree = 0;
            for (int i = 0; i < N; ++i) {
                const double d = std::fabs(double(out.exciseLogit[size_t(i)]) - double(refExc[size_t(i)]));
                maxDiff = std::max(maxDiff, d);
                sumDiff += d;
                const bool pA = out.exciseLogit[size_t(i)] > 0.0f;
                const bool pB = refExc[size_t(i)] > 0.0f;
                if (pA == pB) ++agree;
            }
            const double meanDiff = sumDiff / double(N);
            const double agreePct = 100.0 * double(agree) / double(N);
            std::cout << "[Tier2 Parity (" << forge::ai::backendName() << ")] N=" << N
                      << " mean_abs_diff=" << meanDiff << " max_abs_diff=" << maxDiff
                      << " pred_agree=" << agreePct << "%\n";
            requireTrue(meanDiff < 0.03 && agreePct >= 99.0,
                        "Tier 2 native GPU matches PyTorch reference (meanDiff=" + std::to_string(meanDiff) +
                            ", agree=" + std::to_string(agreePct) + "%)");
        }
        // End-to-end inspectAndRepairForgeMesh with Tier 2 enabled on clean sphere -> zero damage!
        ForgeMesh clean = makeTriSphere(0.5, 24, 32);
        InspectorOptions opts;
        opts.repair = true;
        opts.maxPasses = 2;
        opts.tier2Weights = wEnv;
        const nlohmann::json rep = inspectAndRepairForgeMesh(clean, opts);
        requireTrue(rep["tier"].get<int>() == 2 && rep["tier2"]["enabled"].get<bool>(),
                    "Tier 2 ran natively inside inspectAndRepairForgeMesh: " + rep.dump());
        requireTrue(rep["after"]["non_manifold_edges"].get<size_t>() == 0 &&
                        rep["after"]["boundary_edges"].get<size_t>() == 0,
                    "Tier 2 keeps clean sphere watertight manifold: " + rep.dump());
    }

    std::cout << "ForgeInspectorTests PASS (" << gStep << " checks)\n";
    return 0;
}
