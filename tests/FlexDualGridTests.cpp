// Contract: the flexible dual grid mesher (port of TRELLIS.2's O-Voxel) keeps sharp corners, keeps open edges open,
// closes closed shapes, and orients every face outward, from a mesh or from a signed field.
#include "forge/blender/FlexDualGrid.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <functional>
#include <map>

using namespace forge;
using namespace forge::blender;

namespace {
int step = 0;
void requireTrue(bool cond, const std::string& msg) {
    ++step;
    if (!cond) {
        std::cerr << "FAIL step " << step << ": " << msg << "\n";
        std::exit(1);
    }
}
struct EdgeStats {
    size_t open = 0, nonManifold = 0, misoriented = 0;
};
EdgeStats edges(const ForgeMesh& m) {
    std::map<std::pair<uint32_t, uint32_t>, std::pair<int, int>> e; // undirected -> (count, directed sum)
    for (size_t f = 0; f < m.numFaces(); ++f) {
        const uint32_t s = m.faceOffsets[f], t = m.faceOffsets[f + 1];
        for (uint32_t c = s; c < t; ++c) {
            const uint32_t a = m.cornerVerts[c], b = m.cornerVerts[c + 1 < t ? c + 1 : s];
            auto& v = e[{std::min(a, b), std::max(a, b)}];
            v.first += 1;
            v.second += a < b ? 1 : -1;
        }
    }
    EdgeStats st;
    for (const auto& [k, v] : e) {
        if (v.first == 1) ++st.open;
        else if (v.first > 2) ++st.nonManifold;
        else if (v.second != 0) ++st.misoriented;
    }
    return st;
}
double signedVolume(const ForgeMesh& m) {
    double v = 0;
    for (size_t f = 0; f < m.numFaces(); ++f) {
        const uint32_t s = m.faceOffsets[f], t = m.faceOffsets[f + 1];
        const Vec3 a = m.positions[m.cornerVerts[s]];
        for (uint32_t c = s + 1; c + 1 < t; ++c) {
            const Vec3 b = m.positions[m.cornerVerts[c]], d = m.positions[m.cornerVerts[c + 1]];
            v += (a.x * (b.y * d.z - b.z * d.y) - a.y * (b.x * d.z - b.z * d.x) + a.z * (b.x * d.y - b.y * d.x)) / 6.0;
        }
    }
    return v;
}
ForgeMesh cube(double s) { // axis-aligned cube [-s, s]^3, outward quads
    ForgeMesh m;
    m.name = "cube";
    for (int i = 0; i < 8; ++i) m.appendPoint({(i & 1) ? s : -s, (i & 2) ? s : -s, (i & 4) ? s : -s});
    m.appendFace({0, 2, 3, 1}); // -z
    m.appendFace({4, 5, 7, 6}); // +z
    m.appendFace({0, 1, 5, 4}); // -y
    m.appendFace({2, 6, 7, 3}); // +y
    m.appendFace({0, 4, 6, 2}); // -x
    m.appendFace({1, 3, 7, 5}); // +x
    m.buildTopology();
    return m;
}
} // namespace

int main() {
    // 1. a cube (closed, sharp): every corner keeps a vertex on it; faces closed and outward
    {
        const double s = 0.1037, h = 0.02;
        ForgeMesh m = cube(s);
        FlexDualGridOptions o;
        o.voxel = h;
        const auto rep = flexDualRemesh(m, o);
        std::cout << rep.dump() << "\n";
        const EdgeStats st = edges(m);
        std::cout << "cube edges: open " << st.open << " nonmanifold " << st.nonManifold << " misoriented " << st.misoriented << "\n";
        requireTrue(m.numFaces() > 100, "cube remeshed into many faces");
        requireTrue(st.open == 0 && st.nonManifold == 0, "cube stays closed and manifold");
        requireTrue(st.misoriented == 0, "neighbouring faces agree on winding");
        requireTrue(signedVolume(m) > 0, "faces point outward");
        double worstCorner = 0, worstPlane = 0;
        for (int i = 0; i < 8; ++i) {
            const Vec3 c{(i & 1) ? s : -s, (i & 2) ? s : -s, (i & 4) ? s : -s};
            double best = 1e9;
            for (const Vec3& p : m.positions) best = std::min(best, std::sqrt((p.x - c.x) * (p.x - c.x) + (p.y - c.y) * (p.y - c.y) + (p.z - c.z) * (p.z - c.z)));
            worstCorner = std::max(worstCorner, best);
        }
        for (const Vec3& p : m.positions)
            worstPlane = std::max(worstPlane, std::abs(std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)}) - s));
        std::cout << "cube: worst corner " << worstCorner << " m, worst off-surface " << worstPlane << " m\n";
        requireTrue(worstCorner < 0.05 * h, "sharp corners kept (a vertex within 5% of a voxel of each corner)");
        requireTrue(worstPlane < 0.02 * h, "every vertex on the cube's surface");
        const double vol = signedVolume(m), expect = 8 * s * s * s;
        requireTrue(std::abs(vol - expect) / expect < 0.01, "volume within 1%");
    }
    // 2. an open sheet (a torn hem stand-in): stays open, outline kept
    {
        ForgeMesh m;
        m.name = "sheet";
        const int n = 8;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) m.appendPoint({-0.1 + 0.2 * i / n, -0.1 + 0.2 * j / n, 0.0031 * std::sin(i * 0.7)});
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const uint32_t a = uint32_t(j * (n + 1) + i);
                m.appendFace({a, a + 1, a + uint32_t(n) + 2, a + uint32_t(n) + 1});
            }
        m.buildTopology();
        FlexDualGridOptions o;
        o.voxel = 0.013;
        flexDualRemesh(m, o);
        const EdgeStats st = edges(m);
        double maxX = -1, minX = 1;
        for (const Vec3& p : m.positions) maxX = std::max(maxX, p.x), minX = std::min(minX, p.x);
        std::cout << "sheet: faces " << m.numFaces() << ", open edges " << st.open << ", x " << minX << ".." << maxX << "\n";
        requireTrue(m.numFaces() > 50, "sheet meshed");
        requireTrue(st.open > 0 && st.nonManifold == 0, "the sheet stays an open sheet (no closing, no fins)");
        requireTrue(st.misoriented == 0, "sheet faces agree on winding");
        requireTrue(maxX > 0.1 - 0.013 && minX < -0.1 + 0.013, "outline kept within a voxel");
    }
    // 3. a signed field (sphere): closed, outward, on the surface
    {
        const double r = 0.12, h = 0.01;
        auto f = [&](const Vec3& p) { return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - r; };
        auto g = [&](const Vec3& p) { return p; };
        FlexDualGridOptions o;
        o.voxel = h;
        const FlexDualGrid grid = fieldToFlexDualGrid(f, g, {-0.15, -0.15, -0.15}, {0.15, 0.15, 0.15}, o);
        ForgeMesh m = flexDualGridToMesh(grid, "ball");
        const EdgeStats st = edges(m);
        double worst = 0;
        for (const Vec3& p : m.positions) worst = std::max(worst, std::abs(f(p)));
        std::cout << "ball: faces " << m.numFaces() << ", worst off-surface " << worst << "\n";
        requireTrue(st.open == 0 && st.nonManifold == 0 && st.misoriented == 0, "field mesh closed, manifold, consistent");
        requireTrue(signedVolume(m) > 0, "field mesh points outward");
        requireTrue(worst < 0.1 * h, "field vertices on the surface (within 10% of a voxel)");
    }
    // 4. manifold dual contouring of a sampled field: a sphere, and a wall thinner than a voxel (the case that pinches
    //    with one vertex per voxel)
    auto sample = [](const std::function<double(const Vec3&)>& f, Vec3 lo, Vec3 hi, double h) {
        SampledField F;
        F.lo = lo, F.h = h;
        F.n[0] = int32_t(std::ceil((hi.x - lo.x) / h)) + 1, F.n[1] = int32_t(std::ceil((hi.y - lo.y) / h)) + 1, F.n[2] = int32_t(std::ceil((hi.z - lo.z) / h)) + 1;
        F.v.resize(size_t(F.n[0]) * size_t(F.n[1]) * size_t(F.n[2]));
        for (int32_t i = 0; i < F.n[0]; ++i)
            for (int32_t j = 0; j < F.n[1]; ++j)
                for (int32_t k = 0; k < F.n[2]; ++k) F.v[(size_t(i) * size_t(F.n[1]) + size_t(j)) * size_t(F.n[2]) + size_t(k)] = float(f({lo.x + i * h, lo.y + j * h, lo.z + k * h}));
        return F;
    };
    {
        const double r = 0.12, h = 0.01;
        auto f = [&](const Vec3& p) { return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - r; };
        ForgeMesh m = sampledFieldToManifoldMesh(sample(f, {-0.153, -0.151, -0.157}, {0.15, 0.15, 0.15}, h), {}, "ball");
        const EdgeStats st = edges(m);
        double worst = 0;
        for (const Vec3& p : m.positions) worst = std::max(worst, std::abs(f(p)));
        std::cout << "manifold ball: faces " << m.numFaces() << ", worst off-surface " << worst << "\n";
        requireTrue(st.open == 0 && st.nonManifold == 0 && st.misoriented == 0, "manifold ball closed and consistent");
        requireTrue(signedVolume(m) > 0, "manifold ball points outward");
        requireTrue(worst < 0.1 * h, "manifold ball on the surface");
    }
    {
        // a curved plate 0.4 voxel thick (both of its surfaces cross the same cells), bounded so it is closed
        const double h = 0.01, half = 0.002;
        auto f = [&](const Vec3& p) {
            const double mid = 0.02 * std::sin(p.x * 20.0);
            const double slab = std::abs(p.z - mid) - half;
            const double box = std::max(std::abs(p.x), std::abs(p.y)) - 0.1;
            return std::max(slab, box);
        };
        ForgeMesh m = sampledFieldToManifoldMesh(sample(f, {-0.123, -0.121, -0.067}, {0.12, 0.12, 0.06}, h), {}, "plate");
        const EdgeStats st = edges(m);
        std::cout << "thin plate: faces " << m.numFaces() << ", open " << st.open << ", non-manifold " << st.nonManifold << ", misoriented " << st.misoriented << "\n";
        requireTrue(m.numFaces() > 100, "thin plate found (both sides)");
        requireTrue(st.nonManifold == 0 && st.misoriented == 0, "thin plate manifold: separate vertices per side, no pinch");
        requireTrue(st.open == 0, "thin plate closed");
    }
    {
        // messy field: many overlapping and nearly touching blobs and thin sheets (saddles everywhere)
        const double h = 0.01;
        std::vector<std::array<double, 4>> blobs;
        uint32_t seed = 12345;
        auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return double(seed >> 8) / double(1u << 24); };
        for (int i = 0; i < 60; ++i) blobs.push_back({rnd() * 0.3 - 0.15, rnd() * 0.3 - 0.15, rnd() * 0.3 - 0.15, 0.01 + rnd() * 0.04});
        auto f = [&](const Vec3& p) {
            double d = 1e9;
            for (const auto& b : blobs) d = std::min(d, std::sqrt((p.x - b[0]) * (p.x - b[0]) + (p.y - b[1]) * (p.y - b[1]) + (p.z - b[2]) * (p.z - b[2])) - b[3]);
            d = std::min(d, std::abs(p.y - 0.03 * std::sin(p.x * 40) * std::cos(p.z * 30)) - 0.0025); // thin wavy sheet
            return std::max(d, std::max({std::abs(p.x), std::abs(p.y), std::abs(p.z)}) - 0.17);
        };
        ForgeMesh m = sampledFieldToManifoldMesh(sample(f, {-0.2013, -0.2031, -0.2047}, {0.2, 0.2, 0.2}, h), {}, "mess");
        const EdgeStats st = edges(m);
        std::cout << "messy field: faces " << m.numFaces() << ", open " << st.open << ", non-manifold " << st.nonManifold << ", misoriented " << st.misoriented << "\n";
        requireTrue(st.nonManifold == 0, "messy field stays manifold");
        requireTrue(st.open == 0 && st.misoriented == 0, "messy field closed and consistent");
    }
    {
        // a ball cut by the grid's edge: the mesh still closes (beyond the grid counts as outside), and a far speck
        // is removed by dropSmallPieces
        const double h = 0.01;
        auto f = [&](const Vec3& p) {
            const double ball = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.12;
            const double speck = std::sqrt((p.x - 0.1) * (p.x - 0.1) + (p.y - 0.1) * (p.y - 0.1) + (p.z - 0.1) * (p.z - 0.1)) - 0.008;
            return std::min(ball, speck);
        };
        ForgeMesh m = sampledFieldToManifoldMesh(sample(f, {-0.0807, -0.15, -0.15}, {0.15, 0.15, 0.15}, h), {}, "cut");
        const EdgeStats st = edges(m);
        std::cout << "cut ball: faces " << m.numFaces() << ", open " << st.open << ", non-manifold " << st.nonManifold << "\n";
        requireTrue(st.open == 0 && st.nonManifold == 0 && st.misoriented == 0, "surface cut by the grid edge still closes");
        requireTrue(signedVolume(m) > 0, "cut ball points outward");
        const auto rep = dropSmallPieces(m, 60);
        std::cout << "specks: " << rep.dump() << "\n";
        requireTrue(rep["pieces_before"].get<size_t>() == 2 && rep["pieces_removed"].get<size_t>() == 1, "the far speck is removed, the ball kept");
    }
    std::cout << "flex dual grid contract: " << step << " checks passed\n";
    return 0;
}
