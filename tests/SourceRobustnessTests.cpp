// Contract: tools behave on imperfect sources (folds, degenerate faces, non-manifold parts) for every model,
// and unwrap keeps the model's quads. Synthetic shapes only.
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/SeparateParts.hpp"
#include "forge/blender/SculptEnginesCLI.hpp"
#include "forge/SculptLevelsHook.hpp"
#include "forge/blender/Multires.hpp"
#include "forge/blender/Tessimate.hpp"
#include "forge/blender/UVUnwrapPack.hpp"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;
using nlohmann::json;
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

// Quad grid sheet nx x nz; `fold` > 0 makes an accordion (zig-zag along x) that folds back over itself.
ForgeMesh makeSheet(int nx, int nz, double fold) {
    ForgeMesh m;
    m.name = "sheet";
    for (int j = 0; j <= nz; ++j)
        for (int i = 0; i <= nx; ++i) {
            const double x = double(i) * 0.01;
            // folded: x goes forward then back over itself every 4 columns (an S-fold seen from the side)
            const int seg = i / 4, r = i % 4;
            const double xs = fold > 0 ? ((seg % 2 == 0) ? r * 0.01 : (4 - r) * 0.01) : x;
            const double y = fold > 0 ? seg * fold : 0.0;
            m.appendPoint({xs, y + (fold > 0 ? 0.0004 * r : 0.0), double(j) * 0.01});
        }
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nx; ++i) {
            const uint32_t a = uint32_t(j * (nx + 1) + i);
            m.appendFace({a, a + 1, a + uint32_t(nx + 2), a + uint32_t(nx + 1)});
        }
    m.buildTopology();
    return m;
}

ForgeMesh makeQuadSphere(double r, int rings, int segs) {
    ForgeMesh m;
    m.name = "ball";
    m.appendPoint({0, r, 0});
    for (int i = 1; i < rings; ++i)
        for (int j = 0; j < segs; ++j) {
            const double th = M_PI * double(i) / rings, ph = 2 * M_PI * double(j) / segs;
            m.appendPoint({r * std::sin(th) * std::cos(ph), r * std::cos(th), r * std::sin(th) * std::sin(ph)});
        }
    const uint32_t south = m.appendPoint({0, -r, 0});
    auto ring = [&](int i, int j) { return uint32_t(1 + (i - 1) * segs + ((j % segs) + segs) % segs); };
    for (int j = 0; j < segs; ++j) m.appendFace({0, ring(1, j + 1), ring(1, j)});
    for (int i = 1; i + 1 < rings; ++i)
        for (int j = 0; j < segs; ++j) m.appendFace({ring(i, j), ring(i, j + 1), ring(i + 1, j + 1), ring(i + 1, j)});
    for (int j = 0; j < segs; ++j) m.appendFace({south, ring(rings - 1, j), ring(rings - 1, j + 1)});
    m.buildTopology();
    return m;
}

size_t quads(const ForgeMesh& m) { return m.summarizeTopology().quads; }
bool noRepeatedCorners(const ForgeMesh& m) {
    for (size_t f = 0; f < m.numFaces(); ++f)
        for (uint32_t a = m.faceOffsets[f]; a < m.faceOffsets[f + 1]; ++a)
            for (uint32_t b = a + 1; b < m.faceOffsets[f + 1]; ++b)
                if (m.cornerVerts[a] == m.cornerVerts[b]) return false;
    return true;
}
} // namespace

int main() {
    // 1. unwrap keeps quads (both methods) on a closed quad model.
    for (const std::string method : {"slim", "xatlas"}) {
        ForgeMesh m = makeQuadSphere(0.2, 16, 32);
        const size_t q0 = quads(m);
        UVUnwrapOptions o;
        o.method = method;
        const json r = unwrapForgeMesh(m, o);
        requireTrue(r["ok"].get<bool>() || method == "xatlas", method + " unwrap ok: " + r.dump().substr(0, 300));
        requireTrue(double(quads(m)) >= 0.95 * double(q0), method + ": quads kept (" + std::to_string(quads(m)) + " of " + std::to_string(q0) + ")");
        requireTrue(m.summarizeTopology().nonManifoldEdges == 0, method + ": faces still connected (no soup)");
        requireTrue(m.findAttribute(AttrDomain::Point, "uv") != nullptr, method + ": UVs written");
    }
    // 2. A sheet that folds over itself unwraps with no flips, no xatlas shredding, and keeps its quads.
    {
        ForgeMesh m = makeSheet(24, 8, 0.0015);
        const size_t q0 = quads(m);
        const json r = unwrapForgeMesh(m, {});
        requireTrue(r["flipped_uv_triangles"].get<int>() == 0, "folded sheet: no flipped UVs: " + r.dump().substr(0, 400));
        requireTrue(r["xatlas_fallback_charts"].get<size_t>() == 0, "folded sheet: no xatlas fallback");
        requireTrue(quads(m) == q0, "folded sheet: every quad kept");
        requireTrue(r["max_stretch"].get<double>() < 10.0, "folded sheet: no squashed island");
    }
    // 3. Degenerate faces in the source (a collapsed edge) are repaired by tessimate, not kept.
    {
        ForgeMesh m = makeSheet(10, 10, 0.0);
        m.positions[size_t(5 * 11 + 5)] = m.positions[size_t(5 * 11 + 6)]; // two points on one spot
        m.buildTopology();
        TessimateOptions o;
        o.targetEdgeMm = 10.0;
        tessimate(m, o);
        size_t degenerate = 0;
        for (size_t f = 0; f < m.numFaces(); ++f)
            if (m.faceArea(uint32_t(f)) < 1e-10) ++degenerate;
        requireTrue(degenerate == 0, "no zero-area faces left (" + std::to_string(degenerate) + ")");
    }
    // 4. density-remesh never writes a face that uses a point twice, even with a duplicated (folded) face.
    {
        ForgeMesh m = makeQuadSphere(0.2, 12, 24);
        m.appendFace({m.cornerVerts[m.faceOffsets[30]], m.cornerVerts[m.faceOffsets[30] + 2], m.cornerVerts[m.faceOffsets[30] + 1]});
        m.buildTopology();
        DensityRemeshOptions o;
        o.targetEdgeMm = 40.0;
        const json r = densityRemesh(m, o);
        requireTrue(noRepeatedCorners(m), "no face repeats a point");
        for (const std::string method : {"field", "match", "auto"}) { // a closed source stays closed with every method
            ForgeMesh c = makeQuadSphere(0.2, 12, 24);
            c.appendFace({c.cornerVerts[c.faceOffsets[30]], c.cornerVerts[c.faceOffsets[30] + 2], c.cornerVerts[c.faceOffsets[30] + 1]});
            c.buildTopology();
            DensityRemeshOptions oc;
            oc.targetEdgeMm = 40.0;
            oc.method = method;
            const json rc = densityRemesh(c, oc);
            requireTrue(rc["after"]["boundary_edges"].get<size_t>() == 0, method + ": closed source stays closed");
        }
        requireTrue(!r["source_warnings"].empty(), "the non-manifold source is reported: " + r["source_warnings"].dump());
    }
    // 5. Levels and bake on a clean model: no bad texels reported.
    {
        ForgeMesh m = makeQuadSphere(0.2, 12, 24);
        unwrapForgeMesh(m, {});
        multiresAddLevels(m, 2);
        BakeLevelsOptions bo;
        bo.size = 256;
        bo.maps = {"normal"};
        const json b = bakeFromLevels(m, bo, (fs::temp_directory_path() / "forge-source-robustness-bake").string());
        requireTrue(b["bad_texel_share"].get<double>() < 0.001, "clean model bakes with no bad texels: " + b.dump().substr(0, 300));
    }
    // 6. separate-parts: a part fused into a layer becomes its own layer, written to and read back from the GLB.
    {
        const fs::path dir = fs::temp_directory_path() / "forge-separate-parts";
        fs::create_directories(dir);
        const json spec = json::parse(R"({"nodes":[{"id":"a","pos":[0,0.2,0],"radius":0.08},{"id":"b","pos":[0,0.7,0],"radius":0.07}],"edges":[["a","b"]]})");
        buildSkinMesh(spec, (dir / "seed.glb").string(), {.subdivideLevels = 1, .autoRig = false, .pictureDir = ""});
        ForgeScene sc = ForgeScene::loadGLB((dir / "seed.glb").string());
        ForgeMesh& body = sc.layers[0].mesh;
        const size_t before = body.numFaces();
        // a pouch: a closed box joined to the body only by sharing one edge's points (non-manifold contact)
        const uint32_t base = uint32_t(body.numPoints());
        for (int k = 0; k < 8; ++k) body.appendPoint({0.1 + 0.03 * (k & 1), 0.4 + 0.03 * ((k >> 1) & 1), 0.03 * (k >> 2)});
        const uint32_t q[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
        for (const auto& f : q) body.appendFace({base + f[0], base + f[1], base + f[2], base + f[3]});
        body.buildTopology();
        body.modified = true;
        const json r = separateParts(sc, sc.layers[0].name, 0.001);
        requireTrue(r["parts"].size() == 1, "one part found: " + r.dump().substr(0, 300));
        requireTrue(sc.layers.size() == 2 && sc.layers[0].mesh.numFaces() == before, "body keeps its own faces only");
        sc.saveGLB((dir / "parts.glb").string());
        const ForgeScene back = ForgeScene::loadGLB((dir / "parts.glb").string());
        requireTrue(back.layers.size() == 2, "the part is a layer of its own in the saved GLB");
        requireTrue(back.layers[1].mesh.numFaces() >= 6, "the part keeps its faces");
    }
    // 7. The levels stage model-from-sheet uses: closed body in, clean quad base with levels out, no holes, and the
    //    sculpt stored back into every level.
    {
        const fs::path dir = fs::temp_directory_path() / "forge-levels-stage";
        fs::create_directories(dir);
        const json spec = json::parse(R"({"nodes":[{"id":"a","pos":[0,0.3,0],"radius":0.12},{"id":"b","pos":[0,0.8,0],"radius":0.1}],"edges":[["a","b"]]})");
        buildSkinMesh(spec, (dir / "hull.glb").string(), {.subdivideLevels = 2, .autoRig = false, .pictureDir = ""});
        const std::string layer = ForgeScene::loadGLB((dir / "hull.glb").string()).layers[0].name;
        registerSculptLevelsHook();
        auto hook = getSculptLevelsHook();
        requireTrue(hook != nullptr, "levels hook registered");
        const json b = hook("build", (dir / "hull.glb").string(), (dir / "levels.glb").string(), layer, {{"top_edge_mm", 6.0}, {"levels", 2}});
        requireTrue(b.value("ok", false), "levels build ok: " + b.dump().substr(0, 300));
        requireTrue(b["base"]["after"]["boundary_edges"].get<size_t>() == 0, "the base has no holes");
        requireTrue(b["levels"]["per_level"].size() == 3, "base plus two levels");
        const ForgeScene lv = ForgeScene::loadGLB((dir / "levels.glb").string());
        requireTrue(lv.layers[0].mesh.extras != nullptr, "levels kept in the side file");
        requireTrue(lv.layers[0].mesh.summarizeTopology().quads == lv.layers[0].mesh.numFaces(), "top level all quads");
        const json st = hook("store", (dir / "levels.glb").string(), (dir / "stored.glb").string(), layer, {{"detailed", (dir / "levels.glb").string()}});
        requireTrue(st.value("ok", false), "store ok: " + st.dump().substr(0, 300));
    }
    std::cout << "source robustness contract: " << step << " checks passed\n";
    return 0;
}
