// Contract for ZBrush plan P2: subdivision levels, detail projection, sculpt layers, bake from levels.
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/Multires.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

double bump(double x, double y, double z) { // six 8 mm bumps on the axes
    double h = 0.0;
    const double r = std::sqrt(x * x + y * y + z * z);
    const double d[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (const auto& a : d) {
        const double c = (x * a[0] + y * a[1] + z * a[2]) / r;
        h += 0.008 * std::exp(-(1.0 - c) * 40.0);
    }
    return h;
}

// UV sphere split at its UV seam like a GLB layer (seam column duplicated), with point UVs.
ForgeMesh makeSphere(double r, int rings, int segs, bool bumpy) {
    ForgeMesh m;
    m.name = "ball";
    auto& uv = m.ensureAttribute(AttrDomain::Point, "uv", AttrType::Vec2);
    (void)uv;
    std::vector<std::vector<uint32_t>> idx(size_t(rings) + 1);
    for (int i = 0; i <= rings; ++i)
        for (int j = 0; j <= segs; ++j) {
            const double th = M_PI * double(i) / rings, ph = 2 * M_PI * double(j) / segs;
            Vec3 p{std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph)};
            const double rr = r + (bumpy ? bump(p.x, p.y, p.z) : 0.0);
            const uint32_t v = m.appendPoint({p.x * rr, p.y * rr, p.z * rr});
            auto& u = *m.findAttribute(AttrDomain::Point, "uv");
            u.fdata.resize(2 * m.numPoints());
            u.fdata[2 * v] = 0.02 + 0.96 * double(j) / segs;
            u.fdata[2 * v + 1] = 0.02 + 0.96 * double(i) / rings;
            idx[size_t(i)].push_back(v);
        }
    for (int i = 0; i < rings; ++i)
        for (int j = 0; j < segs; ++j) {
            const uint32_t a = idx[size_t(i)][size_t(j)], b = idx[size_t(i)][size_t(j) + 1], c = idx[size_t(i) + 1][size_t(j) + 1],
                           d = idx[size_t(i) + 1][size_t(j)];
            if (i == 0) m.appendFace({a, c, d});
            else if (i == rings - 1) m.appendFace({a, b, d});
            else m.appendFace({a, b, c, d});
        }
    // poles: every pole copy sits at the same spot; keep one point per (pole, column) so UVs stay distinct
    m.buildTopology();
    return m;
}

double radius(Vec3 p) { return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z); }
} // namespace

int main(int argc, char** argv) {
    const fs::path work = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge-levels-contract";
    fs::remove_all(work);
    fs::create_directories(work);
    const ForgeMesh source = makeSphere(0.2, 128, 256, true);

    // 1. Levels: counts follow Catmull-Clark; the layer stays split at the UV seam.
    ForgeMesh m = makeSphere(0.2, 12, 24, false);
    json r = multiresAddLevels(m, 3);
    requireTrue(r["levels"] == 3 && r["current"] == 3, "three levels, at the top");
    const auto& pl = r["per_level"];
    requireTrue(pl[1]["faces"].get<size_t>() == 4 * pl[0]["faces"].get<size_t>() - 0 ||
                    pl[1]["faces"].get<size_t>() > 3 * pl[0]["faces"].get<size_t>(),
                "each level about four times the faces");
    requireTrue(m.findAttribute(AttrDomain::Point, "uv") != nullptr, "layer keeps point UVs");
    requireTrue(m.summarizeTopology().boundaryEdges > 0, "layer is split at the UV seam (GLB style)");

    // 2. ProjectAll: detail lands on every level.
    ProjectOptions po;
    po.allLevels = true;
    po.maxDistanceMm = 40;
    r = projectDetail(m, source, po);
    requireTrue(r["ok"].get<bool>(), "projection ok: " + r.dump());
    requireTrue(r["result"]["after_distance_mean_mm"].get<double>() < 0.3, "top level sits on the bumpy source");
    double maxR = 0, minR = 1;
    for (const Vec3& p : m.positions) maxR = std::max(maxR, radius(p)), minR = std::min(minR, radius(p));
    requireTrue(maxR - minR > 0.0065, "bumps captured (" + std::to_string((maxR - minR) * 1000) + " mm)");

    // 3. Sculpt the base (scale 1.25): the bumps ride along at their own height, as in ZBrush.
    multiresGoToLevel(m, 0);
    for (auto& p : m.positions) p = {p.x * 1.25, p.y * 1.25, p.z * 1.25};
    multiresGoToLevel(m, 3);
    std::vector<double> rs;
    for (const Vec3& p : m.positions) rs.push_back(radius(p));
    std::sort(rs.begin(), rs.end());
    const double median = rs[rs.size() / 2], top = rs.back();
    requireTrue(std::abs(median - 0.25) < 0.004, "broad form follows the base (median radius " + std::to_string(median) + ")");
    requireTrue(top - median > 0.0055 && top - median < 0.0105, "bump height kept, not scaled away or doubled (" + std::to_string((top - median) * 1000) + " mm)");

    // 4. Levels survive a GLB save and load (side file).
    {
        const json spec = json::parse(R"({"nodes":[{"id":"a","pos":[0,0.2,0],"radius":0.08},{"id":"b","pos":[0,0.7,0],"radius":0.07}],"edges":[["a","b"]]})");
        const fs::path seed = work / "seed.glb";
        buildSkinMesh(spec, seed.string(), {.subdivideLevels = 1, .autoRig = false, .pictureDir = ""});
        ForgeScene sc = ForgeScene::loadGLB(seed.string());
        sc.layers[0].mesh = m;
        sc.layers[0].mesh.name = sc.layers[0].name;
        sc.layers[0].mesh.modified = true;
        const fs::path out = work / "levels.glb";
        sc.saveGLB(out.string());
        ForgeScene back = ForgeScene::loadGLB(out.string());
        ForgeMesh& b = back.layers[0].mesh;
        const json info = multiresInfo(b);
        requireTrue(info["levels"] == 3 && info["layer_matches_stack"].get<bool>(), "levels come back from the side file: " + info.dump());
        multiresGoToLevel(b, 1);
        multiresGoToLevel(b, 3);
        double worst = 0.0;
        for (size_t i = 0; i < b.numPoints(); ++i) {
            const Vec3 a = b.positions[i], c = m.positions[i];
            worst = std::max(worst, std::sqrt((a.x - c.x) * (a.x - c.x) + (a.y - c.y) * (a.y - c.y) + (a.z - c.z) * (a.z - c.z)));
        }
        requireTrue(worst < 1e-6, "down and up again returns the same top level (" + std::to_string(worst) + " m)");
    }

    // 5. Sculpt layers: record, dial to 0 (exact undo), back to 1, bake.
    {
        const std::vector<Vec3> before = m.positions;
        sculptLayer(m, "begin", "lift");
        for (auto& p : m.positions)
            if (p.y > 0.1) p.y += 0.005;
        sculptLayer(m, "end", "lift");
        json L = sculptLayer(m, "list");
        requireTrue(L["layers"].size() == 1 && std::abs(L["layers"][0]["max_mm"].get<double>() - 5.0) < 1e-6, "layer records 5 mm");
        sculptLayer(m, "set", "lift", 0.0);
        double worst = 0.0;
        for (size_t i = 0; i < m.numPoints(); ++i) worst = std::max(worst, std::abs(m.positions[i].y - before[i].y));
        requireTrue(worst < 1e-12, "intensity 0 puts every point back");
        bool refused = false;
        try {
            multiresGoToLevel(m, 1);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        requireTrue(refused, "levels --go refuses while a sculpt layer exists");
        sculptLayer(m, "set", "lift", 1.0);
        sculptLayer(m, "bake", "lift");
        requireTrue(sculptLayer(m, "list")["layers"].empty() && m.findAttribute(AttrDomain::Point, "sculpt_layer:lift") == nullptr,
                    "bake keeps the shape and forgets the layer");
        double lifted = 0.0;
        for (size_t i = 0; i < m.numPoints(); ++i) lifted = std::max(lifted, m.positions[i].y - before[i].y);
        requireTrue(std::abs(lifted - 0.005) < 1e-9, "baked layer moved points 5 mm");
    }

    // 6. Bake from levels: maps exist, cover the UVs, and the displacement matches the bump height.
    {
        BakeLevelsOptions bo;
        bo.size = 512;
        bo.maps = {"normal", "displacement", "vector"};
        json b = bakeFromLevels(m, bo, (work / "maps").string());
        requireTrue(b["ok"].get<bool>(), "bake ok: " + b.dump());
        for (const char* f : {"normal.png", "displacement.png", "vector.png"}) requireTrue(fs::exists(work / "maps" / f), std::string(f) + " written");
        const double dmax = b["maps"]["displacement"]["max_abs_mm"].get<double>();
        requireTrue(dmax > 6.0 && dmax < 25.0, "displacement reaches the bumps (" + std::to_string(dmax) + " mm)");
        requireTrue(b["maps"]["normal"]["mean_tilt_deg"].get<double>() > 0.5, "normal map carries the detail");
        bo.format = "exr";
        bo.maps = {"displacement"};
        b = bakeFromLevels(m, bo, (work / "exr").string());
        std::ifstream in(work / "exr" / "displacement.exr", std::ios::binary);
        int32_t magic = 0;
        in.read(reinterpret_cast<char*>(&magic), 4);
        requireTrue(magic == 20000630, "EXR written with the OpenEXR magic number");
    }

    // 7. A topology change makes the levels inapplicable, and the tools say so instead of guessing.
    {
        ForgeMesh changed = m;
        changed.appendFace({0, 1, 2});
        std::string why;
        requireTrue(!multiresAbsorb(changed, &why) && why.find("topology") != std::string::npos, "topology change detected");
    }
    std::cout << "levels contract: " << step << " checks passed\n";
    return 0;
}
