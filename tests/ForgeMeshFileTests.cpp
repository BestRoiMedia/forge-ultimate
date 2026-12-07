// Contract for P0 (ZBrush plan): the Forge mesh side file and the uncapped voxel grid.
#include "forge/Portable.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/ForgeMeshFile.hpp"
#include "forge/blender/RemeshSubdivBevel.hpp"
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

std::vector<uint8_t> readBytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// A 1 x 2 x 1 quad box with `n` divisions per metre (all quads).
ForgeMesh makeQuadBox(double sx, double sy, double sz, int n) {
    ForgeMesh m;
    m.name = "box";
    auto face = [&](Vec3 o, Vec3 u, Vec3 v, int nu, int nv) {
        const uint32_t base = uint32_t(m.numPoints());
        for (int j = 0; j <= nv; ++j)
            for (int i = 0; i <= nu; ++i) {
                const double a = double(i) / nu, b = double(j) / nv;
                m.appendPoint({o.x + u.x * a + v.x * b, o.y + u.y * a + v.y * b, o.z + u.z * a + v.z * b});
            }
        for (int j = 0; j < nv; ++j)
            for (int i = 0; i < nu; ++i) {
                const uint32_t p0 = base + uint32_t(j * (nu + 1) + i);
                m.appendFace({p0, p0 + 1, p0 + uint32_t(nu + 2), p0 + uint32_t(nu + 1)});
            }
    };
    const double x = sx / 2, z = sz / 2;
    const int nx = std::max(1, int(sx * n)), ny = std::max(1, int(sy * n)), nz = std::max(1, int(sz * n));
    face({-x, 0, z}, {sx, 0, 0}, {0, sy, 0}, nx, ny);    // front
    face({x, 0, -z}, {-sx, 0, 0}, {0, sy, 0}, nx, ny);   // back
    face({x, 0, z}, {0, 0, -sz}, {0, sy, 0}, nz, ny);    // right
    face({-x, 0, -z}, {0, 0, sz}, {0, sy, 0}, nz, ny);   // left
    face({-x, sy, z}, {sx, 0, 0}, {0, 0, -sz}, nx, nz);  // top
    face({-x, 0, -z}, {sx, 0, 0}, {0, 0, sz}, nx, nz);   // bottom
    m.buildTopology();
    return m;
}

} // namespace

int main(int argc, char** argv) {
    const fs::path work = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge-mesh-file-contract";
    fs::remove_all(work);
    fs::create_directories(work);

    // A real GLB to start from.
    const json spec = json::parse(R"({"nodes":[{"id":"a","pos":[0,0.2,0],"radius":0.08},{"id":"b","pos":[0,0.7,0],"radius":0.07}],
                                      "edges":[["a","b"]]})");
    const fs::path glb = work / "tube.glb";
    buildSkinMesh(spec, glb.string(), {.subdivideLevels = 1, .autoRig = false, .pictureDir = ""});
    requireTrue(fs::exists(glb), "skin-mesh wrote a GLB");

    // 1. Put rich data on the layer: quads, an edge crease, a float mask, a face string, a custom vec3.
    ForgeScene sc = ForgeScene::loadGLB(glb.string());
    requireTrue(!sc.layers.empty(), "scene has a layer");
    ForgeMesh& m = sc.layers[0].mesh;
    m = makeQuadBox(0.2, 0.6, 0.2, 30); // all quads; GLB alone would turn these into triangles
    m.name = sc.layers[0].name;
    const size_t quadsBefore = m.summarizeTopology().quads;
    requireTrue(quadsBefore > 0, "layer holds quads");
    auto& crease = m.ensureAttribute(AttrDomain::Edge, "crease", AttrType::Float);
    for (size_t e = 0; e < crease.fdata.size(); e += 7) crease.fdata[e] = 0.75;
    auto& mask = m.ensureAttribute(AttrDomain::Point, "sculpt_mask", AttrType::Float);
    for (size_t i = 0; i < mask.fdata.size(); ++i) mask.fdata[i] = double(i % 10) / 9.0;
    auto& part = m.ensureAttribute(AttrDomain::Face, "part", AttrType::String);
    for (size_t f = 0; f < part.sdata.size(); ++f) part.sdata[f] = f % 2 ? "plate" : "cloth";
    auto& disp = m.ensureAttribute(AttrDomain::Point, "multires_disp", AttrType::Vec3);
    for (size_t i = 0; i < disp.fdata.size(); ++i) disp.fdata[i] = 1e-4 * double(i % 13);
    m.positions[0].x += 1.0 / 3.0 * 1e-9; // below float precision: must survive exactly
    m.modified = true;
    const ForgeMesh expect = m;
    const fs::path rich = work / "rich.glb";
    sc.saveGLB(rich.string());
    requireTrue(fs::exists(work / "rich.forgemesh"), "saveGLB wrote rich.forgemesh beside rich.glb");

    // 2. A fresh load gets everything back exactly.
    {
        const ForgeScene back = ForgeScene::loadGLB(rich.string());
        const ForgeMesh& b = back.layers[0].mesh;
        requireTrue(b.faceOffsets == expect.faceOffsets && b.cornerVerts == expect.cornerVerts, "faces and corners identical");
        requireTrue(b.positions.size() == expect.positions.size() && b.positions[0].x == expect.positions[0].x,
                    "positions identical to double precision");
        const auto* c = b.findAttribute(AttrDomain::Edge, "crease");
        requireTrue(c && c->fdata == crease.fdata, "edge crease identical (remapped by edge endpoints)");
        const auto* mk = b.findAttribute(AttrDomain::Point, "sculpt_mask");
        requireTrue(mk && mk->fdata == mask.fdata, "float mask identical");
        const auto* pt = b.findAttribute(AttrDomain::Face, "part");
        requireTrue(pt && pt->sdata == part.sdata, "face strings identical");
        const auto* d = b.findAttribute(AttrDomain::Point, "multires_disp");
        requireTrue(d && d->fdata == disp.fdata, "multires displacement identical");
        requireTrue(b.skinJoints == expect.skinJoints, "skin joints identical");
        requireTrue(b.summarizeTopology().quads == quadsBefore, "quads come back as quads");
        requireTrue(!b.modified, "restored layer is not marked modified");
    }

    // 3. The GLB itself is unchanged by the side file.
    {
        forge::setEnv("FORGE_MESH_FILE", "0");
        const fs::path plain = work / "plain.glb";
        sc.saveGLB(plain.string());
        forge::unsetEnv("FORGE_MESH_FILE");
        requireTrue(readBytes(plain) == readBytes(rich), "GLB bytes identical with and without the side file");
        requireTrue(!fs::exists(work / "plain.forgemesh"), "FORGE_MESH_FILE=0 writes no side file");
    }

    // 4. The CLI's staged save (`OUT.staged.glb` then rename) lands the side file on OUT.
    {
        const fs::path out = work / "staged-out.glb";
        sc.saveGLB(out.string() + ".staged.glb");
        fs::rename(out.string() + ".staged.glb", out);
        requireTrue(fs::exists(work / "staged-out.forgemesh"), "staged save writes OUT.forgemesh");
        requireTrue(ForgeScene::loadGLB(out.string()).layers[0].mesh.summarizeTopology().quads == quadsBefore,
                    "staged output loads with its quads");
    }

    // 5. A GLB changed by something else ignores the stale side file.
    {
        fs::copy_file(glb, rich, fs::copy_options::overwrite_existing); // different triangles, same name
        const ForgeScene stale = ForgeScene::loadGLB(rich.string());
        requireTrue(stale.layers[0].mesh.findAttribute(AttrDomain::Point, "sculpt_mask") == nullptr,
                    "stale side file is not applied");
        const json rep = inspectForgeMeshSidecar(rich.string());
        requireTrue(rep["present"].get<bool>() && !rep["all_layers_match"].get<bool>(), "mesh-file reports the mismatch");
    }

    // 6. A plain triangle save removes an old side file of the same name.
    {
        const fs::path again = work / "again.glb";
        sc.saveGLB(again.string());
        requireTrue(fs::exists(work / "again.forgemesh"), "rich save made again.forgemesh");
        const ForgeScene tri = ForgeScene::loadGLB(glb.string()); // plain triangles from skin-mesh
        tri.saveGLB(again.string());
        requireTrue(!fs::exists(work / "again.forgemesh"), "triangle-only save removes the stale side file");
    }

    // 7. Voxel remesh grid is no longer capped: a 2 m column at 4 mm (old cap: 260 cells = 1.04 m) stays whole.
    {
        ForgeMesh col = makeQuadBox(0.12, 2.0, 0.12, 20);
        VoxelRemeshOptions o;
        o.voxelMm = 4.0;
        const json rep = voxelRemesh(col, o);
        double top = -1e9;
        for (const Vec3& p : col.positions) top = std::max(top, p.y);
        requireTrue(top > 1.98, "remeshed column reaches its full 2 m height (top " + std::to_string(top) + ")");
        requireTrue(rep["voxel_grid"]["voxel_mm_used"].get<double>() == 4.0 && !rep["voxel_grid"]["voxel_coarsened"].get<bool>(),
                    "voxel size used is the size asked for");
        requireTrue(rep["after"]["manifold"].get<bool>(), "remeshed column is manifold");
    }

    std::cout << "forge mesh file contract: " << step << " checks passed\n";
    return 0;
}
