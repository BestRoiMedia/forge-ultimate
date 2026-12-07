// Contract tests for ForgeVoxel: sparse 8x8x8 brick grid, Amanatides & Woo DDA raycast,
// SDF/Boolean brushes, Mikola Lysenko greedy quad meshing, native `.vox` RIFF round-trip
// (SIZE/XYZI/RGBA/MATL/nTRN/nGRP/nSHP/LAYR), and mesh <-> vox round-trip.
#include "forge/blender/ForgeVoxel.hpp"
#include "forge/ReferenceReview.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
using namespace forge::blender;
namespace fs = std::filesystem;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("ForgeVoxel test failed: " + msg);
}

void testSparseBrickGridAndDDA() {
    VoxelGrid g;
    require(g.empty() && g.count() == 0 && g.brickCount() == 0, "initial grid empty");

    // Signed negative & multi-brick coordinates
    g.set(-1, -1, -1, 7);
    g.set(0, 0, 0, 12);
    g.set(17, -9, 25, 42);
    require(g.count() == 3, "count == 3");
    require(g.brickCount() == 3, "3 distinct 8x8x8 bricks");
    require(g.get(-1, -1, -1) == 7 && g.get(0, 0, 0) == 12 && g.get(17, -9, 25) == 42, "get exact values");

    std::array<int32_t, 3> mn{}, mx{};
    require(g.bounds(mn, mx), "bounds valid");
    require(mn[0] == -1 && mn[1] == -9 && mn[2] == -1, "bounds min");
    require(mx[0] == 17 && mx[1] == 0 && mx[2] == 25, "bounds max");

    // DDA raycast hitting voxel (0,0,0) from (-5, 0.5, 0.5) along +X
    const VoxelHit h1 = g.raycast({-5.0, 0.5, 0.5}, {1.0, 0.0, 0.0});
    require(h1.hit && h1.x == 0 && h1.y == 0 && h1.z == 0 && h1.color == 12, "DDA hits (0,0,0)");
    require(h1.nx == -1 && h1.ny == 0 && h1.nz == 0, "DDA normal == -X");
    require(std::fabs(h1.t - 5.0) < 1e-4, "DDA distance == 5.0");

    // DDA raycast missing all voxels
    const VoxelHit hMiss = g.raycast({-5.0, 4.5, 4.5}, {1.0, 0.0, 0.0});
    require(!hMiss.hit, "DDA miss");

    // Erase reclaims empty bricks cleanly
    g.erase(-1, -1, -1);
    require(g.count() == 2 && g.brickCount() == 2, "brick reclaimed on erase");
}

void testSdfBrushesAndGreedyMeshing() {
    VoxelGrid g;
    voxelBrushBox(g, {0, 0, 0}, {16, 16, 16}, VoxelCsgOp::Union, 10);
    require(g.count() == 16u * 16u * 16u, "16^3 solid box");

    const VoxelPalette pal = VoxelPalette::defaultVoxPalette();
    VoxelMeshStats stGreedy{}, stRaw{};
    const ForgeMesh fmGreedy = voxelGridToForgeMesh(g, pal, {true, true, 0.05, true}, &stGreedy);
    const ForgeMesh fmRaw = voxelGridToForgeMesh(g, pal, {false, true, 0.05, true}, &stRaw);
    const TopologySummary topoRaw = fmRaw.summarizeTopology();

    // A 16x16x16 uniform solid cube has 6 * 256 = 1536 raw visible faces, collapsing to EXACTLY 6 greedy quads!
    require(stRaw.rawVisibleFaces == 1536, "16^3 raw visible faces == 1536");
    require(stGreedy.mergedQuads == 6, "16^3 greedy collapses to 6 quads");
    require(stGreedy.quadCompressionRatio > 200.0, "greedy compression > 200x");
    require(topoRaw.manifold && topoRaw.watertight && topoRaw.nonManifoldEdges == 0 && topoRaw.boundaryEdges == 0,
            "culled voxel mesh is manifold & watertight");
    require(fmGreedy.numFaces() == 6, "greedy ForgeMesh has 6 quads");

    // Boolean subtract sphere & hollow & mirror
    const size_t beforeSub = g.count();
    voxelBrushSphere(g, {8.0, 8.0, 8.0}, 5.5, VoxelCsgOp::Subtract, 0);
    require(g.count() < beforeSub, "sphere subtract carved cavity");
    require(g.get(8, 8, 8) == 0, "cavity center empty");

    VoxelGrid g2;
    voxelBrushBox(g2, {0, 0, 0}, {8, 8, 8}, VoxelCsgOp::Union, 5);
    const size_t hollowed = voxelHollow(g2, 1);
    require(hollowed == 6u * 6u * 6u, "hollow removes inner 6^3 core");
    require(g2.count() == 8u * 8u * 8u - 6u * 6u * 6u, "hollow shell count exact");

    VoxelGrid g3;
    voxelBrushBox(g3, {1, 0, 0}, {3, 2, 2}, VoxelCsgOp::Union, 9);
    voxelMirror(g3, 0, 0);
    require(g3.get(-2, 0, 0) == 9 && g3.get(-1, 1, 1) == 9, "mirror across X=0");
}

void testVoxRoundTripWithSceneGraphAndMaterials(const fs::path& workDir) {
    // 1. Rotation byte codec identity + 90-deg Z rotation round-trip
    const std::array<std::array<int32_t, 3>, 3> rotZ90{{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}};
    const uint8_t rByte = encodeVoxRotation(rotZ90);
    const auto decoded = decodeVoxRotation(rByte);
    require(decoded == rotZ90, "rotation byte codec exact");

    // 2. Multi-model scene with custom RGBA palette + Diffuse, Metal, Glass, Emit MATL + nTRN/nGRP/nSHP + LAYR
    VoxelScene src;
    src.palette = VoxelPalette::defaultVoxPalette();
    src.palette.hasCustomPalette = true;
    src.palette.rgba[1] = {180, 170, 160, 255};
    src.palette.materials[1] = {VoxelMatType::Diffuse, 0.0f, 0.72f, 0.0f, 0.5f, 1.5f, 0.0f, 0.0f, 0.0f};
    src.palette.rgba[2] = {245, 198, 72, 255};
    src.palette.materials[2] = {VoxelMatType::Metal, 0.95f, 0.18f, 0.95f, 0.5f, 1.5f, 0.0f, 0.0f, 0.0f};
    src.palette.rgba[3] = {90, 220, 245, 255};
    src.palette.materials[3] = {VoxelMatType::Glass, 0.92f, 0.04f, 0.0f, 0.5f, 1.45f, 0.92f, 0.0f, 0.0f};
    src.palette.rgba[4] = {255, 170, 50, 255};
    src.palette.materials[4] = {VoxelMatType::Emit, 0.90f, 0.30f, 0.0f, 0.5f, 1.5f, 0.0f, 0.90f, 2.2f};

    VoxelModel m0;
    m0.size = {6, 6, 4};
    voxelBrushBox(m0.grid, {0, 0, 0}, {6, 6, 2}, VoxelCsgOp::Union, 1);
    voxelBrushBox(m0.grid, {1, 1, 2}, {5, 5, 3}, VoxelCsgOp::Union, 2);
    voxelBrushBox(m0.grid, {2, 2, 3}, {4, 4, 4}, VoxelCsgOp::Union, 4);
    src.models.push_back(std::move(m0));

    VoxelModel m1;
    m1.size = {4, 4, 4};
    voxelBrushBox(m1.grid, {0, 0, 0}, {4, 4, 4}, VoxelCsgOp::Union, 3);
    src.models.push_back(std::move(m1));

    src.layers.push_back({0, "visible_layer", false});
    src.layers.push_back({1, "hidden_layer", true});

    VoxelInstance i0;
    i0.modelId = 0;
    i0.translation = {0, 0, 2};
    i0.layerId = 0;
    i0.name = "pedestal";
    src.instances.push_back(i0);

    VoxelInstance i1;
    i1.modelId = 1;
    i1.translation = {10, 0, 2};
    i1.rotation = rotZ90;
    i1.layerId = 0;
    i1.name = "crystal";
    src.instances.push_back(i1);

    VoxelInstance iHidden;
    iHidden.modelId = 1;
    iHidden.translation = {30, 0, 2};
    iHidden.layerId = 1; // hidden via LAYR!
    iHidden.name = "hidden_crystal";
    src.instances.push_back(iHidden);

    const fs::path voxPath = workDir / "scene_roundtrip.vox";
    saveVoxFile(src, voxPath.string());
    const VoxelScene loaded = loadVoxFile(voxPath.string());

    require(loaded.models.size() == 2, "2 models loaded");
    require(loaded.instances.size() == 3, "3 instances loaded");
    require(loaded.layers.size() == 2 && loaded.layers[1].hidden, "LAYR visibility preserved");
    require(loaded.palette.rgba[2] == std::array<uint8_t, 4>{245, 198, 72, 255}, "RGBA custom palette exact");
    require(loaded.palette.materials[2].type == VoxelMatType::Metal, "Metal MATL preserved");
    require(loaded.palette.materials[3].type == VoxelMatType::Glass && std::fabs(loaded.palette.materials[3].ior - 1.45f) < 1e-2f,
            "Glass MATL + IOR preserved");
    require(loaded.palette.materials[4].type == VoxelMatType::Emit && std::fabs(loaded.palette.materials[4].flux - 2.2f) < 1e-2f,
            "Emit MATL + flux preserved");
    require(loaded.instances[1].rotation == rotZ90, "nTRN rotation preserved");
    require(loaded.bakeWorldGrid().count() == src.bakeWorldGrid().count(), "baked world voxel count exact (hidden layer excluded)");

    // 3. Multi-material GLB export + reload via ReviewScene + mesh->vox round-trip!
    const fs::path glbPath = workDir / "scene_roundtrip.glb";
    const VoxelMeshStats mStats = voxelSceneToGLB(loaded, glbPath.string(), {true, true, 0.05, true});
    require(mStats.materials == 4, "4 PBR materials exported to GLB");
    require(mStats.triangles > 0 && mStats.quadCompressionRatio > 2.0, "GLB greedy meshed");

    const forge::ReviewScene rev = forge::loadReviewScene(glbPath.string(), true);
    require(rev.triangles.size() / 3 == mStats.triangles, "ReviewScene triangle count matches GLB");
    require(rev.materials.size() == 4, "ReviewScene loaded all 4 PBR materials");

    // 4. Mesh -> .vox voxelizer round-trip
    const fs::path revoxPath = workDir / "revoxelized.vox";
    const nlohmann::json vrep = voxelizeGLBToVox(glbPath.string(), revoxPath.string(), {32, true});
    require(vrep.value("ok", false) && vrep.value("total_voxels", size_t(0)) > 200, "voxelizeGLBToVox succeeded");
    const VoxelScene revoxed = loadVoxFile(revoxPath.string());
    require(revoxed.totalVoxels() == vrep.value("total_voxels", size_t(0)), "revoxelized .vox reloads losslessly");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path workDir = argc > 1 ? fs::path(argv[1]) : (fs::temp_directory_path() / "forge_voxel_contract");
        fs::create_directories(workDir);
        testSparseBrickGridAndDDA();
        testSdfBrushesAndGreedyMeshing();
        testVoxRoundTripWithSceneGraphAndMaterials(workDir);
        std::cout << "forge_voxel_contract: PASS (sparse bricks, DDA, SDF/CSG, greedy meshing, .vox RIFF + scene graph + MATL, GLB <-> .vox)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
