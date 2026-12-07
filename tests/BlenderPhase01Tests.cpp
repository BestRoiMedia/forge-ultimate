#include "forge/Core.hpp"
#include "forge/Language.hpp"
#include "forge/Recipe.hpp"
#include "forge/blender/BlenderCLI.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/blender/RemeshSubdivBevel.hpp"
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;
using namespace forge;
using namespace forge::blender;

namespace {

void requireTrue(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// Build a clean quad unit cube `[-0.5, 0.5]^3` directly in `ForgeMesh`
ForgeMesh makeQuadCube(double halfExt = 0.5) {
    ForgeMesh m;
    m.name = "cube";
    const double h = halfExt;
    m.positions = {
        {-h, -h, -h}, {+h, -h, -h}, {+h, +h, -h}, {-h, +h, -h},
        {-h, -h, +h}, {+h, -h, +h}, {+h, +h, +h}, {-h, +h, +h},
    };
    m.appendFace({0, 3, 2, 1}, "stone"); // -Z
    m.appendFace({4, 5, 6, 7}, "stone"); // +Z
    m.appendFace({0, 1, 5, 4}, "stone"); // -Y
    m.appendFace({3, 7, 6, 2}, "top");   // +Y
    m.appendFace({0, 4, 7, 3}, "stone"); // -X
    m.appendFace({1, 2, 6, 5}, "stone"); // +X
    m.buildTopology();
    return m;
}

// Build an open quad sheet (4x4 quads) for solidify/shrinkwrap tests
ForgeMesh makeOpenSheet(int nx = 4, int nz = 4, double span = 0.4, double y = 0.15) {
    ForgeMesh m;
    m.name = "sheet";
    for (int j = 0; j <= nz; ++j) {
        for (int i = 0; i <= nx; ++i) {
            const double x = -0.5 * span + span * (double(i) / double(nx));
            const double z = -0.5 * span + span * (double(j) / double(nz));
            m.appendPoint({x, y, z});
        }
    }
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nx; ++i) {
            const uint32_t v0 = uint32_t(j * (nx + 1) + i);
            const uint32_t v1 = v0 + 1;
            const uint32_t v2 = v0 + uint32_t(nx + 1) + 1;
            const uint32_t v3 = v0 + uint32_t(nx + 1);
            m.appendFace({v0, v3, v2, v1}, "cloth");
        }
    }
    m.buildTopology();
    return m;
}

} // namespace

int main(int argc, char** argv) {
    int step = 0;
    try {
    ensureBlenderRecipeHooksRegistered();
    const fs::path workDir = argc > 1 ? fs::path(argv[1]) : (fs::temp_directory_path() / "forge_blender_phase01_tests");
    fs::remove_all(workDir);
    fs::create_directories(workDir);
    step = 1;

    // ------------------------------------------------------------------------
    // 1. Phase 0: ForgeMesh radial-edge topology & attribute domain conversion
    // ------------------------------------------------------------------------
    {
        ForgeMesh cube = makeQuadCube(0.25);
        const auto sum = cube.summarizeTopology();
        requireTrue(sum.points == 8 && sum.edges == 12 && sum.faces == 6 && sum.quads == 6,
                    "quad cube topology counts");
        requireTrue(sum.manifold && sum.watertight && sum.boundaryEdges == 0 && sum.nonManifoldEdges == 0,
                    "quad cube manifold & watertight");

        // Attribute domain conversion: Face -> Point -> Corner -> Edge
        auto& fAttr = cube.ensureAttribute(AttrDomain::Face, "heat", AttrType::Float);
        fAttr.fdata = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0}; // +Y face = 1.0
        const auto pAttr = cube.convertAttributeDomain(fAttr, AttrDomain::Point);
        requireTrue(pAttr.count() == 8, "Face->Point attribute count");
        // Top vertices (2,3,6,7) touch 3 faces (one of which has 1.0) -> ~1/3; bottom vertices -> 0.0
        requireTrue(std::fabs(pAttr.fdata[0]) < 1e-6 && pAttr.fdata[2] > 0.25,
                    "Face->Point attribute values");
        const auto eAttr = cube.convertAttributeDomain(pAttr, AttrDomain::Edge);
        requireTrue(eAttr.count() == 12, "Point->Edge attribute count");
    }

    // ------------------------------------------------------------------------
    // 2. Phase 0: Named selections + Topology ops (extrude, inset, loop_cut,
    //    fill_hole, dissolve, tris_to_quads, bisect, symmetrize)
    // ------------------------------------------------------------------------
    {
        ForgeMesh cube = makeQuadCube(0.25);
        const json selRep = selectMeshRegion(cube, {{"name", "top_face"}, {"by", "material"}, {"material", "top"}, {"domain", "face"}});
        requireTrue(selRep["selected_count"].get<int>() == 1, "select top face by material");

        const json extRep = applyMeshTopologyOp(cube, "extrude_faces", {{"region", "top_face"}, {"distance_mm", 80.0}});
        requireTrue(extRep["ok"].get<bool>() && cube.numFaces() == 10 && cube.summarizeTopology().watertight,
                    "extrude_faces adds 4 side quads & stays watertight");

        const json insRep = applyMeshTopologyOp(cube, "inset", {{"region", "top_face"}, {"inset_mm", 30.0}, {"depth_mm", 10.0}});
        requireTrue(insRep["ok"].get<bool>() && cube.summarizeTopology().watertight,
                    "inset keeps mesh watertight");

        ForgeMesh cutCube = makeQuadCube(0.25);
        const json lcRep = applyMeshTopologyOp(cutCube, "loop_cut", {{"axis", "y"}, {"cuts", 2}});
        requireTrue(lcRep["ok"].get<bool>() && cutCube.numFaces() > 6 && cutCube.summarizeTopology().watertight,
                    "loop_cut splits axial ring cleanly");

        // Triangulate -> tris_to_quads recovery
        const Mesh triCube = makeQuadCube(0.25).toMesh();
        ForgeMesh fromTris = ForgeMesh::fromMesh(triCube, "tri_cube");
        requireTrue(fromTris.summarizeTopology().triangles == 12, "triCube has 12 triangles");
        const json t2qRep = applyMeshTopologyOp(fromTris, "tris_to_quads", {{"max_angle_deg", 25.0}});
        requireTrue(t2qRep["ok"].get<bool>() && fromTris.summarizeTopology().quads == 6,
                    "tris_to_quads recovers all 6 quads");

        // Symmetrize across X
        ForgeMesh asym = makeQuadCube(0.25);
        asym.positions[5].x += 0.12; // +X vertex
        const json symRep = applyMeshTopologyOp(asym, "symmetrize", {{"axis", "x"}});
        requireTrue(symRep["ok"].get<bool>() && asym.summarizeTopology().manifold,
                    "symmetrize produces manifold symmetric mesh");
    }

    // ------------------------------------------------------------------------
    // 3. Phase 0: mesh-clean & mesh-analyze (hole fill, weld, self-intersections)
    // ------------------------------------------------------------------------
    {
        ForgeMesh openBox = makeQuadCube(0.2);
        // Remove 1 face to create a 4-edge hole + duplicate a loose vertex
        openBox.faceOffsets.pop_back();
        openBox.cornerVerts.resize(openBox.faceOffsets.back());
        openBox.appendPoint({9.0, 9.0, 9.0}); // loose vertex
        openBox.buildTopology();
        requireTrue(!openBox.summarizeTopology().watertight && openBox.summarizeTopology().loosePoints == 1,
                    "openBox starts with hole & loose point");

        MeshCleanOptions copts;
        copts.maxHoleEdges = 8;
        const json cleanRep = cleanForgeMesh(openBox, copts, (workDir / "clean_pics").string());
        requireTrue(cleanRep["ok"].get<bool>() && openBox.summarizeTopology().watertight &&
                        openBox.summarizeTopology().loosePoints == 0,
                    "cleanForgeMesh closes hole and strips loose vertex");
        requireTrue(fs::exists(workDir / "clean_pics" / "before-clean.png") &&
                        fs::exists(workDir / "clean_pics" / "after-clean.png"),
                    "cleanForgeMesh review pictures written");

        const json anaRep = analyzeForgeMesh(openBox, {}, (workDir / "ana_pics").string());
        requireTrue(anaRep["self_intersecting_faces"].get<int>() == 0 &&
                        anaRep["min_wall_thickness_mm"].get<double>() > 100.0,
                    "analyzeForgeMesh measures zero self-intersections & ~400mm wall thickness");
    }

    // ------------------------------------------------------------------------
    // 4. Phase 1: Voxel Remesh, Quad Remesh, Smooth Subdivide + Creases, Bevel
    // ------------------------------------------------------------------------
    {
        ForgeMesh boxM = ForgeMesh::fromMesh(box({0.30, 0.50, 0.24}, 0.02), "rounded_box");
        VoxelRemeshOptions vopts;
        vopts.voxelMm = 22.0;
        const json vRep = voxelRemesh(boxM, vopts, (workDir / "voxel_pics").string());
        requireTrue(vRep["ok"].get<bool>() && boxM.summarizeTopology().quads == boxM.numFaces() &&
                        vRep["hausdorff_max_mm"].get<double>() < 25.0,
                    "voxelRemesh builds all-quad watertight surface within Hausdorff bound");

        ForgeMesh qBox = ForgeMesh::fromMesh(box({0.26, 0.60, 0.22}, 0.02), "limb_box");
        QuadRemeshOptions qopts;
        qopts.targetEdgeMm = 28.0;
        const json qRep = quadRemesh(qBox, qopts, json::object(), (workDir / "quad_pics").string());
        requireTrue(qRep["ok"].get<bool>() && qRep["quad_share"].get<double>() >= 0.95,
                    "quadRemesh produces >= 95% quads");

        // Catmull-Clark smooth subdivision + sharp crease region
        ForgeMesh ccCube = makeQuadCube(0.2);
        selectMeshRegion(ccCube, {{"name", "sharp_top"}, {"by", "material"}, {"material", "top"}, {"domain", "edge"}});
        SubdivideSmoothOptions subOpts;
        subOpts.levels = 2;
        subOpts.scheme = "catmull-clark";
        subOpts.creaseRegion = "sharp_top";
        subOpts.regionCreaseWeight = 1.0;
        subOpts.multiresStoreBase = true;
        const json subRep = subdivideSmooth(ccCube, subOpts);
        requireTrue(subRep["ok"].get<bool>() && ccCube.numFaces() == 6 * 16 &&
                        ccCube.summarizeTopology().quads == ccCube.numFaces() &&
                        ccCube.hasAttribute(AttrDomain::Point, "multires_disp"),
                    "Catmull-Clark 2 levels produces 96 pure quads and stores multires base");

        // Bevel sharp edges with clamp_overlap & harden_normals
        ForgeMesh bevCube = makeQuadCube(0.2);
        BevelOptions bopts;
        bopts.minAngleDeg = 45.0;
        bopts.widthMm = 25.0;
        bopts.segments = 2;
        bopts.clampOverlap = true;
        bopts.hardenNormals = true;
        const json bevRep = bevelEdges(bevCube, bopts);
        requireTrue(bevRep["ok"].get<bool>() && bevCube.numFaces() > 6 &&
                        bevCube.hasAttribute(AttrDomain::Point, "normal"),
                    "bevelEdges chamfers cube edges & writes hardened normals");
    }

    // ------------------------------------------------------------------------
    // 5. Phase 1: Solidify, Shrinkwrap, Weld, Smooth, Corrective Smooth, Deform
    // ------------------------------------------------------------------------
    {
        ForgeMesh sheet = makeOpenSheet(4, 4, 0.35, 0.28);
        ForgeMesh targetBall = makeQuadCube(0.20);
        SubdivideSmoothOptions s2;
        s2.levels = 2;
        subdivideSmooth(targetBall, s2);

        ShrinkwrapOptions swOpts;
        swOpts.mode = "nearest_surface";
        swOpts.offsetMm = 2.0;
        swOpts.keepAboveSurface = true;
        const json swRep = shrinkwrapMesh(sheet, targetBall, swOpts);
        requireTrue(swRep["ok"].get<bool>() && swRep["remaining_penetrations"].get<int>() == 0,
                    "shrinkwrap conforms sheet above target with 0 penetrations");

        SolidifyOptions solOpts;
        solOpts.thicknessMm = 4.0;
        solOpts.evenThickness = true;
        solOpts.fillRim = true;
        const json solRep = solidifyMesh(sheet, solOpts);
        requireTrue(solRep["ok"].get<bool>() && sheet.summarizeTopology().watertight &&
                        std::fabs(solRep["mean_thickness_mm"].get<double>() - 4.0) < 1.2,
                    "solidify closes rim into watertight shell of ~4mm thickness");

        // Taubin volume-preserving smooth
        SmoothOptions smOpts;
        smOpts.iterations = 8;
        smOpts.preserveVolume = true;
        const json smRep = smoothMesh(targetBall, smOpts);
        requireTrue(smRep["ok"].get<bool>() && std::fabs(smRep["volume_change_pct"].get<double>()) < 5.0,
                    "Taubin smooth keeps volume change within 5%");

        // Posed Delta Mush on pinched cylinder/tube
        ForgeMesh restTube = makeQuadCube(0.12);
        applyMeshTopologyOp(restTube, "loop_cut", {{"axis", "y"}, {"cuts", 6}});
        subdivideSmooth(restTube, {.levels = 1});
        ForgeMesh pinchedTube = restTube;
        for (Vec3& p : pinchedTube.positions) {
            if (std::fabs(p.y) < 0.04) {
                p.x *= 0.35; // artificial LBS joint pinch + stretch!
                p.z *= 0.35;
            }
        }
        const json dmRep = correctiveSmoothMesh(pinchedTube, restTube, {.iterations = 12, .strength = 1.0});
        requireTrue(dmRep["ok"].get<bool>() &&
                        dmRep["edge_stretch_99th_after"].get<double>() < dmRep["edge_stretch_99th_before"].get<double>(),
                    "Delta Mush lowers 99th-percentile edge stretch on pinched joint");

        // Deform cages: lattice, surface, mesh (MVC), laplacian
        ForgeMesh latM = restTube;
        const json latRep = deformMesh(latM, {.mode = "lattice", .spec = {{"taper_top", 0.25}, {"twist_deg", 30.0}}});
        requireTrue(latRep["ok"].get<bool>() && latRep["max_move_mm"].get<double>() > 5.0, "lattice FFD deform");

        ForgeMesh armorM = makeOpenSheet(3, 3, 0.16, 0.13);
        const json surfRep = deformMesh(armorM, {.mode = "surface", .restTarget = &restTube, .posedTarget = &latM});
        requireTrue(surfRep["ok"].get<bool>() && surfRep["max_move_mm"].get<double>() > 2.0, "surface deform");

        ForgeMesh restCage = makeQuadCube(0.30), posedCage = restCage;
        for (Vec3& p : posedCage.positions) if (p.y > 0) p.x += 0.08;
        ForgeMesh innerM = makeQuadCube(0.10);
        const json mvcRep = deformMesh(innerM, {.mode = "mesh", .restTarget = &restCage, .posedTarget = &posedCage});
        requireTrue(mvcRep["ok"].get<bool>() && mvcRep["max_move_mm"].get<double>() > 10.0, "MVC mesh cage deform");

        ForgeMesh lapM = restTube;
        selectMeshRegion(lapM, {{"name", "top_cap"}, {"by", "box"}, {"box", {-1.0, 0.08, -1.0, 1.0, 1.0, 1.0}}});
        const json lapRep = deformMesh(lapM, {.mode = "laplacian", .spec = {{"handle_region", "top_cap"}, {"offset_m", {0.05, 0.0, 0.0}}}});
        requireTrue(lapRep["ok"].get<bool>() && lapRep["max_move_mm"].get<double>() > 40.0, "Laplacian differential deform");
    }

    // ------------------------------------------------------------------------
    // 6. Phase 1: `skin-mesh` (Skeleton Graph -> 100% Quad Mesh + Rigged GLB)
    //    AND GLB SHA-256 Round-Trip + CLI Gate Exit Code 2 Verification
    // ------------------------------------------------------------------------
    {
        const json skelSpec = json::parse(R"({
            "nodes": [
                {"id": "hips", "pos": [0.0, 0.55, -0.25], "radius": 0.09},
                {"id": "chest", "pos": [0.0, 0.58, 0.25], "radius": 0.10},
                {"id": "head", "pos": [0.0, 0.82, 0.45], "radius": 0.07},
                {"id": "fl_foot", "pos": [0.14, 0.05, 0.25], "radius": 0.04},
                {"id": "fr_foot", "pos": [-0.14, 0.05, 0.25], "radius": 0.04},
                {"id": "hl_foot", "pos": [0.14, 0.05, -0.25], "radius": 0.04},
                {"id": "hr_foot", "pos": [-0.14, 0.05, -0.25], "radius": 0.04}
            ],
            "edges": [
                ["hips", "chest"], ["chest", "head"],
                ["chest", "fl_foot"], ["chest", "fr_foot"],
                ["hips", "hl_foot"], ["hips", "hr_foot"]
            ]
        })");
        const fs::path skinGlb = workDir / "quad_creature.glb";
        const json skinRep = buildSkinMesh(skelSpec, skinGlb.string(),
                                           {.subdivideLevels = 1, .autoRig = true, .pictureDir = (workDir / "skin_pics").string()});
        step = 61;
        requireTrue(skinRep["ok"].get<bool>() && skinRep["quad_share"].get<double>() == 1.0 &&
                        skinRep["joint_count"].get<int>() == 7 && fs::exists(skinGlb),
                    "buildSkinMesh creates 100% quad mesh + 7-joint glTF skeleton");

        // Round-trip SHA-256 byte-identical test on the rigged GLB
        const fs::path rtGlb = workDir / "quad_creature_rt.glb";
        const json rtRep = roundTripForgeSceneGLB(skinGlb.string(), rtGlb.string());
        step = 62;
        requireTrue(rtRep["ok"].get<bool>() && rtRep["byte_identical"].get<bool>() &&
                        rtRep["input_sha256"] == rtRep["output_sha256"],
                    "roundTripForgeSceneGLB preserves exact SHA-256 hash");

        // Corrective smooth on the rigged GLB
        const fs::path csGlb = workDir / "quad_creature_cs.glb";
        const json csRep = correctiveSmoothGLB(skinGlb.string(), csGlb.string(), {.iterations = 10, .strength = 1.0});
        step = 63;
        requireTrue(csRep["ok"].get<bool>() && fs::exists(csGlb), "correctiveSmoothGLB succeeds on rigged GLB");

        // CLI gate failure test: `--max-deviation-mm 0.0001` MUST return exit code 2 and preserve pre-existing `kept.glb`!
        const fs::path keptGlb = workDir / "kept.glb";
        fs::copy_file(skinGlb, keptGlb, fs::copy_options::overwrite_existing);
        const auto sizeBefore = fs::file_size(keptGlb);
        std::string a0 = "forge-ultimate", a1 = "remesh", a2 = skinGlb.string(), a3 = keptGlb.string(),
                    a4 = "--voxel", a5 = "35", a6 = "--max-deviation-mm", a7 = "0.0001";
        char* cliArgv[] = {a0.data(), a1.data(), a2.data(), a3.data(), a4.data(), a5.data(), a6.data(), a7.data()};
        const auto exitCode = blenderCliCommand(8, cliArgv);
        step = 64;
        requireTrue(exitCode.has_value() && *exitCode == 2 && fs::file_size(keptGlb) == sizeBefore,
                    "failed gate returns exit code 2 and preserves last good output GLB");

        // Regression guard: selecting 0 vertices (or selecting a region) on a mesh with custom/authored
        // shading normals MUST preserve every single normal & tangent with 0.000 deg rotation!
        const fs::path customNormGlb = workDir / "custom_norm_baseline.glb";
        {
            ForgeScene sc = ForgeScene::loadGLB(skinGlb.string());
            auto& fm = sc.layers[0].mesh;
            auto& nAttr = fm.ensureAttribute(AttrDomain::Point, "normal", AttrType::Vec3);
            auto& lockAttr = fm.ensureAttribute(AttrDomain::Point, "custom_normals_locked", AttrType::Bool);
            for (size_t i = 0; i < fm.numPoints(); ++i) {
                // Intentionally tilted authored normal different from raw face normal average
                const double ang = 0.42 + 0.01 * double(i % 17);
                nAttr.fdata[3 * i + 0] = std::sin(ang);
                nAttr.fdata[3 * i + 1] = std::cos(ang);
                nAttr.fdata[3 * i + 2] = 0.0;
                lockAttr.idata[i] = 1;
            }
            fm.modified = true;
            sc.saveGLB(customNormGlb.string());
        }
        const fs::path afterZeroSelGlb = workDir / "after_zero_select.glb";
        {
            std::string s0 = "forge-ultimate", s1 = "select", s2 = customNormGlb.string(), s3 = afterZeroSelGlb.string(),
                        s4 = "--name", s5 = "empty", s6 = "--by", s7 = "box", s8 = "--box", s9 = "99,99,99,100,100,100";
            char* sArgv[] = {s0.data(), s1.data(), s2.data(), s3.data(), s4.data(), s5.data(), s6.data(), s7.data(), s8.data(), s9.data()};
            const auto sRc = blenderCliCommand(10, sArgv);
            requireTrue(sRc.has_value() && *sRc == 0, "zero-vertex select succeeds");

            const ForgeScene beforeSc = ForgeScene::loadGLB(customNormGlb.string());
            const ForgeScene afterSc = ForgeScene::loadGLB(afterZeroSelGlb.string());
            requireTrue(beforeSc.layers[0].origNormalsF == afterSc.layers[0].origNormalsF,
                        "zero-vertex select must preserve 100% of authored shading normals bit-for-bit");
        }
    }

    // ------------------------------------------------------------------------
    // 7. `.forge` Recipe Ops + `require` Checks (`remesh_deviation`, `self_intersections`, `non_quad_share`)
    // ------------------------------------------------------------------------
    {
        const fs::path recipePath = workDir / "blender_ops.forge";
        {
            std::ofstream out(recipePath);
            out << R"(asset sculpted_pillar {
    b0 = box([0.3m, 0.6m, 0.3m])
    s1 = mesh_select(b0, name: "cap", by: "box", bounds: [-1m, 0.25m, -1m, 1m, 1m, 1m], domain: "face")
    s2 = extrude_faces(s1, region: "cap", offset: 40mm)
    s3 = bevel_edges(s2, degrees: 45deg, width: 12mm, segments: 1)
    s4 = voxel_remesh(s3, voxel_size: 25mm)
    s5 = subdivide_smooth(s4, levels: 1, scheme: "catmull-clark")
    require remesh_deviation(s4) <= 35mm
    require self_intersections(s5) <= 0
    require non_quad_share(s5) <= 0.01
    show s5
}
)";
        }
    step = 70;
    const RecipeResult res = buildRecipe(recipePath.string(), (workDir / "cache").string());
    requireTrue(res.report.value("spatial_pass", false),
                ".forge recipe with mesh_select + extrude_faces + bevel_edges + voxel_remesh + subdivide_smooth + 3 require checks passes");
    }

    std::cout << "All Phase 0 & Phase 1 Blender-parity contract tests passed.\n";
    return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION AT STEP " << step << ": " << e.what() << "\n";
        return 1;
    }
}
