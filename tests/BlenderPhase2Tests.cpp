#include "forge/Core.hpp"
#include "forge/Language.hpp"
#include "forge/Materials.hpp"
#include "forge/Recipe.hpp"
#include "forge/blender/BakeNormalsTransfer.hpp"
#include "forge/blender/BlenderCLI.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/blender/RemeshSubdivBevel.hpp"
#include "forge/blender/SculptGoals.hpp"
#include "forge/blender/UVUnwrapPack.hpp"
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

ForgeMesh makeSubdividedCube(double halfExt = 0.25, int levels = 3) {
    ForgeMesh m;
    m.name = "body";
    const double h = halfExt;
    m.positions = {
        {-h, -h, -h}, {+h, -h, -h}, {+h, +h, -h}, {-h, +h, -h},
        {-h, -h, +h}, {+h, -h, +h}, {+h, +h, +h}, {-h, +h, +h},
    };
    m.appendFace({0, 3, 2, 1}, "stone");
    m.appendFace({4, 5, 6, 7}, "stone");
    m.appendFace({0, 1, 5, 4}, "stone");
    m.appendFace({3, 7, 6, 2}, "top");
    m.appendFace({0, 4, 7, 3}, "stone");
    m.appendFace({1, 2, 6, 5}, "stone");
    m.buildTopology();
    SubdivideSmoothOptions sopts;
    sopts.levels = levels;
    sopts.scheme = "catmull-clark";
    sopts.multiresStoreBase = true;
    subdivideSmooth(m, sopts);
    return m;
}

ForgeMesh makeQuadCylinderStrip(int segs = 12, int rings = 4, double radius = 0.15, double height = 0.5) {
    ForgeMesh m;
    m.name = "strip";
    for (int r = 0; r <= rings; ++r) {
        const double y = height * (double(r) / double(rings));
        for (int s = 0; s < segs; ++s) {
            const double ang = 2.0 * 3.14159265358979323846 * double(s) / double(segs);
            m.appendPoint({radius * std::cos(ang), y, radius * std::sin(ang)});
        }
    }
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            const uint32_t a = uint32_t(r * segs + s);
            const uint32_t b = uint32_t(r * segs + (s + 1) % segs);
            const uint32_t c = uint32_t((r + 1) * segs + (s + 1) % segs);
            const uint32_t d = uint32_t((r + 1) * segs + s);
            m.appendFace({a, b, c, d}, r >= rings / 2 ? "head" : "cloth");
        }
    }
    m.buildTopology();
    return m;
}

void saveSingleLayerGLB(const ForgeMesh& fm, const fs::path& glbPath) {
    ForgeScene sc;
    sc.gltfJson = {{"asset", {{"version", "2.0"}}}};
    ForgeSceneLayer lay;
    lay.name = fm.name.empty() ? "body" : fm.name;
    lay.mesh = fm;
    lay.mesh.modified = true;
    sc.layers.push_back(std::move(lay));
    sc.saveGLB(glbPath.string());
}

} // namespace

int main(int argc, char** argv) {
    int step = 0;
    try {
        ensureBlenderRecipeHooksRegistered();
        const fs::path workDir = argc > 1 ? fs::path(argv[1]) : (fs::temp_directory_path() / "forge_blender_phase2_tests");
        fs::remove_all(workDir);
        fs::create_directories(workDir);

        // --------------------------------------------------------------------
        // 1. Card 1: All 10 Declarative Sculpt Goal Operators + Masking + Trim
        // --------------------------------------------------------------------
        step = 1;
        {
            ForgeMesh sphere = makeSubdividedCube(0.25, 3);
            double maxZ = -1e30;
            for (const auto& p : sphere.positions) maxZ = std::max(maxZ, p.z);
            selectMeshRegion(sphere, {{"name", "front_patch"}, {"by", "sphere"}, {"domain", "point"},
                                      {"center", {0.0, 0.0, maxZ}}, {"radius", 0.14}});

            for (const std::string& gop : {"raise", "lower", "inflate", "deflate", "flatten", "smooth"}) {
                ForgeMesh m = sphere;
                SculptGoalOptions opts;
                opts.op = gop;
                opts.region = "front_patch";
                opts.targetMm = 6.0;
                opts.falloffMm = 20.0;
                const json rep = applySculptGoal(m, opts);
                requireTrue(rep.value("ok", false), "sculpt goal ok for " + gop);
                requireTrue(rep.value("spill_outside_region_mm", 99.0) < 1e-4, "zero spill outside region for " + gop);
            }

            // Crease + Pinch along 3D curve
            {
                ForgeMesh m = sphere;
                SculptGoalOptions copts;
                copts.op = "crease";
                copts.along3D = {{-0.12, 0.0, maxZ}, {0.12, 0.0, maxZ}};
                copts.targetMm = 5.0;
                copts.falloffMm = 18.0;
                copts.refineEdges = true;
                copts.refineDetailMm = 8.0;
                const json crep = applySculptGoal(m, copts);
                requireTrue(crep.value("ok", false) && crep.value("achieved_max_mm", 0.0) > 1.0, "sculpt crease along 3D curve");

                copts.op = "pinch";
                copts.refineEdges = false;
                const json prep = applySculptGoal(m, copts);
                requireTrue(prep.value("ok", false), "sculpt pinch along 3D curve");
            }

            // Kelvinlet elastic `move` + `mask_from` attenuation
            {
                ForgeMesh mUnmasked = sphere;
                SculptGoalOptions mopts;
                mopts.op = "move";
                mopts.region = "front_patch";
                mopts.moveDeltaM = {0.0, 0.025, 0.0};
                mopts.falloffMm = 45.0;
                const json urep = applySculptGoal(mUnmasked, mopts);
                requireTrue(urep.value("ok", false) && urep.value("achieved_max_mm", 0.0) > 10.0, "Kelvinlet elastic move");

                ForgeMesh mMasked = sphere;
                SculptGoalOptions maskOpts;
                maskOpts.op = "mask_from";
                maskOpts.maskMode = "cavity";
                const json mkRep = applySculptGoal(mMasked, maskOpts);
                requireTrue(mkRep.value("ok", false) && mMasked.hasAttribute(AttrDomain::Point, "sculpt_mask"), "mask_from cavity");
            }

            // `boundary_bend` + `trim` on open sheet
            {
                ForgeMesh cyl = makeQuadCylinderStrip(12, 4, 0.15, 0.40);
                SculptGoalOptions bopts;
                bopts.op = "boundary_bend";
                bopts.bendDeg = 20.0;
                bopts.falloffMm = 80.0;
                const json brep = applySculptGoal(cyl, bopts);
                requireTrue(brep.value("ok", false) && brep.value("achieved_max_mm", 0.0) > 0.5, "sculpt boundary_bend");

                selectMeshRegion(cyl, {{"name", "cut_top"}, {"by", "box"}, {"domain", "face"},
                                       {"box", {-1.0, 0.28, -1.0, 1.0, 1.0, 1.0}}});
                SculptGoalOptions topts;
                topts.op = "trim";
                topts.region = "cut_top";
                const json trep = applySculptGoal(cyl, topts);
                requireTrue(trep.value("ok", false) && trep.value("faces_trimmed", 0) > 0, "sculpt trim");
            }
        }

        // --------------------------------------------------------------------
        // 2. Cards 2 & 3: Hidden-Camera Seams, LSCM / SLIM / Quad Unwrap & Multi-Density UDIM Pack
        // --------------------------------------------------------------------
        step = 2;
        {
            ForgeMesh sphereHidden = makeSubdividedCube(0.25, 2);
            UVSeamOptions hsOpts;
            hsOpts.preferHiddenSides = true;
            const json sRep = markUVSeams(sphereHidden, hsOpts);
            requireTrue(sRep.value("ok", false) && sRep.value("seam_edges", 0) > 0, "markUVSeams ok");
            requireTrue(sRep.value("visible_seam_share", 1.0) < 0.55, "hidden-camera seam bias keeps front seams low");

            ForgeMesh mLscm = sphereHidden;
            const json lscmRep = unwrapForgeMesh(mLscm, {.method = "lscm", .autoMarkSeamsIfClosed = false});
            requireTrue(lscmRep.value("ok", false) && lscmRep.value("flipped_uv_triangles", 99) == 0, "LSCM unwrap 0 flips");

            ForgeMesh mSlim = sphereHidden;
            const json slimRep = unwrapForgeMesh(mSlim, {.method = "slim", .slimIterations = 8, .autoMarkSeamsIfClosed = false});
            requireTrue(slimRep.value("ok", false) && slimRep.value("flipped_uv_triangles", 99) == 0, "SLIM unwrap 0 flips");
            requireTrue(slimRep.value("l2_stretch", 99.0) <= lscmRep.value("l2_stretch", 99.0) + 0.02,
                        "SLIM stretch <= LSCM stretch");

            // Quad strip follow_active_quads + multi-density + UDIM pack
            ForgeMesh cyl = makeQuadCylinderStrip(12, 4, 0.15, 0.45);
            // Cut one vertical seam on the back (-Z)
            auto& seam = cyl.ensureAttribute(AttrDomain::Edge, "uv_seam", AttrType::Bool);
            for (uint32_t e = 0; e < cyl.numEdges(); ++e) {
                const Vec3 p0 = cyl.positions[cyl.edges[e].v0], p1 = cyl.positions[cyl.edges[e].v1];
                if (std::fabs(p0.x - p1.x) < 1e-5 && std::fabs(p0.z - p1.z) < 1e-5 && p0.x > 0.14) seam.idata[e] = 1;
            }
            const json fqRep = unwrapForgeMesh(cyl, {.method = "follow_active_quads", .autoMarkSeamsIfClosed = false});
            requireTrue(fqRep.value("ok", false) && fqRep.value("flipped_uv_triangles", 99) == 0, "follow_active_quads unwrap");

            // Split materials into 2 UV islands and test multi-density + 2-tile UDIM packing
            ForgeMesh twoMat = makeQuadCylinderStrip(12, 4, 0.15, 0.45);
            markUVSeams(twoMat, {.sharpAngleDeg = 45.0});
            unwrapForgeMesh(twoMat, {.method = "slim", .slimIterations = 6, .autoMarkSeamsIfClosed = false});
            UVPackOptions popts;
            popts.resolution = 1024;
            popts.marginPx = 6;
            popts.udimTiles = 2;
            popts.densityWeights = {{"head", 2.0}, {"cloth", 0.75}};
            popts.pictureDir = (workDir / "uv_pics").string();
            const json pkRep = packUVIslands(twoMat, popts);
            requireTrue(pkRep.value("ok", false), "packUVIslands ok");
            const double headDens = pkRep["texel_density_by_part"].value("head", 0.0);
            const double clothDens = pkRep["texel_density_by_part"].value("cloth", 0.0);
            requireTrue(headDens > clothDens * 1.5, "per-part density multiplier gives head > 1.5x cloth density");
            requireTrue(fs::exists(workDir / "uv_pics" / "uv-pack-layout.png"), "UV layout PNG written");
        }

        // --------------------------------------------------------------------
        // 3. Card 4: Selected-to-Active Cage Baker (8 Maps, NO 60-deg Cap, <1% Misses, Gate Exit 2)
        // --------------------------------------------------------------------
        step = 3;
        {
            ForgeMesh lowSphere = makeSubdividedCube(0.25, 2);
            markUVSeams(lowSphere, {.preferHiddenSides = true});
            unwrapForgeMesh(lowSphere, {.method = "slim", .slimIterations = 6, .autoMarkSeamsIfClosed = false});
            const fs::path lowGlb = workDir / "bake_low.glb";
            saveSingleLayerGLB(lowSphere, lowGlb);

            // Build high-poly version with a steep narrow ridge (>65-deg wall slope relative to low-poly sphere!)
            ForgeMesh highSphere = makeSubdividedCube(0.25, 4);
            double highMaxZ = -1e30;
            for (const auto& p : highSphere.positions) highMaxZ = std::max(highMaxZ, p.z);
            SculptGoalOptions steepCrease;
            steepCrease.op = "crease";
            steepCrease.along3D = {{-0.12, 0.0, highMaxZ}, {0.12, 0.0, highMaxZ}};
            steepCrease.targetMm = 24.0; // 24 mm deep over 8 mm falloff -> >70 deg normal tilt!
            steepCrease.falloffMm = 8.0;
            steepCrease.refineEdges = true;
            steepCrease.refineDetailMm = 3.5;
            applySculptGoal(highSphere, steepCrease);
            const fs::path highGlb = workDir / "bake_high.glb";
            saveSingleLayerGLB(highSphere, highGlb);

            const fs::path bakedGlb = workDir / "baked_out.glb";
            const fs::path mapDir = workDir / "baked_maps";
            BakeSuiteOptions bopts;
            bopts.highGlb = highGlb.string();
            bopts.resolution = 256;
            bopts.marginPx = 8;
            bopts.aoSamples = 12;
            bopts.cageExtrudeMm = 25.0;
            bopts.maxRayDistMm = 60.0;
            bopts.maps = {"normal", "ao", "curvature", "thickness", "position", "height", "material_id", "color"};
            bopts.outDir = mapDir.string();
            const json bRep = bakeMapsSelectedToActive(lowGlb.string(), bakedGlb.string(), bopts);
            requireTrue(bRep.value("ok", false), "bakeMapsSelectedToActive ok");
            requireTrue(bRep.value("ray_misses_pct", 99.0) < 1.0, "bake ray misses < 1%");
            requireTrue(bRep.value("max_normal_tilt_deg", 0.0) > 60.0 && bRep.value("steep_texels_over_60_deg", 0) > 0,
                        "normal bake has NO 60-deg cap (steep >60 deg texels preserved)");
            for (const char* mname : {"normal", "ao", "curvature", "thickness", "position", "height", "material_id", "color"}) {
                requireTrue(fs::exists(mapDir / (std::string("bake-") + mname + ".png")), std::string("baked map PNG exists: ") + mname);
            }

            // CLI exit code 2 gate check when an impossible max-miss threshold is passed
            std::vector<std::string> args = {
                "forge-ultimate", "bake", lowGlb.string(), (workDir / "baked_gate.glb").string(),
                "--high", highGlb.string(), "--size", "128", "--max-miss-pct", "-1.0"
            };
            std::vector<char*> argvGate;
            for (auto& s : args) argvGate.push_back(s.data());
            const auto gateCode = blenderCliCommand(int(argvGate.size()), argvGate.data());
            requireTrue(gateCode.has_value() && *gateCode == 2, "bake returns exit code 2 on failed gate");
        }

        // --------------------------------------------------------------------
        // 4. Cards 5, 6 & 7: Weighted Split Normals, Cross-Mesh Data Transfer, Dirt Pass & Procedural Materials
        // --------------------------------------------------------------------
        step = 4;
        {
            // Beveled cube + weighted normals -> flat faces have near-zero normal error!
            ForgeMesh bCube = makeSubdividedCube(0.20, 0); // raw 6-face cube
            bevelEdges(bCube, {.minAngleDeg = 30.0, .widthMm = 15.0, .segments = 2});
            const json nRep = computeWeightedCustomNormals(bCube, {.mode = "area_angle", .sharpAngleDeg = 60.0});
            requireTrue(nRep.value("ok", false) && nRep.value("flat_face_normal_error_deg", 99.0) < 1.5,
                        "weighted split normals keep beveled cube flats crisp");

            // Dirt pass on beveled cube
            const json dRep = applyDirtPass(bCube, {.cavityStrength = 0.5, .edgeWear = 0.3, .aoSamples = 8});
            requireTrue(dRep.value("ok", false) && bCube.hasAttribute(AttrDomain::Point, "color"), "applyDirtPass writes cavity/wear colors");

            // Cross-mesh data transfer (skin weights + color + UV + regions)
            ForgeMesh srcRigged = makeSubdividedCube(0.22, 2);
            srcRigged.skinJoints.assign(srcRigged.numPoints(), {1, 2, 0, 0});
            srcRigged.skinWeights.assign(srcRigged.numPoints(), {0.75f, 0.25f, 0.0f, 0.0f});
            applyDirtPass(srcRigged, {.cavityStrength = 0.4, .edgeWear = 0.2, .aoSamples = 6});
            selectMeshRegion(srcRigged, {{"name", "cap_zone"}, {"by", "box"}, {"domain", "point"},
                                         {"box", {-1.0, 0.05, -1.0, 1.0, 1.0, 1.0}}});
            markUVSeams(srcRigged, {});
            unwrapForgeMesh(srcRigged, {.method = "slim", .slimIterations = 4, .autoMarkSeamsIfClosed = false});
            const fs::path srcGlb = workDir / "dt_src.glb";
            saveSingleLayerGLB(srcRigged, srcGlb);

            ForgeMesh dstRemeshed = makeSubdividedCube(0.22, 1);
            const fs::path dstGlb = workDir / "dt_dst.glb";
            const fs::path outDtGlb = workDir / "dt_out.glb";
            saveSingleLayerGLB(dstRemeshed, dstGlb);

            DataTransferOptions dtopts;
            dtopts.mode = "nearest_surface";
            dtopts.attributes = {"weights", "color", "uv", "normals", "regions"};
            const json dtRep = transferMeshDataGLB(dstGlb.string(), srcGlb.string(), outDtGlb.string(), dtopts);
            requireTrue(dtRep.value("ok", false) && dtRep.value("unweighted_vertices", 99) == 0,
                        "data-transfer transfers normalized skin weights + color + UV + normals + regions");

            // Procedural material pattern kinds 15..22
            requireTrue(patternKindCode("voronoi", "") == 15, "pattern voronoi == 15");
            requireTrue(patternKindCode("wave", "") == 16, "pattern wave == 16");
            requireTrue(patternKindCode("brick", "") == 17, "pattern brick == 17");
            requireTrue(patternKindCode("fbm", "") == 18, "pattern fbm == 18");
            requireTrue(patternKindCode("ridged", "") == 19, "pattern ridged == 19");
            requireTrue(patternKindCode("gradient", "") == 20, "pattern gradient == 20");
            requireTrue(patternKindCode("ao", "") == 21, "pattern ao == 21");
            requireTrue(patternKindCode("pointiness", "") == 22, "pattern pointiness == 22");
        }

        // --------------------------------------------------------------------
        // 5. Card 8: 3D Feature-Stroke Line-Art Render, Session Verbs & `.forge` Recipe Integration
        // --------------------------------------------------------------------
        step = 5;
        {
            const fs::path laDir = workDir / "lineart_out";
            const json laRep = renderAndGradeLineArt((workDir / "bake_high.glb").string(), json::object(), "", {.outDir = laDir.string()});
            requireTrue(laRep.value("ok", false) && fs::exists(laDir / "line-art-front.png"), "line-art renders 3D strokes");
            requireTrue(laRep.value("graded", true) == false &&
                            laRep.value("grading_status", "") == "ungraded" &&
                            laRep["symmetric_chamfer_px"].is_null() &&
                            laRep["line_f1_score"].is_null(),
                        "line-art without reference views must return explicit ungraded status with null scores");

            // Requesting a Chamfer error gate (`--max-chamfer-px 0`) with no reference image MUST fail with exit code 2!
            {
                std::string a0 = "forge-ultimate", a1 = "line-art", a2 = (workDir / "bake_high.glb").string(),
                            a3 = "--max-chamfer-px", a4 = "0";
                char* laArgv[] = {a0.data(), a1.data(), a2.data(), a3.data(), a4.data()};
                const auto laRc = blenderCliCommand(5, laArgv);
                requireTrue(laRc.has_value() && *laRc == 2, "ungraded line-art with --max-chamfer-px must fail with exit code 2");
            }

            // JSON-lines session verb check
            const auto sessRes = blenderSessionCommand({
                {"cmd", "line_art"},
                {"in", (workDir / "bake_high.glb").string()},
            });
            requireTrue(sessRes.has_value() && sessRes->value("ok", false), "blenderSessionCommand line_art");

            // Full `.forge` recipe exercising Phase 2 ops, procedural material patterns, and `require` gates!
            const fs::path recipePath = workDir / "phase2_pipeline.forge";
            {
                std::ofstream rf(recipePath);
                rf << R"FORGE(
asset phase2_stone_totem {
  material carved_basalt {
    substrate: "granite"
    pattern: "ridged"
    scale: 6.0
    bump: 0.015
    roughness: 0.72
  }
  material worn_bronze {
    substrate: "bronze"
    pattern: "pointiness"
    scale: 8.0
    roughness: 0.38
  }

  let base = box([28cm, 42cm, 28cm], material: "carved_basalt")
  let sub_low = subdivide_smooth(base, levels: 2)
  let seams = uv_seams(sub_low, degrees: 55deg, hidden_bias: true)
  let unwrapped = uv_unwrap(seams, method: "slim", iterations: 6)
  let packed = uv_pack(unwrapped, resolution: 512, margin_px: 6)

  let sub_high = subdivide_smooth(base, levels: 3)
  let sel_front = mesh_select(sub_high, name: "front_face", by: "sphere", center: [0cm, 21cm, 14cm], radius: 10cm)
  let sculpted = sculpt_goal(sel_front, goal: "raise", region: "front_face", amount: 8mm, falloff: 25mm)

  let baked = bake_maps(packed, target: sculpted, resolution: 256, margin_px: 6, cage_extrude: 20mm, max_ray: 50mm, ao_samples: 8, maps: "normal,ao,curvature")
  let norms = weighted_normals(baked, mode: "area_angle", degrees: 45deg)
  let weathered = dirt_pass(norms, cavity: 0.45, wear: 0.25, ao_samples: 8, radius: 50mm)

  require uv_stretch(unwrapped) <= 1.65
  require visible_seam_share(seams) <= 0.65
  require bake_ray_misses(baked) <= 0.02
  require pbr_valid(weathered) <= 0

  show weathered
}
)FORGE";
            }
            const RecipeResult built = buildRecipe(recipePath.string(), (workDir / "cache").string());
            requireTrue(built.report.value("spatial_pass", false), "Phase 2 .forge recipe passes all spatial/UV/bake assertions");
        }

        std::cout << "BlenderPhase2Tests: ALL CONTRACT GATES PASSED.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION at step " << step << ": " << e.what() << "\n";
        return 1;
    }
}
