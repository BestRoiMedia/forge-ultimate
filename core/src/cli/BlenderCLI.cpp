#include "forge/Portable.hpp"
#include "forge/GLB.hpp"
#include "forge/Retarget.hpp"
#include "forge/Rigging.hpp"
#include "forge/blender/BakeNormalsTransfer.hpp"
#include "forge/blender/BlenderCLI.hpp"
#include "forge/blender/BlenderRecipeHook.hpp"
#include "forge/blender/ClothHairSimBake.hpp"
#include "forge/blender/DeformSmoothSkin.hpp"
#include "forge/blender/ForgeMesh.hpp"
#include "forge/blender/HeatWeightsOps.hpp"
#include "forge/blender/MeshSelectCleanOps.hpp"
#include "forge/blender/MotionClipsLayers.hpp"
#include "forge/blender/PathTraceRender.hpp"
#include "forge/blender/RemeshSubdivBevel.hpp"
#include "forge/blender/RigConstraintsTemplates.hpp"
#include "forge/blender/ScatterAndSdfOps.hpp"
#include "forge/blender/SceneIOFormats.hpp"
#include "forge/blender/SculptGoals.hpp"
#include "forge/blender/UVUnwrapPack.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace forge::blender {
namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;

std::vector<double> parseCsvDoubles(const std::string& s) {
    std::vector<double> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stod(tok));
    }
    return out;
}

std::vector<std::string> parseCsvStrings(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

J loadJsonFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::invalid_argument("cannot open JSON file: " + path);
    return J::parse(in);
}

void writeReportIfRequested(const std::string& reportPath, const J& report) {
    if (reportPath.empty()) return;
    if (const auto parent = fs::path(reportPath).parent_path(); !parent.empty()) {
        fs::create_directories(parent);
    }
    std::ofstream out(reportPath);
    if (!out) throw std::runtime_error("cannot write report: " + reportPath);
    out << report.dump(2) << '\n';
}

ForgeSceneLayer& pickTargetLayer(ForgeScene& scene, const std::string& meshName) {
    if (scene.layers.empty()) throw std::invalid_argument("GLB contains no mesh primitives");
    if (!meshName.empty() && meshName != "auto") {
        if (auto* found = scene.findLayer(meshName)) return *found;
        throw std::invalid_argument("GLB has no mesh layer named '" + meshName + "'");
    }
    if (auto* body = scene.findLayer("body")) return *body;
    size_t bestIdx = 0, bestFaces = 0;
    for (size_t i = 0; i < scene.layers.size(); ++i) {
        const size_t nf = scene.layers[i].mesh.numFaces();
        if (nf > bestFaces) {
            bestFaces = nf;
            bestIdx = i;
        }
    }
    return scene.layers[bestIdx];
}

// Save `scene` via a staged file so that if `ok == false`, any pre-existing `outPath` stays untouched!
void commitStagedSceneIfOk(const ForgeScene& scene, const std::string& outPath, bool ok) {
    if (!ok) return;
    if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) {
        fs::create_directories(parent);
    }
    const std::string staged = outPath + ".staged.glb";
    scene.saveGLB(staged);
    forge::renameReplacing(staged, outPath);
}

std::shared_ptr<ForgeMesh> getOrMakeEditable(const Asset& a) {
    if (a.editableMesh) {
        auto copy = std::make_shared<ForgeMesh>(*a.editableMesh);
        copy->buildTopology();
        return copy;
    }
    auto fm = std::make_shared<ForgeMesh>(ForgeMesh::fromMesh(a.mesh, "mesh"));
    fm->buildTopology();
    return fm;
}

Asset assetFromEditable(std::shared_ptr<ForgeMesh> fm, const J& report, const Asset* preserveFrom = nullptr) {
    fm->buildTopology();
    Asset out = anchored(fm->toMesh());
    if (preserveFrom) {
        for (const auto& [sk, sv] : preserveFrom->sockets) {
            if (sk != "center" && sk != "top" && sk != "bottom") out.sockets[sk] = sv;
        }
        out.reprojectSource = preserveFrom->reprojectSource;
    }
    out.editableMesh = std::move(fm);
    out.blenderReportJSON = report.dump();
    return out;
}

bool evaluateBlenderRecipeOpImpl(const std::string& op,
                                 const J& n,
                                 const std::vector<const Asset*>& inputs,
                                 const std::string& baseDir,
                                 Asset& output) {
    if (op == "skin_mesh") {
        const fs::path specPath = fs::path(baseDir) / n.at("spec").get<std::string>();
        const J spec = loadJsonFile(specPath.string());
        SkinMeshOptions sopts;
        sopts.subdivideLevels = n.value("levels", 2);
        sopts.radialSegments = n.value("segments", 8);
        sopts.autoRig = false;
        const fs::path tmpOut = forge::processTempDir() /
                                ("forge_skin_recipe_" + std::to_string(std::hash<std::string>{}(specPath.string() + n.dump())) + ".glb");
        const J rep = buildSkinMesh(spec, tmpOut.string(), sopts);
        const ForgeScene sc = ForgeScene::loadGLB(tmpOut.string());
        fs::remove(tmpOut);
        if (sc.layers.empty()) throw std::runtime_error("skin_mesh produced no geometry");
        output = assetFromEditable(std::make_shared<ForgeMesh>(sc.layers[0].mesh), rep);
        return true;
    }

    auto requireOne = [&]() -> const Asset& {
        if (inputs.empty() || !inputs[0]) throw std::invalid_argument(op + " requires an input geometry node");
        return *inputs[0];
    };

    if (op == "mesh_select") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        J spec = n;
        if (n.contains("bounds")) spec["box"] = n["bounds"];
        const J rep = selectMeshRegion(*fm, spec);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "extrude_faces" || op == "inset_faces" || op == "loop_cut" || op == "bridge_loops" ||
        op == "fill_holes" || op == "dissolve_region" || op == "tris_to_quads" || op == "knife_project" ||
        op == "bisect_mesh" || op == "symmetrize_mesh") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        std::string mappedOp = op;
        if (op == "inset_faces") mappedOp = "inset";
        else if (op == "bridge_loops") mappedOp = "bridge";
        else if (op == "fill_holes") mappedOp = "fill_hole";
        else if (op == "dissolve_region") mappedOp = "dissolve";
        else if (op == "knife_project") mappedOp = "knife";
        else if (op == "bisect_mesh") mappedOp = "bisect";
        else if (op == "symmetrize_mesh") mappedOp = "symmetrize";

        J spec = n;
        if (n.contains("offset") && n["offset"].is_number()) spec["distance_mm"] = n["offset"].get<double>() * 1000.0;
        if (n.contains("inset") && n["inset"].is_number()) spec["inset_mm"] = n["inset"].get<double>() * 1000.0;
        if (n.contains("depth") && n["depth"].is_number()) spec["depth_mm"] = n["depth"].get<double>() * 1000.0;
        if (n.contains("degrees") && n["degrees"].is_number()) spec["max_angle_deg"] = n["degrees"].get<double>();
        const J rep = applyMeshTopologyOp(*fm, mappedOp, spec);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "mesh_clean") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        MeshCleanOptions copts;
        if (n.contains("weld_distance")) copts.weldMm = n["weld_distance"].get<double>() * 1000.0;
        if (n.contains("max_edges")) copts.maxHoleEdges = n["max_edges"].get<int>();
        const J rep = cleanForgeMesh(*fm, copts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "voxel_remesh") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        VoxelRemeshOptions vopts;
        vopts.voxelMm = n.value("voxel_size", 0.008) * 1000.0;
        vopts.smoothIterations = n.value("iterations", 2);
        const J rep = voxelRemesh(*fm, vopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "quad_remesh") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        QuadRemeshOptions qopts;
        qopts.targetEdgeMm = n.value("edge_length", 0.014) * 1000.0;
        qopts.targetQuads = n.value("quads", 0);
        qopts.relaxIterations = n.value("iterations", 6);
        const J rep = quadRemesh(*fm, qopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "subdivide_smooth") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        SubdivideSmoothOptions sopts;
        sopts.levels = n.value("levels", 1);
        sopts.scheme = n.value("scheme", "catmull-clark");
        sopts.defaultCrease = n.value("crease", 0.0);
        sopts.creaseRegion = n.value("crease_region", "");
        sopts.multiresStoreBase = n.value("multires", false);
        const J rep = subdivideSmooth(*fm, sopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "bevel_edges") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        BevelOptions bopts;
        bopts.region = n.value("region", "");
        bopts.minAngleDeg = n.value("degrees", 32.0);
        bopts.widthMm = n.value("width", 0.0025) * 1000.0;
        bopts.segments = n.value("segments", 2);
        bopts.profile = n.value("shape", 0.5);
        bopts.clampOverlap = n.value("clamp_overlap", true);
        bopts.hardenNormals = n.value("harden_normals", true);
        const J rep = bevelEdges(*fm, bopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "solidify") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        SolidifyOptions sopts;
        sopts.thicknessMm = n.value("thickness", 0.003) * 1000.0;
        sopts.offset = n.value("shell_offset", -1.0);
        sopts.evenThickness = n.value("even_thickness", true);
        sopts.fillRim = n.value("fill_rim", true);
        sopts.region = n.value("region", "");
        const J rep = solidifyMesh(*fm, sopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "shrinkwrap") {
        const Asset& src = requireOne();
        if (inputs.size() < 2 || !inputs[1]) throw std::invalid_argument("shrinkwrap requires target: <node>");
        auto fm = getOrMakeEditable(src);
        auto tgt = getOrMakeEditable(*inputs[1]);
        ShrinkwrapOptions swopts;
        swopts.mode = n.value("mode", "nearest_surface");
        swopts.offsetMm = n.value("offset", 0.0005) * 1000.0;
        swopts.keepAboveSurface = n.value("keep_above", true);
        swopts.region = n.value("region", "");
        const J rep = shrinkwrapMesh(*fm, *tgt, swopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "weld_vertices") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        WeldOptions wopts;
        wopts.distanceMm = n.value("weld_distance", 0.0001) * 1000.0;
        wopts.boundaryOnly = n.value("boundary_only", false);
        wopts.region = n.value("region", "");
        const J rep = weldMesh(*fm, wopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "smooth_mesh") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        SmoothOptions smopts;
        smopts.iterations = n.value("iterations", 10);
        smopts.lambda = n.value("strength", 0.5);
        smopts.preserveVolume = n.value("preserve_volume", true);
        smopts.region = n.value("region", "");
        const J rep = smoothMesh(*fm, smopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "corrective_smooth") {
        const Asset& src = requireOne();
        if (inputs.size() < 2 || !inputs[1]) throw std::invalid_argument("corrective_smooth requires target: <rest_node>");
        auto fm = getOrMakeEditable(src);
        auto rest = getOrMakeEditable(*inputs[1]);
        DeltaMushOptions dmopts;
        dmopts.iterations = n.value("iterations", 16);
        dmopts.strength = n.value("strength", 1.0);
        dmopts.region = n.value("region", "");
        const J rep = correctiveSmoothMesh(*fm, *rest, dmopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "lattice_deform" || op == "surface_deform" || op == "laplacian_deform") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        DeformOptions dopts;
        std::shared_ptr<ForgeMesh> restT, posedT;
        if (op == "lattice_deform") {
            dopts.mode = "lattice";
            dopts.spec = {
                {"taper_top", n.value("taper", 0.0)},
                {"twist_deg", n.value("twist", 0.0)},
                {"bend_x_m", n.value("bend_offset", 0.0)},
                {"region", n.value("region", "")},
            };
        } else if (op == "surface_deform") {
            if (inputs.size() < 3 || !inputs[1] || !inputs[2])
                throw std::invalid_argument("surface_deform requires target: <rest> and collider: <posed>");
            dopts.mode = "surface";
            restT = getOrMakeEditable(*inputs[1]);
            posedT = getOrMakeEditable(*inputs[2]);
            dopts.restTarget = restT.get();
            dopts.posedTarget = posedT.get();
        } else {
            dopts.mode = "laplacian";
            dopts.spec = {
                {"handle_region", n.value("region", "")},
                {"offset_m", n.value("translation", J::array({0.0, 0.0, 0.0}))},
            };
        }
        const J rep = deformMesh(*fm, dopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }

    // Phase 2 `.forge` recipe ops
    if (op == "sculpt_goal") {
        const Asset& src = requireOne();
        if (n.contains("from_sheet") && n["from_sheet"].is_string() && !n["from_sheet"].get<std::string>().empty()) {
            const fs::path vPath = fs::path(baseDir) / n["from_sheet"].get<std::string>();
            const J viewsDoc = loadJsonFile(vPath.string());
            auto fm = getOrMakeEditable(src);
            const auto tag = std::to_string(std::hash<std::string>{}(vPath.string() + n.dump()));
            const fs::path tmpIn = forge::processTempDir() / ("forge_sculpt_in_" + tag + ".glb");
            const fs::path tmpOut = forge::processTempDir() / ("forge_sculpt_out_" + tag + ".glb");
            ForgeScene sc;
            sc.gltfJson = {{"asset", {{"version", "2.0"}}}};
            ForgeSceneLayer lay;
            lay.name = "body";
            lay.mesh = *fm;
            lay.mesh.modified = true;
            sc.layers.push_back(std::move(lay));
            sc.saveGLB(tmpIn.string());
            SheetSculptOptions sopts;
            sopts.targetMm = n.value("amount", 0.0042) * 1000.0;
            sopts.falloffMm = n.value("falloff", 0.0040) * 1000.0;
            sopts.detailMm = n.value("detail", 0.0028) * 1000.0;
            const J rep = sculptGLBFromSheet(tmpIn.string(), viewsDoc, vPath.parent_path().string(), tmpOut.string(), sopts);
            const ForgeScene outSc = ForgeScene::loadGLB(tmpOut.string());
            fs::remove(tmpIn);
            fs::remove(tmpOut);
            if (!outSc.layers.empty()) {
                output = assetFromEditable(std::make_shared<ForgeMesh>(outSc.layers[0].mesh), rep, &src);
                return true;
            }
        }
        auto fm = getOrMakeEditable(src);
        SculptGoalOptions gopts;
        gopts.op = n.value("goal", "raise");
        gopts.region = n.value("region", "");
        gopts.targetMm = n.value("amount", 0.0035) * 1000.0;
        gopts.falloffMm = n.value("falloff", 0.0080) * 1000.0;
        if (n.contains("detail")) {
            gopts.refineEdges = true;
            gopts.refineDetailMm = n["detail"].get<double>() * 1000.0;
        }
        gopts.maskMode = n.value("mask_mode", "cavity");
        if (n.contains("translation") && n["translation"].is_array() && n["translation"].size() >= 3) {
            gopts.moveDeltaM = {n["translation"][0].get<double>(),
                                n["translation"][1].get<double>(),
                                n["translation"][2].get<double>()};
        }
        const J rep = applySculptGoal(*fm, gopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "uv_seams") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        UVSeamOptions sopts;
        sopts.sharpAngleDeg = n.value("degrees", 58.0);
        sopts.preferHiddenSides = n.value("hidden_bias", true);
        if (n.contains("plan") && n["plan"].is_string()) {
            const fs::path pPath = fs::path(baseDir) / n["plan"].get<std::string>();
            sopts.planDoc = loadJsonFile(pPath.string());
        }
        if (n.contains("views") && n["views"].is_string()) {
            const fs::path vPath = fs::path(baseDir) / n["views"].get<std::string>();
            sopts.viewsDoc = loadJsonFile(vPath.string());
            sopts.viewsBaseDir = vPath.parent_path().string();
        }
        const J rep = markUVSeams(*fm, sopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "uv_unwrap") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        UVUnwrapOptions uopts;
        uopts.method = n.value("method", "slim");
        uopts.slimIterations = n.value("iterations", 8);
        uopts.margin = n.value("uv_margin", 0.01);
        uopts.minIslandFaces = n.value("min_island_faces", 12);
        const J rep = unwrapForgeMesh(*fm, uopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "uv_pack") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        UVPackOptions popts;
        popts.resolution = n.value("resolution", 2048);
        popts.marginPx = n.value("margin_px", 8);
        popts.udimTiles = n.value("udim_tiles", 1);
        popts.rotateIslands = n.value("rotate_islands", true);
        const J rep = packUVIslands(*fm, popts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "bake_maps") {
        const Asset& lowSrc = requireOne();
        if (inputs.size() < 2 || !inputs[1]) throw std::invalid_argument("bake_maps requires target: <high_node>");
        auto lowFm = getOrMakeEditable(lowSrc);
        auto highFm = getOrMakeEditable(*inputs[1]);
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(lowFm->numFaces()) + std::to_string(highFm->numFaces())));
        const fs::path tmpLow = forge::processTempDir() / ("forge_bake_low_" + tag + ".glb");
        const fs::path tmpHigh = forge::processTempDir() / ("forge_bake_high_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_bake_out_" + tag + ".glb");
        auto saveSingle = [](const ForgeMesh& fm, const fs::path& p) {
            ForgeScene sc;
            sc.gltfJson = {{"asset", {{"version", "2.0"}}}};
            ForgeSceneLayer lay;
            lay.name = "body";
            lay.mesh = fm;
            lay.mesh.modified = true;
            sc.layers.push_back(std::move(lay));
            sc.saveGLB(p.string());
        };
        saveSingle(*lowFm, tmpLow);
        saveSingle(*highFm, tmpHigh);
        BakeSuiteOptions bopts;
        bopts.highGlb = tmpHigh.string();
        bopts.resolution = n.value("resolution", 1024);
        bopts.marginPx = n.value("margin_px", 12);
        bopts.aoSamples = n.value("ao_samples", 16);
        bopts.cageExtrudeMm = n.value("cage_extrude", 0.012) * 1000.0;
        bopts.maxRayDistMm = n.value("max_ray", 0.035) * 1000.0;
        if (n.contains("maps") && n["maps"].is_string()) {
            bopts.maps = parseCsvStrings(n["maps"].get<std::string>());
        }
        if (n.contains("out_dir") && n["out_dir"].is_string() && !n["out_dir"].get<std::string>().empty()) {
            fs::path od = n["out_dir"].get<std::string>();
            if (od.is_relative()) od = fs::path(baseDir) / od;
            bopts.outDir = od.string();
        }
        const J rep = bakeMapsSelectedToActive(tmpLow.string(), tmpOut.string(), bopts);
        const ForgeScene outSc = ForgeScene::loadGLB(tmpOut.string());
        fs::remove(tmpLow);
        fs::remove(tmpHigh);
        fs::remove(tmpOut);
        auto resFm = outSc.layers.empty() ? lowFm : std::make_shared<ForgeMesh>(outSc.layers[0].mesh);
        output = assetFromEditable(std::move(resFm), rep, &lowSrc);
        return true;
    }
    if (op == "weighted_normals") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        WeightedNormalsOptions nopts;
        nopts.mode = n.value("mode", "area_angle");
        nopts.sharpAngleDeg = n.value("degrees", 42.0);
        nopts.sharpRegion = n.value("region", "");
        if (n.contains("normal") && n["normal"].is_array() && n["normal"].size() >= 3) {
            nopts.targetDir = {n["normal"][0].get<double>(),
                               n["normal"][1].get<double>(),
                               n["normal"][2].get<double>()};
        }
        const J rep = computeWeightedCustomNormals(*fm, nopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }
    if (op == "data_transfer") {
        const Asset& dstSrc = requireOne();
        if (inputs.size() < 2 || !inputs[1]) throw std::invalid_argument("data_transfer requires target: <source_node>");
        auto dstFm = getOrMakeEditable(dstSrc);
        auto srcFm = getOrMakeEditable(*inputs[1]);
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(dstFm->numFaces()) + std::to_string(srcFm->numFaces())));
        const fs::path tmpDst = forge::processTempDir() / ("forge_dt_dst_" + tag + ".glb");
        const fs::path tmpSrc = forge::processTempDir() / ("forge_dt_src_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_dt_out_" + tag + ".glb");
        auto saveSingle = [](const ForgeMesh& fm, const fs::path& p) {
            ForgeScene sc;
            sc.gltfJson = {{"asset", {{"version", "2.0"}}}};
            ForgeSceneLayer lay;
            lay.name = "body";
            lay.mesh = fm;
            lay.mesh.modified = true;
            sc.layers.push_back(std::move(lay));
            sc.saveGLB(p.string());
        };
        saveSingle(*dstFm, tmpDst);
        saveSingle(*srcFm, tmpSrc);
        DataTransferOptions dtopts;
        dtopts.mode = n.value("mode", "nearest_surface");
        if (n.contains("attributes") && n["attributes"].is_string()) {
            dtopts.attributes = parseCsvStrings(n["attributes"].get<std::string>());
        } else {
            dtopts.attributes = {"color", "uv", "normals", "regions"};
        }
        dtopts.maxDistanceMm = n.value("max_ray", 0.050) * 1000.0;
        dtopts.blend = n.value("strength", 1.0);
        dtopts.region = n.value("region", "");
        const J rep = transferMeshDataGLB(tmpDst.string(), tmpSrc.string(), tmpOut.string(), dtopts);
        const ForgeScene outSc = ForgeScene::loadGLB(tmpOut.string());
        fs::remove(tmpDst);
        fs::remove(tmpSrc);
        fs::remove(tmpOut);
        auto resFm = outSc.layers.empty() ? dstFm : std::make_shared<ForgeMesh>(outSc.layers[0].mesh);
        output = assetFromEditable(std::move(resFm), rep, &dstSrc);
        return true;
    }
    if (op == "dirt_pass") {
        const Asset& src = requireOne();
        auto fm = getOrMakeEditable(src);
        DirtPassOptions dopts;
        dopts.cavityStrength = n.value("cavity", 0.48);
        dopts.edgeWear = n.value("wear", 0.22);
        dopts.aoSamples = n.value("ao_samples", 16);
        dopts.aoRadiusMm = n.value("radius", 0.065) * 1000.0;
        const J rep = applyDirtPass(*fm, dopts);
        output = assetFromEditable(std::move(fm), rep, &src);
        return true;
    }

    // Phase 3 `.forge` recipe ops (`heat_weights`, `weight_edit`, `rig_constraints`,
    // `corrective_shapes`, `rig_template`, `skeleton_edit`)
    auto writeAssetRigOrMeshTemp = [](const Asset& src, const fs::path& tmpPath) {
        if (src.rig) {
            std::vector<RigAnimationClip> clips;
            if (src.activeClip) clips.push_back(*src.activeClip);
            else if (src.retargeted) clips.push_back(src.retargeted->clip);
            writeSkinnedGLB(*src.rig, tmpPath.string(), clips, true);
        } else {
            writeMeshGLB(src.mesh, tmpPath.string(), true);
        }
    };
    auto reloadRiggedAssetFromTemp = [](const fs::path& tmpPath, const J& rep, const Asset* preserveFrom) -> Asset {
        RiggedModel rm = loadRiggedGLB(tmpPath.string());
        rm.integrity = checkRigCalisthenics(rm);
        std::vector<std::array<float, 4>> restRots;
        restRots.reserve(rm.joints.size());
        for (const auto& rj : rm.joints) restRots.push_back(rj.localRotation);
        const Vec3 rootT = rm.joints.empty() ? Vec3{} : rm.joints[0].localTranslation;
        Asset out = evaluateRigPose(rm, restRots, rootT);
        if (preserveFrom) {
            for (const auto& [sk, sv] : preserveFrom->sockets) {
                if (sk != "center" && sk != "top" && sk != "bottom") out.sockets[sk] = sv;
            }
            if (preserveFrom->activeClip && preserveFrom->rig &&
                preserveFrom->rig->joints.size() == rm.joints.size()) {
                out.activeClip = preserveFrom->activeClip;
            }
            if (preserveFrom->rig && !preserveFrom->rig->sourceGLB.empty()) {
                rm.sourceGLB = preserveFrom->rig->sourceGLB;
            }
            out.reprojectSource = preserveFrom->reprojectSource;
        }
        if (!rm.morphTargets.empty()) {
            out.morphTargets = std::make_shared<std::vector<MorphTarget>>(rm.morphTargets);
            out.morphIntegrity = std::make_shared<MorphIntegrityReport>(rm.morphIntegrity);
        }
        out.rig = std::make_shared<RiggedModel>(std::move(rm));
        out.blenderReportJSON = rep.dump();
        return out;
    };

    if (op == "heat_weights") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("heat_weights requires a rigged input node");
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(src.rig->joints.size())));
        const fs::path tmpIn = forge::processTempDir() / ("forge_hw_in_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_hw_out_" + tag + ".glb");
        writeAssetRigOrMeshTemp(src, tmpIn);
        BoneHeatOptions hopts;
        hopts.mirrorX = n.value("mirror_x", true);
        hopts.forceHeat = n.value("force_heat", false);
        hopts.heatStrength = n.value("strength", 1.0);
        hopts.maxInfluences = n.value("max_influences", 4);
        hopts.postSmoothRings = n.value("rings", 2);
        const J rep = computeBoneHeatWeightsGLB(tmpIn.string(), tmpOut.string(), hopts);
        output = reloadRiggedAssetFromTemp(tmpOut, rep, &src);
        fs::remove(tmpIn);
        fs::remove(tmpOut);
        return true;
    }
    if (op == "weight_edit") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("weight_edit requires a rigged input node");
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(src.rig->joints.size())));
        const fs::path tmpIn = forge::processTempDir() / ("forge_we_in_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_we_out_" + tag + ".glb");
        fs::path tmpTgt;
        writeAssetRigOrMeshTemp(src, tmpIn);
        WeightEditOptions wopts;
        wopts.op = n.value("mode", "smooth");
        wopts.region = n.value("region", "");
        wopts.jointName = n.value("joint", "");
        wopts.maxInfluences = n.value("max_influences", 4);
        wopts.threshold = n.value("threshold", 0.01);
        wopts.rings = n.value("rings", 3);
        wopts.strength = n.value("strength", 0.65);
        wopts.minDistMm = n.value("min_dist", 0.005) * 1000.0;
        wopts.maxDistMm = n.value("max_dist", 0.080) * 1000.0;
        wopts.axis = n.value("axis", "y");
        wopts.fromM = n.value("from_coord", 0.0);
        wopts.toM = n.value("to_coord", 1.0);
        if (inputs.size() >= 2 && inputs[1]) {
            tmpTgt = forge::processTempDir() / ("forge_we_tgt_" + tag + ".glb");
            writeMeshGLB(inputs[1]->mesh, tmpTgt.string(), true);
            wopts.targetGlb = tmpTgt.string();
        }
        const J rep = applyWeightEditOpGLB(tmpIn.string(), tmpOut.string(), wopts);
        output = reloadRiggedAssetFromTemp(tmpOut, rep, &src);
        fs::remove(tmpIn);
        fs::remove(tmpOut);
        if (!tmpTgt.empty()) fs::remove(tmpTgt);
        return true;
    }
    if (op == "rig_constraints") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("rig_constraints requires a rigged input node");
        J cArr = J::array();
        if (n.contains("spec") && n["spec"].is_string()) {
            const fs::path sp = fs::path(baseDir) / n["spec"].get<std::string>();
            const J doc = loadJsonFile(sp.string());
            cArr = doc.is_array() ? doc : doc.value("constraints", J::array());
        } else {
            J cObj = {
                {"type", n.value("constraint_type", "copy_rotation")},
                {"bone", n.value("bone", "")},
                {"influence", n.value("influence", 1.0)},
            };
            if (n.contains("joint")) cObj["target"] = n["joint"];
            if (n.contains("scale")) cObj["scale"] = n["scale"];
            if (n.contains("chain_length")) cObj["chain_length"] = n["chain_length"];
            cArr.push_back(cObj);
        }
        auto rigCopy = std::make_shared<RiggedModel>(*src.rig);
        if (!rigCopy->constraintsJSON.empty()) {
            try {
                J prev = J::parse(rigCopy->constraintsJSON);
                if (prev.is_array()) {
                    for (const auto& pc : prev) cArr.insert(cArr.begin(), pc);
                }
            } catch (...) {}
        }
        RigAnimationClip clipCopy;
        if (src.activeClip && !src.activeClip->frames.empty()) {
            clipCopy = *src.activeClip;
        } else if (src.retargeted && !src.retargeted->clip.frames.empty()) {
            clipCopy = src.retargeted->clip;
        } else {
            clipCopy.name = "constrained_pose";
            clipCopy.durationSeconds = 1.0 / 30.0;
            RigAnimationFrame f0;
            f0.timeSeconds = 0.0;
            f0.rootTranslation = rigCopy->joints.empty() ? Vec3{} : rigCopy->joints[0].localTranslation;
            for (const auto& j : rigCopy->joints) f0.localRotations.push_back(j.localRotation);
            clipCopy.frames = {f0, f0};
            clipCopy.frames[1].timeSeconds = 1.0 / 30.0;
        }
        const J rep = evaluateRigConstraintsOnClip(*rigCopy, clipCopy, cArr);
        rigCopy->constraintsJSON = cArr.dump();
        const auto& shownFrame = clipCopy.frames.front();
        output = evaluateRigPose(*rigCopy, shownFrame.localRotations, shownFrame.rootTranslation);
        for (const auto& [sk, sv] : src.sockets) {
            if (sk != "center" && sk != "top" && sk != "bottom") output.sockets[sk] = sv;
        }
        output.rig = std::move(rigCopy);
        output.activeClip = std::make_shared<RigAnimationClip>(std::move(clipCopy));
        output.blenderReportJSON = rep.dump();
        return true;
    }
    if (op == "corrective_shapes") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("corrective_shapes requires a rigged input node");
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(src.rig->joints.size())));
        const fs::path tmpIn = forge::processTempDir() / ("forge_cs_in_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_cs_out_" + tag + ".glb");
        writeAssetRigOrMeshTemp(src, tmpIn);
        CorrectiveShapesOptions copts;
        copts.bendAngleDeg = n.value("degrees", 75.0);
        copts.deltaThresholdMm = n.value("delta_threshold", 0.0004) * 1000.0;
        copts.deltaMushIterations = n.value("iterations", 14);
        if (n.contains("joints") && n["joints"].is_string()) {
            copts.joints = parseCsvStrings(n["joints"].get<std::string>());
        }
        const J rep = buildCorrectiveShapesGLB(tmpIn.string(), tmpOut.string(), copts);
        output = reloadRiggedAssetFromTemp(tmpOut, rep, &src);
        fs::remove(tmpIn);
        fs::remove(tmpOut);
        return true;
    }
    if (op == "rig_template") {
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + baseDir));
        const fs::path tmpIn = forge::processTempDir() / ("forge_rt_in_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_rt_out_" + tag + ".glb");
        std::string inGlbPath;
        const Asset* preservePtr = nullptr;
        if (n.contains("path") && n["path"].is_string()) {
            fs::path p = n["path"].get<std::string>();
            if (p.is_relative()) p = fs::path(baseDir) / p;
            inGlbPath = p.string();
        } else {
            const Asset& src = requireOne();
            preservePtr = &src;
            writeAssetRigOrMeshTemp(src, tmpIn);
            inGlbPath = tmpIn.string();
        }
        RigTemplateOptions ropts;
        ropts.archetype = n.value("archetype", "human");
        ropts.includeFingers = n.value("include_fingers", true);
        ropts.includeTwistBones = n.value("include_twist", true);
        ropts.includeJaw = n.value("include_jaw", true);
        ropts.useHeatWeights = n.value("use_heat", true);
        if (n.contains("guides") && n["guides"].is_string()) {
            const fs::path gp = fs::path(baseDir) / n["guides"].get<std::string>();
            ropts.guides = loadJsonFile(gp.string());
        }
        const J rep = buildTemplateRigGLB(inGlbPath, tmpOut.string(), ropts);
        output = reloadRiggedAssetFromTemp(tmpOut, rep, preservePtr);
        if (n.contains("path") && output.rig) {
            output.rig->sourceGLB = fs::weakly_canonical(inGlbPath).string();
        }
        if (fs::exists(tmpIn)) fs::remove(tmpIn);
        fs::remove(tmpOut);
        return true;
    }
    if (op == "skeleton_edit") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("skeleton_edit requires a rigged input node");
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(src.rig->joints.size())));
        const fs::path tmpIn = forge::processTempDir() / ("forge_sk_in_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_sk_out_" + tag + ".glb");
        writeAssetRigOrMeshTemp(src, tmpIn);
        SkeletonEditOptions sopts;
        sopts.op = n.value("mode", "roll");
        sopts.boneName = n.value("joint", "");
        sopts.cuts = n.value("cuts", 1);
        sopts.bendAxis = n.value("axis", "x");
        const J rep = editSkeletonGLB(tmpIn.string(), tmpOut.string(), sopts);
        output = reloadRiggedAssetFromTemp(tmpOut, rep, nullptr);
        fs::remove(tmpIn);
        fs::remove(tmpOut);
        return true;
    }

    // Phase 4 `.forge` recipe ops (`clip_curves`, `clip_filter`, `nla_layer`, `mirror_clip`,
    // `pose_library`, `xpbd_cloth`, `hair_strands`, `bake_sim`)
    auto getClipOrThrow = [&](const Asset& a, const std::string& who) -> const RigAnimationClip& {
        if (a.activeClip && !a.activeClip->frames.empty()) return *a.activeClip;
        if (a.retargeted && !a.retargeted->clip.frames.empty()) return a.retargeted->clip;
        throw std::invalid_argument(who + " requires an input node carrying an animation clip (gait, retarget, animate, etc.)");
    };
    auto sampleAssetAtTime = [](const RiggedModel& rm, const RigAnimationClip& cl, double tSec,
                                const J& rep, const Asset* preserveFrom) -> Asset {
        const size_t nf = cl.frames.size();
        const size_t fi = nf > 0 ? std::min(nf - 1, size_t(std::llround(std::max(0.0, tSec) * 30.0))) : 0;
        std::vector<std::array<float, 4>> rots;
        Vec3 rootT = rm.joints.empty() ? Vec3{} : rm.joints[0].localTranslation;
        if (nf > 0) {
            rots = cl.frames[fi].localRotations;
            rootT = cl.frames[fi].rootTranslation;
        } else {
            for (const auto& j : rm.joints) rots.push_back(j.localRotation);
        }
        Asset out = evaluateRigPose(rm, rots, rootT);
        if (preserveFrom) {
            for (const auto& [sk, sv] : preserveFrom->sockets) {
                if (sk != "center" && sk != "top" && sk != "bottom") out.sockets[sk] = sv;
            }
            out.reprojectSource = preserveFrom->reprojectSource;
        }
        out.rig = std::make_shared<RiggedModel>(rm);
        out.activeClip = std::make_shared<RigAnimationClip>(cl);
        out.blenderReportJSON = rep.dump();
        return out;
    };

    if (op == "clip_curves") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("clip_curves requires a rigged clip node");
        const RigAnimationClip& inClip = getClipOrThrow(src, "clip_curves");
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(inClip.frames.size())));
        const fs::path tmpIn = forge::processTempDir() / ("forge_cc_in_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_cc_out_" + tag + ".glb");
        RigAnimationClip namedClip = inClip;
        if (namedClip.name.empty()) namedClip.name = "clip";
        writeSkinnedGLB(*src.rig, tmpIn.string(), {namedClip}, true);
        ClipCurvesOptions copts;
        copts.clipName = n.value("clip", namedClip.name);
        copts.rotToleranceDeg = n.value("degrees", 0.75);
        copts.posToleranceMm = n.value("pos_tol", 0.0015) * 1000.0;
        if (n.value("hold_duration", 0.0) > 0.0) {
            copts.edits.push_back({{"op", "hold"},
                                   {"at_s", n.value("hold_at", 0.0)},
                                   {"hold_s", n.value("hold_duration", 0.0)}});
        }
        if (std::fabs(n.value("time_scale", 1.0) - 1.0) > 1e-6) {
            copts.edits.push_back({{"op", "scale_time"}, {"factor", n.value("time_scale", 1.0)}});
        }
        const J rep = fitAndEditClipCurvesGLB(tmpIn.string(), tmpOut.string(), copts);
        RigAnimationClip outClip = namedClip;
        loadSampledClipFromGLB(tmpOut.string(), *src.rig, copts.clipName, outClip);
        fs::remove(tmpIn);
        fs::remove(tmpOut);
        output = sampleAssetAtTime(*src.rig, outClip, n.value("time", 0.0), rep, &src);
        return true;
    }
    if (op == "clip_filter") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("clip_filter requires a rigged clip node");
        RigAnimationClip clipCopy = getClipOrThrow(src, "clip_filter");
        ClipFilterOptions fopts;
        fopts.op = n.value("mode", "butterworth");
        fopts.clipName = n.value("clip", clipCopy.name);
        fopts.jointGroup = n.value("group", "all");
        fopts.cutoffHz = n.value("cutoff_hz", 6.5);
        fopts.toleranceDeg = n.value("degrees", 0.8);
        fopts.factor = n.value("strength", 0.5);
        fopts.lockFeet = n.value("lock_feet", true);
        const J rep = applyInMemoryClipFilter(*src.rig, clipCopy, fopts);
        output = sampleAssetAtTime(*src.rig, clipCopy, n.value("time", 0.0), rep, &src);
        return true;
    }
    if (op == "nla_layer") {
        const Asset& baseSrc = requireOne();
        if (inputs.size() < 2 || !inputs[1]) throw std::invalid_argument("nla_layer requires target: <overlay_clip_node>");
        if (!baseSrc.rig) throw std::invalid_argument("nla_layer base input must be a rigged clip node");
        const RigAnimationClip& baseClip = getClipOrThrow(baseSrc, "nla_layer(base)");
        const RigAnimationClip& addClip = getClipOrThrow(*inputs[1], "nla_layer(target)");
        NlaLayerOptions lopts;
        lopts.mask = n.value("mask", "upper_body");
        lopts.mode = n.value("mode", "replace");
        lopts.weight = n.value("weight", 1.0);
        lopts.startSeconds = n.value("start", 0.0);
        lopts.timeScale = n.value("time_scale", 1.0);
        lopts.blendInSeconds = n.value("blend", 0.12);
        lopts.blendOutSeconds = n.value("blend", 0.12);
        lopts.lockStiffSpine = n.value("lock_spine", true);
        lopts.preserveFootPlant = n.value("lock_feet", true);
        RigAnimationClip outClip;
        const J rep = applyInMemoryNlaLayer(*baseSrc.rig, baseClip, addClip, lopts, outClip);
        output = sampleAssetAtTime(*baseSrc.rig, outClip, n.value("time", 0.0), rep, &baseSrc);
        return true;
    }
    if (op == "mirror_clip") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("mirror_clip requires a rigged clip node");
        const RigAnimationClip& inClip = getClipOrThrow(src, "mirror_clip");
        RigAnimationClip outClip;
        const J rep = applyInMemoryMirrorClip(*src.rig, inClip, outClip);
        output = sampleAssetAtTime(*src.rig, outClip, n.value("time", 0.0), rep, &src);
        return true;
    }
    if (op == "pose_library") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("pose_library requires a rigged clip node");
        const RigAnimationClip& inClip = getClipOrThrow(src, "pose_library");
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(inClip.frames.size())));
        const fs::path tmpIn = forge::processTempDir() / ("forge_pl_in_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_pl_out_" + tag + ".glb");
        RigAnimationClip namedClip = inClip;
        if (namedClip.name.empty()) namedClip.name = "clip";
        writeSkinnedGLB(*src.rig, tmpIn.string(), {namedClip}, true);
        PoseLibraryOptions popts;
        popts.op = n.value("mode", "save");
        popts.poseName = n.value("name", "hero_pose");
        popts.clipName = namedClip.name;
        popts.timeSeconds = n.value("time", 0.0);
        popts.weight = n.value("weight", 1.0);
        popts.mask = n.value("mask", "all");
        popts.mirrored = n.value("mirrored", false);
        if (n.contains("path") && n["path"].is_string()) {
            fs::path lp = n["path"].get<std::string>();
            if (lp.is_relative()) lp = fs::path(baseDir) / lp;
            popts.libraryPath = lp.string();
        } else {
            popts.libraryPath = (forge::processTempDir() / ("forge_pl_lib_" + tag + ".json")).string();
        }
        if (n.contains("export_key") && n["export_key"].is_string()) {
            fs::path kp = n["export_key"].get<std::string>();
            if (kp.is_relative()) kp = fs::path(baseDir) / kp;
            popts.exportPoseKeyPath = kp.string();
        }
        const J rep = managePoseLibraryGLB(tmpIn.string(), tmpOut.string(), popts);
        RigAnimationClip outClip = namedClip;
        if (fs::exists(tmpOut)) loadSampledClipFromGLB(tmpOut.string(), *src.rig, namedClip.name, outClip);
        fs::remove(tmpIn);
        if (fs::exists(tmpOut)) fs::remove(tmpOut);
        output = sampleAssetAtTime(*src.rig, outClip, n.value("time", 0.0), rep, &src);
        return true;
    }
    if (op == "xpbd_cloth") {
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + baseDir));
        const fs::path tmpIn = forge::processTempDir() / ("forge_xpbd_in_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_xpbd_out_" + tag + ".glb");
        std::string inGlbPath;
        const Asset* preservePtr = nullptr;
        if (n.contains("path") && n["path"].is_string()) {
            fs::path p = n["path"].get<std::string>();
            if (p.is_relative()) p = fs::path(baseDir) / p;
            inGlbPath = p.string();
        } else {
            const Asset& src = requireOne();
            preservePtr = &src;
            if (!src.rig) throw std::invalid_argument("xpbd_cloth requires a rigged clip node or path: \"MODEL.glb\"");
            writeAssetRigOrMeshTemp(src, tmpIn);
            inGlbPath = tmpIn.string();
        }
        XpbdClothOptions xopts;
        xopts.clipName = n.value("clip", "");
        if (n.contains("cloth_mesh") && n["cloth_mesh"].is_string() && !n["cloth_mesh"].get<std::string>().empty()) {
            xopts.clothMeshes = parseCsvStrings(n["cloth_mesh"].get<std::string>());
        }
        xopts.stretchCompliance = n.value("compliance", 1e-5);
        xopts.bendCompliance = n.value("bend", 3e-3);
        xopts.damping = n.value("damping", 0.16);
        xopts.collisionMarginMm = n.value("margin", 0.0075) * 1000.0;
        xopts.substeps = n.value("substeps", 8);
        xopts.solverIterations = n.value("iterations", 8);
        if (n.contains("wind") && n["wind"].is_array() && n["wind"].size() >= 3) {
            xopts.wind = {n["wind"][0].get<double>(), n["wind"][1].get<double>(), n["wind"][2].get<double>()};
        }
        const J rep = simulateXpbdClothClipGLB(inGlbPath, tmpOut.string(), xopts);
        RiggedModel rm = loadRiggedGLB(tmpOut.string());
        RigAnimationClip outClip;
        loadSampledClipFromGLB(tmpOut.string(), rm, xopts.clipName, outClip);
        if (fs::exists(tmpIn)) fs::remove(tmpIn);
        fs::remove(tmpOut);
        output = sampleAssetAtTime(rm, outClip, n.value("time", 0.0), rep, preservePtr);
        return true;
    }
    if (op == "hair_strands") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("hair_strands requires a rigged input node");
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(src.rig->joints.size())));
        const fs::path tmpIn = forge::processTempDir() / ("forge_hr_in_" + tag + ".glb");
        const fs::path tmpOut = forge::processTempDir() / ("forge_hr_out_" + tag + ".glb");
        writeAssetRigOrMeshTemp(src, tmpIn);
        HairRodsOptions hopts;
        hopts.attachBone = n.value("joint", "Head");
        hopts.region = n.value("region", "");
        hopts.guideCount = n.value("count", 18);
        hopts.childrenPerGuide = n.value("children", 4);
        hopts.segments = n.value("segments", 6);
        hopts.lengthM = n.value("height", 0.22);
        hopts.widthMm = n.value("width", 0.009) * 1000.0;
        hopts.clump = n.value("clump", 0.45);
        hopts.puff = n.value("puff", 0.18);
        hopts.curlRadiusMm = n.value("curl_radius", 0.0) * 1000.0;
        hopts.stiffness = n.value("stiffness", 0.55);
        hopts.damping = n.value("damping", 0.20);
        hopts.mode = n.value("mode", "cards");
        const J rep = buildAndSimulateHairGLB(tmpIn.string(), tmpOut.string(), hopts);
        output = reloadRiggedAssetFromTemp(tmpOut, rep, &src);
        fs::remove(tmpIn);
        fs::remove(tmpOut);
        return true;
    }
    if (op == "bake_sim") {
        const Asset& src = requireOne();
        if (!src.rig) throw std::invalid_argument("bake_sim requires a rigged clip node");
        const RigAnimationClip& inClip = getClipOrThrow(src, "bake_sim");
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + std::to_string(inClip.frames.size())));
        const fs::path tmpIn = forge::processTempDir() / ("forge_bs_in_" + tag + ".glb");
        RigAnimationClip namedClip = inClip;
        if (namedClip.name.empty()) namedClip.name = "clip";
        writeSkinnedGLB(*src.rig, tmpIn.string(), {namedClip}, true);
        BakeSimOptions bopts;
        bopts.mode = n.value("mode", "bones");
        bopts.clipName = n.value("clip", namedClip.name);
        bopts.fps = n.value("fps", 30.0);
        bopts.maxTriangles = n.value("triangles", 4000);
        if (n.contains("cache_dir") && n["cache_dir"].is_string()) {
            fs::path cd = n["cache_dir"].get<std::string>();
            if (cd.is_relative()) cd = fs::path(baseDir) / cd;
            bopts.cacheDir = cd.string();
        }
        fs::path targetOut;
        bool cleanupOut = false;
        if (bopts.mode == "vat") {
            if (n.contains("out_dir") && n["out_dir"].is_string()) {
                targetOut = n["out_dir"].get<std::string>();
                if (targetOut.is_relative()) targetOut = fs::path(baseDir) / targetOut;
            } else {
                targetOut = forge::processTempDir() / ("forge_bs_vat_" + tag);
                cleanupOut = true;
            }
        } else {
            targetOut = forge::processTempDir() / ("forge_bs_out_" + tag + ".glb");
            cleanupOut = true;
        }
        const J rep = bakeSimulationToKeysOrVatGLB(tmpIn.string(), targetOut.string(), bopts);
        RigAnimationClip outClip = namedClip;
        if (bopts.mode == "bones" && fs::exists(targetOut)) {
            loadSampledClipFromGLB(targetOut.string(), *src.rig, bopts.clipName, outClip);
        }
        fs::remove(tmpIn);
        if (cleanupOut && fs::exists(targetOut)) fs::remove_all(targetOut);
        output = sampleAssetAtTime(*src.rig, outClip, n.value("time", 0.0), rep, &src);
        return true;
    }

    // Phase 5 `.forge` recipe ops (`extrude` from `.svg`, `svg_extrude`, `import_mesh`,
    // `scatter_instances`, `sdf_*`, `export_scene`, `path_trace_render`)
    if (op == "svg_extrude" || (op == "extrude" && n.contains("profile") && n.at("profile").is_string())) {
        const std::string rawSvg = op == "svg_extrude" ? n.at("path").get<std::string>()
                                                       : n.at("profile").get<std::string>();
        fs::path sp = rawSvg;
        if (sp.is_relative()) sp = fs::path(baseDir) / sp;
        ImportMeshOptions iopts;
        iopts.svgTargetWidthM = n.value("width", 0.40);
        iopts.svgExtrudeDepthM = n.value("height", 0.04);
        iopts.svgToleranceMm = n.value("detail", 0.0005) * 1000.0;
        if (n.contains("export_profile") && n["export_profile"].is_string()) {
            fs::path ep = n["export_profile"].get<std::string>();
            if (ep.is_relative()) ep = fs::path(baseDir) / ep;
            iopts.exportProfileJson = ep.string();
        }
        const auto sr = importSvgProfileAndExtrude(sp.string(), iopts);
        const int divs = n.value("divisions", 0);
        const double twist = n.value("twist", 0.0);
        const double taper = n.value("taper", 1.0);
        if (divs > 0 || std::fabs(twist) > 1e-6 || std::fabs(taper - 1.0) > 1e-6) {
            Mesh m = extrude(sr.primaryOuterProfile, iopts.svgExtrudeDepthM, divs, twist, taper);
            output = anchored(std::move(m));
            output.blenderReportJSON = sr.report.dump();
        } else {
            auto fm = std::make_shared<ForgeMesh>(ForgeMesh::fromMesh(sr.extrudedMesh, "svg"));
            output = assetFromEditable(std::move(fm), sr.report);
        }
        return true;
    }
    if (op == "import_mesh") {
        fs::path ip = n.at("path").get<std::string>();
        if (ip.is_relative()) ip = fs::path(baseDir) / ip;
        const auto tag = std::to_string(std::hash<std::string>{}(ip.string() + n.dump()));
        const fs::path tmpOut = forge::processTempDir() / ("forge_im_out_" + tag + ".glb");
        ImportMeshOptions iopts;
        iopts.scale = n.value("scale_factor", 1.0);
        iopts.flipYZ = n.value("flip_yz", false);
        iopts.svgTargetWidthM = n.value("width", 0.40);
        iopts.svgExtrudeDepthM = n.value("height", 0.04);
        const J rep = importExternalMeshToGLB(ip.string(), tmpOut.string(), iopts);
        const ForgeScene sc = ForgeScene::loadGLB(tmpOut.string());
        fs::remove(tmpOut);
        if (sc.layers.empty()) throw std::runtime_error("import_mesh produced no geometry");
        output = assetFromEditable(std::make_shared<ForgeMesh>(sc.layers[0].mesh), rep);
        return true;
    }
    if (op == "scatter_instances") {
        const Asset& surfSrc = requireOne();
        if (inputs.size() < 2 || !inputs[1]) throw std::invalid_argument("scatter_instances requires target: <proto_node>");
        auto surfFm = getOrMakeEditable(surfSrc);
        auto protoFm = getOrMakeEditable(*inputs[1]);
        ScatterOptions sopts;
        sopts.mode = n.value("mode", "surface");
        sopts.minSpacingMm = n.value("step", 0.025) * 1000.0;
        sopts.maxCount = n.value("count", 200);
        sopts.scaleMin = n.value("min", 0.85);
        sopts.scaleMax = n.value("max", 1.15);
        sopts.maxSlopeDeg = n.value("degrees", 180.0);
        sopts.region = n.value("region", "");
        sopts.seed = uint32_t(n.value("seed", 42));
        sopts.realizeInstances = n.value("realize", true);
        auto outFm = std::make_shared<ForgeMesh>();
        const J rep = scatterInstancesInMemory(*surfFm, *protoFm, sopts, *outFm);
        output = assetFromEditable(std::move(outFm), rep, &surfSrc);
        return true;
    }
    if (op == "sdf_union" || op == "sdf_subtract" || op == "sdf_intersect" ||
        op == "sdf_fillet" || op == "sdf_offset" || op == "sdf_smooth") {
        const Asset& srcA = requireOne();
        auto fmA = getOrMakeEditable(srcA);
        std::shared_ptr<ForgeMesh> fmB;
        const bool isBin = (op == "sdf_union" || op == "sdf_subtract" || op == "sdf_intersect");
        if (isBin) {
            if (inputs.size() < 2 || !inputs[1]) throw std::invalid_argument(op + " requires two input geometry nodes");
            fmB = getOrMakeEditable(*inputs[1]);
        }
        SdfGridOptions gopts;
        gopts.op = op.substr(4);
        gopts.voxelMm = n.value("voxel_size", 0.0045) * 1000.0;
        gopts.smoothMm = n.value("smooth_radius", 0.005) * 1000.0;
        gopts.offsetMm = n.value("offset", 0.002) * 1000.0;
        gopts.smoothIterations = n.value("iterations", 3);
        auto outFm = std::make_shared<ForgeMesh>();
        const J rep = applySdfGridOpMesh(*fmA, fmB.get(), gopts, *outFm);
        for (size_t k = 2; isBin && k < inputs.size(); ++k) {
            auto nextB = getOrMakeEditable(*inputs[k]);
            ForgeMesh nextOut;
            applySdfGridOpMesh(*outFm, nextB.get(), gopts, nextOut);
            *outFm = std::move(nextOut);
        }
        output = assetFromEditable(std::move(outFm), rep, &srcA);
        return true;
    }
    if (op == "export_scene") {
        const Asset& src = requireOne();
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + baseDir));
        const fs::path tmpIn = forge::processTempDir() / ("forge_ex_in_" + tag + ".glb");
        writeAssetRigOrMeshTemp(src, tmpIn);
        fs::path outP = n.at("out_path").get<std::string>();
        if (outP.is_relative()) outP = fs::path(baseDir) / outP;
        ExportSceneOptions eopts;
        eopts.format = n.value("mode", "");
        eopts.sampleFps = n.value("fps", 30.0);
        const J rep = exportSceneFromGLB(tmpIn.string(), outP.string(), eopts);
        fs::remove(tmpIn);
        output = src;
        output.blenderReportJSON = rep.dump();
        return true;
    }
    if (op == "path_trace_render") {
        const Asset& src = requireOne();
        const auto tag = std::to_string(std::hash<std::string>{}(n.dump() + baseDir));
        const fs::path tmpIn = forge::processTempDir() / ("forge_pt_in_" + tag + ".glb");
        writeAssetRigOrMeshTemp(src, tmpIn);
        PathTraceOptions popts;
        const int res = n.value("resolution", 512);
        popts.width = res;
        popts.height = res;
        popts.samples = n.value("samples", 32);
        popts.maxBounces = n.value("bounces", 3);
        popts.denoise = n.value("denoise", true);
        popts.exrBits = n.value("exr_bits", 16);
        std::string outPng;
        bool cleanPng = false;
        if (n.contains("out_path") && n["out_path"].is_string()) {
            fs::path p = n["out_path"].get<std::string>();
            if (p.is_relative()) p = fs::path(baseDir) / p;
            outPng = p.string();
        } else {
            outPng = (forge::processTempDir() / ("forge_pt_out_" + tag + ".png")).string();
            cleanPng = true;
        }
        if (n.contains("exr_path") && n["exr_path"].is_string()) {
            fs::path ep = n["exr_path"].get<std::string>();
            if (ep.is_relative()) ep = fs::path(baseDir) / ep;
            popts.exrPath = ep.string();
        }
        const J rep = renderPathTracedGLB(tmpIn.string(), outPng, popts);
        fs::remove(tmpIn);
        if (cleanPng && fs::exists(outPng)) fs::remove(outPng);
        output = src;
        output.blenderReportJSON = rep.dump();
        return true;
    }

    return false;
}

bool evaluateBlenderRequireImpl(const std::string& checkType,
                                const J& spec,
                                const Asset* a,
                                const Asset* b,
                                double& outMeasured,
                                J& outDetails) {
    if (!a) return false;
    if (checkType == "remesh_deviation") {
        if (!b && !a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("hausdorff_max_mm")) {
                outMeasured = rep["hausdorff_max_mm"].get<double>() * 1e-3;
                outDetails = {{"hausdorff_max_mm", rep["hausdorff_max_mm"]},
                              {"hausdorff_mean_mm", rep.value("hausdorff_mean_mm", 0.0)}};
                return true;
            }
        }
        if (b) {
            auto fa = getOrMakeEditable(*a);
            auto fb = getOrMakeEditable(*b);
            // Measure max point-to-surface distance from `a` onto `b`
            ShrinkwrapOptions probe;
            probe.mode = "nearest_surface";
            probe.offsetMm = 0.0;
            probe.keepAboveSurface = false;
            ForgeMesh copyA = *fa;
            const J sw = shrinkwrapMesh(copyA, *fb, probe);
            outMeasured = sw.value("max_move_mm", 0.0) * 1e-3;
            outDetails = {{"max_deviation_mm", sw.value("max_move_mm", 0.0)},
                          {"mean_deviation_mm", sw.value("mean_move_mm", 0.0)}};
            return true;
        }
        throw std::invalid_argument("require remesh_deviation() expects a remeshed node or a second reference node");
    }
    if (checkType == "self_intersections" || checkType == "non_manifold_edges" ||
        checkType == "thin_walls" || checkType == "non_quad_share") {
        auto fa = getOrMakeEditable(*a);
        MeshAnalyzeOptions aopts;
        aopts.thinWallThresholdMm = spec.value("min_thickness", 0.002) * 1000.0;
        const J rep = analyzeForgeMesh(*fa, aopts);
        outDetails = rep;
        if (checkType == "self_intersections") {
            outMeasured = double(rep.value("self_intersecting_faces", 0));
        } else if (checkType == "non_manifold_edges") {
            outMeasured = double(rep["topology"].value("non_manifold_edges", 0));
        } else if (checkType == "thin_walls") {
            outMeasured = rep.value("thin_wall_face_share", 0.0);
        } else {
            const size_t faces = std::max<size_t>(1, rep["topology"].value("faces", size_t(1)));
            const size_t quads = rep["topology"].value("quads", size_t(0));
            outMeasured = 1.0 - double(quads) / double(faces);
        }
        return true;
    }
    if (checkType == "uv_stretch") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("l2_stretch")) {
                outMeasured = rep["l2_stretch"].get<double>();
                outDetails = rep;
                return true;
            }
        }
        auto fa = getOrMakeEditable(*a);
        UVUnwrapOptions uopts;
        uopts.method = "slim";
        const J rep = unwrapForgeMesh(*fa, uopts);
        outMeasured = rep.value("l2_stretch", 1.0);
        outDetails = rep;
        return true;
    }
    if (checkType == "visible_seam_share") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("visible_seam_share")) {
                outMeasured = rep["visible_seam_share"].get<double>();
                outDetails = rep;
                return true;
            }
        }
        auto fa = getOrMakeEditable(*a);
        const J rep = markUVSeams(*fa, UVSeamOptions{});
        outMeasured = rep.value("visible_seam_share", 0.0);
        outDetails = rep;
        return true;
    }
    if (checkType == "bake_ray_misses") {
        if (a->blenderReportJSON.empty()) {
            throw std::invalid_argument("require bake_ray_misses() expects a bake_maps node");
        }
        const J rep = J::parse(a->blenderReportJSON);
        if (!rep.contains("ray_misses_pct")) {
            throw std::invalid_argument("require bake_ray_misses() expects a bake_maps node");
        }
        outMeasured = rep["ray_misses_pct"].get<double>() * 0.01;
        outDetails = {{"ray_misses_pct", rep["ray_misses_pct"]},
                      {"max_normal_tilt_deg", rep.value("max_normal_tilt_deg", 0.0)},
                      {"cage_hits_pct", rep.value("cage_hits_pct", 0.0)}};
        return true;
    }
    if (checkType == "line_art_chamfer") {
        auto fa = getOrMakeEditable(*a);
        const auto tag = std::to_string(std::hash<std::string>{}(spec.dump() + std::to_string(fa->numFaces())));
        const fs::path tmpModel = forge::processTempDir() / ("forge_la_req_" + tag + ".glb");
        ForgeScene sc;
        sc.gltfJson = {{"asset", {{"version", "2.0"}}}};
        ForgeSceneLayer lay;
        lay.name = "body";
        lay.mesh = *fa;
        lay.mesh.modified = true;
        sc.layers.push_back(std::move(lay));
        sc.saveGLB(tmpModel.string());
        J viewsDoc = J::object();
        std::string viewsDir;
        if (spec.contains("views") && spec["views"].is_string()) {
            fs::path vp = spec["views"].get<std::string>();
            if (vp.is_relative() && spec.contains("_base_dir")) {
                vp = fs::path(spec["_base_dir"].get<std::string>()) / vp;
            }
            viewsDoc = loadJsonFile(vp.string());
            viewsDir = vp.parent_path().string();
        }
        const J rep = renderAndGradeLineArt(tmpModel.string(), viewsDoc, viewsDir);
        fs::remove(tmpModel);
        if (!rep.value("graded", false) || !rep.contains("symmetric_chamfer_px") || rep["symmetric_chamfer_px"].is_null()) {
            throw std::invalid_argument("require line_art_chamfer() is ungraded: pass views: \"views.json\" with a reference image");
        }
        outMeasured = rep["symmetric_chamfer_px"].get<double>();
        outDetails = rep;
        return true;
    }
    if (checkType == "joint_stretch") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("stretch_99th_after")) {
                outMeasured = rep["stretch_99th_after"].get<double>();
                outDetails = rep;
                return true;
            }
            if (rep.contains("stretch_99th")) {
                outMeasured = rep["stretch_99th"].get<double>();
                outDetails = rep;
                return true;
            }
        }
        if (!a->rig) throw std::invalid_argument("require joint_stretch() expects a rigged node");
        const fs::path tmpGlb = forge::processTempDir() /
                                ("forge_js_req_" + std::to_string(a->rig->mesh.positions.size()) + ".glb");
        std::vector<RigAnimationClip> clips;
        if (a->activeClip) clips.push_back(*a->activeClip);
        writeSkinnedGLB(*a->rig, tmpGlb.string(), clips, true);
        const J rep = measureRigStretchAuditGLB(tmpGlb.string());
        fs::remove(tmpGlb);
        outMeasured = rep.value("stretch_99th", a->rig->integrity.maxEdgeStretchRatio);
        outDetails = rep;
        return true;
    }
    if (checkType == "unweighted_vertices") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("unweighted_vertices")) {
                outMeasured = double(rep["unweighted_vertices"].get<size_t>());
                outDetails = rep;
                return true;
            }
        }
        if (!a->rig) throw std::invalid_argument("require unweighted_vertices() expects a rigged node");
        outMeasured = double(a->rig->integrity.unweightedVertices);
        outDetails = {{"unweighted_vertices", a->rig->integrity.unweightedVertices}};
        return true;
    }
    if (checkType == "constraint_error") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("max_error_mm")) {
                outMeasured = rep["max_error_mm"].get<double>() * 1e-3;
                outDetails = rep;
                return true;
            }
        }
        if (a->rig && !a->rig->constraintsJSON.empty()) {
            RiggedModel rigCopy = *a->rig;
            RigAnimationClip clipCopy;
            if (a->activeClip && !a->activeClip->frames.empty()) {
                clipCopy = *a->activeClip;
            } else {
                clipCopy.name = "check";
                clipCopy.durationSeconds = 0.0;
                RigAnimationFrame f0;
                f0.rootTranslation = rigCopy.joints.empty() ? Vec3{} : rigCopy.joints[0].localTranslation;
                for (const auto& j : rigCopy.joints) f0.localRotations.push_back(j.localRotation);
                clipCopy.frames = {f0};
            }
            const J rep = evaluateRigConstraintsOnClip(rigCopy, clipCopy, J::parse(rigCopy.constraintsJSON));
            outMeasured = rep.value("max_error_mm", 0.0) * 1e-3;
            outDetails = rep;
            return true;
        }
        throw std::invalid_argument("require constraint_error() expects a rig_constraints node");
    }
    if (checkType == "foot_slip") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("foot_slip_after_mm")) {
                outMeasured = rep["foot_slip_after_mm"].get<double>() * 1e-3;
                outDetails = rep;
                return true;
            }
            if (rep.contains("foot_slip_mm")) {
                outMeasured = rep["foot_slip_mm"].get<double>() * 1e-3;
                outDetails = rep;
                return true;
            }
        }
        const RigAnimationClip* cl = a->activeClip ? a->activeClip.get()
                                                   : (a->retargeted ? &a->retargeted->clip : nullptr);
        if (!a->rig || !cl) throw std::invalid_argument("require foot_slip() expects a rigged clip node");
        const fs::path tmpGlb = forge::processTempDir() /
                                ("forge_fs_req_" + std::to_string(cl->frames.size()) + ".glb");
        RigAnimationClip cCopy = *cl;
        if (cCopy.name.empty()) cCopy.name = "clip";
        writeSkinnedGLB(*a->rig, tmpGlb.string(), {cCopy}, true);
        const J rep = auditClipMetricsGLB(tmpGlb.string(), cCopy.name);
        fs::remove(tmpGlb);
        outMeasured = rep.value("foot_slip_mm", 0.0) * 1e-3;
        outDetails = rep;
        return true;
    }
    if (checkType == "cloth_penetrations") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("body_penetrations")) {
                outMeasured = double(rep["body_penetrations"].get<size_t>());
                outDetails = rep;
                return true;
            }
            if (rep.contains("head_penetrations")) {
                outMeasured = double(rep["head_penetrations"].get<size_t>());
                outDetails = rep;
                return true;
            }
        }
        throw std::invalid_argument("require cloth_penetrations() expects an xpbd_cloth or hair_strands node");
    }
    if (checkType == "clip_pop_deg") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("max_angular_jump_after_deg")) {
                outMeasured = rep["max_angular_jump_after_deg"].get<double>();
                outDetails = rep;
                return true;
            }
            if (rep.contains("max_angular_jump_deg")) {
                outMeasured = rep["max_angular_jump_deg"].get<double>();
                outDetails = rep;
                return true;
            }
        }
        const RigAnimationClip* cl = a->activeClip ? a->activeClip.get()
                                                   : (a->retargeted ? &a->retargeted->clip : nullptr);
        if (!a->rig || !cl) throw std::invalid_argument("require clip_pop_deg() expects a rigged clip node");
        const fs::path tmpGlb = forge::processTempDir() /
                                ("forge_cp_req_" + std::to_string(cl->frames.size()) + ".glb");
        RigAnimationClip cCopy = *cl;
        if (cCopy.name.empty()) cCopy.name = "clip";
        writeSkinnedGLB(*a->rig, tmpGlb.string(), {cCopy}, true);
        const J rep = auditClipMetricsGLB(tmpGlb.string(), cCopy.name);
        fs::remove(tmpGlb);
        outMeasured = rep.value("max_angular_jump_deg", 0.0);
        outDetails = rep;
        return true;
    }
    if (checkType == "sim_decode_error") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("max_decode_error_mm")) {
                outMeasured = rep["max_decode_error_mm"].get<double>() * 1e-3;
                outDetails = rep;
                return true;
            }
            if (rep.contains("max_rot_fit_error_deg")) {
                outMeasured = rep.value("max_pos_fit_error_mm", 0.0) * 1e-3;
                outDetails = rep;
                return true;
            }
        }
        throw std::invalid_argument("require sim_decode_error() expects a bake_sim or clip_curves node");
    }
    if (checkType == "scatter_overlaps") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("overlap_count")) {
                outMeasured = double(rep["overlap_count"].get<size_t>());
                outDetails = rep;
                return true;
            }
        }
        throw std::invalid_argument("require scatter_overlaps() expects a scatter_instances node");
    }
    if (checkType == "sdf_volume_drift") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("volume_change_pct")) {
                outMeasured = std::fabs(rep["volume_change_pct"].get<double>()) * 0.01;
                outDetails = rep;
                return true;
            }
        }
        throw std::invalid_argument("require sdf_volume_drift() expects an sdf_* node");
    }
    if (checkType == "fbx_roundtrip_error") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("max_joint_pos_error_mm")) {
                const double errMm = std::max(rep.value("max_joint_pos_error_mm", 0.0),
                                              rep.value("max_clip_pos_error_mm", 0.0));
                outMeasured = errMm * 1e-3;
                outDetails = rep;
                return true;
            }
        }
        throw std::invalid_argument("require fbx_roundtrip_error() expects an export_scene node");
    }
    if (checkType == "render_noise") {
        if (!a->blenderReportJSON.empty()) {
            const J rep = J::parse(a->blenderReportJSON);
            if (rep.contains("noise_estimate")) {
                outMeasured = rep["noise_estimate"].get<double>();
                outDetails = rep;
                return true;
            }
        }
        throw std::invalid_argument("require render_noise() expects a path_trace_render node");
    }
    return false;
}

struct AutoRegisterHooks {
    AutoRegisterHooks() { setBlenderRecipeHooks(&evaluateBlenderRecipeOpImpl, &evaluateBlenderRequireImpl); }
} g_autoRegisterBlenderHooks;

} // namespace

void ensureBlenderRecipeHooksRegistered() {
    setBlenderRecipeHooks(&evaluateBlenderRecipeOpImpl, &evaluateBlenderRequireImpl);
}

std::vector<std::string> blenderSessionCommandNames() {
    return {
        "mesh_roundtrip",
        "mesh_select",
        "mesh_ops",
        "mesh_clean",
        "mesh_analyze",
        "remesh",
        "subdivide",
        "bevel",
        "solidify",
        "shrinkwrap",
        "weld",
        "smooth",
        "corrective_smooth",
        "deform",
        "skin_mesh",
        "sculpt",
        "uv_seams",
        "unwrap",
        "uv_pack",
        "bake",
        "normals",
        "data_transfer",
        "dirt",
        "line_art",
        "weights",
        "constraints",
        "corrective_shapes",
        "rig_template",
        "skeleton",
        "curves",
        "clip_filter",
        "layers",
        "mirror_clip",
        "pose_library",
        "xpbd",
        "hair",
        "bake_sim",
        "scatter",
        "sdf",
        "export_mesh",
        "import_mesh",
        "render",
    };
}

std::optional<nlohmann::json> blenderSessionCommand(const nlohmann::json& q) {
    const std::string cmd = q.at("cmd").get<std::string>();
    const auto names = blenderSessionCommandNames();
    if (std::find(names.begin(), names.end(), cmd) == names.end()) return std::nullopt;

    if (cmd == "mesh_roundtrip") {
        return roundTripForgeSceneGLB(q.at("in").get<std::string>(), q.at("out").get<std::string>());
    }
    if (cmd == "skin_mesh") {
        const J spec = q.contains("spec") && q["spec"].is_object()
                           ? q["spec"]
                           : loadJsonFile(q.at("spec_path").get<std::string>());
        SkinMeshOptions opts;
        opts.subdivideLevels = q.value("subdivide", 2);
        opts.radialSegments = q.value("radial", 8);
        opts.autoRig = q.value("auto_rig", true);
        opts.pictureDir = q.value("pictures", "");
        return buildSkinMesh(spec, q.at("out").get<std::string>(), opts);
    }
    if (cmd == "corrective_smooth") {
        DeltaMushOptions opts;
        opts.iterations = q.value("iterations", 16);
        opts.strength = q.value("strength", 1.0);
        opts.weightSmoothRings = q.value("rings", 4);
        opts.pictureDir = q.value("pictures", "");
        return correctiveSmoothGLB(q.at("in").get<std::string>(), q.at("out").get<std::string>(), opts);
    }
    if (cmd == "mesh_analyze") {
        const ForgeScene sc = ForgeScene::loadGLB(q.at("in").get<std::string>());
        const ForgeMesh fm = sc.mergedMesh(q.value("mesh", ""));
        MeshAnalyzeOptions opts;
        opts.thinWallThresholdMm = q.value("thin_mm", 2.0);
        opts.sharpAngleDeg = q.value("sharp_deg", 35.0);
        opts.overhangDeg = q.value("overhang_deg", 45.0);
        return analyzeForgeMesh(fm, opts, q.value("pictures", ""));
    }
    if (cmd == "sculpt" && q.contains("from_sheet")) {
        const std::string vPath = q.at("from_sheet").get<std::string>();
        const J viewsDoc = loadJsonFile(vPath);
        SheetSculptOptions opts;
        opts.targetMm = q.value("target_mm", 4.2);
        opts.falloffMm = q.value("falloff_mm", 4.0);
        opts.detailMm = q.value("detail_mm", 2.8);
        opts.edgeThreshold = q.value("edge_threshold", 0.065);
        if (q.contains("meshes") && q["meshes"].is_array()) {
            for (const auto& m : q["meshes"]) opts.meshes.push_back(m.get<std::string>());
        } else if (q.contains("mesh") && !q["mesh"].get<std::string>().empty()) {
            opts.meshes.push_back(q["mesh"].get<std::string>());
        }
        opts.pictureDir = q.value("pictures", "");
        return sculptGLBFromSheet(q.at("in").get<std::string>(),
                                  viewsDoc,
                                  fs::path(vPath).parent_path().string(),
                                  q.at("out").get<std::string>(),
                                  opts);
    }
    if (cmd == "bake") {
        BakeSuiteOptions opts;
        opts.highGlb = q.at("high").get<std::string>();
        opts.cageGlb = q.value("cage", "");
        if (q.contains("maps")) {
            if (q["maps"].is_array()) {
                opts.maps.clear();
                for (const auto& m : q["maps"]) opts.maps.push_back(m.get<std::string>());
            } else if (q["maps"].is_string()) {
                opts.maps = parseCsvStrings(q["maps"].get<std::string>());
            }
        }
        opts.resolution = q.value("size", 1024);
        opts.marginPx = q.value("margin_px", 16);
        opts.aoSamples = q.value("ao_samples", 24);
        opts.cageExtrudeMm = q.value("cage_extrude_mm", 12.0);
        opts.maxRayDistMm = q.value("max_ray_mm", 35.0);
        opts.meshName = q.value("mesh", "");
        opts.outDir = q.value("out_dir", q.value("pictures", ""));
        J rep = bakeMapsSelectedToActive(q.at("in").get<std::string>(), q.at("out").get<std::string>(), opts);
        if (q.contains("max_miss_pct")) {
            const double maxMiss = q["max_miss_pct"].get<double>();
            if (rep.value("ray_misses_pct", 0.0) > maxMiss) {
                rep["ok"] = false;
                rep["gate_failed"] = "ray_misses_pct exceeded max_miss_pct";
            }
        }
        return rep;
    }
    if (cmd == "data_transfer") {
        DataTransferOptions opts;
        opts.mode = q.value("mode", "nearest_surface");
        if (q.contains("attributes")) {
            if (q["attributes"].is_array()) {
                opts.attributes.clear();
                for (const auto& a : q["attributes"]) opts.attributes.push_back(a.get<std::string>());
            } else if (q["attributes"].is_string()) {
                opts.attributes = parseCsvStrings(q["attributes"].get<std::string>());
            }
        }
        opts.maxDistanceMm = q.value("max_distance_mm", 50.0);
        opts.blend = q.value("blend", 1.0);
        opts.region = q.value("region", "");
        opts.targetMesh = q.value("mesh", "");
        opts.sourceMesh = q.value("source_mesh", "");
        opts.pictureDir = q.value("pictures", "");
        return transferMeshDataGLB(q.at("in").get<std::string>(),
                                   q.at("from_glb").get<std::string>(),
                                   q.at("out").get<std::string>(),
                                   opts);
    }
    if (cmd == "line_art") {
        LineArtOptions opts;
        opts.creaseAngleDeg = q.value("crease_deg", 34.0);
        opts.tolerancePx = q.value("tolerance_px", 6.0);
        opts.edgeThreshold = q.value("edge_threshold", 0.07);
        opts.includeSilhouettes = q.value("silhouettes", true);
        opts.includeCreases = q.value("creases", true);
        opts.includeMaterialBorders = q.value("material_borders", true);
        opts.includeIntersections = q.value("intersections", true);
        opts.outDir = q.value("out_dir", q.value("pictures", ""));
        J viewsDoc = J::object();
        std::string viewsDir;
        if (q.contains("views_path") && !q["views_path"].get<std::string>().empty()) {
            const std::string vp = q["views_path"].get<std::string>();
            viewsDoc = loadJsonFile(vp);
            viewsDir = fs::path(vp).parent_path().string();
        }
        J rep = renderAndGradeLineArt(q.at("in").get<std::string>(), viewsDoc, viewsDir, opts);
        if (q.contains("max_chamfer_px")) {
            const double maxC = q["max_chamfer_px"].get<double>();
            if (!rep.value("graded", false) || !rep.contains("symmetric_chamfer_px") || rep["symmetric_chamfer_px"].is_null()) {
                rep["ok"] = false;
                rep["gate_failed"] = "ungraded: max_chamfer_px requested without a reference image (pass --views VIEWS.json)";
            } else if (rep["symmetric_chamfer_px"].get<double>() > maxC) {
                rep["ok"] = false;
                rep["gate_failed"] = "symmetric_chamfer_px exceeded max_chamfer_px";
            }
        }
        return rep;
    }
    if (cmd == "weights") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        J rep;
        if (q.value("heat", false) || q.value("op", "") == "heat") {
            BoneHeatOptions opts;
            opts.mirrorX = q.value("mirror_x", true);
            opts.forceHeat = q.value("force_heat", false);
            opts.heatStrength = q.value("strength", 1.0);
            opts.maxInfluences = q.value("max_influences", 4);
            opts.cleanThreshold = q.value("threshold", 0.005);
            opts.postSmoothRings = q.value("rings", 2);
            opts.meshName = q.value("mesh", "");
            opts.pictureDir = q.value("pictures", "");
            rep = computeBoneHeatWeightsGLB(inPath, staged, opts);
        } else {
            WeightEditOptions opts;
            opts.op = q.value("op", "normalize");
            opts.region = q.value("region", "");
            opts.meshName = q.value("mesh", "");
            opts.jointName = q.value("joint", "");
            opts.targetGlb = q.value("from_glb", q.value("target", ""));
            opts.maxInfluences = q.value("max_influences", 4);
            opts.threshold = q.value("threshold", 0.01);
            opts.rings = q.value("rings", 3);
            opts.strength = q.value("strength", 0.65);
            opts.minDistMm = q.value("min_mm", 5.0);
            opts.maxDistMm = q.value("max_mm", 80.0);
            opts.axis = q.value("axis", "y");
            opts.fromM = q.value("from_m", 0.0);
            opts.toM = q.value("to_m", 1.0);
            opts.pictureDir = q.value("pictures", "");
            rep = applyWeightEditOpGLB(inPath, staged, opts);
        }
        if (q.contains("max_stretch")) {
            const double maxS = q["max_stretch"].get<double>();
            if (rep.value("stretch_99th_after", 1.0) > maxS) {
                rep["ok"] = false;
                rep["gate_failed"] = "stretch_99th_after exceeded max_stretch";
            }
        }
        if (q.contains("max_unweighted")) {
            const size_t maxU = q["max_unweighted"].get<size_t>();
            if (rep.value("unweighted_vertices", size_t(0)) > maxU) {
                rep["ok"] = false;
                rep["gate_failed"] = "unweighted_vertices exceeded max_unweighted";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "constraints") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        RigConstraintsOptions opts;
        opts.bakeToKeys = q.value("bake", true);
        opts.pictureDir = q.value("pictures", "");
        if (q.contains("constraints") && q["constraints"].is_array()) {
            opts.constraints = q["constraints"];
        } else if (q.contains("spec_path") && !q["spec_path"].get<std::string>().empty()) {
            const J sp = loadJsonFile(q["spec_path"].get<std::string>());
            opts.constraints = sp.is_array() ? sp : sp.value("constraints", J::array());
        } else if (q.contains("constraint_type") || q.contains("type")) {
            J cObj = {
                {"type", q.value("constraint_type", q.value("type", "copy_rotation"))},
                {"bone", q.value("bone", "")},
                {"influence", q.value("influence", 1.0)},
            };
            if (q.contains("target")) cObj["target"] = q["target"];
            if (q.contains("target_pos")) cObj["target_pos"] = q["target_pos"];
            if (q.contains("pole_pos")) cObj["pole_pos"] = q["pole_pos"];
            if (q.contains("chain_length")) cObj["chain_length"] = q["chain_length"];
            if (q.contains("axes")) cObj["axes"] = q["axes"];
            if (q.contains("track_axis")) cObj["track_axis"] = q["track_axis"];
            if (q.contains("min_deg")) cObj["min_deg"] = q["min_deg"];
            if (q.contains("max_deg")) cObj["max_deg"] = q["max_deg"];
            if (q.contains("scale")) cObj["scale"] = q["scale"];
            opts.constraints.push_back(cObj);
        }
        J rep = applyRigConstraintsGLB(inPath, staged, opts);
        if (q.contains("max_error_mm")) {
            const double maxErr = q["max_error_mm"].get<double>();
            if (rep.value("max_error_mm", 0.0) > maxErr) {
                rep["ok"] = false;
                rep["gate_failed"] = "max_error_mm exceeded limit";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "corrective_shapes") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        CorrectiveShapesOptions opts;
        opts.bendAngleDeg = q.value("bend_deg", 75.0);
        opts.deltaThresholdMm = q.value("delta_mm", 0.4);
        opts.deltaMushIterations = q.value("iterations", 14);
        if (q.contains("joints")) {
            if (q["joints"].is_array()) {
                for (const auto& jn : q["joints"]) opts.joints.push_back(jn.get<std::string>());
            } else if (q["joints"].is_string()) {
                opts.joints = parseCsvStrings(q["joints"].get<std::string>());
            }
        }
        opts.pictureDir = q.value("pictures", "");
        J rep = buildCorrectiveShapesGLB(inPath, staged, opts);
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "rig_template") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        RigTemplateOptions opts;
        opts.archetype = q.value("archetype", "human");
        opts.includeFingers = q.value("include_fingers", true);
        opts.includeTwistBones = q.value("include_twist", true);
        opts.includeJaw = q.value("include_jaw", true);
        opts.useHeatWeights = q.value("use_heat", true);
        if (q.contains("guides") && q["guides"].is_object()) {
            opts.guides = q["guides"];
        } else if (q.contains("guides_path") && !q["guides_path"].get<std::string>().empty()) {
            opts.guides = loadJsonFile(q["guides_path"].get<std::string>());
        }
        opts.pictureDir = q.value("pictures", "");
        J rep = buildTemplateRigGLB(inPath, staged, opts);
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "skeleton") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        SkeletonEditOptions opts;
        opts.op = q.value("op", "roll");
        opts.boneName = q.value("bone", q.value("joint", ""));
        opts.cuts = q.value("cuts", 1);
        opts.bendAxis = q.value("bend_axis", q.value("axis", "x"));
        opts.pictureDir = q.value("pictures", "");
        J rep = editSkeletonGLB(inPath, staged, opts);
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "curves") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        ClipCurvesOptions opts;
        opts.clipName = q.value("clip", "");
        opts.rotToleranceDeg = q.value("rot_deg", 0.75);
        opts.posToleranceMm = q.value("pos_mm", 1.5);
        opts.exportCurvesPath = q.value("export_curves", "");
        opts.pictureDir = q.value("pictures", "");
        if (q.contains("edits") && q["edits"].is_array()) {
            opts.edits = q["edits"];
        }
        if (q.value("hold_s", 0.0) > 0.0) {
            opts.edits.push_back({{"op", "hold"},
                                  {"at_s", q.value("hold_at", 0.0)},
                                  {"hold_s", q.value("hold_s", 0.0)}});
        }
        if (std::fabs(q.value("scale_time", 1.0) - 1.0) > 1e-6) {
            opts.edits.push_back({{"op", "scale_time"}, {"factor", q.value("scale_time", 1.0)}});
        }
        J rep = fitAndEditClipCurvesGLB(inPath, staged, opts);
        if (q.contains("max_error_deg")) {
            const double maxErr = q["max_error_deg"].get<double>();
            if (rep.value("max_rot_fit_error_deg", 0.0) > maxErr) {
                rep["ok"] = false;
                rep["gate_failed"] = "max_rot_fit_error_deg exceeded max_error_deg";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "clip_filter") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        ClipFilterOptions opts;
        opts.op = q.value("op", "butterworth");
        opts.clipName = q.value("clip", "");
        opts.jointGroup = q.value("group", "all");
        opts.cutoffHz = q.value("cutoff_hz", 6.5);
        opts.toleranceDeg = q.value("tolerance_deg", 0.8);
        opts.factor = q.value("factor", q.value("strength", 0.5));
        opts.frameIndex = q.value("frame", -1);
        opts.lockFeet = q.value("lock_feet", true);
        opts.pictureDir = q.value("pictures", "");
        J rep = filterAnimationClipGLB(inPath, staged, opts);
        if (q.contains("max_pop_deg")) {
            const double maxP = q["max_pop_deg"].get<double>();
            if (rep.value("max_angular_jump_after_deg", 0.0) > maxP) {
                rep["ok"] = false;
                rep["gate_failed"] = "max_angular_jump_after_deg exceeded max_pop_deg";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "layers") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        NlaLayerOptions opts;
        opts.baseClip = q.value("base", q.value("clip", ""));
        opts.addGlb = q.value("add_glb", "");
        opts.addClip = q.value("add_clip", "");
        if (q.contains("add") && q["add"].is_string()) {
            const std::string av = q["add"].get<std::string>();
            if (fs::exists(av)) opts.addGlb = av;
            else opts.addClip = av;
        }
        opts.outputClipName = q.value("out_clip", "layered_motion");
        opts.mask = q.value("mask", "upper_body");
        opts.mode = q.value("mode", "replace");
        opts.weight = q.value("weight", 1.0);
        opts.startSeconds = q.value("start_s", 0.0);
        opts.timeScale = q.value("time_scale", 1.0);
        opts.blendInSeconds = q.value("blend_in_s", q.value("blend_s", 0.12));
        opts.blendOutSeconds = q.value("blend_out_s", q.value("blend_s", 0.12));
        opts.lockStiffSpine = q.value("lock_spine", true);
        opts.preserveFootPlant = q.value("lock_feet", true);
        if (q.contains("strips") && q["strips"].is_array()) opts.strips = q["strips"];
        opts.pictureDir = q.value("pictures", "");
        J rep = blendNlaClipLayersGLB(inPath, staged, opts);
        if (q.contains("max_slip_mm")) {
            const double maxS = q["max_slip_mm"].get<double>();
            if (rep.value("foot_slip_after_mm", 0.0) > maxS) {
                rep["ok"] = false;
                rep["gate_failed"] = "foot_slip_after_mm exceeded max_slip_mm";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "mirror_clip") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        MirrorClipOptions opts;
        opts.clipName = q.value("clip", "");
        opts.outputClipName = q.value("out_clip", "");
        opts.replaceClip = q.value("replace", false);
        opts.pictureDir = q.value("pictures", "");
        J rep = mirrorAnimationClipGLB(inPath, staged, opts);
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "pose_library") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.value("out", "");
        const std::string staged = outPath.empty() ? "" : (outPath + ".staged.glb");
        if (!outPath.empty()) {
            if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        }
        PoseLibraryOptions opts;
        opts.op = q.value("op", "save");
        opts.libraryPath = q.value("library", "");
        opts.poseName = q.value("pose", q.value("name", "hero_pose"));
        opts.clipName = q.value("clip", "");
        opts.timeSeconds = q.value("time_s", 0.0);
        opts.weight = q.value("weight", 1.0);
        opts.mask = q.value("mask", "all");
        opts.mirrored = q.value("mirrored", false);
        opts.exportPoseKeyPath = q.value("export_key", "");
        opts.pictureDir = q.value("pictures", "");
        J rep = managePoseLibraryGLB(inPath, staged, opts);
        if (!staged.empty()) {
            if (rep.value("ok", true) && fs::exists(staged)) {
                forge::renameReplacing(staged, outPath);
                rep["output"] = outPath;
            } else if (fs::exists(staged)) {
                fs::remove(staged);
            }
        }
        return rep;
    }
    if (cmd == "xpbd") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        XpbdClothOptions opts;
        opts.clipName = q.value("clip", "");
        if (q.contains("cloth")) {
            if (q["cloth"].is_array()) {
                for (const auto& cm : q["cloth"]) opts.clothMeshes.push_back(cm.get<std::string>());
            } else if (q["cloth"].is_string() && !q["cloth"].get<std::string>().empty()) {
                opts.clothMeshes = parseCsvStrings(q["cloth"].get<std::string>());
            }
        }
        opts.stretchCompliance = q.value("compliance", 1e-5);
        opts.shearCompliance = q.value("shear_compliance", 2e-4);
        opts.bendCompliance = q.value("bend", 3e-3);
        opts.damping = q.value("damping", 0.16);
        opts.pinBandFraction = q.value("pin_fraction", 0.15);
        opts.collisionMarginMm = q.value("margin_mm", 7.5);
        opts.substeps = q.value("substeps", 8);
        opts.solverIterations = q.value("iterations", 8);
        opts.boneCols = q.value("cols", 3);
        opts.boneRows = q.value("rows", 4);
        opts.vertexCacheDir = q.value("vertex_cache", "");
        opts.videoPath = q.value("video", "");
        opts.pictureDir = q.value("pictures", "");
        if (q.contains("wind") && q["wind"].is_array() && q["wind"].size() >= 3) {
            opts.wind = {q["wind"][0].get<double>(), q["wind"][1].get<double>(), q["wind"][2].get<double>()};
        }
        J rep = simulateXpbdClothClipGLB(inPath, staged, opts);
        if (q.contains("max_penetrations")) {
            const size_t maxP = q["max_penetrations"].get<size_t>();
            if (rep.value("body_penetrations", size_t(0)) > maxP) {
                rep["ok"] = false;
                rep["gate_failed"] = "body_penetrations exceeded max_penetrations";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "hair") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        HairRodsOptions opts;
        opts.attachBone = q.value("bone", q.value("joint", "Head"));
        opts.region = q.value("region", "");
        opts.guideCount = q.value("guides", 18);
        opts.childrenPerGuide = q.value("children", 4);
        opts.segments = q.value("segments", 6);
        opts.lengthM = q.value("length_m", 0.22);
        opts.widthMm = q.value("width_mm", 9.0);
        opts.clump = q.value("clump", 0.45);
        opts.puff = q.value("puff", 0.18);
        opts.curlRadiusMm = q.value("curl_mm", 0.0);
        opts.simulateDynamics = q.value("dynamics", true);
        opts.stiffness = q.value("stiffness", 0.55);
        opts.damping = q.value("damping", 0.20);
        opts.mode = q.value("mode", "cards");
        opts.viewsPath = q.value("views_path", "");
        opts.strandsOutPath = q.value("strands_out", "");
        opts.pictureDir = q.value("pictures", "");
        if (q.contains("comb") && q["comb"].is_array() && q["comb"].size() >= 3) {
            opts.combDir = {q["comb"][0].get<double>(), q["comb"][1].get<double>(), q["comb"][2].get<double>()};
        }
        J rep = buildAndSimulateHairGLB(inPath, staged, opts);
        if (q.contains("max_penetrations")) {
            const size_t maxP = q["max_penetrations"].get<size_t>();
            if (rep.value("head_penetrations", size_t(0)) > maxP) {
                rep["ok"] = false;
                rep["gate_failed"] = "head_penetrations exceeded max_penetrations";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "bake_sim") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        BakeSimOptions opts;
        opts.mode = q.value("mode", "bones");
        opts.clipName = q.value("clip", "");
        opts.fps = q.value("fps", 30.0);
        opts.maxTriangles = q.value("triangles", 4000);
        opts.cacheDir = q.value("cache_dir", "");
        opts.pictureDir = q.value("pictures", "");
        if (opts.mode == "vat") {
            J rep = bakeSimulationToKeysOrVatGLB(inPath, outPath, opts);
            if (q.contains("max_decode_mm")) {
                const double maxD = q["max_decode_mm"].get<double>();
                if (rep.value("max_decode_error_mm", 0.0) > maxD) {
                    rep["ok"] = false;
                    rep["gate_failed"] = "max_decode_error_mm exceeded max_decode_mm";
                }
            }
            return rep;
        }
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        J rep = bakeSimulationToKeysOrVatGLB(inPath, staged, opts);
        if (q.contains("max_decode_mm")) {
            const double maxD = q["max_decode_mm"].get<double>();
            if (rep.value("max_decode_error_mm", 0.0) > maxD) {
                rep["ok"] = false;
                rep["gate_failed"] = "max_decode_error_mm exceeded max_decode_mm";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "scatter") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        ScatterOptions opts;
        opts.protoGlb = q.at("proto").get<std::string>();
        opts.mode = q.value("mode", "surface");
        opts.targetMesh = q.value("mesh", "");
        opts.region = q.value("region", "");
        opts.densityAttr = q.value("density_attr", "");
        opts.proximityGlb = q.value("proximity", "");
        opts.proximityMaxMm = q.value("proximity_mm", 60.0);
        opts.blurRings = q.value("blur_rings", 0);
        opts.minSpacingMm = q.value("spacing_mm", 25.0);
        opts.maxCount = q.value("count", 500);
        opts.maxSlopeDeg = q.value("slope_deg", 180.0);
        opts.alignToNormal = q.value("align_normal", true);
        opts.randomYaw = q.value("random_yaw", true);
        opts.tiltJitterDeg = q.value("tilt_deg", 4.0);
        opts.scaleMin = q.value("scale_min", 0.85);
        opts.scaleMax = q.value("scale_max", 1.15);
        opts.normalOffsetMm = q.value("offset_mm", 0.0);
        opts.seed = uint32_t(q.value("seed", 42));
        opts.realizeInstances = q.value("realize", false);
        opts.pictureDir = q.value("pictures", "");
        J rep = scatterInstancesGLB(inPath, staged, opts);
        if (q.contains("max_overlaps")) {
            const size_t maxO = q["max_overlaps"].get<size_t>();
            if (rep.value("overlap_count", size_t(0)) > maxO) {
                rep["ok"] = false;
                rep["gate_failed"] = "overlap_count exceeded max_overlaps";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "sdf") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        SdfGridOptions opts;
        opts.op = q.value("op", "union");
        opts.secondGlb = q.value("with_glb", q.value("target", ""));
        opts.voxelMm = q.value("voxel_mm", 4.5);
        opts.smoothMm = q.value("smooth_mm", 5.0);
        opts.offsetMm = q.value("offset_mm", 2.0);
        opts.smoothIterations = q.value("iterations", 3);
        opts.pictureDir = q.value("pictures", "");
        J rep = applySdfGridOpGLB(inPath, staged, opts);
        if (q.contains("max_thin_loss_pct")) {
            const double maxL = q["max_thin_loss_pct"].get<double>();
            if (rep.value("thin_feature_loss_pct", 0.0) > maxL) {
                rep["ok"] = false;
                rep["gate_failed"] = "thin_feature_loss_pct exceeded max_thin_loss_pct";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "export_mesh") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string ext = fs::path(outPath).extension().string();
        const std::string staged = outPath + ".staged" + (ext.empty() ? ".fbx" : ext);
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        ExportSceneOptions opts;
        opts.format = q.value("format", "");
        opts.sampleFps = q.value("fps", 30.0);
        opts.exportAnimations = q.value("export_anims", true);
        opts.verifyRoundTrip = q.value("verify", true);
        opts.pictureDir = q.value("pictures", "");
        J rep = exportSceneFromGLB(inPath, staged, opts);
        if (q.contains("max_joint_error_mm")) {
            const double maxE = q["max_joint_error_mm"].get<double>();
            if (rep.value("max_joint_pos_error_mm", 0.0) > maxE) {
                rep["ok"] = false;
                rep["gate_failed"] = "max_joint_pos_error_mm exceeded max_joint_error_mm";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "import_mesh") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.glb";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        ImportMeshOptions opts;
        opts.scale = q.value("scale", 1.0);
        opts.flipYZ = q.value("flip_yz", false);
        opts.svgTargetWidthM = q.value("width_m", 0.40);
        opts.svgExtrudeDepthM = q.value("depth_m", 0.04);
        opts.svgToleranceMm = q.value("tol_mm", 0.5);
        opts.exportProfileJson = q.value("export_profile", "");
        opts.pictureDir = q.value("pictures", "");
        J rep = importExternalMeshToGLB(inPath, staged, opts);
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }
    if (cmd == "render") {
        const std::string inPath = q.at("in").get<std::string>();
        const std::string outPath = q.at("out").get<std::string>();
        const std::string staged = outPath + ".staged.png";
        if (const auto parent = fs::path(outPath).parent_path(); !parent.empty()) fs::create_directories(parent);
        PathTraceOptions opts;
        opts.width = q.value("width", 960);
        opts.height = q.value("height", 1080);
        opts.samples = q.value("samples", 64);
        opts.maxBounces = q.value("bounces", 4);
        opts.yawDeg = q.value("yaw_deg", 28.0);
        opts.pitchDeg = q.value("pitch_deg", 10.0);
        opts.fovDeg = q.value("fov_deg", 32.0);
        opts.clipIndex = q.value("clip_index", -1);
        opts.clipTimeSeconds = q.value("time_s", 0.0);
        opts.groundCatcher = q.value("ground", true);
        opts.denoise = q.value("denoise", true);
        opts.orthographic = q.value("orthographic", false);
        opts.exrPath = q.value("exr", "");
        opts.exrBits = q.value("exr_bits", 16);
        opts.pictureDir = q.value("pictures", "");
        opts.style = q.value("style", std::string("pbr"));
        opts.celBands = q.value("cel_bands", 3);
        opts.celOutlinePx = q.value("cel_outline_px", 1.5);
        opts.transparentBg = q.value("transparent_bg", false);
        J rep = renderPathTracedGLB(inPath, staged, opts);
        if (q.contains("max_noise")) {
            const double maxN = q["max_noise"].get<double>();
            if (rep.value("noise_estimate", 1.0) > maxN) {
                rep["ok"] = false;
                rep["gate_failed"] = "noise_estimate exceeded max_noise";
            }
        }
        if (rep.value("ok", true)) {
            forge::renameReplacing(staged, outPath);
            rep["output"] = outPath;
        } else if (fs::exists(staged)) {
            fs::remove(staged);
        }
        return rep;
    }

    // Scene-editing commands (`in`, `out`, optional `mesh`)
    ForgeScene sc = ForgeScene::loadGLB(q.at("in").get<std::string>());
    ForgeSceneLayer& layer = pickTargetLayer(sc, q.value("mesh", ""));
    const std::string outPath = q.at("out").get<std::string>();
    const std::string picDir = q.value("pictures", "");
    J rep;

    if (cmd == "mesh_select") {
        J viewsDoc = q.contains("views_path") ? loadJsonFile(q["views_path"].get<std::string>()) : J::object();
        std::string viewsDir = q.contains("views_path") ? fs::path(q["views_path"].get<std::string>()).parent_path().string() : "";
        rep = selectMeshRegion(layer.mesh, q, sc.gltfJson, viewsDoc, viewsDir, q.value("picture", ""));
        layer.mesh.modified = true;
    } else if (cmd == "mesh_ops") {
        J viewsDoc = q.contains("views_path") ? loadJsonFile(q["views_path"].get<std::string>()) : J::object();
        std::string viewsDir = q.contains("views_path") ? fs::path(q["views_path"].get<std::string>()).parent_path().string() : "";
        if (!picDir.empty()) {
            fs::create_directories(picDir);
            renderForgeMeshReviewPNG(layer.mesh, (fs::path(picDir) / "mesh-ops-before.png").string());
        }
        rep = applyMeshTopologyOp(layer.mesh, q.at("op").get<std::string>(), q, viewsDoc, viewsDir);
        if (!picDir.empty()) {
            renderForgeMeshReviewPNG(layer.mesh, (fs::path(picDir) / "mesh-ops-after.png").string());
        }
    } else if (cmd == "mesh_clean") {
        MeshCleanOptions opts;
        opts.weldMm = q.value("weld_mm", 0.05);
        opts.minIslandFaces = q.value("min_island_faces", 0);
        opts.maxHoleEdges = q.value("fill_holes", 16);
        rep = cleanForgeMesh(layer.mesh, opts, picDir);
    } else if (cmd == "remesh") {
        if (q.contains("voxel_mm")) {
            VoxelRemeshOptions opts;
            opts.voxelMm = q.at("voxel_mm").get<double>();
            opts.smoothIterations = q.value("smooth_iterations", 2);
            rep = voxelRemesh(layer.mesh, opts, picDir);
        } else {
            QuadRemeshOptions opts;
            opts.targetEdgeMm = q.value("quad_mm", 14.0);
            opts.targetQuads = q.value("quads", 0);
            opts.relaxIterations = q.value("relax", 6);
            opts.alignToJoints = q.value("align_to_joints", true);
            rep = quadRemesh(layer.mesh, opts, sc.gltfJson, picDir);
        }
        if (q.contains("max_deviation_mm")) {
            const double maxAllow = q["max_deviation_mm"].get<double>();
            if (rep.value("hausdorff_max_mm", 0.0) > maxAllow) {
                rep["ok"] = false;
                rep["gate_failed"] = "hausdorff_max_mm exceeded max_deviation_mm";
            }
        }
    } else if (cmd == "subdivide") {
        SubdivideSmoothOptions opts;
        opts.levels = q.value("levels", 1);
        opts.scheme = q.value("scheme", "catmull-clark");
        opts.defaultCrease = q.value("crease", 0.0);
        opts.creaseRegion = q.value("crease_region", "");
        opts.multiresStoreBase = q.value("multires", false);
        rep = subdivideSmooth(layer.mesh, opts, picDir);
    } else if (cmd == "bevel") {
        BevelOptions opts;
        opts.region = q.value("region", "");
        opts.minAngleDeg = q.value("angle_deg", 32.0);
        opts.widthMm = q.value("width_mm", 2.5);
        opts.segments = q.value("segments", 2);
        opts.profile = q.value("profile", 0.5);
        opts.clampOverlap = q.value("clamp_overlap", true);
        opts.hardenNormals = q.value("harden_normals", true);
        rep = bevelEdges(layer.mesh, opts, picDir);
    } else if (cmd == "solidify") {
        SolidifyOptions opts;
        opts.thicknessMm = q.value("thickness_mm", 3.0);
        opts.offset = q.value("offset", -1.0);
        opts.evenThickness = q.value("even_thickness", true);
        opts.fillRim = q.value("fill_rim", true);
        opts.region = q.value("region", "");
        rep = solidifyMesh(layer.mesh, opts, picDir);
    } else if (cmd == "shrinkwrap") {
        ShrinkwrapOptions opts;
        opts.mode = q.value("mode", "nearest_surface");
        opts.offsetMm = q.value("offset_mm", 0.5);
        opts.keepAboveSurface = q.value("keep_above", true);
        opts.region = q.value("region", "");
        const std::string tgtStr = q.at("target").get<std::string>();
        if (const auto* inScene = sc.findLayer(tgtStr)) {
            const ForgeMesh tgtCopy = inScene->mesh;
            rep = shrinkwrapMesh(layer.mesh, tgtCopy, opts, picDir);
        } else {
            const ForgeScene tsc = ForgeScene::loadGLB(tgtStr);
            rep = shrinkwrapMesh(layer.mesh, tsc.mergedMesh(), opts, picDir);
        }
    } else if (cmd == "weld") {
        WeldOptions opts;
        opts.distanceMm = q.value("distance_mm", 0.1);
        opts.boundaryOnly = q.value("boundary_only", false);
        opts.region = q.value("region", "");
        rep = weldMesh(layer.mesh, opts, picDir);
    } else if (cmd == "smooth") {
        SmoothOptions opts;
        opts.iterations = q.value("iterations", 10);
        opts.lambda = q.value("lambda", 0.5);
        opts.preserveVolume = q.value("preserve_volume", true);
        opts.region = q.value("region", "");
        rep = smoothMesh(layer.mesh, opts, picDir);
    } else if (cmd == "deform") {
        DeformOptions opts;
        opts.mode = q.value("mode", "lattice");
        opts.spec = q.value("spec", J::object());
        std::optional<ForgeMesh> rT, pT;
        if (q.contains("rest_target") && q.contains("posed_target")) {
            rT = ForgeScene::loadGLB(q["rest_target"].get<std::string>()).mergedMesh();
            pT = ForgeScene::loadGLB(q["posed_target"].get<std::string>()).mergedMesh();
            opts.restTarget = &(*rT);
            opts.posedTarget = &(*pT);
        }
        rep = deformMesh(layer.mesh, opts, picDir);
    } else if (cmd == "sculpt") {
        SculptGoalOptions opts;
        opts.op = q.value("op", "raise");
        opts.region = q.value("region", "");
        opts.view = q.value("view", "");
        opts.targetMm = q.value("target_mm", 3.5);
        opts.falloffMm = q.value("falloff_mm", 8.0);
        opts.pinchRatio = q.value("pinch_ratio", 0.45);
        opts.bendDeg = q.value("bend_deg", 25.0);
        opts.maskMode = q.value("mask_mode", "cavity");
        if (q.contains("detail_mm")) {
            opts.refineEdges = true;
            opts.refineDetailMm = q["detail_mm"].get<double>();
        }
        if (q.contains("move_m") && q["move_m"].is_array() && q["move_m"].size() >= 3) {
            opts.moveDeltaM = {q["move_m"][0].get<double>(), q["move_m"][1].get<double>(), q["move_m"][2].get<double>()};
        }
        if (q.contains("along_3d") && q["along_3d"].is_array()) {
            for (const auto& pt : q["along_3d"]) {
                if (pt.is_array() && pt.size() >= 3)
                    opts.along3D.push_back({pt[0].get<double>(), pt[1].get<double>(), pt[2].get<double>()});
            }
        }
        if (q.contains("line_px") && q["line_px"].is_array()) {
            for (const auto& pt : q["line_px"]) {
                if (pt.is_array() && pt.size() >= 2)
                    opts.linePx.push_back({pt[0].get<double>(), pt[1].get<double>()});
            }
        }
        if (q.contains("outline") && q["outline"].is_array()) {
            for (const auto& pt : q["outline"]) {
                if (pt.is_array() && pt.size() >= 2)
                    opts.outlinePx.push_back({pt[0].get<double>(), pt[1].get<double>()});
            }
        }
        opts.pictureDir = picDir;
        J viewsDoc = q.contains("views_path") ? loadJsonFile(q["views_path"].get<std::string>()) : J::object();
        std::string viewsDir = q.contains("views_path") ? fs::path(q["views_path"].get<std::string>()).parent_path().string() : "";
        rep = applySculptGoal(layer.mesh, opts, viewsDoc, viewsDir);
    } else if (cmd == "uv_seams") {
        UVSeamOptions opts;
        opts.sharpAngleDeg = q.value("angle_deg", 58.0);
        opts.preferHiddenSides = q.value("hidden_bias", true);
        opts.clearExisting = q.value("clear_existing", false);
        if (q.contains("plan_path") && !q["plan_path"].get<std::string>().empty()) {
            opts.planDoc = loadJsonFile(q["plan_path"].get<std::string>());
        }
        if (q.contains("views_path") && !q["views_path"].get<std::string>().empty()) {
            const std::string vp = q["views_path"].get<std::string>();
            opts.viewsDoc = loadJsonFile(vp);
            opts.viewsBaseDir = fs::path(vp).parent_path().string();
        }
        opts.pictureDir = picDir;
        rep = markUVSeams(layer.mesh, opts);
    } else if (cmd == "unwrap") {
        UVUnwrapOptions opts;
        opts.method = q.value("method", "slim");
        opts.slimIterations = q.value("iterations", 8);
        opts.autoMarkSeamsIfClosed = q.value("auto_seams", true);
        opts.margin = q.value("margin", 0.01);
        opts.minIslandFaces = q.value("min_island_faces", 12);
        opts.pictureDir = picDir;
        rep = unwrapForgeMesh(layer.mesh, opts);
        if (q.contains("max_stretch")) {
            const double maxS = q["max_stretch"].get<double>();
            if (rep.value("l2_stretch", 1.0) > maxS) {
                rep["ok"] = false;
                rep["gate_failed"] = "l2_stretch exceeded max_stretch";
            }
        }
    } else if (cmd == "uv_pack") {
        UVPackOptions opts;
        opts.resolution = q.value("size", 2048);
        opts.marginPx = q.value("margin_px", 8);
        opts.rotateIslands = q.value("rotate", true);
        opts.udimTiles = q.value("udim", 1);
        if (q.contains("density_weights") && q["density_weights"].is_object()) {
            for (const auto& [k, v] : q["density_weights"].items()) {
                opts.densityWeights[k] = v.get<double>();
            }
        }
        opts.pictureDir = picDir;
        rep = packUVIslands(layer.mesh, opts);
    } else if (cmd == "normals") {
        WeightedNormalsOptions opts;
        opts.mode = q.value("mode", "area_angle");
        opts.sharpAngleDeg = q.value("sharp_deg", q.value("angle_deg", 42.0));
        opts.sharpRegion = q.value("sharp_region", q.value("region", ""));
        opts.keepSharp = q.value("keep_sharp", true);
        if (q.contains("dir") && q["dir"].is_array() && q["dir"].size() >= 3) {
            opts.targetDir = {q["dir"][0].get<double>(), q["dir"][1].get<double>(), q["dir"][2].get<double>()};
        }
        opts.pictureDir = picDir;
        rep = computeWeightedCustomNormals(layer.mesh, opts);
    } else if (cmd == "dirt") {
        DirtPassOptions opts;
        opts.cavityStrength = q.value("cavity", 0.48);
        opts.edgeWear = q.value("wear", 0.22);
        opts.aoSamples = q.value("ao_samples", 16);
        opts.aoRadiusMm = q.value("ao_radius_mm", 65.0);
        opts.pictureDir = picDir;
        rep = applyDirtPass(layer.mesh, opts);
    }

    commitStagedSceneIfOk(sc, outPath, rep.value("ok", true));
    rep["output"] = outPath;
    return rep;
}

std::optional<int> blenderCliCommand(int argc, char** argv) {
    if (argc < 2) return std::nullopt;
    const std::string cmd = argv[1];
    static const std::vector<std::string> cliVerbs = {
        "mesh-roundtrip", "select",     "mesh-ops",          "mesh-edit",
        "mesh-clean",     "mesh-analyze", "remesh",          "subdivide",
        "bevel",          "solidify",   "shrinkwrap",        "weld",
        "smooth",         "corrective-smooth", "deform",     "skin-mesh",
        "sculpt",         "uv-seams",   "unwrap",            "uv-pack",
        "bake",           "normals",    "data-transfer",     "dirt",
        "line-art",       "weights",    "constraints",       "corrective-shapes",
        "rig-template",   "skeleton",   "curves",            "clip-filter",
        "layers",         "mirror-clip", "pose-library",     "xpbd",
        "hair",           "bake-sim",    "scatter",          "sdf",
        "export-mesh",    "import-mesh", "import-svg",       "render",
    };
    if (std::find(cliVerbs.begin(), cliVerbs.end(), cmd) == cliVerbs.end()) return std::nullopt;

    auto requireArgs = [&](int minCount, const std::string& usage) {
        if (argc < minCount) throw std::invalid_argument("usage: forge-ultimate " + usage);
    };
    auto nextArg = [&](int& i, const std::string& flag) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value after " + flag);
        return argv[++i];
    };

    J report;
    std::string reportPath;

    if (cmd == "mesh-roundtrip") {
        requireArgs(4, "mesh-roundtrip IN.glb OUT.glb [--report R.json]");
        const std::string inPath = argv[2], outPath = argv[3];
        for (int i = 4; i < argc; ++i) {
            const std::string f = argv[i];
            if (f == "--report") reportPath = nextArg(i, f);
            else throw std::invalid_argument("mesh-roundtrip: unknown flag " + f);
        }
        report = roundTripForgeSceneGLB(inPath, outPath);
    } else if (cmd == "mesh-analyze") {
        requireArgs(3, "mesh-analyze MODEL.glb [--mesh PART] [--thin-mm MM] [--sharp-deg DEG] [--overhang-deg DEG] [--strict] [--pictures DIR] [--report R.json]");
        const std::string inPath = argv[2];
        std::string meshName, picDir;
        MeshAnalyzeOptions opts;
        bool strict = false;
        for (int i = 3; i < argc; ++i) {
            const std::string f = argv[i];
            if (f == "--mesh") meshName = nextArg(i, f);
            else if (f == "--thin-mm") opts.thinWallThresholdMm = std::stod(nextArg(i, f));
            else if (f == "--sharp-deg") opts.sharpAngleDeg = std::stod(nextArg(i, f));
            else if (f == "--overhang-deg") opts.overhangDeg = std::stod(nextArg(i, f));
            else if (f == "--strict") strict = true;
            else if (f == "--pictures") picDir = nextArg(i, f);
            else if (f == "--report") reportPath = nextArg(i, f);
            else throw std::invalid_argument("mesh-analyze: unknown flag " + f);
        }
        const ForgeScene sc = ForgeScene::loadGLB(inPath);
        const ForgeMesh fm = sc.mergedMesh(meshName);
        report = analyzeForgeMesh(fm, opts, picDir);
        report["model"] = inPath;
        const bool cleanManifold = report["topology"].value("manifold", true) &&
                                   report.value("self_intersecting_faces", 0) == 0;
        report["clean_manifold"] = cleanManifold;
        report["ok"] = strict ? cleanManifold : true;
    } else if (cmd == "skin-mesh") {
        requireArgs(4, "skin-mesh SPEC.json OUT.glb [--subdivide N] [--radial N] [--no-rig] [--pictures DIR] [--report R.json]");
        const std::string specPath = argv[2], outPath = argv[3];
        SkinMeshOptions opts;
        for (int i = 4; i < argc; ++i) {
            const std::string f = argv[i];
            if (f == "--subdivide" || f == "--levels") opts.subdivideLevels = std::stoi(nextArg(i, f));
            else if (f == "--radial") opts.radialSegments = std::stoi(nextArg(i, f));
            else if (f == "--no-rig") opts.autoRig = false;
            else if (f == "--pictures") opts.pictureDir = nextArg(i, f);
            else if (f == "--report") reportPath = nextArg(i, f);
            else throw std::invalid_argument("skin-mesh: unknown flag " + f);
        }
        const J spec = loadJsonFile(specPath);
        report = buildSkinMesh(spec, outPath, opts);
    } else if (cmd == "corrective-smooth") {
        requireArgs(4, "corrective-smooth IN.glb OUT.glb [--iterations N] [--strength S] [--rings K] [--pictures DIR] [--report R.json]");
        const std::string inPath = argv[2], outPath = argv[3];
        DeltaMushOptions opts;
        for (int i = 4; i < argc; ++i) {
            const std::string f = argv[i];
            if (f == "--iterations") opts.iterations = std::stoi(nextArg(i, f));
            else if (f == "--strength") opts.strength = std::stod(nextArg(i, f));
            else if (f == "--rings") opts.weightSmoothRings = std::stoi(nextArg(i, f));
            else if (f == "--pictures") opts.pictureDir = nextArg(i, f);
            else if (f == "--report") reportPath = nextArg(i, f);
            else throw std::invalid_argument("corrective-smooth: unknown flag " + f);
        }
        report = correctiveSmoothGLB(inPath, outPath, opts);
    } else if (cmd == "line-art") {
        requireArgs(3, "line-art MODEL.glb [--views VIEWS.json] [--crease-deg DEG] [--tolerance-px PX] [--edge-threshold T] [--max-chamfer-px PX] [--out DIR] [--report R.json]");
        J req = {{"cmd", "line_art"}, {"in", std::string(argv[2])}};
        for (int i = 3; i < argc; ++i) {
            const std::string f = argv[i];
            if (f == "--views") req["views_path"] = nextArg(i, f);
            else if (f == "--crease-deg") req["crease_deg"] = std::stod(nextArg(i, f));
            else if (f == "--tolerance-px") req["tolerance_px"] = std::stod(nextArg(i, f));
            else if (f == "--edge-threshold") req["edge_threshold"] = std::stod(nextArg(i, f));
            else if (f == "--max-chamfer-px") req["max_chamfer_px"] = std::stod(nextArg(i, f));
            else if (f == "--no-silhouettes") req["silhouettes"] = false;
            else if (f == "--no-creases") req["creases"] = false;
            else if (f == "--no-material-borders") req["material_borders"] = false;
            else if (f == "--no-intersections") req["intersections"] = false;
            else if (f == "--out" || f == "--pictures") req["out_dir"] = nextArg(i, f);
            else if (f == "--report") reportPath = nextArg(i, f);
            else throw std::invalid_argument("line-art: unknown flag " + f);
        }
        const auto res = blenderSessionCommand(req);
        if (!res) throw std::runtime_error("failed to dispatch line-art");
        report = *res;
    } else {
        // All scene-modifying `IN.glb [OUT.glb] ...` commands
        const bool optionalOut = (cmd == "pose-library" && argc >= 4 && argv[3][0] == '-');
        requireArgs(optionalOut ? 3 : 4, cmd + " IN.glb OUT.glb [options]");
        const std::string inPath = argv[2];
        const std::string outPath = optionalOut ? "" : argv[3];
        int optStart = optionalOut ? 3 : 4;
        std::string mappedCmd = cmd;
        if (cmd == "select") mappedCmd = "mesh_select";
        else if (cmd == "mesh-ops" || cmd == "mesh-edit") mappedCmd = "mesh_ops";
        else if (cmd == "mesh-clean") mappedCmd = "mesh_clean";
        else if (cmd == "uv-seams") mappedCmd = "uv_seams";
        else if (cmd == "uv-pack") mappedCmd = "uv_pack";
        else if (cmd == "data-transfer") mappedCmd = "data_transfer";
        else if (cmd == "corrective-shapes") mappedCmd = "corrective_shapes";
        else if (cmd == "rig-template") mappedCmd = "rig_template";
        else if (cmd == "clip-filter") mappedCmd = "clip_filter";
        else if (cmd == "mirror-clip") mappedCmd = "mirror_clip";
        else if (cmd == "pose-library") mappedCmd = "pose_library";
        else if (cmd == "bake-sim") mappedCmd = "bake_sim";
        else if (cmd == "export-mesh") mappedCmd = "export_mesh";
        else if (cmd == "import-mesh" || cmd == "import-svg") mappedCmd = "import_mesh";
        J req = {{"cmd", mappedCmd},
                 {"in", inPath},
                 {"out", outPath}};

        for (int i = optStart; i < argc; ++i) {
            const std::string f = argv[i];
            bool matched = true; // the flag chain is split in three: MSVC limits else-if nesting depth
            if (f == "--report") reportPath = nextArg(i, f);
            else if (f == "--mesh") req["mesh"] = nextArg(i, f);
            else if (f == "--pictures") req["pictures"] = nextArg(i, f);
            else if (f == "--picture") req["picture"] = nextArg(i, f);
            else if (f == "--views") req["views_path"] = nextArg(i, f);
            else if (f == "--spec") {
                const std::string spPath = nextArg(i, f);
                if (cmd == "constraints") {
                    req["spec_path"] = spPath;
                } else {
                    const J sp = loadJsonFile(spPath);
                    if (cmd == "deform") req["spec"] = sp;
                    else for (auto& [k, v] : sp.items()) req[k] = v;
                }
            }
            // `select` flags
            else if (f == "--name") req["name"] = nextArg(i, f);
            else if (f == "--by") req["by"] = nextArg(i, f);
            else if (f == "--domain") req["domain"] = nextArg(i, f);
            else if (f == "--box") req["box"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--center") req["center"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--radius" || f == "--radius-m") {
                const double r = std::stod(nextArg(i, f));
                req["radius"] = r;
                req["radius_m"] = r;
            }
            else if (f == "--view") req["view"] = nextArg(i, f);
            else if (f == "--outline") {
                const auto vals = parseCsvDoubles(nextArg(i, f));
                J poly = J::array();
                for (size_t k = 0; k + 1 < vals.size(); k += 2) poly.push_back({vals[k], vals[k + 1]});
                req["outline"] = poly;
            } else if (f == "--material") req["material"] = nextArg(i, f);
            else if (f == "--attribute") req["attribute"] = nextArg(i, f);
            else if (f == "--min") req["min"] = std::stod(nextArg(i, f));
            else if (f == "--max") req["max"] = std::stod(nextArg(i, f));
            else if (f == "--angle-deg" || f == "--angle") {
                const double a = std::stod(nextArg(i, f));
                req["angle_deg"] = a;
                req["min_angle_deg"] = a;
                req["max_angle_deg"] = a;
            } else if (f == "--seed") req["seed"] = std::stoi(nextArg(i, f));
            else if (f == "--rings") req["rings"] = std::stoi(nextArg(i, f));
            else if (f == "--from") {
                const std::string v = nextArg(i, f);
                if (cmd == "data-transfer" || cmd == "weights") req["from_glb"] = v;
                else req["from"] = std::stoi(v);
            }
            else if (f == "--to") req["to"] = std::stoi(nextArg(i, f));
            else if (f == "--joint") req["joint"] = nextArg(i, f);
            // `mesh-ops` flags
            else if (f == "--op") req["op"] = nextArg(i, f);
            else if (f == "--region") req["region"] = nextArg(i, f);
            else if (f == "--distance-mm") {
                const double d = std::stod(nextArg(i, f));
                req["distance_mm"] = d;
            } else if (f == "--inset-mm") req["inset_mm"] = std::stod(nextArg(i, f));
            else if (f == "--depth-mm") req["depth_mm"] = std::stod(nextArg(i, f));
            else if (f == "--cuts") req["cuts"] = std::stoi(nextArg(i, f));
            else if (f == "--max-edges" || f == "--fill-holes") {
                const int m = std::stoi(nextArg(i, f));
                req["max_edges"] = m;
                req["fill_holes"] = m;
            } else if (f == "--axis") req["axis"] = nextArg(i, f);
            else if (f == "--plane") req["plane"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--ratio") req["ratio"] = std::stod(nextArg(i, f));
            // `mesh-clean` flags
            else if (f == "--weld-mm") req["weld_mm"] = std::stod(nextArg(i, f));
            else if (f == "--min-island-faces") req["min_island_faces"] = std::stoi(nextArg(i, f));
            // `remesh` flags
            else if (f == "--voxel") req["voxel_mm"] = std::stod(nextArg(i, f));
            else if (f == "--quad") {
                if (i + 1 < argc && argv[i + 1][0] != '-') req["quad_mm"] = std::stod(nextArg(i, f));
                else req["quad_mm"] = 14.0;
            } else if (f == "--quads") req["quads"] = std::stoi(nextArg(i, f));
            else if (f == "--relax") req["relax"] = std::stoi(nextArg(i, f));
            else if (f == "--no-joint-align") req["align_to_joints"] = false;
            else if (f == "--max-deviation-mm") req["max_deviation_mm"] = std::stod(nextArg(i, f));
            // `subdivide` flags
            else if (f == "--smooth") { /* default smooth subdivision */ }
            else if (f == "--levels") req["levels"] = std::stoi(nextArg(i, f));
            else if (f == "--scheme") req["scheme"] = nextArg(i, f);
            else if (f == "--crease") req["crease"] = std::stod(nextArg(i, f));
            else if (f == "--crease-region") req["crease_region"] = nextArg(i, f);
            else if (f == "--multires") req["multires"] = true;
            // `bevel` flags
            else if (f == "--width-mm") req["width_mm"] = std::stod(nextArg(i, f));
            else if (f == "--segments") req["segments"] = std::stoi(nextArg(i, f));
            else if (f == "--profile") req["profile"] = std::stod(nextArg(i, f));
            else if (f == "--no-clamp") req["clamp_overlap"] = false;
            else if (f == "--no-harden-normals") req["harden_normals"] = false;
            // `solidify` / `shrinkwrap` / `weld` / `smooth` / `deform` flags
            else if (f == "--thickness-mm") req["thickness_mm"] = std::stod(nextArg(i, f));
            else if (f == "--offset") req["offset"] = std::stod(nextArg(i, f));
            else if (f == "--no-even") req["even_thickness"] = false;
            else if (f == "--no-rim") req["fill_rim"] = false;
            else if (f == "--target") req["target"] = nextArg(i, f);
            else if (f == "--mode") req["mode"] = nextArg(i, f);
            else if (f == "--offset-mm") req["offset_mm"] = std::stod(nextArg(i, f));
            else if (f == "--allow-below") req["keep_above"] = false;
            else if (f == "--boundary-only") req["boundary_only"] = true;
            else if (f == "--iterations") req["iterations"] = std::stoi(nextArg(i, f));
            else if (f == "--lambda") req["lambda"] = std::stod(nextArg(i, f));
            else if (f == "--laplacian") req["preserve_volume"] = false;
            else if (f == "--rest-target") req["rest_target"] = nextArg(i, f);
            else if (f == "--posed-target") req["posed_target"] = nextArg(i, f);
            else if (f == "--taper") req["spec"]["taper_top"] = std::stod(nextArg(i, f));
            else if (f == "--twist-deg") req["spec"]["twist_deg"] = std::stod(nextArg(i, f));
            else if (f == "--bend-m") req["spec"]["bend_x_m"] = std::stod(nextArg(i, f));
            else if (f == "--handle-region") req["spec"]["handle_region"] = nextArg(i, f);
            else if (f == "--offset-m") req["spec"]["offset_m"] = parseCsvDoubles(nextArg(i, f));
            // Phase 2 flags (`sculpt`, `uv-seams`, `unwrap`, `uv-pack`, `bake`, `normals`, `data-transfer`, `dirt`)
            else if (f == "--from-sheet") req["from_sheet"] = nextArg(i, f);
            else if (f == "--target-mm") req["target_mm"] = std::stod(nextArg(i, f));
            else if (f == "--falloff-mm") req["falloff_mm"] = std::stod(nextArg(i, f));
            else if (f == "--detail-mm") req["detail_mm"] = std::stod(nextArg(i, f));
            else if (f == "--edge-threshold") req["edge_threshold"] = std::stod(nextArg(i, f));
            else if (f == "--pinch-ratio") req["pinch_ratio"] = std::stod(nextArg(i, f));
            else if (f == "--bend-deg") req["bend_deg"] = std::stod(nextArg(i, f));
            else if (f == "--mask-mode") req["mask_mode"] = nextArg(i, f);
            else if (f == "--move-m") req["move_m"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--line") {
                const auto vals = parseCsvDoubles(nextArg(i, f));
                J poly = J::array();
                for (size_t k = 0; k + 1 < vals.size(); k += 2) poly.push_back({vals[k], vals[k + 1]});
                req["line_px"] = poly;
            }
            else if (f == "--along-3d") {
                const auto vals = parseCsvDoubles(nextArg(i, f));
                J poly = J::array();
                for (size_t k = 0; k + 2 < vals.size(); k += 3) poly.push_back({vals[k], vals[k + 1], vals[k + 2]});
                req["along_3d"] = poly;
            }
            else if (f == "--plan") req["plan_path"] = nextArg(i, f);
            else if (f == "--no-hidden-bias") req["hidden_bias"] = false;
            else if (f == "--clear-seams") req["clear_existing"] = true;
            else if (f == "--method") req["method"] = nextArg(i, f);
            else matched = false;
            if (!matched) {
            matched = true;
            if (f == "--margin") req["margin"] = std::stod(nextArg(i, f));
            else if (f == "--min-island-faces") req["min_island_faces"] = std::stoi(nextArg(i, f));
            else if (f == "--no-auto-seams") req["auto_seams"] = false;
            else if (f == "--max-stretch") req["max_stretch"] = std::stod(nextArg(i, f));
            else if (f == "--size") req["size"] = std::stoi(nextArg(i, f));
            else if (f == "--margin-px") req["margin_px"] = std::stoi(nextArg(i, f));
            else if (f == "--udim") req["udim"] = std::stoi(nextArg(i, f));
            else if (f == "--no-rotate") req["rotate"] = false;
            else if (f == "--density") {
                const std::string kv = nextArg(i, f);
                const auto eq = kv.find('=');
                if (eq == std::string::npos) throw std::invalid_argument("--density expects PART=MULT");
                req["density_weights"][kv.substr(0, eq)] = std::stod(kv.substr(eq + 1));
            }
            else if (f == "--high") req["high"] = nextArg(i, f);
            else if (f == "--cage") req["cage"] = nextArg(i, f);
            else if (f == "--cage-extrude-mm") req["cage_extrude_mm"] = std::stod(nextArg(i, f));
            else if (f == "--max-ray-mm") req["max_ray_mm"] = std::stod(nextArg(i, f));
            else if (f == "--ao-samples") req["ao_samples"] = std::stoi(nextArg(i, f));
            else if (f == "--maps") req["maps"] = nextArg(i, f);
            else if (f == "--max-miss-pct") req["max_miss_pct"] = std::stod(nextArg(i, f));
            else if (f == "--out-dir") req["out_dir"] = nextArg(i, f);
            else if (f == "--sharp-deg") req["sharp_deg"] = std::stod(nextArg(i, f));
            else if (f == "--sharp-region") req["sharp_region"] = nextArg(i, f);
            else if (f == "--no-keep-sharp") req["keep_sharp"] = false;
            else if (f == "--dir") req["dir"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--attributes") req["attributes"] = nextArg(i, f);
            else if (f == "--max-distance-mm") req["max_distance_mm"] = std::stod(nextArg(i, f));
            else if (f == "--blend") req["blend"] = std::stod(nextArg(i, f));
            else if (f == "--source-mesh") req["source_mesh"] = nextArg(i, f);
            else if (f == "--cavity") req["cavity"] = std::stod(nextArg(i, f));
            else if (f == "--wear") req["wear"] = std::stod(nextArg(i, f));
            else if (f == "--ao-radius-mm") req["ao_radius_mm"] = std::stod(nextArg(i, f));
            // Phase 3 flags (`weights`, `constraints`, `corrective-shapes`, `rig-template`, `skeleton`)
            else if (f == "--heat") req["heat"] = true;
            else if (f == "--force-heat") req["force_heat"] = true;
            else if (f == "--no-mirror") req["mirror_x"] = false;
            else if (f == "--max-influences") req["max_influences"] = std::stoi(nextArg(i, f));
            else if (f == "--threshold") req["threshold"] = std::stod(nextArg(i, f));
            else if (f == "--strength") req["strength"] = std::stod(nextArg(i, f));
            else if (f == "--min-mm") req["min_mm"] = std::stod(nextArg(i, f));
            else if (f == "--max-mm") req["max_mm"] = std::stod(nextArg(i, f));
            else if (f == "--from-m") req["from_m"] = std::stod(nextArg(i, f));
            else if (f == "--to-m") req["to_m"] = std::stod(nextArg(i, f));
            else if (f == "--max-unweighted") req["max_unweighted"] = std::stoi(nextArg(i, f));
            else if (f == "--type") req["constraint_type"] = nextArg(i, f);
            else if (f == "--bone") req["bone"] = nextArg(i, f);
            else if (f == "--target-pos") req["target_pos"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--pole-pos") req["pole_pos"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--chain-length") req["chain_length"] = std::stoi(nextArg(i, f));
            else if (f == "--axes") req["axes"] = nextArg(i, f);
            else if (f == "--track-axis") req["track_axis"] = nextArg(i, f);
            else if (f == "--min-deg") req["min_deg"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--max-deg") req["max_deg"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--influence") req["influence"] = std::stod(nextArg(i, f));
            else if (f == "--scale") req["scale"] = std::stod(nextArg(i, f));
            else if (f == "--no-bake") req["bake"] = false;
            else if (f == "--max-error-mm") req["max_error_mm"] = std::stod(nextArg(i, f));
            else if (f == "--delta-mm") req["delta_mm"] = std::stod(nextArg(i, f));
            else if (f == "--joints") req["joints"] = nextArg(i, f);
            else if (f == "--archetype") req["archetype"] = nextArg(i, f);
            else if (f == "--guides") {
                const std::string gv = nextArg(i, f);
                if (cmd == "hair") req["guides"] = std::stoi(gv);
                else req["guides_path"] = gv;
            }
            else if (f == "--no-fingers") req["include_fingers"] = false;
            else if (f == "--no-twist") req["include_twist"] = false;
            else if (f == "--no-jaw") req["include_jaw"] = false;
            else if (f == "--no-heat") req["use_heat"] = false;
            else if (f == "--bend-axis") req["bend_axis"] = nextArg(i, f);
            // Phase 4 flags (`curves`, `clip-filter`, `layers`, `mirror-clip`, `pose-library`, `xpbd`, `hair`, `bake-sim`)
            else if (f == "--clip") req["clip"] = nextArg(i, f);
            else if (f == "--rot-deg") req["rot_deg"] = std::stod(nextArg(i, f));
            else if (f == "--pos-mm") req["pos_mm"] = std::stod(nextArg(i, f));
            else if (f == "--hold-at") req["hold_at"] = std::stod(nextArg(i, f));
            else if (f == "--hold-s") req["hold_s"] = std::stod(nextArg(i, f));
            else if (f == "--scale-time" || f == "--time-scale") {
                const double ts = std::stod(nextArg(i, f));
                req["scale_time"] = ts;
                req["time_scale"] = ts;
            }
            else if (f == "--export-curves") req["export_curves"] = nextArg(i, f);
            else if (f == "--max-error-deg") req["max_error_deg"] = std::stod(nextArg(i, f));
            else if (f == "--group") req["group"] = nextArg(i, f);
            else if (f == "--cutoff-hz") req["cutoff_hz"] = std::stod(nextArg(i, f));
            else if (f == "--tolerance-deg") req["tolerance_deg"] = std::stod(nextArg(i, f));
            else if (f == "--factor") req["factor"] = std::stod(nextArg(i, f));
            else if (f == "--frame") req["frame"] = std::stoi(nextArg(i, f));
            else if (f == "--no-lock-feet") req["lock_feet"] = false;
            else if (f == "--max-pop-deg") req["max_pop_deg"] = std::stod(nextArg(i, f));
            else if (f == "--base") req["base"] = nextArg(i, f);
            else if (f == "--add") req["add"] = nextArg(i, f);
            else if (f == "--add-glb") req["add_glb"] = nextArg(i, f);
            else if (f == "--add-clip") req["add_clip"] = nextArg(i, f);
            else if (f == "--out-clip") req["out_clip"] = nextArg(i, f);
            else if (f == "--mask") req["mask"] = nextArg(i, f);
            else matched = false;
            if (!matched) {
            matched = true;
            if (f == "--weight") req["weight"] = std::stod(nextArg(i, f));
            else if (f == "--start-s") req["start_s"] = std::stod(nextArg(i, f));
            else if (f == "--blend-s") req["blend_s"] = std::stod(nextArg(i, f));
            else if (f == "--blend-in-s") req["blend_in_s"] = std::stod(nextArg(i, f));
            else if (f == "--blend-out-s") req["blend_out_s"] = std::stod(nextArg(i, f));
            else if (f == "--no-lock-spine") req["lock_spine"] = false;
            else if (f == "--max-slip-mm") req["max_slip_mm"] = std::stod(nextArg(i, f));
            else if (f == "--replace") req["replace"] = true;
            else if (f == "--library") req["library"] = nextArg(i, f);
            else if (f == "--pose") req["pose"] = nextArg(i, f);
            else if (f == "--time-s") req["time_s"] = std::stod(nextArg(i, f));
            else if (f == "--mirrored") req["mirrored"] = true;
            else if (f == "--export-key") req["export_key"] = nextArg(i, f);
            else if (f == "--cloth") req["cloth"] = nextArg(i, f);
            else if (f == "--compliance") req["compliance"] = std::stod(nextArg(i, f));
            else if (f == "--shear-compliance") req["shear_compliance"] = std::stod(nextArg(i, f));
            else if (f == "--bend") req["bend"] = std::stod(nextArg(i, f));
            else if (f == "--damping") req["damping"] = std::stod(nextArg(i, f));
            else if (f == "--pin-fraction") req["pin_fraction"] = std::stod(nextArg(i, f));
            else if (f == "--margin-mm") req["margin_mm"] = std::stod(nextArg(i, f));
            else if (f == "--wind") req["wind"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--substeps") req["substeps"] = std::stoi(nextArg(i, f));
            else if (f == "--cols") req["cols"] = std::stoi(nextArg(i, f));
            else if (f == "--rows") req["rows"] = std::stoi(nextArg(i, f));
            else if (f == "--vertex-cache") req["vertex_cache"] = nextArg(i, f);
            else if (f == "--video") req["video"] = nextArg(i, f);
            else if (f == "--max-penetrations") req["max_penetrations"] = std::stoi(nextArg(i, f));
            else if (f == "--children") req["children"] = std::stoi(nextArg(i, f));
            else if (f == "--length-m") req["length_m"] = std::stod(nextArg(i, f));
            else if (f == "--clump") req["clump"] = std::stod(nextArg(i, f));
            else if (f == "--puff") req["puff"] = std::stod(nextArg(i, f));
            else if (f == "--curl-mm") req["curl_mm"] = std::stod(nextArg(i, f));
            else if (f == "--comb") req["comb"] = parseCsvDoubles(nextArg(i, f));
            else if (f == "--stiffness") req["stiffness"] = std::stod(nextArg(i, f));
            else if (f == "--no-dynamics") req["dynamics"] = false;
            else if (f == "--strands-out") req["strands_out"] = nextArg(i, f);
            else if (f == "--fps") req["fps"] = std::stod(nextArg(i, f));
            else if (f == "--triangles") req["triangles"] = std::stoi(nextArg(i, f));
            else if (f == "--cache-dir") req["cache_dir"] = nextArg(i, f);
            else if (f == "--max-decode-mm") req["max_decode_mm"] = std::stod(nextArg(i, f));
            // Phase 5 flags (`scatter`, `sdf`, `export-mesh`, `import-mesh`, `render`)
            else if (f == "--proto") req["proto"] = nextArg(i, f);
            else if (f == "--spacing-mm") req["spacing_mm"] = std::stod(nextArg(i, f));
            else if (f == "--count" || f == "--count-max") req["count"] = std::stoi(nextArg(i, f));
            else if (f == "--slope-deg" || f == "--slope-max-deg") req["slope_deg"] = std::stod(nextArg(i, f));
            else if (f == "--proximity") req["proximity"] = nextArg(i, f);
            else if (f == "--proximity-mm") req["proximity_mm"] = std::stod(nextArg(i, f));
            else if (f == "--blur-rings") req["blur_rings"] = std::stoi(nextArg(i, f));
            else if (f == "--density-attr") req["density_attr"] = nextArg(i, f);
            else if (f == "--scale-min") req["scale_min"] = std::stod(nextArg(i, f));
            else if (f == "--scale-max") req["scale_max"] = std::stod(nextArg(i, f));
            else if (f == "--tilt-deg") req["tilt_deg"] = std::stod(nextArg(i, f));
            else if (f == "--no-align-normal") req["align_normal"] = false;
            else if (f == "--no-random-yaw") req["random_yaw"] = false;
            else if (f == "--realize") req["realize"] = true;
            else if (f == "--max-overlaps") req["max_overlaps"] = std::stoi(nextArg(i, f));
            else if (f == "--with") req["with_glb"] = nextArg(i, f);
            else if (f == "--voxel-mm") req["voxel_mm"] = std::stod(nextArg(i, f));
            else if (f == "--smooth-mm") req["smooth_mm"] = std::stod(nextArg(i, f));
            else if (f == "--max-thin-loss-pct") req["max_thin_loss_pct"] = std::stod(nextArg(i, f));
            else if (f == "--format") req["format"] = nextArg(i, f);
            else if (f == "--no-anims") req["export_anims"] = false;
            else if (f == "--no-verify") req["verify"] = false;
            else if (f == "--max-joint-error-mm") req["max_joint_error_mm"] = std::stod(nextArg(i, f));
            else if (f == "--flip-yz") req["flip_yz"] = true;
            else if (f == "--width-m") req["width_m"] = std::stod(nextArg(i, f));
            else if (f == "--depth-m") req["depth_m"] = std::stod(nextArg(i, f));
            else if (f == "--tol-mm") req["tol_mm"] = std::stod(nextArg(i, f));
            else if (f == "--export-profile") req["export_profile"] = nextArg(i, f);
            else if (f == "--path-trace") req["path_trace"] = true;
            else if (f == "--samples") req["samples"] = std::stoi(nextArg(i, f));
            else if (f == "--bounces") req["bounces"] = std::stoi(nextArg(i, f));
            else if (f == "--width") req["width"] = std::stoi(nextArg(i, f));
            else if (f == "--height") req["height"] = std::stoi(nextArg(i, f));
            else if (f == "--yaw") req["yaw_deg"] = std::stod(nextArg(i, f));
            else if (f == "--pitch") req["pitch_deg"] = std::stod(nextArg(i, f));
            else if (f == "--fov") req["fov_deg"] = std::stod(nextArg(i, f));
            else if (f == "--clip-index") req["clip_index"] = std::stoi(nextArg(i, f));
            else if (f == "--no-ground") req["ground"] = false;
            else if (f == "--no-denoise") req["denoise"] = false;
            else if (f == "--ortho") req["orthographic"] = true;
            else if (f == "--exr") req["exr"] = nextArg(i, f);
            else if (f == "--exr-bits") req["exr_bits"] = std::stoi(nextArg(i, f));
            else if (f == "--max-noise") req["max_noise"] = std::stod(nextArg(i, f));
            else if (f == "--style") req["style"] = nextArg(i, f);
            else if (f == "--cel") req["style"] = "cel";
            else if (f == "--cel-bands") req["cel_bands"] = std::stoi(nextArg(i, f));
            else if (f == "--cel-outline-px") req["cel_outline_px"] = std::stod(nextArg(i, f));
            else if (f == "--transparent-bg") req["transparent_bg"] = true;
            else matched = false;
            }
            }
            if (!matched) throw std::invalid_argument(cmd + ": unknown flag " + f);
        }

        const auto res = blenderSessionCommand(req);
        if (!res) throw std::runtime_error("failed to dispatch " + cmd);
        report = *res;
    }

    if (!report.contains("visual_approval")) report["visual_approval"] = false;
    const bool ok = report.value("ok", true);
    writeReportIfRequested(reportPath, report);
    std::cout << report.dump(2) << std::endl;
    return ok ? 0 : 2;
}

} // namespace forge::blender
