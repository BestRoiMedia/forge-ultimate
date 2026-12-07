#include "forge/Portable.hpp"
#include "forge/Bundle.hpp"
#include "forge/AnimationExport.hpp"
#include "forge/GLB.hpp"
#include "forge/Materials.hpp"
#include "forge/Morphs.hpp"
#include "forge/Retarget.hpp"
#include "forge/Rigging.hpp"
#include "forge/StdLib.hpp"
#include "forge/UV.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <meshoptimizer.h>
namespace forge {
namespace fs = std::filesystem;
using J = nlohmann::json;

static void saveJSONAtomic(const fs::path& p, const J& j) {
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    auto tmp = p;
    tmp += ".pending";
    std::ofstream f(tmp);
    f << j.dump(2) << '\n';
    f.close();
    if (!f) {
        throw std::runtime_error("cannot write bundle JSON: " + p.string());
    }
    forge::renameReplacing(tmp, p);
}

Mesh simplifyMeshLOD(const Mesh& input, double targetRatio, double targetError, float* outError) {
    if (input.positions.empty() || input.triangles.empty() || input.triangles.size() % 3) {
        throw std::invalid_argument("cannot simplify empty or invalid mesh");
    }
    if (targetRatio >= 0.999) {
        if (outError) {
            *outError = 0.0f;
        }
        return input;
    }
    size_t vcount = input.positions.size();
    size_t icount = input.triangles.size();
    std::vector<float> pos(vcount * 3);
    std::vector<std::string> vertMaterial(vcount, "unassigned");
    for (size_t i = 0; i < vcount; i++) {
        pos[i * 3] = float(input.positions[i].x);
        pos[i * 3 + 1] = float(input.positions[i].y);
        pos[i * 3 + 2] = float(input.positions[i].z);
    }
    for (size_t f = 0; f < icount / 3; f++) {
        std::string mat = f < input.faceMaterials.size() ? input.faceMaterials[f] : "unassigned";
        for (int k = 0; k < 3; k++) {
            uint32_t idx = input.triangles[f * 3 + k];
            if (idx < vcount && vertMaterial[idx] == "unassigned") {
                vertMaterial[idx] = mat;
            }
        }
    }

    // Weld coincident vertices first so simplification can collapse across face seams
    std::vector<unsigned int> remap(vcount);
    size_t uniqueVerts = meshopt_generateVertexRemap(remap.data(), input.triangles.data(), icount,
                                                     pos.data(), vcount, sizeof(float) * 3);
    std::vector<unsigned int> weldedIndices(icount);
    std::vector<float> weldedPos(uniqueVerts * 3);
    meshopt_remapIndexBuffer(weldedIndices.data(), input.triangles.data(), icount, remap.data());
    meshopt_remapVertexBuffer(weldedPos.data(), pos.data(), vcount, sizeof(float) * 3,
                              remap.data());
    std::vector<std::string> weldedMat(uniqueVerts, "unassigned");
    for (size_t i = 0; i < vcount; i++) {
        if (remap[i] < uniqueVerts && weldedMat[remap[i]] == "unassigned") {
            weldedMat[remap[i]] = vertMaterial[i];
        }
    }

    size_t targetIndices =
        std::max<size_t>(12, (size_t(double(icount) * std::clamp(targetRatio, 0.05, 1.0)) / 3) * 3);
    std::vector<unsigned int> simplified(icount);
    float err = 0.0f;
    size_t newIndexCount = meshopt_simplify(simplified.data(), weldedIndices.data(), icount,
                                            weldedPos.data(), uniqueVerts, sizeof(float) * 3,
                                            targetIndices, float(targetError), 0, &err);
    if (newIndexCount >= icount && targetRatio < 0.6 && icount > 36) {
        float sloppyErr = 0.0f;
        size_t sloppyCount = meshopt_simplifySloppy(
            simplified.data(), weldedIndices.data(), icount, weldedPos.data(), uniqueVerts,
            sizeof(float) * 3, targetIndices, float(std::max(targetError * 2.0, 0.08)), &sloppyErr);
        if (sloppyCount >= 12 && sloppyCount < newIndexCount) {
            newIndexCount = sloppyCount;
            err = sloppyErr;
        }
    }
    if (newIndexCount < 3) {
        if (outError) {
            *outError = 0.0f;
        }
        return input;
    }
    simplified.resize(newIndexCount);
    meshopt_optimizeVertexCache(simplified.data(), simplified.data(), newIndexCount, uniqueVerts);

    // Compact vertex buffer
    Mesh result;
    std::map<unsigned int, uint32_t> compactMap;
    result.triangles.reserve(newIndexCount);
    for (size_t i = 0; i < newIndexCount; i++) {
        unsigned int oldIdx = simplified[i];
        auto it = compactMap.find(oldIdx);
        if (it == compactMap.end()) {
            uint32_t fresh = uint32_t(result.positions.size());
            result.positions.push_back(
                {weldedPos[oldIdx * 3], weldedPos[oldIdx * 3 + 1], weldedPos[oldIdx * 3 + 2]});
            compactMap[oldIdx] = fresh;
            result.triangles.push_back(fresh);
        } else {
            result.triangles.push_back(it->second);
        }
    }
    size_t newFaces = newIndexCount / 3;
    result.faceMaterials.resize(newFaces);
    result.cutFaces.resize(newFaces);
    result.faceIDs.resize(newFaces);
    for (size_t f = 0; f < newFaces; f++) {
        std::string m = weldedMat[simplified[f * 3]];
        result.faceMaterials[f] = m;
        result.cutFaces[f] = (m == "fresh_cut" || m == "splinter_grain");
        result.faceIDs[f] = uint32_t(f);
    }
    if (outError) {
        *outError = err;
    }
    return result;
}

static J exportSingleVariantPackage(const RecipeResult& result, const fs::path& dir) {
    fs::create_directories(dir);
    exportRecipe(result, dir.string());

    std::vector<Mesh> combinedParts;
    std::map<std::string, size_t> materialFaceCounts;
    J socketsSummary = J::object();
    std::vector<Mesh> allShards;

    for (const auto& outName : result.outputs) {
        const auto& asset = result.assets.at(outName);
        combinedParts.push_back(asset.mesh);
        for (const auto& m : asset.mesh.faceMaterials) {
            materialFaceCounts[m]++;
        }
        for (const auto& [skName, sk] : asset.sockets) {
            socketsSummary[outName + "." + skName] = {
                {"position", {sk.position.x, sk.position.y, sk.position.z}},
                {"normal", {sk.normal.x, sk.normal.y, sk.normal.z}},
                {"tangent", {sk.tangent.x, sk.tangent.y, sk.tangent.z}}};
        }
        for (const auto& sh : asset.shards) {
            allShards.push_back(sh);
        }
    }
    Mesh merged = combineDisjointMeshes(combinedParts);

    // Dominant material for acoustic & physics metadata
    std::string dominantMat = "unassigned";
    size_t bestCount = 0;
    for (const auto& [mName, cnt] : materialFaceCounts) {
        if (cnt > bestCount) {
            bestCount = cnt;
            dominantMat = mName;
        }
    }
    MaterialSpec matSpec = lookupMaterial(dominantMat);
    MassProperties mass = computeMassProperties(merged, matSpec.densityKgM3);

    // LOD0 .. LOD3 generation
    struct LodSpec {
        const char* label;
        double ratio;
        double maxError;
    };
    const std::array<LodSpec, 4> lodSpecs = {
        {{"LOD0", 1.0, 0.0}, {"LOD1", 0.50, 0.02}, {"LOD2", 0.25, 0.05}, {"LOD3", 0.12, 0.10}}};
    J lodReport = J::array();
    fs::create_directories(dir / "lods");
    for (const auto& ls : lodSpecs) {
        float relErr = 0.0f;
        Mesh lodMesh = simplifyMeshLOD(merged, ls.ratio, ls.maxError, &relErr);
        auto stats = inspect(lodMesh);
        fs::path glbPath = dir / "lods" / (std::string(ls.label) + ".glb");
        fs::path objPath = dir / "lods" / (std::string(ls.label) + ".obj");
        writeMeshGLB(lodMesh, glbPath.string(), true);
        writeOBJ(lodMesh, objPath.string(), true);
        lodReport.push_back({{"level", ls.label},
                             {"target_ratio", ls.ratio},
                             {"triangles", stats.triangles},
                             {"vertices", stats.vertices},
                             {"relative_error", relErr},
                             {"glb", glbPath.string()},
                             {"obj", objPath.string()}});
    }

    // Convex collision decomposition
    auto hulls = convexDecomposition(merged, 8, 0.025);
    Mesh combinedHulls = combineDisjointMeshes(hulls);
    fs::path colGlb = dir / "collision.glb";
    fs::path colObj = dir / "collision.obj";
    writeMeshGLB(combinedHulls, colGlb.string(), true);
    writeOBJ(combinedHulls, colObj.string(), true);
    J hullsMeta = J::array();
    for (size_t i = 0; i < hulls.size(); i++) {
        auto hs = inspect(hulls[i]);
        hullsMeta.push_back({{"index", i},
                             {"vertices", hs.vertices},
                             {"triangles", hs.triangles},
                             {"volume_m3", hs.volume}});
    }

    // Export pre-fractured shards if present
    J shardsMeta = J::array();
    if (!allShards.empty()) {
        fs::create_directories(dir / "shards");
        for (size_t i = 0; i < allShards.size(); i++) {
            fs::path shGlb = dir / "shards" / ("shard_" + std::to_string(i) + ".glb");
            writeMeshGLB(allShards[i], shGlb.string(), true);
            auto smass = computeMassProperties(allShards[i], matSpec.densityKgM3);
            shardsMeta.push_back(
                {{"index", i},
                 {"glb", shGlb.string()},
                 {"mass_kg", smass.massKg},
                 {"volume_m3", smass.volumeM3},
                 {"center_of_mass_m",
                  {smass.centerOfMass.x, smass.centerOfMass.y, smass.centerOfMass.z}}});
        }
    }

    // Material, physics & acoustic/foley tag manifest
    J materialsBreakdown = J::array();
    for (const auto& [mName, cnt] : materialFaceCounts) {
        auto ms = lookupMaterial(mName);
        materialsBreakdown.push_back(
            {{"material", mName},
             {"faces", cnt},
             {"surface_category", ms.surfaceCategory},
             {"density_kg_m3", ms.densityKgM3},
             {"roughness", ms.roughness},
             {"metallic", ms.metallic},
             {"acoustic_absorption", ms.acousticAbsorption},
             {"foley_impact", mass.hollow ? ms.hollowFoley : ms.solidFoley},
             {"foley_footstep", ms.footstepTag}});
    }

    J physicsManifest = {
        {"schema", "forge.physics/1"},
        {"dominant_material", dominantMat},
        {"surface_category", matSpec.surfaceCategory},
        {"density_kg_m3", mass.densityKgM3},
        {"volume_m3", mass.volumeM3},
        {"convex_hull_volume_m3", mass.convexHullVolumeM3},
        {"enclosure_ratio", mass.enclosureRatio},
        {"hollow_cavity_detected", mass.hollow},
        {"mass_kg", mass.massKg},
        {"center_of_mass_m", {mass.centerOfMass.x, mass.centerOfMass.y, mass.centerOfMass.z}},
        {"inertia_tensor_kg_m2", mass.inertiaTensor},
        {"friction", matSpec.friction},
        {"restitution", matSpec.restitution},
        {"acoustics",
         {{"absorption", matSpec.acousticAbsorption},
          {"impact_foley_tag", mass.hollow ? matSpec.hollowFoley : matSpec.solidFoley},
          {"footstep_tag", matSpec.footstepTag}}},
        {"collision",
         {{"hull_count", hulls.size()},
          {"glb", colGlb.string()},
          {"obj", colObj.string()},
          {"hulls", hullsMeta}}},
        {"materials", materialsBreakdown}};
    if (!shardsMeta.empty()) {
        physicsManifest["fracture_shards"] = shardsMeta;
    }
    saveJSONAtomic(dir / "physics.json", physicsManifest);

    // Automatic UV unwrap + MikkTSpace tangents verification
    auto unwrapped = unwrapMeshUV(merged, 512, 6);
    const auto& uvm = unwrapped.metrics;
    J uvReport = {{"atlas_width", uvm.atlasWidth},
                  {"atlas_height", uvm.atlasHeight},
                  {"charts", uvm.chartCount},
                  {"padding_px", uvm.paddingPixels},
                  {"uv_coverage", uvm.uvCoverageRatio},
                  {"overlap_ratio", uvm.overlapRatio},
                  {"max_stretch", uvm.maxStretch},
                  {"texel_density_px_per_m", uvm.achievedTexelDensityPxPerM},
                  {"nan_tangents", uvm.nanTangents},
                  {"valid", uvm.valid}};

    // Export rigged/retargeted/gait/secondary skinned character GLB & sparse morph GLBs
    J riggedExport = J::object();
    J morphExport = J::object();
    J bioExport = J::object();
    for (const auto& outName : result.outputs) {
        const auto& asset = result.assets.at(outName);
        if (!asset.bioGenomeJSON.empty()) {
            fs::path fentPath = dir / (outName + ".fent.json");
            saveJSONAtomic(fentPath, J::parse(asset.bioGenomeJSON));
            bioExport[outName] = {{"fent", fentPath.string()}};
        }
        if (asset.rig) {
            std::vector<RigAnimationClip> clips;
            if (asset.activeClip) {
                clips.push_back(*asset.activeClip);
            } else if (asset.retargeted) {
                clips.push_back(asset.retargeted->clip);
            }
            fs::path rigGlb = dir / (outName + "_rigged.glb");
            J publication;
            if (asset.retargeted && asset.rig.get() == &asset.retargeted->targetRig &&
                !asset.retargeted->originalTargetGLB.empty()) {
                const auto& r = *asset.retargeted;
                publication =
                    publishRetargetGLB(r.originalTargetGLB, r.motionSourceGLB, r, rigGlb.string());
                if (!publication.at("published").get<bool>())
                    throw std::runtime_error("retargeted animation failed validation: " +
                                             publication.dump());
            } else {
                writeSkinnedGLB(*asset.rig, rigGlb.string(), clips, true);
            }
            riggedExport[outName] = {{"glb", rigGlb.string()},
                                     {"archetype", asset.rig->archetype},
                                     {"joints", asset.rig->joints.size()},
                                     {"morph_targets", asset.rig->morphTargets.size()},
                                     {"clips", clips.size()}};
            if (!publication.is_null())
                riggedExport[outName]["animation_export"] = publication;
        } else if (asset.morphTargets && !asset.morphTargets->empty()) {
            fs::path morphGlb = dir / (outName + "_morphed.glb");
            writeMeshGLB(asset.mesh, morphGlb.string(), true, *asset.morphTargets);
            morphExport[outName] = {{"glb", morphGlb.string()},
                                    {"morph_targets", asset.morphTargets->size()}};
        }
    }

    J pkg = {{"directory", dir.string()},
             {"spatial_pass", result.report.value("spatial_pass", true)},
             {"uv_metrics", uvReport},
             {"lods", lodReport},
             {"physics", physicsManifest},
             {"sockets", socketsSummary},
             {"shards_count", shardsMeta.size()}};
    if (!pkg.at("spatial_pass").get<bool>()) {
        for (const auto& assertion : result.report.at("assertions")) {
            if (!assertion.at("pass").get<bool>())
                pkg["failed_assertions"].push_back(assertion);
        }
    }
    if (!riggedExport.empty()) {
        pkg["rigged_exports"] = riggedExport;
    }
    if (!morphExport.empty()) {
        pkg["morphed_exports"] = morphExport;
    }
    if (!bioExport.empty()) {
        pkg["bio_entities"] = bioExport;
    }
    return pkg;
}

BundleBuild exportBundleWithBase(const std::string& recipePath, const std::string& outDirectory,
                                 const std::string& cacheDirectory, bool buildAllVariants,
                                 const std::map<std::string, std::string>& paramOverrides) {
    fs::path out = fs::absolute(outDirectory);
    fs::create_directories(out);
    auto baseResult = buildRecipe(recipePath, cacheDirectory, {}, paramOverrides);
    J basePkg = exportSingleVariantPackage(baseResult, out);

    J variantsPkg = J::object();
    bool allPassed = basePkg.at("spatial_pass");
    if (buildAllVariants && baseResult.recipe.contains("variants")) {
        auto overrides = paramOverrides;
        for (const auto& varItem : baseResult.recipe["variants"]) {
            std::string varName = varItem.get<std::string>();
            overrides["state"] = varItem.dump();
            auto varResult = buildRecipe(recipePath, cacheDirectory, {}, overrides);
            variantsPkg[varName] =
                exportSingleVariantPackage(varResult, out / "variants" / varName);
            allPassed = allPassed && variantsPkg[varName].at("spatial_pass").get<bool>();
        }
    }

    J manifest = {{"schema", "forge.bundle/1"},
                  {"asset", baseResult.recipe.value("asset", fs::path(recipePath).stem().string())},
                  {"recipe", fs::absolute(recipePath).string()},
                  {"bundle_directory", out.string()},
                  {"primary", basePkg},
                  {"variants", variantsPkg},
                  {"spatial_pass", allPassed},
                  {"visual_approval", false}};
    if (baseResult.report.contains("style_lint")) {
        manifest["style_lint"] = baseResult.report["style_lint"];
    }
    saveJSONAtomic(out / "bundle.json", manifest);
    return {std::move(manifest), std::move(baseResult)};
}

nlohmann::json exportBundle(const std::string& recipePath, const std::string& outDirectory,
                            const std::string& cacheDirectory, bool buildAllVariants) {
    return exportBundleWithBase(recipePath, outDirectory, cacheDirectory, buildAllVariants).manifest;
}
} // namespace forge
