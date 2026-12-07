#include "forge/Recipe.hpp"
#include "forge/BioEntity.hpp"
#include "forge/CharacterVision.hpp"
#include "forge/ClothLayer.hpp"
#include "forge/ClothReference.hpp"
#include "forge/ClothFray.hpp"
#include "forge/FieldGeometry.hpp"
#include "forge/ReferenceGarment.hpp"
#include "forge/ReferenceRelief.hpp"
#include "forge/GLB.hpp"
#include "forge/Language.hpp"
#include "forge/Materials.hpp"
#include "forge/Morphs.hpp"
#include "forge/Physics.hpp"
#include "forge/Animate.hpp"
#include "forge/FBX.hpp"
#include <cstring>
#include "forge/CharacterPackage.hpp"
#include "forge/CrowdBake.hpp"
#include "forge/MotionMatch.hpp"
#include "forge/MotionPhysics.hpp"
#include "forge/PoseLimits.hpp"
#include "forge/Retarget.hpp"
#include "forge/Rigging.hpp"
#include "forge/SecondarySim.hpp"
#include "forge/SheetReconstruct.hpp"
#include "forge/SpectralAnalysis.hpp"
#include "forge/StdLib.hpp"
#include "forge/UV.hpp"
#include "forge/blender/BlenderRecipeHook.hpp"

namespace forge::blender {
namespace {
RecipeOpHookFn g_opHook = nullptr;
RecipeRequireHookFn g_reqHook = nullptr;
} // namespace
void setBlenderRecipeHooks(RecipeOpHookFn opHook, RecipeRequireHookFn reqHook) {
    g_opHook = opHook;
    g_reqHook = reqHook;
}
RecipeOpHookFn getBlenderRecipeOpHook() { return g_opHook; }
RecipeRequireHookFn getBlenderRecipeRequireHook() { return g_reqHook; }
} // namespace forge::blender
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <mutex>
#include <set>
#include <sstream>
#include <string_view>
#include "forge/Portable.hpp"
namespace forge {
using J = nlohmann::json;
namespace fs = std::filesystem;

static Vec3 vec(const J& p) {
    if (!p.is_array() || p.size() != 3) {
        throw std::invalid_argument("expected three coordinates");
    }
    Vec3 v{p[0], p[1], p[2]};
    if (!std::isfinite(v.x + v.y + v.z)) {
        throw std::invalid_argument("nonfinite vector");
    }
    return v;
}

static J arr(Vec3 p) { return {p.x, p.y, p.z}; }

static J load(const fs::path& p) {
    std::ifstream f(p);
    if (!f) {
        throw std::runtime_error("cannot read " + p.string());
    }
    return J::parse(f);
}

static void save(const fs::path& p, const J& j) {
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    const std::string bytes = j.dump();
    // Each builder publishes a complete record, even when several share the same cache.
    static std::atomic<uint64_t> sequence{0};
    fs::path tmp;
    std::FILE* stream;
    do {
        tmp = p;
        tmp += ".pending." + std::to_string(forge::processId()) + "." +
               std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
        stream = std::fopen(tmp.string().c_str(), "wbx");
    } while (!stream && errno == EEXIST);
    if (!stream) {
        throw std::runtime_error("cannot write " + p.string());
    }
    bool complete = std::fwrite(bytes.data(), 1, bytes.size(), stream) == bytes.size();
    try {
        if (std::fclose(stream) != 0 || !complete) {
            throw std::runtime_error("cannot write " + p.string());
        }
        forge::renameReplacing(tmp, p);
    } catch (...) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        throw;
    }
}

static J meshJSON(const Mesh& m) {
    J out = J::object();
    auto& positions = out["positions"] = J::array();
    positions.get_ref<J::array_t&>().reserve(m.positions.size());
    for (auto p : m.positions) {
        positions.push_back(arr(p));
    }
    out["triangles"] = m.triangles;
    out["face_materials"] = m.faceMaterials;
    out["face_ids"] = m.faceIDs;
    out["cut_faces"] = m.cutFaces;
    if (!m.vertexColors.empty())
        out["vertex_colors"] = m.vertexColors;
    return out;
}

static Mesh decodeMesh(const J& j) {
    Mesh m;
    const auto& positions = j.at("positions");
    m.positions.reserve(positions.size());
    for (auto& p : positions) {
        m.positions.push_back(vec(p));
    }
    m.triangles = j.at("triangles").get<std::vector<uint32_t>>();
    m.faceMaterials = j.at("face_materials").get<std::vector<std::string>>();
    m.faceIDs = j.at("face_ids").get<std::vector<uint32_t>>();
    m.cutFaces = j.at("cut_faces").get<std::vector<uint8_t>>();
    if (j.contains("vertex_colors"))
        j.at("vertex_colors").get_to(m.vertexColors);
    return m;
}

J assetJSON(const Asset& a) {
    J out = meshJSON(a.mesh);
    J sockets = J::object();
    for (auto& [n, s] : a.sockets) {
        sockets[n] = {
            {"position", arr(s.position)}, {"normal", arr(s.normal)}, {"tangent", arr(s.tangent)}};
    }
    out["sockets"] = std::move(sockets);
    if (!a.shards.empty()) {
        J shards = J::array();
        for (const auto& sh : a.shards) {
            shards.push_back(meshJSON(sh));
        }
        out["shards"] = std::move(shards);
    }
    if (a.rig) {
        out["rig"] = rigToJSON(*a.rig);
    }
    return out;
}

static Asset decode(const J& j) {
    Asset a{decodeMesh(j), {}, {}};
    for (auto& [n, s] : j.at("sockets").items()) {
        a.sockets[n] = {vec(s.at("position")), vec(s.at("normal")), vec(s.at("tangent"))};
    }
    if (j.contains("shards")) {
        for (const auto& sh : j.at("shards")) {
            a.shards.push_back(decodeMesh(sh));
            meshBounds(a.shards.back());
        }
    }
    if (j.contains("rig")) {
        auto r = std::make_shared<RiggedModel>(rigFromJSON(j.at("rig")));
        r->mesh = a.mesh;
        a.rig = std::move(r);
    }
    return a;
}

static std::string hash(std::string_view s) {
    uint64_t v = 14695981039346656037ULL;
    for (unsigned char c : s) {
        v ^= c;
        v *= 1099511628211ULL;
    }
    std::ostringstream o;
    o << std::hex << std::setw(16) << std::setfill('0') << v;
    return o.str();
}

static Vec3 add(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

// Guide errors name both the editable data and the originating .forge expression.
static void clothGuideError(const J& node, const fs::path& guides, const std::exception& error) {
    std::string message = node.at("op").get<std::string>() + " '" +
                          node.at("id").get<std::string>() + "' (" + guides.string() +
                          "): " + error.what();
    if (node.contains("source")) {
        const auto& location = node.at("source");
        auto line = location.at("line").get<size_t>();
        auto column = location.at("column").get<size_t>();
        throw LanguageError(line, column, location.at("file").get<std::string>() + ":" +
                                          std::to_string(line) + ":" + std::to_string(column) +
                                          ": " + message);
    }
    throw std::invalid_argument(message);
}

static RecipeResult buildRecipeImpl(const std::string& filename, const std::string& cacheDirectory,
                                    std::optional<double> sampleSeconds,
                                    const std::map<std::string, std::string>& paramOverrides,
                                    bool forceLoop, int includeDepth, bool* outputsCacheable) {
    if (includeDepth > 8) {
        throw std::runtime_error("recipe include nesting exceeds 8 (possible include cycle)");
    }
    fs::path path = fs::absolute(filename);
    J recipe;
    if (path.extension() == ".forge") {
        std::ifstream source(path);
        if (!source) {
            throw std::runtime_error("cannot open Forge source: " + path.string());
        }
        std::string text((std::istreambuf_iterator<char>(source)), {});
        recipe = compileForge(text, path.string(), paramOverrides);
    } else {
        if (!paramOverrides.empty())
            throw std::invalid_argument("parameter overrides require a .forge source recipe: " +
                                        path.string());
        recipe = load(path);
    }
    std::vector<ReferenceImage> conceptImgs;
    std::vector<ReferenceAnalysis> conceptAnalyses;
    std::map<std::string, size_t> conceptIndexById;
    for (auto& c : recipe["concepts"]) {
        fs::path image = c.at("path").get<std::string>();
        if (image.is_relative()) {
            image = path.parent_path() / image;
        }
        if (!fs::is_regular_file(image)) {
            throw std::runtime_error("concept image not found: " + image.string());
        }
        std::string resolved = fs::weakly_canonical(image).string();
        c["resolved_path"] = resolved;
        std::string cid = c.value("id", "concept_" + std::to_string(conceptImgs.size()));
        auto rImg = loadReferenceImage(resolved, cid, c.value("prompt", ""), 256);
        auto rAna = analyzeReference(rImg);
        conceptIndexById[cid] = conceptImgs.size();
        conceptImgs.push_back(std::move(rImg));
        conceptAnalyses.push_back(std::move(rAna));
    }
    MultiViewConsistencyReport viewConsistency =
        reconstructConsistentViews(conceptImgs, conceptAnalyses);
    if (recipe.at("schema") != "forge.recipe/1") {
        throw std::invalid_argument("unsupported recipe schema");
    }
    std::map<std::string, J> nodes;
    for (auto& n : recipe.at("nodes")) {
        std::string id = n.at("id");
        if (id.empty() ||
            id.find_first_not_of(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") !=
                std::string::npos ||
            id.size() > 80 || nodes.contains(id)) {
            throw std::invalid_argument("invalid or duplicate node id");
        }
        nodes[id] = n;
    }
    if (nodes.empty() || nodes.size() > 1000) {
        throw std::invalid_argument("recipe needs 1-1000 nodes");
    }
    // Validate select_state branch targets up front even for inactive states
    for (const auto& [id, n] : nodes) {
        if (n.at("op") == "select_state" && n.contains("cases")) {
            for (auto& [stateKey, targetNode] : n.at("cases").items()) {
                std::string targetId = targetNode.get<std::string>();
                if (!nodes.contains(targetId)) {
                    throw std::invalid_argument("select_state '" + id + "' branch '" + stateKey +
                                                "' references missing node '" + targetId + "'");
                }
            }
        }
    }

    fs::path cache =
        cacheDirectory.empty() ? path.parent_path() / ".forge-cache" : fs::absolute(cacheDirectory);
    RecipeResult result;
    const auto declaredMaterials = recipe.value("materials", J::object());
    std::map<std::string, int> marks;
    std::map<std::string, bool> animated;
    std::map<std::string, bool> nonCachedMap;
    std::map<std::string, std::string> signatures;
    J evaluations = J::array();
    J checks = J::array();
    bool pass = true;

    std::function<const Asset&(const std::string&)> evaluate =
        [&](const std::string& id) -> const Asset& {
        if (marks[id] == 2) {
            return result.assets.at(id);
        }
        if (marks[id] == 1) {
            throw std::invalid_argument("recipe cycle at " + id);
        }
        if (!nodes.contains(id)) {
            throw std::invalid_argument("missing recipe node " + id);
        }
        marks[id] = 1;
        auto n = nodes.at(id);
        std::vector<std::string> inputs = n.value("inputs", std::vector<std::string>{});
        J dependencies = J::array();
        for (auto& inId : inputs) {
            evaluate(inId);
            dependencies.push_back(signatures.at(inId));
        }
        const bool animatesNode = (n.at("op") == "import" && !n.value("clip", "").empty()) ||
                                  n.at("op") == "retarget" || n.at("op") == "gait" ||
                                  n.at("op") == "secondary_motion" || n.at("op") == "bio_entity" ||
                                  n.at("op") == "motion_physics" || n.at("op") == "animate" || n.at("op") == "foot_fix" ||
                                  n.at("op") == "trajectory" || n.at("op") == "ragdoll" ||
                                  n.at("op") == "hold" || n.at("op") == "motion_match" || n.at("op") == "twist_spread" ||
                                  n.at("op") == "keep_clear" || n.at("op") == "crowd_bake" ||
                                  n.at("op") == "character_package" || n.at("op") == "clip_curves" ||
                                  n.at("op") == "clip_filter" || n.at("op") == "nla_layer" ||
                                  n.at("op") == "mirror_clip" || n.at("op") == "pose_library" ||
                                  n.at("op") == "xpbd_cloth" || n.at("op") == "bake_sim";
        bool animatesOutput = animatesNode;
        for (const auto& dependency : inputs)
            animatesOutput = animatesOutput || animated.at(dependency);
        if (sampleSeconds && animatesNode) {
            n["time"] = n.value("time", 0.0) + *sampleSeconds;
        }
        auto semantic = n;
        semantic.erase("source");
        if (n.contains("reference")) {
            bool found = false;
            for (auto& c : recipe["concepts"]) {
                if (c.at("id") == n.at("reference")) {
                    found = true;
                }
            }
            if (!found) {
                throw std::runtime_error("unknown concept reference on node " + id);
            }
        }
        if ((n.at("op") == "import" || n.at("op") == "auto_rig") && n.contains("path")) {
            semantic["glb_scene_version"] = 2;
            fs::path source = n.at("path").get<std::string>();
            if (source.is_relative()) {
                source = path.parent_path() / source;
            }
            source = fs::weakly_canonical(source);
            n["path"] = source.string();
            if (!fs::is_regular_file(source)) {
                throw std::runtime_error("source file missing: " + source.string());
            }
            if (!sampleSeconds || !animatesOutput) {
                std::ifstream f(source, std::ios::binary);
                if (!f) {
                    throw std::runtime_error("source file unreadable: " + source.string());
                }
                std::string bytes((std::istreambuf_iterator<char>(f)), {});
                semantic["source_fingerprint"] = hash(bytes);
            } else {
                semantic["source_revision"] = {
                    fs::file_size(source), fs::last_write_time(source).time_since_epoch().count()};
            }
            semantic["path"] = source.string();
        }
        J clothGuides;
        fs::path clothGuidePath;
        if (n.at("op") == "cloth_layer" || n.at("op") == "cloth_cut" || n.at("op") == "cloth_fray") {
            clothGuidePath = path.parent_path() / n.at("guides").get<std::string>();
            try {
                clothGuides = load(clothGuidePath);
            } catch (const std::exception& error) {
                clothGuideError(n, clothGuidePath, error);
            }
            semantic["guide_fingerprint"] = hash(clothGuides.dump());
        }
        if (n.at("op") == "contour_relief" || n.at("op") == "surface_relief" ||
            n.at("op") == "garment_panels") {
            for (const char* fkey : {"guides", "from_reference"}) {
                if (n.contains(fkey) && n.at(fkey).is_string()) {
                    const fs::path dep =
                        (path.parent_path() / n.at(fkey).get<std::string>()).lexically_normal();
                    if (!fs::is_regular_file(dep))
                        throw std::runtime_error(n.at("op").get<std::string>() + " missing " +
                                                 fkey + ": " + dep.string());
                    semantic[std::string(fkey) + "_rev"] = {
                        fs::file_size(dep), fs::last_write_time(dep).time_since_epoch().count()};
                }
            }
        }
        if (n.at("op") == "retarget") {
            fs::path motionSrc = n.at("motion_source").get<std::string>();
            if (motionSrc.is_relative()) {
                motionSrc = path.parent_path() / motionSrc;
            }
            motionSrc = fs::weakly_canonical(motionSrc);
            n["motion_source"] = motionSrc.string();
            if (!fs::is_regular_file(motionSrc)) {
                throw std::runtime_error("retarget source GLB missing: " + motionSrc.string());
            }
            if (!sampleSeconds || !animatesOutput) {
                std::ifstream f(motionSrc, std::ios::binary);
                std::string bytes((std::istreambuf_iterator<char>(f)), {});
                semantic["motion_fingerprint"] = hash(bytes);
            } else {
                semantic["motion_fingerprint"] = {
                    fs::file_size(motionSrc),
                    fs::last_write_time(motionSrc).time_since_epoch().count()};
            }
            semantic["motion_source"] = motionSrc.string();
        }

        std::optional<RecipeResult> includedSubRecipe;
        std::map<std::string, std::string> includedMaterialAliases;
        bool reusableChild = true;
        if (n.at("op") == "include") {
            fs::path childPath = n.at("path").get<std::string>();
            if (childPath.is_relative()) {
                childPath = path.parent_path() / childPath;
            }
            childPath = fs::weakly_canonical(childPath);
            std::map<std::string, std::string> childOverrides;
            if (n.contains("overrides")) {
                for (auto& [k, v] : n.at("overrides").items()) {
                    childOverrides[k] = v.get<std::string>();
                }
            }
            includedSubRecipe = buildRecipeImpl(childPath.string(), cache.string(), sampleSeconds,
                                                childOverrides, forceLoop, includeDepth + 1,
                                                &reusableChild);
            // Keep child-authored materials available to the parent's baker, including on cache
            // hits. Explicit parent definitions override children. Distinct sibling definitions
            // can share their local name without repainting one another.
            const auto childMaterials = includedSubRecipe->recipe.value("materials", J::object());
            for (const auto& [name, material] : childMaterials.items()) {
                auto& definitions = recipe["materials"];
                if (!definitions.contains(name) || definitions.at(name) == material) {
                    definitions[name] = material;
                } else if (!declaredMaterials.contains(name)) {
                    auto alias = name.substr(0, 80) + "." + hash(material.dump());
                    auto aliased = material;
                    aliased["name"] = alias;
                    while (definitions.contains(alias) && definitions.at(alias) != aliased) {
                        alias = "_" + hash(alias);
                        aliased["name"] = alias;
                    }
                    definitions[alias] = std::move(aliased);
                    includedMaterialAliases[name] = alias;
                }
            }
            animatesOutput = !includedSubRecipe->report.at("animated_outputs").empty();
            if (!includedSubRecipe->report.at("spatial_pass").get<bool>()) {
                pass = false;
                for (auto assertion : includedSubRecipe->report.at("assertions")) {
                    if (!assertion.at("pass").get<bool>()) {
                        J chain = J::array({id});
                        for (const auto& child : assertion.value("include_chain", J::array()))
                            chain.push_back(child);
                        assertion["include_chain"] = std::move(chain);
                        checks.push_back(std::move(assertion));
                    }
                }
            }
            J subKeys = J::array();
            for (const auto& en : includedSubRecipe->report["nodes"]) {
                subKeys.push_back(en.at("key"));
            }
            semantic["path"] = childPath.string();
            semantic["child_keys"] = subKeys;
            semantic["child_outputs"] = includedSubRecipe->outputs;
            if (!childMaterials.empty()) semantic["material_fingerprint"] = hash(childMaterials.dump());
            if (!includedMaterialAliases.empty()) semantic["material_aliases"] = includedMaterialAliases;
        }
        if (n.at("op") == "cut" || n.at("op") == "fracture")
            semantic["cut_surface_version"] = 2;
        animated[id] = animatesOutput;
        const bool dynamic = sampleSeconds.has_value() && animatesOutput;

        std::string signature = J({{"compiler", "forge.recipe/1.4"},
                                   {"node", semantic},
                                   {"dependencies", dependencies}})
                                    .dump();
        std::string key = hash(signature);
        auto file = cache / (key + ".json");
        Asset output;
        bool hit = false;
        static const std::set<std::string> kBlenderNonCachedOps = {
            "mesh_select",       "extrude_faces",    "inset_faces",      "loop_cut",
            "bridge_loops",      "fill_holes",       "dissolve_region",  "tris_to_quads",
            "knife_project",     "bisect_mesh",      "symmetrize_mesh",  "mesh_clean",
            "voxel_remesh",      "quad_remesh",      "subdivide_smooth", "bevel_edges",
            "solidify",          "shrinkwrap",       "weld_vertices",    "smooth_mesh",
            "corrective_smooth", "lattice_deform",   "surface_deform",   "laplacian_deform",
            "skin_mesh",         "sculpt_goal",      "uv_seams",         "uv_unwrap",
            "uv_pack",           "bake_maps",        "weighted_normals", "data_transfer",
            "dirt_pass",         "heat_weights",     "weight_edit",      "rig_constraints",
            "corrective_shapes", "rig_template",     "skeleton_edit",    "clip_curves",
            "clip_filter",       "nla_layer",        "mirror_clip",      "pose_library",
            "xpbd_cloth",        "hair_strands",     "bake_sim",         "scatter_instances",
            "sdf_union",         "sdf_subtract",     "sdf_intersect",    "sdf_fillet",
            "sdf_offset",        "sdf_smooth",       "svg_extrude",      "import_mesh",
            "export_scene",      "path_trace_render"};
        bool nonCachedOp =
            (kBlenderNonCachedOps.contains(n.at("op").get<std::string>()) ||
             (n.at("op") == "extrude" && n.contains("profile") && n.at("profile").is_string()) ||
             n.at("op") == "retarget" || n.at("op") == "gait" || n.at("op") == "grip" ||
             n.at("op") == "drape" || n.at("op") == "secondary_motion" ||
             n.at("op") == "motion_physics" || n.at("op") == "animate" ||
             n.at("op") == "foot_fix" || n.at("op") == "trajectory" || n.at("op") == "ragdoll" ||
             n.at("op") == "hold" || n.at("op") == "motion_match" || n.at("op") == "twist_spread" ||
             n.at("op") == "keep_clear" || n.at("op") == "crowd_bake" || n.at("op") == "character_package" ||
             n.at("op") == "facial_morphs" || n.at("op") == "bio_entity" ||
             n.at("op") == "reconstruct_sheet" || n.value("reproject_pbr", false) || !reusableChild);
        for (auto& dependency : inputs) {
            nonCachedOp = nonCachedOp || nonCachedMap[dependency];
        }
        nonCachedMap[id] = nonCachedOp;
        if (!dynamic && !nonCachedOp && fs::exists(file)) {
            auto record = load(file);
            if (record.value("signature", "") == signature) {
                output = decode(record.at("asset"));
                hit = true;
            }
        }
        auto input = [&](size_t index) -> const Asset& {
            if (index >= inputs.size()) {
                throw std::invalid_argument("missing input for " + id);
            }
            return result.assets.at(inputs[index]);
        };
        if (!hit) {
            std::string op = n.at("op");
            if (op == "include") {
                auto& child = *includedSubRecipe;
                std::map<std::string, Socket> namedSockets;
                for (const auto& name : child.outputs)
                    for (const auto& [socket, frame] : child.assets.at(name).sockets)
                        namedSockets[name + "." + socket] = frame;

                if (child.outputs.size() == 1) {
                    output = std::move(child.assets.at(child.outputs.front()));
                } else {
                    std::vector<Mesh> meshes, shards;
                    for (const auto& name : child.outputs) {
                        const auto& asset = child.assets.at(name);
                        meshes.push_back(asset.mesh);
                        shards.insert(shards.end(), asset.shards.begin(), asset.shards.end());
                    }
                    output = anchored(combineDisjointMeshes(meshes));
                    output.shards = std::move(shards);
                }
                output.sockets.merge(namedSockets);
                if (!includedMaterialAliases.empty()) {
                    auto renameMaterials = [&](Mesh& mesh) {
                        for (auto& material : mesh.faceMaterials) {
                            if (auto alias = includedMaterialAliases.find(material);
                                alias != includedMaterialAliases.end()) material = alias->second;
                        }
                    };
                    renameMaterials(output.mesh);
                    for (auto& shard : output.shards) renameMaterials(shard);
                    if (output.rig) renameMaterials(output.rig->mesh);
                }
            } else if (op == "select_state") {
                output = input(0);
            } else if (op == "auto_rig") {
                Mesh rawMesh = n.contains("path") ? importGLB(n.at("path")).mesh : input(0).mesh;
                std::string arch = n.value("archetype", n.value("template", "humanoid"));
                std::string handsMode = n.value("hands", "wrist");
                if (handsMode != "wrist" && handsMode != "articulated") {
                    throw std::invalid_argument("auto_rig hands must be 'wrist' or 'articulated'");
                }
                auto rigged = std::make_shared<RiggedModel>(
                    autoRig(rawMesh, arch, n.value("height", 0.0), handsMode == "articulated"));
                std::vector<std::array<float, 4>> restRots;
                for (const auto& rj : rigged->joints) {
                    restRots.push_back(rj.localRotation);
                }
                Vec3 rootT = rigged->joints.empty() ? Vec3{} : rigged->joints[0].localTranslation;
                output = evaluateRigPose(*rigged, restRots, rootT);
                output.rig = std::move(rigged);
            } else if (op == "grip") {
                const Asset& baseChar = input(0);
                if (!baseChar.rig) {
                    throw std::invalid_argument("grip input '" + inputs[0] +
                                                "' must be a rigged character");
                }
                const Mesh* targetMesh = inputs.size() > 1 ? &input(1).mesh : nullptr;
                auto gr = solveHandGrip(*baseChar.rig, targetMesh, n.value("hand", "right"),
                                        n.value("style", "power"));
                output = std::move(gr.posed);
                output.rig = std::make_shared<RiggedModel>(std::move(gr.rig));
                output.gripQuality = std::make_shared<GripQualityReport>(std::move(gr.quality));
            } else if (op == "gait") {
                const Asset& baseChar = input(0);
                if (!baseChar.rig) {
                    throw std::invalid_argument("gait input '" + inputs[0] +
                                                "' must be a rigged creature or character");
                }
                GaitOptions gopts;
                gopts.style = n.value("style", "walk");
                gopts.speedMps = n.value("speed", 1.4);
                gopts.durationSeconds = n.value("duration", 1.2);
                gopts.sampleTimeSeconds = n.value("time", 0.3);
                gopts.loop = n.value("loop", true) || forceLoop;
                auto gr = synthesizeProceduralGait(*baseChar.rig, gopts);
                output = std::move(gr.posedSample);
                output.rig = std::make_shared<RiggedModel>(std::move(gr.rig));
                output.activeClip = std::make_shared<RigAnimationClip>(std::move(gr.clip));
                output.gaitQuality = std::make_shared<GaitQualityReport>(std::move(gr.quality));
            } else if (op == "facial_morphs") {
                const Asset& baseAsset = input(0);
                std::shared_ptr<RiggedModel> rigCopy;
                if (baseAsset.rig) {
                    rigCopy = std::make_shared<RiggedModel>(*baseAsset.rig);
                }
                auto ms = synthesizeFacialMorphs(baseAsset.mesh, n.value("preset", "expressions"),
                                                 rigCopy.get());
                std::string activeTarget = n.value("active", "");
                double activeW = n.value("weight", 1.0);
                Mesh displayMesh = activeTarget.empty()
                                       ? ms.refinedBaseMesh
                                       : evaluateMorphTargets(ms.refinedBaseMesh, ms.targets,
                                                              activeTarget, activeW);
                output = anchored(std::move(displayMesh));
                for (const auto& [sk, sv] : baseAsset.sockets) {
                    output.sockets[sk] = sv;
                }
                if (rigCopy) {
                    if (!activeTarget.empty()) {
                        for (auto& mt : rigCopy->morphTargets) {
                            if (mt.name == activeTarget) {
                                mt.defaultWeight = float(activeW);
                            }
                        }
                    }
                    output.rig = std::move(rigCopy);
                }
                output.morphTargets =
                    std::make_shared<std::vector<MorphTarget>>(std::move(ms.targets));
                output.morphIntegrity =
                    std::make_shared<MorphIntegrityReport>(std::move(ms.integrity));
            } else if (op == "drape") {
                const Asset& clothAsset = input(0);
                std::vector<Mesh> cols;
                if (inputs.size() > 1) {
                    cols.push_back(input(1).mesh);
                }
                DrapeOptions dopts;
                dopts.pinMode = n.value("pin", "none");
                dopts.durationSeconds = n.value("duration", 0.85);
                dopts.compliance = n.value("compliance", 1e-4);
                dopts.bendCompliance = n.value("bend", 2e-3);
                dopts.damping = n.value("damping", 0.25);
                dopts.floorY = n.value("floor", 0.0);
                if (n.contains("wind")) {
                    dopts.wind = vec(n.at("wind"));
                }
                auto dr = drapeSoftBody(clothAsset.mesh, cols, dopts);
                output = anchored(std::move(dr.mesh));
                output.drapeReport = std::make_shared<DrapeReport>(std::move(dr.report));
            } else if (op == "secondary_motion") {
                const Asset& charAsset = input(0);
                if (!charAsset.rig) {
                    throw std::invalid_argument(
                        "secondary_motion primary input must be a rigged character");
                }
                const Asset& partAsset = input(1);
                const RigAnimationClip* inClip = nullptr;
                if (charAsset.activeClip) {
                    inClip = charAsset.activeClip.get();
                } else if (charAsset.retargeted) {
                    inClip = &charAsset.retargeted->clip;
                }
                SecondaryChainOptions sopts;
                sopts.attachBone = n.value("attach_bone", "Spine1");
                sopts.chainPrefix = n.value("prefix", "Cape");
                sopts.segments = n.value("segments", 5);
                sopts.stiffness = n.value("stiffness", 0.45);
                sopts.damping = n.value("damping", 0.18);
                sopts.sampleTimeSeconds = n.value("time", 0.4);
                sopts.fallbackDurationSeconds = n.value("duration", 1.2);
                if (n.contains("wind")) {
                    sopts.wind = vec(n.at("wind"));
                }
                auto sr =
                    simulateSecondaryBoneChains(*charAsset.rig, inClip, partAsset.mesh, sopts);
                output = std::move(sr.posedSample);
                output.rig = std::make_shared<RiggedModel>(std::move(sr.rig));
                output.activeClip = std::make_shared<RigAnimationClip>(std::move(sr.clip));
                output.secondaryReport =
                    std::make_shared<SecondaryMotionReport>(std::move(sr.report));
                output.retargeted = charAsset.retargeted;
            } else if (op == "animate") {
                const Asset& character = input(0);
                if (!character.rig) {
                    throw std::invalid_argument("animate input '" + inputs[0] +
                                                "' must be a rigged character");
                }
                fs::path keyFile = n.at("keys").get<std::string>();
                if (keyFile.is_relative())
                    keyFile = path.parent_path() / keyFile;
                AnimateOptions aopts;
                auto keys = loadPoseKeys(keyFile.string(), aopts);
                aopts.fps = n.value("fps", aopts.fps);
                aopts.sampleTimeSeconds = n.value("time", 0.0);
                aopts.loop = n.value("loop", false) || forceLoop;
                std::optional<PoseModel> learned;
                if (n.contains("model")) {
                    fs::path modelFile = n.at("model").get<std::string>();
                    if (modelFile.is_relative())
                        modelFile = path.parent_path() / modelFile;
                    learned = loadPoseModel(modelFile.string());
                    aopts.poseModel = &*learned;
                }
                auto ar = animateKeys(*character.rig, keys, aopts);
                output = std::move(ar.posedSample);
                output.rig = std::make_shared<RiggedModel>(std::move(ar.rig));
                output.activeClip = std::make_shared<RigAnimationClip>(std::move(ar.clip));
                output.animationReport = std::make_shared<AnimationReport>(std::move(ar.report));
            } else if (op == "character_package") {
                std::vector<PackageClip> packClips;
                std::shared_ptr<RiggedModel> packRig;
                size_t fingerprint = 1469598103934665603ull;
                for (size_t i = 0; i < inputs.size(); ++i) {
                    const Asset& moving = input(i);
                    const RigAnimationClip* inClip = moving.activeClip.get();
                    if (!inClip && moving.retargeted)
                        inClip = &moving.retargeted->clip;
                    if (!moving.rig || !inClip)
                        throw std::invalid_argument("character_package input '" + inputs[i] +
                                                    "' has no clip; pass retarget, motion_match, hold or other clip nodes");
                    if (!packRig)
                        packRig = moving.rig;
                    else if (moving.rig->joints.size() != packRig->joints.size() ||
                             moving.rig->mesh.positions.size() != packRig->mesh.positions.size())
                        throw std::invalid_argument(
                            "character_package input '" + inputs[i] + "' is not the same character as '" + inputs[0] +
                            "'; give every clip the same model and the same held prop");
                    packClips.push_back({inputs[i], inClip, moving.rig.get()});
                    fingerprint = (fingerprint ^ inClip->frames.size()) * 1099511628211ull;
                    for (const auto& frame : inClip->frames) {
                        auto mix = [&](float v) {
                            uint32_t bits;
                            std::memcpy(&bits, &v, 4);
                            fingerprint = (fingerprint ^ bits) * 1099511628211ull;
                        };
                        mix(float(frame.rootTranslation.x)), mix(float(frame.rootTranslation.y)), mix(float(frame.rootTranslation.z));
                        for (const auto& q : frame.localRotations)
                            mix(q[0]), mix(q[1]), mix(q[2]), mix(q[3]);
                    }
                }
                CharacterPackageOptions popts;
                popts.name = n.value("name", id);
                popts.heightM = n.value("height", 0.0);
                popts.inPlace = n.value("in_place", false);
                J packKey = n;
                packKey.erase("time");
                const std::string key = std::to_string(fingerprint) + "|" + packKey.dump();
                static std::mutex packMutex;
                static std::map<std::string, std::shared_ptr<CharacterPackage>> packCache;
                std::shared_ptr<CharacterPackage> packed;
                {
                    std::lock_guard<std::mutex> lock(packMutex);
                    if (auto found = packCache.find(key); found != packCache.end())
                        packed = found->second;
                }
                if (!packed) {
                    packed = std::make_shared<CharacterPackage>(packCharacter(*packRig, packClips, popts));
                    std::lock_guard<std::mutex> lock(packMutex);
                    packCache[key] = packed;
                }
                // Show the packaged character, clips one after another.
                double t = std::max(0.0, n.value("time", 0.0)), total = 0;
                for (const auto& clip : packed->clips)
                    total += clip.durationSeconds + 1.0 / 30.0;
                t = std::fmod(t, std::max(1e-6, total));
                const RigAnimationFrame* shown = &packed->clips.front().frames.front();
                for (const auto& clip : packed->clips) {
                    const double length = clip.durationSeconds + 1.0 / 30.0;
                    if (t < length) {
                        shown = &clip.frames[std::min(clip.frames.size() - 1, size_t(t * 30.0 + 0.5))];
                        break;
                    }
                    t -= length;
                }
                output = evaluateRigPose(packed->rig, shown->localRotations, shown->rootTranslation);
                output.rig = std::shared_ptr<RiggedModel>(packed, &packed->rig);
                output.package = packed;
                output.animationReport = std::make_shared<AnimationReport>(packed->report);
            } else if (op == "crowd_bake") {
                std::vector<CrowdClip> crowdClips;
                std::shared_ptr<RiggedModel> crowdRig;
                size_t fingerprint = 1469598103934665603ull;
                for (size_t i = 0; i < inputs.size(); ++i) {
                    const Asset& moving = input(i);
                    const RigAnimationClip* inClip = moving.activeClip.get();
                    if (!inClip && moving.retargeted)
                        inClip = &moving.retargeted->clip;
                    if (!moving.rig || !inClip)
                        throw std::invalid_argument("crowd_bake input '" + inputs[i] +
                                                    "' has no clip; pass retarget, motion_match or other clip nodes");
                    if (!crowdRig)
                        crowdRig = moving.rig;
                    else if (moving.rig->joints.size() != crowdRig->joints.size() ||
                             moving.rig->mesh.positions.size() != crowdRig->mesh.positions.size())
                        throw std::invalid_argument("crowd_bake input '" + inputs[i] +
                                                    "' is a different character from '" + inputs[0] + "'");
                    crowdClips.push_back({inputs[i], inClip});
                    fingerprint = (fingerprint ^ inClip->frames.size()) * 1099511628211ull;
                    for (const auto& frame : inClip->frames) {
                        auto mix = [&](float v) {
                            uint32_t bits;
                            std::memcpy(&bits, &v, 4);
                            fingerprint = (fingerprint ^ bits) * 1099511628211ull;
                        };
                        mix(float(frame.rootTranslation.x)), mix(float(frame.rootTranslation.y)), mix(float(frame.rootTranslation.z));
                        for (const auto& q : frame.localRotations)
                            mix(q[0]), mix(q[1]), mix(q[2]), mix(q[3]);
                    }
                }
                CrowdBakeOptions bopts;
                bopts.name = n.value("name", id);
                bopts.fps = n.value("fps", bopts.fps);
                bopts.maxTriangles = size_t(n.value("triangles", double(bopts.maxTriangles)));
                bopts.heightM = n.value("height", 0.0);
                J bakeKey = n;
                bakeKey.erase("time");
                const std::string key = std::to_string(fingerprint) + "|" + bakeKey.dump();
                static std::mutex bakeMutex;
                static std::map<std::string, std::shared_ptr<CrowdBake>> bakeCache;
                std::shared_ptr<CrowdBake> baked;
                {
                    std::lock_guard<std::mutex> lock(bakeMutex);
                    if (auto found = bakeCache.find(key); found != bakeCache.end())
                        baked = found->second;
                }
                if (!baked) {
                    baked = std::make_shared<CrowdBake>(bakeCrowd(*crowdRig, crowdClips, bopts));
                    std::lock_guard<std::mutex> lock(bakeMutex);
                    bakeCache[key] = baked;
                }
                // What is shown is the reduced model as an engine will decode it from the textures.
                output.mesh = crowdBakeAt(*baked, n.value("time", 0.0));
                output.crowd = baked;
                output.animationReport = std::make_shared<AnimationReport>(baked->report);
            } else if (op == "motion_match") {
                const Asset& character = input(0);
                std::shared_ptr<RiggedModel> matchRig = character.rig;
                if (const auto& inNode = nodes.at(inputs[0]); inNode.at("op") == "import") {
                    // Routes and speeds are in metres, so an imported character is loaded at its stated height.
                    fs::path inGlb = inNode.at("path").get<std::string>();
                    if (inGlb.is_relative())
                        inGlb = path.parent_path() / inGlb;
                    matchRig = std::make_shared<RiggedModel>(loadRiggedGLB(fs::canonical(inGlb).string()));
                    if (inNode.contains("height")) {
                        const Metrics native = inspect(matchRig->mesh);
                        scaleRig(*matchRig, inNode.at("height").get<double>() /
                                                std::max(1e-6, native.maximum.y - native.minimum.y));
                    }
                } else if (!matchRig) {
                    throw std::invalid_argument("motion_match input '" + inputs[0] +
                                                "' has no skeleton; import a skinned GLB or use auto_rig");
                }
                fs::path indexFile = n.at("index").get<std::string>();
                if (indexFile.is_relative())
                    indexFile = path.parent_path() / indexFile;
                static std::mutex indexMutex;
                static std::map<std::string, std::shared_ptr<MotionIndex>> indexCache;
                std::shared_ptr<MotionIndex> motionIndex;
                {
                    std::lock_guard<std::mutex> lock(indexMutex);
                    auto& slot = indexCache[indexFile.string()];
                    if (!slot)
                        slot = std::make_shared<MotionIndex>(loadMotionIndex(indexFile.string()));
                    motionIndex = slot;
                }
                auto list = [&](const char* key, std::vector<std::string> fallback) {
                    if (!n.contains(key))
                        return fallback;
                    std::vector<std::string> out;
                    const std::string text = n.at(key).get<std::string>();
                    for (size_t at = 0; at <= text.size();) {
                        size_t comma = std::min(text.find(',', at), text.size());
                        std::string item = text.substr(at, comma - at);
                        item.erase(0, item.find_first_not_of(' '));
                        item.erase(item.find_last_not_of(' ') + 1);
                        if (!item.empty())
                            out.push_back(item);
                        at = comma + 1;
                    }
                    return out;
                };
                MotionMatchOptions mopts;
                {
                    // "0,0 > 0,4 > 3,4": ground points in metres, x then z.
                    const std::string text = n.at("route").get<std::string>();
                    for (size_t at = 0; at <= text.size();) {
                        size_t arrow = std::min(text.find('>', at), text.size());
                        const std::string point = text.substr(at, arrow - at);
                        const size_t comma = point.find(',');
                        try {
                            if (comma == std::string::npos)
                                throw std::invalid_argument("");
                            mopts.route.push_back({std::stod(point.substr(0, comma)), 0, std::stod(point.substr(comma + 1))});
                        } catch (const std::exception&) {
                            throw std::invalid_argument("motion_match route must look like \"0,0 > 0,4 > 3,4\" "
                                                        "(x,z ground points in metres)");
                        }
                        at = arrow + 1;
                    }
                }
                mopts.speedMps = n.value("speed", mopts.speedMps);
                if (n.contains("facing"))
                    mopts.facingDeg = n.at("facing").get<double>();
                mopts.durationSeconds = n.value("duration", 0.0);
                mopts.settleSeconds = n.value("settle", mopts.settleSeconds);
                mopts.blendSeconds = n.value("blend", mopts.blendSeconds);
                mopts.follow = n.value("follow", mopts.follow);
                mopts.stickiness = n.value("stickiness", mopts.stickiness);
                mopts.kinds = list("kinds", mopts.kinds);
                mopts.packs = list("packs", {});
                mopts.words = list("words", {});
                mopts.exclude = list("exclude", {});
                mopts.sampleTimeSeconds = n.value("time", 0.0);
                mopts.clipName = id;
                const std::string libraryRoot = motionIndex->libraryRoot;
                // The clip does not depend on the sample time; captures ask for it once per frame.
                J matchKey = n;
                matchKey.erase("time");
                const std::string cacheKey = signatures.at(inputs[0]) + "|" + indexFile.string() + "|" + matchKey.dump();
                struct Matched {
                    std::shared_ptr<RiggedModel> rig;
                    std::shared_ptr<RigAnimationClip> clip;
                    std::shared_ptr<AnimationReport> report;
                };
                static std::map<std::string, Matched> matchCache;
                Matched matched;
                {
                    std::lock_guard<std::mutex> lock(indexMutex);
                    if (auto found = matchCache.find(cacheKey); found != matchCache.end())
                        matched = found->second;
                }
                if (!matched.clip) {
                    auto mr = matchMotion(*matchRig, *motionIndex, mopts, [&](const MotionIndexClip& source) {
                        RetargetOptions ropts;
                        return retargetAnimation(*matchRig,
                                                 motionSourceAsGLB((fs::path(libraryRoot) / source.file).string()), ropts)
                            .clip;
                    });
                    matched = {std::make_shared<RiggedModel>(std::move(mr.rig)),
                               std::make_shared<RigAnimationClip>(std::move(mr.clip)),
                               std::make_shared<AnimationReport>(std::move(mr.report))};
                    std::lock_guard<std::mutex> lock(indexMutex);
                    matchCache[cacheKey] = matched;
                }
                const auto& frames = matched.clip->frames;
                const size_t sample = std::min(frames.size() - 1,
                                               size_t(std::llround(std::max(0.0, mopts.sampleTimeSeconds) * 30.0)));
                output = evaluateRigPose(*matched.rig, frames[sample].localRotations, frames[sample].rootTranslation);
                output.rig = matched.rig;
                output.activeClip = matched.clip;
                output.animationReport = matched.report;
            } else if (op == "hold") {
                const Asset& moving = input(0);
                const RigAnimationClip* inClip = moving.activeClip.get();
                if (!inClip && moving.retargeted)
                    inClip = &moving.retargeted->clip;
                if (!moving.rig || !inClip) {
                    throw std::invalid_argument(
                        "hold input '" + inputs[0] +
                        "' has no clip; pass a retarget, animate, gait or motion_physics node");
                }
                HoldOptions hopts;
                hopts.hand = n.value("hand", "right");
                if (n.contains("offset"))
                    hopts.offset = vec(n.at("offset"));
                if (n.contains("rotation_degrees"))
                    hopts.rotateDeg = vec(n.at("rotation_degrees"));
                hopts.curl = n.value("curl", hopts.curl);
                hopts.support = n.value("support", false);
                hopts.supportOffset = n.value("support_offset", hopts.supportOffset);
                hopts.lock = n.value("lock", true);
                hopts.loop = n.value("loop", false) || forceLoop;
                hopts.sampleTimeSeconds = n.value("time", 0.0);
                auto hr = holdProp(*moving.rig, *inClip, input(1).mesh, hopts);
                output = std::move(hr.posedSample);
                output.rig = std::make_shared<RiggedModel>(std::move(hr.rig));
                output.activeClip = std::make_shared<RigAnimationClip>(std::move(hr.clip));
                output.animationReport = std::make_shared<AnimationReport>(std::move(hr.report));
            } else if (op == "foot_fix" || op == "trajectory" || op == "ragdoll" || op == "twist_spread" || op == "keep_clear") {
                const Asset& moving = input(0);
                const RigAnimationClip* inClip = moving.activeClip.get();
                if (!inClip && moving.retargeted)
                    inClip = &moving.retargeted->clip;
                if (!moving.rig || !inClip) {
                    throw std::invalid_argument(
                        op + " input '" + inputs[0] +
                        "' has no clip; pass an animate, gait, retarget or motion_physics node");
                }
                Metrics bounds = inspect(moving.rig->mesh);
                const double tall = std::max(1e-3, bounds.maximum.y - bounds.minimum.y);
                const bool loopClip = n.value("loop", false) || forceLoop;
                ClipResult cr;
                if (op == "foot_fix") {
                    FootFixOptions fopts;
                    std::string names = n.value("joints", "");
                    for (size_t at = 0; at <= names.size() && !names.empty();) {
                        size_t comma = std::min(names.find(',', at), names.size());
                        std::string name = names.substr(at, comma - at);
                        name.erase(0, name.find_first_not_of(' '));
                        name.erase(name.find_last_not_of(' ') + 1);
                        if (!name.empty())
                            fopts.joints.push_back(name);
                        at = comma + 1;
                    }
                    fopts.floorY = n.value("floor", 0.0);
                    if (n.contains("contact_height"))
                        fopts.contactHeightFraction = n.at("contact_height").get<double>() / tall;
                    if (n.contains("max_speed"))
                        fopts.maxSpeedFraction = n.at("max_speed").get<double>() / tall;
                    fopts.blendFrames = n.value("blend_frames", fopts.blendFrames);
                    fopts.inPlace = n.value("in_place", false);
                    fopts.loop = loopClip;
                    fopts.sampleTimeSeconds = n.value("time", 0.0);
                    cr = fixFootSlide(*moving.rig, *inClip, fopts);
                } else if (op == "keep_clear") {
                    ClearOptions copts;
                    copts.marginM = n.value("margin", copts.marginM);
                    copts.loop = loopClip;
                    copts.sampleTimeSeconds = n.value("time", 0.0);
                    // Captures ask once per frame; the cleared clip only depends on the clip that came in.
                    size_t fingerprint = inClip->frames.size() * 1469598103934665603ull + moving.rig->joints.size();
                    for (const auto& frame : inClip->frames) {
                        auto mix = [&](float v) {
                            uint32_t bits;
                            std::memcpy(&bits, &v, 4);
                            fingerprint = (fingerprint ^ bits) * 1099511628211ull;
                        };
                        mix(float(frame.rootTranslation.x)), mix(float(frame.rootTranslation.y)), mix(float(frame.rootTranslation.z));
                        for (const auto& q : frame.localRotations)
                            mix(q[0]), mix(q[1]), mix(q[2]), mix(q[3]);
                    }
                    const std::string clearKey = std::to_string(fingerprint) + "|" + J(copts.marginM).dump();
                    static std::mutex clearMutex;
                    static std::map<std::string, std::shared_ptr<ClipResult>> clearCache;
                    std::shared_ptr<ClipResult> cleared;
                    {
                        std::lock_guard<std::mutex> lock(clearMutex);
                        if (auto found = clearCache.find(clearKey); found != clearCache.end())
                            cleared = found->second;
                    }
                    if (!cleared) {
                        cleared = std::make_shared<ClipResult>(keepArmsClear(*moving.rig, *inClip, copts));
                        std::lock_guard<std::mutex> lock(clearMutex);
                        clearCache[clearKey] = cleared;
                    }
                    cr = *cleared;
                    const size_t at = std::min(cr.clip.frames.size() - 1,
                                               size_t(std::llround(std::max(0.0, copts.sampleTimeSeconds) * 30.0)));
                    cr.posedSample = evaluateRigPose(cr.rig, cr.clip.frames[at].localRotations, cr.clip.frames[at].rootTranslation);
                } else if (op == "twist_spread") {
                    TwistOptions topts;
                    std::string names = n.value("joints", "");
                    for (size_t at = 0; at <= names.size() && !names.empty();) {
                        size_t comma = std::min(names.find(',', at), names.size());
                        std::string name = names.substr(at, comma - at);
                        name.erase(0, name.find_first_not_of(' '));
                        name.erase(name.find_last_not_of(' ') + 1);
                        if (!name.empty())
                            topts.joints.push_back(name);
                        at = comma + 1;
                    }
                    topts.feet = n.value("feet", false);
                    topts.amount = n.value("amount", topts.amount);
                    topts.loop = loopClip;
                    topts.sampleTimeSeconds = n.value("time", 0.0);
                    cr = spreadTwist(*moving.rig, *inClip, topts);
                } else if (op == "trajectory") {
                    TrajectoryOptions topts;
                    topts.joint = n.value("joint", "");
                    topts.smooth = n.value("smooth", 0.0);
                    topts.loop = loopClip;
                    topts.sampleTimeSeconds = n.value("time", 0.0);
                    cr = editTrajectory(*moving.rig, *inClip, topts);
                } else {
                    RagdollOptions ropts;
                    ropts.startSeconds = n.value("start", 0.0);
                    ropts.durationSeconds = n.value("duration", ropts.durationSeconds);
                    ropts.gravity = n.value("gravity", ropts.gravity);
                    ropts.floorY = n.value("floor", 0.0);
                    ropts.friction = n.value("friction", ropts.friction);
                    ropts.massKg = n.value("mass", ropts.massKg);
                    ropts.swingLimitDeg = n.value("swing", ropts.swingLimitDeg);
                    ropts.twistLimitDeg = n.value("twist", ropts.twistLimitDeg);
                    ropts.sampleTimeSeconds = n.value("time", 0.0);
                    cr = simulateRagdoll(*moving.rig, *inClip, ropts);
                }
                output = std::move(cr.posedSample);
                output.activeClip = std::make_shared<RigAnimationClip>(cr.clip);
                if (moving.retargeted && moving.rig.get() == &moving.retargeted->targetRig) {
                    auto carried = std::make_shared<RetargetResult>(*moving.retargeted);
                    carried->clip = std::move(cr.clip);
                    output.rig = std::shared_ptr<RiggedModel>(carried, &carried->targetRig);
                    output.retargeted = std::move(carried);
                } else {
                    output.rig = std::make_shared<RiggedModel>(std::move(cr.rig));
                }
                output.animationReport = std::make_shared<AnimationReport>(std::move(cr.report));
            } else if (op == "motion_physics") {
                const Asset& moving = input(0);
                const RigAnimationClip* inClip = moving.activeClip.get();
                if (!inClip && moving.retargeted)
                    inClip = &moving.retargeted->clip;
                if (!moving.rig || !inClip) {
                    throw std::invalid_argument(
                        "motion_physics input '" + inputs[0] +
                        "' has no clip; pass a gait, retarget or secondary_motion node");
                }
                MotionPhysicsOptions popts;
                popts.gravity = n.value("gravity", popts.gravity);
                popts.floorY = n.value("floor", popts.floorY);
                if (n.contains("contact_height")) {
                    Metrics bounds = inspect(moving.rig->mesh);
                    popts.contactHeightFraction = n.at("contact_height").get<double>() /
                                                  std::max(1e-3, bounds.maximum.y - bounds.minimum.y);
                }
                popts.correctBallistic = n.value("correct", true);
                popts.correctRotation = popts.correctBallistic && n.value("rotation", true);
                popts.maxRotationCorrectionDeg =
                    n.value("max_rotation", popts.maxRotationCorrectionDeg);
                popts.followThrough = n.value("follow_through", 0.0);
                popts.followThroughFrom = n.value("from", "");
                popts.contactBlendFrames = n.value("blend_frames", popts.contactBlendFrames);
                popts.sampleTimeSeconds = n.value("time", 0.0);
                popts.loop = n.value("loop", false) || forceLoop;
                auto pr = applyMotionPhysics(*moving.rig, *inClip, popts);
                output = std::move(pr.posedSample);
                output.activeClip = std::make_shared<RigAnimationClip>(pr.clip);
                if (moving.retargeted && moving.rig.get() == &moving.retargeted->targetRig) {
                    // Keep the imported character's original file for publication.
                    auto carried = std::make_shared<RetargetResult>(*moving.retargeted);
                    carried->clip = std::move(pr.clip);
                    output.rig = std::shared_ptr<RiggedModel>(carried, &carried->targetRig);
                    output.retargeted = std::move(carried);
                } else {
                    output.rig = std::make_shared<RiggedModel>(std::move(pr.rig));
                }
                output.motionPhysics =
                    std::make_shared<MotionPhysicsReport>(std::move(pr.report));
            } else if (op == "retarget") {
                const Asset& baseChar = input(0);
                std::shared_ptr<RiggedModel> targetRig = baseChar.rig;
                std::string originalTarget;
                if (baseChar.retargeted && baseChar.rig.get() == &baseChar.retargeted->targetRig)
                    originalTarget = baseChar.retargeted->originalTargetGLB;
                if (!targetRig) {
                    // Check if input came from an imported skinned GLB node
                    const auto& inNode = nodes.at(inputs[0]);
                    if (inNode.at("op") == "import") {
                        fs::path inGlb = inNode.at("path").get<std::string>();
                        if (inGlb.is_relative()) {
                            inGlb = path.parent_path() / inGlb;
                        }
                        originalTarget = fs::canonical(inGlb).string();
                        targetRig = std::make_shared<RiggedModel>(loadRiggedGLB(originalTarget));
                    } else {
                        throw std::invalid_argument(
                            "retarget input '" + inputs[0] +
                            "' has no skeleton; wrap it in auto_rig(...) or import a skinned GLB");
                    }
                }
                RetargetOptions ropts;
                ropts.clipName = n.value("clip", "");
                ropts.lockFeet = n.value("lock_feet", true);
                ropts.maxWristBendDeg = n.value("max_wrist_bend", ropts.maxWristBendDeg);
                if (n.contains("grip_offset")) {
                    ropts.twoHandGripOffsetFromRight = vec(n.at("grip_offset"));
                }
                if (n.contains("left_hand_target")) {
                    ropts.leftHandWorldTarget = vec(n.at("left_hand_target"));
                }
                std::string cacheKey =
                    signatures.at(inputs[0]) + "|" + n.at("motion_source").get<std::string>() +
                    "|" + semantic.at("motion_fingerprint").dump() + "|" + ropts.clipName + "|" +
                    (ropts.lockFeet ? "1" : "0") + "|" + J(ropts.maxWristBendDeg).dump() + "|" +
                    n.value("grip_offset", J::array()).dump() + "|" +
                    n.value("left_hand_target", J::array()).dump();
                static std::mutex retMtx;
                static std::map<std::string, std::shared_ptr<RetargetResult>> retCache;
                std::shared_ptr<RetargetResult> retRes;
                {
                    std::lock_guard<std::mutex> lk(retMtx);
                    auto it = retCache.find(cacheKey);
                    if (it != retCache.end()) {
                        retRes = it->second;
                    }
                }
                if (!retRes) {
                    retRes = std::make_shared<RetargetResult>(
                        retargetAnimation(*targetRig, n.at("motion_source"), ropts));
                    std::lock_guard<std::mutex> lk(retMtx);
                    retRes->originalTargetGLB = originalTarget;
                    retRes->motionSourceGLB = motionSourceAsGLB(n.at("motion_source"));
                    retCache[cacheKey] = retRes;
                }
                if (retRes->quality.wristBend.at("status") == "fail")
                    throw std::runtime_error("retarget '" + id + "' failed wrist check: " +
                                             retRes->quality.wristBend.dump());
                bool loopClip = n.value("loop", false) || forceLoop;
                output = sampleRetargetedClip(*retRes, n.value("time", 0.0), loopClip);
                output.rig = std::shared_ptr<RiggedModel>(retRes, &retRes->targetRig);
                output.retargeted = retRes;
                output.activeClip = std::make_shared<RigAnimationClip>(retRes->clip);
            } else if (op == "import") {
                bool loopClip = n.value("loop", false) || forceLoop;
                output = importGLB(n.at("path"), n.value("clip", ""), n.value("time", 0.0),
                                   loopClip, n.value("reproject_pbr", false));
                if (n.contains("height")) {
                    auto bounds = restBoundsGLB(n.at("path"));
                    double scale =
                        n.at("height").get<double>() / (bounds.maximum.y - bounds.minimum.y);
                    if (!std::isfinite(scale) || scale <= 0) {
                        throw std::invalid_argument("invalid imported height");
                    }
                    for (auto& p : output.mesh.positions) {
                        p.x *= scale;
                        p.y = (p.y - bounds.minimum.y) * scale;
                        p.z *= scale;
                    }
                    for (auto& [_, socket] : output.sockets) {
                        socket.position.x *= scale;
                        socket.position.y = (socket.position.y - bounds.minimum.y) * scale;
                        socket.position.z *= scale;
                    }
                    if (output.reprojectSource) {
                        for (auto& p : output.reprojectSource->positions) {
                            p.x *= scale;
                            p.y = (p.y - bounds.minimum.y) * scale;
                            p.z *= scale;
                        }
                    }
                }
                if (n.contains("forward")) {
                    std::string forward = n.at("forward");
                    double yaw = forward == "+X"   ? 1.5707963267948966
                                 : forward == "-X" ? -1.5707963267948966
                                 : forward == "+Z" ? 3.141592653589793
                                 : forward == "-Z" ? 0
                                                   : 999;
                    if (yaw == 999) {
                        throw std::invalid_argument("forward must be +X, -X, +Z or -Z");
                    }
                    auto rotate = [&](Vec3 p) {
                        return Vec3{p.x * std::cos(yaw) + p.z * std::sin(yaw), p.y,
                                    -p.x * std::sin(yaw) + p.z * std::cos(yaw)};
                    };
                    for (auto& p : output.mesh.positions) {
                        p = rotate(p);
                    }
                    for (auto& [_, s] : output.sockets) {
                        s.position = rotate(s.position);
                        s.normal = rotate(s.normal);
                        s.tangent = rotate(s.tangent);
                    }
                    if (output.reprojectSource) {
                        for (auto& p : output.reprojectSource->positions) {
                            p = rotate(p);
                        }
                    }
                }
            } else if (op == "destructible") {
                output = input(0);
                if (!inspect(output.mesh).watertight) {
                    throw std::invalid_argument(
                        "destructible geometry must be a closed solid; organic visual shells need "
                        "separate collision/cut solids");
                }
            } else if (op == "box") {
                output = anchored(box(vec(n.at("dimensions")), n.value("bevel", 0.0)));
            } else if (op == "cloth_layer" || op == "cloth_cut" || op == "cloth_fray") {
                try {
                    if (op == "cloth_layer") {
                        output = anchored(makeClothLayer(clothGuides));
                    } else if (op == "cloth_cut") {
                        output = anchored(
                            applyClothReference(input(0).mesh, clothGuides,
                                                n.contains("collider") ? &input(1).mesh : nullptr));
                    } else {
                        const auto& garment = input(0).mesh;
                        const bool inherit = clothGuides.value("inherit_base_color", false);
                        std::vector<ClothFrayRoot> roots;
                        auto yarn = makeClothFray(garment, clothGuides, nullptr,
                                                  inherit ? &roots : nullptr);
                        if (n.contains("material")) {
                            yarn.vertexColors.clear();
                        } else if (inherit) {
                            if (!garment.faceMaterials.empty())
                                yarn.faceMaterials.resize(yarn.triangles.size() / 3);
                            for (const auto& root : roots) {
                                if (!yarn.faceMaterials.empty())
                                    std::fill_n(yarn.faceMaterials.begin() + root.firstIndex / 3,
                                                root.indexCount / 3,
                                                garment.faceMaterials.at(root.face));
                                if (garment.vertexColors.empty())
                                    continue;
                                std::array<float, 3> base{};
                                for (size_t i = 0; i < 3; ++i) {
                                    const auto& v = garment.vertexColors.at(
                                        garment.triangles[3 * size_t(root.face) + i]);
                                    for (size_t c = 0; c < 3; ++c)
                                        base[c] += float(root.bary[i]) * v[c];
                                }
                                for (size_t i = root.firstVertex;
                                     i < root.firstVertex + root.vertexCount; ++i)
                                    for (size_t c = 0; c < 3; ++c)
                                        yarn.vertexColors[i][c] =
                                            base[c] * (.85f + .15f * yarn.vertexColors[i][c]);
                            }
                            if (garment.vertexColors.empty())
                                yarn.vertexColors.clear();
                        } else {
                            // The GLB material multiplies strand shading; recipe previews use
                            // absolute RGB.
                            auto base = clothGuides.value("color_linear",
                                                          std::array<float, 3>{.14f, .115f, .10f});
                            for (auto& shade : yarn.vertexColors)
                                for (size_t c = 0; c < 3; ++c)
                                    shade[c] *= base[c];
                        }
                        output = anchored(std::move(yarn));
                    }
                } catch (const std::exception& error) {
                    clothGuideError(n, clothGuidePath, error);
                }
            } else if (op == "stone") {
                output = anchored(sculptStone(vec(n.at("dimensions")), n.value("seed", 1u),
                                              n.value("detail", .015), n.value("weathering", .6)));
            } else if (op == "bio_entity") {
                BioEntitySpec bs;
                bs.heightM = n.value("height", 1.78);
                bs.build = n.value("build", 0.52);
                bs.pose = n.value("pose", "guard");
                bs.exertion = n.value("exertion", 0.35);
                if (n.contains("gaze_target")) {
                    bs.hasExplicitGaze = true;
                    bs.gazeTarget = vec(n.at("gaze_target"));
                }
                bs.skinMaterial = n.value("skin_material", "bio_skin");
                bs.garment = n.value("garment", "gi_hakama");
                bs.garmentMaterial = n.value("garment_material", "indigo_linen");
                bs.garmentFlare = n.value("garment_flare", 1.0);
                bs.seamReliefM = n.value("seam_relief", 0.0028);
                bs.clothThicknessM = n.value("cloth_thickness", 0.0035);
                bs.obiTension = n.value("obi_tension", 0.60);
                bs.hair = n.value("hair", "windswept");
                bs.hairMaterial = n.value("hair_material", "hair_melanin");
                bs.hairDensity = n.value("hair_density", 1.0);
                if (n.contains("hair_direction")) {
                    bs.hasExplicitHairDir = true;
                    bs.hairDirection = vec(n.at("hair_direction"));
                }
                bs.hairClumpTightness = n.value("hair_clump_tightness", 0.72);
                if (n.contains("wind")) {
                    bs.wind = vec(n.at("wind"));
                }
                if (n.contains("anatomy")) {
                    std::string anatName = n.at("anatomy").get<std::string>();
                    if (!recipe.contains("anatomies") || !recipe["anatomies"].contains(anatName)) {
                        throw std::invalid_argument("unknown anatomy block '" + anatName +
                                                    "' on bio_entity '" + id + "'");
                    }
                    bs.sculpt = bioSculptFromJSON(recipe["anatomies"].at(anatName));
                }
                bs.timeSeconds = n.value("time", 0.0);

                std::optional<IntrinsicAppearance> delightedApp;
                if (n.contains("appearance_from")) {
                    std::string appRef = n.at("appearance_from").get<std::string>();
                    auto cit = conceptIndexById.find(appRef);
                    if (cit == conceptIndexById.end()) {
                        throw std::invalid_argument("unknown concept '" + appRef +
                                                    "' in appearance_from");
                    }
                    auto app = reconstructIntrinsicAppearance(conceptImgs[cit->second],
                                                              conceptAnalyses[cit->second]);
                    delightedApp = app;
                    if (!recipe.contains("materials")) {
                        recipe["materials"] = J::object();
                    }
                    std::string skinMat = id + "_delighted_skin";
                    std::string clothMat = id + "_delighted_garment";
                    std::string hairMat = id + "_delighted_hair";
                    recipe["materials"][skinMat] = {{"name", skinMat},
                                                    {"substrate", "bio_skin"},
                                                    {"pattern", "skin"},
                                                    {"albedo", app.skinAlbedoSRGB},
                                                    {"roughness", app.skinRoughness},
                                                    {"metallic", 0.0f}};
                    recipe["materials"][clothMat] = {{"name", clothMat},
                                                     {"substrate", "indigo_linen"},
                                                     {"pattern", "woven"},
                                                     {"albedo", app.garmentAlbedoSRGB},
                                                     {"roughness", app.garmentRoughness},
                                                     {"metallic", 0.0f}};
                    recipe["materials"][hairMat] = {{"name", hairMat},
                                                    {"substrate", "hair_melanin"},
                                                    {"pattern", "hair"},
                                                    {"albedo", app.hairAlbedoSRGB},
                                                    {"roughness", app.hairRoughness},
                                                    {"metallic", 0.0f}};
                    bs.skinMaterial = skinMat;
                    bs.garmentMaterial = clothMat;
                    bs.hairMaterial = hairMat;
                }

                std::optional<ReferenceFitReport> fitResult;
                if (n.contains("fit_reference")) {
                    std::string fitRef = n.at("fit_reference").get<std::string>();
                    auto cit = conceptIndexById.find(fitRef);
                    if (cit == conceptIndexById.end()) {
                        throw std::invalid_argument("unknown concept '" + fitRef +
                                                    "' in fit_reference");
                    }
                    const ReferenceImage* sideImgPtr = nullptr;
                    const ReferenceAnalysis* sideAnaPtr = nullptr;
                    for (size_t k = 0; k < conceptImgs.size(); k++) {
                        if (conceptImgs[k].viewRole == "side") {
                            sideImgPtr = &conceptImgs[k];
                            sideAnaPtr = &conceptAnalyses[k];
                            break;
                        }
                    }
                    // Frames reuse the neutral fit. Edits to the recipe, anatomy block, or
                    // decoded reference evidence must produce a new solve in a live session.
                    auto fitNode = n;
                    fitNode.erase("time");
                    fitNode.erase("source");
                    const auto referenceKey = [](const ReferenceImage& image) {
                        const auto bytes = std::string_view(
                            reinterpret_cast<const char*>(image.rgba.data()), image.rgba.size());
                        return J::array(
                            {image.id, image.viewRole, image.width, image.height, hash(bytes)});
                    };
                    const auto inputs = J::array({fitNode, bioSculptToJSON(bs.sculpt),
                                                  referenceKey(conceptImgs[cit->second]),
                                                  sideImgPtr ? referenceKey(*sideImgPtr) : J(nullptr)});
                    const auto signature = inputs.dump();
                    const auto fitCacheKey = std::make_pair(path.string(), id);
                    static std::mutex fitMtx;
                    using FitEntry = std::pair<std::string, ReferenceFitReport>;
                    static std::map<std::pair<std::string, std::string>, FitEntry> fitCache;
                    {
                        std::lock_guard<std::mutex> lk(fitMtx);
                        if (auto it = fitCache.find(fitCacheKey);
                            it != fitCache.end() && it->second.first == signature)
                            fitResult = it->second.second;
                    }
                    if (!fitResult) {
                        BioEntitySpec neutralTimeSpec = bs;
                        neutralTimeSpec.timeSeconds = 0.0;
                        auto solvedFit = fitBioEntityToReference(
                            neutralTimeSpec, conceptImgs[cit->second], conceptAnalyses[cit->second],
                            sideImgPtr, sideAnaPtr);
                        std::lock_guard<std::mutex> lk(fitMtx);
                        fitCache[fitCacheKey] = {signature, solvedFit};
                        fitResult = std::move(solvedFit);
                    }
                    // Apply fitted proportions while preserving live timestamp & delighted
                    // materials
                    double liveT = bs.timeSeconds;
                    std::string sm = bs.skinMaterial, gm = bs.garmentMaterial, hm = bs.hairMaterial;
                    bs = fitResult->fittedSpec;
                    bs.timeSeconds = liveT;
                    bs.skinMaterial = sm;
                    bs.garmentMaterial = gm;
                    bs.hairMaterial = hm;
                }

                auto bio = synthesizeBioEntity(bs);
                if (fitResult) {
                    bio.report.hasReferenceFit = true;
                    bio.report.fittedReferenceIoU = fitResult->fittedIoU;
                    bio.genomeJSON["reference_fit"] = referenceFitToJSON(*fitResult);
                    bio.genomeJSON["plausibility"] = bioPlausibilityToJSON(bio.report);
                }
                if (delightedApp) {
                    bio.genomeJSON["appearance_reconstruction"] =
                        intrinsicAppearanceToJSON(*delightedApp);
                }
                output = std::move(bio.asset);
                auto resolveSheetArg = [&](const std::string& rawVal) -> std::string {
                    if (auto cit = conceptIndexById.find(rawVal); cit != conceptIndexById.end()) {
                        return conceptImgs[cit->second].path;
                    }
                    fs::path p = rawVal;
                    if (p.is_relative()) {
                        p = path.parent_path() / p;
                    }
                    if (!fs::is_regular_file(p)) {
                        throw std::runtime_error("reference sheet not found: " + p.string());
                    }
                    return fs::weakly_canonical(p).string();
                };
                if (n.contains("head_sheet")) {
                    SheetReconstructOptions hopts;
                    hopts.turnaroundSheetPath =
                        resolveSheetArg(n.at("head_sheet").get<std::string>());
                    if (n.contains("detail_sheet")) {
                        hopts.detailSheetPath =
                            resolveSheetArg(n.at("detail_sheet").get<std::string>());
                    }
                    hopts.targetHeightM = 0.165 * bs.heightM;
                    hopts.gridResolution = 136;
                    hopts.keepPedestal = false;
                    hopts.material = bs.skinMaterial;
                    auto headSculpt = reconstructFromReferenceSheets(hopts);
                    Vec3 headPos = output.sockets.at("node.Head").position;
                    Vec3 headT = output.sockets.at("node.Head").tangent;
                    double yawDeg = std::atan2(headT.x, -headT.z) * 180.0 / 3.141592653589793;
                    Mesh placedHead = transformed(
                        headSculpt.asset.mesh,
                        {headPos.x, headPos.y - 0.088 * bs.heightM, headPos.z}, {0, yawDeg, 0});
                    output.mesh = combineDisjointMeshes({output.mesh, placedHead});
                    output.sheetReport =
                        std::make_shared<SheetFidelityReport>(std::move(headSculpt.report));
                    output.sheetTurnaroundPath = hopts.turnaroundSheetPath;
                    output.sheetDetailPath = hopts.detailSheetPath;
                }
                output.bioReport = std::make_shared<BioPlausibilityReport>(std::move(bio.report));
                output.bioGenomeJSON = bio.genomeJSON.dump(2);
            } else if (op == "reconstruct_sheet") {
                auto resolveSheetArg = [&](const std::string& rawVal) -> std::string {
                    if (auto cit = conceptIndexById.find(rawVal); cit != conceptIndexById.end()) {
                        return conceptImgs[cit->second].path;
                    }
                    fs::path p = rawVal;
                    if (p.is_relative()) {
                        p = path.parent_path() / p;
                    }
                    if (!fs::is_regular_file(p)) {
                        throw std::runtime_error("reference sheet not found: " + p.string());
                    }
                    return fs::weakly_canonical(p).string();
                };
                SheetReconstructOptions sopts;
                sopts.turnaroundSheetPath = resolveSheetArg(n.at("turnaround").get<std::string>());
                if (n.contains("details")) {
                    sopts.detailSheetPath = resolveSheetArg(n.at("details").get<std::string>());
                }
                sopts.targetHeightM = n.value("height", 0.42);
                sopts.gridResolution = n.value("resolution", n.value("grid_resolution", 176));
                sopts.reliefStrength = n.value("relief", 1.0);
                sopts.keepPedestal = n.value("pedestal", true);
                sopts.material = n.value("material", "stone");
                auto sr = reconstructFromReferenceSheets(sopts);
                output = std::move(sr.asset);
                output.sheetReport = std::make_shared<SheetFidelityReport>(std::move(sr.report));
                output.sheetTurnaroundPath = sopts.turnaroundSheetPath;
                output.sheetDetailPath = sopts.detailSheetPath;
            } else if (op == "extrude" && !n.at("profile").is_string()) {
                output = anchored(extrude(n.at("profile").get<std::vector<std::vector<double>>>(),
                                          n.at("height"), n.value("divisions", 0),
                                          n.value("twist", 0.0), n.value("taper", 1.0)));
            } else if (op == "revolve") {
                output = anchored(revolve(n.at("profile").get<std::vector<std::vector<double>>>(),
                                          n.value("segments", 64), n.value("degrees", 360.0)));
            } else if (op == "union" || op == "subtract" || op == "intersect") {
                Mesh m = input(0).mesh;
                for (size_t i = 1; i < inputs.size(); i++) {
                    m = booleanOp(m, input(i).mesh, op);
                }
                output = anchored(std::move(m));
            } else if (op == "hull") {
                std::vector<Mesh> m;
                for (auto& name : inputs) {
                    m.push_back(result.assets.at(name).mesh);
                }
                output = anchored(hull(m));
            } else if (op == "paint") {
                output = input(0);
                output.mesh = painted(output.mesh, n.at("material"));
                for (auto& sh : output.shards) {
                    sh = painted(std::move(sh), n.at("material"));
                }
            } else if (op == "weather") {
                output = input(0);
                double age = n.at("age").get<double>();
                uint32_t seed = uint32_t(n.value("seed", 1));
                output.mesh = weathered(output.mesh, age, seed);
                for (size_t sIdx = 0; sIdx < output.shards.size(); sIdx++) {
                    output.shards[sIdx] =
                        weathered(output.shards[sIdx], age, seed + uint32_t(sIdx));
                }
            } else if (op == "fracture") {
                Vec3 grain = vec(n.value("grain", J::array({0, 1, 0})));
                auto shards = fractureSolid(input(0).mesh, n.at("pieces").get<int>(),
                                            uint32_t(n.value("seed", 42)), grain);
                output = anchored(combineDisjointMeshes(shards));
                output.shards = std::move(shards);
            } else if (op == "mortise") {
                output = cutMortise(input(0), n.value("socket", "top"), vec(n.at("dimensions")),
                                    vec(n.value("offset", J::array({0, 0, 0}))));
            } else if (op == "tenon") {
                output = addTenon(input(0), n.value("socket", "bottom"), vec(n.at("dimensions")),
                                  vec(n.value("offset", J::array({0, 0, 0}))));
            } else if (op == "displace") {
                const Asset& src = input(0);
                DisplaceOptions dopts;
                dopts.field = n.value("field", "reaction_diffusion");
                dopts.amplitudeM = n.value("amplitude", 0.006);
                dopts.frequency = n.value("frequency", 12.0);
                dopts.octaves = n.value("octaves", 3);
                dopts.lobes = n.value("lobes", 12);
                dopts.seed = uint32_t(n.value("seed", 7));
                output = anchored(displaceByMathematicalField(src.mesh, dopts));
                for (const auto& [sk, sv] : src.sockets) {
                    if (sk != "center" && sk != "top" && sk != "bottom") {
                        output.sockets[sk] = sv;
                    }
                }
            } else if (op == "contour_relief" || op == "surface_relief") {
                const Asset& src = input(0);
                const Mesh* colPtr = n.contains("collider") ? &input(1).mesh : nullptr;
                Mesh sculpted = applyDeclarativeContourRelief(src.mesh, n,
                                                              path.parent_path().string(), colPtr);
                if (n.contains("material"))
                    sculpted = painted(std::move(sculpted), n.at("material").get<std::string>());
                output = anchored(std::move(sculpted));
            } else if (op == "garment_panels") {
                const Asset& src = input(0);
                Mesh dressed =
                    applyDeclarativeGarmentPanels(src.mesh, n, path.parent_path().string());
                if (n.contains("material"))
                    dressed = painted(std::move(dressed), n.at("material").get<std::string>());
                output = anchored(std::move(dressed));
                for (const auto& [sk, sv] : src.sockets) {
                    if (sk != "center" && sk != "top" && sk != "bottom")
                        output.sockets[sk] = sv;
                }
            } else if (op == "carve") {
                output = input(0);
                output.mesh =
                    subtractBox(output.mesh, vec(n.at("dimensions")), vec(n.at("center")));
            } else if (op == "cut") {
                auto halves = split(input(0).mesh, vec(n.at("normal")), n.value("offset", 0.0));
                output = anchored(n.value("side", "positive") == "positive" ? halves.first
                                                                            : halves.second);
            } else if (op == "ground") {
                output = grounded(input(0), n.value("floor", 0.0));
            } else if (op == "attach") {
                output = attach(input(0), n.at("source_socket"), input(1), n.at("target_socket"),
                                n.value("gap", 0.0));
            } else if (op == "socket") {
                output = input(0);
                Socket s = output.sockets.at(n.value("from", "center"));
                s.position = add(s.position, vec(n.value("offset", J::array({0, 0, 0}))));
                if (n.contains("normal")) {
                    s.normal = vec(n.at("normal"));
                }
                if (n.contains("tangent")) {
                    s.tangent = vec(n.at("tangent"));
                }
                // Validate axis independence immediately
                socketAxes(s);
                output.sockets[n.at("name")] = s;
            } else if (op == "mirror") {
                output = anchored(mirrored(input(0).mesh, vec(n.at("normal"))));
            } else if (op == "transform") {
                output = anchored(transformed(input(0).mesh,
                                              vec(n.value("translation", J::array({0, 0, 0}))),
                                              vec(n.value("rotation_degrees", J::array({0, 0, 0}))),
                                              vec(n.value("scale", J::array({1, 1, 1})))));
            } else if (op == "linear_array" || op == "radial_array" || op == "phyllotaxis_array" ||
                       op == "golden_spiral") {
                int count = n.at("count");
                if (count < 1 || count > 256) {
                    throw std::invalid_argument("array requires 1-256 copies");
                }
                Mesh total;
                for (int i = 0; i < count; i++) {
                    Vec3 offset{}, rotation{}, scaleVec{1, 1, 1};
                    if (op == "linear_array") {
                        auto step = vec(n.at("step"));
                        offset = {step.x * i, step.y * i, step.z * i};
                    } else if (op == "radial_array") {
                        rotation.y = n.value("degrees", 360.0) * i / count;
                    } else {
                        // Vogel phyllotaxis spiral: r_i = spread * sqrt(i + 0.5),
                        // theta_i = i * divergence (defaults to exact Golden Angle 137.507764 deg)
                        const double spread = n.at("spread").get<double>();
                        const double divDeg =
                            n.value("divergence", proportions::kGoldenAngleDeg);
                        const double rise = n.value("rise", 0.0);
                        const double taper = n.value("taper", 0.0);
                        const double r = spread * std::sqrt(double(i) + 0.5);
                        const double thetaDeg = double(i) * divDeg;
                        const double thetaRad = thetaDeg * (proportions::kPi / 180.0);
                        offset = {r * std::cos(thetaRad), double(i) * rise, r * std::sin(thetaRad)};
                        rotation.y = -thetaDeg;
                        const double s =
                            count > 1 ? (1.0 - taper * (double(i) / double(count - 1))) : 1.0;
                        scaleVec = {s, s, s};
                    }
                    auto m = transformed(input(0).mesh, offset, rotation, scaleVec);
                    total = i ? booleanOp(total, m, "union") : m;
                }
                output = anchored(std::move(total));
            } else {
                std::vector<const Asset*> ptrInputs;
                ptrInputs.reserve(inputs.size());
                for (const auto& depId : inputs) ptrInputs.push_back(&result.assets.at(depId));
                auto opHook = blender::getBlenderRecipeOpHook();
                if (!opHook || !opHook(op, n, ptrInputs, path.parent_path().string(), output)) {
                    throw std::invalid_argument("unsupported recipe operation " + op);
                }
            }
            if (n.contains("material")) {
                output.mesh = painted(std::move(output.mesh), n.at("material"));
                for (auto& sh : output.shards) {
                    sh = painted(std::move(sh), n.at("material"));
                }
            }
        }
        auto m = inspect(output.mesh);
        if (!hit && !dynamic && !nonCachedOp) {
            J record = {{"signature", signature}};
            record["asset"] = assetJSON(output);
            save(file, record);
        }
        J evalEntry = {{"id", id},
                       {"cache", hit ? "hit" : "rebuilt"},
                       {"key", key},
                       {"triangles", m.triangles},
                       {"volume_m3", m.volume}};
        if (n.at("op") == "cloth_cut" && clothGuides.contains("checks")) {
            try {
                const Mesh empty;
                auto checksForCut = checkClothReference(
                    output.mesh, n.contains("collider") ? input(1).mesh : empty, clothGuides);
                for (const auto& measurement : checksForCut) {
                    const bool matched = measurement.at("ok");
                    checks.push_back({{"kind", "cloth_edge"},
                                      {"node", id},
                                      {"pass", matched},
                                      {"measurement", measurement}});
                    pass &= matched;
                }
                evalEntry["reference_checks"] = std::move(checksForCut);
            } catch (const std::exception& error) {
                clothGuideError(n, clothGuidePath, error);
            }
        }
        if (!output.shards.empty()) {
            evalEntry["shards"] = output.shards.size();
        }
        evaluations.push_back(evalEntry);
        result.assets[id] = std::move(output);
        signatures[id] = key;
        marks[id] = 2;
        return result.assets.at(id);
    };

    result.outputs = recipe.at("outputs").get<std::vector<std::string>>();
    if (result.outputs.empty()) {
        throw std::invalid_argument("no recipe outputs");
    }
    size_t totalTriangles = 0;
    for (auto& id : result.outputs) {
        const auto& outAsset = evaluate(id);
        totalTriangles += outAsset.mesh.triangles.size() / 3;
    }

    // Parse custom layered material definitions
    std::map<std::string, LayeredMaterialDef> customMaterials;
    if (recipe.contains("materials") && recipe["materials"].is_object()) {
        for (auto& [mName, mJson] : recipe["materials"].items()) {
            customMaterials[mName] = layeredMaterialFromJSON(mJson);
        }
    }

    // Art-direction & style/budget linting
    J styleLint = J::object();
    size_t styleViolationCount = 0;
    double activeTexelDensity = 512.0;
    if (recipe.contains("style")) {
        StyleSpec style =
            loadStyleSpec(recipe.at("style").get<std::string>(), path.parent_path().string());
        activeTexelDensity = style.texelDensityPxPerM;
        J violations = J::array();
        std::set<std::string> badMaterials;
        for (const auto& outId : result.outputs) {
            const auto& outAsset = result.assets.at(outId);
            bool isBioOut = (outAsset.bioReport != nullptr);
            for (const auto& mat : outAsset.mesh.faceMaterials) {
                if (isDerivedWeatheringMaterial(mat)) {
                    continue;
                }
                if (isBioOut && (mat == "bio_skin" || mat == "eye_sclera" || mat == "eye_iris" ||
                                 mat == "hair_melanin" || mat == "indigo_linen")) {
                    continue;
                }
                if (auto cit = customMaterials.find(mat); cit != customMaterials.end()) {
                    if (style.palette.contains(cit->second.substrate)) {
                        continue;
                    }
                }
                if (!style.palette.contains(mat)) {
                    badMaterials.insert(mat);
                }
            }
        }
        for (const auto& bm : badMaterials) {
            violations.push_back("material '" + bm + "' is outside style '" + style.name +
                                 "' palette");
        }
        for (const auto& [nid, n] : nodes) {
            if (n.at("op") == "box" && n.contains("bevel")) {
                double bev = n.at("bevel").get<double>();
                if (bev > 0.0 && (bev < style.bevelMinM - 1e-9 || bev > style.bevelMaxM + 1e-9)) {
                    violations.push_back("node '" + nid + "' bevel (" + std::to_string(bev) +
                                         "m) outside style range [" +
                                         std::to_string(style.bevelMinM) + ", " +
                                         std::to_string(style.bevelMaxM) + "]");
                }
            }
        }
        std::string role = recipe.value("role", "");
        size_t roleBudget = 0;
        if (!role.empty() && style.roleTriangleBudgets.contains(role)) {
            roleBudget = style.roleTriangleBudgets.at(role);
            if (totalTriangles > roleBudget) {
                violations.push_back("triangle count (" + std::to_string(totalTriangles) +
                                     ") exceeds '" + role + "' budget (" +
                                     std::to_string(roleBudget) + ")");
            }
        }
        styleViolationCount = violations.size();
        styleLint = {{"style", style.name},
                     {"role", role},
                     {"total_triangles", totalTriangles},
                     {"role_triangle_budget", roleBudget},
                     {"texel_density_target_px_per_m", style.texelDensityPxPerM},
                     {"violation_count", styleViolationCount},
                     {"violations", violations},
                     {"compliant", styleViolationCount == 0}};
    }

    for (auto& c : recipe.value("assertions", J::array())) {
        std::string type = c.at("check");
        double value = 0, limit = c.value("tolerance", .001);
        J extra = J::object();
        if (type == "grounding") {
            auto& a = evaluate(c.at("a"));
            value = std::abs(meshBounds(a.mesh).minimum.y - c.value("floor", 0.0));
        } else if (type == "contact") {
            auto& a = evaluate(c.at("a"));
            value = socketGap(a, c.at("socket_a"), evaluate(c.at("b")), c.at("socket_b"));
        } else if (type == "interpenetration") {
            auto& a = evaluate(c.at("a"));
            value = overlapVolume(a, evaluate(c.at("b")));
        } else if (type == "stability") {
            const auto& a = evaluate(c.at("a"));
            std::vector<Mesh> dyn = a.shards.empty() ? std::vector<Mesh>{a.mesh} : a.shards;
            std::vector<Mesh> sup;
            if (c.contains("support")) {
                sup.push_back(evaluate(c.at("support")).mesh);
            }
            auto stab = checkStability(dyn, sup, 1.0, 0.0);
            value = c.value("unit", "angle") == "length" ? stab.maxDriftM : stab.maxTiltDegrees;
            extra = {{"max_tilt_deg", stab.maxTiltDegrees},
                     {"max_drift_m", stab.maxDriftM},
                     {"settled", stab.settled}};
        } else if (type == "articulation") {
            const auto& mov = evaluate(c.at("a"));
            const auto& obs = evaluate(c.at("b"));
            Vec3 pivot = mov.sockets.at("center").position;
            Vec3 axis{0, 1, 0};
            if (c.contains("socket")) {
                const auto& sk = mov.sockets.at(c.at("socket").get<std::string>());
                pivot = sk.position;
                axis = sk.normal;
            }
            if (c.contains("pivot")) {
                pivot = vec(c.at("pivot"));
            }
            if (c.contains("axis")) {
                axis = vec(c.at("axis"));
            }
            double sweep = c.value("sweep", 0.0);
            Vec3 slide = vec(c.value("slide", J::array({0, 0, 0})));
            int steps = c.value("steps", 18);
            auto art = checkArticulation(mov.mesh, obs.mesh, pivot, axis, sweep, slide, steps);
            value = art.maxOverlapM3;
            extra = {{"worst_angle_deg", art.worstAngleDegrees},
                     {"worst_fraction", art.worstFraction},
                     {"steps_checked", art.stepsChecked}};
        } else if (type == "playable") {
            std::vector<Mesh> sceneMeshes;
            for (const auto& outId : result.outputs) {
                sceneMeshes.push_back(result.assets.at(outId).mesh);
            }
            auto play = checkPlayability(sceneMeshes, vec(c.at("from")), vec(c.at("to")),
                                         c.value("radius", 0.30), c.value("height", 1.75),
                                         c.value("step", 0.22));
            value = play.finalDistanceM;
            extra = {{"final_feet_m", arr(play.finalPosition)},
                     {"steps_simulated", play.stepsSimulated}};
        } else if (type == "budget") {
            value = double(totalTriangles);
        } else if (type == "style_compliance") {
            if (!recipe.contains("style")) {
                throw std::invalid_argument(
                    "require style_compliance() needs a 'use_style' declaration in the asset");
            }
            value = double(styleViolationCount);
        } else if (type == "uv_valid") {
            const auto& a = evaluate(c.at("a"));
            auto uvm = unwrapMeshUV(a.mesh, 512, 6).metrics;
            size_t bad = (uvm.overlapRatio > 1e-4 ? 1 : 0) + uvm.nanTangents +
                         (uvm.uvCoverageRatio <= 1e-5 ? 1 : 0);
            value = double(bad);
            extra = {{"charts", uvm.chartCount},
                     {"uv_coverage", uvm.uvCoverageRatio},
                     {"overlap_ratio", uvm.overlapRatio},
                     {"max_stretch", uvm.maxStretch},
                     {"texel_density_px_per_m", uvm.achievedTexelDensityPxPerM},
                     {"nan_tangents", uvm.nanTangents}};
        } else if (type == "rig_integrity") {
            const auto& a = evaluate(c.at("a"));
            if (!a.rig) {
                throw std::invalid_argument("require rig_integrity() expects an auto_rig node");
            }
            const auto& ig = a.rig->integrity;
            value = double(ig.violationCount);
            extra = {{"unweighted_vertices", ig.unweightedVertices},
                     {"collapsed_triangles", ig.collapsedTriangles},
                     {"extreme_stretch_edges", ig.extremeStretchEdges},
                     {"max_edge_stretch_ratio", ig.maxEdgeStretchRatio},
                     {"poses_tested", ig.posesTested},
                     {"hint", ig.hint}};
        } else if (type == "motion_quality") {
            const auto& a = evaluate(c.at("a"));
            if (a.animationReport) {
                value = a.animationReport->value;
                extra = a.animationReport->details;
                extra["kind"] = a.animationReport->kind;
            } else if (a.retargeted) {
                const auto& mq = a.retargeted->quality;
                value = std::max({mq.maxFootSkateM, mq.maxFloorPenetrationM, mq.maxGripErrorM});
                extra = {{"max_foot_skate_m", mq.maxFootSkateM},
                         {"max_floor_penetration_m", mq.maxFloorPenetrationM},
                         {"max_angular_jump_deg", mq.maxAngularJumpDeg},
                         {"max_grip_error_m", mq.maxGripErrorM},
                         {"mapped_humanoid_bones", mq.mappedHumanoidBones},
                         {"mapped_joints", mq.mappedJoints},
                         {"planted_frames", mq.plantedFramesDetected},
                         {"wrist_bend", mq.wristBend},
                         {"hint", mq.hint}};
            } else if (a.gaitQuality) {
                const auto& gq = *a.gaitQuality;
                value = gq.maxFloorPenetrationM;
                extra = {{"max_floor_penetration_m", gq.maxFloorPenetrationM},
                         {"stride_length_m", gq.strideLengthM},
                         {"active_limb_chains", gq.activeLimbChains},
                         {"hint", gq.hint}};
            } else if (a.secondaryReport) {
                const auto& sq = *a.secondaryReport;
                value = sq.maxCapsulePenetrationM;
                extra = {{"max_capsule_penetration_m", sq.maxCapsulePenetrationM},
                         {"max_swing_degrees", sq.maxSwingDegrees},
                         {"chain_joints_added", sq.chainJointsAdded},
                         {"hint", sq.hint}};
            } else {
                throw std::invalid_argument(
                    "require motion_quality() expects an animate, foot_fix, trajectory, ragdoll, "
                    "retarget, gait or secondary_motion node");
            }
        } else if (type == "pose_limits") {
            const auto& a = evaluate(c.at("a"));
            const RigAnimationClip* limitClip = a.activeClip.get();
            if (!limitClip && a.retargeted)
                limitClip = &a.retargeted->clip;
            if (!a.rig || !limitClip) {
                throw std::invalid_argument("require pose_limits() expects a node that carries a clip");
            }
            const auto limitReport = checkPoseLimits(*a.rig, *limitClip, 2.0);
            value = limitReport.worstOverDegrees;
            extra = poseLimitsToJSON(limitReport);
        } else if (type == "motion_physics") {
            const auto& a = evaluate(c.at("a"));
            if (!a.motionPhysics) {
                throw std::invalid_argument("require motion_physics() expects a motion_physics node");
            }
            value = a.motionPhysics->maxComDeviationM;
            extra = motionPhysicsToJSON(*a.motionPhysics);
        } else if (type == "grip_quality") {
            const auto& a = evaluate(c.at("a"));
            if (!a.gripQuality) {
                throw std::invalid_argument("require grip_quality() expects a grip node");
            }
            const auto& gq = *a.gripQuality;
            value = gq.maxPenetrationM;
            extra = {{"fingers_curled", gq.fingersCurled},
                     {"contact_fingers", gq.contactFingers},
                     {"max_penetration_m", gq.maxPenetrationM},
                     {"mean_clearance_m", gq.meanClearanceM},
                     {"hint", gq.hint}};
        } else if (type == "morph_integrity") {
            const auto& a = evaluate(c.at("a"));
            const MorphIntegrityReport* mi = a.morphIntegrity.get();
            if (!mi && a.rig && !a.rig->morphTargets.empty()) {
                mi = &a.rig->morphIntegrity;
            }
            if (!mi) {
                throw std::invalid_argument(
                    "require morph_integrity() expects a facial_morphs node");
            }
            value = double(mi->violationCount);
            extra = {{"target_count", mi->targetCount},
                     {"empty_targets", mi->emptyTargets},
                     {"rigid_leak_vertices", mi->rigidLeakVertices},
                     {"inverted_triangles", mi->invertedTriangles},
                     {"hint", mi->hint}};
        } else if (type == "drape_quality") {
            const auto& a = evaluate(c.at("a"));
            if (!a.drapeReport) {
                throw std::invalid_argument("require drape_quality() expects a drape node");
            }
            const auto& dr = *a.drapeReport;
            value = dr.maxColliderPenetrationM;
            extra = {{"max_displacement_m", dr.maxDisplacementM},
                     {"mean_displacement_m", dr.meanDisplacementM},
                     {"max_collider_penetration_m", dr.maxColliderPenetrationM},
                     {"pinned_vertices", dr.pinnedVertices},
                     {"simulated_vertices", dr.simulatedVertices},
                     {"hint", dr.hint}};
        } else if (type == "pbr_valid") {
            Mesh targetMesh;
            if (c.contains("a")) {
                targetMesh = evaluate(c.at("a")).mesh;
            } else {
                std::vector<Mesh> parts;
                for (const auto& outId : result.outputs) {
                    parts.push_back(result.assets.at(outId).mesh);
                }
                targetMesh = combineDisjointMeshes(parts);
            }
            auto pv = validatePBRMaterials(targetMesh, customMaterials, activeTexelDensity);
            value = double(pv.violationCount);
            extra = {{"materials_checked", pv.materialsChecked},
                     {"dark_albedo_violations", pv.darkAlbedoViolations},
                     {"bright_dielectric_violations", pv.brightDielectricViolations},
                     {"muddy_metallic_violations", pv.muddyMetallicViolations},
                     {"out_of_range_roughness", pv.outOfRangeRoughness},
                     {"recommended_atlas_resolution", pv.recommendedAtlasResolution},
                     {"surface_area_m2", pv.surfaceAreaM2},
                     {"hint", pv.hint}};
        } else if (type == "lighting_quality") {
            std::vector<Mesh> parts;
            for (const auto& outId : result.outputs) {
                parts.push_back(result.assets.at(outId).mesh);
            }
            Mesh merged = combineDisjointMeshes(parts);
            AtmosphereSpec atmos;
            atmos.preset = "chiaroscuro";
            atmos = applyAtmospherePreset(atmos);
            if (recipe.contains("atmosphere")) {
                atmos = atmosphereFromJSON(recipe["atmosphere"]);
            }
            auto solved = solveInverseLightingRig(merged, atmos, customMaterials);
            value = double(solved.violationCount);
            extra = {{"achieved_contrast_ratio", solved.achievedContrastRatio},
                     {"achieved_rim_separation", solved.achievedRimSeparation},
                     {"background_fog_luminance", solved.backgroundFogLuminance},
                     {"crushed_shadow_fraction", solved.crushedShadowFraction},
                     {"clipped_highlight_fraction", solved.clippedHighlightFraction},
                     {"exposure_scale", solved.exposureScale},
                     {"key_dir", arr(solved.keyDir)},
                     {"rim_dir", arr(solved.rimDir)},
                     {"hint", solved.hint}};
        } else if (type == "detail_spectrum") {
            Mesh targetMesh;
            if (c.contains("a")) {
                targetMesh = evaluate(c.at("a")).mesh;
            } else {
                std::vector<Mesh> parts;
                for (const auto& outId : result.outputs) {
                    parts.push_back(result.assets.at(outId).mesh);
                }
                targetMesh = combineDisjointMeshes(parts);
            }
            auto ds = analyzeDetailSpectrum(targetMesh, customMaterials);
            value = double(ds.violationCount);
            extra = {{"macro_energy", ds.macroEnergy},
                     {"meso_energy", ds.mesoEnergy},
                     {"micro_energy", ds.microEnergy},
                     {"spectral_slope_beta", ds.spectralSlopeBeta},
                     {"rest_area_fraction", ds.restAreaFraction},
                     {"sculpted_meso_edges", ds.sculptedMesoEdges},
                     {"sharp_90_corner_edges", ds.sharp90CornerEdges},
                     {"hint", ds.hint}};
        } else if (type == "bio_plausibility") {
            const auto& a = evaluate(c.at("a"));
            if (!a.bioReport) {
                throw std::invalid_argument("require bio_plausibility() expects a bio_entity node");
            }
            value = double(a.bioReport->violationCount);
            extra = bioPlausibilityToJSON(*a.bioReport);
        } else if (type == "view_consistency") {
            value = viewConsistency.contradictionScore;
            extra = multiViewConsistencyToJSON(viewConsistency);
        } else if (type == "reference_fit") {
            const auto& a = evaluate(c.at("a"));
            if (c.contains("ref")) {
                std::string refId = c.at("ref").get<std::string>();
                auto cit = conceptIndexById.find(refId);
                if (cit == conceptIndexById.end()) {
                    throw std::invalid_argument("unknown concept '" + refId + "' in reference_fit");
                }
                const auto& rImg = conceptImgs[cit->second];
                const auto& rAna = conceptAnalyses[cit->second];
                std::vector<uint8_t> rMask;
                rasterizeMeshSilhouetteAligned(a.mesh, rAna.estimatedYawDeg,
                                               rAna.estimatedElevationDeg, rAna.estimatedFovDeg,
                                               rImg.width, rImg.height, rAna.bboxMinX,
                                               rAna.bboxMinY, rAna.bboxMaxX, rAna.bboxMaxY, rMask);
                size_t inter = 0, uni = 0;
                for (size_t i = 0; i < rMask.size(); i++) {
                    bool b0 = rImg.fgMask[i] != 0, b1 = rMask[i] != 0;
                    if (b0 && b1) {
                        inter++;
                    }
                    if (b0 || b1) {
                        uni++;
                    }
                }
                double iou = uni > 0 ? double(inter) / double(uni) : 0.0;
                value = 1.0 - iou;
                extra = {{"reference_id", refId}, {"silhouette_iou", iou}, {"mismatch", value}};
            } else if (a.bioReport && a.bioReport->hasReferenceFit) {
                double iou = a.bioReport->fittedReferenceIoU;
                value = 1.0 - iou;
                extra = {{"silhouette_iou", iou}, {"mismatch", value}};
            } else {
                throw std::invalid_argument("require reference_fit() needs a concept id or a "
                                            "bio_entity with fit_reference");
            }
        } else if (type == "sheet_fidelity") {
            const auto& a = evaluate(c.at("a"));
            if (!a.sheetReport) {
                throw std::invalid_argument(
                    "require sheet_fidelity() expects a reconstruct_sheet or head_sheet node");
            }
            value = a.sheetReport->meanSilhouetteMismatch;
            extra = sheetFidelityToJSON(*a.sheetReport);
        } else if (auto reqHook = blender::getBlenderRecipeRequireHook();
                   reqHook && c.contains("a") &&
                   [&]() {
                       J cSpec = c;
                       cSpec["_base_dir"] = path.parent_path().string();
                       return reqHook(type, cSpec, &evaluate(c.at("a")),
                                      c.contains("b") ? &evaluate(c.at("b")) : nullptr, value,
                                      extra);
                   }()) {
            // Evaluated by Phase 0/1/2 Blender geometry, UV, bake & line-art gate hook
        } else {
            throw std::invalid_argument("unknown spatial assertion: " + type);
        }
        bool ok = c.value("strict", false) ? value < limit : value <= limit;
        pass &= ok;
        J checkEntry = {
            {"check", type}, {"measured", value}, {"limit", limit}, {"pass", ok}, {"spec", c}};
        if (!extra.empty()) {
            checkEntry["details"] = extra;
        }
        checks.push_back(checkEntry);
    }

    result.report = {{"schema", "forge.build/1"},
                     {"recipe", path.string()},
                     {"asset", recipe.value("asset", path.stem().string())},
                     {"cache_directory", cache.string()},
                     {"nodes", evaluations},
                     {"total_triangles", totalTriangles},
                     {"assertions", checks},
                     {"spatial_pass", pass},
                     {"visual_approval", false},
                     {"language", recipe.value("language", "recipe-json")},
                     {"actions", recipe.value("actions", J::array())},
                     {"concepts", recipe.value("concepts", J::array())}};
    if (!conceptAnalyses.empty()) {
        J refArr = J::array();
        for (const auto& ca : conceptAnalyses) {
            refArr.push_back(referenceAnalysisToJSON(ca));
        }
        result.report["reference_analysis"] = refArr;
        result.report["view_consistency"] = multiViewConsistencyToJSON(viewConsistency);
    }
    if (!styleLint.empty()) {
        result.report["style_lint"] = styleLint;
    }
    if (recipe.contains("role")) {
        result.report["role"] = recipe["role"];
    }
    if (recipe.contains("tags")) {
        result.report["tags"] = recipe["tags"];
    }
    if (recipe.contains("variants")) {
        result.report["variants"] = recipe["variants"];
    }
    if (recipe.contains("params")) {
        result.report["params"] = recipe["params"];
    }
    J animatedOutputs = J::array();
    bool cacheable = true;
    for (const auto& id : result.outputs) {
        if (animated.at(id))
            animatedOutputs.push_back(id);
        cacheable = cacheable && !nonCachedMap.at(id);
    }
    if (outputsCacheable)
        *outputsCacheable = cacheable && (!sampleSeconds || animatedOutputs.empty());
    result.report["animated_outputs"] = std::move(animatedOutputs);
    result.recipe = std::move(recipe);
    return result;
}

RecipeResult buildRecipe(const std::string& filename, const std::string& cacheDirectory,
                         std::optional<double> sampleSeconds,
                         const std::map<std::string, std::string>& paramOverrides, bool forceLoop) {
    return buildRecipeImpl(filename, cacheDirectory, sampleSeconds, paramOverrides, forceLoop, 0,
                           nullptr);
}

void exportRecipe(const RecipeResult& result, const std::string& directory) {
    fs::path dir = fs::absolute(directory);
    fs::create_directories(dir);
    for (auto& id : result.outputs) {
        const auto& a = result.assets.at(id);
        writeOBJ(a.mesh, (dir / (id + ".obj")).string(), true);
        save(dir / (id + ".semantic.json"), assetJSON(a));
        if (!a.bioGenomeJSON.empty()) {
            save(dir / (id + ".fent.json"), J::parse(a.bioGenomeJSON));
        }
        if (a.crowd)
            writeCrowdBake(*a.crowd, (dir / (id + ".crowd")).string());
        if (a.package)
            writeCharacterPackage(*a.package, (dir / (id + ".character")).string());
    }
    save(dir / "build.json", result.report);
    save(dir / "recipe.ir.json", result.recipe);
}

static J summarizeScene(const RecipeResult& r) {
    std::vector<Mesh> parts;
    double totalMass = 0.0;
    size_t socketsCount = 0;
    for (const auto& id : r.outputs) {
        const auto& a = r.assets.at(id);
        parts.push_back(a.mesh);
        std::string mat =
            a.mesh.faceMaterials.empty() ? "unassigned" : a.mesh.faceMaterials.front();
        totalMass += computeMassProperties(a.mesh, lookupMaterial(mat).densityKgM3).massKg;
        socketsCount += a.sockets.size();
    }
    Mesh combined = combineDisjointMeshes(parts);
    auto m = inspect(combined);
    Vec3 span{m.maximum.x - m.minimum.x, m.maximum.y - m.minimum.y, m.maximum.z - m.minimum.z};
    return {{"vertices", m.vertices},
            {"triangles", m.triangles},
            {"volume_m3", m.volume},
            {"surface_area_m2", m.surfaceArea},
            {"mass_kg", totalMass},
            {"sockets", socketsCount},
            {"bounds_m", {arr(m.minimum), arr(m.maximum)}},
            {"dimensions_m", arr(span)},
            {"spatial_pass", r.report.is_object() ? r.report.value("spatial_pass", true) : true}};
}

J diffRecipes(const RecipeResult& before, const RecipeResult& after) {
    J sb = summarizeScene(before);
    J sa = summarizeScene(after);
    auto db = sb["dimensions_m"], da = sa["dimensions_m"];
    return {
        {"schema", "forge.diff/1"},
        {"before_recipe", before.report.is_object() ? before.report.value("recipe", "") : ""},
        {"after_recipe", after.report.is_object() ? after.report.value("recipe", "") : ""},
        {"before", sb},
        {"after", sa},
        {"deltas",
         {{"triangles",
           int64_t(sa["triangles"].get<size_t>()) - int64_t(sb["triangles"].get<size_t>())},
          {"vertices",
           int64_t(sa["vertices"].get<size_t>()) - int64_t(sb["vertices"].get<size_t>())},
          {"volume_m3", sa["volume_m3"].get<double>() - sb["volume_m3"].get<double>()},
          {"surface_area_m2",
           sa["surface_area_m2"].get<double>() - sb["surface_area_m2"].get<double>()},
          {"mass_kg", sa["mass_kg"].get<double>() - sb["mass_kg"].get<double>()},
          {"dimensions_m",
           {da[0].get<double>() - db[0].get<double>(), da[1].get<double>() - db[1].get<double>(),
            da[2].get<double>() - db[2].get<double>()}},
          {"spatial_pass_changed", sb["spatial_pass"] != sa["spatial_pass"]}}}};
}
} // namespace forge
