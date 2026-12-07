#include "forge/Portable.hpp"
#include "forge/BioEntity.hpp"
#include "forge/Bundle.hpp"
#include "forge/CharacterVision.hpp"
#include "forge/Core.hpp"
#include "forge/FieldGeometry.hpp"
#include "forge/GLB.hpp"
#include "forge/Language.hpp"
#include "forge/Materials.hpp"
#include "forge/Morphs.hpp"
#include "forge/Physics.hpp"
#include "forge/Recipe.hpp"
#include "forge/Registry.hpp"
#include "forge/Retarget.hpp"
#include "forge/Rigging.hpp"
#include "forge/SecondarySim.hpp"
#include "forge/SheetReconstruct.hpp"
#include "forge/SpectralAnalysis.hpp"
#include "forge/StdLib.hpp"
#include "forge/UV.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <tuple>
#ifdef __APPLE__
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#endif
using namespace forge;
using J = nlohmann::json;
namespace fs = std::filesystem;

static void check(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void writeText(const fs::path& p, const std::string& s) {
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    std::ofstream f(p);
    f << s;
    if (!f) {
        throw std::runtime_error("test fixture write failed: " + p.string());
    }
}

static void writeAnimatedGLB(const fs::path& path) {
    std::vector<uint8_t> bin;
    auto append = [&](const auto& values) {
        size_t offset = bin.size();
        const auto* data = reinterpret_cast<const uint8_t*>(values.data());
        bin.insert(bin.end(), data, data + values.size() * sizeof(values[0]));
        return offset;
    };
    std::array<float, 9> positions{0, 0, 0, 1, 0, 0, 0, 1, 0};
    std::array<uint16_t, 12> joints{};
    std::array<float, 12> weights{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    std::array<float, 16> bind{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    std::array<float, 2> times{0, 1};
    std::array<float, 6> translate{0, 0, 0, 0, 1, 0};
    auto p = append(positions), j = append(joints), w = append(weights), b = append(bind),
         t = append(times), a = append(translate);
    J root = {
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"scenes", J::array({J{{"nodes", {0}}}})},
        {"nodes",
         J::array({J{{"children", {1, 2}}}, J{{"name", "joint"}}, J{{"mesh", 0}, {"skin", 0}}})},
        {"skins", J::array({J{{"joints", {1}}, {"inverseBindMatrices", 3}}})},
        {"meshes",
         J::array({J{{"primitives",
                      J::array({J{{"attributes",
                                   {{"POSITION", 0}, {"JOINTS_0", 1}, {"WEIGHTS_0", 2}}}}})}}})},
        {"buffers", J::array({J{{"byteLength", bin.size()}}})},
        {"bufferViews", J::array()},
        {"accessors", J::array()},
        {"animations",
         J::array({J{
             {"name", "raise"},
             {"samplers", J::array({J{{"input", 4}, {"output", 5}, {"interpolation", "LINEAR"}}})},
             {"channels", J::array({J{{"sampler", 0},
                                      {"target", {{"node", 1}, {"path", "translation"}}}}})}}})}};
    for (auto [offset, length] : std::vector<std::pair<size_t, size_t>>{{p, sizeof(positions)},
                                                                        {j, sizeof(joints)},
                                                                        {w, sizeof(weights)},
                                                                        {b, sizeof(bind)},
                                                                        {t, sizeof(times)},
                                                                        {a, sizeof(translate)}}) {
        root["bufferViews"].push_back(
            {{"buffer", 0}, {"byteOffset", offset}, {"byteLength", length}});
    }
    for (auto [view, type, count, component] :
         std::vector<std::tuple<int, std::string, int, int>>{{0, "VEC3", 3, 5126},
                                                             {1, "VEC4", 3, 5123},
                                                             {2, "VEC4", 3, 5126},
                                                             {3, "MAT4", 1, 5126},
                                                             {4, "SCALAR", 2, 5126},
                                                             {5, "VEC3", 2, 5126}}) {
        root["accessors"].push_back(
            {{"bufferView", view}, {"componentType", component}, {"count", count}, {"type", type}});
    }
    std::string json = root.dump();
    while (json.size() % 4) {
        json += ' ';
    }
    while (bin.size() % 4) {
        bin.push_back(0);
    }
    uint32_t header[5] = {0x46546c67, 2, uint32_t(28 + json.size() + bin.size()),
                          uint32_t(json.size()), 0x4e4f534a};
    uint32_t chunk[2] = {uint32_t(bin.size()), 0x004e4942};
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<char*>(header), 20);
    out.write(json.data(), json.size());
    out.write(reinterpret_cast<char*>(chunk), 8);
    out.write(reinterpret_cast<char*>(bin.data()), bin.size());
}

// A Tripo-style palette contains both Spine1 and Spine2 and individually
// animated fingers. Put a child first to exercise the order permitted by glTF.
static void checkDetailedRetarget(const fs::path& dir) {
    RiggedModel rig;
    rig.mesh = box({0.1, 0.1, 0.1});
    const std::array<std::string, 7> names{"Spine2",      "Hips",     "Spine1",        "LeftArm",
                                           "LeftForeArm", "LeftHand", "LeftHandIndex1"};
    const std::array<int, 7> parents{2, -1, 1, 0, 3, 4, 5};
    const std::array<Vec3, 7> offsets{
        {{0, .2, 0}, {0, .5, 0}, {0, .2, 0}, {.1, 0, 0}, {.2, 0, 0}, {.2, 0, 0}, {.05, 0, 0}}};
    for (size_t i = 0; i < names.size(); ++i) {
        RigJoint joint;
        joint.name = "mixamorig:" + names[i];
        joint.parent = parents[i];
        joint.localTranslation = offsets[i];
        rig.joints.push_back(joint);
    }
    auto restWorld = computeRigWorldMatrices(rig, {}, offsets[1]);
    check(std::abs(restWorld[0][13] - .9) < 1e-5, "child-first skin palette lost its parent");
    for (size_t i = 0; i < names.size(); ++i) {
        for (size_t axis = 0; axis < 3; ++axis) {
            rig.joints[i].inverseBindMatrix[12 + axis] = -restWorld[i][12 + axis];
        }
    }
    rig.skinJoints.resize(rig.mesh.positions.size(), {6, 0, 0, 0});
    rig.skinWeights.resize(rig.mesh.positions.size(), {1, 0, 0, 0});
    std::vector<std::array<float, 4>> neutral(names.size(), {0, 0, 0, 1});
    auto bent = neutral;
    bent[0] = {0, 0, float(std::sin(.12)), float(std::cos(.12))};
    bent[2] = {0, float(std::sin(.2)), 0, float(std::cos(.2))};
    bent[6] = {float(std::sin(.4)), 0, 0, float(std::cos(.4))};
    RigAnimationClip clip{"gesture", 1, {{0, offsets[1], neutral}, {1, offsets[1], bent}}};
    auto source = (dir / "detailed-motion.glb").string();
    writeSkinnedGLB(rig, source, {clip});
    auto target = rig;
    // A lower arm in the target bind pose must not get pulled into the source T-pose.
    target.joints[3].localRotation = {0, 0, float(std::sin(-.16)), float(std::cos(-.16))};
    RetargetOptions options;
    options.lockFeet = false;
    auto result = retargetAnimation(target, source, options);
    check(result.quality.mappedJoints == names.size(), "detailed skeleton correspondences lost");
    check(std::abs(result.clip.frames.front().localRotations[3][2] -
                   target.joints[3].localRotation[2]) < 1e-5,
          "neutral source changed target's arm bind rotation");
    auto same = retargetAnimation(rig, source, options);
    for (size_t i = 0; i < names.size(); ++i) {
        const auto& got = same.clip.frames.back().localRotations[i];
        float dot = 0;
        for (size_t k = 0; k < 4; ++k) {
            dot += got[k] * bent[i][k];
        }
        check(std::abs(dot) > .999999f, "distinct spine or finger track was lost");
    }
    const auto expected = importGLB(source, "gesture", .5);
    const auto actual = sampleRetargetedClip(same, .5);
    for (size_t i = 0; i < expected.mesh.positions.size(); ++i) {
        const auto& a = expected.mesh.positions[i];
        const auto& b = actual.mesh.positions[i];
        check(std::hypot(a.x - b.x, a.y - b.y, a.z - b.z) < 1e-5,
              "retarget skin differs from direct GLB playback");
    }
}

static int run();
int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    } catch (...) {
        std::cerr << "FAIL: unknown exception\n";
        return 1;
    }
}
static int run() {
    auto dir = fs::temp_directory_path() /
               ("forge-systems-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(forge::processId()));
    fs::create_directories(dir);

    // 1. Analytical mass, inertia, hollow cavity & convex decomposition
    Mesh solidBeam = painted(box({1.0, 2.0, 0.5}), "dark_oak");
    auto beamMass = computeMassProperties(solidBeam, 720.0);
    check(std::abs(beamMass.volumeM3 - 1.0) < 1e-6, "analytical volume error");
    check(std::abs(beamMass.massKg - 720.0) < 1e-4, "analytical mass error");
    // I_xx for 1 x 2 x 0.5 box of mass 720 = 720/12 * (2^2 + 0.5^2) = 60 * 4.25 = 255
    check(std::abs(beamMass.inertiaTensor[0] - 255.0) < 1e-2, "analytical inertia tensor error");
    check(!beamMass.hollow, "solid beam flagged hollow");

    // Open-top hollow box -> enclosure ratio < 0.55 -> hollow cavity detected
    Mesh outerShell = box({1.0, 1.0, 1.0});
    Mesh innerVoid = transformed(box({0.92, 0.96, 0.92}), {0.0, 0.05, 0.0});
    Mesh openCrate = booleanOp(outerShell, innerVoid, "subtract");
    auto crateMass = computeMassProperties(openCrate, 380.0);
    check(crateMass.hollow, "open hollow crate not detected as hollow");

    // L-shape convex decomposition
    Mesh armA = box({1.0, 0.2, 0.2});
    Mesh armB = transformed(box({0.2, 1.0, 0.2}), {0.4, 0.4, 0.0});
    Mesh lShape = booleanOp(armA, armB, "union");
    auto hulls = convexDecomposition(lShape, 6, 0.02);
    check(hulls.size() >= 2, "concave L-shape was not decomposed into multiple convex hulls");

    // 2. StdLib ergonomics + profiles + custom +X socket + mortise/tenon joinery
    writeText(dir / "katana_and_joinery.forge", R"(
asset katana_joinery {
    role "hero_weapon"
    use_style "iron_armory"
    blade = extrude(profile: profiles.blade, height: human.arm_reach, divisions: 4, taper: 0.72, material: "forged_steel")
    grip_raw = extrude(profile: profiles.octagon, height: 26cm, material: "leather")
    grip_side = socket(grip_raw, name: "side_pin", normal: [1, 0, 0])
    post_raw = box([20cm, 120cm, 20cm], bevel: joinery.bevel_timber, material: "dark_oak")
    post_grounded = ground(post_raw)
    post = mortise(post_grounded, socket: "top", dimensions: [8cm, 10cm, 8cm])
    cap_raw = box([20cm, 20cm, 20cm], bevel: joinery.bevel_timber, material: "dark_oak")
    cap = tenon(cap_raw, socket: "bottom", dimensions: [7.9cm, 9.8cm, 7.9cm])
    mount cap.bottom.tenon_shoulder -> post.top.mortise flush as fitted_cap
    require interpenetration(fitted_cap, post) <= 0.1mm3
    require budget(triangles) <= 10000
    require style_compliance() <= 0
    show post, fitted_cap, blade, grip_side
}
)");
    auto kj = buildRecipe((dir / "katana_and_joinery.forge").string());
    check(kj.report["spatial_pass"] == true, "std ergonomics, profiles or mortise/tenon failed");
    check(kj.report["style_lint"]["compliant"] == true, "valid iron_armory style failed lint");

    // 3. Style compliance failure detection
    writeText(dir / "bad_style.forge", R"(
asset bad_style {
    role "prop_small"
    use_style "dojo_timber"
    wrong = box([50cm, 50cm, 50cm], bevel: 4cm, material: "neon_plastic")
    require style_compliance() <= 0
    show wrong
}
)");
    auto badStyle = buildRecipe((dir / "bad_style.forge").string());
    check(badStyle.report["spatial_pass"] == false, "non-compliant style should fail");
    check(badStyle.report["style_lint"]["violation_count"].get<size_t>() >= 2,
          "expected both palette and bevel violations");

    // 4. Jolt Physics: Stability pass vs top-heavy tip-over fail
    writeText(dir / "stable_pedestal.forge", R"(
asset stable_pedestal {
    base = ground(box([80cm, 60cm, 80cm], material: "stone"))
    require stability(base) <= 2deg
    show base
}
)");
    auto stableRes = buildRecipe((dir / "stable_pedestal.forge").string());
    check(stableRes.report["spatial_pass"] == true, "grounded wide pedestal should be stable");

    auto farCube = transformed(box({1, 1, 1}), {500, .5, -500});
    auto farStability = checkStability({farCube});
    check(farStability.settled && farStability.maxDriftM < .001,
          "stability floor ends before the authored geometry");
    auto debris = simulateFractureRigidBodies({farCube}, 120, 60, 0, 0);
    check(std::abs(debris.back().front().position.y - .5) < .01,
          "fracture debris fell through the floor outside the origin");
    bool badAxisRejected = false;
    try {
        checkArticulation(farCube, farCube, {}, {}, 45.);
    } catch (const std::invalid_argument&) {
        badAxisRejected = true;
    }
    check(badAxisRejected, "zero rotation axis silently changed the hinge direction");

    writeText(dir / "tipping_prop.forge", R"(
asset tipping_prop {
    stem = ground(box([4cm, 60cm, 20cm], material: "dark_oak"))
    heavy_overhang = transform(box([80cm, 30cm, 20cm], material: "dark_oak"), translation: [42cm, 75cm, 0cm])
    unbalanced = union(stem, heavy_overhang)
    require stability(unbalanced) <= 5deg
    show unbalanced
}
)");
    auto tippingRes = buildRecipe((dir / "tipping_prop.forge").string());
    check(tippingRes.report["spatial_pass"] == false, "top-heavy cantilevered prop did not tip");

    // 5. Jolt Articulation Sweep: clear door swing vs blocked door swing
    writeText(dir / "door_clear.forge", R"(
asset door_clear {
    jamb = ground(box([12cm, human.door_min, 12cm], material: "aged_cedar"))
    leaf_raw = ground(box([human.door_width, 2m, 4cm], material: "aged_cedar"))
    leaf_moved = transform(leaf_raw, translation: [53.5cm, 0cm, 0cm])
    leaf = socket(leaf_moved, name: "hinge", from: "left", offset: [0cm, 0cm, 0cm], normal: [0, 1, 0])
    require articulation(leaf, jamb, socket: "hinge", axis: [0, 1, 0], sweep: 90deg) <= 0.1mm3
    show jamb, leaf
}
)");
    auto clearDoor = buildRecipe((dir / "door_clear.forge").string());
    check(clearDoor.report["spatial_pass"] == true, "clear door swing failed articulation");

    writeText(dir / "door_blocked.forge", R"(
asset door_blocked {
    blocker = ground(transform(box([20cm, 2m, 20cm], material: "stone"), translation: [45cm, 0cm, -45cm]))
    leaf_raw = ground(box([90cm, 2m, 5cm], material: "aged_cedar"))
    leaf_moved = transform(leaf_raw, translation: [45cm, 0cm, 0cm])
    leaf = socket(leaf_moved, name: "hinge", from: "left", normal: [0, 1, 0])
    require articulation(leaf, blocker, socket: "hinge", axis: [0, 1, 0], sweep: 90deg) <= 0.1mm3
    show blocker, leaf
}
)");
    auto blockedDoor = buildRecipe((dir / "door_blocked.forge").string());
    check(blockedDoor.report["spatial_pass"] == false,
          "obstructed door swing did not detect collision");

    // 6. Jolt Level Playability: human doorway pass vs 1.2m low lintel block
    writeText(dir / "hallway_playable.forge", R"(
asset hallway_playable {
    floor = transform(box([6m, 20cm, 6m], material: "stone"), translation: [0m, -10cm, 0m])
    left_wall = ground(transform(box([2m, 2.5m, 20cm], material: "stone"), translation: [-1.6m, 0m, 0m]))
    right_wall = ground(transform(box([2m, 2.5m, 20cm], material: "stone"), translation: [1.6m, 0m, 0m]))
    lintel = transform(box([1.2m, 40cm, 20cm], material: "stone"), translation: [0m, 2.3m, 0m])
    require playable(from: [0m, 0m, 1.8m], to: [0m, 0m, -1.8m]) <= 15cm
    show floor, left_wall, right_wall, lintel
}
)");
    auto playableRoom = buildRecipe((dir / "hallway_playable.forge").string());
    check(playableRoom.report["spatial_pass"] == true, "2.1m doorway blocked player capsule");

    writeText(dir / "hallway_too_low.forge", R"(
asset hallway_too_low {
    floor = transform(box([6m, 20cm, 6m], material: "stone"), translation: [0m, -10cm, 0m])
    low_lintel = transform(box([4m, 1m, 30cm], material: "stone"), translation: [0m, 1.4m, 0m])
    require playable(from: [0m, 0m, 1.8m], to: [0m, 0m, -1.8m]) <= 15cm
    show floor, low_lintel
}
)");
    auto blockedRoom = buildRecipe((dir / "hallway_too_low.forge").string());
    check(blockedRoom.report["spatial_pass"] == false,
          "0.9m clearance doorway allowed 1.75m human");

    // 7. Weathering, Voronoi wood-grain fracture, State Variants & One-Pass Shippable Bundle
    writeText(dir / "pillar_variant.forge", R"(
asset pillar_variant {
    param state = "intact"
    param age = 0.72
    role "prop"
    use_style "dojo_timber"
    tags "timber", "destructible", "pillar"
    variants "intact", "damaged"

    raw = ground(box([28cm, 220cm, 28cm], bevel: 8mm, material: "aged_cedar"))
    aged = weather(raw, age: age, seed: 7)
    shattered = fracture(aged, pieces: 5, seed: 42, grain: [0, 1, 0])
    final_pillar = select_state(state, intact: aged, damaged: shattered)
    show final_pillar
}
)");
    auto intactPillar = buildRecipe((dir / "pillar_variant.forge").string());
    bool sawWeatherTag = false;
    for (const auto& mat : intactPillar.assets.at("final_pillar").mesh.faceMaterials) {
        if (mat == "weathered_edge" || mat == "crevice_dirt" || mat == "top_moss" ||
            mat == "top_dust") {
            sawWeatherTag = true;
        }
    }
    check(sawWeatherTag, "parametric weathering produced no wear regions");

    auto damagedPillar =
        buildRecipe((dir / "pillar_variant.forge").string(), "", {}, {{"state", "damaged"}});
    const auto& shards = damagedPillar.assets.at("final_pillar").shards;
    check(shards.size() >= 3, "Voronoi wood-grain fracture produced too few shards");
    double shardVolSum = 0.0;
    for (const auto& sh : shards) {
        auto sm = inspect(sh);
        check(sm.watertight, "fracture shard is not watertight");
        shardVolSum += sm.volume;
    }
    double origVol = inspect(intactPillar.assets.at("final_pillar").mesh).volume;
    check(std::abs(shardVolSum - origVol) < 1e-5, "Voronoi fracture did not conserve solid volume");

    // Export full shippable bundle with LOD0..LOD3 + GLBs + collision + variants
    auto bundleOut = dir / "bundle_out";
    auto bundleReport = exportBundle((dir / "pillar_variant.forge").string(), bundleOut.string());
    check(bundleReport["primary"]["lods"].size() == 4, "expected 4 LOD levels");
    size_t lod0Tris = bundleReport["primary"]["lods"][0]["triangles"].get<size_t>();
    size_t lod3Tris = bundleReport["primary"]["lods"][3]["triangles"].get<size_t>();
    check(lod3Tris < lod0Tris, "meshoptimizer LOD3 did not reduce bevelled pillar triangles");
    // Validate written GLB round-trips through cgltf
    auto roundTripLod0 = importGLB((bundleOut / "lods/LOD0.glb").string());
    check(!roundTripLod0.mesh.positions.empty(), "exported LOD0.glb failed cgltf import");
    check(bundleReport["variants"].contains("intact") &&
              bundleReport["variants"].contains("damaged"),
          "state variants missing from bundle");
    check(bundleReport["variants"]["damaged"]["shards_count"].get<size_t>() == shards.size(),
          "damaged variant shards missing in bundle");

    writeText(dir / "tile.forge", R"(asset tile {
        param state = "grounded"
        param size = 1m
        variants "grounded", "floating"
        base = ground(box([size, size, size]))
        high = transform(base, translation: [0m, 1m, 0m])
        tile = select_state(state, grounded: base, floating: high)
        require grounding(tile) <= 1mm
        show tile
    })");
    auto failingBundle = exportBundleWithBase((dir / "tile.forge").string(),
        (dir / "tile-bundle").string(), "", true, {{"size", "50cm"}});
    const auto& floating = failingBundle.manifest.at("variants").at("floating");
    const auto& failure = floating.at("failed_assertions").at(0);
    check(failingBundle.manifest.at("spatial_pass") == false &&
              failingBundle.manifest.at("primary").at("spatial_pass") == true &&
              failure.at("measured") == 1.0 && failure.at("spec").at("source").at("line") == 8,
          "variant failure did not identify the discrepant grounding assertion");
    check(floating.at("sockets").at("tile.top").at("position").at(1) == 1.5,
          "variant export ignored the size override");
    writeText(dir / "nested.forge", R"(asset nested {
        tile = include("tile.forge", state: "floating")
        show tile
    })");
    auto nested = buildRecipe((dir / "nested.forge").string());
    check(nested.report.at("spatial_pass") == false &&
              nested.report.at("assertions").at(0).at("include_chain") == J::array({"tile"}),
          "failed assertion in an included asset was lost");

    // 8. Local Kitbash Registry + Parameterized include() + Metric Diff
    auto regDir = dir / "registry";
    writeText(dir / "beam_module.forge", R"(
asset beam_module {
    param span = 2m
    role "prop_small"
    use_style "dojo_timber"
    tags "timber", "beam"
    beam = ground(box([span, 18cm, 22cm], bevel: 3mm, material: "aged_cedar"))
    show beam
}
)");
    auto regAdd = indexAssetInRegistry((dir / "beam_module.forge").string(), regDir.string());
    check(regAdd["total_entries"] == 1, "registry add failed");
    RegistryQuery rq;
    rq.tag = "beam";
    rq.socket = "top";
    rq.maxTriangles = 5000;
    auto regMatches = queryRegistry(regDir.string(), rq);
    check(regMatches["count"] == 1, "registry query failed to match indexed beam");

    auto sharedRegistry = (dir / "parallel-registry").string();
    std::promise<void> start;
    auto ready = start.get_future().share();
    std::vector<std::future<void>> writers;
    for (int i = 0; i < 8; ++i) {
        std::string id = "module_" + std::to_string(i);
        auto path = dir / (id + ".forge");
        writeText(path, "asset " + id + " { b = box([1m,1m,1m])\n show b\n}");
        writers.push_back(std::async(std::launch::async, [ready, path, sharedRegistry] {
            ready.wait();
            indexAssetInRegistry(path.string(), sharedRegistry);
        }));
    }
    start.set_value();
    for (auto& writer : writers) writer.get();
    check(queryRegistry(sharedRegistry)["count"] == 8, "parallel registry additions lost an entry");
    // A renamed recipe can supersede two records: its old path and the new asset ID.
    writeText(dir / "module_1.forge", "asset module_0 { b = box([2m,1m,1m])\n show b\n}");
    auto renamed = indexAssetInRegistry((dir / "module_1.forge").string(), sharedRegistry);
    check(renamed["total_entries"] == 7, "a registry upsert duplicated the new asset ID");
    auto afterRename = queryRegistry(sharedRegistry);
    size_t renamedCount = 0;
    for (const auto& entry : afterRename["matches"]) {
        check(entry["id"] != "module_1", "registry retained old ID for renamed recipe");
        if (entry["id"] == "module_0") {
            check(entry["path"] == renamed["entry"]["path"], "registry retained superseded path");
            ++renamedCount;
        }
    }
    check(renamedCount == 1, "registry did not publish exactly one entry for renamed asset");

    writeText(dir / "assembled_bay.forge", R"(
asset assembled_bay {
    custom_beam = include("beam_module.forge", span: 3.6m)
    show custom_beam
}
)");
    auto bayRes = buildRecipe((dir / "assembled_bay.forge").string());
    auto bayStats = inspect(bayRes.assets.at("custom_beam").mesh);
    check(std::abs((bayStats.maximum.x - bayStats.minimum.x) - 3.6) < 1e-4,
          "parameterized include() did not override span to 3.6m");
    writeText(dir / "invalid_beam.forge", R"(asset invalid_beam {
        beam = include("beam_module.forge", span: 3s)
        show beam
    })");
    bool wrongUnitsRejected = false;
    try {
        buildRecipe((dir / "invalid_beam.forge").string());
    } catch (const LanguageError& e) {
        wrongUnitsRejected = std::string(e.what()).find("unit mismatch") != std::string::npos;
    }
    check(wrongUnitsRejected, "include converted seconds into metres");

    auto baseBeamRes = buildRecipe((dir / "beam_module.forge").string());
    auto diff = diffRecipes(baseBeamRes, bayRes);
    check(diff["deltas"]["volume_m3"].get<double>() > 0.05, "metric diff volume delta wrong");

    // 9. Animated GLB looping check
    writeAnimatedGLB(dir / "loop_test.glb");
    auto clamped = importGLB((dir / "loop_test.glb").string(), "raise", 1.5, false);
    auto looped = importGLB((dir / "loop_test.glb").string(), "raise", 1.5, true);
    check(std::abs(clamped.mesh.positions[0].y - 1.0) < 1e-5, "clamped clip should hold at 1.0");
    check(std::abs(looped.mesh.positions[0].y - 0.5) < 1e-5,
          "looped clip at 1.5s should wrap to 0.5s");

    // 10. Automatic xatlas UV Unwrapping + MikkTSpace Tangents + require uv_valid()
    Mesh carvedBlock = subtractBox(painted(box({0.8, 0.8, 0.8}, 0.02), "dark_oak"), {0.3, 0.3, 0.4},
                                   {0.0, 0.35, 0.0});
    auto unwrapped = unwrapMeshUV(carvedBlock, 512, 6);
    check(unwrapped.metrics.valid && unwrapped.metrics.overlapRatio <= 1e-4 &&
              unwrapped.metrics.nanTangents == 0 && unwrapped.metrics.chartCount >= 2,
          "xatlas UV unwrap or tangent space validation failed");

    checkDetailedRetarget(dir);

    // 11. Geodesic Voxel Auto-Rigging + Pose Gate + Cross-Skeleton Mixamo Retargeting + Foot/Grip
    // IK Narrow featureless pole must be rejected by the A-pose/T-pose arm-span gate
    bool rejectedNarrowPole = false;
    try {
        autoRigHumanoid(box({0.20, 1.75, 0.20}));
    } catch (const std::invalid_argument& e) {
        rejectedNarrowPole = std::string(e.what()).find("arms") != std::string::npos;
    }
    check(rejectedNarrowPole, "auto_rig failed to reject armless pole mesh");

    // Build a synthetic Mixamo-named source animation GLB (1.40m tall rig with hip shift + sword
    // swing)
    Mesh srcTorso = transformed(box({0.26, 0.48, 0.18}), {0, 0.96, 0});
    Mesh srcHead = transformed(box({0.18, 0.22, 0.18}), {0, 1.29, 0});
    Mesh srcLArm = transformed(box({0.52, 0.10, 0.10}), {0.38, 1.12, 0});
    Mesh srcRArm = transformed(box({0.52, 0.10, 0.10}), {-0.38, 1.12, 0});
    Mesh srcLLeg = transformed(box({0.13, 0.74, 0.13}), {0.10, 0.37, 0});
    Mesh srcRLeg = transformed(box({0.13, 0.74, 0.13}), {-0.10, 0.37, 0});
    Mesh srcCharMesh = booleanOp(booleanOp(booleanOp(srcTorso, srcHead, "union"),
                                           booleanOp(srcLArm, srcRArm, "union"), "union"),
                                 booleanOp(srcLLeg, srcRLeg, "union"), "union");
    RiggedModel mixamoSourceRig = autoRigHumanoid(srcCharMesh, 1.40);
    for (auto& j : mixamoSourceRig.joints) {
        j.name = "mixamorig:" + j.name;
    }
    // Author a 1.0s source clip where Hips drift forward 8cm while feet stay near ground (testing
    // foot lock) and RightArm swings forward 35 deg
    RigAnimationClip srcClip;
    srcClip.name = "slash_step";
    srcClip.durationSeconds = 1.0;
    std::vector<std::array<float, 4>> restLocal(mixamoSourceRig.joints.size(), {0, 0, 0, 1});
    for (int f = 0; f <= 10; f++) {
        double t = double(f) / 10.0;
        auto rots = restLocal;
        // Bring RightArm (index 10, extending along -X) forward in front of chest (-Y yaw = -75
        // deg)
        double yaw = (-72.0 - 10.0 * t) * 3.141592653589793 / 180.0;
        rots[10] = {0.0f, float(std::sin(yaw * 0.5)), 0.0f, float(std::cos(yaw * 0.5))};
        Vec3 rootT = mixamoSourceRig.joints[0].localTranslation;
        rootT.z -= 0.03 * t;
        srcClip.frames.push_back({t, rootT, rots});
    }
    auto srcMocapPath = dir / "mixamo_slash.glb";
    writeSkinnedGLB(mixamoSourceRig, srcMocapPath.string(), {srcClip}, true);

    // Author a 1.78m target character directly in .forge, auto-rig it, retarget Mixamo clip with
    // foot-lock + two-hand grip IK!
    writeText(dir / "samurai_retargeted.forge", R"(
asset samurai_retargeted {
    torso = transform(box([34cm, 62cm, 22cm], bevel: 1cm, material: "cloth"), translation: [0m, 120cm, 0m])
    head = transform(box([22cm, 26cm, 22cm], bevel: 2cm, material: "cloth"), translation: [0m, 165cm, 0m])
    arm_l = transform(box([66cm, 12cm, 12cm], bevel: 1cm, material: "cloth"), translation: [48cm, 142cm, 0m])
    arm_r = transform(box([66cm, 12cm, 12cm], bevel: 1cm, material: "cloth"), translation: [-48cm, 142cm, 0m])
    leg_l = ground(transform(box([16cm, 94cm, 16cm], bevel: 1cm, material: "cloth"), translation: [12cm, 0m, 0m]))
    leg_r = ground(transform(box([16cm, 94cm, 16cm], bevel: 1cm, material: "cloth"), translation: [-12cm, 0m, 0m]))
    statue = union(torso, head, arm_l, arm_r, leg_l, leg_r)

    hero = auto_rig(statue, height: 178cm)
    action_pose = retarget(hero, source: "mixamo_slash.glb", clip: "slash_step", time: 0.6s,
                           lock_feet: true, left_hand_target: [12cm, 132cm, -38cm])

    require uv_valid(statue) <= 0
    require rig_integrity(hero) <= 0
    require motion_quality(action_pose) <= 5mm
    show action_pose
}
)");
    auto samuraiRes = buildRecipe((dir / "samurai_retargeted.forge").string());
    check(samuraiRes.report["spatial_pass"] == true,
          "auto_rig, uv_valid, rig_integrity or motion_quality failed on samurai");
    writeText(dir / "cast.forge", R"(asset cast {
        hero = include("samurai_retargeted.forge")
        require rig_integrity(hero) <= 0
        require motion_quality(hero) <= 5mm
        show hero
    })");
    for (int build = 0; build < 2; ++build) {
        auto cast = buildRecipe((dir / "cast.forge").string());
        const auto& hero = cast.assets.at("hero");
        check(cast.report.at("spatial_pass") == true && hero.rig && hero.retargeted &&
                  hero.retargeted->clip.name == samuraiRes.assets.at("action_pose").retargeted->clip.name,
              "single-output include lost the skeleton or retargeted motion");
        check(cast.report.at("animated_outputs") == J::array({"hero"}),
              "included clip missing from animation capture");
        check(hero.sockets.contains("top") && hero.sockets.contains("action_pose.top"),
              "single-output include lost named sockets");
    }
    writeText(dir / "still_cast.forge", R"(asset still_cast {
        unused = include("samurai_retargeted.forge")
        tile = include("beam_module.forge")
        show tile
    })");
    auto stillCast = buildRecipe((dir / "still_cast.forge").string());
    check(stillCast.report.at("animated_outputs").empty(),
          "hidden clip enabled animation capture for a static output");

    // Verify geodesic voxel leg isolation: left ankle vertices must have 0 weight on
    // RightFoot/RightLeg
    const auto& heroRig = *samuraiRes.assets.at("action_pose").rig;
    int rLegIdx = -1, rFootIdx = -1;
    for (size_t j = 0; j < heroRig.joints.size(); j++) {
        if (heroRig.joints[j].name == "RightLeg") {
            rLegIdx = int(j);
        }
        if (heroRig.joints[j].name == "RightFoot") {
            rFootIdx = int(j);
        }
    }
    for (size_t v = 0; v < heroRig.mesh.positions.size(); v++) {
        const auto& p = heroRig.mesh.positions[v];
        if (p.x > 0.06 && p.y < 0.25) {
            for (int k = 0; k < 4; k++) {
                if (heroRig.skinWeights[v][size_t(k)] > 0.05f) {
                    int jid = heroRig.skinJoints[v][size_t(k)];
                    check(jid != rLegIdx && jid != rFootIdx,
                          "cross-thigh weight bleed detected on left lower leg");
                }
            }
        }
    }

    auto charBundleOut = dir / "samurai_bundle";
    auto charBundle =
        exportBundle((dir / "samurai_retargeted.forge").string(), charBundleOut.string());
    check(charBundle["primary"].contains("rigged_exports"),
          "rigged character GLB missing from bundle");
    auto exportedRigGlb =
        charBundle["primary"]["rigged_exports"]["action_pose"]["glb"].get<std::string>();
    auto reloadedPose = importGLB(exportedRigGlb, "slash_step", 0.5, false);
    check(!reloadedPose.mesh.positions.empty(),
          "exported retargeted character GLB failed cgltf reload");

    // 12. Forge 0.4: Multi-Archetype Creature Auto-Rigging (Quadruped, Arachnid, Winged) + Gaits
    writeText(dir / "wolf_quadruped.forge", R"(
asset wolf_quadruped {
    torso = transform(box([26cm, 26cm, 72cm], bevel: 1cm, material: "dark_oak"), translation: [0m, 48cm, 0m])
    head = transform(box([20cm, 20cm, 24cm], bevel: 1cm, material: "dark_oak"), translation: [0m, 62cm, -44cm])
    tail = transform(box([8cm, 8cm, 32cm], bevel: 5mm, material: "dark_oak"), translation: [0m, 52cm, 48cm])
    fl = ground(transform(box([9cm, 48cm, 9cm], bevel: 5mm, material: "dark_oak"), translation: [11cm, 0m, -26cm]))
    fr = ground(transform(box([9cm, 48cm, 9cm], bevel: 5mm, material: "dark_oak"), translation: [-11cm, 0m, -26cm]))
    bl = ground(transform(box([10cm, 48cm, 10cm], bevel: 5mm, material: "dark_oak"), translation: [11cm, 0m, 26cm]))
    br = ground(transform(box([10cm, 48cm, 10cm], bevel: 5mm, material: "dark_oak"), translation: [-11cm, 0m, 26cm]))
    wolf_mesh = union(torso, head, tail, fl, fr, bl, br)

    wolf_rig = auto_rig(wolf_mesh, archetype: "auto")
    wolf_trot = gait(wolf_rig, style: "trot", speed: 2.2, duration: 1.0s, time: 0.25s, loop: true)

    require rig_integrity(wolf_rig) <= 0
    require motion_quality(wolf_trot) <= 2mm
    show wolf_trot
}
)");
    auto wolfRes = buildRecipe((dir / "wolf_quadruped.forge").string());
    check(wolfRes.report["spatial_pass"] == true, "quadruped auto_rig or trot gait failed");
    check(wolfRes.assets.at("wolf_rig").rig->archetype == "quadruped" &&
              wolfRes.assets.at("wolf_rig").rig->joints.size() >= 22,
          "auto archetype classifier did not detect quadruped");

    // Arachnid & Winged archetype classification + procedural crawl/flap gaits
    Mesh spiderBody = transformed(box({0.28, 0.16, 0.42}), {0, 0.22, 0});
    for (int i = 0; i < 4; i++) {
        double z = -0.15 + 0.10 * double(i);
        Mesh legL = booleanOp(transformed(box({0.42, 0.05, 0.05}), {0.28, 0.24, z}),
                              transformed(box({0.05, 0.26, 0.05}), {0.47, 0.13, z}), "union");
        Mesh legR = booleanOp(transformed(box({0.42, 0.05, 0.05}), {-0.28, 0.24, z}),
                              transformed(box({0.05, 0.26, 0.05}), {-0.47, 0.13, z}), "union");
        spiderBody = booleanOp(spiderBody, booleanOp(legL, legR, "union"), "union");
    }
    auto spiderRig = autoRig(spiderBody, "auto");
    check(spiderRig.archetype == "arachnid" && spiderRig.joints.size() == 35 &&
              spiderRig.integrity.valid,
          "arachnid auto_rig failed");
    GaitOptions crawlOpts;
    crawlOpts.style = "crawl";
    auto spiderCrawl = synthesizeProceduralGait(spiderRig, crawlOpts);
    check(spiderCrawl.quality.valid && spiderCrawl.quality.activeLimbChains == 8,
          "arachnid procedural crawl gait failed");

    Mesh birdBody = booleanOp(
        transformed(box({0.22, 0.55, 0.24}), {0, 0.35, 0}),
        booleanOp(transformed(box({0.18, 0.18, 0.18}), {0, 0.70, -0.04}),
                  booleanOp(transformed(box({0.85, 0.05, 0.28}), {0.50, 0.54, 0}),
                            transformed(box({0.85, 0.05, 0.28}), {-0.50, 0.54, 0}), "union"),
                  "union"),
        "union");
    {
        Mesh ll = transformed(box({0.06, 0.25, 0.06}), {0.06, 0.125, 0});
        Mesh rl = transformed(box({0.06, 0.25, 0.06}), {-0.06, 0.125, 0});
        birdBody = booleanOp(birdBody, booleanOp(ll, rl, "union"), "union");
    }
    auto wingedRig = autoRig(birdBody, "auto");
    check(wingedRig.archetype == "winged" && wingedRig.integrity.valid, "winged auto_rig failed");
    GaitOptions flapOpts;
    flapOpts.style = "flap";
    check(synthesizeProceduralGait(wingedRig, flapOpts).quality.valid, "winged flap gait failed");

    // 13. Articulated 5-Finger Hands + Contact Grasp + Facial Morphs (Rigid Visor Isolation) +
    // Secondary Cape Chain + Layered PBR Validation
    writeText(dir / "warlord_04.forge", R"(
asset warlord_04 {
    role "character"
    use_style "iron_armory"

    material tamahagane_steel {
        substrate "forged_steel"
        pattern "damascus"
        scale 18.0
        bump 0.024
        seam_wear 0.35
        cavity_patina 0.30
        roughness 0.24
        metallic 0.96
    }

    torso = transform(box([34cm, 62cm, 22cm], bevel: 9mm, material: "dark_oak"), translation: [0m, 120cm, 0m])
    face_head = transform(box([22cm, 26cm, 22cm], bevel: 9mm, material: "cloth"), translation: [0m, 166cm, 0m])
    visor = transform(box([18cm, 5cm, 4cm], bevel: 4mm, material: "forged_steel"), translation: [0m, 170cm, -11cm])
    arm_l = transform(box([70cm, 12cm, 12cm], bevel: 8mm, material: "dark_oak"), translation: [50cm, 142cm, 0m])
    arm_r = transform(box([70cm, 12cm, 12cm], bevel: 8mm, material: "dark_oak"), translation: [-50cm, 142cm, 0m])
    leg_l = ground(transform(box([16cm, 94cm, 16cm], bevel: 8mm, material: "iron"), translation: [12cm, 0m, 0m]))
    leg_r = ground(transform(box([16cm, 94cm, 16cm], bevel: 8mm, material: "iron"), translation: [-12cm, 0m, 0m]))
    body = union(torso, face_head, visor, arm_l, arm_r, leg_l, leg_r)

    rigged = auto_rig(body, archetype: "humanoid", hands: "articulated", height: 178cm)
    morphed = facial_morphs(rigged, preset: "arkit", active: "jawOpen", weight: 0.85)
    hilt = transform(box([4cm, 28cm, 4cm], bevel: 4mm, material: "tamahagane_steel"), translation: [-74cm, 142cm, 0m])
    gripped = grip(morphed, hand: "right", target: hilt, style: "power")
    striding = gait(gripped, style: "walk", duration: 1.0s, time: 0.25s)
    cape_sheet = transform(box([44cm, 78cm, 2cm], bevel: 4mm, material: "cloth"), translation: [0m, 108cm, 15cm])
    with_cape = secondary_motion(striding, part: cape_sheet, attach_bone: "Spine1", prefix: "Cape", segments: 5, wind: [0.2, 0.0, 1.2], time: 0.35s)

    require rig_integrity(rigged) <= 0
    require morph_integrity(morphed) <= 0
    require grip_quality(gripped) <= 2mm
    require motion_quality(with_cape) <= 8mm
    require pbr_valid() <= 0
    require style_compliance() <= 0

    show with_cape, hilt
}
)");
    auto warlordRes = buildRecipe((dir / "warlord_04.forge").string());
    check(warlordRes.report["spatial_pass"] == true,
          "warlord 0.4 pipeline (5-finger grip + ARKit morphs + secondary cape + Damascus PBR) "
          "failed");
    const auto& warlordRig = *warlordRes.assets.at("with_cape").rig;
    check(warlordRig.joints.size() == 21 + 30 + 5,
          "expected 56 joints (21 humanoid + 30 finger + 5 cape chain)");
    check(warlordRig.morphTargets.size() >= 14 && warlordRig.morphIntegrity.rigidLeakVertices == 0,
          "sparse facial morphs missing or leaked onto rigid steel visor");

    auto warlordBundleOut = dir / "warlord_bundle";
    auto warlordBundle =
        exportBundle((dir / "warlord_04.forge").string(), warlordBundleOut.string());
    auto warlordGlb =
        warlordBundle["primary"]["rigged_exports"]["with_cape"]["glb"].get<std::string>();
    check(!importGLB(warlordGlb).mesh.positions.empty(),
          "skinned GLB with sparse morphs + secondary cape animation failed cgltf validation");

    // 14. Jolt XPBD Soft-Body Cloth Drape + Adversarial PBR Slop Rejection
    writeText(dir / "draped_altar.forge", R"(
asset draped_altar {
    pedestal = ground(box([52cm, 62cm, 52cm], bevel: 8mm, material: "granite"))
    sheet = transform(box([105cm, 12mm, 105cm], bevel: 2mm, material: "cloth"), translation: [0m, 68cm, 0m])
    draped = drape(sheet, collider: pedestal, duration: 0.75s, damping: 0.28)

    require drape_quality(draped) <= 4mm
    show pedestal, draped
}
)");
    auto altarRes = buildRecipe((dir / "draped_altar.forge").string());
    check(altarRes.report["spatial_pass"] == true &&
              altarRes.assets.at("draped").drapeReport->maxDisplacementM > 0.04,
          "Jolt XPBD cloth drape did not settle over pedestal");

    const auto farSheet = transformed(box({1, .01, .7}), {500, .3, -500});
    auto floorDrape = drapeSoftBody(farSheet, {});
    check(inspect(floorDrape.mesh).watertight && floorDrape.report.maxColliderPenetrationM < .005,
          "draping a closed sheet opened its edges or missed its distant floor");
    DrapeOptions pinned;
    pinned.pinMode = "top_edge";
    pinned.durationSeconds = .02;
    auto embedded = drapeSoftBody(transformed(box({.12, .01, .1}), {0, 1, 0}),
                                  {transformed(box({.5, .5, .5}), {0, 1, 0})}, pinned);
    check(!embedded.report.valid && embedded.report.maxColliderPenetrationM > .15,
          "a cloth vertex pinned inside a solid reported zero collider penetration");

    writeText(dir / "bad_pbr_slop.forge", R"(
asset bad_pbr_slop {
    material broken_slop {
        substrate "stone"
        albedo [0.0, 0.0, 0.0]
        metallic 0.50
    }
    cube = ground(box([50cm, 50cm, 50cm], material: "broken_slop"))
    require pbr_valid(cube) <= 0
    show cube
}
)");
    auto badPbrRes = buildRecipe((dir / "bad_pbr_slop.forge").string());
    check(badPbrRes.report["spatial_pass"] == false,
          "pbr_valid failed to reject pure-black muddy-metallic AI material");

    // 15. Forge 0.5: Continuous Mathematical Field Displacement (Watertight Preservation) +
    // Inverse Radiometric Lighting Solver + 1/f Spatial-Frequency Detail Spectrum Gate
    Mesh baseBlock = painted(box({0.45, 0.90, 0.45}, 0.02), "bronze");
    for (const char* fieldName :
         {"reaction_diffusion", "strata_erosion", "fluted", "tsuka_wrap", "cellular_cracks"}) {
        DisplaceOptions dopts;
        dopts.field = fieldName;
        dopts.amplitudeM = 0.007;
        dopts.frequency = 8.0;
        Mesh disp = displaceByMathematicalField(baseBlock, dopts);
        auto dm = inspect(disp);
        check(dm.watertight && dm.triangles > inspect(baseBlock).triangles,
              "mathematical field displacement broke watertightness or failed adaptive refinement");
    }

    // Raw un-beveled CG box must be flagged by 1/f detail_spectrum() for zero meso-scale energy
    writeText(dir / "raw_box_slop.forge", R"(
asset raw_box_slop {
    raw_cube = ground(box([1m, 1m, 1m], material: "stone"))
    require detail_spectrum(raw_cube) <= 0
    show raw_cube
}
)");
    check(buildRecipe((dir / "raw_box_slop.forge").string()).report["spatial_pass"] == false,
          "detail_spectrum failed to reject raw un-beveled 90-degree CG box");

    // Whiteout fog / blackout sun must be flagged by lighting_quality()
    writeText(dir / "whiteout_fog.forge", R"(
asset whiteout_fog {
    atmosphere {
        density 4.2
        sun_intensity 0.01
    }
    post = ground(box([30cm, 1.5m, 30cm], bevel: 8mm, material: "aged_cedar"))
    require lighting_quality() <= 0
    show post
}
)");
    check(buildRecipe((dir / "whiteout_fog.forge").string()).report["spatial_pass"] == false,
          "lighting_quality failed to reject whiteout/blackout atmosphere");

    // Balanced displaced & beveled volumetric sanctuary must pass both lighting_quality &
    // detail_spectrum
    writeText(dir / "sanctum_05.forge", R"(
asset sanctum_05 {
    atmosphere {
        preset "shrine_incense"
        density 0.08
        anisotropy 0.78
        gi_bounces 1
        contrast 4.2
        rim_separation 0.25
    }
    base = ground(displace(box([1.2m, 24cm, 1.2m], bevel: 1cm, material: "granite"),
                           field: "cellular_cracks", amplitude: 4mm, frequency: 6.0))
    stele = transform(ground(displace(box([36cm, 1.1m, 36cm], bevel: 18mm, material: "bronze"),
                                      field: "reaction_diffusion", amplitude: 8mm, frequency: 8.0),
                             floor: 24cm),
                      translation: [0m, 0m, 0m])
    require lighting_quality() <= 0
    require detail_spectrum() <= 0
    show base, stele
}
)");
    auto sanctumRes = buildRecipe((dir / "sanctum_05.forge").string());
    check(sanctumRes.report["spatial_pass"] == true,
          "Forge 0.5 sanctum failed lighting_quality or detail_spectrum");

    // -------------------------------------------------------------------------
    // Forge 0.6: 4D Living Entity Engine (bio_entity + bio_plausibility + .fent)
    // -------------------------------------------------------------------------
    writeText(dir / "living_hero.forge", R"(
asset living_hero {
    hero = bio_entity(
        height: 1.78m,
        build: 0.58,
        pose: "strike",
        exertion: 0.65,
        gaze_target: [-0.35m, 1.55m, -2.4m],
        garment: "gi_hakama",
        hair: "windswept",
        wind: [0.45, 0.0, 0.70],
        time: 0.0s
    )
    blade_raw = box([2.8cm, 92cm, 0.8cm], bevel: 2mm, material: "forged_steel")
    blade = socket(blade_raw, name: "grip", from: "bottom", offset: [0cm, 14cm, 0cm])
    mount blade.grip -> hero.node.RightHand flush as katana

    require grounding(hero) <= 2mm
    require contact(katana.grip, hero.node.RightHand) <= 1mm
    require bio_plausibility(hero) <= 0
    require pbr_valid() <= 0
    show hero, katana
}
)");
    auto bioT0 = buildRecipe((dir / "living_hero.forge").string());
    check(bioT0.report["spatial_pass"] == true,
          "Forge 0.6 bio_entity failed spatial/bio assertions");
    const auto& hero0 = bioT0.assets.at("hero");
    check(hero0.bioReport != nullptr && hero0.bioReport->valid,
          "bio_entity missing valid BioPlausibilityReport");
    check(hero0.bioReport->bodyWatertight && hero0.bioReport->zmpBalanced &&
              hero0.bioReport->maxMuscleVolumeErrorRatio < 0.01 &&
              hero0.bioReport->peakMuscleBulgeRatio > 1.04 &&
              hero0.bioReport->gazeVergenceErrorDeg < 0.25 &&
              hero0.bioReport->garmentSkinPenetrationM == 0.0 &&
              hero0.bioReport->hairSkinPenetrationM == 0.0 &&
              hero0.bioReport->compressionWrinkleVertices > 0 &&
              hero0.bioReport->strandClumps >= 20 && hero0.bioReport->activeMuscleVolumes >= 30,
          "bio_entity anatomical/isochoric/gaze/garment/hair metrics violated");
    check(hero0.sockets.contains("node.RightHand") && hero0.sockets.contains("node.LeftEye") &&
              hero0.sockets.contains("node.RightEye") && hero0.sockets.contains("node.Head"),
          "bio_entity missing anatomical sockets");

    // Verify dynamic 4D evaluation (breathing, saccades, postural sway, wind flow) at t = 0.45s
    auto bioT1 = buildRecipe((dir / "living_hero.forge").string(), "", 0.45);
    check(bioT1.report["spatial_pass"] == true, "dynamic 4D bio_entity failed at t=0.45s");
    const auto& hero1 = bioT1.assets.at("hero");
    double thoraxShift = std::hypot(
        hero1.sockets.at("node.Thorax").position.x - hero0.sockets.at("node.Thorax").position.x,
        hero1.sockets.at("node.Thorax").position.y - hero0.sockets.at("node.Thorax").position.y);
    check(thoraxShift > 1e-4 &&
              std::abs(hero1.bioReport->breathLungPhase - hero0.bioReport->breathLungPhase) > 1e-3,
          "4D bio_entity did not evolve cardio-respiratory/postural state over time");

    // Verify .fent.json 4D genome emission on exportRecipe & exportBundle
    exportRecipe(bioT0, (dir / "bio_export").string());
    check(fs::exists(dir / "bio_export/hero.fent.json"),
          "exportRecipe did not emit hero.fent.json");
    auto fent = nlohmann::json::parse(std::ifstream(dir / "bio_export/hero.fent.json"));
    check((fent["schema"] == "forge.bio_entity/1" || fent["schema"] == "forge.bio_entity/2") &&
              fent["muscles"].size() >= 30 && fent["autonomic"].contains("gaze_vergence_error_deg"),
          "hero.fent.json genome schema incomplete");

    // -------------------------------------------------------------------------
    // Forge 0.7: Inverse Character Reconstruction, Fine Sculpting, Seamed
    // Garments, Groomed Hair, Delighting & Topology-Locked 4D Deformation
    // -------------------------------------------------------------------------
    // 1. Verify exact vertex & triangle topology lock across 4 distinct poses & timestamps!
    check(hero0.mesh.positions.size() == hero1.mesh.positions.size() &&
              hero0.mesh.triangles == hero1.mesh.triangles,
          "Forge 0.7 bio_entity failed temporal topology lock across timestamps");
    {
        BioEntitySpec sGuard, sStrike;
        sGuard.pose = "guard";
        sGuard.timeSeconds = 0.0;
        sStrike.pose = "strike";
        sStrike.timeSeconds = 0.62;
        auto gRes = synthesizeBioEntity(sGuard);
        auto kRes = synthesizeBioEntity(sStrike);
        check(gRes.asset.mesh.positions.size() == kRes.asset.mesh.positions.size() &&
                  gRes.asset.mesh.triangles == kRes.asset.mesh.triangles &&
                  gRes.report.articulatedDigits == 10 && gRes.report.seamWeltVertices > 0,
              "Forge 0.7 topology lock, 10-digit hands, or garment seam welts failed across poses");
    }

#ifdef __APPLE__
    // Helper to synthesize RGBA PNG reference fixtures (with painted skin, hair, indigo gi + baked
    // directional shadows & specular glints)
    auto writeRefPNG = [](const fs::path& pngPath, int topY, int botY, double widthMul) {
        const int W = 256, H = 256;
        std::vector<uint8_t> rgba(size_t(W * H * 4), 0);
        BioEntitySpec refSpec;
        refSpec.pose = "guard";
        refSpec.sculpt.shoulderScale = widthMul;
        refSpec.garmentFlare = widthMul;
        auto synth = synthesizeBioEntity(refSpec);
        std::vector<uint8_t> mask;
        int halfW = int(42 * widthMul);
        rasterizeMeshSilhouetteAligned(synth.asset.mesh, 0.0, 8.0, 38.0, W, H, 128 - halfW, topY,
                                       128 + halfW, botY, mask);
        for (int y = 0; y < H; y++) {
            double vNorm = double(y - topY) / std::max(1.0, double(botY - topY));
            for (int x = 0; x < W; x++) {
                size_t i = size_t(y * W + x);
                if (!mask[i]) {
                    continue;
                }
                // Simulate baked directional shadow on right side (x > 136) + specular glint!
                double shade = (x > 142) ? 0.35 : ((x < 118 && y % 17 == 0) ? 2.4 : 1.0);
                int r = 48, g = 62, b = 96; // indigo garment
                if (vNorm < 0.06) {
                    r = 24;
                    g = 20;
                    b = 18; // dark hair mass
                } else if (vNorm < 0.14 || vNorm > 0.88) {
                    r = 196;
                    g = 142;
                    b = 114; // warm epidermal skin
                }
                rgba[i * 4 + 0] = uint8_t(std::clamp(int(r * shade), 4, 255));
                rgba[i * 4 + 1] = uint8_t(std::clamp(int(g * shade), 4, 255));
                rgba[i * 4 + 2] = uint8_t(std::clamp(int(b * shade), 4, 255));
                rgba[i * 4 + 3] = 255;
            }
        }
        auto sp = CGColorSpaceCreateDeviceRGB();
        auto ctx = CGBitmapContextCreate(rgba.data(), W, H, 8, W * 4, sp,
                                         CGBitmapInfo(kCGImageAlphaPremultipliedLast) |
                                             CGBitmapInfo(kCGBitmapByteOrder32Big));
        CGColorSpaceRelease(sp);
        auto img = CGBitmapContextCreateImage(ctx);
        auto url = CFURLCreateFromFileSystemRepresentation(
            nullptr, reinterpret_cast<const UInt8*>(pngPath.c_str()), pngPath.string().size(),
            false);
        auto dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
        CGImageDestinationAddImage(dst, img, nullptr);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CFRelease(url);
        CGImageRelease(img);
        CGContextRelease(ctx);
    };

    writeRefPNG(dir / "warrior_front.png", 24, 232, 1.18);
    writeRefPNG(dir / "warrior_side.png", 25, 231, 0.95);
    writeRefPNG(dir / "bad_contradict_side.png", 90, 175, 0.60); // mismatched height!

    // 2. Test Reference Analysis, Consistent Multi-View Reconstruction, Inverse Shape Fitting,
    // Fine Anatomy Block, and Delighted Appearance Reconstruction!
    writeText(dir / "warrior_fitted.forge", R"(
asset warrior_fitted {
    concept front_ref "warrior_front.png"
    concept side_ref "warrior_side.png"

    anatomy master_sculpt {
        eyelids 0.35
        lips 0.25
        cheekbones 0.45
        nose 0.30
        jaw 0.35
        ears 0.25
        fingers 0.65
        muscle_tone 0.68
        subcutaneous_fat 0.20
        protected_regions ["eyes", "grip", "joints", "soles"]
    }

    warrior = bio_entity(
        height: 1.78m,
        build: 0.45,
        pose: "guard",
        anatomy: master_sculpt,
        fit_reference: front_ref,
        appearance_from: front_ref,
        garment: "gi_hakama",
        seam_relief: 3mm,
        obi_tension: 0.70,
        hair: "windswept",
        hair_density: 1.25,
        hair_direction: [0.20, -0.35, 0.90]
    )

    require view_consistency() <= 0.06
    require reference_fit(warrior, front_ref) <= 0.28
    require bio_plausibility(warrior) <= 0
    show warrior
}
)");
    auto fittedRes = buildRecipe((dir / "warrior_fitted.forge").string());
    check(fittedRes.report["spatial_pass"] == true,
          "Forge 0.7 warrior_fitted failed view_consistency, reference_fit or bio_plausibility");
    check(
        fittedRes.report.contains("reference_analysis") &&
            !fittedRes.report["reference_analysis"][0]["uncertainty"]["uncertain_regions"].empty(),
        "reference_analysis missing uncertain_regions tracking");
    const auto& kAsset = fittedRes.assets.at("warrior");
    auto kGenome = nlohmann::json::parse(kAsset.bioGenomeJSON);
    check(kGenome.contains("reference_fit") &&
              kGenome["reference_fit"]["fitted_iou"].get<double>() >=
                  kGenome["reference_fit"]["initial_iou"].get<double>() &&
              kGenome.contains("appearance_reconstruction") &&
              kGenome["appearance_reconstruction"]["baked_shadow_removed_fraction"].get<double>() >
                  0.05,
          "inverse shape fitting or intrinsic appearance delighting did not execute properly");

    // 3. Adversarial cross-view contradiction must be rejected by require view_consistency()!
    writeText(dir / "contradict_views.forge", R"(
asset contradict_views {
    concept front_ref "warrior_front.png"
    concept side_ref "bad_contradict_side.png"
    k = bio_entity(pose: "guard")
    require view_consistency() <= 0.06
    show k
}
)");
    check(buildRecipe((dir / "contradict_views.forge").string()).report["spatial_pass"] == false,
          "view_consistency failed to reject contradictory front/side reference silhouettes");

    // =========================================================================
    // Forge 0.8: Multi-Panel Studio Gray-Clay Sheet-to-Sculpt Reconstruction & Bio Head Grafting
    // =========================================================================
    auto writeClaySheetPNG = [](const fs::path& p, bool isMacro) {
        const int W = 1024, H = 340, PW = 256;
        std::vector<uint8_t> rgba(size_t(W * H * 4), 176);
        for (int i = 0; i < W * H; i++) {
            rgba[size_t(i * 4 + 3)] = 255;
        }
        for (int c = 0; c < 4; c++) {
            int x0 = c * PW;
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < PW; x++) {
                    size_t idx = size_t((y * W + (x0 + x)) * 4);
                    // Vertical rule dividers & outer frame
                    if (x <= 1 || x >= PW - 2 || y <= 1 || y >= H - 2) {
                        rgba[idx] = rgba[idx + 1] = rgba[idx + 2] = 92;
                        continue;
                    }
                    if (isMacro) {
                        double u = double(x) / PW - 0.5;
                        double v = double(y) / H - 0.5;
                        double shade = 148.0 + 26.0 * std::cos(v * 14.0) * std::exp(-u * u * 4.0) -
                                       32.0 * std::exp(-std::pow((v + 0.08) * 10.0, 2.0));
                        uint8_t g = uint8_t(std::clamp(shade, 65.0, 210.0));
                        rgba[idx] = rgba[idx + 1] = rgba[idx + 2] = g;
                        continue;
                    }
                    // Render synthetic 3D bust silhouette [0:Front, 1:LeftProfile, 2:3/4,
                    // 3:LowAngle]
                    double vn = (double(y) - 22.0) / 296.0;
                    if (vn < 0.0 || vn > 1.0) {
                        continue;
                    }
                    double halfW = 0.0;
                    double midShift = 0.0;
                    if (vn > 0.90) {
                        halfW = 72.0; // Cylindrical pedestal plinth
                    } else if (vn > 0.70) {
                        halfW = (c == 1) ? 48.0 : 54.0; // Neck
                        if (c == 1) {
                            midShift = 8.0;
                        }
                    } else {
                        double t = vn / 0.70;
                        double dome = std::sin(std::clamp(t * 0.92 + 0.06, 0.0, 1.0) * 3.14159);
                        halfW = ((c == 1) ? 76.0 : 68.0) * std::pow(dome, 0.55);
                        if (c == 0 && vn > 0.36 && vn < 0.58) {
                            halfW += 7.0 * std::sin((vn - 0.36) / 0.22 * 3.14159); // Ears
                        }
                        if (c == 1) {
                            // Sharp left-pointing nose/lips/chin profile on left edge!
                            double nose = 15.0 * std::exp(-std::pow((vn - 0.46) / 0.045, 2.0));
                            double lips = 6.0 * std::exp(-std::pow((vn - 0.56) / 0.025, 2.0)) -
                                          3.5 * std::exp(-std::pow((vn - 0.585) / 0.012, 2.0));
                            double chin = 7.0 * std::exp(-std::pow((vn - 0.66) / 0.030, 2.0));
                            halfW += 0.5 * (nose + lips + chin);
                            midShift = -0.5 * (nose + lips + chin);
                        } else if (c >= 2) {
                            midShift = -5.0;
                        }
                    }
                    double dx = double(x) - (0.5 * PW + midShift);
                    if (std::abs(dx) <= halfW) {
                        double nx = dx / std::max(1.0, halfW);
                        double nz = std::sqrt(std::max(0.0, 1.0 - nx * nx));
                        double lit = 96.0 + 72.0 * nz - 18.0 * vn;
                        // Eye & brow shadows on front
                        if (c == 0 && std::abs(vn - 0.39) < 0.022 && std::abs(nx) > 0.22 &&
                            std::abs(nx) < 0.62) {
                            lit -= 38.0;
                        }
                        uint8_t g = uint8_t(std::clamp(lit, 58.0, 205.0));
                        rgba[idx] = rgba[idx + 1] = rgba[idx + 2] = g;
                    }
                }
            }
        }
        auto sp = CGColorSpaceCreateDeviceRGB();
        auto ctx = CGBitmapContextCreate(rgba.data(), W, H, 8, W * 4, sp,
                                         CGBitmapInfo(kCGImageAlphaPremultipliedLast) |
                                             CGBitmapInfo(kCGBitmapByteOrder32Big));
        CGColorSpaceRelease(sp);
        auto img = CGBitmapContextCreateImage(ctx);
        auto url = CFURLCreateFromFileSystemRepresentation(
            nullptr, reinterpret_cast<const UInt8*>(p.c_str()), p.string().size(), false);
        auto dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, nullptr);
        CGImageDestinationAddImage(dst, img, nullptr);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CFRelease(url);
        CGImageRelease(img);
        CGContextRelease(ctx);
    };

    writeClaySheetPNG(dir / "clay_turnaround.png", false);
    writeClaySheetPNG(dir / "clay_details.png", true);

    writeText(dir / "sculpt_bust.forge", R"(
asset sculpt_bust {
    concept turn_sheet "clay_turnaround.png"
    concept det_sheet "clay_details.png"

    bust = reconstruct_sheet(
        turnaround: turn_sheet,
        details: det_sheet,
        height: 42cm,
        grid_resolution: 112,
        relief: 1.0
    )
    require sheet_fidelity(bust) <= 0.14
    show bust
}
)");
    auto bustRes = buildRecipe((dir / "sculpt_bust.forge").string());
    check(bustRes.report["spatial_pass"] == true,
          "Forge 0.8 reconstruct_sheet bust failed sheet_fidelity gate");
    const auto& bustAsset = bustRes.assets.at("bust");
    check(bustAsset.sheetReport != nullptr && bustAsset.sheetReport->watertight &&
              bustAsset.sheetReport->turnaroundPanelsDetected == 4 &&
              bustAsset.sheetReport->detailPanelsDetected == 4 &&
              bustAsset.sheetReport->frontSilhouetteIoU > 0.86 &&
              bustAsset.sheetReport->sideSilhouetteIoU > 0.86 &&
              bustAsset.sockets.contains("node.Crown") && bustAsset.sockets.contains("node.Eyes") &&
              bustAsset.sockets.contains("node.NoseTip") &&
              bustAsset.sockets.contains("node.LeftEar"),
          "reconstruct_sheet missing watertight manifold, 4-panel split, IoU, or facial sockets");

    // Verify seamless head-sculpt grafting onto a full 1.78m living bio_entity!
    writeText(dir / "grafted_hero.forge", R"(
asset grafted_hero {
    concept turn_sheet "clay_turnaround.png"
    concept det_sheet "clay_details.png"
    hero = bio_entity(
        height: 1.78m,
        pose: "neutral",
        head_sheet: turn_sheet,
        detail_sheet: det_sheet,
        garment: "gi_hakama"
    )
    show hero
}
)");
    auto graftRes = buildRecipe((dir / "grafted_hero.forge").string());
    check(graftRes.report["spatial_pass"] == true &&
              graftRes.assets.at("hero").mesh.triangles.size() > 60000,
          "bio_entity head_sheet grafting failed");
#endif

    fs::remove_all(dir);
    std::cout << "PASS: Forge 0.8 full contract (multi-panel gray-clay turnaround & macro sheet "
                 "reconstruction, 3D craniofacial/pinna SDF + Screened-Poisson SfS, bio_entity "
                 "head grafting, inverse fitting, delighting & topology-locked 4D deformation)\n";
    return 0;
}
