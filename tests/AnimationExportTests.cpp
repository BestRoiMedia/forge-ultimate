#include "forge/Portable.hpp"
#include "forge/AnimationExport.hpp"
#include "forge/GLB.hpp"
#include "forge/Recipe.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using namespace forge;
using J = nlohmann::json;

namespace {
void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Document {
    J json;
    std::vector<uint8_t> bin;
};

std::vector<uint8_t> bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

Document read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    uint32_t header[5]{};
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    check(header[0] == 0x46546c67 && header[1] == 2 && header[4] == 0x4e4f534a, "GLB header");
    std::string json(header[3], ' ');
    in.read(json.data(), json.size());
    uint32_t chunk[2]{};
    in.read(reinterpret_cast<char*>(chunk), sizeof(chunk));
    check(chunk[1] == 0x004e4942, "BIN header");
    Document doc{J::parse(json), std::vector<uint8_t>(chunk[0])};
    in.read(reinterpret_cast<char*>(doc.bin.data()), doc.bin.size());
    check(bool(in), "short GLB read");
    return doc;
}

void write(Document doc, const fs::path& path) {
    doc.json["buffers"][0]["byteLength"] = doc.bin.size();
    while (doc.bin.size() % 4)
        doc.bin.push_back(0);
    auto json = doc.json.dump();
    while (json.size() % 4)
        json.push_back(' ');
    uint32_t header[]{0x46546c67, 2, uint32_t(28 + json.size() + doc.bin.size()),
                      uint32_t(json.size()), 0x4e4f534a};
    uint32_t chunk[]{uint32_t(doc.bin.size()), 0x004e4942};
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(json.data(), json.size());
    out.write(reinterpret_cast<const char*>(chunk), sizeof(chunk));
    out.write(reinterpret_cast<const char*>(doc.bin.data()), doc.bin.size());
    check(bool(out), "fixture write");
}

void fixture(const fs::path& path) {
    RiggedModel rig;
    rig.mesh.positions = {{1, 0, 0}, {1.02, 0, 0}, {1, .02, 0}};
    rig.mesh.triangles = {0, 1, 2};
    rig.mesh.faceMaterials = {"cloth"};
    rig.skinJoints = {{0, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}};
    rig.skinWeights = {{1, 0, 0, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}};
    rig.joints.resize(2);
    rig.joints[0].name = "mixamorig:Hips";
    rig.joints[1].name = "mixamorig:LeftHandIndex1";
    rig.joints[1].parent = 0;
    RigAnimationFrame first{0, {}, {{0, 0, 0, 1}, {0, 0, 0, 1}}}, last = first;
    last.timeSeconds = 1;
    writeSkinnedGLB(rig, path.string(), {{"walk", 1, {first, last}}});

    auto doc = read(path);
    auto& nodes = doc.json["nodes"];
    const float half = std::sqrt(.5f);
    nodes[0]["rotation"] = {0, half, 0, half};
    nodes[0]["translation"] = {.3, .4, -.7};
    nodes[0]["scale"] = {2, 2, 2};
    // A static helper around the child's local origin, plus its compensating bind rotation.
    nodes[1]["children"] = {nodes.size()};
    nodes[2]["rotation"] = {-half, 0, 0, half};
    nodes.push_back(
        {{"name", "armature_helper"}, {"rotation", {half, 0, 0, half}}, {"children", {2}}});
    auto& existing = doc.json["animations"][0];
    existing["channels"] = J::array({existing["channels"][0]});
    existing["samplers"] = J::array({existing["samplers"][0]});
    doc.json["asset"]["extras"] = {{"artist", "keep this metadata"}};
    auto& prim = doc.json["meshes"][0]["primitives"][0];
    auto addView = [&](const uint8_t* data, size_t length) {
        while (doc.bin.size() % 4)
            doc.bin.push_back(0);
        size_t index = doc.json["bufferViews"].size();
        doc.json["bufferViews"].push_back(
            {{"buffer", 0}, {"byteOffset", doc.bin.size()}, {"byteLength", length}});
        doc.bin.insert(doc.bin.end(), data, data + length);
        return index;
    };
    const std::array<float, 6> uv{0, 0, 1, 0, 0, 1};
    size_t uvView = addView(reinterpret_cast<const uint8_t*>(uv.data()), sizeof(uv));
    prim["attributes"]["TEXCOORD_0"] = doc.json["accessors"].size();
    doc.json["accessors"].push_back(
        {{"bufferView", uvView}, {"componentType", 5126}, {"count", 3}, {"type", "VEC2"}});
    // One-pixel PNG; the test compares the whole source binary prefix including this image.
    const uint8_t png[]{137, 80, 78,  71,  13,  10,  26,  10, 0,  0,   0,   13,  73,  72,
                        68,  82, 0,   0,   0,   1,   0,   0,  0,  1,   8,   6,   0,   0,
                        0,   31, 21,  196, 137, 0,   0,   0,  13, 73,  68,  65,  84,  120,
                        156, 99, 248, 255, 238, 238, 127, 0,  9,  132, 3,   202, 188, 46,
                        207, 39, 0,   0,   0,   0,   73,  69, 78, 68,  174, 66,  96,  130};
    doc.json["images"] = {{{"bufferView", addView(png, sizeof(png))}, {"mimeType", "image/png"}}};
    doc.json["textures"] = {{{"source", 0}}};
    doc.json["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = {{"index", 0}};
    write(std::move(doc), path);
}

// The test mesh is bound rigidly to the root. Both endpoint wrist angles are
// acceptable, but the shortest arc between them folds the palm onto the forearm.
void wristRegression(const fs::path& dir) {
    RiggedModel rig;
    rig.mesh = box({.1, .1, .1});
    const std::vector<std::string> names = {"Hips", "RightForeArm", "RightHand",
                                            "RightHandMiddle1"};
    rig.skinJoints.resize(rig.mesh.positions.size(), {0, 0, 0, 0});
    rig.skinWeights.resize(rig.mesh.positions.size(), {1, 0, 0, 0});
    for (size_t i = 0; i < names.size(); ++i) {
        RigJoint joint;
        joint.name = "mixamorig:" + names[i];
        joint.parent = int(i) - 1;
        joint.localTranslation = {i ? .1 : 0., 0, 0};
        joint.inverseBindMatrix[12] = float(-.1 * double(i));
        rig.joints.push_back(joint);
    }
    const auto target = (dir / "wrist-target.glb").string();
    const auto source = (dir / "wrist-motion.glb").string();
    const auto output = (dir / "wrist-output.glb").string();
    writeSkinnedGLB(rig, target, {});
    RigAnimationFrame start{0, {}, std::vector<std::array<float, 4>>(names.size(), {0, 0, 0, 1})};
    auto end = start;
    end.timeSeconds = 1;
    RigAnimationClip relaxed{"relaxed", 1, {start, end}};
    const double half = 55. * std::acos(-1.) / 180.;
    start.localRotations[2] = {0, 0, float(-std::sin(half)), float(std::cos(half))};
    end.localRotations[2] = {0, 0, float(std::sin(half)), float(std::cos(half))};
    writeSkinnedGLB(rig, source, {relaxed, {"fold", 1, {start, end}}});
    auto audit = auditGLBMotion(source, "fold");
    const auto& peak = audit.at("wrist_bend").at("worst");
    check(!audit.at("valid") && audit.at("max_large_tears_in_one_pose") == 0 &&
              !peak.at("at_key") && peak.at("frame") == 0 && peak.at("time_s") == .5 &&
              peak.at("angle_deg") > 179.9 && peak.at("joint") == "mixamorig:RightHand",
          "missed midpoint wrist fold on a rigidly weighted surface");
    RetargetOptions options;
    options.clipName = "relaxed";
    const auto unordered = (dir / "unordered.glb").string();
    auto invalidKeys = read(source);
    const auto timeIndex = invalidKeys.json.at("animations").at(0).at("samplers").at(0).at("input").get<size_t>();
    const auto& accessor = invalidKeys.json.at("accessors").at(timeIndex);
    const auto& view = invalidKeys.json.at("bufferViews").at(accessor.at("bufferView").get<size_t>());
    const size_t offset = view.value("byteOffset", size_t(0)) + accessor.value("byteOffset", size_t(0));
    auto expectBadTime = [&](auto&& evaluate) {
        try {
            evaluate();
        } catch (const std::invalid_argument& e) {
            check(std::string(e.what()).find("sampler 0 key 1") != std::string::npos,
                  "timeline error must locate the invalid key");
            return;
        }
        throw std::runtime_error("accepted an unordered motion timeline");
    };
    for (float last : {0.5f, 0.25f}) {
        const float stamp[2]{.5f, last};
        std::memcpy(invalidKeys.bin.data() + offset, stamp, sizeof(stamp));
        write(invalidKeys, unordered);
        expectBadTime([&] { auditGLBMotion(unordered, "relaxed"); });
        expectBadTime([&] { importGLB(unordered, "relaxed", .25, false); });
        expectBadTime([&] { retargetAnimation(rig, unordered, options); });
    }
    auto good = retargetAnimation(rig, source, options);
    check(good.quality.valid && good.quality.wristBend.at("hands_measured") == 1,
          "healthy measured arm rejected");
    check(publishRetargetGLB(target, source, good, output).at("published").get<bool>(),
          "failed to publish healthy arm");
    auto saved = bytes(output);
    options.clipName = "fold";
    auto bad = retargetAnimation(rig, source, options);
    check(!bad.quality.valid && bad.quality.wristBend.at("status") == "fail",
          "solver accepted folded wrist");
    check(!publishRetargetGLB(target, source, bad, output).at("published").get<bool>() &&
              bytes(output) == saved,
          "failed wrist check replaced accepted GLB");
    // Simulate a stale solver report to exercise final-file validation independently.
    bad.quality = good.quality;
    auto rejected = publishRetargetGLB(target, source, bad, output);
    check(!rejected.at("published") &&
              rejected.at("deformation").at("wrist_bend").at("status") == "fail" &&
              bytes(output) == saved,
          "serialized wrist check replaced accepted GLB");
    options.maxWristBendDeg = 180.;
    auto stylized = retargetAnimation(rig, source, options);
    check(stylized.quality.valid &&
              publishRetargetGLB(target, source, stylized, output).at("published").get<bool>(),
          "authored wrist allowance was lost on export");
    const auto recipePath = dir / "wrist.forge";
    auto recipe = [&](const std::string& degrees) {
        std::ofstream(recipePath)
            << "asset test { actor=import(\"wrist-target.glb\")\n"
               "result=retarget(actor, source:\"wrist-motion.glb\", clip:\"fold\", max_wrist_bend:"
            << degrees << ")\n show result\n}";
        return buildRecipe(recipePath.string());
    };
    check(recipe("180deg").assets.at("result").retargeted->quality.valid,
          "custom limit was lost in Forge language");
    bool rejectedRecipe = false;
    try {
        recipe("120deg");
    } catch (const std::exception& e) {
        rejectedRecipe = std::string(e.what()).find("failed wrist check") != std::string::npos;
    }
    check(rejectedRecipe,
          "changed recipe limit reused a passing retarget or lost failure evidence");
}
void run(const fs::path& dir) {
    auto target = dir / "target.glb", donor = dir / "donor.glb", dest = dir / "review.glb";
    fixture(target);
    const auto single = importGLB(target.string());
    auto multiple = read(target);
    auto& doc = multiple.json;
    auto& nodes = doc["nodes"];
    size_t offset = nodes.size();
    for (size_t i = 0; i < offset; ++i) {
        auto spare = nodes[i];
        if (spare.contains("children"))
            for (auto& child : spare.at("children"))
                child = child.get<size_t>() + offset;
        nodes.push_back(std::move(spare));
    }
    nodes[offset]["name"] = "HiddenWardrobe";
    nodes[offset]["translation"] = {0, 100, 0};
    auto skin = doc["skins"][0];
    doc["skins"].push_back(skin);
    for (auto& joint : doc["skins"][0]["joints"])
        joint = joint.get<size_t>() + offset;
    if (skin.contains("skeleton")) doc["skins"][0]["skeleton"] = skin.at("skeleton").get<size_t>() + offset;
    for (size_t i = 0; i < offset; ++i)
        if (nodes[i].contains("skin"))
            nodes[i]["skin"] = 1;
    const size_t marker = nodes.size();
    nodes.push_back({{"name", "shared-marker"}});
    doc["scenes"] = J::array({J{{"nodes", {offset, marker}}}, J{{"nodes", {0, marker}}}});
    doc["scene"] = 1;
    write(multiple, target);
    auto selected = importGLB(target.string());
    check(selected.mesh.positions.size() == single.mesh.positions.size() &&
              !selected.sockets.contains("node.HiddenWardrobe"), "inactive geometry or socket imported");
    check(extractGLBTexturedSurface(target.string()).positions.size() == single.mesh.positions.size(),
          "inactive geometry included in texture projection");
    auto normalized = dir / "normalized.glb";
    auto originalBytes = bytes(target);
    bool rejectedOverwrite = false;
    try {
        prepareGLB(target.string(), target.string(), 2.0);
    } catch (const std::invalid_argument&) {
        rejectedOverwrite = true;
    }
    check(rejectedOverwrite && bytes(target) == originalBytes, "normalization overwrote its source");
    prepareGLB(target.string(), normalized.string(), 2.0);
    auto bounds = restBoundsGLB(normalized.string());
    check(std::abs(bounds.minimum.y) < 1e-5 && std::abs(bounds.maximum.y - 2.0) < 1e-5,
          "normalization used inactive scene bounds");
    auto scoped = read(normalized).json;
    check(scoped["scene"] == 1 && scoped["scenes"][0]["nodes"][1] == scoped["scenes"][1]["nodes"][1],
          "shared top-level node acquired two parents");
    fs::copy_file(target, donor);
    auto original = bytes(target);
    auto before = read(target);
    RetargetResult motion;
    motion.targetRig = loadRiggedGLB(target.string());
    auto root = rigMotionRoot(motion.targetRig);
    RigAnimationFrame start{0, motion.targetRig.joints[root].localTranslation, {}};
    for (auto& joint : motion.targetRig.joints)
        start.localRotations.push_back(joint.localRotation);
    auto end = start;
    end.timeSeconds = 1;
    end.rootTranslation.z += .2;
    motion.clip = {"walk", 1, {start, end}};
    auto published = publishRetargetGLB(target.string(), donor.string(), motion, dest.string());
    check(published.at("published") && published.at("deformation").at("valid"),
          "valid clip failed to publish");
    const auto& unavailable = published.at("deformation").at("wrist_bend");
    check(unavailable.at("status") == "unavailable" && unavailable.at("hands_measured") == 0,
          "missing palm marker was reported as measured");
    std::string name = published.at("clip");
    check(name != "walk", "pre-existing clip shadowed");
    auto after = read(dest);
    for (auto key :
         {"asset", "nodes", "scenes", "meshes", "skins", "materials", "images", "textures"})
        check(before.json.at(key) == after.json.at(key), "target definitions changed");
    for (auto key : {"accessors", "bufferViews", "animations"}) {
        auto& old = before.json.at(key);
        auto& saved = after.json.at(key);
        check(saved.size() > old.size() && std::equal(old.begin(), old.end(), saved.begin()),
              "original accessors, views or clips changed");
    }
    check(after.bin.size() > before.bin.size() &&
              std::equal(before.bin.begin(), before.bin.end(), after.bin.begin()),
          "original binary mesh, weights, inverse binds or texture changed");
    for (double t : {0., .5, 1.}) {
        auto expected = sampleRetargetedClip(motion, t);
        auto seen = importGLB(dest.string(), name, t, false, true);
        check(seen.reprojectSource && seen.reprojectSource->hasTexture() &&
                  seen.reprojectSource->uvs.size() == seen.mesh.positions.size() &&
                  seen.reprojectSource->indices == seen.mesh.triangles,
              "projection topology differs from the selected skinned mesh");
        for (size_t i = 0; i < expected.mesh.positions.size(); ++i) {
            auto a = expected.mesh.positions[i], b = seen.mesh.positions[i];
            const auto tex = seen.reprojectSource->positions.at(i);
            check(tex.x == b.x && tex.y == b.y && tex.z == b.z,
                  "projection source did not follow the sampled pose");
            check(std::hypot(a.x - b.x, a.y - b.y, a.z - b.z) < 1e-5,
                  "serialized pose differs from computed pose");
        }
    }

    auto previous = bytes(dest);
    // A child rotation moves just one vertex across the character. The clip's
    // kinematics are marked valid to make this a serialized mesh audit regression.
    motion.clip.frames.back().localRotations[1] = {0, 0, 1, 0};
    auto rejected = publishRetargetGLB(target.string(), donor.string(), motion, dest.string());
    check(!rejected.at("published") && !rejected.at("deformation").at("valid") &&
              rejected.at("deformation").at("max_large_tears_in_one_pose") > 0,
          "torn skinned triangle was accepted");
    check(bytes(dest) == previous, "failed audit overwrote the last published model");
    auto alias = dir / "linked.glb";
    fs::create_hard_link(donor, alias);
    for (const auto& forbidden : {target, donor, alias}) {
        bool failed = false;
        try {
            publishRetargetGLB(target.string(), donor.string(), motion, forbidden.string());
        } catch (const std::invalid_argument&) {
            failed = true;
        }
        check(failed, "input path or hard-link alias accepted as output");
    }
    check(bytes(target) == original && bytes(donor) == original, "input changed during export");
}
} // namespace

int main() {
    auto dir = fs::temp_directory_path() /
               ("forge-animation-export-test-" +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(forge::processId()));
    fs::create_directories(dir);
    try {
        run(dir);
        wristRegression(dir);
        fs::remove_all(dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << " (fixture: " << dir << ")\n";
        return 1;
    }
}
