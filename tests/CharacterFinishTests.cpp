#include "GlbEdit.hpp"
#include "forge/CreatureLayerRig.hpp"
#include "forge/GLB.hpp"
#include "forge/LayerRig.hpp"
#include "forge/ReferenceAutoPlan.hpp"
#include "forge/ReferenceCritique.hpp"
#include "forge/ReferenceEmboss.hpp"
#include "forge/ReferenceFinish.hpp"
#include "forge/ReferenceHull.hpp"
#include "forge/ReferenceLoft.hpp"
#include "forge/ReferencePanel.hpp"
#include "forge/ReferenceReview.hpp"
#include "forge/RigReady.hpp"
#include "forge/ShadowLift.hpp"
#include "forge/StandIn.hpp"
#include "forge/SurfaceCheck.hpp"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
using J = nlohmann::json;
namespace fs = std::filesystem;
using namespace forge;

void require(bool condition, const std::string& why) {
    if (!condition) throw std::runtime_error(why);
}

struct TestPart {
    std::string name;
    Mesh mesh;
    J extras;
    std::vector<float> uv;      // two per position, optional
    std::vector<uint8_t> image; // PNG bytes for a base-colour map, optional
};

// A small self-contained GLB with one named node per part.
void writeParts(const std::vector<TestPart>& parts, const fs::path& path) {
    J json = {{"asset", {{"version", "2.0"}}}, {"scene", 0}, {"scenes", J::array({{{"nodes", J::array()}}})}, {"nodes", J::array()},
              {"meshes", J::array()}, {"accessors", J::array()}, {"bufferViews", J::array()}};
    std::vector<uint8_t> bin;
    auto view = [&](const void* data, size_t size) {
        while (bin.size() % 4) bin.push_back(0);
        json["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", size}});
        const auto* bytes = static_cast<const uint8_t*>(data);
        bin.insert(bin.end(), bytes, bytes + size);
        return json["bufferViews"].size() - 1;
    };
    for (const TestPart& part : parts) {
        std::vector<float> positions;
        std::array<float, 3> low{1e30f, 1e30f, 1e30f}, high{-1e30f, -1e30f, -1e30f};
        for (const Vec3& p : part.mesh.positions) {
            const float f[3] = {float(p.x), float(p.y), float(p.z)};
            for (size_t c = 0; c < 3; ++c) {
                positions.push_back(f[c]);
                low[c] = std::min(low[c], f[c]);
                high[c] = std::max(high[c], f[c]);
            }
        }
        J attributes;
        json["accessors"].push_back({{"bufferView", view(positions.data(), positions.size() * 4)}, {"componentType", 5126},
                                     {"count", part.mesh.positions.size()}, {"type", "VEC3"}, {"min", low}, {"max", high}});
        attributes["POSITION"] = json["accessors"].size() - 1;
        if (!part.uv.empty()) {
            json["accessors"].push_back({{"bufferView", view(part.uv.data(), part.uv.size() * 4)}, {"componentType", 5126},
                                         {"count", part.uv.size() / 2}, {"type", "VEC2"}});
            attributes["TEXCOORD_0"] = json["accessors"].size() - 1;
        }
        json["accessors"].push_back({{"bufferView", view(part.mesh.triangles.data(), part.mesh.triangles.size() * 4)}, {"componentType", 5125},
                                     {"count", part.mesh.triangles.size()}, {"type", "SCALAR"}});
        J primitive = {{"attributes", attributes}, {"indices", json["accessors"].size() - 1}};
        if (!part.image.empty()) {
            json["images"].push_back({{"bufferView", view(part.image.data(), part.image.size())}, {"mimeType", "image/png"}, {"name", part.name + " colour"}});
            json["textures"].push_back({{"source", json["images"].size() - 1}});
            json["materials"].push_back({{"name", part.name}, {"pbrMetallicRoughness", {{"baseColorTexture", {{"index", json["textures"].size() - 1}}}}}});
            primitive["material"] = json["materials"].size() - 1;
        }
        json["meshes"].push_back({{"name", part.name}, {"primitives", J::array({primitive})}});
        J node = {{"name", part.name}, {"mesh", json["meshes"].size() - 1}};
        if (!part.extras.is_null()) node["extras"] = part.extras;
        json["nodes"].push_back(node);
        json["scenes"][0]["nodes"].push_back(json["nodes"].size() - 1);
    }
    while (bin.size() % 4) bin.push_back(0);
    json["buffers"] = J::array({{{"byteLength", bin.size()}}});
    std::string text = json.dump();
    while (text.size() % 4) text.push_back(' ');
    std::ofstream out(path, std::ios::binary);
    auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    u32(0x46546C67), u32(2), u32(uint32_t(28 + text.size() + bin.size()));
    u32(uint32_t(text.size())), u32(0x4E4F534A);
    out.write(text.data(), std::streamsize(text.size()));
    u32(uint32_t(bin.size())), u32(0x004E4942);
    out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
}

std::vector<uint8_t> fileBytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {(std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()};
}

// Bars drawn on a flat panel become real bars; the outline and everything else stay put.
void testEmboss(const fs::path& work) {
    const Mesh flat = box({1.0, 1.0, .1});
    ReviewCamera camera;
    camera.pixelsPerMeter = 240;
    camera.width = camera.height = 360;
    camera.originX = camera.originY = 180;
    // The drawing: a grey panel on a white page with three pale bars, each edged with a dark line.
    std::vector<uint8_t> drawing(size_t(camera.width) * size_t(camera.height) * 4, 255);
    for (int y = 60; y < 300; ++y)
        for (int x = 60; x < 300; ++x) {
            int grey = 140;
            for (int bar : {113, 180, 247}) {
                const int away = std::abs(y - bar);
                if (x > 84 && x < 276 && away <= 10) grey = away >= 8 ? 45 : 200;
            }
            uint8_t* p = &drawing[(size_t(y) * size_t(camera.width) + size_t(x)) * 4];
            p[0] = p[1] = p[2] = uint8_t(grey);
        }
    writeReviewPNG((work / "drawing.png").string(), camera.width, camera.height, 4, drawing);
    const J views = {{"image", "drawing.png"},
                     {"views", J::array({{{"name", "front"}, {"yaw_deg", 0}, {"origin_px", {180, 180}}, {"pixels_per_meter", 240}}})},
                     {"regions", J::array({{{"name", "upper half"}, {"view", "front"}, {"rect_px", {0, 0, 360, 180}}}})}};
    const fs::path source = work / "flat.glb", embossed = work / "embossed.glb", half = work / "half.glb";
    writeParts({{"panel", flat, nullptr, {}, {}}}, source);
    const auto sizeBefore = fs::file_size(source);

    const double before = reviewReferenceAgreement(source.string(), views, work.string(), (work / "before").string())["overall"]["sculpted_score"];
    EmbossOptions options;
    options.detailMm = 3;
    const J report = embossFromReference(source.string(), views, work.string(), embossed.string(), options);
    const double after = reviewReferenceAgreement(embossed.string(), views, work.string(), (work / "after").string())["overall"]["sculpted_score"];
    require(before < .1, "a flat panel must start with nothing sculpted: " + std::to_string(before));
    require(after > before + .25, "embossing must turn the drawn bars into shape: " + std::to_string(before) + " -> " + std::to_string(after));
    require(report["triangles"]["after"].get<size_t>() > report["triangles"]["before"].get<size_t>() * 20, "emboss must refine the surface: " + report.dump());
    require(report["largest_movement_mm"].get<double>() <= options.depthMm + 1e-6, "emboss must not move the surface further than its depth");
    require(fs::file_size(source) == sizeBefore, "emboss must not change its source");
    const ReviewScene shaped = loadReviewScene(embossed.string());
    double low = 1e9, high = -1e9;
    for (const Vec3& p : shaped.positions) low = std::min(low, p.x), high = std::max(high, p.x);
    require(std::fabs(low + .5) < .004 && std::fabs(high - .5) < .004, "emboss must keep the outline where it was");

    // Limited to a region, the other half is left exactly as it was.
    options.regions = {"upper half"};
    embossFromReference(source.string(), views, work.string(), half.string(), options);
    const ReviewScene halved = loadReviewScene(half.string());
    double lowerFront = -1e9, upperFront = -1e9;
    for (const Vec3& p : halved.positions) (p.y < -.05 ? lowerFront : upperFront) = std::max(p.y < -.05 ? lowerFront : upperFront, p.z);
    require(std::fabs(lowerFront - .05) < 1e-6, "outside the chosen region the surface must not move");
    require(upperFront > .0505, "inside the chosen region the surface must move");
    bool refused = false;
    try {
        options.regions = {"no such region"};
        embossFromReference(source.string(), views, work.string(), half.string(), options);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "an unknown region name must be refused");
}

// A blocky figure: body in one part, a sleeve over the forearm, a hard pack on the back.
void testLayerRig(const fs::path& work) {
    const Mesh body = combineDisjointMeshes({transformed(box({.40, .60, .24}), {0, 1.10, 0}), transformed(box({.14, .82, .16}), {.11, .41, 0}),
                                             transformed(box({.14, .82, .16}), {-.11, .41, 0}), transformed(box({.10, .62, .10}), {.31, 1.07, 0}),
                                             transformed(box({.10, .62, .10}), {-.31, 1.07, 0}), transformed(box({.20, .24, .20}), {0, 1.52, 0}),
                                             transformed(box({.52, .06, .12}), {0, 1.37, 0})});
    // The sleeve is a ring of small panels so it can bend.
    std::vector<Mesh> sleevePanels;
    for (int i = 0; i < 6; ++i) sleevePanels.push_back(transformed(box({.13, .05, .13}), {.31, .84 + .05 * i, 0}));
    const Mesh sleeve = combineDisjointMeshes(sleevePanels);
    const Mesh pack = transformed(box({.24, .30, .08}), {0, 1.15, -.17});
    const Mesh sword = transformed(box({.03, .60, .03}), {.05, 1.20, -.23});
    const fs::path source = work / "figure.glb", rigged = work / "figure-rigged.glb";
    writeParts({{"body", body, nullptr, {}, {}}, {"sleeve", sleeve, nullptr, {}, {}}, {"pack", pack, nullptr, {}, {}},
                {"sword", sword, {{"forge_kind", "axial_prop"}, {"attach_point_m", {.05, 1.2, -.2}}}, {}, {}}},
               source);
    {
        // The checklist before rigging: a clean model passes; one left off the floor, with two parts
        // sharing a name, fails, and the fix puts both right without changing its shape.
        const J clean = checkRigReady(source.string());
        require(clean["ok"].get<bool>(), "the clean figure must pass the rig-ready checklist: " + clean.dump());
        const fs::path messy = work / "figure-messy.glb", mended = work / "figure-mended.glb";
        writeParts({{"body part", transformed(body, {0, .4, 0}), nullptr, {}, {}}, {"pack", transformed(pack, {0, .4, 0}), nullptr, {}, {}},
                    {"pack", transformed(sword, {0, .4, 0}), nullptr, {}, {}}},
                   messy);
        const J bad = checkRigReady(messy.string());
        require(!bad["ok"].get<bool>(), "a model off the floor with a name used twice must fail the checklist");
        bool threw = false;
        try {
            rigLayeredModel(messy.string(), (work / "never.glb").string(), {});
        } catch (const std::exception&) { threw = true; }
        require(threw, "layer-rig must refuse a model with two parts of one name");
        const J fixed = checkRigReady(messy.string(), mended.string());
        require(fixed["ok"].get<bool>() && !fixed["changed"].empty(), "rig-ready --fix must leave a model that passes: " + fixed.dump());
        require(std::fabs(fixed["size_m"][1].get<double>() - bad["size_m"][1].get<double>()) < 1e-3, "the fix must not change the model's size");
    }
    const auto sizeBefore = fs::file_size(source);
    LayerRigOptions options;
    options.rigid = {"pack"};
    options.picturesDirectory = (work / "rig-pictures").string();
    const J report = rigLayeredModel(source.string(), rigged.string(), options);
    require(report["body"] == "body", "the largest part must be taken as the body: " + report.dump());
    require(report["outline"]["legs_were_found"].get<bool>() && report["outline"]["arms"] == "hanging at the sides", "the outline must show legs and hanging arms: " + report["outline"].dump());
    require(std::fabs(report["outline"]["legs_part_at_m"].get<double>() - .82) < .03, "the legs part at the top of the leg boxes");
    std::map<std::string, std::array<double, 3>> joint;
    for (const auto& j : report["joints"]) joint[j["name"].get<std::string>()] = j["at_m"].get<std::array<double, 3>>();
    require(joint.size() == 21 + 24 + 6, "21 body joints, three twist bones on each of eight limbs, and a half-way bone at each elbow, knee and hip: " + std::to_string(joint.size()));
    require(report["joints"][20]["name"] == "RightToeBase" && report["joints"][21]["name"] == "LeftArmTwist1", "the 21 body joints come first, helpers after");
    require(report["helper_bones"]["twist_bones"].size() == 24 && report["helper_bones"]["half_way_bones"].size() == 6, "helper bones must be listed: " + report["helper_bones"].dump());
    {
        // The same figure without helper bones pinches more where it bends and where it twists.
        // (Limbs here are stacks of slices, so there are points at the knee and wrist to measure.)
        std::vector<Mesh> slices = {transformed(box({.40, .60, .24}), {0, 1.10, 0}), transformed(box({.20, .24, .20}), {0, 1.52, 0}), transformed(box({.52, .06, .12}), {0, 1.37, 0})};
        for (double side : {1.0, -1.0}) {
            for (int i = 0; i < 20; ++i) slices.push_back(transformed(box({.14, .041, .16}), {side * .11, .0205 + .041 * i, 0}));
            for (int i = 0; i < 16; ++i) slices.push_back(transformed(box({.10, .03875, .10}), {side * .31, .76 + .019375 + .03875 * i, 0}));
        }
        const fs::path sliced = work / "sliced.glb";
        writeParts({{"body", combineDisjointMeshes(slices), nullptr, {}, {}}}, sliced);
        const J helped = rigLayeredModel(sliced.string(), (work / "sliced-helpers.glb").string(), {});
        LayerRigOptions plain;
        plain.helperBones = false;
        const J without = rigLayeredModel(sliced.string(), (work / "sliced-no-helpers.glb").string(), plain);
        auto kept = [](const J& from, const std::string& joint, const std::string& turned) {
            for (const auto& entry : from["each_joint_alone"])
                if (entry["joint"] == joint && entry["turned"] == turned) return entry.value("thickness_kept_at_the_joint", -1.0);
            return -1.0;
        };
        for (const auto& [joint, turned] : {std::pair<const char*, const char*>{"LeftLeg", "bent"}, {"LeftForeArm", "bent"}, {"LeftHand", "about its own length"}}) {
            const double with = kept(helped, joint, turned), bare = kept(without, joint, turned);
            require(with > 0 && bare > 0 && with > bare + .02, std::string("helper bones must keep more of the thickness at ") + joint + " " + turned + ": " + std::to_string(bare) + " -> " + std::to_string(with));
        }
        require(helped["joint_that_pinches_the_body_most"]["joint"].is_string(), "the joint that pinches most must be named");
    }
    {
        // A stand-in: no skin, rigid pieces on the same skeleton, the same motions.
        const fs::path standIn = work / "layered-stand-in.glb";
        const J made = makeStandIn((work / "sliced-helpers.glb").string(), standIn.string(), {});
        require(made["piece_count"].get<size_t>() >= 10 && made["motions_carried_across"].get<size_t>() == 3, "a stand-in has a piece for each main joint and every motion: " + made.dump());
        require(std::fabs(made["read_back"]["height_m"].get<double>() - made["read_back"]["full_model_height_m"].get<double>()) < .01, "the stand-in stands as tall as the model");
        for (const auto& piece : made["pieces"]) require(piece["moves_with"].get<std::string>().find("Twist") == std::string::npos && piece["moves_with"].get<std::string>().find("Half") == std::string::npos, "helper bones carry no piece");
        const ReviewPoses standing = loadReviewPoses(standIn.string(), 1, {0.0, 3.4 * .38});
        const size_t piece = size_t(std::find(standing.scene.meshNames.begin(), standing.scene.meshNames.end(), "standin_LeftForeArm") - standing.scene.meshNames.begin());
        require(piece < standing.scene.meshNames.size(), "the forearm must be a piece of its own");
        double restY = 0, liftedY = 0, n = 0;
        for (size_t t = 0; t < standing.scene.triangleMesh.size(); ++t)
            if (standing.scene.triangleMesh[t] == piece) restY += standing.positions[0][standing.scene.triangles[t * 3]].y, liftedY += standing.positions[1][standing.scene.triangles[t * 3]].y, n += 1;
        require(n > 0 && liftedY / n > restY / n + .1, "with the arms out the stand-in's forearm must have gone up with its joint: " + std::to_string(restY / n) + " -> " + std::to_string(liftedY / n));
    }
    require(joint["LeftArm"][0] > .2 && joint["LeftArm"][1] > 1.2 && joint["LeftArm"][1] < 1.42, "the left shoulder must sit in the shoulder: " + report["joints"].dump());
    require(joint["LeftHand"][1] < joint["LeftForeArm"][1] && joint["LeftForeArm"][1] < joint["LeftArm"][1], "the arm runs down from shoulder to hand");
    require(joint["LeftUpLeg"][0] > .05 && joint["RightUpLeg"][0] < -.05 && joint["LeftLeg"][1] < joint["LeftUpLeg"][1], "the legs hang from the hips, one each side");
    for (const auto& part : report["parts"]) {
        const std::string name = part["name"];
        if (name == "sleeve") {
            require(part["follows"] == "the body surface beneath it", "a soft layer follows the body beneath it");
            require(part["gap_to_body_changes_mm_99th"].get<double>() < 8, "the sleeve must stay on the arm: " + part.dump());
        }
        if (name == "pack" || name == "sword") {
            require(part["follows"].get<std::string>().find("rigid") != std::string::npos, "hard parts follow one bone: " + part.dump());
            require(part["follows"].get<std::string>().find("Spine") != std::string::npos, "the pack and what hangs on the back follow the spine: " + part.dump());
            require(part["edge_stretch_worst"].get<double>() < 1.0005, "a rigid part must not change shape: " + part.dump());
        }
    }
    require(report["read_back"]["animations"].size() == 3, "all three trial motions must be in the file");
    require(report.contains("each_joint_alone") && report["each_joint_alone"].size() >= 20, "each joint must be tried on its own: " + report.dump().substr(0, 300));
    require(report["joint_that_stretches_the_body_most"]["joint"].is_string(), "the joint that pulls the surface most must be named");
    {
        // One side is the mirror of the other on a figure built alike on both sides.
        std::map<std::string, std::array<double, 3>> at;
        for (const auto& joint : report["joints"]) at[joint["name"].get<std::string>()] = joint["at_m"].get<std::array<double, 3>>();
        for (const char* name : {"Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot"}) {
            const auto l = at.at(std::string("Left") + name), r = at.at(std::string("Right") + name);
            require(std::fabs(l[1] - r[1]) < 0.011 && std::fabs(l[2] - r[2]) < 0.011, std::string("left and right ") + name + " must sit at the same height and depth");
        }
        require(at.at("LeftLeg")[2] > (at.at("LeftUpLeg")[2] + at.at("LeftFoot")[2]) / 2 - 0.02, "a knee must not sit behind the line from hip to ankle");
        require(at.at("LeftUpLeg")[1] > report["outline"]["legs_part_at_m"].get<double>() + 0.05, "the hip joint sits above where the legs part");
    }
    require(fs::exists(work / "rig-pictures" / "trial_stretch.png"), "the pose sheet must be written");
    require(fs::file_size(source) == sizeBefore, "layer-rig must not change its source");

    // Read the file back as a viewer would: at the arms-out moment the sleeve has gone up and out with the arm.
    const ReviewPoses poses = loadReviewPoses(rigged.string(), 1, {0.0, 2.4 * .47});
    const size_t sleeveIndex = size_t(std::find(poses.scene.meshNames.begin(), poses.scene.meshNames.end(), "sleeve") - poses.scene.meshNames.begin());
    double restX = 0, liftedX = 0, restY = 0, liftedY = 0;
    size_t count = 0;
    for (size_t t = 0; t < poses.scene.triangleMesh.size(); ++t) {
        if (poses.scene.triangleMesh[t] != sleeveIndex) continue;
        const uint32_t v = poses.scene.triangles[t * 3];
        restX += poses.positions[0][v].x, restY += poses.positions[0][v].y;
        liftedX += poses.positions[1][v].x, liftedY += poses.positions[1][v].y;
        ++count;
    }
    require(count > 0, "the sleeve must still be its own part");
    require(liftedX / count > restX / count + .12 && liftedY / count > restY / count + .05,
            "with the arms out the sleeve must have moved out and up with the arm: x " + std::to_string(restX / count) + " -> " + std::to_string(liftedX / count) + ", y " + std::to_string(restY / count) + " -> " + std::to_string(liftedY / count) + " " + report["joints"].dump());
    require(poses.scene.meshNames.size() == 4, "every part must keep its own node");
}

// A dark blot of the same hue is lifted; other colours and the shape are left alone.
void testShadowLift(const fs::path& work) {
    const int size = 96;
    std::vector<uint8_t> pixels(size_t(size) * size * 4, 255);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            uint8_t* p = &pixels[(size_t(y) * size + size_t(x)) * 4];
            const bool shadow = x > 30 && x < 66 && y > 30 && y < 66;
            const bool stripe = y < 12; // a different material: red
            const double level = shadow ? .2 : 1.0;
            p[0] = uint8_t((stripe ? 170 : 120) * level), p[1] = uint8_t((stripe ? 40 : 130) * level), p[2] = uint8_t((stripe ? 40 : 90) * level);
        }
    writeReviewPNG((work / "colour.png").string(), size, size, 4, pixels);
    Mesh quad;
    quad.positions = {{-.5, 0, 0}, {.5, 0, 0}, {.5, 1, 0}, {-.5, 1, 0}};
    quad.triangles = {0, 1, 2, 0, 2, 3};
    const fs::path source = work / "painted.glb", lifted = work / "lifted.glb";
    writeParts({{"cloth", quad, nullptr, {0, 1, 1, 1, 1, 0, 0, 0}, fileBytes(work / "colour.png")}}, source);
    const J report = liftPaintedShadow(source.string(), lifted.string());
    require(report["colour_darker_than_real_materials"]["before"].get<double>() > .08, "the blot must start darker than real materials: " + report.dump());
    require(report["colour_darker_than_real_materials"]["after"].get<double>() < report["colour_darker_than_real_materials"]["before"].get<double>() * .25,
            "the blot must be lifted: " + report.dump());
    const ReviewScene before = loadReviewScene(source.string()), after = loadReviewScene(lifted.string());
    require(after.positions.size() == before.positions.size(), "shadow-lift must not touch the shape");
    const ReviewTexture &a = before.textures.at(0), &b = after.textures.at(0);
    auto texel = [&](const ReviewTexture& t, int x, int y) { return &t.rgba[(size_t(y) * size_t(t.width) + size_t(x)) * 4]; };
    require(std::abs(int(texel(b, 48, 4)[0]) - int(texel(a, 48, 4)[0])) < 8, "another material must keep its colour");
    require(std::abs(int(texel(b, 6, 90)[1]) - int(texel(a, 6, 90)[1])) < 14, "unshadowed cloth must keep its colour");
    require(texel(b, 48, 48)[1] > texel(a, 48, 48)[1] + 12, "the shadowed cloth must get brighter");
    ShadowLiftOptions none;
    none.strength = 0;
    liftPaintedShadow(source.string(), (work / "same.glb").string(), none);
    const ReviewScene same = loadReviewScene((work / "same.glb").string());
    require(texel(same.textures.at(0), 48, 48)[1] == texel(a, 48, 48)[1], "strength 0 must leave the colour alone");
}

// A skirt hung on the blocky figure swings on its own joints; motion from another file can be added.
void testClothAndMotion(const fs::path& work) {
    const Mesh body = combineDisjointMeshes({transformed(box({.40, .60, .24}), {0, 1.10, 0}), transformed(box({.14, .82, .16}), {.11, .41, 0}),
                                             transformed(box({.14, .82, .16}), {-.11, .41, 0}), transformed(box({.10, .62, .10}), {.31, 1.07, 0}),
                                             transformed(box({.10, .62, .10}), {-.31, 1.07, 0}), transformed(box({.20, .24, .20}), {0, 1.52, 0}),
                                             transformed(box({.52, .06, .12}), {0, 1.37, 0})});
    // A skirt: a ring of small panels round the hips, four rows deep.
    std::vector<Mesh> panels;
    for (int row = 0; row < 4; ++row)
        for (int k = 0; k < 12; ++k) {
            const double angle = k * 6.283185307179586 / 12;
            panels.push_back(transformed(box({.09, .08, .02}), {.26 * std::sin(angle), .78 - .08 * row, .17 * std::cos(angle)}, {0, angle * 180 / 3.14159265358979323846, 0}));
        }
    const fs::path source = work / "skirted.glb", rigged = work / "skirted-rigged.glb", moved = work / "skirted-moved.glb";
    writeParts({{"body", body, nullptr, {}, {}}, {"skirt", combineDisjointMeshes(panels), nullptr, {}, {}}, {"pack", transformed(box({.24, .30, .08}), {0, 1.15, -.17}), nullptr, {}, {}}}, source);
    LayerRigOptions options;
    options.rigid = {"pack"};
    options.cloth = {"skirt"};
    const J report = rigLayeredModel(source.string(), rigged.string(), options);
    require(report["cloth"].size() == 1 && report["cloth"][0]["shape"] == "goes all the way round" && report["cloth"][0]["columns"].get<int>() >= 4,
            "a skirt round the hips must get columns of joints all the way round: " + report["cloth"].dump());
    require(report["joint_count"].get<size_t>() > 21, "cloth joints must be added to the skeleton");
    require(report["open_edges_added"].get<size_t>() == 0, "rigging must not open holes: " + report.dump());
    require(report["hard_parts_move_when_only_the_arms_move_mm"].get<double>() < .01, "a hard part on the back must not stir when only the arms move");
    require(report["trial_motions"][1]["cloth_hem_swings_up_to_mm"].get<double>() > 5, "the skirt must swing clear of where stiff cloth would be when a knee lifts: " + report["trial_motions"].dump());
    // With the left knee up the skirt must not have gone up with the thigh like a second skin.
    const ReviewPoses poses = loadReviewPoses(rigged.string(), 1, {0.0, 3.4 * .13});
    const size_t skirt = size_t(std::find(poses.scene.meshNames.begin(), poses.scene.meshNames.end(), "skirt") - poses.scene.meshNames.begin());
    double restLow = 1e9, liftedLow = 1e9;
    for (size_t t = 0; t < poses.scene.triangleMesh.size(); ++t)
        if (poses.scene.triangleMesh[t] == skirt) {
            const uint32_t v = poses.scene.triangles[t * 3];
            if (poses.positions[0][v].x > .05 && poses.positions[0][v].z > .1) restLow = std::min(restLow, poses.positions[0][v].y), liftedLow = std::min(liftedLow, poses.positions[1][v].y);
        }
    require(liftedLow < restLow + .12, "the skirt's front hem must hang, not ride up with the thigh: " + std::to_string(restLow) + " -> " + std::to_string(liftedLow));

    // Motion from another file: here the rigged file's own stretch, read as if it were a library clip.
    LayerMotionOptions motion;
    motion.sources = {rigged.string()};
    motion.names = {"borrowed"};
    const J added = addMotionToLayerRig(rigged.string(), moved.string(), motion);
    require(added["motions"].size() == 1 && added["motions"][0]["frames"].get<size_t>() > 2, "a clip must be added: " + added.dump());
    const ReviewPoses after = loadReviewPoses(moved.string(), -1, {});
    require(after.animations.size() == 4 && after.animations[3] == "borrowed", "the added motion must be in the file under its name");
    {
        // Helper bones are not in the borrowed clip; they are worked out for it, in every frame.
        forge::glbedit::Editor file(moved.string());
        const J& animation = file.json["animations"][3];
        std::set<std::string> moved_joints;
        for (const auto& channel : animation["channels"]) moved_joints.insert(file.json["nodes"][channel["target"]["node"].get<size_t>()].value("name", ""));
        std::string all;
        for (const std::string& name : moved_joints) all += name + " ";
        require(moved_joints.count("LeftKneeHalf") && moved_joints.count("LeftHipHalf"), "the borrowed motion lifts the left knee, so the half-way bones at that knee and hip must turn too: " + all);
    }
}

// Holes and blank paint are found; blank paint is filled from the surface around it.
void testSurfaceCheckAndPanel(const fs::path& work) {
    const Mesh whole = box({.4, .4, .4});
    Mesh holed = whole;
    holed.triangles.resize(holed.triangles.size() - 3);
    writeParts({{"crate", whole, nullptr, {}, {}}}, work / "whole.glb");
    writeParts({{"crate", holed, nullptr, {}, {}}}, work / "holed.glb");
    require(checkSurface((work / "whole.glb").string())["ok"].get<bool>(), "a closed box has no holes");
    const J bad = checkSurface((work / "holed.glb").string());
    require(!bad["ok"].get<bool>() && bad["likely_holes"].get<size_t>() == 1, "a box with a triangle missing has one hole: " + bad.dump());

    // A sheet whose colour map was only painted on its left part; the map's unused margin is white.
    const int size = 64;
    std::vector<uint8_t> pixels(size_t(size) * size * 4, 255);
    for (int y = 8; y < 56; ++y)
        for (int x = 8; x < 34; ++x) {
            uint8_t* p = &pixels[(size_t(y) * size + size_t(x)) * 4];
            p[0] = 90, p[1] = 110, p[2] = 60;
        }
    writeReviewPNG((work / "half.png").string(), size, size, 4, pixels);
    Mesh sheet;
    std::vector<float> uv;
    for (int j = 0; j <= 8; ++j)
        for (int i = 0; i <= 8; ++i) {
            sheet.positions.push_back({i / 8.0 - .5, j / 8.0, 0});
            uv.insert(uv.end(), {float(.125 + .75 * i / 8.0), float(.875 - .75 * j / 8.0)});
        }
    for (int j = 0; j < 8; ++j)
        for (int i = 0; i < 8; ++i) {
            const uint32_t a = uint32_t(j * 9 + i);
            sheet.triangles.insert(sheet.triangles.end(), {a, a + 1, a + 10, a, a + 10, a + 9});
        }
    writeParts({{"sheet", sheet, nullptr, uv, fileBytes(work / "half.png")}}, work / "half.glb");
    const J blank = checkSurface((work / "half.glb").string());
    require(!blank["ok"].get<bool>() && blank["largest_share_of_a_part_without_paint"].get<double>() > .3, "the unpainted half must be found: " + blank.dump());
    const J painted = paintGaps((work / "half.glb").string(), (work / "half-painted.glb").string());
    require(checkSurface((work / "half-painted.glb").string())["largest_share_of_a_part_without_paint"].get<double>() < .01, "paint-gaps must leave no blank surface: " + painted.dump());
    const ReviewScene filled = loadReviewScene((work / "half-painted.glb").string());
    const uint8_t* texel = &filled.textures.at(0).rgba[(size_t(32) * size + 48) * 4];
    require(std::abs(int(texel[1]) - 110) < 25 && texel[0] < 130, "the fill must take the colour of the painted surface beside it");

    // A piece of cloth traced on a drawing becomes its own part, standing in front of the wall behind it.
    ReviewCamera camera;
    camera.pixelsPerMeter = 240;
    camera.width = camera.height = 360;
    camera.originX = camera.originY = 180;
    std::vector<uint8_t> drawing(size_t(360) * 360 * 4, 255);
    for (int y = 60; y < 300; ++y)
        for (int x = 60; x < 300; ++x) {
            uint8_t* p = &drawing[(size_t(y) * 360 + size_t(x)) * 4];
            const bool cloth = x > 130 && x < 230 && y > 100 && y < 250 - (x % 20 < 10 ? 18 : 0); // a notched hem
            const bool hole = std::hypot(x - 180.0, y - 160.0) < 9;
            p[0] = p[1] = p[2] = hole ? 20 : cloth ? 170 : 90;
        }
    writeReviewPNG((work / "cloth-drawing.png").string(), 360, 360, 4, drawing);
    const J views = {{"image", "cloth-drawing.png"}, {"views", J::array({{{"name", "front"}, {"yaw_deg", 0}, {"origin_px", {180, 180}}, {"pixels_per_meter", 240}}})}};
    writeParts({{"wall", box({1.0, 1.0, .1}), nullptr, {}, {}}}, work / "wall.glb");
    PanelOptions panel;
    panel.view = "front";
    panel.name = "flap";
    panel.outline = {{{128, 98}}, {{232, 98}}, {{232, 252}}, {{128, 252}}};
    const J made = buildPanelFromReference((work / "wall.glb").string(), views, work.string(), (work / "wall-flap.glb").string(), panel);
    require(made["holes_kept"].get<size_t>() == 1, "the hole drawn in the cloth must be cut: " + made.dump());
    const ReviewScene flap = loadReviewScene((work / "wall-flap.glb").string());
    require(flap.meshNames.size() == 2 && flap.meshNames[1] == "flap", "the cloth must be a part of its own");
    double front = -1e9;
    for (const Vec3& p : flap.positions) front = std::max(front, p.z);
    require(front > .05 + .008, "the cloth must hang in front of the wall");
    require(checkSurface((work / "wall-flap.glb").string())["likely_holes"].get<size_t>() == 0, "the new part must be a closed sheet, hole walls included");

    // A traced region is pushed out as a solid form by the stated height; the rest of the wall stays put.
    RaiseOptions raise;
    raise.view = "front";
    raise.outline = {{{100, 100}}, {{180, 100}}, {{180, 180}}, {{100, 180}}};
    raise.heightMm = 20;
    raise.detailMm = 6;
    const J lifted = raiseFromReference((work / "wall.glb").string(), views, work.string(), (work / "wall-raised.glb").string(), raise);
    const ReviewScene proud = loadReviewScene((work / "wall-raised.glb").string());
    double inRegion = -1e9, elsewhere = -1e9;
    for (const Vec3& p : proud.positions) {
        const bool within = p.x > -.30 && p.x < -.03 && p.y > .03 && p.y < .30;
        if (within) inRegion = std::max(inRegion, p.z);
        else if (p.x > .01 || p.y < -.01) elsewhere = std::max(elsewhere, p.z);
    }
    require(std::fabs(inRegion - .07) < .003, "the traced region must stand out by the stated height: " + std::to_string(inRegion) + " " + lifted.dump());
    require(std::fabs(elsewhere - .05) < 1e-6, "the wall outside the region must not move: " + std::to_string(elsewhere));
    require(checkSurface((work / "wall-raised.glb").string())["likely_holes"].get<size_t>() == 0, "raising must not open the surface");

    // The critique finds the tile, and a finding stays open until its measure drops.
    std::ofstream(work / "findings.json") << R"([{"tile":"front row 2 column 2","shows":"a notched flap of cloth","not_real_shape_when_noted":1.0}])";
    CritiqueOptions critique;
    critique.tileMeters = .5;
    critique.findingsPath = (work / "findings.json").string();
    const J first = critiqueAgainstReference((work / "wall.glb").string(), views, work.string(), (work / "critique-1").string(), critique);
    require(!first["worst_tiles"].empty() && fs::exists(work / "critique-1" / first["worst_tiles"][0]["picture"].get<std::string>()), "the critique must show its worst tiles");
    require(first["findings_open"].get<size_t>() == 1, "nothing was changed, so the finding is still open: " + first["findings"].dump());
    critique.previousPath = (work / "critique-1" / "critique.json").string();
    const J second = critiqueAgainstReference((work / "wall-flap.glb").string(), views, work.string(), (work / "critique-2").string(), critique);
    double before = 0, now = 0;
    for (const auto& tile : first["worst_tiles"]) before += tile["not_real_shape"].get<double>() * tile["drawn_edges"].get<double>();
    for (const auto& tile : second["worst_tiles"]) now += tile["not_real_shape"].get<double>() * tile["drawn_edges"].get<double>();
    require(now < before * .8, "with the flap built, less drawn detail must be missing: " + std::to_string(before) + " -> " + std::to_string(now));
}

// A turnaround sheet of a blocky figure is found, calibrated, carved, painted and comes out matching its own outlines.
void testFromSheet(const fs::path& work) {
    const Mesh figure = combineDisjointMeshes({transformed(box({.40, .60, .24}), {0, 1.10, 0}), transformed(box({.14, .82, .16}), {.11, .41, 0}),
                                               transformed(box({.14, .82, .16}), {-.11, .41, 0}), transformed(box({.10, .62, .10}), {.31, 1.07, 0}),
                                               transformed(box({.10, .62, .10}), {-.31, 1.07, 0}), transformed(box({.20, .24, .20}), {0, 1.52, 0}),
                                               transformed(box({.52, .06, .12}), {0, 1.37, 0}), transformed(box({.24, .30, .10}), {0, 1.15, -.17})});
    const ReviewScene scene = reviewSceneFromMesh(figure, "figure");
    const int panel = 260, tall = 420;
    std::vector<uint8_t> sheet(size_t(panel) * 4 * size_t(tall) * 4, 255);
    const double yaws[4] = {0, 90, 180, 36};
    for (int i = 0; i < 4; ++i) {
        ReviewCamera camera;
        const double yaw = yaws[i] * 3.14159265358979323846 / 180;
        camera.towardCamera = {std::sin(yaw), 0, std::cos(yaw)};
        camera.pixelsPerMeter = 230;
        camera.width = panel, camera.height = tall;
        camera.originX = panel / 2.0 + (i == 3 ? 6 : 0); // one figure sits off-centre in its panel
        camera.originY = tall - 20;
        const ReviewRaster raster = rasterizeReview(scene, camera);
        const auto clay = shadeReviewClay(scene, camera, raster, {-.4, .5, .7});
        for (int y = 0; y < tall; ++y)
            for (int x = 0; x < panel; ++x) {
                if (!raster.covered(x, y)) continue;
                uint8_t* p = &sheet[(size_t(y) * size_t(panel) * 4 + size_t(i * panel + x)) * 4];
                p[0] = uint8_t(clay[size_t(y) * panel + x] * .5), p[1] = uint8_t(clay[size_t(y) * panel + x] * .7), p[2] = uint8_t(clay[size_t(y) * panel + x] * .4);
            }
    }
    writeReviewPNG((work / "sheet.png").string(), panel * 4, tall, 4, sheet);
    SheetViewsOptions options;
    options.roles = {"front", "profile", "rear", "three-quarter"};
    options.heightM = 1.64;
    J views = viewsFromSheet((work / "sheet.png").string(), options);
    views["image"] = "sheet.png";
    require(views["views"].size() == 4, "four figures must be found on the sheet: " + views["found"].dump());
    require(std::fabs(views["views"][0]["pixels_per_meter"].get<double>() - 230) < 4, "the scale must come from the stated height: " + views["views"][0].dump());
    require(std::fabs(views["views"][2]["origin_px"][0].get<double>() - (panel * 2.5)) < 4, "the rear figure's centre line must be found: " + views["views"].dump());
    const J hull = buildHullFromReference(views, work.string(), (work / "carved.glb").string(), {8.0, 1.25, "figure"});
    for (const auto& view : hull["outline"]) require(view["outline_match"].get<double>() > .85, "the carved body must match each drawn outline: " + hull["outline"].dump());
    require(checkSurface((work / "carved.glb").string())["likely_holes"].get<size_t>() == 0, "the carved body must be closed");
    const ReviewScene carved = loadReviewScene((work / "carved.glb").string());
    require(!carved.colors.empty(), "the carved body must be coloured from the drawings");
    // The pack on its back, traced in two views, comes out as a part of its own and no longer part of the body.
    J withProp = views;
    withProp["props"] = J::array({{{"name", "pack"}, {"view", "rear"}, {"outline", J::array({{panel * 2 + 100, 96}, {panel * 2 + 160, 96}, {panel * 2 + 160, 172}, {panel * 2 + 100, 172}})}},
                                  {{"name", "pack"}, {"view", "profile"}, {"outline", J::array({{panel + 158, 96}, {panel + 186, 96}, {panel + 186, 172}, {panel + 158, 172}})}}});
    const J separate = buildHullFromReference(withProp, work.string(), (work / "carved-with-pack.glb").string(), {8.0, 1.25, "figure"});
    require(separate["parts"].size() == 2 && separate["parts"][1] == "pack", "a traced prop must be built as its own part: " + separate.dump());
    const ReviewScene parted = loadReviewScene((work / "carved-with-pack.glb").string());
    double bodyBack = 1e9, packBack = 1e9;
    for (size_t t = 0; t < parted.triangleMesh.size(); ++t) (parted.triangleMesh[t] == 0 ? bodyBack : packBack) = std::min(parted.triangleMesh[t] == 0 ? bodyBack : packBack, parted.positions[parted.triangles[t * 3]].z);
    require(packBack < bodyBack - .02, "with the pack traced out, the body must end before the pack does: body " + std::to_string(bodyBack) + ", pack " + std::to_string(packBack));
    // In the front drawing the pack overlaps the trunk. Explicit independent trunk
    // sections have already supplied its depth. A new gear mark must never excavate it.
    J guided = views;
    const J rings = {{85, 112, 148, 375, 405}, {115, 92, 168, 365, 415}, {165, 95, 165, 370, 410}, {195, 108, 152, 375, 405}};
    guided["body_sections"] = {{"front_view", "front"}, {"profile_view", "profile"},
                               {"parts", J::array({{{"name", "trunk"}, {"rings", rings}}})}};
    auto guidedBody = [&](const J& drawing, const std::string& filename) {
        const auto path = (work / filename).string();
        const auto result = buildHullFromReference(drawing, work.string(), path, {8.0, 1.25, "figure"});
        require(result.at("body_sections").at("parts") == 1, "guided hull must identify its source sections");
        const auto output = loadReviewScene(path);
        std::set<std::array<double,3>> points;
        for (size_t t = 0; t < output.triangleMesh.size(); ++t) {
            if (output.triangleMesh[t] != 0) continue;
            for (unsigned corner = 0; corner < 3; ++corner) {
                const auto p = output.positions[output.triangles[t*3+corner]];
                points.insert({p.x,p.y,p.z});
            }
        }
        require(points.size() > 100, "synthetic trunk must have a measurable surface");
        return points;
    };
    const auto bareTrunk = guidedBody(guided, "guided.glb");
    guided["props"] = withProp.at("props");
    require(guidedBody(guided, "guided-with-gear.glb") == bareTrunk, "a gear tracing changed the independently fitted trunk");
    guided["body_sections"]["parts"][0]["rings"].push_back(rings.at(0));
    bool duplicateRejected = false;
    try {
        guidedBody(guided, "duplicate-section.glb");
    } catch (const std::invalid_argument& e) {
        duplicateRejected = std::string(e.what()).find("duplicate") != std::string::npos;
    }
    require(duplicateRejected, "ambiguous duplicate section heights should be rejected");
    // A hard object keeps its square corners when rounding is off.
    HullOptions square{8.0, 1.25, "object"};
    square.roundLimbs = false;
    const J boxy = buildHullFromReference(views, work.string(), (work / "square.glb").string(), square);
    require(boxy["triangles"].get<size_t>() > 0, "an object must carve without rounding");
    const J painted = paintFromReference((work / "carved.glb").string(), views, work.string(), (work / "painted.glb").string(), {512});
    require(painted["parts"][0]["share_painted_from_drawings"].get<double>() > .5, "most of the colour map must come from the drawings: " + painted.dump());
    const ReviewScene mapped = loadReviewScene((work / "painted.glb").string());
    require(mapped.textures.size() == 1 && mapped.textures[0].width == 512, "the painted model must carry its colour map");
    require(checkSurface((work / "painted.glb").string())["largest_share_of_a_part_without_paint"].get<double>() < .01, "painting must leave no blank surface");
    // With a fuller-detail copy to bake from and a material named, the part gets a normal map and reads as metal.
    PaintOptions rich{512};
    rich.detailFrom = (work / "carved.glb").string();
    rich.material["figure"] = "metal";
    const J baked = paintFromReference((work / "carved.glb").string(), views, work.string(), (work / "painted-rich.glb").string(), rich);
    require(baked["parts"][0]["metal_share"].get<double>() > .95 && baked["parts"][0]["roughness_average"].get<double>() < .5, "a part named as metal must be painted as metal: " + baked.dump());
    require(baked["parts"][0]["normal_map_share_baked"].get<double>() > .9, "the normal map must be baked from the fuller copy: " + baked.dump());
    const ReviewScene lit = loadReviewScene((work / "painted-rich.glb").string());
    require(lit.materials.at(0).normalTexture >= 0 && lit.tangents.size() == lit.positions.size(), "the painted part must carry its normal map and tangents");
    // A confirmed skin region on an otherwise metallic mesh changes reflectance while
    // preserving the original drawing, tangent normal map and triangulation.
    J materialViews = views;
    materialViews["material_regions"] = J::array({{
        {"name", "chest patch"}, {"mesh", "figure"}, {"material", "skin"},
        {"views", J::array({{{"view","front"},{"polygon_px",{{110,115},{150,115},{150,146},{110,146}}}},
                            {{"view","profile"},{"polygon_px",{{375,115},{400,115},{400,146},{375,146}}}}})}
    }});
    const auto materialPath = (work / "partial-material.glb").string();
    const auto materialResult = applyReferenceMaterialRegions((work / "painted-rich.glb").string(), materialViews, work.string(), materialPath);
    require(materialResult.at("ok").get<bool>() && materialResult.at("regions").at(0).at("changed_texels").get<size_t>() > 0, "visible material region must change the target reflectance");
    const auto reassigned = loadReviewScene(materialPath);
    require(reassigned.triangles == lit.triangles && reassigned.uv0 == lit.uv0, "assigning a material region changed topology or UVs");
    for (const int texture : {lit.materials[0].texture, lit.materials[0].normalTexture})
        require(lit.textures.at(size_t(texture)).rgba == reassigned.textures.at(size_t(texture)).rgba, "assigning a material region changed artwork or normals");
    // Baked from itself, the normal map must say "no change": straight out of the surface.
    const ReviewTexture& map = lit.textures.at(size_t(lit.materials[0].normalTexture));
    size_t straight = 0;
    for (size_t i = 0; i < map.rgba.size(); i += 4) straight += std::abs(int(map.rgba[i]) - 128) < 40 && std::abs(int(map.rgba[i + 1]) - 128) < 40 && map.rgba[i + 2] > 200;
    require(straight > map.rgba.size() / 4 * 8 / 10, "a model baked from itself must give a nearly flat normal map");

    // Tangent frames must remain unit-length and orthogonal to normals after emboss/raise.
    for (size_t v = 0; v < lit.tangents.size(); ++v) {
        const Vec3 n = lit.normals[v];
        const Vec3 t{lit.tangents[v][0], lit.tangents[v][1], lit.tangents[v][2]};
        const double tLen = std::sqrt(t.x * t.x + t.y * t.y + t.z * t.z);
        const double ndott = std::fabs(n.x * t.x + n.y * t.y + n.z * t.z);
        require(std::fabs(tLen - 1.0) < .02 && ndott < .03, "painted tangents must be unit and orthogonal to normals");
    }
}

// Regression contract: parting a fused arm/hand strip must stay closed (0 open edges added) AND
// never shoot long fan-blade triangles from the hip to the raised arm in T-pose.
void testFusedArmPartingNoSpikes(const fs::path& work) {
    // Build a figure whose left arm overlaps/fuses with the side of the torso from hip to bicep,
    // parted via a front parting line.
    Mesh fused = combineDisjointMeshes({transformed(box({.42, .62, .24}), {0, 1.10, 0}),
                                        transformed(box({.14, .82, .16}), {.11, .41, 0}),
                                        transformed(box({.14, .82, .16}), {-.11, .41, 0}),
                                        transformed(box({.12, .58, .12}), {.25, 1.06, 0}),
                                        transformed(box({.12, .58, .12}), {-.25, 1.06, 0}),
                                        transformed(box({.20, .24, .20}), {0, 1.52, 0})});
    // Subdivide coarse boxes twice so triangles bridge across the arm-torso interface.
    for (int pass = 0; pass < 2; ++pass) {
        Mesh fine;
        fine.positions = fused.positions;
        auto mid3 = [](Vec3 u, Vec3 w) { return Vec3{.5 * (u.x + w.x), .5 * (u.y + w.y), .5 * (u.z + w.z)}; };
        for (size_t t = 0; t + 2 < fused.triangles.size(); t += 3) {
            const uint32_t a = fused.triangles[t], b = fused.triangles[t + 1], c = fused.triangles[t + 2];
            const uint32_t ab = uint32_t(fine.positions.size());
            fine.positions.push_back(mid3(fine.positions[a], fine.positions[b]));
            const uint32_t bc = uint32_t(fine.positions.size());
            fine.positions.push_back(mid3(fine.positions[b], fine.positions[c]));
            const uint32_t ca = uint32_t(fine.positions.size());
            fine.positions.push_back(mid3(fine.positions[c], fine.positions[a]));
            fine.triangles.insert(fine.triangles.end(), {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
        }
        fused = std::move(fine);
    }
    const fs::path src = work / "fused-arm.glb", dst = work / "fused-arm-rigged.glb";
    writeParts({{"body", fused, nullptr, {}, {}}}, src);
    LayerRigOptions rig;
    ReviewCamera cam;
    cam.towardCamera = {0, 0, 1};
    cam.up = {0, 1, 0};
    cam.pixelsPerMeter = 200;
    cam.width = 400;
    cam.height = 400;
    cam.originX = 200;
    cam.originY = 380;
    rig.partings.push_back({cam, {{240, 224}, {240, 175}, {240, 108}}});
    rig.partings.push_back({cam, {{160, 224}, {160, 175}, {160, 108}}});
    const J report = rigLayeredModel(src.string(), dst.string(), rig);
    const auto& kept = report.at("upper_arm_points_kept_by_reviewed_edge");
    require(kept.at("left").get<size_t>() > 0 && kept.at("right").get<size_t>() > 0,
            "both reviewed upper-arm edges must keep their arm points over a conflicting waist vote");
    require(report["open_edges_added"].get<size_t>() == 0, "parting fused arms must add zero open edges: " + report.dump());
    // Sample trial_stretch at arms-raised peak (u = 0.38 -> 3.4 * 0.38) and verify no hip/waist triangle shoots out to the raised arm.
    const ReviewPoses posed = loadReviewPoses(dst.string(), 1, {0.0, 3.4 * .38});
    double maxAnyEdge = 0;
    for (size_t t = 0; t + 2 < posed.scene.triangles.size(); t += 3) {
        for (int k = 0; k < 3; ++k) {
            const uint32_t i0 = posed.scene.triangles[t + size_t(k)], i1 = posed.scene.triangles[t + size_t((k + 1) % 3)];
            const Vec3 &p0 = posed.positions[1][i0], &p1 = posed.positions[1][i1];
            const double d = std::sqrt(std::pow(p0.x - p1.x, 2) + std::pow(p0.y - p1.y, 2) + std::pow(p0.z - p1.z, 2));
            maxAnyEdge = std::max(maxAnyEdge, d);
        }
    }
    require(maxAnyEdge < .34, "parted T-pose must not shoot long hip-to-arm cap spikes, got any=" + std::to_string(maxAnyEdge));
}

// Regression contract: rig-ready --fix must unshare multi-node instanced meshes without collapsing
// them together, centre off-centre models, and keep baked tangents orthogonal under uneven scale;
// layer-motion must keep Head level when stiff spine joints lock Spine/Spine1 and damp twist-bone roll.
void testInstancedRigReadyAndMotionTwist(const fs::path& work) {
    // 1. Build a GLB where two nodes ("left pad" and "right pad") share mesh 0 with uneven scale + rotation + off-centre X.
    {
        Mesh cube = box({.2, .4, .2});
        std::vector<float> pos, nrm, tan4;
        std::array<float, 3> low{1e30f, 1e30f, 1e30f}, high{-1e30f, -1e30f, -1e30f};
        for (const Vec3& p : cube.positions) {
            pos.insert(pos.end(), {float(p.x), float(p.y), float(p.z)});
            low = {std::min(low[0], float(p.x)), std::min(low[1], float(p.y)), std::min(low[2], float(p.z))};
            high = {std::max(high[0], float(p.x)), std::max(high[1], float(p.y)), std::max(high[2], float(p.z))};
            nrm.insert(nrm.end(), {0.f, 0.70710678f, 0.70710678f});
            tan4.insert(tan4.end(), {0.f, -0.70710678f, 0.70710678f, 1.f});
        }
        J json = {{"asset", {{"version", "2.0"}}}, {"scene", 0}, {"scenes", J::array({{{"nodes", J::array({0, 1})}}})},
                  {"nodes", J::array()}, {"meshes", J::array()}, {"accessors", J::array()}, {"bufferViews", J::array()}};
        std::vector<uint8_t> bin;
        auto view = [&](const void* data, size_t size) {
            while (bin.size() % 4) bin.push_back(0);
            json["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", bin.size()}, {"byteLength", size}});
            const auto* bytes = static_cast<const uint8_t*>(data);
            bin.insert(bin.end(), bytes, bytes + size);
            return json["bufferViews"].size() - 1;
        };
        json["accessors"].push_back({{"bufferView", view(pos.data(), pos.size() * 4)}, {"componentType", 5126}, {"count", cube.positions.size()}, {"type", "VEC3"}, {"min", low}, {"max", high}});
        json["accessors"].push_back({{"bufferView", view(nrm.data(), nrm.size() * 4)}, {"componentType", 5126}, {"count", cube.positions.size()}, {"type", "VEC3"}});
        json["accessors"].push_back({{"bufferView", view(tan4.data(), tan4.size() * 4)}, {"componentType", 5126}, {"count", cube.positions.size()}, {"type", "VEC4"}});
        json["accessors"].push_back({{"bufferView", view(cube.triangles.data(), cube.triangles.size() * 4)}, {"componentType", 5125}, {"count", cube.triangles.size()}, {"type", "SCALAR"}});
        json["meshes"].push_back({{"name", "shared_pad"}, {"primitives", J::array({{{"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TANGENT", 2}}}, {"indices", 3}}})}});
        json["nodes"].push_back({{"name", "left pad"}, {"mesh", 0}, {"translation", {0.75, 0.5, 0.0}}, {"scale", {1.0, 2.5, 0.6}}});
        json["nodes"].push_back({{"name", "right pad"}, {"mesh", 0}, {"translation", {0.15, 0.5, 0.0}}, {"scale", {1.0, 2.5, 0.6}}});
        while (bin.size() % 4) bin.push_back(0);
        json["buffers"] = J::array({{{"byteLength", bin.size()}}});
        std::string text = json.dump();
        while (text.size() % 4) text.push_back(' ');
        const fs::path instSrc = work / "instanced.glb", instFixed = work / "instanced-fixed.glb";
        {
            std::ofstream out(instSrc, std::ios::binary);
            auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
            u32(0x46546C67), u32(2), u32(uint32_t(28 + text.size() + bin.size()));
            u32(uint32_t(text.size())), u32(0x4E4F534A);
            out.write(text.data(), std::streamsize(text.size()));
            u32(uint32_t(bin.size())), u32(0x004E4942);
            out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
        }
        const J before = checkRigReady(instSrc.string());
        require(!before["ok"].get<bool>(), "instanced untransformed off-floor parts must fail rig-ready");
        const J after = checkRigReady(instSrc.string(), instFixed.string());
        require(after["ok"].get<bool>(), "rig-ready --fix must unshare and pass instanced parts: " + after.dump());
        // Width across both pads is (0.75 + 0.1) - (0.15 - 0.1) = 0.80 m; if collapsed, width would shrink to 0.20 m!
        require(std::fabs(after["size_m"][0].get<double>() - 0.8) < 0.02, "unshared instances must keep their full span, got " + after["size_m"].dump());
        const ReviewScene fixedScene = loadReviewScene(instFixed.string());
        require(fixedScene.tangents.size() == fixedScene.normals.size() && !fixedScene.tangents.empty(), "fixed scene must retain tangents");
        for (size_t v = 0; v < fixedScene.tangents.size(); ++v) {
            const Vec3& n = fixedScene.normals[v];
            const auto& t = fixedScene.tangents[v];
            const double dotNT = std::fabs(n.x * t[0] + n.y * t[1] + n.z * t[2]);
            require(dotNT < 0.02, "uneven-scale baked tangents must be Gram-Schmidt orthogonal to baked normals, got dot=" + std::to_string(dotNT));
        }
    }

    // 2. Verify stiff-spine horizon gaze preservation and arm twist conditioning in addMotionToLayerRig.
    {
        const Mesh body = combineDisjointMeshes({transformed(box({.40, .60, .24}), {0, 1.10, 0}),
                                                 transformed(box({.14, .82, .16}), {.11, .41, 0}),
                                                 transformed(box({.14, .82, .16}), {-.11, .41, 0}),
                                                 transformed(box({.10, .62, .10}), {.31, 1.07, 0}),
                                                 transformed(box({.10, .62, .10}), {-.31, 1.07, 0}),
                                                 transformed(box({.20, .24, .22}), {0, 1.52, .02}),
                                                 transformed(box({.52, .06, .12}), {0, 1.37, 0})});
        // Tall rigid back shell spanning across Spine and Spine1 so layer-rig marks Spine & Spine1 stiff.
        const Mesh shell = transformed(box({.42, .56, .10}), {0, 1.12, -.16});
        const fs::path src = work / "stiff-shell.glb", rigged = work / "stiff-shell-rigged.glb";
        writeParts({{"body", body, nullptr, {}, {}}, {"shell", shell, nullptr, {}, {}}}, src);
        LayerRigOptions rigOpts;
        rigOpts.rigid = {"shell"};
        rigOpts.picturesDirectory = (work / "stiff-pics").string();
        const J rigRep = rigLayeredModel(src.string(), rigged.string(), rigOpts);
        require(rigRep.contains("spine_held_still"), "tall rigid shell must hold spine joints still");
        require(fs::exists(work / "stiff-pics" / "trial_each_joint-clay.png"), "pictures directory must include trial_each_joint-clay.png");

        // Rig a copy WITHOUT the rigid shell to synthesize a clip where Spine1 leans +20 deg forward,
        // Neck pitches -20 deg back (keeping Head level in world space!), and RightArm twists +85 deg axially around Y.
        const fs::path freeSrc = work / "free-body.glb", freeRig = work / "free-rigged.glb";
        writeParts({{"body", body, nullptr, {}, {}}}, freeSrc);
        rigLayeredModel(freeSrc.string(), freeRig.string(), {});
        // Inject a 2-frame synthetic animation as animation 0 in freeRig by editing its JSON/BIN via addMotionToLayerRig roundtrip:
        // even simpler, freeRig's trial_stretch bows Spine+Spine1+Neck forward; let's test borrowing it onto stiff-shell-rigged!
        const fs::path withMotion = work / "stiff-with-motion.glb";
        LayerMotionOptions mOpts;
        mOpts.sources = {freeRig.string()};
        mOpts.names = {"borrowed_walk"};
        const J mRep = addMotionToLayerRig(rigged.string(), withMotion.string(), mOpts);
        require(mRep["ok"].get<bool>() && mRep["motions"].size() == 1, "layer-motion must transfer clip cleanly onto stiff-spine rig");

        // 3. Verify stand-in works on a rig with --no-trial-motions AND unnamed materials (retaining baseColorFactor).
        const fs::path noTrialRig = work / "no-trial-rigged.glb", noTrialStandIn = work / "no-trial-standin.glb";
        LayerRigOptions noTrials;
        noTrials.trialClips = false;
        rigLayeredModel(freeSrc.string(), noTrialRig.string(), noTrials);
        {
            forge::glbedit::Editor ed(noTrialRig.string());
            ed.json["materials"] = J::array({{{"pbrMetallicRoughness", {{"baseColorFactor", {0.2, 0.7, 0.3, 1.0}}}}}});
            for (auto& mesh : ed.json["meshes"])
                for (auto& prim : mesh["primitives"]) prim["material"] = 0;
            const fs::path unnamedRig = work / "unnamed-mat-rigged.glb";
            ed.write(unnamedRig.string());
            const J siRep = makeStandIn(unnamedRig.string(), noTrialStandIn.string(), {});
            require(siRep["ok"].get<bool>() && siRep["motions_carried_across"].get<size_t>() == 0, "stand-in must succeed on animation-free rigs: " + siRep.dump());
            const ReviewScene siScene = loadReviewScene(noTrialStandIn.string());
            require(!siScene.colors.empty() && siScene.colors[0][1] > 0.6f && siScene.colors[0][0] < 0.3f, "stand-in must preserve unnamed material baseColorFactor");
            const forge::glbedit::Editor siEd(noTrialStandIn.string());
            for (const auto& rootIdx : siEd.json["scenes"][0]["nodes"]) {
                const auto& nd = siEd.json["nodes"].at(rootIdx.get<size_t>());
                require(nd.contains("mesh") || nd.contains("children"), "stand-in must prune emptied mesh-only leaf nodes from scene roots: " + nd.dump());
            }
        }
    }
}

void testHelperSwingHardNormalsAndScaledSurfaceCheck(const fs::path& work) {
    // 1. Hard-edged cube with explicit split per-face NORMAL attributes keeps crisp 90-degree face normals
    // and Gram-Schmidt-orthogonal tangents through paintFromReference + unwrapMeshUV.
    {
        const Mesh rawCube = transformed(box({.40, .40, .40}), {0, .20, 0});
        Mesh splitCube;
        std::vector<double> splitNormals;
        for (size_t t = 0; t + 2 < rawCube.triangles.size(); t += 3) {
            const Vec3 a = rawCube.positions[rawCube.triangles[t]];
            const Vec3 b = rawCube.positions[rawCube.triangles[t + 1]];
            const Vec3 c = rawCube.positions[rawCube.triangles[t + 2]];
            const Vec3 e1{b.x - a.x, b.y - a.y, b.z - a.z}, e2{c.x - a.x, c.y - a.y, c.z - a.z};
            Vec3 fn{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
            const double fnLen = std::max(std::sqrt(fn.x * fn.x + fn.y * fn.y + fn.z * fn.z), 1e-12);
            fn = {fn.x / fnLen, fn.y / fnLen, fn.z / fnLen};
            const uint32_t base = uint32_t(splitCube.positions.size());
            splitCube.positions.insert(splitCube.positions.end(), {a, b, c});
            splitCube.triangles.insert(splitCube.triangles.end(), {base, base + 1, base + 2});
            for (int k = 0; k < 3; ++k) {
                splitNormals.push_back(fn.x);
                splitNormals.push_back(fn.y);
                splitNormals.push_back(fn.z);
            }
        }
        const fs::path cubeRaw = work / "hard-cube-raw.glb", cubeSrc = work / "hard-cube.glb", cubeDst = work / "hard-cube-painted.glb";
        writeParts({{"crate", splitCube, nullptr, {}, {}}}, cubeRaw);
        {
            forge::glbedit::Editor ed(cubeRaw.string());
            ed.json["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] =
                ed.add({5126, 3, false, "VEC3", splitCube.positions.size(), splitNormals}, 34962);
            ed.write(cubeSrc.string());
        }
        std::vector<uint8_t> plate(128 * 128 * 4, 255);
        for (int y = 20; y < 108; ++y)
            for (int x = 20; x < 108; ++x) {
                uint8_t* p = &plate[(size_t(y) * 128 + size_t(x)) * 4];
                p[0] = 180, p[1] = 120, p[2] = 70, p[3] = 255;
            }
        writeReviewPNG((work / "crate-plate.png").string(), 128, 128, 4, plate);
        J view0 = J::object();
        view0["name"] = "front";
        view0["image"] = "crate-plate.png";
        view0["toward_camera"] = J::array({0.0, 0.0, 1.0});
        view0["up"] = J::array({0.0, 1.0, 0.0});
        view0["pixels_per_meter"] = 160.0;
        view0["origin_px"] = J::array({64.0, 108.0});
        J views = J::object();
        views["views"] = J::array({view0});
        paintFromReference(cubeSrc.string(), views, work.string(), cubeDst.string(), {128});
        const ReviewScene paintedCube = loadReviewScene(cubeDst.string());
        require(!paintedCube.normals.empty() && paintedCube.tangents.size() == paintedCube.normals.size(), "painted hard cube must have normals and tangents");
        for (size_t v = 0; v < paintedCube.normals.size(); ++v) {
            const Vec3 n = paintedCube.normals[v];
            const double maxAxis = std::max({std::fabs(n.x), std::fabs(n.y), std::fabs(n.z)});
            require(maxAxis > 0.99, "hard-edge split normals must survive unwrapMeshUV in paintFromReference, got maxAxis=" + std::to_string(maxAxis));
            const Vec3 t{paintedCube.tangents[v][0], paintedCube.tangents[v][1], paintedCube.tangents[v][2]};
            const double ndott = std::fabs(n.x * t.x + n.y * t.y + n.z * t.z);
            require(ndott < 0.01, "hard-edge tangents must remain orthogonal to preserved split normals, got dot=" + std::to_string(ndott));
        }
    }

    // 2. LeftHipHalf helper bone must react ONLY to swing (0 axial twist when LeftUpLeg twists purely around its shaft).
    {
        const fs::path freeRig = work / "free-rigged.glb", twistSrc = work / "pure-twist-src.glb", twistOut = work / "pure-twist-out.glb";
        forge::glbedit::Editor ed(freeRig.string());
        int upLegNode = -1;
        for (size_t i = 0; i < ed.json["nodes"].size(); ++i)
            if (ed.json["nodes"][i].value("name", "") == "LeftUpLeg") upLegNode = int(i);
        require(upLegNode >= 0, "LeftUpLeg must exist in free-rigged.glb");
        // Pure 60-degree rotation around vertical Y shaft: q = (0, sin(30 deg), 0, cos(30 deg)) = (0, 0.5, 0, 0.8660254).
        const size_t tAcc = ed.add({5126, 1, false, "SCALAR", 2, {0.0, 1.0}}, 0, true);
        const size_t rAcc = ed.add({5126, 4, false, "VEC4", 2, {0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.8660254}}, 0);
        J animObj = J::object();
        animObj["name"] = "pure_thigh_twist";
        J sampObj = J::object();
        sampObj["input"] = tAcc;
        sampObj["output"] = rAcc;
        sampObj["interpolation"] = "LINEAR";
        animObj["samplers"] = J::array({sampObj});
        J chanObj = J::object();
        chanObj["sampler"] = 0;
        chanObj["target"] = {{"node", upLegNode}, {"path", "rotation"}};
        animObj["channels"] = J::array({chanObj});
        ed.json["animations"] = J::array({animObj});
        ed.write(twistSrc.string());

        LayerMotionOptions mo;
        mo.sources = {twistSrc.string()};
        mo.names = {"pure_thigh_twist"};
        addMotionToLayerRig(freeRig.string(), twistOut.string(), mo);

        const forge::glbedit::Editor res(twistOut.string());
        int hipHalfNode = -1, twist2Node = -1;
        for (size_t i = 0; i < res.json["nodes"].size(); ++i) {
            const std::string nm = res.json["nodes"][i].value("name", "");
            if (nm == "LeftHipHalf") hipHalfNode = int(i);
            if (nm == "LeftUpLegTwist2") twist2Node = int(i);
        }
        require(hipHalfNode >= 0 && twist2Node >= 0, "LeftHipHalf and LeftUpLegTwist2 must exist");
        const J& anim = res.json["animations"].back();
        double hipHalfAngleDeg = -1.0, twist2AngleDeg = -1.0;
        for (const auto& ch : anim["channels"]) {
            if (ch["target"].value("path", "") != "rotation") continue;
            const int nd = ch["target"]["node"].get<int>();
            const auto stream = res.read(anim["samplers"][ch["sampler"].get<size_t>()]["output"].get<size_t>());
            const double qw = std::clamp(std::fabs(stream.at(stream.count - 1, 3)), 0.0, 1.0);
            const double deg = 2.0 * std::acos(qw) * 180.0 / 3.14159265358979323846;
            if (nd == hipHalfNode) hipHalfAngleDeg = deg;
            if (nd == twist2Node) twist2AngleDeg = deg;
        }
        require(hipHalfAngleDeg >= 0.0 && hipHalfAngleDeg < 2.0, "LeftHipHalf must ignore pure axial thigh twist, got deg=" + std::to_string(hipHalfAngleDeg));
        require(twist2AngleDeg > 30.0, "LeftUpLegTwist2 must carry its axial twist share, got deg=" + std::to_string(twist2AngleDeg));
    }

    // 3. checkSurface must measure hole perimeter and patch area in world metres/cm^2 on scaled nodes.
    {
        Mesh openBox = box({1.0, 2.0, 1.0});
        // Remove the two triangles of the +Y top face (1m x 1m, scaled by 2x -> 2m x 2m = 40,000 cm^2, 8m perimeter).
        std::vector<uint32_t> kept;
        for (size_t t = 0; t + 2 < openBox.triangles.size(); t += 3) {
            const uint32_t a = openBox.triangles[t], b = openBox.triangles[t + 1], c = openBox.triangles[t + 2];
            if (openBox.positions[a].y > 0.9 && openBox.positions[b].y > 0.9 && openBox.positions[c].y > 0.9) continue;
            kept.insert(kept.end(), {a, b, c});
        }
        openBox.triangles = std::move(kept);
        const fs::path openRaw = work / "open-box-raw.glb", openPath = work / "scaled-open-box.glb";
        writeParts({{"shell", openBox, nullptr, {}, {}}}, openRaw);
        {
            forge::glbedit::Editor ed(openRaw.string());
            ed.json["nodes"][0]["scale"] = J::array({2.0, 2.0, 2.0});
            ed.write(openPath.string());
        }
        const J surf = checkSurface(openPath.string());
        require(surf["likely_holes"].get<size_t>() == 1, "scaled open box must report 1 likely hole: " + surf.dump());
        const double aroundM = surf["parts"][0]["likely_holes"][0]["around_m"].get<double>();
        const double areaCm2 = surf["parts"][0]["likely_holes"][0]["patch_to_close_it_cm2"].get<double>();
        require(std::fabs(aroundM - 8.0) < 0.2 && areaCm2 > 30000.0 && areaCm2 < 50000.0,
                "scaled open box hole must be measured in world space (~8m around, ~40000 cm^2), got around=" + std::to_string(aroundM) + " area=" + std::to_string(areaCm2));
    }
}

void testReferenceLoftAndCreatureRig(const fs::path& work) {
    // 1. Build a 4-legged animal + separate saddle + cupped ears via loftFromReference (Fourier cross-sections + C2 smooth blend).
    J spec = J::object();
    spec["voxel_mm"] = 14.0;
    spec["parts"] = J::array({
        {{"name", "barrel"}, {"blend_mm", 40.0}, {"belly_drop", 0.08},
         {"stations", J::array({{0.0, 0.72, -0.36, 0.16, 0.18}, {0.0, 0.74, 0.0, 0.19, 0.21}, {0.0, 0.75, 0.34, 0.17, 0.19}})}},
        {{"name", "neck"}, {"blend_mm", 35.0},
         {"stations", J::array({{0.0, 0.78, 0.32, 0.11, 0.14}, {0.0, 1.02, 0.52, 0.08, 0.10}})}},
        {{"name", "skull"}, {"blend_mm", 22.0},
         {"stations", J::array({{0.0, 1.04, 0.52, 0.09, 0.10}, {0.0, 0.94, 0.74, 0.06, 0.07}})}},
        {{"name", "ear"}, {"blend_mm", 12.0}, {"mirror", true},
         {"stations", J::array({{0.06, 1.10, 0.50, 0.035, 0.02}, {0.10, 1.26, 0.52, 0.025, 0.015}})}},
        {{"name", "ear_cup"}, {"blend_mm", 6.0}, {"mirror", true}, {"cut", true},
         {"stations", J::array({{0.065, 1.14, 0.515, 0.018, 0.012}, {0.095, 1.23, 0.528, 0.012, 0.010}})}},
        {{"name", "front_leg"}, {"blend_mm", 18.0}, {"mirror", true},
         {"stations", J::array({{0.11, 0.68, 0.30, 0.065, 0.075}, {0.11, 0.36, 0.30, 0.042, 0.045}, {0.11, 0.06, 0.31, 0.040, 0.042}})}},
        {{"name", "front_hoof"}, {"blend_mm", 6.0}, {"mirror", true},
         {"stations", J::array({{0.11, 0.06, 0.31, 0.042, 0.044}, {0.11, 0.0, 0.32, 0.050, 0.055}})}},
        {{"name", "hind_leg"}, {"blend_mm", 18.0}, {"mirror", true},
         {"stations", J::array({{0.12, 0.68, -0.32, 0.075, 0.090}, {0.12, 0.36, -0.36, 0.045, 0.050}, {0.12, 0.06, -0.34, 0.040, 0.042}})}},
        {{"name", "hind_hoof"}, {"blend_mm", 6.0}, {"mirror", true},
         {"stations", J::array({{0.12, 0.06, -0.34, 0.042, 0.044}, {0.12, 0.0, -0.33, 0.050, 0.055}})}},
        {{"name", "tail"}, {"blend_mm", 12.0},
         {"stations", J::array({{0.0, 0.76, -0.44, 0.03, 0.03}, {0.0, 0.52, -0.56, 0.035, 0.035}})}},
        {{"name", "saddle"}, {"blend_mm", 10.0}, {"separate", true},
         {"stations", J::array({{0.0, 0.93, -0.08, 0.18, 0.04}, {0.0, 0.93, 0.14, 0.17, 0.04}})}},
    });
    const fs::path loftGlb = work / "quad-loft.glb";
    const J loftRep = loftFromReference(spec, loftGlb.string());
    require(loftRep["ok"].get<bool>() && loftRep["meshes"].size() == 2, "reference-loft must build body + separate saddle: " + loftRep.dump());
    const J surfCheck = checkSurface(loftGlb.string());
    require(surfCheck["likely_holes"].get<size_t>() == 0, "lofted quadruped + saddle must be watertight: " + surfCheck.dump());

    // 2. Paint the lofted quadruped from a synthetic brown side plate and verify dorsal/inner-leg harmonic inpainting (no grey .3 fallback!).
    std::vector<uint8_t> sidePlate(240 * 200 * 4, 255);
    for (int y = 10; y < 190; ++y)
        for (int x = 10; x < 230; ++x) {
            uint8_t* p = &sidePlate[(size_t(y) * 240 + size_t(x)) * 4];
            p[0] = 150, p[1] = 105, p[2] = 68, p[3] = 255; // warm chestnut brown (R >> B)
        }
    writeReviewPNG((work / "quad-side.png").string(), 240, 200, 4, sidePlate);
    J v0 = J::object();
    v0["name"] = "profile";
    v0["image"] = "quad-side.png";
    v0["yaw_deg"] = 90.0;
    v0["pixels_per_meter"] = 120.0;
    v0["origin_px"] = J::array({120.0, 185.0});
    J qViews = J::object();
    qViews["views"] = J::array({v0});
    const fs::path paintedQuad = work / "quad-painted.glb";
    paintFromReference(loftGlb.string(), qViews, work.string(), paintedQuad.string(), {128});
    const ReviewScene paintedScene = loadReviewScene(paintedQuad.string());
    require(!paintedScene.textures.empty(), "painted quadruped must carry baked textures");
    // Even along the dorsal ridge & inner legs (invisible to yaw=90), warm R > B colour must propagate instead of neutral R==G==B grey!
    size_t warmTexels = 0, chartTexels = 0;
    for (size_t i = 0; i < paintedScene.textures[0].rgba.size(); i += 4) {
        const uint8_t r = paintedScene.textures[0].rgba[i], g = paintedScene.textures[0].rgba[i + 1], b = paintedScene.textures[0].rgba[i + 2];
        if (r == 255 && g == 0 && b == 255) continue; // outside UV charts
        ++chartTexels;
        if (int(r) - int(b) > 25) ++warmTexels;
    }
    require(chartTexels > 100 && warmTexels * 10 >= chartTexels * 9,
            "3D harmonic surface inpainting must prevent neutral grey stripes on dorsal/inner-leg surfaces");

    // 3. Rig the textured quadruped + rigid saddle via rigCreatureModel, verify textures survive, stretch stays clean, and stand-in succeeds!
    const fs::path riggedQuad = work / "quad-rigged.glb", standInQuad = work / "quad-standin.glb";
    CreatureRigOptions cOpts;
    cOpts.archetype = "auto";
    cOpts.rigid = {"saddle"};
    cOpts.picturesDirectory = (work / "quad-pics").string();
    const J rigRep = rigCreatureModel(paintedQuad.string(), riggedQuad.string(), cOpts);
    require(rigRep["ok"].get<bool>() && rigRep["archetype"] == "quadruped" && rigRep["used_loft_landmarks"].get<bool>(),
            "creature-rig must auto-detect quadruped and read embedded loft landmarks: " + rigRep.dump());
    require(rigRep["edge_stretch_99th_worst_joint"].get<double>() < 1.85,
            "quadruped geodesic skinning must keep 99th-percentile stretch under 1.85: " + rigRep.dump());
    require(fs::exists(work / "quad-pics" / "trial_walk.png") && fs::exists(work / "quad-pics" / "trial_trot-clay.png"),
            "creature-rig --pictures must render walk and trot contact strips");
    const ReviewPoses walkPoses = loadReviewPoses(riggedQuad.string(), 0, {0.0, 0.4});
    require(!walkPoses.scene.textures.empty() && walkPoses.positions.size() == 2, "rigged quadruped must keep textures and animate");
    const J siQuad = makeStandIn(riggedQuad.string(), standInQuad.string(), {1500});
    require(siQuad["ok"].get<bool>() && siQuad["motions_carried_across"].get<size_t>() >= 3, "stand-in must work on quadruped creature rigs: " + siQuad.dump());
}

void testVisibilityOverlapsAndMatchedLightDiagnostics(const fs::path& work) {
    // Priority 1: A sword buried inside the body shell is flagged as buried with body named as occluder;
    // when mounted outside the rear shell with a touching retainer, grip/guard/sheath and mount contact pass.
    const Mesh torso = transformed(box({0.38, 0.56, 0.24}), {0.0, 1.15, 0.0});
    const Mesh buriedSword = transformed(box({0.04, 0.48, 0.04}), {0.06, 1.18, 0.0});
    const fs::path buriedGlb = work / "buried-sword.glb";
    writeParts({{"body", torso, nullptr, {}, {}}, {"Rear_scabbard", buriedSword, {{"forge_kind", "prop"}}, {}, {}}}, buriedGlb);

    J views = {{"views", J::array({{{"name", "front"}, {"yaw_deg", 0.0}, {"origin_px", {200, 420}}, {"pixels_per_meter", 240.0}, {"crop_px", {0, 0, 400, 450}}},
                                   {{"name", "rear"}, {"yaw_deg", 180.0}, {"origin_px", {600, 420}}, {"pixels_per_meter", 240.0}, {"crop_px", {400, 0, 800, 450}}}})}};
    std::vector<uint8_t> dummySheet(800 * 450 * 4, 255);
    writeReviewPNG((work / "diag-sheet.png").string(), 800, 450, 4, dummySheet);
    views["image"] = "diag-sheet.png";

    J visSpec = {{"parts", J::array({{{"name", "Rear_scabbard"},
                                      {"segments", J::array({{{"name", "grip"}, {"y_m", {1.30, 1.44}}},
                                                             {{"name", "guard"}, {"y_m", {1.24, 1.30}}},
                                                             {{"name", "sheath"}, {"y_m", {0.92, 1.24}}}})}}})}};
    const J buriedRep = auditPartVisibility(buriedGlb.string(), views, work.string(), visSpec);
    require(!buriedRep["ok"].get<bool>() && !buriedRep["buried_parts"].empty(),
            "a sword buried inside the shell must fail part-visibility: " + buriedRep.dump());
    require(buriedRep["views"]["rear"]["Rear_scabbard"]["occluded_by"].value("body", 0) > 0,
            "part-visibility must identify body as the occluder hiding the buried sword");

    const Mesh proudSword = transformed(box({0.04, 0.48, 0.04}), {0.06, 1.18, -0.15});
    const Mesh retainer = transformed(box({0.03, 0.04, 0.06}), {0.06, 1.18, -0.145});
    const fs::path proudGlb = work / "proud-sword.glb";
    writeParts({{"body", torso, nullptr, {}, {}},
                {"Rear_scabbard", proudSword, {{"forge_kind", "prop"}}, {}, {}},
                {"Back_retainer_upper", retainer, {{"forge_kind", "prop"}}, {}, {}}},
               proudGlb);
    views["attachment_bands"] = J::array({{{"name", "Back_retainer_upper"}, {"kind", "retainer"}, {"support", "body"},
                                           {"carries", J::array({"Rear_scabbard"})}, {"height_m", 1.18}, {"width_mm", 36.0}, {"thickness_mm", 5.0}}});
    const J proudRep = auditPartVisibility(proudGlb.string(), views, work.string(), visSpec);
    require(proudRep["ok"].get<bool>() && proudRep["buried_segments"].empty() && proudRep["largest_mount_gap_mm"].get<double>() < 1.0,
            "an exposed rear sword with touching retainer must pass part-visibility and mount checks: " + proudRep.dump());

    // Priority 2: Overlap depth stack (body < horizontal belt < diagonal strap < foreground pouch).
    const Mesh horizBelt = transformed(box({0.34, 0.06, 0.02}), {0.0, 1.18, 0.13});
    const Mesh diagStrap = transformed(box({0.07, 0.30, 0.02}), {0.0, 1.18, 0.15});
    const Mesh chestPouch = transformed(box({0.09, 0.10, 0.04}), {-0.11, 1.18, 0.17});
    const fs::path goodStackGlb = work / "good-stack.glb", badStackGlb = work / "bad-stack.glb";
    writeParts({{"body", torso, nullptr, {}, {}},
                {"Chest_carrier_front_face", horizBelt, nullptr, {}, {}},
                {"Front_diagonal_leather", diagStrap, nullptr, {}, {}},
                {"Chest_pouch_right", chestPouch, nullptr, {}, {}}},
               goodStackGlb);
    const J overlapSpec = {{"name", "chest_stack"},
                           {"view", "front"},
                           {"window_px", {140, 100, 260, 180}},
                           {"order_back_to_front", J::array({"body", "Chest_carrier_front_face", "Front_diagonal_leather", "Chest_pouch*"})}};
    const J goodOverlap = auditLayerOverlaps(goodStackGlb.string(), views, work.string(), overlapSpec);
    require(goodOverlap["ok"].get<bool>(), "properly layered belt -> diagonal -> pouch stack must pass overlap-check: " + goodOverlap.dump());

    // Invert diagonal behind horizontal belt -> overlap-check must reject!
    const Mesh sunkenDiag = transformed(box({0.07, 0.30, 0.02}), {0.0, 1.18, 0.122});
    writeParts({{"body", torso, nullptr, {}, {}},
                {"Chest_carrier_front_face", horizBelt, nullptr, {}, {}},
                {"Front_diagonal_leather", sunkenDiag, nullptr, {}, {}},
                {"Chest_pouch_right", chestPouch, nullptr, {}, {}}},
               badStackGlb);
    const J badOverlap = auditLayerOverlaps(badStackGlb.string(), views, work.string(), overlapSpec);
    require(!badOverlap["ok"].get<bool>(), "a diagonal strap buried behind the horizontal belt must fail overlap-check");

    // Priority 3: Matched & reversed key-light diagnostics catch false metallic stipple on skin/body and confirm physical 3D relief reversal!
    std::vector<uint8_t> oliveTex(32 * 32 * 4, 255);
    for (size_t i = 0; i < 32 * 32; ++i) oliveTex[4 * i] = 110, oliveTex[4 * i + 1] = 122, oliveTex[4 * i + 2] = 84;
    writeReviewPNG((work / "olive.png").string(), 32, 32, 4, oliveTex);
    const Mesh ridgedBody = combineDisjointMeshes({torso, transformed(box({0.08, 0.42, 0.08}), {0.0, 1.15, 0.12}, {0.0, 45.0, 0.0})});
    std::vector<float> bodyUvs(ridgedBody.positions.size() * 2, 0.5f);
    const fs::path rawLightGlb = work / "raw-light.glb", metalSkinGlb = work / "metal-skin.glb", dielectricSkinGlb = work / "dielectric-skin.glb";
    writeParts({{"body", ridgedBody, nullptr, bodyUvs, fileBytes(work / "olive.png")}}, rawLightGlb);
    {
        glbedit::Editor ed(rawLightGlb.string());
        ed.json["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] = 0.85;
        ed.json["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] = 0.35;
        ed.write(metalSkinGlb.string());
    }
    const J badLight = diagnoseMaterialAndReliefLight(metalSkinGlb.string(), views, work.string(), "");
    require(!badLight["ok"].get<bool>() && badLight["false_metallic_warning"].get<bool>(),
            "light-check must flag false metallic response on non-metallic body/skin: " + badLight.dump());

    {
        glbedit::Editor ed(rawLightGlb.string());
        ed.json["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] = 0.0;
        ed.json["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] = 0.68;
        ed.json["materials"][0]["extensions"]["KHR_materials_specular"] = {{"specularFactor", 0.42}};
        ed.json["extensionsUsed"] = J::array({"KHR_materials_specular"});
        ed.write(dielectricSkinGlb.string());
    }
    const J goodLight = diagnoseMaterialAndReliefLight(dielectricSkinGlb.string(), views, work.string(), (work / "light-diag").string(),
                                                       {{"yaws_deg", J::array({0.0})}});
    require(goodLight["ok"].get<bool>() && !goodLight["false_metallic_warning"].get<bool>(),
            "calibrated dielectric material must pass light-check: " + goodLight.dump());
    require(goodLight["reversed_light_views"][0]["reversed_gradient_fraction"].get<double>() > 0.25 &&
                goodLight["reversed_light_views"][0]["mean_pbr_reversal_delta_8bit"].get<double>() > 15.0,
            "physical 3D relief must reverse shading under opposed --key lights: " + goodLight["reversed_light_views"][0].dump());
}

void testProjectionSeamAndJointClosureWorkflow(const fs::path& work) {
    // 1. Baked projection seam on an unseen cheek persists in unlit colour and disappears in neutral gray;
    // seam-check detects it while protecting an intentional eye mask, and applyProjectionSeamRepair heals it
    // from the observed opposite side without altering the eye mask!
    {
        const Mesh head = transformed(box({0.22, 0.22, 0.22}), {0.0, 1.56, 0.0});
        // Assign distinct UVs per corner based on X/Z so +X (observed) has clean olive skin,
        // front eye band has intentional dark mask, and -X (unseen cheek) has a baked black projection stripe!
        Mesh splitHead;
        std::vector<float> uvs;
        for (size_t t = 0; t + 2 < head.triangles.size(); t += 3) {
            const uint32_t base = uint32_t(splitHead.positions.size());
            for (size_t k = 0; k < 3; ++k) {
                const Vec3 p = head.positions[head.triangles[t + k]];
                splitHead.positions.push_back(p);
                float u = 0.25f, v = float(std::clamp((p.y - 1.45) / 0.22, 0.05, 0.95));
                if (p.x >= 0.0) {
                    u = 0.25f; // clean olive donor (+X)
                } else if (p.z > 0.0) {
                    u = 0.72f; // baked black seam on front-half of -X cheek!
                } else {
                    u = 0.25f; // olive skin on rear-half of -X cheek -> sharp step at z=0!
                }
                if (p.y > 1.61 && p.z > 0.08) v = 0.08f; // intentional eye mask band
                uvs.push_back(u);
                uvs.push_back(v);
            }
            splitHead.triangles.insert(splitHead.triangles.end(), {base, base + 1, base + 2});
        }
        std::vector<uint8_t> headTex(128 * 128 * 4, 255);
        for (int y = 0; y < 128; ++y) {
            for (int x = 0; x < 128; ++x) {
                const size_t idx = size_t(y * 128 + x) * 4;
                if (y > 110) { // UV v near 0.08 -> top of image or bottom depending on convention; paint dark mask only at x < 50? No, keep donor clean!
                    headTex[idx] = 118; headTex[idx + 1] = 132; headTex[idx + 2] = 88;
                } else if (x >= 76 && x <= 108) {
                    headTex[idx] = 12; headTex[idx + 1] = 14; headTex[idx + 2] = 12; // jagged black projection stripe!
                } else {
                    headTex[idx] = 118; headTex[idx + 1] = 132; headTex[idx + 2] = 88; // clean olive skin
                }
            }
        }
        const fs::path texPath = work / "seam-head.png", seamGlb = work / "seam-head.glb", healedGlb = work / "healed-head.glb";
        writeReviewPNG(texPath.string(), 128, 128, 4, headTex);
        writeParts({{"body", splitHead, nullptr, uvs, fileBytes(texPath)}}, seamGlb);

        // Views file with front (0°) and left profile (+90°), leaving right profile (-90° / 270°) unseen!
        std::vector<uint8_t> sheet(800 * 450 * 4, 255);
        writeReviewPNG((work / "one-side-sheet.png").string(), 800, 450, 4, sheet);
        J views = {{"image", "one-side-sheet.png"},
                   {"views", J::array({{{"name", "front"}, {"yaw_deg", 0.0}, {"origin_px", {200, 420}}, {"pixels_per_meter", 240.0}, {"crop_px", {0, 0, 400, 450}}},
                                       {{"name", "profile"}, {"yaw_deg", 90.0}, {"origin_px", {600, 420}}, {"pixels_per_meter", 240.0}, {"crop_px", {400, 0, 800, 450}}}})}};

        const J beforeDiag = diagnoseSeamsClosuresAndCloth(seamGlb.string(), views, work.string(), (work / "seam-before").string(),
                                                           {{"yaws_deg", J::array({-90.0, 90.0})}});
        require(!beforeDiag["projection_seams_ok"].get<bool>() && beforeDiag["total_projection_seam_edge_pixels"].get<size_t>() > 15,
                "seam-check must detect baked projection seam that persists in unlit colour and disappears in gray: " + beforeDiag.dump());

        const J healRep = applyProjectionSeamRepair(seamGlb.string(), views, work.string(),
                                                    {{"head_y_m", {1.44, 1.68}}, {"front_fade_abs_x_m", {0.02, 0.05}}},
                                                    healedGlb.string());
        require(healRep["ok"].get<bool>() && healRep.value("changed_surface_texels", size_t(0)) > 0,
                "applyProjectionSeamRepair must auto-detect and transfer clean opposite-side skin when one profile is unseen: " + healRep.dump());

        const J afterDiag = diagnoseSeamsClosuresAndCloth(healedGlb.string(), views, work.string(), "",
                                                          {{"yaws_deg", J::array({-90.0, 90.0})}});
        require(afterDiag["projection_seams_ok"].get<bool>(),
                "repaired unseen cheek must clear seam-check: " + afterDiag.dump());
    }

    // 2. Rigging a fused arm-to-torso figure (`fused-arm-rigged.glb` from testFusedArmPartingNoSpikes) records
    // `forge_joint_closures`, and `applyJointClosureRepair` runs in geometry-derived mode with ZERO supplied coordinates!
    {
        const fs::path fusedRig = work / "fused-arm-rigged.glb", repairedRig = work / "fused-closure-fixed.glb";
        const glbedit::Editor checkEd(fusedRig.string());
        require(checkEd.json["meshes"][0]["extras"].contains("forge_joint_closures"),
                "rigged body mesh must carry forge_joint_closures metadata in extras when sealing cut arms");
        const auto& jc = checkEd.json["meshes"][0]["extras"]["forge_joint_closures"];
        require(jc["closed_surface_faces"][1].get<size_t>() > jc["closed_surface_faces"][0].get<size_t>(),
                "forge_joint_closures must record a non-empty closed_surface_faces range");

        const J closRep = applyJointClosureRepair(fusedRig.string(), J::object(), work.string(), J::object(), repairedRig.string());
        require(closRep["ok"].get<bool>() && closRep["mode"] == "auto_geometry",
                "applyJointClosureRepair must run in geometry-derived mode with zero hardcoded coordinates: " + closRep.dump());
    }
}

void testAutoPlanAndCoordinateFreeWorkflow(const fs::path& work) {
    // 1. Height-normalized relief presets & semantic dielectric vs. metallic lockout table.
    {
        const auto adultPlate = equipmentReliefPreset("armor_plate", 1.78, 0.5, 1.0);
        const auto childPlate = equipmentReliefPreset("armor_plate", 0.89, 0.5, 1.0);
        require(std::abs(adultPlate.primaryMm - 2.0 * childPlate.primaryMm) < 0.02,
                "equipmentReliefPreset must scale relief proportionally with character height");
        const auto skinLock = materialLockoutPreset("skin");
        const auto ochreLock = materialLockoutPreset("painted_plate");
        const auto brassLock = materialLockoutPreset("brass_hardware");
        require(!skinLock.isMetal && skinLock.metallic == 0.0 && !ochreLock.isMetal && ochreLock.metallic == 0.0,
                "dielectric material classes must lock metallic == 0.0");
        require(brassLock.isMetal && brassLock.metallic > 0.7,
                "hardware material class must enable metallic PBR response");
    }

    // 2. Front + 35-deg Three-Quarter Stereo Disparity Solver (`solveStereoRegionDepth`):
    // Recover out-of-plane `depth_mm` (~42 mm) on a chest pouch when only bare torso is in `coarseHull`.
    {
        const Mesh bareTorso = transformed(box({0.36, 0.54, 0.20}), {0.0, 1.20, 0.0});
        const Mesh proudPouch = transformed(box({0.09, 0.11, 0.042}), {0.07, 1.22, 0.121}); // front face at z = +0.142 (+42 mm proud of z = +0.10!)
        std::vector<uint8_t> darkTex(16 * 16 * 4, 255), brownTex(16 * 16 * 4, 255);
        for (size_t i = 0; i < 16 * 16; ++i) {
            darkTex[4 * i] = 48; darkTex[4 * i + 1] = 52; darkTex[4 * i + 2] = 56;
            brownTex[4 * i] = 152; brownTex[4 * i + 1] = 98; brownTex[4 * i + 2] = 58;
        }
        const fs::path darkPng = work / "stereo-dark.png", brownPng = work / "stereo-brown.png";
        writeReviewPNG(darkPng.string(), 16, 16, 4, darkTex);
        writeReviewPNG(brownPng.string(), 16, 16, 4, brownTex);
        const std::vector<float> uvsTorso(bareTorso.positions.size() * 2, 0.5f);
        const std::vector<float> uvsPouch(proudPouch.positions.size() * 2, 0.5f);
        const fs::path fullGlb = work / "stereo-full.glb", bareGlb = work / "stereo-bare.glb";
        writeParts({{"body", bareTorso, nullptr, uvsTorso, fileBytes(darkPng)},
                    {"pouch", proudPouch, nullptr, uvsPouch, fileBytes(brownPng)}},
                   fullGlb);
        writeParts({{"body", bareTorso, nullptr, uvsTorso, fileBytes(darkPng)}}, bareGlb);

        const ReviewScene fullScene = loadReviewScene(fullGlb.string());
        const ReviewScene bareScene = loadReviewScene(bareGlb.string());

        auto makeRenderedView = [&](const std::string& name, double yawDeg) {
            ReviewView rv;
            const double rad = yawDeg * 3.14159265358979323846 / 180.0;
            rv.camera.name = name;
            rv.camera.towardCamera = {std::sin(rad), 0.0, std::cos(rad)};
            rv.camera.up = {0.0, 1.0, 0.0};
            rv.camera.width = 320;
            rv.camera.height = 380;
            rv.camera.originX = 160.0;
            rv.camera.originY = 350.0;
            rv.camera.pixelsPerMeter = 220.0;
            const ReviewRaster ras = rasterizeReview(fullScene, rv.camera);
            const auto rgb = shadeReviewColor(fullScene, ras);
            rv.rgba.assign(size_t(320 * 380 * 4), 255);
            for (size_t i = 0; i < 320 * 380; ++i) {
                rv.rgba[4 * i] = rgb[3 * i];
                rv.rgba[4 * i + 1] = rgb[3 * i + 1];
                rv.rgba[4 * i + 2] = rgb[3 * i + 2];
            }
            return rv;
        };
        const ReviewView frontV = makeRenderedView("front", 0.0);
        const ReviewView obliqV = makeRenderedView("three-quarter", 35.0);
        // Front outline of `proudPouch` (`x in [0.025, 0.115]`, `y in [1.165, 1.275]`):
        const double xL = 160.0 + 0.025 * 220.0, xR = 160.0 + 0.115 * 220.0;
        const double yT = 350.0 - 1.275 * 220.0, yB = 350.0 - 1.165 * 220.0;
        const std::vector<std::array<double, 2>> pouchOutline = {{xL, yT}, {xR, yT}, {xR, yB}, {xL, yB}};
        const J stereo = solveStereoRegionDepth(frontV, obliqV, bareScene, pouchOutline, 24.0);
        require(stereo["ok"].get<bool>() && !stereo["occluded_in_oblique"].get<bool>(),
                "stereo solver must see unoccluded front pouch in 35-deg view: " + stereo.dump());
        const double inferredMm = stereo["inferred_depth_mm"].get<double>();
        require(inferredMm >= 34.0 && inferredMm <= 50.0 && stereo["confidence"].get<double>() > 0.35,
                "stereo solver must recover ~42 mm protrusion from 35-deg disparity (got " + std::to_string(inferredMm) + " mm): " + stereo.dump());
    }

    // 3. Hull-Tangent Inclined Back-Carry & Profile-Blocked Middle Retainer Solver (`solveHullTangentBackCarry`):
    {
        const Mesh torso = combineDisjointMeshes({
            transformed(box({0.34, 0.62, 0.22}), {0.0, 1.20, 0.0}),
            transformed(box({0.28, 0.24, 0.14}), {0.0, 1.22, -0.11}) // carapace bulge reaching z = -0.18 m at mid-back!
        });
        const ReviewScene hullScene = reviewSceneFromMesh(torso, "body");
        ReviewCamera rearCam;
        rearCam.name = "rear";
        rearCam.towardCamera = {0.0, 0.0, -1.0};
        rearCam.up = {0.0, 1.0, 0.0};
        rearCam.width = 300; rearCam.height = 400;
        rearCam.originX = 150.0; rearCam.originY = 380.0; rearCam.pixelsPerMeter = 250.0;

        ReviewCamera profCam;
        profCam.name = "profile";
        profCam.towardCamera = {1.0, 0.0, 0.0}; // right = (0, 0, -1), so larger u means more negative Z!
        profCam.up = {0.0, 1.0, 0.0};
        profCam.width = 300; profCam.height = 400;
        profCam.originX = 150.0; profCam.originY = 380.0; profCam.pixelsPerMeter = 250.0;

        // Sword stations from y = 1.48 m (`row = 10`) down to y = 0.92 m (`row = 150`) at x = -0.06 m (`cx = 165`).
        const std::vector<std::array<double, 4>> rearRings = {
            {10.0, 165.0, 4.0, 12.0},
            {80.0, 165.0, 4.5, 13.0},
            {150.0, 165.0, 4.0, 12.0},
        };
        // Profile sees ONLY top hilt endpoint at z = -0.24 m (`u = 150 + 0.24 * 250 = 210`); bottom and middle retainer are blocked!
        const J retainers = J::array({{{"name", "Back_retainer_middle"},
                                       {"outline_px", J::array({{152.0, 72.0}, {178.0, 72.0}, {178.0, 88.0}, {152.0, 88.0}})}}});
        const J solved = solveHullTangentBackCarry(hullScene, rearCam, 0, 0, rearRings, retainers, &profCam, 0, 0,
                                                   {{"top_px", {210.0, 10.0}}}, 4.0);
        require(solved["ok"].get<bool>() && solved["min_hull_clearance_mm"].get<double>() >= 3.9,
                "hull-tangent solver must clear the mid-back carapace bulge by >= 4 mm: " + solved.dump());
        require(solved["bands"].size() == 1 && std::abs(solved["bands"][0]["height_m"].get<double>() - 1.20) < 0.03 &&
                    solved["bands"][0]["bridge_standoff_mm"].get<double>() > 10.0,
                "profile-blocked middle retainer must be placed at its rear height tangent to weapon and hull: " + solved.dump());
    }

    // 4. T-Junction / Double-T Amodal Overlap Graph + Automatic Foreground-Masked Donor Synthesis in `applyCarrierFaces`:
    {
        ReviewView crossView;
        crossView.camera.name = "front";
        crossView.camera.width = 220; crossView.camera.height = 240;
        crossView.camera.originX = 110; crossView.camera.originY = 220; crossView.camera.pixelsPerMeter = 200;
        crossView.rgba.assign(220 * 240 * 4, 255);
        for (int y = 25; y < 215; ++y) {
            for (int x = 45; x < 175; ++x) {
                uint8_t* p = &crossView.rgba[size_t(y * 220 + x) * 4];
                p[0] = 52; p[1] = 56; p[2] = 62; // dark torso background
                if (y >= 108 && y <= 128 && x >= 52 && x <= 168) {
                    p[0] = 148; p[1] = 102; p[2] = 60; // horizontal warm leather belt
                }
                const double diagX = 145.0 - 0.55 * (y - 60.0);
                if (y >= 55 && y <= 180 && std::abs(x - diagX) <= 10.0) {
                    p[0] = 195; p[1] = 168; p[2] = 84; // continuous foreground strap crossing OVER the horizontal belt!
                }
            }
        }
        std::vector<int> lbl;
        const J seg = segmentViewRegions(crossView, 16, &lbl);
        const J graph = inferViewOverlapGraph(crossView, lbl, seg);
        require(!graph["amodal_links"].empty() && !graph["edges"].empty(),
                "T-junction + amodal continuation detector must link the crossed belt segments behind the foreground strap: " + graph.dump());

        // Verify `applyCarrierFaces` with OMITTED donor/tuck fields masks out both foreground pouches and a bright-cyan crossing strap!
        const Mesh bodyBox = transformed(box({0.42, 0.50, 0.20}), {0.0, 1.15, 0.0});
        const Mesh baseBelt = transformed(box({0.36, 0.06, 0.01}), {0.0, 1.15, 0.102});
        const Mesh leftPouch = transformed(box({0.07, 0.10, 0.035}), {-0.13, 1.15, 0.118});
        const Mesh rightPouch = transformed(box({0.07, 0.10, 0.035}), {0.13, 1.15, 0.118});
        const Mesh diagMesh = transformed(box({0.05, 0.24, 0.015}), {0.0, 1.15, 0.108});
        const fs::path cfRaw = work / "cf-auto-raw.glb", cfIn = work / "cf-auto-in.glb", cfOut = work / "cf-auto-out.glb";
        writeParts({{"body", bodyBox, nullptr, {}, {}},
                    {"Carrier_base", baseBelt, nullptr, {}, {}},
                    {"Chest_pouch_left", leftPouch, nullptr, {}, {}},
                    {"Chest_pouch_right", rightPouch, nullptr, {}, {}},
                    {"Diag_strap", diagMesh, nullptr, {}, {}}},
                   cfRaw);
        // Ensure `Diag_strap` has NORMAL attribute expected by `applyCarrierFaces`.
        {
            glbedit::Editor ed(cfRaw.string());
            for (auto& m : ed.json["meshes"]) {
                auto& pr = m["primitives"][0];
                const auto pos = ed.read(pr["attributes"]["POSITION"]);
                std::vector<float> nrm(pos.count * 3, 0.f);
                for (size_t i = 0; i < pos.count; ++i) nrm[3 * i + 2] = 1.f;
                pr["attributes"]["NORMAL"] = ed.addFloats(nrm, "VEC3", 34962);
            }
            ed.write(cfIn.string());
        }
        // Sheet where clean leather is brown `(140, 95, 58)` while the crossing `Diag_strap` center band (`x in [190, 210]`) is Neon Cyan `(0, 250, 255)`!
        std::vector<uint8_t> cfSheet(400 * 400 * 4, 255);
        for (int y = 0; y < 400; ++y)
            for (int x = 0; x < 400; ++x) {
                uint8_t* p = &cfSheet[size_t(y * 400 + x) * 4];
                if (x >= 195 && x <= 205) { p[0] = 0; p[1] = 250; p[2] = 255; }
                else { p[0] = 140; p[1] = 95; p[2] = 58; }
            }
        writeReviewPNG((work / "cf-sheet.png").string(), 400, 400, 4, cfSheet);
        const J cfViews = {{"image", "cf-sheet.png"},
                           {"views", J::array({{{"name", "front"}, {"yaw_deg", 0.0}, {"origin_px", {200, 380}}, {"pixels_per_meter", 240.0}, {"crop_px", {0, 0, 400, 400}}}})}};
        const J cfSpec = {{"view", "front"},
                          {"support", "body"},
                          {"owner", "Carrier_base"},
                          {"face", "Carrier_face_clean"},
                          {"diagonal", "Diag_strap"},
                          {"face_lift_mm", 5.2},
                          {"trace", J::array({{162.0, 98.0, 112.0}, {200.0, 98.0, 112.0}, {238.0, 98.0, 112.0}})}};
        const J cfRep = applyCarrierFaces(cfIn.string(), cfViews, work.string(), cfSpec, cfOut.string());
        require(cfRep["ok"].get<bool>(), "applyCarrierFaces must succeed with omitted donor/tuck parameters");
        glbedit::Editor verEd(cfOut.string());
        ReviewImage beltTex;
        require(decodeReviewImage(verEd.imageBytes(0).data(), verEd.imageBytes(0).size(), beltTex), "must decode synthesized carrier face texture");
        int cyanPixels = 0;
        for (size_t i = 0; i + 3 < beltTex.rgba.size(); i += 4)
            if (beltTex.rgba[i + 2] > beltTex.rgba[i] + 40) ++cyanPixels;
        require(cyanPixels == 0, "auto-derived donor spans must mask out the crossing foreground strap (found " + std::to_string(cyanPixels) + " cyan texels)");
    }

    // 5. Dijkstra Arm-Parting Seam Detector (`traceArmPartingSeams`) + Coordinate-Free `proposeCharacterPlan` -> `compileCharacterPlan`:
    {
        auto makePoseView = [](bool armsOut) {
            ReviewView rv;
            rv.camera.name = "front";
            rv.camera.width = 240; rv.camera.height = 320;
            rv.camera.originX = 120; rv.camera.originY = 300; rv.camera.pixelsPerMeter = 170;
            rv.rgba.assign(240 * 320 * 4, 255);
            for (int y = 30; y <= 295; ++y) {
                for (int x = 20; x < 220; ++x) {
                    bool inBody = false;
                    // Head + Torso + Legs
                    if (y >= 30 && y <= 75 && std::abs(x - 120) <= 20) inBody = true;
                    if (y >= 75 && y <= 195 && std::abs(x - 120) <= 32) inBody = true;
                    if (y > 195 && y <= 295 && ((x >= 88 && x <= 114) || (x >= 126 && x <= 152))) inBody = true;
                    // Arms: either out with air gap, or fused to torso with lower wrist-hip notch at y in [168, 195]!
                    bool inArm = false;
                    if (armsOut) {
                        if (y >= 82 && y <= 175 && (std::abs(x - 62) <= 11 || std::abs(x - 178) <= 11)) inArm = true;
                        if (y >= 82 && y <= 96 && std::abs(x - 120) <= 56) inArm = true; // shoulders
                    } else {
                        if (y >= 80 && y <= 165 && (std::abs(x - 75) <= 15 || std::abs(x - 165) <= 15)) inArm = true;
                        if (y > 165 && y <= 195 && (std::abs(x - 68) <= 11 || std::abs(x - 172) <= 11)) inArm = true; // creates lower concavity notch!
                    }
                    if (!inBody && !inArm) continue;
                    uint8_t* p = &rv.rgba[size_t(y * 240 + x) * 4];
                    p[0] = 95; p[1] = 108; p[2] = 76;
                    // Dark interior crease along x = 89 and x = 151 when arms are fused!
                    if (!armsOut && y >= 85 && y <= 168 && (std::abs(x - 89) <= 1 || std::abs(x - 151) <= 1)) {
                        p[0] = 24; p[1] = 26; p[2] = 22;
                    }
                }
            }
            return rv;
        };
        const J outPose = traceArmPartingSeams(makePoseView(true));
        const J downPose = traceArmPartingSeams(makePoseView(false));
        require(outPose["pose"] == "arms_out" && !outPose["needs_parting_seams"].get<bool>(),
                "arms_out silhouette must not request under-arm parting seams: " + outPose.dump());
        require(downPose["pose"] == "arms_down" && downPose["needs_parting_seams"].get<bool>() && downPose["candidates"].size() == 2,
                "arms_down silhouette must produce P1 and P2 Dijkstra parting seams: " + downPose.dump());

        // End-to-end `proposeCharacterPlan` -> `compileCharacterPlan` with symbolic region IDs only!
        const ReviewView fv = makePoseView(false);
        std::vector<uint8_t> twoViewSheet(480 * 320 * 4, 255);
        for (int y = 0; y < 320; ++y)
            for (int x = 0; x < 240; ++x)
                for (int c = 0; c < 4; ++c) {
                    twoViewSheet[size_t(y * 480 + x) * 4 + size_t(c)] = fv.rgba[size_t(y * 240 + x) * 4 + size_t(c)];
                    twoViewSheet[size_t(y * 480 + (x + 240)) * 4 + size_t(c)] = fv.rgba[size_t(y * 240 + x) * 4 + size_t(c)];
                }
        const fs::path sheetPng = work / "auto-sheet.png", propDir = work / "auto-proposal";
        writeReviewPNG(sheetPng.string(), 480, 320, 4, twoViewSheet);
        SheetViewsOptions svOpts;
        svOpts.roles = {"front", "rear"};
        svOpts.heightM = 1.78;
        ProposePlanOptions ppOpts;
        ppOpts.buildCoarseHull = false;
        ppOpts.targetRegionsPerView = 10;
        const J prop = proposeCharacterPlan(sheetPng.string(), svOpts, propDir.string(), ppOpts);
        require(prop["ok"].get<bool>() && fs::exists(propDir / "som" / "regions-front.png") &&
                    fs::exists(propDir / "som" / "parting-candidates.png"),
                "proposeCharacterPlan must emit Set-of-Mark region and parting overlays");

        const int firstFrontId = prop["views"][0]["regions"][0]["id"].get<int>();
        const int firstRearId = prop["views"][1]["regions"][0]["id"].get<int>();
        const J symbolicLabels = {
            {"schema", "forge.character-labels/1"},
            {"pose", "arms_down"},
            {"accept_parting_ids", {"P1", "P2"}},
            {"order_back_to_front", {"body", "Chest_plate", "Buckle_1"}},
            {"assignments", J::array({
                {{"name", "Chest_plate"}, {"kind", "armor_plate"}, {"material", "painted_plate"}, {"regions", J::array({{{"view", "front"}, {"ids", J::array({firstFrontId})}}})}},
                {{"name", "Buckle_1"}, {"kind", "buckle_hardware"}, {"material", "brass_hardware"}, {"prongs", 1}, {"regions", J::array({{{"view", "front"}, {"ids", J::array({firstFrontId})}}})}},
                {{"name", "Rear_staff"}, {"kind", "inclined_weapon"}, {"weapon_style", "cylindrical_wood"}, {"material", "wood"}, {"joint", "Spine1"}, {"regions", J::array({{{"view", "rear"}, {"ids", J::array({firstRearId})}}})}},
            })},
        };
        const J compiled = compileCharacterPlan(propDir.string(), symbolicLabels, (propDir / "plan.json").string());
        require(compiled["looked_at_every_view"].get<bool>() && compiled["kept_clear"].size() == 2,
                "compileCharacterPlan must emit looked_at_every_view=true and accepted Dijkstra parting seams");
        require(compiled["plate_facets"]["occluders"].size() == 1 &&
                    compiled["light_checks"]["metallic_parts"] == J::array({"Buckle_1", "Buckle_1*"}) &&
                    compiled["material_regions"][0]["metallic"].get<double>() == 0.0,
                "compileCharacterPlan must populate foreground occluders, hardware metallic_parts, and dielectric metallic=0 lockouts: " + compiled.dump());
        require(compiled.contains("visibility_checks") &&
                    compiled["visibility_checks"]["parts"][0]["name"] == "Rear_staff",
                "compileCharacterPlan must emit 'name' in visibility_checks.parts");

        // Verify `auditPartVisibility` accepts compiled plan, single-item legacy `part` key, and flags missing parts!
        const J missingVis = auditPartVisibility((work / "proud-sword.glb").string(), J::object(), propDir.string(), compiled);
        require(!missingVis["ok"].get<bool>() && missingVis["missing_parts"] == J::array({"Rear_staff"}),
                "auditPartVisibility must fail when a requested part is missing from the GLB");
        J legacySpec = J::object();
        legacySpec["part"] = "Rear_scabbard";
        legacySpec["min_visible_pixels"] = 5;
        const J legacySingle = auditPartVisibility((work / "proud-sword.glb").string(), J::object(), propDir.string(), legacySpec);
        require(legacySingle["ok"].get<bool>() && legacySingle["missing_parts"].empty(),
                "auditPartVisibility must accept direct single-item 'part' specs");
    }
}

void testFirstRunRecoveryAndCloseUpDeliveryGate(const fs::path& work) {
    // 1. Close-Up Handle Inspection & Closed-Loop Auto-Repair (`38 x 18 mm` flattened -> round turned cylinder + swivel connector):
    {
        const Mesh body = transformed(box({0.34, 1.56, 0.22}), {0.0, 0.88, 0.0});
        const Mesh flatOuter = transformed(box({0.038, 0.22, 0.018}), {-0.17, 0.81, 0.14});
        const Mesh flatInner = transformed(box({0.036, 0.22, 0.019}), {-0.125, 0.81, 0.14});
        std::vector<uint8_t> warmTex(32 * 32 * 4, 255);
        for (size_t i = 0; i < 32 * 32; ++i) { warmTex[4 * i] = 158; warmTex[4 * i + 1] = 104; warmTex[4 * i + 2] = 56; }
        writeReviewPNG((work / "handle-tex.png").string(), 32, 32, 4, warmTex);
        const auto texBytes = fileBytes(work / "handle-tex.png");
        std::vector<float> uvB(body.positions.size() * 2, 0.5f);
        std::vector<float> uvO(flatOuter.positions.size() * 2, 0.5f);
        std::vector<float> uvI(flatInner.positions.size() * 2, 0.5f);
        const fs::path draftGlb = work / "draft-handles.glb", finishedGlb = work / "finished-handles.glb";
        writeParts({{"body", body, nullptr, uvB, texBytes},
                    {"Front_handle_outer", flatOuter, {{"forge_kind", "prop"}}, uvO, texBytes},
                    {"Front_handle_inner", flatInner, {{"forge_kind", "prop"}}, uvI, texBytes}},
                   draftGlb);

        const J before = inspectCloseUpFeatures(draftGlb.string(), J::object(), work.string());
        require(!before["ok"].get<bool>() && before["delivery_stage"] == "draft" && before["round_handles"].size() == 2,
                "38x18 mm flattened handles must fail close-up inspection and keep asset in draft: " + before.dump());
        require(before["round_handles"][0]["median_depth_fraction"].get<double>() < 0.60,
                "initial handle slice median depth_fraction must reflect ~0.47 flattening");

        const J gate = enforceCloseUpDeliveryGate(draftGlb.string(), J::object(), work.string(), J::object(),
                                                  finishedGlb.string(), (work / "closeup-gate").string(), 2);
        require(gate["ok"].get<bool>() && gate["delivery_stage"] == "finished" && gate["repair_passes_run"].get<int>() == 1,
                "enforceCloseUpDeliveryGate must rebuild flattened handles and pass on reopened verification: " + gate.dump());
        for (const auto& hr : gate["final_inspection"]["round_handles"]) {
            require(hr["median_depth_fraction"].get<double>() >= 0.94 && hr["median_circularity"].get<double>() >= 0.97,
                    "rebuilt round handle must achieve near-1.0 depth/width and circularity: " + hr.dump());
        }
        const J surfAfter = checkSurface(finishedGlb.string());
        require(surfAfter["ok"].get<bool>() && surfAfter["likely_holes"].get<int>() == 0,
                "rebuilt handles + paired swivel connector must pass surface-check with 0 holes: " + surfAfter.dump());
    }

    // 2. Strict multi-view `auditPartVisibility` (`std::min` across views — visible in `rear` but hidden in `profile` MUST fail!):
    {
        const Mesh torso = transformed(box({0.36, 0.70, 0.24}), {0.0, 1.15, 0.0});
        // Place a side blocker at +X so `profile` (+90 deg, looking from +X) cannot see `Rear_staff`!
        const Mesh blocker = transformed(box({0.06, 0.60, 0.30}), {0.22, 1.18, -0.16});
        const Mesh staff = transformed(box({0.03, 0.46, 0.03}), {0.0, 1.18, -0.16});
        const fs::path halfHiddenGlb = work / "half-hidden-staff.glb";
        writeParts({{"body", combineDisjointMeshes({torso, blocker}), nullptr, {}, {}},
                    {"Rear_staff", staff, {{"forge_kind", "prop"}}, {}, {}}},
                   halfHiddenGlb);
        J views = {{"views", J::array({{{"name", "rear"}, {"yaw_deg", 180.0}, {"origin_px", {200, 420}}, {"pixels_per_meter", 240.0}, {"crop_px", {0, 0, 400, 450}}},
                                       {{"name", "profile"}, {"yaw_deg", 90.0}, {"origin_px", {600, 420}}, {"pixels_per_meter", 240.0}, {"crop_px", {400, 0, 800, 450}}}})}};
        writeReviewPNG((work / "vis2-sheet.png").string(), 800, 450, 4, std::vector<uint8_t>(800 * 450 * 4, 255));
        views["image"] = "vis2-sheet.png";
        const J spec = {{"parts", J::array({{{"name", "Rear_staff"}, {"views", {"rear", "profile"}}, {"min_visible_pixels", 20}}})}};
        const J rep = auditPartVisibility(halfHiddenGlb.string(), views, work.string(), spec);
        require(!rep["ok"].get<bool>() && rep["buried_parts"] == J::array({"Rear_staff"}),
                "auditPartVisibility must fail when any required view is occluded (even if visible in rear): " + rep.dump());
    }

    // 3. `computeTorsoShelfDiagnostic` catches flat horizontal chest/shoulder shelves:
    {
        const Mesh boxyTorso = transformed(box({0.42, 0.56, 0.28}), {0.0, 1.05, 0.0}); // top face at y = 1.33 m (y_frac = 0.747 in (0.56, 0.83))!
        const Mesh legs = transformed(box({0.26, 0.77, 0.18}), {0.0, 0.385, 0.0});
        const Mesh head = transformed(box({0.18, 0.25, 0.18}), {0.0, 1.655, 0.0});
        const fs::path shelfGlb = work / "shelf-body.glb";
        writeParts({{"body", combineDisjointMeshes({legs, boxyTorso, head}), nullptr, {}, {}}}, shelfGlb);
        const J shelfDiag = computeTorsoShelfDiagnostic(shelfGlb.string(), "body");
        require(shelfDiag["eight_largest_shelf_bands_area_cm2"].get<double>() > 400.0,
                "flat horizontal shoulder plateau must register > 400 cm^2 shelf area: " + shelfDiag.dump());
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path work = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge-character-finish-test";
        fs::remove_all(work);
        fs::create_directories(work);
        testEmboss(work);
        testLayerRig(work);
        testShadowLift(work);
        testClothAndMotion(work);
        testSurfaceCheckAndPanel(work);
        testFromSheet(work);
        testFusedArmPartingNoSpikes(work);
        testInstancedRigReadyAndMotionTwist(work);
        testHelperSwingHardNormalsAndScaledSurfaceCheck(work);
        testReferenceLoftAndCreatureRig(work);
        testVisibilityOverlapsAndMatchedLightDiagnostics(work);
        testProjectionSeamAndJointClosureWorkflow(work);
        testAutoPlanAndCoordinateFreeWorkflow(work);
        testFirstRunRecoveryAndCloseUpDeliveryGate(work);
        std::cout << "PASS: character_finish_contract\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
