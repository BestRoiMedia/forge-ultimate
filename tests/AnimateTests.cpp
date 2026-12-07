#include "forge/Animate.hpp"
#include "forge/FBX.hpp"
#include <cstring>
#include "forge/CharacterPackage.hpp"
#include "forge/CrowdBake.hpp"
#include "forge/Materials.hpp"
#include "forge/MotionMatch.hpp"
#include "forge/PoseLimits.hpp"
#include "forge/Retarget.hpp"
#include "forge/SkinRelax.hpp"
#include <cstdlib>
#include "forge/MotionPhysics.hpp"
#include "forge/Recipe.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace forge;
namespace fs = std::filesystem;

static void check(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}
static const char* kMannequin = R"(
    torso = transform(box([42cm, 60cm, 24cm], bevel: 2cm, material: "dark_oak"), translation: [0m, 124cm, 0m])
    head = transform(box([20cm, 24cm, 20cm], bevel: 2cm, material: "dark_oak"), translation: [0m, 166cm, 0m])
    arm_l = transform(box([70cm, 12cm, 12cm], bevel: 8mm, material: "dark_oak"), translation: [51cm, 142cm, 0m])
    arm_r = transform(box([70cm, 12cm, 12cm], bevel: 8mm, material: "dark_oak"), translation: [-51cm, 142cm, 0m])
    leg_l = ground(transform(box([16cm, 94cm, 16cm], bevel: 8mm, material: "iron"), translation: [12cm, 0m, 0m]))
    leg_r = ground(transform(box([16cm, 94cm, 16cm], bevel: 8mm, material: "iron"), translation: [-12cm, 0m, 0m]))
    rigged = auto_rig(union(torso, head, arm_l, arm_r, leg_l, leg_r), archetype: "humanoid", height: 180cm)
)";
static size_t joint(const RiggedModel& rig, const std::string& name) {
    for (size_t j = 0; j < rig.joints.size(); ++j)
        if (rig.joints[j].name == name)
            return j;
    throw std::runtime_error("missing joint " + name);
}
static Vec3 at(const RiggedModel& rig, const RigAnimationFrame& frame, size_t j) {
    auto world = computeRigWorldMatrices(rig, frame.localRotations, frame.rootTranslation);
    return {world[j][12], world[j][13], world[j][14]};
}
static double gap(Vec3 a, Vec3 b) { return std::hypot(a.x - b.x, a.y - b.y, a.z - b.z); }
static const Vec3 kLeft{0.12, 0.125, 0}, kRight{-0.12, 0.125, 0};

static void keysAndPosing(const RiggedModel& rig) {
    const size_t lf = joint(rig, "LeftFoot"), rf = joint(rig, "RightFoot"), lh = joint(rig, "LeftHand");
    PoseKey stand, crouch, reachOut, rise;
    stand.reach = {{"LeftFoot", kLeft}, {"RightFoot", kRight}};
    crouch = stand;
    crouch.timeSeconds = 0.5;
    crouch.rootOffset = {0, -0.3, 0};
    crouch.balance = true;
    reachOut = stand;
    reachOut.timeSeconds = 1.0;
    reachOut.reach["LeftHand"] = {0.35, 0.9, -0.45};
    reachOut.lookAt = Vec3{0.35, 0.9, -0.45};
    rise = stand;
    rise.timeSeconds = 1.5;
    auto result = animateKeys(rig, {stand, crouch, reachOut, rise});
    const auto& clip = result.clip;
    check(result.report.valid && clip.frames.size() == 46 && result.report.kind == "animate",
          "keyed clip is missing frames or failed its reach: " + result.report.details.dump());
    for (const auto& frame : clip.frames)
        check(gap(at(rig, frame, lf), kLeft) < 1e-3 && gap(at(rig, frame, rf), kRight) < 1e-3,
              "a foot held by neighbouring keys moved between them");
    check(gap(at(rig, clip.frames[30], lh), {0.35, 0.9, -0.45}) < 1e-3, "hand missed its target");
    check(clip.frames[15].rootTranslation.y < clip.frames[0].rootTranslation.y - 0.25,
          "crouch did not lower the hips");
    auto bodies = rigMassBodies(rig);
    Vec3 com = rigCenterOfMass(rig, bodies, clip.frames[15]);
    check(std::hypot(com.x, com.z) < 2e-3, "balanced key left the weight off the feet");

    // A target beyond the arm pulls the hips toward it.
    PoseKey far = stand;
    far.timeSeconds = 0.5;
    far.reach = {{"LeftHand", {0.3, 0.25, -0.5}}};
    auto pulled = animateKeys(rig, {stand, far});
    check(pulled.report.valid && gap(at(rig, pulled.clip.frames.back(), lh), {0.3, 0.25, -0.5}) < 1e-3 &&
              pulled.clip.frames.back().rootTranslation.y < clip.frames[0].rootTranslation.y - 0.05,
          "the root did not follow an out-of-reach hand");

    // A tween sits between its neighbours; past 1 it overshoots the later key.
    PoseKey a, b, mid, over;
    b.timeSeconds = 1.0;
    b.rootOffset = {0.4, 0, 0};
    mid.timeSeconds = 0.5;
    mid.tween = 0.25;
    mid.ease = "linear";
    a.ease = "linear";
    auto tweened = animateKeys(rig, {a, mid, b});
    double x0 = tweened.clip.frames[0].rootTranslation.x;
    check(std::abs(tweened.clip.frames[15].rootTranslation.x - x0 - 0.1) < 1e-6,
          "tween 0.25 is not a quarter of the way");
    over = mid;
    over.tween = 1.2;
    auto past = animateKeys(rig, {a, over, b});
    check(std::abs(past.clip.frames[15].rootTranslation.x - x0 - 0.48) < 1e-6, "tween did not overshoot");
    PoseKey held = a;
    held.ease = "hold";
    auto stepped = animateKeys(rig, {held, b});
    check(stepped.clip.frames[20].rootTranslation.x == x0 &&
              std::abs(stepped.clip.frames.back().rootTranslation.x - x0 - 0.4) < 1e-9,
          "hold did not wait for the next key");

    auto expectThrow = [&](std::vector<PoseKey> keys, const char* what) {
        try {
            animateKeys(rig, keys);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error(what);
    };
    expectThrow({stand}, "one key was accepted");
    PoseKey unknown = b;
    unknown.reach = {{"Tail", {0, 0, 0}}};
    expectThrow({a, unknown}, "an unknown reach joint was accepted");
    PoseKey shallow = b;
    shallow.reach = {{"Spine", {0, 1, 0}}};
    expectThrow({a, shallow}, "a reach joint without two bones above it was accepted");
    expectThrow({b, a}, "decreasing key times were accepted");
    PoseKey edge = b;
    edge.tween = 0.5;
    expectThrow({a, edge}, "a tween as the last key was accepted");
}

// A one-layer network that returns known joints unchanged and the stored mean pose for
// the rest, written in the trained file format.
static std::string writeModel(const fs::path& path, const std::vector<Vec3>& meanPose, bool truncate = false) {
    const std::vector<std::string> names{"pelvis", "chest", "neck", "head", "clavicle_l", "upperarm_l",
        "lowerarm_l", "hand_l", "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r", "thigh_l", "calf_l",
        "foot_l", "ball_l", "thigh_r", "calf_r", "foot_r", "ball_r"};
    nlohmann::json header{{"format", "forge.pose_model/1"}, {"activation", "relu"}, {"joints", names},
                          {"layers", {{80, 60}}}, {"report", {{"note", "test"}}}};
    std::vector<float> mean, deviation(60, 0.5f);
    for (const auto& p : meanPose)
        for (double v : {p.x, p.y, p.z})
            mean.push_back(float(v));
    header["mean"] = mean;
    header["std"] = deviation;
    std::string text = header.dump();
    std::vector<float> weights(60 * 80, 0.0f), bias(60, 0.0f);
    for (size_t i = 0; i < 60; ++i)
        weights[i * 80 + i] = 1.0f;
    std::ofstream out(path, std::ios::binary);
    uint32_t size = uint32_t(text.size());
    out.write("FPOSE001", 8);
    out.write(reinterpret_cast<const char*>(&size), 4);
    out.write(text.data(), std::streamsize(text.size()));
    out.write(reinterpret_cast<const char*>(weights.data()), std::streamsize((truncate ? 100 : weights.size()) * 4));
    if (!truncate)
        out.write(reinterpret_cast<const char*>(bias.data()), std::streamsize(bias.size() * 4));
    return path.string();
}

static void learnedPose(const RiggedModel& rig, const fs::path& dir) {
    // A crouched mean pose in leg lengths: hips low, knees forward, hands in front.
    const double leg = 0.793;
    std::vector<Vec3> crouch{{0, .62, 0}, {0, 1.0, -.1}, {0, 1.2, -.15}, {0, 1.35, -.18},
        {.09, 1.1, -.12}, {.25, 1.1, -.12}, {.3, .82, -.2}, {.3, .7, -.42},
        {-.09, 1.1, -.12}, {-.25, 1.1, -.12}, {-.3, .82, -.2}, {-.3, .7, -.42},
        {.12, .58, 0}, {.13, .3, -.28}, {.12, .125, 0}, {.12, .02, -.12},
        {-.12, .58, 0}, {-.13, .3, -.28}, {-.12, .125, 0}, {-.12, .02, -.12}};
    for (auto& p : crouch)
        p = {p.x / leg, p.y / leg, p.z / leg};
    PoseModel model = loadPoseModel(writeModel(dir / "crouch.fpm", crouch));
    check(model.joints.size() == 20 && model.layers.size() == 1 && model.report.at("note") == "test",
          "pose model header was not read");
    std::vector<Vec3> input(20);
    std::vector<uint8_t> known(20, 0);
    input[7] = {1.5, 0.25, -2.0};
    known[7] = 1;
    auto full = completePose(model, input, known);
    check(std::abs(full[7].x - 1.5) < 1e-5 && std::abs(full[7].z + 2.0) < 1e-5 &&
              std::abs(full[0].y - crouch[0].y) < 1e-6 && std::abs(full[13].z - crouch[13].z) < 1e-6,
          "pose model forward pass is wrong");

    PoseKey stand, reach;
    stand.reach = {{"LeftFoot", kLeft}, {"RightFoot", kRight}};
    reach = stand;
    reach.timeSeconds = 0.5;
    reach.reach["LeftHand"] = {0.3, 0.75, -0.4};
    AnimateOptions manual, learned;
    learned.poseModel = &model;
    auto plain = animateKeys(rig, {stand, reach}, manual);
    auto guided = animateKeys(rig, {stand, reach}, learned);
    const size_t lh = joint(rig, "LeftHand"), lf = joint(rig, "LeftFoot"), knee = joint(rig, "LeftLeg");
    check(guided.report.valid && guided.report.details.at("pose_model") == true &&
              gap(at(rig, guided.clip.frames.back(), lh), {0.3, 0.75, -0.4}) < 1e-3 &&
              gap(at(rig, guided.clip.frames.back(), lf), kLeft) < 1e-3,
          "learned pose missed its exact targets: " + guided.report.details.dump());
    // The network's crouch lowers the hips and sends the knees forward; the rules alone do not.
    check(std::abs(guided.clip.frames.back().rootTranslation.y - (0.62 + 0.0)) < 0.06 &&
              guided.clip.frames.back().rootTranslation.y < plain.clip.frames.back().rootTranslation.y - 0.05,
          "the learned hip height was not used: " +
              std::to_string(guided.clip.frames.back().rootTranslation.y) + " vs " +
              std::to_string(plain.clip.frames.back().rootTranslation.y));
    // The arm with no target takes the network's pose instead of staying in the rest pose.
    const size_t rh = joint(rig, "RightHand");
    (void)knee;
    check(at(rig, guided.clip.frames.back(), rh).y < 0.95 && at(rig, guided.clip.frames.back(), rh).z < -0.2 &&
              at(rig, plain.clip.frames.back(), rh).y > 1.0,
          "the learned pose of the free arm was not used");
    PoseKey fixed = reach;
    fixed.rootGiven = true;
    auto pinned = animateKeys(rig, {stand, fixed}, learned);
    check(pinned.clip.frames.back().rootTranslation.y > guided.clip.frames.back().rootTranslation.y + 0.05,
          "a key with its own root was moved by the network");
    PoseKey byRules = reach;
    byRules.manual = true;
    auto skipped = animateKeys(rig, {stand, byRules}, learned);
    check(gap(at(rig, skipped.clip.frames.back(), rh), at(rig, plain.clip.frames.back(), rh)) < 1e-6 &&
              std::abs(skipped.clip.frames.back().rootTranslation.y - plain.clip.frames.back().rootTranslation.y) < 1e-9,
          "a manual key was posed by the network");
    bool rejected = false;
    try {
        loadPoseModel(writeModel(dir / "short.fpm", crouch, true));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "a truncated pose model was accepted");
}

// The shipped network must give the same answers here as it did in training.
static void shippedModel(const RiggedModel& rig, const fs::path& models) {
    PoseModel model = loadPoseModel((models / "pose-open.fpm").string());
    std::ifstream in(models / "pose-open.check.json");
    nlohmann::json reference = nlohmann::json::parse(in);
    for (size_t row = 0; row < reference.at("input").size(); ++row) {
        std::vector<Vec3> input;
        std::vector<uint8_t> known;
        for (size_t j = 0; j < model.joints.size(); ++j) {
            const auto& p = reference["input"][row][j];
            input.push_back({p[0], p[1], p[2]});
            known.push_back(reference["mask"][row][j].get<double>() > 0.5);
        }
        auto out = completePose(model, input, known);
        for (size_t j = 0; j < out.size(); ++j) {
            const auto& p = reference["output"][row][j];
            check(gap(out[j], {p[0], p[1], p[2]}) < 2e-4, "shipped pose model disagrees with training");
        }
    }
    // Feet on the floor and one hand low in front: the body should fold toward it.
    PoseKey stand, pick;
    stand.reach = {{"LeftFoot", kLeft}, {"RightFoot", kRight}};
    pick = stand;
    pick.timeSeconds = 0.6;
    pick.reach["RightHand"] = {-0.15, 0.35, -0.4};
    AnimateOptions options;
    options.poseModel = &model;
    auto result = animateKeys(rig, {stand, pick}, options);
    const auto& last = result.clip.frames.back();
    check(result.report.valid && gap(at(rig, last, joint(rig, "RightHand")), {-0.15, 0.35, -0.4}) < 1e-3 &&
              gap(at(rig, last, joint(rig, "LeftFoot")), kLeft) < 1e-3,
          "shipped model pose missed its targets: " + result.report.details.dump());
    check(at(rig, last, joint(rig, "Head")).y < 1.45 && at(rig, last, joint(rig, "Head")).z < -0.1,
          "reaching low did not bring the head down and forward");
    check(at(rig, last, joint(rig, "LeftHand")).y < 1.25, "the free arm stayed in the rest pose");
}

// Purchased FBX clips are never stored with the tests. Set FORGE_TEST_FBX to one of them
// to check a real file; the error paths run everywhere.
static void fbxMotion(const RiggedModel& rig, const fs::path& dir) {
    check(isFBXPath("a/B.FBX") && !isFBXPath("a/b.glb") && motionSourceAsGLB("walk.glb") == "walk.glb",
          "FBX paths are not recognised");
    std::ofstream(dir / "broken.fbx") << "this is not an FBX file";
    for (const std::string& bad : {(dir / "broken.fbx").string(), (dir / "missing.fbx").string()}) {
        bool rejected = false;
        try {
            convertFBXMotionToGLB(bad, (dir / "out.glb").string());
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected && !fs::exists(dir / "out.glb"), "a bad FBX was converted");
    }
    const char* sample = std::getenv("FORGE_TEST_FBX");
    if (!sample || !*sample)
        return;
    auto info = convertFBXMotionToGLB(sample, (dir / "sample.glb").string());
    check(info.at("frames").get<int>() >= 2 && info.at("nodes").get<int>() >= 15 &&
              info.at("duration_s").get<double>() > 0,
          "sample FBX converted to an empty clip: " + info.dump());
    auto moved = retargetAnimation(rig, sample);
    check(moved.quality.mappedHumanoidBones >= 15 && moved.clip.frames.size() >= 2,
          "sample FBX did not map onto the humanoid rig");
    double travel = 0;
    const size_t hand = joint(rig, "RightHand");
    for (size_t f = 1; f < moved.clip.frames.size(); ++f)
        travel += gap(at(rig, moved.clip.frames[f], hand), at(rig, moved.clip.frames[f - 1], hand));
    check(travel > 0.05, "retargeted FBX clip does not move");
    std::cout << "checked " << sample << ": " << info.dump() << std::endl;
}

static void holdsProp(const RiggedModel& rig) {
    const size_t rh = joint(rig, "RightHand");
    // Both hands come together in front of the chest, then the right arm swings out.
    PoseKey start, ready, swing;
    start.reach = {{"LeftFoot", kLeft}, {"RightFoot", kRight}};
    ready = start;
    ready.timeSeconds = 0.4;
    ready.reach["RightHand"] = {-0.08, 1.15, -0.36};
    ready.reach["LeftHand"] = {0.10, 1.10, -0.30};
    swing = ready;
    swing.timeSeconds = 0.9;
    swing.reach["RightHand"] = {-0.35, 1.45, -0.30};
    swing.reach.erase("LeftHand");
    auto clip = animateKeys(rig, {start, ready, swing}).clip;
    Mesh staff = transformed(box({0.03, 0.03, 0.9}), {0, 0, 0.3});

    auto held = holdProp(rig, clip, staff);
    const auto& d = held.report.details;
    check(held.report.kind == "hold" && held.rig.joints.size() == rig.joints.size() + 1 &&
              held.rig.joints.back().name == "HeldProp" && held.rig.joints.back().parent == int(rh) &&
              held.rig.mesh.positions.size() == rig.mesh.positions.size() + staff.positions.size() &&
              held.rig.skinJoints.size() == held.rig.mesh.positions.size(),
          "the prop was not added to the rig: " + d.dump());
    check(std::abs(d.at("prop_length_m").get<double>() - 0.9) < 1e-6, "prop length was misread");
    const size_t propJoint = held.rig.joints.size() - 1;
    const double carried = gap(at(held.rig, held.clip.frames[0], propJoint), at(held.rig, held.clip.frames[0], rh));
    check(carried < 0.2, "the prop is not in the hand");
    double travel = 0;
    for (size_t f = 1; f < held.clip.frames.size(); ++f) {
        check(std::abs(gap(at(held.rig, held.clip.frames[f], propJoint), at(held.rig, held.clip.frames[f], rh)) - carried) < 1e-4,
              "the prop drifted in the hand");
        travel += gap(at(held.rig, held.clip.frames[f], propJoint), at(held.rig, held.clip.frames[f - 1], propJoint));
    }
    check(travel > 0.3, "the prop did not follow the swing");
    // The prop's skin moves with it.
    Asset first = evaluateRigPose(held.rig, held.clip.frames.front().localRotations, held.clip.frames.front().rootTranslation);
    Asset last = evaluateRigPose(held.rig, held.clip.frames.back().localRotations, held.clip.frames.back().rootTranslation);
    check(gap(first.mesh.positions.back(), last.mesh.positions.back()) > 0.2, "the prop's mesh stayed behind");

    // A textured character keeps one colour per vertex once the prop is added.
    RiggedModel painted = rig;
    painted.mesh.vertexColors.assign(painted.mesh.positions.size(), {0.2f, 0.3f, 0.4f});
    auto colourful = holdProp(painted, clip, staff);
    check(colourful.rig.mesh.vertexColors.size() == colourful.rig.mesh.positions.size() &&
              colourful.rig.mesh.vertexColors.front()[2] == 0.4f && held.rig.mesh.vertexColors.empty(),
          "vertex colours were not extended for the prop");
    Asset posedColour = evaluateRigPose(colourful.rig, colourful.clip.frames.front().localRotations,
                                        colourful.clip.frames.front().rootTranslation);
    check(posedColour.mesh.vertexColors.size() == posedColour.mesh.positions.size(),
          "posing dropped the vertex colours");
    check(sampleBaseColorAtVertices(SourceTexturedMesh{}).empty(), "an untextured surface produced colours");

    HoldOptions both;
    both.support = true;
    both.supportOffset = -0.12;
    both.lock = false;
    auto loose = holdProp(rig, clip, staff, both);
    both.lock = true;
    auto locked = holdProp(rig, clip, staff, both);
    check(loose.report.details.at("max_support_gap_m").get<double>() > 0.1 &&
              locked.report.details.at("max_support_gap_m").get<double>() <
                  loose.report.details.at("max_support_gap_m").get<double>() * 0.5 &&
              locked.report.details.at("max_support_gap_before_m").get<double>() > 0.1,
          "locking the other hand did not close the gap: " + locked.report.details.dump());
    for (int kind = 0; kind < 3; ++kind) {
        HoldOptions bad;
        Mesh prop = staff;
        if (kind == 0)
            bad.hand = "both";
        if (kind == 1)
            bad.curl = 3;
        if (kind == 2)
            prop = Mesh{};
        bool rejected = false;
        try {
            holdProp(rig, clip, prop, bad);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "an invalid hold was accepted");
    }
}

static RigAnimationClip standing(const RiggedModel& rig, int frames);

static void poseLimits(const RiggedModel& rig) {
    auto still = standing(rig, 6);
    auto rest = checkPoseLimits(rig, still);
    check(rest.valid && rest.worstOverDegrees == 0 && rest.measures > 40 && rest.findings.empty(),
          "the rest pose was reported outside its joint ranges: " + poseLimitsToJSON(rest).dump());
    auto turned = [&](const char* name, Vec3 axis, double degrees) {
        auto clip = still;
        const size_t j = joint(rig, name);
        const double h = degrees * 3.141592653589793 / 360.0;
        std::array<float, 4> q{float(axis.x * std::sin(h)), float(axis.y * std::sin(h)), float(axis.z * std::sin(h)),
                               float(std::cos(h))};
        clip.frames[3].localRotations[j] = q;
        return checkPoseLimits(rig, clip);
    };
    // A knee folds one way only: the same angle is fine one way and a fault the other.
    auto folded = turned("LeftLeg", {1, 0, 0}, 40), reversed = turned("LeftLeg", {1, 0, 0}, -40);
    if (!folded.valid)
        std::swap(folded, reversed);
    check(folded.valid, "a normally bent knee was reported as a fault: " + poseLimitsToJSON(folded).dump());
    check(!reversed.valid && reversed.findings.front().motion == "knee bent backwards" &&
              reversed.findings.front().joint == "LeftLeg" && std::abs(reversed.findings.front().over - 40) < 1.0 &&
              reversed.findings.front().frame == 3 && reversed.framesOver == 1,
          "a knee bent backwards was not caught: " + poseLimitsToJSON(reversed).dump());
    auto elbow = turned("LeftForeArm", {0, 1, 0}, 175);
    check(!elbow.valid && elbow.findings.front().motion == "elbow flexion" && elbow.findings.front().over > 5 && elbow.findings.front().over < 16,
          "an over-folded elbow was not caught: " + poseLimitsToJSON(elbow).dump());
    auto hipA = turned("LeftUpLeg", {1, 0, 0}, 150), hipB = turned("LeftUpLeg", {1, 0, 0}, -150);
    check(!hipA.valid && !hipB.valid && std::min(hipA.worstOverDegrees, hipB.worstOverDegrees) > 25 &&
              std::max(hipA.worstOverDegrees, hipB.worstOverDegrees) > 100,
          "an impossible hip angle was not caught");
    check(turned("LeftUpLeg", {1, 0, 0}, 60).valid != turned("LeftUpLeg", {1, 0, 0}, -60).valid,
          "hip flexion and extension were given the same range");
    auto spine = turned("Spine", {1, 0, 0}, 130);
    check(!spine.valid, "a spine folded 130 degrees was accepted");
    RiggedModel plain;
    plain.joints.resize(2);
    plain.joints[1].parent = 0;
    bool rejected = false;
    try {
        checkPoseLimits(plain, RigAnimationClip{"x", 1, {{0, {}, {{0, 0, 0, 1}, {0, 0, 0, 1}}}}});
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "a rig without a humanoid mapping was accepted");
}

static std::vector<Vec3> worldPoints(const RiggedModel& rig, const RigAnimationFrame& frame) {
    std::vector<Vec3> out;
    for (const auto& m : computeRigWorldMatrices(rig, frame.localRotations, frame.rootTranslation))
        out.push_back({m[12], m[13], m[14]});
    return out;
}
static double bendDegrees(Vec3 a, Vec3 b, Vec3 c) { // 0 is a straight limb
    const Vec3 u{b.x - a.x, b.y - a.y, b.z - a.z}, v{c.x - b.x, c.y - b.y, c.z - b.z};
    const double d = (u.x * v.x + u.y * v.y + u.z * v.z) /
                     std::sqrt((u.x * u.x + u.y * u.y + u.z * u.z) * (v.x * v.x + v.y * v.y + v.z * v.z));
    return std::acos(std::clamp(d, -1.0, 1.0)) * 180.0 / 3.141592653589793;
}

// Knees and elbows: body-relative bends, hints, soft stretch and shared twist.
static void limbHandling(const RiggedModel& rig) {
    const auto rest = worldPoints(rig, standing(rig, 2).frames[0]);
    const size_t lf = joint(rig, "LeftFoot"), rf = joint(rig, "RightFoot"), lh = joint(rig, "LeftHand"),
                 le = joint(rig, "LeftForeArm"), ls = joint(rig, "LeftArm"), lk = joint(rig, "LeftLeg"),
                 lu = joint(rig, "LeftUpLeg");
    const Vec3 rootRest = rig.joints[rigMotionRoot(rig)].localTranslation;
    // A crouch facing the other way: the knees must still fold to the body's own front.
    for (double yaw : {0.0, 180.0, 90.0}) {
        const double a = yaw * 3.141592653589793 / 180.0;
        auto turned = [&](Vec3 p) {
            const double x = p.x - rootRest.x, z = p.z - rootRest.z;
            return Vec3{rootRest.x + x * std::cos(a) + z * std::sin(a), p.y, rootRest.z - x * std::sin(a) + z * std::cos(a)};
        };
        PoseKey a0, a1;
        a1.timeSeconds = 0.5;
        for (PoseKey* key : {&a0, &a1}) {
            key->rootRotationDeg = {0, yaw, 0};
            key->reach["LeftFoot"] = turned(rest[lf]);
            key->reach["RightFoot"] = turned(rest[rf]);
        }
        a1.rootOffset = {0, -0.28, 0};
        auto crouch = animateKeys(rig, {a0, a1});
        const auto low = worldPoints(rig, crouch.clip.frames.back());
        check(bendDegrees(low[lu], low[lk], low[lf]) > 40, "the crouch did not bend the knees");
        const auto limits = checkPoseLimits(rig, crouch.clip);
        check(limits.valid, "a crouch turned " + std::to_string(int(yaw)) + " degrees bent a knee the wrong way: " +
                                poseLimitsToJSON(limits).dump());
    }
    // A hint chooses where the elbow goes without moving the hand.
    const Vec3 shoulder = rest[ls];
    const double armLength = std::sqrt(std::pow(rest[le].x - rest[ls].x, 2) + std::pow(rest[le].y - rest[ls].y, 2) +
                                       std::pow(rest[le].z - rest[ls].z, 2)) +
                             std::sqrt(std::pow(rest[lh].x - rest[le].x, 2) + std::pow(rest[lh].y - rest[le].y, 2) +
                                       std::pow(rest[lh].z - rest[le].z, 2));
    const Vec3 outward{rest[lh].x - shoulder.x > 0 ? 1.0 : -1.0, 0, 0};
    const Vec3 near{shoulder.x + outward.x * armLength * 0.6, shoulder.y, shoulder.z};
    auto elbowWith = [&](std::optional<Vec3> hint) {
        PoseKey k0, k1;
        k1.timeSeconds = 0.3;
        k1.reach["LeftHand"] = near;
        k1.rootGiven = true;
        if (hint)
            k1.hint["LeftHand"] = *hint;
        auto result = animateKeys(rig, {k0, k1});
        const auto p = worldPoints(rig, result.clip.frames.back());
        check(std::hypot(p[lh].x - near.x, p[lh].y - near.y, p[lh].z - near.z) < 2e-3, "a hinted reach missed its target");
        return p[le];
    };
    const Vec3 up = elbowWith(Vec3{near.x, shoulder.y + 1.0, shoulder.z}), down = elbowWith(Vec3{near.x, shoulder.y - 1.0, shoulder.z});
    check(up.y > shoulder.y + 0.05 && down.y < shoulder.y - 0.05, "elbow hints did not steer the elbow");
    bool refused = false;
    try {
        PoseKey k0, k1;
        k1.timeSeconds = 0.3;
        k1.hint["LeftHand"] = near;
        animateKeys(rig, {k0, k1});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "a hint without a reach target was accepted");
    // Soft stretch: near full reach the arm keeps some bend and the body gives sooner.
    const Vec3 far{shoulder.x + outward.x * armLength * 0.985, shoulder.y, shoulder.z};
    auto stretch = [&](double soft) {
        PoseKey k0, k1;
        k1.timeSeconds = 0.3;
        k1.reach["LeftHand"] = far;
        k1.soft = soft;
        auto result = animateKeys(rig, {k0, k1});
        const auto p = worldPoints(rig, result.clip.frames.back());
        check(std::hypot(p[lh].x - far.x, p[lh].y - far.y, p[lh].z - far.z) < 2e-3, "a far reach missed its target");
        return std::make_pair(bendDegrees(p[ls], p[le], p[lh]),
                              std::hypot(result.clip.frames.back().rootTranslation.x - rootRest.x,
                                         result.clip.frames.back().rootTranslation.z - rootRest.z));
    };
    const auto hard = stretch(0), soft = stretch(0.1);
    check(soft.first > hard.first + 8 && soft.second > hard.second + 0.01,
          "soft stretch did not keep the elbow bent: " + std::to_string(hard.first) + " vs " + std::to_string(soft.first));
    // Twist: the forearm takes half of the hand's spin and the hand does not move.
    auto clip = standing(rig, 6);
    const Vec3 bone = rig.joints[lh].localTranslation;
    const double boneLength = std::sqrt(bone.x * bone.x + bone.y * bone.y + bone.z * bone.z), h = 80.0 * 3.141592653589793 / 360.0;
    const std::array<float, 4> spin{float(bone.x / boneLength * std::sin(h)), float(bone.y / boneLength * std::sin(h)),
                                    float(bone.z / boneLength * std::sin(h)), float(std::cos(h))};
    auto times = [](const std::array<float, 4>& a, const std::array<float, 4>& b) {
        return std::array<float, 4>{a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
                                    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                                    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
                                    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
    };
    clip.frames[3].localRotations[lh] = times(spin, clip.frames[3].localRotations[lh]);
    auto shared = spreadTwist(rig, clip);
    const auto& d = shared.report.details;
    check(std::abs(d.at("max_twist_before_deg").get<double>() - 80) < 0.5 &&
              std::abs(d.at("max_twist_after_deg").get<double>() - 40) < 0.5,
          "twist was not measured and halved: " + d.dump());
    const auto before = computeRigWorldMatrices(rig, clip.frames[3].localRotations, clip.frames[3].rootTranslation);
    const auto after = computeRigWorldMatrices(rig, shared.clip.frames[3].localRotations, shared.clip.frames[3].rootTranslation);
    double handMoved = 0, forearmTurned = 0;
    for (size_t k = 0; k < 16; ++k) {
        handMoved = std::max(handMoved, double(std::abs(before[lh][k] - after[lh][k])));
        forearmTurned = std::max(forearmTurned, double(std::abs(before[le][k] - after[le][k])));
    }
    check(handMoved < 1e-4 && forearmTurned > 0.2, "sharing twist moved the hand or left the forearm alone");
    for (size_t k = 0; k < 4; ++k)
        check(std::abs(shared.clip.frames[1].localRotations[le][k] - clip.frames[1].localRotations[le][k]) < 1e-6,
              "an untwisted frame was changed");
}

// An arm swung into the body is moved out sideways; a clear pose is left alone.
static void armsClear(const RiggedModel& rig) {
    const size_t arm = joint(rig, "LeftArm"), hand = joint(rig, "LeftHand"), other = joint(rig, "RightArm");
    auto clean = standing(rig, 12);
    auto untouched = keepArmsClear(rig, clean);
    check(untouched.report.valid && untouched.report.details.at("frames_overlapping_before").get<int>() == 0 &&
              untouched.report.details.at("max_push_m").get<double>() == 0,
          "a clear pose was reported as overlapping: " + untouched.report.details.dump());
    for (size_t k = 0; k < 4; ++k)
        check(untouched.clip.frames[5].localRotations[arm][k] == clean.frames[5].localRotations[arm][k],
              "a clear pose was changed");
    // Find the turn that swings the arm down against the body.
    RigAnimationClip swung;
    double lowest = 1e30;
    for (double sign : {-1.0, 1.0}) {
        auto clip = clean;
        for (size_t f = 3; f < 9; ++f) {
            const double h = sign * 97.0 * 3.141592653589793 / 360.0;
            clip.frames[f].localRotations[arm] = {0, 0, float(std::sin(h)), float(std::cos(h))};
        }
        const double y = worldPoints(rig, clip.frames[5])[hand].y;
        if (y < lowest)
            lowest = y, swung = clip;
    }
    auto before = keepArmsClear(rig, swung);
    const auto& d = before.report.details;
    check(d.at("max_overlap_before_m").get<double>() > 0.01 && d.at("frames_overlapping_before").get<int>() >= 6,
          "an arm inside the body was not measured: " + d.dump());
    check(before.report.valid && d.at("max_overlap_after_m").get<double>() <= 0.01 && d.at("max_push_m").get<double>() > 0.01,
          "an arm inside the body was not moved out: " + d.dump());
    for (size_t k = 0; k < 4; ++k)
        check(std::abs(before.clip.frames[5].localRotations[other][k] - swung.frames[5].localRotations[other][k]) < 1e-6,
              "the arm that was clear was moved");
    check(std::abs(worldPoints(rig, before.clip.frames[5])[hand].x) > std::abs(worldPoints(rig, swung.frames[5])[hand].x) + 0.01,
          "the hand did not move away from the body");
    check(keepArmsClear(rig, before.clip).report.details.at("max_push_m").get<double>() < 0.005,
          "a cleared clip was pushed again");
}

// Baking clips into textures for crowds: what an engine decodes must match the skinned character.
static void crowdBaking(const RiggedModel& rig, const std::string& dir) {
    const size_t arm = joint(rig, "LeftArm");
    auto wave = standing(rig, 31); // one second, ends where it starts, travels 1.5 m
    for (size_t f = 0; f < wave.frames.size(); ++f) {
        const double h = 0.4 * std::sin(double(f) / 30.0 * 2 * 3.141592653589793) / 2;
        wave.frames[f].localRotations[arm] = {0, 0, float(std::sin(h)), float(std::cos(h))};
        wave.frames[f].rootTranslation.z += float(1.5 * double(f) / 30.0);
    }
    auto drop = standing(rig, 16); // half a second, ends somewhere else
    for (size_t f = 0; f < drop.frames.size(); ++f)
        drop.frames[f].rootTranslation.y -= float(0.3 * double(f) / 15.0);
    CrowdBakeOptions options;
    options.name = "unit";
    options.fps = 10;
    options.maxTriangles = 100000; // keep every vertex so the comparison is exact
    const CrowdBake bake = bakeCrowd(rig, {{"wave", &wave}, {"drop", &drop}}, options);
    const auto& m = bake.manifest;
    check(bake.report.valid && bake.report.value < 1e-4 && bake.clips.size() == 2 && bake.clips[0].loop &&
              !bake.clips[1].loop && bake.clips[0].frames == 10 && bake.clips[1].frames == 6 && bake.clips[1].start == 10,
          "the crowd bake has the wrong clips: " + m.dump());
    check(std::abs(m["clips"][0]["speed_m_per_s"].get<double>() - 1.5) < 1e-3 &&
              m["clips"][1]["speed_m_per_s"].get<double>() < 1e-6,
          "travel was not taken out and reported");
    // Frame 2 of the wave is 0.2 seconds in: compare with the character skinned directly, travel removed.
    const size_t width = m["texture"]["width"], rows = m["texture"]["rows_per_frame"];
    const Asset direct = evaluateRigPose(rig, wave.frames[6].localRotations, wave.frames[6].rootTranslation);
    double floor = 1e30;
    for (const auto& p : rig.mesh.positions)
        floor = std::min(floor, p.y);
    check(bake.mesh.positions.size() == m["vertices"].get<size_t>() && bake.frames.size() == 16, "the bake lost frames");
    // Read the raw float texture and the raw mesh back from their bytes, as an engine would.
    const auto& raw = bake.files.at("unit.positions.f32");
    const auto& meshRaw = bake.files.at("unit.mesh.bin");
    check(raw.size() == width * m["texture"]["height"].get<size_t>() * 16, "the float texture has the wrong size");
    const size_t uvOffset = m["mesh_raw_layout"]["uv1"]["offset"], restOffset = m["mesh_raw_layout"]["positions"]["offset"];
    double worst = 0, moved = 0;
    for (size_t v = 0; v < bake.mesh.positions.size(); ++v) {
        float uv[2], rest[3], texel[4];
        std::memcpy(uv, &meshRaw[uvOffset + v * 8], 8);
        std::memcpy(rest, &meshRaw[restOffset + v * 12], 12);
        const size_t column = size_t(uv[0] * float(width)), row = size_t(uv[1] * m["texture"]["height"].get<float>()) + 2 * rows;
        std::memcpy(texel, &raw[(row * width + column) * 16], 16);
        // Find this vertex in the source mesh by its rest position. Two parts can meet at
        // one point with different skinning, so accept whichever source vertex there agrees.
        double agreement = 1e30;
        for (size_t s = 0; s < rig.mesh.positions.size(); ++s) {
            const Vec3 p = rig.mesh.positions[s];
            if (std::hypot(p.x - rest[0], p.y - floor - rest[1], p.z - rest[2]) > 1e-5)
                continue;
            const Vec3 want = direct.mesh.positions[s];
            agreement = std::min(agreement, std::hypot(want.x - texel[0], want.y - floor - texel[1], want.z - 0.3 - texel[2]));
        }
        worst = std::max(worst, agreement);
        worst = std::max(worst, std::hypot(bake.frames[2][v].x - texel[0], bake.frames[2][v].y - texel[1], bake.frames[2][v].z - texel[2]));
        moved = std::max(moved, double(std::hypot(texel[0] - rest[0], texel[1] - rest[1], texel[2] - rest[2])));
    }
    check(worst < 2e-4, "the baked texture does not match the skinned character: " + std::to_string(worst));
    check(moved > 0.05, "the baked frame did not move from the rest pose");
    // 16-bit PNG: signature, size and bit depth.
    const auto& image = bake.files.at("unit.positions.png");
    check(image.size() > 60 && image[1] == 'P' && image[24] == 16 && image[25] == 6 &&
              ((size_t(image[18]) << 8) | image[19]) == width,
          "the position image is not a 16-bit RGBA PNG of the stated width");
    const auto& glb = bake.files.at("unit.glb");
    check(glb.size() > 100 && glb[0] == 'g' && glb[1] == 'l' && std::string(glb.begin() + 20, glb.begin() + 4000).find("TEXCOORD_1") != std::string::npos,
          "the model file has no second texture coordinate");
    // A triangle budget is honoured and the playback mesh follows the timeline.
    options.maxTriangles = 60;
    const CrowdBake small = bakeCrowd(rig, {{"wave", &wave}}, options);
    check(small.manifest["triangles"].get<size_t>() <= 75 && small.manifest["triangles"].get<size_t>() < m["triangles"].get<size_t>(),
          "the triangle budget was ignored: " + small.report.details.dump());
    check(crowdBakeAt(bake, 1.25).positions[0].y < crowdBakeAt(bake, 1.0).positions[0].y - 0.05, "playback does not follow the clips");
    writeCrowdBake(bake, dir + "/unit.crowd");
    check(std::filesystem::exists(dir + "/unit.crowd/unit.crowd.json") && std::filesystem::exists(dir + "/unit.crowd/unit.glb"),
          "the bake was not written");
    bool refused = false;
    try {
        bakeCrowd(rig, {}, options);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "a bake with no clips was accepted");
}

// A character package: what is written must reproduce the character, at the asked size.
static void characterPackaging(const RiggedModel& rig, const std::string& dir) {
    const size_t arm = joint(rig, "LeftArm"), nj = rig.joints.size();
    auto wave = standing(rig, 31); // one second, travels 1.2 m, ends 12 degrees off where it began
    for (size_t f = 0; f < wave.frames.size(); ++f) {
        const double h = (0.4 * std::sin(double(f) / 30.0 * 2 * 3.141592653589793) + 0.2 * double(f) / 30.0) / 2;
        wave.frames[f].localRotations[arm] = {0, 0, float(std::sin(h)), float(std::cos(h))};
        wave.frames[f].rootTranslation.z += float(1.2 * double(f) / 30.0);
    }
    auto drop = standing(rig, 16);
    for (size_t f = 0; f < drop.frames.size(); ++f)
        drop.frames[f].rootTranslation.y -= float(0.4 * double(f) / 15.0);
    double low = 1e30, high = -1e30;
    for (const auto& p : rig.mesh.positions)
        low = std::min(low, p.y), high = std::max(high, p.y);
    CharacterPackageOptions options;
    options.name = "hero";
    options.heightM = 2.0 * (high - low);
    const CharacterPackage package = packCharacter(rig, {{"wave", &wave, &rig}, {"drop", &drop, &rig}}, options);
    const auto& m = package.manifest;
    check(std::abs(m["height_m"].get<double>() - options.heightM) < 1e-6 && m["joints"].size() == nj && m["clips"].size() == 2,
          "the package has the wrong size or contents");
    check(m["clips"][0]["loop"].get<bool>() && !m["clips"][1]["loop"].get<bool>() &&
              std::abs(m["clips"][0]["speed_m_per_s"].get<double>() - 2.4) < 1e-3 && m["clips"][0]["travel_in_clip"].get<bool>(),
          "clips were described wrongly: " + m["clips"].dump());
    // The loop was closed: the last frame's arm matches the first.
    const auto& closed = package.clips[0];
    for (size_t k = 0; k < 4; ++k)
        check(std::abs(closed.frames.back().localRotations[arm][k] - closed.frames.front().localRotations[arm][k]) < 1e-5,
              "a loop was not closed");
    // Read the raw file as an importer would: the rest pose stands on the floor at twice the size.
    const auto& raw = package.files.at("hero.character.bin");
    const size_t at = m["raw_layout"]["positions"]["offset"], count = m["raw_layout"]["positions"]["count"];
    float lowest = 1e30f, highest = -1e30f;
    for (size_t v = 0; v < count; ++v) {
        float y;
        std::memcpy(&y, &raw[at + v * 12 + 4], 4);
        lowest = std::min(lowest, y), highest = std::max(highest, y);
    }
    check(std::abs(lowest) < 1e-5 && std::abs(double(highest) - options.heightM) < 1e-4, "the packaged model is not standing at the asked height");
    // The joint positions recorded for checking match the source clip, scaled and floored.
    const auto& sample = m["verify"][0];
    const size_t frame = sample["frame"];
    const auto direct = worldPoints(rig, wave.frames[frame]);
    double worst = 0;
    for (size_t j = 0; j < nj; ++j)
        worst = std::max({worst, std::abs(sample["joint_positions_xyz"][j * 3].get<double>() - direct[j].x * 2),
                          std::abs(sample["joint_positions_xyz"][j * 3 + 1].get<double>() - (direct[j].y - low) * 2),
                          std::abs(sample["joint_positions_xyz"][j * 3 + 2].get<double>() - direct[j].z * 2)});
    check(worst < 1e-4, "the packaged clip does not match the source: " + std::to_string(worst));
    // Rotations are stored joint by joint: read one back.
    const size_t rotations = m["clips"][0]["rotations_offset"], frames = m["clips"][0]["frames"];
    float q[4];
    std::memcpy(q, &raw[rotations + (arm * frames + 7) * 16], 16);
    for (size_t k = 0; k < 4; ++k)
        check(std::abs(q[k] - closed.frames[7].localRotations[arm][k]) < 1e-6, "a stored rotation is in the wrong place");
    const auto& glb = package.files.at("hero.glb");
    const std::string json(glb.begin() + 20, glb.begin() + 20 + long(*reinterpret_cast<const uint32_t*>(&glb[12])));
    check(glb[0] == 'g' && json.find("\"animations\"") != std::string::npos && json.find("JOINTS_0") != std::string::npos &&
              json.find("inverseBindMatrices") != std::string::npos && nlohmann::json::parse(json)["animations"].size() == 2,
          "the model file is missing its skin or clips");
    check(package.files.count("hero.palette.png") == 1 && m["parts"]["body_triangles"].get<size_t>() == 0 &&
              m["parts"]["painted_triangles"].get<size_t>() == rig.mesh.triangles.size() / 3,
          "an untextured character was not given a palette");
    // The same clip made on a copy of the rig at another size packages to the same result.
    RiggedModel big = rig;
    scaleRig(big, 1.5);
    auto bigWave = wave;
    for (auto& f : bigWave.frames)
        f.rootTranslation = {f.rootTranslation.x * 1.5, f.rootTranslation.y * 1.5, f.rootTranslation.z * 1.5};
    const CharacterPackage mixed = packCharacter(rig, {{"wave", &bigWave, &big}}, options);
    check(std::abs(mixed.clips[0].frames[9].rootTranslation.z - package.clips[0].frames[9].rootTranslation.z) < 1e-4 &&
              std::abs(mixed.clips[0].frames[9].rootTranslation.y - package.clips[0].frames[9].rootTranslation.y) < 1e-4,
          "a clip from the same character at another size was not brought to scale");
    options.inPlace = true;
    const CharacterPackage still = packCharacter(rig, {{"wave", &wave, &rig}}, options);
    check(std::abs(still.clips[0].frames.back().rootTranslation.z - still.clips[0].frames.front().rootTranslation.z) < 1e-5 &&
              !still.manifest["clips"][0]["travel_in_clip"].get<bool>() &&
              std::abs(still.manifest["clips"][0]["speed_m_per_s"].get<double>() - 2.4) < 1e-3,
          "in_place did not take the travel out and report it");
    writeCharacterPackage(package, dir + "/hero.character");
    check(std::filesystem::exists(dir + "/hero.character/hero.character.json") && std::filesystem::exists(dir + "/hero.character/hero.glb"),
          "the package was not written");
    int refused = 0;
    try {
        packCharacter(rig, {{"a", &wave, &rig}, {"a", &drop, &rig}}, options);
    } catch (const std::invalid_argument&) {
        ++refused;
    }
    try {
        auto wrong = wave;
        for (auto& f : wrong.frames)
            f.localRotations.pop_back();
        packCharacter(rig, {{"a", &wrong, &rig}}, options);
    } catch (const std::invalid_argument&) {
        ++refused;
    }
    check(refused == 2, "two clips with one name, or a clip from another skeleton, were accepted");
}

// Motion matching on made-up clips: stand, walk, run and a walk on the spot.
static void motionMatching(const RiggedModel& rig, const std::string& dir) {
    const HumanoidJoints hj = findHumanoidJoints(rig);
    auto still = standing(rig, 2);
    std::vector<Vec3> rest;
    for (const auto& m : computeRigWorldMatrices(rig, still.frames[0].localRotations, still.frames[0].rootTranslation))
        rest.push_back({m[12], m[13], m[14]});
    const BodyAxes axes = pelvisAxes(hj, rest, humanoidHandedness(hj, rest));
    const Vec3 ahead{axes.forward.x, 0, axes.forward.z};
    const size_t l = joint(rig, "LeftUpLeg"), r = joint(rig, "RightUpLeg");
    auto stride = [&](const char* name, double speed, double seconds, double swingDeg) {
        RigAnimationClip clip = standing(rig, int(std::lround(seconds * 30)) + 1);
        clip.name = name;
        for (size_t f = 0; f < clip.frames.size(); ++f) {
            const double t = double(f) / 30.0, swing = swingDeg * 3.141592653589793 / 180.0 * std::sin(t * 2 * 3.141592653589793 / seconds * 2);
            clip.frames[f].timeSeconds = t;
            clip.frames[f].rootTranslation.x += float(ahead.x * speed * t);
            clip.frames[f].rootTranslation.z += float(ahead.z * speed * t);
            clip.frames[f].localRotations[l] = {float(std::sin(swing / 2)), 0, 0, float(std::cos(swing / 2))};
            clip.frames[f].localRotations[r] = {float(std::sin(-swing / 2)), 0, 0, float(std::cos(-swing / 2))};
        }
        clip.durationSeconds = seconds;
        return clip;
    };
    std::map<std::string, RigAnimationClip> library = {{"stand", stride("stand", 0, 2.0, 0)},
                                                       {"walk", stride("walk", 1.2, 2.0, 22)},
                                                       {"run", stride("run", 3.2, 1.0, 35)},
                                                       {"walk_spot", stride("walk_spot", 0, 2.0, 22)}};
    MotionIndex index;
    std::vector<std::string> names;
    for (const auto& j : rig.joints)
        names.push_back(j.name);
    for (const auto& [id, clip] : library) {
        std::vector<Vec3> points;
        for (const auto& frame : clip.frames)
            for (const auto& m : computeRigWorldMatrices(rig, frame.localRotations, frame.rootTranslation))
                points.push_back({m[12], m[13], m[14]});
        MotionIndexClip meta;
        meta.id = id, meta.file = id + ".fbx", meta.pack = "test", meta.kind = id == "stand" ? "idle" : id == "run" ? "run / sprint" : "walk";
        std::string why;
        check(appendMotionClip(index, meta, names, clip.frames.size(), points, &why), "a test clip was not indexed: " + why);
    }
    auto entry = [&](const std::string& id) -> const MotionIndexClip& {
        for (const auto& c : index.clips)
            if (c.id == id)
                return c;
        throw std::runtime_error("missing " + id);
    };
    check(entry("stand").loop && !entry("stand").inPlace && entry("walk").loop && !entry("walk").inPlace,
          "looping clips were not recognised");
    check(entry("walk_spot").inPlace, "a walk on the spot was not recognised");
    check(std::abs(entry("walk").meanSpeed * entry("walk").legLengthM - 1.2) < 0.05 &&
              std::abs(entry("run").meanSpeed * entry("run").legLengthM - 3.2) < 0.1,
          "indexed speeds are wrong");
    std::vector<std::string> bare = {"a", "b"};
    check(!appendMotionClip(index, {}, bare, 8, std::vector<Vec3>(16)), "a non-humanoid clip was indexed");
    saveMotionIndex(index, dir + "/test.fmm");
    const MotionIndex loaded = loadMotionIndex(dir + "/test.fmm");
    check(loaded.rows == index.rows && loaded.clips.size() == 4 && loaded.clips[2].id == index.clips[2].id &&
              loaded.clips[2].loop == index.clips[2].loop,
          "the motion index did not survive saving");
    int loads = 0;
    auto loader = [&](const MotionIndexClip& clip) {
        ++loads;
        return library.at(clip.id);
    };
    auto used = [](const ClipResult& result, const std::string& id) {
        double seconds = 0;
        for (const auto& s : result.report.details.at("segments"))
            if (s.at("clip") == id)
                seconds += s.at("plays_s").get<double>();
        return seconds;
    };
    MotionMatchOptions opts;
    opts.route = {{0, 0, 0}, {0, 0, 4}};
    opts.speedMps = 1.2;
    auto walked = matchMotion(rig, loaded, opts, loader);
    const auto& d = walked.report.details;
    check(walked.report.valid && d.at("finished_route").get<bool>() && walked.report.value < 0.25 &&
              d.at("max_route_deviation_m").get<double>() < 0.15,
          "the walk did not reach the end of its route: " + d.dump());
    check(used(walked, "walk") > 2.0 && used(walked, "run") == 0 && used(walked, "walk_spot") == 0 &&
              used(walked, "stand") > 0.3,
          "the walk used the wrong clips: " + d.at("segments").dump());
    check(std::abs(d.at("travelled_m").get<double>() - 4.0) < 0.4, "the walk covered the wrong distance");
    double biggest = 0;
    for (size_t f = 1; f < walked.clip.frames.size(); ++f) {
        const Vec3 a = walked.clip.frames[f - 1].rootTranslation, b = walked.clip.frames[f].rootTranslation;
        biggest = std::max(biggest, std::hypot(b.x - a.x, b.z - a.z));
        for (const auto& q : walked.clip.frames[f].localRotations)
            check(std::isfinite(q[0] + q[1] + q[2] + q[3]), "a matched frame is not finite");
    }
    check(biggest < 1.2 / 30.0 * 1.6, "the matched root jumps between frames");
    opts.speedMps = 3.2;
    opts.route = {{0, 0, 0}, {9, 0, 0}}; // sideways, so the start has to face the route
    auto ran = matchMotion(rig, loaded, opts, loader);
    check(ran.report.value < 0.6 && used(ran, "run") > 1.5 && used(ran, "run") > used(ran, "walk"),
          "a fast route did not pick the run: " + ran.report.details.dump());
    opts.kinds = {"idle"};
    auto stuck = matchMotion(rig, loaded, opts, loader);
    check(!stuck.report.valid && stuck.report.value > 5.0, "a route with only a standing clip was reported as walked");
    opts.kinds = {"swim"};
    bool refused = false;
    try {
        matchMotion(rig, loaded, opts, loader);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "a search with no clips was accepted");
}

// A vertical strip of skin on two bones. `blend` rows around the middle share the bones
// evenly spaced; with zero rows the weights jump from one bone to the other across one edge.
static RiggedModel strip(int blend) {
    RiggedModel rig;
    for (int j = 0; j < 2; ++j) {
        RigJoint joint;
        joint.name = j ? "Upper" : "Lower";
        joint.parent = j - 1;
        joint.localTranslation = {0, j ? 0.5 : 0.0, 0};
        joint.restWorldPos = {0, j * 0.5, 0};
        joint.inverseBindMatrix[13] = float(-j * 0.5);
        rig.joints.push_back(joint);
    }
    const int rows = 21, columns = 4;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < columns; ++c) {
            rig.mesh.positions.push_back({c * 0.05, r * 0.05, 0});
            double upper = blend ? std::clamp((r - (10 - blend)) / double(2 * blend), 0.0, 1.0) : (r > 10 ? 1.0 : 0.0);
            rig.skinJoints.push_back({0, 1, 0, 0});
            rig.skinWeights.push_back({float(1 - upper), float(upper), 0, 0});
        }
    for (int r = 0; r + 1 < rows; ++r)
        for (int c = 0; c + 1 < columns; ++c) {
            uint32_t a = uint32_t(r * columns + c), b = a + 1, d = a + uint32_t(columns), e = d + 1;
            for (uint32_t i : {a, b, e, a, e, d})
                rig.mesh.triangles.push_back(i);
        }
    return rig;
}

static void skinRelax(const fs::path& dir) {
    const std::string hard = (dir / "hard.glb").string(), fixed = (dir / "hard-relaxed.glb").string();
    writeSkinnedGLB(strip(0), hard);
    auto report = relaxSkinWeightsGLB(hard, fixed);
    const auto& skin = report.at("skins").at(0);
    check(skin.at("cliff_edges_before").get<int>() > 0 && skin.at("cliff_edges").get<int>() == 0 &&
              skin.at("worst_edge_difference").get<double>() < skin.at("worst_edge_difference_before").get<double>() * 0.5 &&
              report.at("vertices_changed").get<int>() > 0,
          "a weight cliff was not smoothed: " + report.dump());
    auto before = loadRiggedGLB(hard), after = loadRiggedGLB(fixed);
    check(before.mesh.positions.size() == after.mesh.positions.size() &&
              before.mesh.triangles == after.mesh.triangles && before.joints.size() == after.joints.size(),
          "skin-relax changed more than the weights");
    size_t moved = 0;
    for (size_t v = 0; v < before.mesh.positions.size(); ++v) {
        check(gap(before.mesh.positions[v], after.mesh.positions[v]) < 1e-9, "skin-relax moved a vertex");
        float sum = 0;
        for (float w : after.skinWeights[v])
            sum += w;
        check(std::abs(sum - 1.0f) < 1e-4f, "relaxed weights do not sum to one");
        const bool changed = before.skinWeights[v] != after.skinWeights[v] || before.skinJoints[v] != after.skinJoints[v];
        moved += changed;
        // Skin far from the cliff keeps its weights.
        if (before.mesh.positions[v].y < 0.2 || before.mesh.positions[v].y > 0.85)
            check(!changed, "skin far from the cliff was changed");
    }
    check(moved > 0, "no weights were rewritten");

    const std::string smooth = (dir / "smooth.glb").string();
    writeSkinnedGLB(strip(8), smooth);
    auto untouched = relaxSkinWeightsGLB(smooth, (dir / "smooth-relaxed.glb").string());
    check(untouched.at("vertices_changed").get<int>() == 0, "an already smooth skin was changed");
    bool rejected = false;
    try {
        relaxSkinWeightsGLB((dir / "nope.glb").string(), (dir / "x.glb").string());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "a missing model was accepted");
}

static RigAnimationClip standing(const RiggedModel& rig, int frames) {
    PoseKey a, b;
    b.timeSeconds = (frames - 1) / 30.0;
    return animateKeys(rig, {a, b}).clip;
}

static void footFix(const RiggedModel& rig) {
    const size_t lf = joint(rig, "LeftFoot");
    auto clip = standing(rig, 31);
    for (size_t f = 0; f < clip.frames.size(); ++f) {
        clip.frames[f].rootTranslation.x += 0.03 * std::sin(f * 0.4);
        clip.frames[f].rootTranslation.y -= 0.08; // bent knees leave room to hold the feet
    }
    for (auto& frame : clip.frames) { // put the soles back on the floor
        PoseKey unused;
        (void)unused;
    }
    PoseKey a, b;
    a.rootOffset = b.rootOffset = {0, -0.08, 0};
    a.reach = b.reach = {{"LeftFoot", kLeft}, {"RightFoot", kRight}};
    b.timeSeconds = 1.0;
    clip = animateKeys(rig, {a, b}).clip;
    auto sliding = clip;
    for (size_t f = 0; f < sliding.frames.size(); ++f)
        sliding.frames[f].rootTranslation.x += 0.03 * std::sin(f * 0.4);
    auto fixed = fixFootSlide(rig, sliding);
    const auto& d = fixed.report.details;
    check(fixed.report.valid && d.at("max_slip_before_m").get<double>() > 0.02 &&
              d.at("max_slip_m").get<double>() < 1e-3 && d.at("contact_intervals").get<int>() == 2,
          "sliding feet were not planted: " + d.dump());
    Vec3 first = at(rig, fixed.clip.frames[0], lf);
    for (const auto& frame : fixed.clip.frames)
        check(gap(at(rig, frame, lf), first) < 1e-3, "a planted foot still moves");
    check(std::abs(fixed.clip.frames[10].rootTranslation.x - sliding.frames[10].rootTranslation.x) < 1e-6,
          "foot_fix moved the hips of a reachable stance");

    // On the spot: the feet glide back at one speed with a wobble on top.
    auto treadmill = clip;
    for (size_t f = 0; f < treadmill.frames.size(); ++f)
        treadmill.frames[f].rootTranslation.z += 0.004 * f + 0.01 * std::sin(f * 0.9);
    FootFixOptions onTheSpot;
    onTheSpot.inPlace = true;
    auto steady = fixFootSlide(rig, treadmill, onTheSpot);
    check(steady.report.valid, "in-place feet failed: " + steady.report.details.dump());
    double step = at(rig, steady.clip.frames[11], lf).z - at(rig, steady.clip.frames[10], lf).z;
    for (size_t f = 1; f < steady.clip.frames.size(); ++f)
        check(std::abs(at(rig, steady.clip.frames[f], lf).z - at(rig, steady.clip.frames[f - 1], lf).z - step) < 2e-4,
              "in-place feet do not glide at one speed");
    check(std::abs(step - 0.004) < 5e-4, "in-place glide lost the walking speed");

    FootFixOptions named;
    named.joints = {"Nope"};
    bool rejected = false;
    try {
        fixFootSlide(rig, clip, named);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "an unknown foot joint was accepted");
}

static void trajectory(const RiggedModel& rig) {
    const size_t lh = joint(rig, "LeftHand"), arm = joint(rig, "LeftArm");
    auto clip = standing(rig, 41);
    for (size_t f = 0; f < clip.frames.size(); ++f) {
        double jitter = 0.12 * std::sin(f * 2.3) + 0.5 * std::sin(f * 0.15);
        clip.frames[f].localRotations[arm] = {0, 0, float(std::sin(-0.5 + jitter * 0.5)),
                                              float(std::cos(-0.5 + jitter * 0.5))};
    }
    TrajectoryOptions measure;
    measure.joint = "LeftHand";
    auto raw = editTrajectory(rig, clip, measure);
    check(raw.clip.frames[7].localRotations == clip.frames[7].localRotations &&
              raw.report.details.at("max_move_m").get<double>() == 0,
          "measuring a path changed the clip");
    measure.smooth = 0.5;
    auto smooth = editTrajectory(rig, clip, measure);
    const auto& d = smooth.report.details;
    check(smooth.report.valid && d.at("jerk_rms_mps3").get<double>() < d.at("jerk_rms_before_mps3").get<double>() * 0.4 &&
              d.at("max_move_m").get<double>() > 0.005,
          "hand path was not smoothed: " + d.dump());
    check(gap(at(rig, smooth.clip.frames.front(), lh), at(rig, clip.frames.front(), lh)) < 1e-9 &&
              gap(at(rig, smooth.clip.frames.back(), lh), at(rig, clip.frames.back(), lh)) < 1e-9,
          "smoothing moved the ends of the path");
    auto bumpy = standing(rig, 41);
    for (size_t f = 0; f < bumpy.frames.size(); ++f)
        bumpy.frames[f].rootTranslation.y += 0.02 * std::sin(f * 2.0);
    TrajectoryOptions rootPath;
    rootPath.smooth = 1.0;
    auto level = editTrajectory(rig, bumpy, rootPath);
    check(level.report.details.at("max_acceleration_mps2").get<double>() <
              level.report.details.at("max_acceleration_before_mps2").get<double>() * 0.2,
          "root path was not smoothed");
    TrajectoryOptions bad;
    bad.joint = "Spine";
    bad.smooth = 0.5;
    bool rejected = false;
    try {
        editTrajectory(rig, clip, bad);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "smoothing a joint with no limb above it was accepted");
}

static void ragdoll(const RiggedModel& rig) {
    auto clip = standing(rig, 16);
    // Tip forward so the fall has somewhere to go.
    for (size_t f = 0; f < clip.frames.size(); ++f)
        clip.frames[f].rootTranslation.z -= 0.02 * f;
    RagdollOptions options;
    options.startSeconds = 0.2;
    options.durationSeconds = 2.5;
    auto fallen = simulateRagdoll(rig, clip, options);
    const auto& d = fallen.report.details;
    check(fallen.report.kind == "ragdoll" && d.at("bodies").get<int>() >= 10 &&
              d.at("constraints").get<int>() >= 9,
          "ragdoll did not build its body: " + d.dump());
    check(fallen.clip.frames.size() == 7 + 75, "ragdoll clip has the wrong length");
    for (size_t f = 0; f <= 6; ++f)
        check(fallen.clip.frames[f].localRotations == clip.frames[f].localRotations &&
                  fallen.clip.frames[f].rootTranslation.z == clip.frames[f].rootTranslation.z,
              "frames before the ragdoll start changed");
    check(d.at("final_height_m").get<double>() < 0.9, "the body did not fall: " + d.dump());
    check(d.at("hinged_knees_and_elbows").get<int>() == 4, "knees and elbows were not hinged");
    // Through the whole fall no knee folds forwards and no elbow or knee folds past its range.
    const auto anatomy = checkPoseLimits(rig, fallen.clip, 12.0);
    for (const auto& finding : anatomy.findings)
        check(finding.motion != "knee bent backwards" && finding.motion != "knee flexion" &&
                  finding.motion != "elbow flexion",
              "the ragdoll bent a hinge the wrong way: " + poseLimitsToJSON(anatomy).dump());
    check(fallen.report.valid && d.at("floor_penetration_m").get<double>() < 0.06,
          "the body sank into the floor: " + d.dump());
    for (const auto& frame : fallen.clip.frames)
        for (const auto& q : frame.localRotations)
            check(std::isfinite(q[0] + q[1] + q[2] + q[3]), "ragdoll produced a nonfinite rotation");
    auto again = simulateRagdoll(rig, clip, options);
    check(again.clip.frames.back().rootTranslation.y == fallen.clip.frames.back().rootTranslation.y,
          "ragdoll is not repeatable");
    options.startSeconds = 9;
    bool rejected = false;
    try {
        simulateRagdoll(rig, clip, options);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "a ragdoll start outside the clip was accepted");
}

int main(int argc, char** argv) {
    try {
        fs::path dir = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge-animate";
        fs::create_directories(dir);
        auto write = [&](const char* name, const std::string& body) {
            std::ofstream(dir / name) << body;
            return (dir / name).string();
        };
        auto base = buildRecipe(write("rig.forge", std::string("asset rig {") + kMannequin + "    show rigged\n}\n"),
                                (dir / "cache").string());
        const RiggedModel rig = *base.assets.at("rigged").rig;
        keysAndPosing(rig);
        learnedPose(rig, dir);
        fbxMotion(rig, dir);
        skinRelax(dir);
        holdsProp(rig);
        poseLimits(rig);
        motionMatching(rig, dir.string());
        limbHandling(rig);
        armsClear(rig);
        crowdBaking(rig, dir.string());
        characterPackaging(rig, dir.string());
        if (argc > 2)
            shippedModel(rig, argv[2]);
        footFix(rig);
        trajectory(rig);
        ragdoll(rig);

        write("fall.keys.json", R"({"fps": 30, "keys": [
            {"time": 0, "reach": {"LeftFoot": [0.12, 0.125, 0], "RightFoot": [-0.12, 0.125, 0]}},
            {"time": 0.4, "root": [0, -0.05, -0.2], "rotate": {"Spine": [-20, 0, 0]},
             "reach": {"LeftFoot": [0.12, 0.125, 0], "RightFoot": [-0.12, 0.125, 0]}}]})");
        auto built = buildRecipe(write("fall.forge", std::string("asset fall {") + kMannequin + R"(
    lean = animate(rigged, keys: "fall.keys.json")
    held = foot_fix(lean)
    staff = transform(box([3cm, 3cm, 90cm], material: "dark_oak"), translation: [0m, 0m, 30cm])
    armed = hold(lean, prop: staff, hand: "left")
    require motion_quality(armed) <= 2cm
    path = trajectory(held, joint: "LeftHand", smooth: 0.3)
    drop = ragdoll(path, start: 0.4s, duration: 2s, swing: 50deg, time: 2.4s)
    require motion_quality(lean) <= 1cm
    require pose_limits(lean) <= 5deg
    require motion_quality(held) <= 5mm
    require motion_quality(path) <= 1cm
    require motion_quality(drop) <= 6cm
    show drop
}
)"),
                                 (dir / "cache").string());
        check(built.report["spatial_pass"] == true, "animation recipe failed: " + built.report.dump());
        check(built.assets.at("drop").activeClip->frames.size() == 13 + 60, "recipe ragdoll clip length");
        check(built.assets.at("armed").rig->joints.back().name == "HeldProp" &&
                  built.assets.at("armed").animationReport->kind == "hold",
              "recipe hold did not attach the prop");
        for (const char* line : {"    x = animate(rigged)", "    x = animate(rigged, keys: \"missing.json\")",
                                 "    x = foot_fix(rigged)", "    x = trajectory(rigged, smooth: 2)",
                                 "    x = hold(rigged, prop: torso)", "    x = hold(rigged)"}) {
            bool failed = false;
            try {
                buildRecipe(write("bad.forge", std::string("asset bad {") + kMannequin + line + "\n    show x\n}\n"),
                            (dir / "cache").string());
            } catch (const std::exception&) {
                failed = true;
            }
            check(failed, std::string("accepted: ") + line);
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "animation authoring contract passed" << std::endl;
    return 0;
}
