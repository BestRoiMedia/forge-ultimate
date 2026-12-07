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

static void append(RiggedModel& rig, const Mesh& part, uint16_t joint) {
    uint32_t base = uint32_t(rig.mesh.positions.size());
    for (const auto& p : part.positions) {
        rig.mesh.positions.push_back(p);
        rig.skinJoints.push_back({joint, 0, 0, 0});
        rig.skinWeights.push_back({1, 0, 0, 0});
    }
    for (uint32_t index : part.triangles)
        rig.mesh.triangles.push_back(base + index);
}

// Hips at 1 m carrying a torso above and one leg down to the floor.
static RiggedModel figure() {
    RiggedModel rig;
    const char* names[] = {"Hips", "Spine", "Leg"};
    const int parents[] = {-1, 0, 0};
    const Vec3 offsets[] = {{0, 1, 0}, {0, .1, 0}, {0, -.1, 0}};
    const Vec3 world[] = {{0, 1, 0}, {0, 1.1, 0}, {0, .9, 0}};
    for (int i = 0; i < 3; ++i) {
        RigJoint joint;
        joint.name = names[i];
        joint.parent = parents[i];
        joint.localTranslation = offsets[i];
        joint.restWorldPos = world[i];
        joint.inverseBindMatrix[12] = float(-world[i].x);
        joint.inverseBindMatrix[13] = float(-world[i].y);
        joint.inverseBindMatrix[14] = float(-world[i].z);
        rig.joints.push_back(joint);
    }
    append(rig, transformed(box({.3, .2, .2}), {0, 1, 0}), 0);
    append(rig, transformed(box({.5, .6, .2}), {.05, 1.4, 0}), 1); // off-centre: turning it spins
    append(rig, transformed(box({.15, .9, .15}), {0, .45, 0}), 2);
    return rig;
}

static RigAnimationClip standing(const RiggedModel& rig, int frames) {
    RigAnimationClip clip{"test", (frames - 1) / 30.0, {}};
    for (int f = 0; f < frames; ++f)
        clip.frames.push_back(
            {f / 30.0, {0, 1, 0}, std::vector<std::array<float, 4>>(rig.joints.size(), {0, 0, 0, 1})});
    return clip;
}

static std::array<float, 4> aboutZ(double radians) {
    return {0, 0, float(std::sin(radians * .5)), float(std::cos(radians * .5))};
}

static void jumpFollowsGravity() {
    auto rig = figure();
    auto clip = standing(rig, 21);
    // A tent-shaped hop with uneven drift: nothing a body in free fall could do.
    for (int f = 5; f <= 15; ++f) {
        double u = (f - 4) / 12.0;
        clip.frames[size_t(f)].rootTranslation = {.5 * u * u, 1.0 + .5 * (1.0 - std::abs(2 * u - 1)), 0};
    }
    for (int f = 16; f < 21; ++f)
        clip.frames[size_t(f)].rootTranslation = {.5, 1, 0};

    MotionPhysicsOptions measure;
    measure.correctBallistic = measure.correctRotation = false;
    auto raw = applyMotionPhysics(rig, clip, measure);
    check(raw.report.intervals.size() == 1 && raw.report.intervals[0].takeoffFrame == 4 &&
              raw.report.intervals[0].landingFrame == 16,
          "airborne interval was not found between its takeoff and landing frames");
    check(raw.report.maxComDeviationM > 0.05 && !raw.report.corrected,
          "an unphysical hop measured as physical");
    check(raw.report.airborneFrames == 11 && raw.report.supportedFrames == 10,
          "contact frames were miscounted");
    for (size_t f = 0; f < clip.frames.size(); ++f)
        check(raw.clip.frames[f].rootTranslation.y == clip.frames[f].rootTranslation.y,
              "measuring changed the clip");

    auto fixed = applyMotionPhysics(rig, clip);
    const auto& r = fixed.report;
    check(r.valid && r.corrected && r.maxComDeviationM < 1e-4,
          "corrected hop leaves its gravity arc: " + motionPhysicsToJSON(r).dump());
    check(r.maxComDeviationBeforeM > 0.05, "report lost the authored deviation");
    // The whole body is rigid here, so the root shows the arc directly.
    const double dt = 1.0 / 30.0;
    for (size_t f = 5; f <= 15; ++f) {
        const auto& a = fixed.clip.frames[f - 1].rootTranslation;
        const auto& b = fixed.clip.frames[f].rootTranslation;
        const auto& c = fixed.clip.frames[f + 1].rootTranslation;
        check(std::abs((a.y - 2 * b.y + c.y) / (dt * dt) + 9.81) < 1e-3,
              "corrected height does not accelerate at gravity");
        check(std::abs(a.x - 2 * b.x + c.x) < 1e-6, "corrected drift is not uniform");
    }
    for (size_t f : {size_t(0), size_t(4), size_t(16), size_t(20)})
        check(fixed.clip.frames[f].rootTranslation.y == clip.frames[f].rootTranslation.y &&
                  fixed.clip.frames[f].rootTranslation.x == clip.frames[f].rootTranslation.x,
              "a contact frame moved");
    // 12 frames of air time at 9.81 m/s^2 rise g*T^2/8 above a level chord.
    check(std::abs(r.intervals[0].apexRiseM - 9.81 * .4 * .4 / 8) < 1e-3, "wrong apex rise");
    check(r.intervals[0].impliedGravity > 0, "implied gravity not fitted");

    MotionPhysicsOptions moon;
    moon.gravity = 1.62;
    auto low = applyMotionPhysics(rig, clip, moon);
    check(low.report.valid && low.report.intervals[0].apexRiseM < r.intervals[0].apexRiseM * .2,
          "gravity option did not change the arc");
}

static void spinStaysConstant() {
    auto rig = figure();
    auto clip = standing(rig, 21);
    const double dt = 1.0 / 30.0, T = 12 * dt;
    for (int f = 5; f <= 15; ++f) {
        double tau = (f - 4) * dt;
        clip.frames[size_t(f)].rootTranslation = {0, 1.0 + .5 * 9.81 * tau * (T - tau), 0};
        // The torso winds up and unwinds in mid-air with nothing to push against.
        double u = (f - 4) / 12.0;
        clip.frames[size_t(f)].localRotations[1] = aboutZ(1.2 * std::sin(u * 3.141592653589793));
    }
    MotionPhysicsOptions measure;
    measure.correctBallistic = measure.correctRotation = false;
    auto raw = applyMotionPhysics(rig, clip, measure);
    auto fixed = applyMotionPhysics(rig, clip);
    const auto& before = raw.report.intervals.at(0);
    const auto& after = fixed.report.intervals.at(0);
    check(before.spinVariationBeforePct > 20, "mid-air wind-up measured as constant spin");
    check(after.rotationCorrectionDeg > 0.5 && after.rotationCorrectionDeg <= 35.0 + 1e-6,
          "no counter-rotation was applied");
    check(after.spinVariationAfterPct < before.spinVariationBeforePct * .5,
          "counter-rotation did not steady the spin: " + motionPhysicsToJSON(fixed.report).dump());
    check(fixed.report.valid && fixed.report.maxComDeviationM < 1e-4,
          "turning the body pushed the centre of mass off its arc");
    check(fixed.clip.frames[4].localRotations[0] == clip.frames[4].localRotations[0] &&
              fixed.clip.frames[16].localRotations[0] == clip.frames[16].localRotations[0],
          "takeoff or landing pose was turned");
    for (size_t f = 5; f <= 15; ++f)
        check(fixed.clip.frames[f].localRotations[1] == clip.frames[f].localRotations[1],
              "the authored torso acting was changed");
}

static void groundedClipIsUntouched() {
    auto rig = figure();
    auto clip = standing(rig, 16);
    for (int f = 0; f < 16; ++f) {
        clip.frames[size_t(f)].rootTranslation.x = .3 * std::sin(f * .8);
        clip.frames[size_t(f)].localRotations[1] = aboutZ(.2 * std::sin(f * .5));
    }
    auto result = applyMotionPhysics(rig, clip);
    const auto& r = result.report;
    check(r.intervals.empty() && r.airborneFrames == 0 && r.supportedFrames == 16 && r.valid &&
              !r.corrected,
          "grounded clip reported flight");
    for (size_t f = 0; f < clip.frames.size(); ++f)
        check(result.clip.frames[f].rootTranslation.x == clip.frames[f].rootTranslation.x &&
                  result.clip.frames[f].localRotations == clip.frames[f].localRotations,
              "grounded clip was edited");
    check(r.maxContactSlipM > 0.01, "a sliding support was not measured");
    check(r.unbalancedFrames > 0 && r.maxBalanceErrorM > 0.05,
          "a violent sideways shake over one foot counted as balanced");

    // A clip authored above the floor rests on its own lowest point.
    auto lifted = standing(rig, 6);
    for (auto& frame : lifted.frames)
        frame.rootTranslation.y += 2;
    auto high = applyMotionPhysics(rig, lifted);
    check(std::abs(high.report.floorY - 2) < 1e-6 && high.report.airborneFrames == 0,
          "floating clip was not rested on its lowest point");

    // Leaving the floor at the last frame gives no landing to aim at.
    auto leaving = standing(rig, 8);
    leaving.frames[6].rootTranslation.y = 1.3;
    leaving.frames[7].rootTranslation.y = 1.5;
    auto open = applyMotionPhysics(rig, leaving);
    check(open.report.unanchoredAirborneFrames == 2 && open.report.intervals.empty() &&
              open.clip.frames[7].rootTranslation.y == 1.5,
          "an open-ended jump was treated as a complete one");
}

static void followThroughLags() {
    auto rig = figure();
    auto clip = standing(rig, 31);
    // The torso snaps over in four frames and holds.
    for (int f = 0; f < 31; ++f)
        clip.frames[size_t(f)].localRotations[1] = aboutZ(.8 * std::clamp((f - 8) / 4.0, 0.0, 1.0));
    MotionPhysicsOptions options;
    options.followThrough = 0.8;
    auto result = applyMotionPhysics(rig, clip, options);
    const auto& r = result.report;
    check(r.maxFollowThroughDeg > 1.0 && r.maxFollowThroughDeg <= 30.0 * .8 + 1e-3,
          "follow-through is missing or exceeds its limit: " + motionPhysicsToJSON(r).dump());
    auto angle = [](const std::array<float, 4>& q) { return 2.0 * std::atan2(double(q[2]), double(q[3])); };
    check(angle(result.clip.frames[10].localRotations[1]) < angle(clip.frames[10].localRotations[1]),
          "torso did not trail the authored turn");
    double peak = 0;
    for (const auto& frame : result.clip.frames)
        peak = std::max(peak, angle(frame.localRotations[1]));
    check(peak > 0.8 + 0.005, "torso did not overshoot before settling");
    check(result.clip.frames[0].localRotations == clip.frames[0].localRotations &&
              result.clip.frames[30].localRotations == clip.frames[30].localRotations,
          "follow-through changed the first or last pose");
    for (size_t f = 0; f < 31; ++f)
        check(result.clip.frames[f].localRotations[2] == clip.frames[f].localRotations[2] &&
                  result.clip.frames[f].localRotations[0] == clip.frames[f].localRotations[0],
              "follow-through moved the supporting leg");

    options.followThroughFrom = "Leg";
    auto legOnly = applyMotionPhysics(rig, clip, options);
    check(legOnly.report.maxFollowThroughDeg == 0 &&
              legOnly.clip.frames[10].localRotations == clip.frames[10].localRotations,
          "follow-through ignored its starting joint");
    options.followThroughFrom = "Tail";
    bool rejected = false;
    try {
        applyMotionPhysics(rig, clip, options);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "an unknown follow-through joint was accepted");
}

static void curveCarriesMomentum() {
    // A value moving at 60 units/s that stops dead.
    std::vector<double> stopped(240, 5.0);
    auto late = followThroughCurve(stopped, 1.0 / 240, 0.9, 0.0, 60.0);
    double peak = 0;
    for (double v : late)
        peak = std::max(peak, v);
    check(late[0] == 5.0 && peak > 6.0 && std::abs(late.back() - 5.0) < 0.05,
          "a stopped value did not carry on and settle");
    auto limited = followThroughCurve(stopped, 1.0 / 240, 0.9, 0.5, 60.0);
    for (double v : limited)
        check(v <= 5.5 + 1e-9, "follow-through curve left its limit");
    std::vector<double> ramp(120);
    for (size_t i = 0; i < ramp.size(); ++i)
        ramp[i] = i / 120.0;
    auto trailing = followThroughCurve(ramp, 1.0 / 120, 0.5);
    check(trailing[60] < ramp[60] && trailing[0] == 0.0, "a moving value was not trailed");
    check(followThroughCurve(ramp, 1.0 / 120, 0.0) == ramp, "zero amount changed the curve");
}

static void rejectsBadInput() {
    auto rig = figure();
    auto expectThrow = [&](RigAnimationClip clip, MotionPhysicsOptions options, const char* what) {
        try {
            applyMotionPhysics(rig, clip, options);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error(what);
    };
    auto clip = standing(rig, 4);
    auto oneFrame = clip;
    oneFrame.frames.resize(1);
    expectThrow(oneFrame, {}, "a single frame was accepted");
    auto backwards = clip;
    backwards.frames[2].timeSeconds = 0;
    expectThrow(backwards, {}, "non-increasing times were accepted");
    auto short_ = clip;
    short_.frames[1].localRotations.pop_back();
    expectThrow(short_, {}, "a frame missing a joint was accepted");
    MotionPhysicsOptions weightless;
    weightless.gravity = 0;
    expectThrow(clip, weightless, "zero gravity was accepted");
}

static void recipeLanguage(const fs::path& dir) {
    fs::create_directories(dir);
    auto write = [&](const char* name, const std::string& body) {
        std::ofstream(dir / name) << body;
        return (dir / name).string();
    };
    const std::string wolf = R"(
    torso = transform(box([26cm, 26cm, 72cm], bevel: 1cm, material: "dark_oak"), translation: [0m, 48cm, 0m])
    head = transform(box([20cm, 20cm, 24cm], bevel: 1cm, material: "dark_oak"), translation: [0m, 62cm, -44cm])
    tail = transform(box([8cm, 8cm, 32cm], bevel: 5mm, material: "dark_oak"), translation: [0m, 52cm, 48cm])
    fl = ground(transform(box([9cm, 48cm, 9cm], bevel: 5mm, material: "dark_oak"), translation: [11cm, 0m, -26cm]))
    fr = ground(transform(box([9cm, 48cm, 9cm], bevel: 5mm, material: "dark_oak"), translation: [-11cm, 0m, -26cm]))
    bl = ground(transform(box([10cm, 48cm, 10cm], bevel: 5mm, material: "dark_oak"), translation: [11cm, 0m, 26cm]))
    br = ground(transform(box([10cm, 48cm, 10cm], bevel: 5mm, material: "dark_oak"), translation: [-11cm, 0m, 26cm]))
    wolf_rig = auto_rig(union(torso, head, tail, fl, fr, bl, br), archetype: "quadruped")
    trot = gait(wolf_rig, style: "trot", duration: 1.0s, loop: true)
)";
    auto built = buildRecipe(write("physics.forge", "asset physics_wolf {" + wolf + R"(
    lively = motion_physics(trot, loop: true, follow_through: 0.5, from: "Tail1", time: 0.25s)
    require motion_physics(lively) <= 1cm
    show lively
}
)"),
                             (dir / "cache").string());
    check(built.report["spatial_pass"] == true, "motion_physics recipe failed its requirement");
    const auto& lively = built.assets.at("lively");
    check(lively.motionPhysics && lively.activeClip && lively.rig, "motion_physics lost its clip");
    check(lively.motionPhysics->maxFollowThroughDeg > 0.2, "the tail did not trail the trot");
    const auto& in = *built.assets.at("trot").activeClip;
    const auto& out = *lively.activeClip;
    check(out.frames.size() == in.frames.size() &&
              out.frames.front().localRotations == out.frames.back().localRotations,
          "looping follow-through does not close its loop");

    auto expectFail = [&](const char* name, const std::string& line, const char* what) {
        try {
            buildRecipe(write(name, "asset bad {" + wolf + line + "\n    show x\n}\n"),
                        (dir / "cache").string());
        } catch (const std::exception&) {
            return;
        }
        throw std::runtime_error(what);
    };
    expectFail("bad1.forge", "    x = motion_physics(trot, follow_through: 3)",
               "follow_through above 1 was accepted");
    expectFail("bad2.forge", "    x = motion_physics(wolf_rig)", "a node without a clip was accepted");
    expectFail("bad3.forge", "    x = motion_physics(trot, bounce: 1)", "an unknown parameter was accepted");
}

int main(int argc, char** argv) {
    try {
        jumpFollowsGravity();
        spinStaysConstant();
        groundedClipIsUntouched();
        followThroughLags();
        curveCarriesMomentum();
        rejectsBadInput();
        recipeLanguage(argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "forge-motion-physics");
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "motion physics contract passed" << std::endl;
    return 0;
}
