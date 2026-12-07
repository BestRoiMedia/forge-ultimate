#include "forge/PoseLimits.hpp"
#include "HumanoidBones.hpp"
#include "RigMath.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace forge {
using namespace rigmath;
namespace {
Vec3 unit(Vec3 v, Vec3 fallback = {0, 1, 0}) {
    double l = length(v);
    return l > 1e-9 ? v * (1.0 / l) : fallback;
}
double degreesBetween(Vec3 a, Vec3 b) {
    return std::acos(std::clamp(dot(unit(a), unit(b)), -1.0, 1.0)) * 180.0 / kPi;
}
// Shortest turn taking one direction to another.
Rot turnBetween(Vec3 from, Vec3 to) {
    from = unit(from);
    to = unit(to);
    double c = dot(from, to);
    if (c > 1.0 - 1e-12)
        return {};
    if (c < -1.0 + 1e-9) {
        Vec3 axis = unit(cross(from, std::abs(from.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0}));
        return {axis.x, axis.y, axis.z, 0};
    }
    Vec3 axis = cross(from, to);
    return normalized({axis.x, axis.y, axis.z, 1.0 + c});
}
std::vector<Vec3> jointPositions(const RiggedModel& rig, const std::vector<std::array<float, 4>>& rotations,
                                 Vec3 root) {
    auto world = computeRigWorldMatrices(rig, rotations, root);
    std::vector<Vec3> out;
    for (const auto& m : world)
        out.push_back({m[12], m[13], m[14]});
    return out;
}
} // namespace

HumanoidJoints findHumanoidJoints(const RiggedModel& rig) {
    using B = detail::HumanoidBone;
    HumanoidJoints j;
    double chestHeight = -1e30;
    for (size_t i = 0; i < rig.joints.size(); ++i) {
        auto bone = detail::classifyHumanoidBone(rig.joints[i].name);
        if (!bone)
            continue;
        const int index = int(i);
        switch (*bone) {
        case B::Hips: j.hips = index; break;
        case B::Spine: j.spine = index; break;
        case B::Chest: // several spine joints share this name; the highest carries the shoulders
            if (rig.joints[i].restWorldPos.y >= chestHeight) {
                chestHeight = rig.joints[i].restWorldPos.y;
                j.chest = index;
            }
            break;
        case B::Neck: j.neck = index; break;
        case B::Head: j.head = index; break;
        case B::LeftShoulder: j.shoulder[0] = index; break;
        case B::RightShoulder: j.shoulder[1] = index; break;
        case B::LeftUpperArm: j.upperArm[0] = index; break;
        case B::RightUpperArm: j.upperArm[1] = index; break;
        case B::LeftLowerArm: j.lowerArm[0] = index; break;
        case B::RightLowerArm: j.lowerArm[1] = index; break;
        case B::LeftHand: j.hand[0] = index; break;
        case B::RightHand: j.hand[1] = index; break;
        case B::LeftUpperLeg: j.upperLeg[0] = index; break;
        case B::RightUpperLeg: j.upperLeg[1] = index; break;
        case B::LeftLowerLeg: j.lowerLeg[0] = index; break;
        case B::RightLowerLeg: j.lowerLeg[1] = index; break;
        case B::LeftFoot: j.foot[0] = index; break;
        case B::RightFoot: j.foot[1] = index; break;
        case B::LeftToes: j.toes[0] = index; break;
        case B::RightToes: j.toes[1] = index; break;
        default: break;
        }
    }
    return j;
}

BodyAxes pelvisAxes(const HumanoidJoints& j, const std::vector<Vec3>& p, double handed) {
    BodyAxes axes;
    const int above = j.spine >= 0 ? j.spine : j.chest >= 0 ? j.chest : j.head;
    if (j.hips < 0 || j.upperLeg[0] < 0 || j.upperLeg[1] < 0 || above < 0)
        return axes;
    axes.left = unit(p[size_t(j.upperLeg[0])] - p[size_t(j.upperLeg[1])], {1, 0, 0});
    Vec3 up = p[size_t(above)] - p[size_t(j.hips)];
    axes.up = unit(up - axes.left * dot(up, axes.left));
    axes.forward = cross(axes.left, axes.up) * handed;
    axes.known = true;
    return axes;
}

BodyAxes chestAxes(const HumanoidJoints& j, const std::vector<Vec3>& p, double handed) {
    BodyAxes axes;
    const int base = j.chest >= 0 ? j.chest : j.spine;
    const int above = j.neck >= 0 ? j.neck : j.head;
    if (base < 0 || above < 0 || j.upperArm[0] < 0 || j.upperArm[1] < 0)
        return axes;
    axes.left = unit(p[size_t(j.upperArm[0])] - p[size_t(j.upperArm[1])], {1, 0, 0});
    Vec3 up = p[size_t(above)] - p[size_t(base)];
    axes.up = unit(up - axes.left * dot(up, axes.left));
    axes.forward = cross(axes.left, axes.up) * handed;
    axes.known = true;
    return axes;
}

// Rigs differ in which way they face for a given left. The toes, or failing them the
// shape of the rest pose, say which side of the body is the front.
double humanoidHandedness(const HumanoidJoints& j, const std::vector<Vec3>& rest) {
    BodyAxes plain = pelvisAxes(j, rest, 1.0);
    if (!plain.known)
        return 1.0;
    double vote = 0;
    for (int side = 0; side < 2; ++side)
        if (j.foot[side] >= 0 && j.toes[side] >= 0)
            vote += dot(rest[size_t(j.toes[side])] - rest[size_t(j.foot[side])], plain.forward);
    return vote < 0 ? -1.0 : 1.0;
}

PoseLimitsReport checkPoseLimits(const RiggedModel& rig, const RigAnimationClip& clip,
                                 double toleranceDeg, const HumanoidLimits& limits) {
    if (clip.frames.empty())
        throw std::invalid_argument("pose_limits requires a clip");
    if (!(toleranceDeg >= 0) || !std::isfinite(toleranceDeg))
        throw std::invalid_argument("pose_limits tolerance must be zero or more degrees");
    const HumanoidJoints j = findHumanoidJoints(rig);
    if (j.hips < 0 || j.upperLeg[0] < 0 || j.upperLeg[1] < 0 || j.lowerLeg[0] < 0 || j.lowerLeg[1] < 0)
        throw std::invalid_argument("pose_limits needs a humanoid rig with named hips and legs");
    std::vector<std::array<float, 4>> restRotations;
    for (const auto& joint : rig.joints)
        restRotations.push_back(joint.localRotation);
    const auto rest = jointPositions(rig, restRotations, rig.joints[rigMotionRoot(rig)].localTranslation);
    const double handed = humanoidHandedness(j, rest);
    double restAnkle[2] = {90, 90};
    for (int side = 0; side < 2; ++side)
        if (j.foot[side] >= 0 && j.toes[side] >= 0)
            restAnkle[side] = degreesBetween(rest[size_t(j.foot[side])] - rest[size_t(j.lowerLeg[side])],
                                             rest[size_t(j.toes[side])] - rest[size_t(j.foot[side])]);

    PoseLimitsReport report;
    report.frames = clip.frames.size();
    std::map<std::pair<std::string, std::string>, PoseLimitFinding> worst;
    for (size_t f = 0; f < clip.frames.size(); ++f) {
        const auto& frame = clip.frames[f];
        if (frame.localRotations.size() != rig.joints.size())
            throw std::invalid_argument("pose_limits clip does not match the rig's joints");
        const auto p = jointPositions(rig, frame.localRotations, frame.rootTranslation);
        double worstHere = 0;
        auto measure = [&](int joint, const char* motion, double value, JointRange range) {
            ++report.measures;
            const double over = std::max({0.0, range.low - value, value - range.high});
            worstHere = std::max(worstHere, over);
            if (over <= 0)
                return;
            auto key = std::make_pair(rig.joints[size_t(joint)].name, std::string(motion));
            auto& entry = worst[key];
            if (over > entry.over)
                entry = {key.first, key.second, value, range.low, range.high, over, frame.timeSeconds, f};
        };
        const BodyAxes pelvis = pelvisAxes(j, p, handed), chest = chestAxes(j, p, handed);
        const char* sideName[2] = {"left", "right"};
        for (int side = 0; side < 2; ++side) {
            const double outward = side == 0 ? 1.0 : -1.0;
            if (pelvis.known && j.foot[side] >= 0) {
                const Vec3 thigh = unit(p[size_t(j.lowerLeg[side])] - p[size_t(j.upperLeg[side])]);
                const Vec3 shin = unit(p[size_t(j.foot[side])] - p[size_t(j.lowerLeg[side])]);
                // Carry the pelvis' forward down the thigh to tell a folded knee from a reversed one.
                const Vec3 forward = rotate(turnBetween(pelvis.up * -1.0, thigh), pelvis.forward);
                double flex = degreesBetween(thigh, shin);
                const Vec3 bend = shin - thigh * dot(shin, thigh);
                if (length(bend) > 1e-6 && dot(bend, forward) > 0)
                    flex = -flex; // the shin has swung forward of the thigh: a knee bent backwards
                measure(j.lowerLeg[side], flex < 0 ? "knee bent backwards" : "knee flexion", flex, limits.knee);
                const double l = dot(thigh, pelvis.left) * outward, u = dot(thigh, pelvis.up), fw = dot(thigh, pelvis.forward);
                measure(j.upperLeg[side], "hip flexion", std::atan2(fw, -u) * 180.0 / kPi, limits.hipFlexion);
                measure(j.upperLeg[side], "hip abduction", std::asin(std::clamp(l, -1.0, 1.0)) * 180.0 / kPi,
                        limits.hipAbduction);
                if (j.toes[side] >= 0) {
                    const double ankle = degreesBetween(shin, p[size_t(j.toes[side])] - p[size_t(j.foot[side])]);
                    measure(j.foot[side], "ankle", ankle - restAnkle[side], limits.ankle);
                }
            }
            if (j.upperArm[side] >= 0 && j.lowerArm[side] >= 0 && j.hand[side] >= 0) {
                const Vec3 upper = unit(p[size_t(j.lowerArm[side])] - p[size_t(j.upperArm[side])]);
                const Vec3 fore = unit(p[size_t(j.hand[side])] - p[size_t(j.lowerArm[side])]);
                measure(j.lowerArm[side], "elbow flexion", degreesBetween(upper, fore), limits.elbow);
                if (chest.known) {
                    const double o = dot(upper, chest.left) * outward, u = dot(upper, chest.up), fw = dot(upper, chest.forward);
                    // Only meaningful while the arm is away from straight up or down.
                    if (std::abs(u) < 0.85)
                        measure(j.upperArm[side], "arm swing", std::atan2(fw, o) * 180.0 / kPi, limits.armSwing);
                }
            }
            (void)sideName;
        }
        if (pelvis.known && chest.known) {
            measure(j.spine >= 0 ? j.spine : j.chest, "spine bend", degreesBetween(pelvis.up, chest.up),
                    {0, limits.spineBend});
            const Vec3 flat = chest.left - pelvis.up * dot(chest.left, pelvis.up);
            if (length(flat) > 0.2)
                measure(j.spine >= 0 ? j.spine : j.chest, "spine twist", degreesBetween(flat, pelvis.left),
                        {0, limits.spineTwist});
        }
        if (chest.known && j.head >= 0 && j.neck >= 0)
            measure(j.neck, "neck bend", degreesBetween(chest.up, p[size_t(j.head)] - p[size_t(j.neck)]),
                    {0, limits.neckBend});
        report.worstOverDegrees = std::max(report.worstOverDegrees, worstHere);
        report.framesOver += worstHere > toleranceDeg;
    }
    for (auto& [key, finding] : worst)
        if (finding.over > toleranceDeg)
            report.findings.push_back(finding);
    std::sort(report.findings.begin(), report.findings.end(),
              [](const PoseLimitFinding& a, const PoseLimitFinding& b) { return a.over > b.over; });
    report.valid = report.worstOverDegrees <= toleranceDeg;
    if (report.valid)
        report.hint = "Every measured joint stays inside its range.";
    else {
        const auto& top = report.findings.front();
        report.hint = top.joint + " " + top.motion + " reaches " + std::to_string(int(std::lround(top.value))) +
                      " degrees at " + std::to_string(top.timeSeconds).substr(0, 5) + " s (range " +
                      std::to_string(int(top.low)) + " to " + std::to_string(int(top.high)) +
                      "). Check that joint in the clip, or the bone mapping if every frame is over.";
    }
    return report;
}

nlohmann::json poseLimitsToJSON(const PoseLimitsReport& r) {
    nlohmann::json findings = nlohmann::json::array();
    for (const auto& f : r.findings)
        findings.push_back({{"joint", f.joint},
                            {"motion", f.motion},
                            {"value_deg", f.value},
                            {"range_deg", {f.low, f.high}},
                            {"over_deg", f.over},
                            {"time_s", f.timeSeconds},
                            {"frame", f.frame}});
    return {{"worst_over_deg", r.worstOverDegrees},
            {"frames", r.frames},
            {"frames_over", r.framesOver},
            {"measures", r.measures},
            {"findings", findings},
            {"valid", r.valid},
            {"hint", r.hint}};
}
} // namespace forge
