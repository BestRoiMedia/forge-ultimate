#include "forge/Animate.hpp"
#include "HumanoidBones.hpp"
#include "RigMath.hpp"
#include "forge/Materials.hpp"
#include "forge/MotionPhysics.hpp"
#include "forge/PoseLimits.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

namespace forge {
using namespace rigmath;
namespace {
struct Pose {
    std::vector<Rot> local;
    Vec3 root{};
};
struct WorldPose {
    std::vector<Rot> rot;
    std::vector<Vec3> pos;
};

struct Skeleton {
    const RiggedModel& rig;
    size_t root;
    double height{}, floor{};
    Pose rest;
    std::vector<RigMassBody> masses;
    HumanoidJoints human;
    double handed{1.0};

    explicit Skeleton(const RiggedModel& model) : rig(model), root(rigMotionRoot(model)) {
        if (rig.mesh.positions.empty())
            throw std::invalid_argument("animation needs a skinned mesh");
        double low = std::numeric_limits<double>::infinity(), high = -low;
        for (const auto& p : rig.mesh.positions) {
            low = std::min(low, p.y);
            high = std::max(high, p.y);
        }
        height = std::max(1e-3, high - low);
        floor = low;
        for (const auto& joint : rig.joints)
            rest.local.push_back(fromQuat(joint.localRotation));
        rest.root = rig.joints[root].localTranslation;
        masses = rigMassBodies(rig);
        human = findHumanoidJoints(rig);
        handed = humanoidHandedness(human, world(rest).pos);
    }
    int find(const std::string& name) const {
        for (size_t j = 0; j < rig.joints.size(); ++j) {
            const auto& full = rig.joints[j].name;
            auto colon = full.rfind(':');
            if (full == name || (colon != std::string::npos && full.substr(colon + 1) == name))
                return int(j);
        }
        return -1;
    }
    size_t require(const std::string& name, const char* use) const {
        int j = find(name);
        if (j < 0)
            throw std::invalid_argument(std::string(use) + " joint '" + name + "' is not in the rig");
        return size_t(j);
    }
    RigAnimationFrame frame(const Pose& pose, double time) const {
        RigAnimationFrame out;
        out.timeSeconds = time;
        out.rootTranslation = pose.root;
        for (const auto& q : pose.local)
            out.localRotations.push_back(toQuat(q));
        return out;
    }
    Pose pose(const RigAnimationFrame& frame) const {
        if (frame.localRotations.size() != rig.joints.size())
            throw std::invalid_argument("clip does not match the rig's joints");
        Pose out;
        out.root = frame.rootTranslation;
        for (const auto& q : frame.localRotations)
            out.local.push_back(fromQuat(q));
        return out;
    }
    WorldPose world(const Pose& pose) const {
        std::vector<Quat> rotations;
        for (const auto& q : pose.local)
            rotations.push_back(toQuat(q));
        auto matrices = computeRigWorldMatrices(rig, rotations, pose.root);
        WorldPose out;
        for (const auto& m : matrices) {
            out.rot.push_back(fromQuat(rotationFromRigMatrix(m.data())));
            out.pos.push_back({m[12], m[13], m[14]});
        }
        return out;
    }
    Vec3 centerOfMass(const Pose& pose) const {
        return rigCenterOfMass(rig, masses, frame(pose, 0));
    }
};

double s_heightOf(const RiggedModel& rig) {
    double low = std::numeric_limits<double>::infinity(), high = -low;
    for (const auto& p : rig.mesh.positions) {
        low = std::min(low, p.y);
        high = std::max(high, p.y);
    }
    return std::max(1e-3, high - low);
}

double wrapTurn(double a) {
    while (a > kPi)
        a -= 2 * kPi;
    while (a < -kPi)
        a += 2 * kPi;
    return a;
}

Rot between(Vec3 from, Vec3 to) {
    double lf = length(from), lt = length(to);
    if (lf < 1e-12 || lt < 1e-12)
        return {};
    from = from * (1.0 / lf);
    to = to * (1.0 / lt);
    double c = dot(from, to);
    if (c > 1.0 - 1e-12)
        return {};
    if (c < -1.0 + 1e-9) {
        Vec3 axis = cross(from, std::abs(from.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0});
        axis = axis * (1.0 / length(axis));
        return {axis.x, axis.y, axis.z, 0};
    }
    Vec3 axis = cross(from, to);
    return normalized({axis.x, axis.y, axis.z, 1.0 + c});
}

Rot eulerDeg(Vec3 degrees) {
    const double r = kPi / 180.0;
    return fromRotVec({0, degrees.y * r, 0}) * fromRotVec({degrees.x * r, 0, 0}) *
           fromRotVec({0, 0, degrees.z * r});
}

// How a limb should bend on the way to its target.
struct ReachAim {
    std::optional<Vec3> hint; // world point the elbow or knee should point toward
    double soft{0.0};         // fraction of the limb's length over which it eases into full stretch
};

// Bend the two bones above `end` so it meets the target and keep the end joint's world
// rotation. Returns the part of the target that is out of reach.
Vec3 reachJoint(const Skeleton& s, Pose& pose, size_t end, Vec3 target, const ReachAim& aim = {}) {
    const int mid = s.rig.joints[end].parent;
    const int upper = mid >= 0 ? s.rig.joints[size_t(mid)].parent : -1;
    if (upper < 0)
        throw std::invalid_argument("reach joint '" + s.rig.joints[end].name +
                                    "' needs two bones above it");
    const auto w = s.world(pose);
    const Vec3 a = w.pos[size_t(upper)], b = w.pos[size_t(mid)], c = w.pos[end];
    const double l1 = length(b - a), l2 = length(c - b);
    if (l1 < 1e-9 || l2 < 1e-9)
        throw std::invalid_argument("reach joint '" + s.rig.joints[end].name +
                                    "' has a zero-length bone above it");
    Vec3 to = target - a;
    double distance = length(to);
    Vec3 current = c - a;
    Vec3 currentDir = length(current) > 1e-9 ? current * (1.0 / length(current)) : Vec3{0, -1, 0};
    Vec3 dir = distance > 1e-9 ? to * (1.0 / distance) : currentDir;
    double reach = std::clamp(distance, std::abs(l1 - l2) + 1e-4, (l1 + l2) * 0.9995);
    if (aim.soft > 0) {
        // Ease into full stretch instead of snapping straight: past the soft point the limb
        // keeps opening, ever more slowly, and never quite locks.
        const double full = l1 + l2, start = full * (1.0 - std::min(aim.soft, 0.5));
        if (distance > start)
            reach = full - (full - start) * std::exp(-(distance - start) / (full - start));
    }
    const Vec3 goal = a + dir * reach;

    // Which way the middle joint points. A hint wins; otherwise the limb keeps the side it
    // already bends to, unless that is a knee folding forwards; a straight limb gets knees
    // to the body's front and elbows back, down and out.
    bool leg = false, arm = false;
    double outward = 1.0;
    for (int side = 0; side < 2; ++side) {
        if (mid == s.human.lowerLeg[side])
            leg = true, outward = side == 0 ? 1.0 : -1.0;
        if (mid == s.human.lowerArm[side])
            arm = true, outward = side == 0 ? 1.0 : -1.0;
    }
    Vec3 natural = w.pos[end].y < w.pos[s.root].y ? Vec3{0, 0, -1} : Vec3{0, -0.3, 1};
    bool haveNatural = false;
    if (leg) {
        const BodyAxes pelvis = pelvisAxes(s.human, w.pos, s.handed);
        if (pelvis.known) { // the body's front, carried along the direction the leg points
            natural = rotate(between(pelvis.up * -1.0, dir), pelvis.forward);
            haveNatural = true;
        }
    } else if (arm) {
        const BodyAxes chest = chestAxes(s.human, w.pos, s.handed);
        if (chest.known) {
            natural = chest.forward * -1.0 + chest.up * -0.6 + chest.left * (0.3 * outward);
            haveNatural = true;
        }
    }
    Vec3 bend = (b - a) - currentDir * dot(b - a, currentDir);
    if (aim.hint)
        bend = *aim.hint - a;
    else if (length(bend) < 1e-4 * (l1 + l2) || (leg && haveNatural && dot(bend, natural) < 0))
        bend = natural;
    Vec3 pole = bend - dir * dot(bend, dir);
    if (length(pole) < 1e-9)
        pole = natural - dir * dot(natural, dir);
    if (length(pole) < 1e-9)
        pole = cross(dir, std::abs(dir.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0});
    pole = pole * (1.0 / length(pole));
    const double cosA = std::clamp((l1 * l1 + reach * reach - l2 * l2) / (2 * l1 * reach), -1.0, 1.0);
    const Vec3 knee = a + dir * (l1 * cosA) + pole * (l1 * std::sqrt(1.0 - cosA * cosA));

    const Rot first = between(b - a, knee - a);
    const Vec3 swungEnd = knee + rotate(first, c - b);
    const Rot second = between(swungEnd - knee, goal - knee);
    const Rot upperWorld = normalized(first * w.rot[size_t(upper)]);
    const Rot midWorld = normalized(second * first * w.rot[size_t(mid)]);
    const int above = s.rig.joints[size_t(upper)].parent;
    pose.local[size_t(upper)] =
        above >= 0 ? normalized(conj(w.rot[size_t(above)]) * upperWorld) : upperWorld;
    pose.local[size_t(mid)] = normalized(conj(upperWorld) * midWorld);
    pose.local[end] = normalized(conj(midWorld) * w.rot[end]);
    return target - goal;
}

// Reach every target; when one is too far the root moves toward it and the rest follow.
double reachAll(const Skeleton& s, Pose& pose, const std::vector<std::pair<size_t, Vec3>>& targets,
                double* rootMove = nullptr, const std::map<size_t, ReachAim>* aims = nullptr) {
    auto aimOf = [&](size_t joint) {
        if (aims)
            if (auto found = aims->find(joint); found != aims->end())
                return found->second;
        return ReachAim{};
    };
    double worst = 0;
    for (int pass = 0; pass < 40; ++pass) {
        Vec3 pull{};
        size_t short_ = 0;
        worst = 0;
        for (const auto& [joint, target] : targets) {
            Vec3 residual = reachJoint(s, pose, joint, target, aimOf(joint));
            worst = std::max(worst, length(residual));
            if (length(residual) > 1e-6) {
                pull = pull + residual;
                ++short_;
            }
        }
        if (worst < 1e-5 || !short_)
            break;
        pull = pull * (1.0 / double(short_));
        pose.root = pose.root + pull;
        if (rootMove)
            *rootMove += length(pull);
    }
    if (worst >= 1e-5) {
        worst = 0;
        for (const auto& [joint, target] : targets)
            worst = std::max(worst, length(s.world(pose).pos[joint] - target));
    }
    return worst;
}

// The rig's joints for a pose model's canonical names, or -1.
std::vector<int> canonicalJoints(const Skeleton& s, const PoseModel& model) {
    using B = detail::HumanoidBone;
    const std::map<std::string, B> names{
        {"pelvis", B::Hips}, {"chest", B::Chest}, {"neck", B::Neck}, {"head", B::Head},
        {"clavicle_l", B::LeftShoulder}, {"upperarm_l", B::LeftUpperArm},
        {"lowerarm_l", B::LeftLowerArm}, {"hand_l", B::LeftHand},
        {"clavicle_r", B::RightShoulder}, {"upperarm_r", B::RightUpperArm},
        {"lowerarm_r", B::RightLowerArm}, {"hand_r", B::RightHand},
        {"thigh_l", B::LeftUpperLeg}, {"calf_l", B::LeftLowerLeg}, {"foot_l", B::LeftFoot},
        {"ball_l", B::LeftToes}, {"thigh_r", B::RightUpperLeg}, {"calf_r", B::RightLowerLeg},
        {"foot_r", B::RightFoot}, {"ball_r", B::RightToes}};
    std::vector<int> byBone(size_t(B::Count), -1);
    for (size_t j = 0; j < s.rig.joints.size(); ++j)
        if (auto bone = detail::classifyHumanoidBone(s.rig.joints[j].name))
            byBone[size_t(*bone)] = int(j); // the highest of several chest joints wins
    std::vector<int> out;
    for (const auto& name : model.joints) {
        auto found = names.find(name);
        out.push_back(found == names.end() ? -1 : byBone[size_t(found->second)]);
    }
    return out;
}

// Ask the network for a whole body that fits the reach targets and turn the rig toward it.
void applyLearnedPose(const Skeleton& s, const PoseModel& model, const PoseKey& key, Pose& pose) {
    const auto map = canonicalJoints(s, model);
    auto index = [&](const char* name) {
        for (size_t i = 0; i < model.joints.size(); ++i)
            if (model.joints[i] == name)
                return int(i);
        return -1;
    };
    const int pelvis = index("pelvis"), thigh = index("thigh_l"), calf = index("calf_l"),
              foot = index("foot_l");
    for (int i : {pelvis, thigh, calf, foot})
        if (i < 0 || map[size_t(i)] < 0)
            throw std::invalid_argument("a pose model needs a humanoid rig with named hips and legs");
    const auto restWorld = s.world(s.rest);
    const double leg = length(restWorld.pos[size_t(map[size_t(thigh)])] - restWorld.pos[size_t(map[size_t(calf)])]) +
                       length(restWorld.pos[size_t(map[size_t(calf)])] - restWorld.pos[size_t(map[size_t(foot)])]);
    auto now = s.world(pose);
    const Vec3 hips = now.pos[size_t(map[size_t(pelvis)])];
    const Vec3 origin{hips.x, s.floor, hips.z};
    const Rot heading = fromRotVec({0, key.rootRotationDeg.y * kPi / 180.0, 0});
    auto toModel = [&](Vec3 world) { return rotate(conj(heading), world - origin) * (1.0 / leg); };
    auto toWorld = [&](Vec3 local) { return origin + rotate(heading, local * leg); };

    std::vector<Vec3> input(model.joints.size());
    std::vector<uint8_t> known(model.joints.size(), 0);
    for (const auto& [name, target] : key.reach) {
        const size_t joint = s.require(name, "reach");
        for (size_t i = 0; i < map.size(); ++i)
            if (map[i] == int(joint)) {
                input[i] = toModel(target);
                known[i] = 1;
            }
    }
    if (key.rootGiven) {
        input[size_t(pelvis)] = toModel(hips);
        known[size_t(pelvis)] = 1;
    }
    bool any = false;
    for (uint8_t k : known)
        any = any || k;
    if (!any)
        return;
    const auto predicted = completePose(model, input, known);
    if (!key.rootGiven)
        pose.root = pose.root + (toWorld(predicted[size_t(pelvis)]) - hips);

    // Swing each bone toward the predicted position of the joint below it, hips outward.
    auto aim = [&](size_t turnJoint, size_t fromCanonical, size_t toCanonical) {
        const int child = map[toCanonical];
        if (child < 0 || map[fromCanonical] < 0)
            return;
        auto w = s.world(pose);
        Vec3 have = w.pos[size_t(child)] - w.pos[turnJoint];
        Vec3 want = toWorld(predicted[toCanonical]) - toWorld(predicted[fromCanonical]);
        if (length(have) < 1e-6 || length(want) < 1e-6)
            return;
        const Rot world = normalized(between(have, want) * w.rot[turnJoint]);
        const int parent = s.rig.joints[turnJoint].parent;
        pose.local[turnJoint] = parent >= 0 ? normalized(conj(w.rot[size_t(parent)]) * world) : world;
    };
    auto segment = [&](const char* from, const char* to) {
        const int a = index(from), b = index(to);
        if (a < 0 || b < 0 || map[size_t(a)] < 0 || map[size_t(b)] < 0)
            return;
        size_t turn = size_t(map[size_t(a)]);
        if (a == pelvis) {
            // Lean the spine, not the hips: turn the first joint on the way up to the chest.
            int j = map[size_t(b)];
            while (j >= 0 && s.rig.joints[size_t(j)].parent != map[size_t(pelvis)])
                j = s.rig.joints[size_t(j)].parent;
            if (j < 0)
                return;
            turn = size_t(j);
        }
        aim(turn, size_t(a), size_t(b));
    };
    segment("pelvis", "chest");
    segment("chest", "neck");
    segment("neck", "head");
    for (const char* side : {"_l", "_r"}) {
        auto name = [&](const char* base) { return std::string(base) + side; };
        segment(name("clavicle").c_str(), name("upperarm").c_str());
        segment(name("upperarm").c_str(), name("lowerarm").c_str());
        segment(name("lowerarm").c_str(), name("hand").c_str());
        segment(name("thigh").c_str(), name("calf").c_str());
        segment(name("calf").c_str(), name("foot").c_str());
    }
}

Pose blend(const Pose& a, const Pose& b, double t) {
    Pose out;
    out.root = a.root + (b.root - a.root) * t;
    for (size_t j = 0; j < a.local.size(); ++j)
        out.local.push_back(slerp(a.local[j], b.local[j], t));
    return out;
}

double eased(const std::string& ease, double u) {
    if (ease == "linear")
        return u;
    if (ease == "in")
        return u * u;
    if (ease == "out")
        return 1.0 - (1.0 - u) * (1.0 - u);
    if (ease == "hold")
        return u >= 1.0 ? 1.0 : 0.0;
    return smoothstep(u);
}

void keepContinuous(RigAnimationClip& clip) {
    for (size_t f = 1; f < clip.frames.size(); ++f)
        for (size_t j = 0; j < clip.frames[f].localRotations.size(); ++j) {
            auto& q = clip.frames[f].localRotations[j];
            const auto& p = clip.frames[f - 1].localRotations[j];
            if (q[0] * p[0] + q[1] * p[1] + q[2] * p[2] + q[3] * p[3] < 0)
                q = {-q[0], -q[1], -q[2], -q[3]};
        }
}

Asset sampleClip(const RiggedModel& rig, const RigAnimationClip& clip, double seconds, bool loop) {
    double start = clip.frames.front().timeSeconds, end = clip.frames.back().timeSeconds;
    if (loop && end > start)
        seconds = start + std::fmod(std::fmod(seconds - start, end - start) + (end - start), end - start);
    size_t best = 0;
    for (size_t f = 1; f < clip.frames.size(); ++f)
        if (std::abs(clip.frames[f].timeSeconds - seconds) <
            std::abs(clip.frames[best].timeSeconds - seconds))
            best = f;
    return evaluateRigPose(rig, clip.frames[best].localRotations, clip.frames[best].rootTranslation);
}

void requireClip(const RiggedModel& rig, const RigAnimationClip& clip, const char* what) {
    if (clip.frames.size() < 2)
        throw std::invalid_argument(std::string(what) + " requires a clip with at least two frames");
    for (size_t f = 0; f < clip.frames.size(); ++f) {
        if (clip.frames[f].localRotations.size() != rig.joints.size())
            throw std::invalid_argument(std::string(what) + " clip does not match the rig's joints");
        if (f > 0 && !(clip.frames[f].timeSeconds > clip.frames[f - 1].timeSeconds))
            throw std::invalid_argument(std::string(what) + " clip needs increasing frame times");
    }
}

Vec3 vec3(const nlohmann::json& j, const std::string& what) {
    if (!j.is_array() || j.size() != 3 || !j[0].is_number() || !j[1].is_number() || !j[2].is_number())
        throw std::invalid_argument(what + " must be three numbers");
    Vec3 v{j[0].get<double>(), j[1].get<double>(), j[2].get<double>()};
    if (!finite(v))
        throw std::invalid_argument(what + " must be finite");
    return v;
}

// Lowest skinned point per frame for each listed joint, counting the joints below it.
std::vector<std::vector<double>> lowestUnder(const RiggedModel& rig, const RigAnimationClip& clip,
                                             const std::vector<size_t>& joints) {
    std::vector<std::vector<uint8_t>> under(joints.size(), std::vector<uint8_t>(rig.joints.size()));
    for (size_t k = 0; k < joints.size(); ++k)
        for (size_t j = 0; j < rig.joints.size(); ++j)
            for (int p = int(j), guard = 0; p >= 0 && guard < int(rig.joints.size());
                 p = rig.joints[size_t(p)].parent, ++guard)
                if (size_t(p) == joints[k]) {
                    under[k][j] = 1;
                    break;
                }
    std::vector<std::vector<uint32_t>> owned(joints.size());
    for (size_t v = 0; v < rig.mesh.positions.size(); ++v) {
        size_t best = 0;
        for (size_t i = 1; i < 4; ++i)
            if (rig.skinWeights[v][i] > rig.skinWeights[v][best])
                best = i;
        size_t dominant = std::min<size_t>(rig.skinJoints[v][best], rig.joints.size() - 1);
        for (size_t k = 0; k < joints.size(); ++k)
            if (under[k][dominant])
                owned[k].push_back(uint32_t(v));
    }
    std::vector<std::vector<double>> lowest(joints.size(), std::vector<double>(clip.frames.size()));
    for (size_t f = 0; f < clip.frames.size(); ++f) {
        Asset posed =
            evaluateRigPose(rig, clip.frames[f].localRotations, clip.frames[f].rootTranslation);
        for (size_t k = 0; k < joints.size(); ++k) {
            double low = std::numeric_limits<double>::infinity();
            for (uint32_t v : owned[k])
                low = std::min(low, posed.mesh.positions[v].y);
            lowest[k][f] = low;
        }
    }
    return lowest;
}
} // namespace

std::vector<PoseKey> loadPoseKeys(const std::string& path, AnimateOptions& options) {
    std::ifstream in(path);
    if (!in)
        throw std::invalid_argument("cannot open pose keys '" + path + "'");
    nlohmann::json doc;
    try {
        in >> doc;
    } catch (const std::exception& e) {
        throw std::invalid_argument("pose keys '" + path + "' are not valid JSON: " + e.what());
    }
    if (!doc.is_object() || !doc.contains("keys") || !doc["keys"].is_array())
        throw std::invalid_argument("pose keys need a \"keys\" array");
    for (auto& [name, value] : doc.items())
        if (name != "keys" && name != "fps" && name != "name")
            throw std::invalid_argument("unknown pose keys field '" + name + "'");
    if (doc.contains("fps"))
        options.fps = doc.at("fps").get<double>();
    if (doc.contains("name"))
        options.clipName = doc.at("name").get<std::string>();
    std::vector<PoseKey> keys;
    for (const auto& k : doc["keys"]) {
        const std::string at = "key " + std::to_string(keys.size());
        if (!k.is_object() || !k.contains("time") || !k["time"].is_number())
            throw std::invalid_argument(at + " needs a numeric \"time\"");
        PoseKey key;
        for (auto& [name, value] : k.items()) {
            if (name == "time")
                key.timeSeconds = value.get<double>();
            else if (name == "root") {
                key.rootOffset = vec3(value, at + " root");
                key.rootGiven = true;
            } else if (name == "pose" && value.is_string() && (value == "manual" || value == "learned"))
                key.manual = value == "manual";
            else if (name == "root_rotation")
                key.rootRotationDeg = vec3(value, at + " root_rotation");
            else if (name == "rotate" || name == "reach" || name == "hint") {
                if (!value.is_object())
                    throw std::invalid_argument(at + " " + name + " must map joint names to values");
                for (auto& [joint, v] : value.items())
                    (name == "rotate" ? key.rotateDeg : name == "reach" ? key.reach : key.hint)[joint] =
                        vec3(v, at + " " + name + " " + joint);
            } else if (name == "soft" && value.is_number()) {
                key.soft = value.get<double>();
                if (!(key.soft >= 0) || key.soft > 0.5)
                    throw std::invalid_argument(at + " soft must be between 0 and 0.5");
            } else if (name == "look_at")
                key.lookAt = vec3(value, at + " look_at");
            else if (name == "balance" && value.is_boolean())
                key.balance = value.get<bool>();
            else if (name == "from" && value.is_string() &&
                     (value == "previous" || value == "rest"))
                key.fromPrevious = value == "previous";
            else if (name == "tween" && value.is_number())
                key.tween = value.get<double>();
            else if (name == "ease" && value.is_string())
                key.ease = value.get<std::string>();
            else
                throw std::invalid_argument(at + " has an unknown or mistyped field '" + name + "'");
        }
        keys.push_back(std::move(key));
    }
    return keys;
}

ClipResult animateKeys(const RiggedModel& rig, const std::vector<PoseKey>& keys,
                       const AnimateOptions& options) {
    if (keys.size() < 2)
        throw std::invalid_argument("animate needs at least two keys");
    if (!std::isfinite(options.fps) || options.fps < 1 || options.fps > 240)
        throw std::invalid_argument("animate fps must be between 1 and 240");
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto& key = keys[i];
        if (!std::isfinite(key.timeSeconds) || (i > 0 && !(key.timeSeconds > keys[i - 1].timeSeconds)))
            throw std::invalid_argument("animate key times must be finite and increasing");
        if (key.ease != "smooth" && key.ease != "linear" && key.ease != "in" && key.ease != "out" &&
            key.ease != "hold")
            throw std::invalid_argument("key ease must be smooth, linear, in, out or hold");
        if (key.tween && (!std::isfinite(*key.tween) || *key.tween < -1 || *key.tween > 2))
            throw std::invalid_argument("key tween must be between -1 and 2");
        if (key.tween && (i == 0 || i + 1 == keys.size()))
            throw std::invalid_argument("the first and last keys cannot be tweens");
    }
    const Skeleton s(rig);
    const int head = s.find("Head");

    double worstReach = 0, worstBalance = 0;
    auto solve = [&](const PoseKey& key, Pose pose) {
        pose.root = pose.root + key.rootOffset;
        if (!key.fromPrevious && !key.tween)
            pose.root = s.rest.root + key.rootOffset;
        if (length(key.rootRotationDeg) > 0)
            pose.local[s.root] = normalized(eulerDeg(key.rootRotationDeg) * s.rest.local[s.root]);
        if (options.poseModel && !key.manual && !key.tween)
            applyLearnedPose(s, *options.poseModel, key, pose);
        for (const auto& [name, degrees] : key.rotateDeg) {
            size_t j = s.require(name, "rotate");
            pose.local[j] = normalized(s.rest.local[j] * eulerDeg(degrees));
        }
        std::vector<std::pair<size_t, Vec3>> targets;
        Vec3 support{};
        size_t supports = 0;
        for (const auto& [name, target] : key.reach) {
            targets.push_back({s.require(name, "reach"), target});
            if (target.y < s.floor + 0.2 * s.height) {
                support = support + target;
                ++supports;
            }
        }
        std::map<size_t, ReachAim> aims;
        for (const auto& [joint, target] : targets)
            aims[joint].soft = key.soft;
        for (const auto& [name, point] : key.hint) {
            const size_t joint = s.require(name, "hint");
            if (!aims.count(joint))
                throw std::invalid_argument("hint for '" + name + "' needs a reach target for the same joint");
            aims[joint].hint = point;
        }
        double error = reachAll(s, pose, targets, nullptr, &aims);
        if (key.balance) {
            if (!supports)
                throw std::invalid_argument("a balanced key needs a reach target near the floor");
            support = support * (1.0 / double(supports));
            for (int pass = 0; pass < 3; ++pass) {
                Vec3 com = s.centerOfMass(pose);
                pose.root.x += support.x - com.x;
                pose.root.z += support.z - com.z;
                error = reachAll(s, pose, targets, nullptr, &aims);
            }
            Vec3 com = s.centerOfMass(pose);
            worstBalance = std::max(worstBalance, std::hypot(com.x - support.x, com.z - support.z));
        }
        if (key.lookAt) {
            if (head < 0)
                throw std::invalid_argument("look_at needs a joint named Head");
            auto w = s.world(pose);
            // The face looks along -Z in the rest pose.
            const Rot restWorld = s.world(s.rest).rot[size_t(head)];
            Vec3 forward = rotate(w.rot[size_t(head)] * conj(restWorld), {0, 0, -1});
            Rot turn = between(forward, *key.lookAt - w.pos[size_t(head)]);
            Vec3 axisAngle = toRotVec(turn);
            const double limit = 70.0 * kPi / 180.0;
            if (length(axisAngle) > limit)
                turn = fromRotVec(axisAngle * (limit / length(axisAngle)));
            int parent = s.rig.joints[size_t(head)].parent;
            Rot world = normalized(turn * w.rot[size_t(head)]);
            pose.local[size_t(head)] = parent >= 0 ? normalized(conj(w.rot[size_t(parent)]) * world) : world;
        }
        worstReach = std::max(worstReach, error);
        return pose;
    };

    // Authored keys first, then the tweens that sit between them.
    std::vector<Pose> solved(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i].tween)
            continue;
        Pose base = s.rest;
        if (keys[i].fromPrevious) {
            size_t p = i;
            while (p > 0 && keys[p - 1].tween)
                --p;
            if (p == 0)
                throw std::invalid_argument("the first key cannot start from a previous key");
            base = solved[p - 1];
        }
        solved[i] = solve(keys[i], base);
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        if (!keys[i].tween)
            continue;
        size_t before = i, after = i;
        while (keys[before].tween)
            --before;
        while (keys[after].tween)
            ++after;
        solved[i] = solve(keys[i], blend(solved[before], solved[after], *keys[i].tween));
    }

    const double start = keys.front().timeSeconds, duration = keys.back().timeSeconds - start;
    const size_t count = std::max<size_t>(2, size_t(std::llround(duration * options.fps)) + 1);
    RigAnimationClip clip{options.clipName, duration, {}};
    size_t pinnedFrames = 0;
    for (size_t f = 0; f < count; ++f) {
        const double t = start + duration * double(f) / double(count - 1);
        size_t i = 0;
        while (i + 2 < keys.size() && t >= keys[i + 1].timeSeconds)
            ++i;
        const double span = keys[i + 1].timeSeconds - keys[i].timeSeconds;
        const double u = std::clamp((t - keys[i].timeSeconds) / span, 0.0, 1.0);
        Pose pose = blend(solved[i], solved[i + 1], eased(keys[i].ease, u));
        // A hand or foot both keys hold in one place stays there in between.
        std::vector<std::pair<size_t, Vec3>> pins;
        for (const auto& [name, target] : keys[i].reach) {
            auto next = keys[i + 1].reach.find(name);
            if (next != keys[i + 1].reach.end() && length(next->second - target) < 1e-3)
                pins.push_back({s.require(name, "reach"), target});
        }
        if (!pins.empty() && u > 0 && u < 1) {
            worstReach = std::max(worstReach, reachAll(s, pose, pins));
            ++pinnedFrames;
        }
        clip.frames.push_back(s.frame(pose, t - start));
    }
    if (options.loop)
        clip.frames.back().localRotations = clip.frames.front().localRotations,
        clip.frames.back().rootTranslation = clip.frames.front().rootTranslation;
    keepContinuous(clip);

    double lowest = std::numeric_limits<double>::infinity();
    for (const auto& frame : clip.frames) {
        Asset posed = evaluateRigPose(rig, frame.localRotations, frame.rootTranslation);
        for (const auto& p : posed.mesh.positions)
            lowest = std::min(lowest, p.y);
    }
    AnimationReport report;
    report.kind = "animate";
    report.value = worstReach;
    report.valid = worstReach <= 0.01;
    std::string hint;
    if (!report.valid)
        hint += "A reach target stays out of range even with the root following; move it closer "
                "or raise the root. ";
    if (lowest < s.floor - 0.01)
        hint += "Part of the body dips below the floor; raise the root or the feet in that key. ";
    if (hint.empty())
        hint = "Every reach target is met.";
    else
        hint.pop_back();
    report.details = {{"keys", keys.size()},
                      {"frames", clip.frames.size()},
                      {"duration_s", duration},
                      {"max_reach_error_m", worstReach},
                      {"max_balance_error_m", worstBalance},
                      {"pinned_frames", pinnedFrames},
                      {"pose_model", options.poseModel != nullptr},
                      {"lowest_point_m", lowest},
                      {"hint", hint}};
    Asset posed = sampleClip(rig, clip, options.sampleTimeSeconds, options.loop);
    return {rig, std::move(clip), std::move(posed), std::move(report)};
}

ClipResult fixFootSlide(const RiggedModel& rig, const RigAnimationClip& input,
                        const FootFixOptions& options) {
    requireClip(rig, input, "foot_fix");
    if (options.blendFrames < 0 || options.blendFrames > 60)
        throw std::invalid_argument("foot_fix blend_frames must be between 0 and 60");
    const Skeleton s(rig);
    std::vector<size_t> feet;
    if (options.joints.empty()) {
        for (size_t j = 0; j < rig.joints.size(); ++j) {
            auto bone = detail::classifyHumanoidBone(rig.joints[j].name);
            if (bone && (*bone == detail::HumanoidBone::LeftFoot || *bone == detail::HumanoidBone::RightFoot))
                feet.push_back(j);
        }
        if (feet.empty())
            throw std::invalid_argument(
                "foot_fix found no humanoid feet; name the end joints with joints: \"A,B\"");
    } else {
        for (const auto& name : options.joints)
            feet.push_back(s.require(name, "foot_fix"));
    }
    RigAnimationClip clip = input;
    const size_t nf = clip.frames.size();
    const double tolerance = options.contactHeightFraction * s.height;
    const double maxSpeed = options.maxSpeedFraction * s.height;
    const auto lowest = lowestUnder(rig, clip, feet);

    std::vector<std::vector<Vec3>> authored(feet.size(), std::vector<Vec3>(nf));
    for (size_t f = 0; f < nf; ++f) {
        auto w = s.world(s.pose(clip.frames[f]));
        for (size_t k = 0; k < feet.size(); ++k)
            authored[k][f] = w.pos[feet[k]];
    }
    size_t intervals = 0, planted = 0;
    double slipBefore = 0;
    // Offset of each foot from its authored position, per frame.
    std::vector<std::vector<Vec3>> offset(feet.size(), std::vector<Vec3>(nf));
    std::vector<std::vector<double>> weight(feet.size(), std::vector<double>(nf, 0.0));
    for (size_t k = 0; k < feet.size(); ++k) {
        std::vector<uint8_t> contact(nf);
        for (size_t f = 0; f < nf; ++f) {
            size_t a = f > 0 ? f - 1 : f, b = f + 1 < nf ? f + 1 : f;
            double dt = clip.frames[b].timeSeconds - clip.frames[a].timeSeconds;
            double speed = dt > 0 ? std::hypot(authored[k][b].x - authored[k][a].x,
                                               authored[k][b].z - authored[k][a].z) / dt
                                  : 0;
            contact[f] = lowest[k][f] <= options.floorY + tolerance &&
                         (options.inPlace || speed < maxSpeed);
        }
        for (size_t f = 0; f < nf;) {
            if (!contact[f]) {
                ++f;
                continue;
            }
            size_t end = f;
            while (end + 1 < nf && contact[end + 1])
                ++end;
            if (end > f) {
                ++intervals;
                planted += end - f + 1;
                // Where the foot belongs: one spot, or a steady glide for a walk on the spot.
                Vec3 mean{}, slope{};
                double tMean = 0;
                for (size_t i = f; i <= end; ++i) {
                    mean = mean + authored[k][i];
                    tMean += clip.frames[i].timeSeconds;
                }
                mean = mean * (1.0 / double(end - f + 1));
                tMean /= double(end - f + 1);
                if (options.inPlace) {
                    double tt = 0;
                    for (size_t i = f; i <= end; ++i) {
                        double dt = clip.frames[i].timeSeconds - tMean;
                        slope = slope + (authored[k][i] - mean) * dt;
                        tt += dt * dt;
                    }
                    slope = tt > 0 ? slope * (1.0 / tt) : Vec3{};
                }
                for (size_t i = f; i <= end; ++i) {
                    Vec3 target = mean + slope * (clip.frames[i].timeSeconds - tMean);
                    target.y = authored[k][i].y;
                    offset[k][i] = target - authored[k][i];
                    weight[k][i] = 1.0;
                    slipBefore = std::max(slipBefore, length(offset[k][i]));
                }
                // Ease the correction in before the foot lands and out after it lifts.
                for (int d = 1; d <= options.blendFrames; ++d) {
                    double w = smoothstep(1.0 - double(d) / double(options.blendFrames + 1));
                    if (f >= size_t(d) && !contact[f - size_t(d)] && w > weight[k][f - size_t(d)]) {
                        weight[k][f - size_t(d)] = w;
                        offset[k][f - size_t(d)] = offset[k][f] * w;
                    }
                    if (end + size_t(d) < nf && !contact[end + size_t(d)] &&
                        w > weight[k][end + size_t(d)]) {
                        weight[k][end + size_t(d)] = w;
                        offset[k][end + size_t(d)] = offset[k][end] * w;
                    }
                }
            }
            f = end + 1;
        }
    }

    double worstReach = 0, hipPull = 0, slipAfter = 0;
    for (size_t f = 0; f < nf; ++f) {
        std::vector<std::pair<size_t, Vec3>> targets;
        for (size_t k = 0; k < feet.size(); ++k)
            if (weight[k][f] > 0)
                targets.push_back({feet[k], authored[k][f] + offset[k][f]});
        if (targets.empty())
            continue;
        Pose pose = s.pose(clip.frames[f]);
        double moved = 0;
        worstReach = std::max(worstReach, reachAll(s, pose, targets, &moved));
        hipPull = std::max(hipPull, moved);
        clip.frames[f] = s.frame(pose, clip.frames[f].timeSeconds);
        auto w = s.world(pose);
        for (size_t k = 0; k < feet.size(); ++k)
            if (weight[k][f] >= 1.0)
                slipAfter = std::max(slipAfter, length(w.pos[feet[k]] - (authored[k][f] + offset[k][f])));
    }
    if (options.loop)
        clip.frames.back().localRotations = clip.frames.front().localRotations,
        clip.frames.back().rootTranslation = clip.frames.front().rootTranslation;
    keepContinuous(clip);

    AnimationReport report;
    report.kind = "foot_fix";
    report.value = slipAfter;
    report.valid = slipAfter <= 0.005;
    std::string hint = intervals == 0
                           ? "No foot stayed on the floor for two frames; check floor and "
                             "contact_height."
                           : report.valid ? "Planted feet hold their place."
                                          : "A planted foot is still out of reach of its leg; the "
                                            "stride is longer than the leg allows.";
    report.details = {{"feet", feet.size()},
                      {"contact_intervals", intervals},
                      {"planted_frames", planted},
                      {"max_slip_before_m", slipBefore},
                      {"max_slip_m", slipAfter},
                      {"max_reach_error_m", worstReach},
                      {"max_root_pull_m", hipPull},
                      {"in_place", options.inPlace},
                      {"hint", hint}};
    Asset posed = sampleClip(rig, clip, options.sampleTimeSeconds, options.loop);
    return {rig, std::move(clip), std::move(posed), std::move(report)};
}

ClipResult holdProp(const RiggedModel& sourceRig, const RigAnimationClip& input, const Mesh& prop,
                    const HoldOptions& options) {
    requireClip(sourceRig, input, "hold");
    if (prop.positions.empty() || prop.triangles.empty())
        throw std::invalid_argument("hold needs a prop with geometry");
    if (options.hand != "right" && options.hand != "left")
        throw std::invalid_argument("hold hand must be 'right' or 'left'");
    if (!std::isfinite(options.curl) || options.curl > 1)
        throw std::invalid_argument("hold curl must be between 0 and 1, or negative to fit the grip");
    const bool right = options.hand == "right";
    using B = detail::HumanoidBone;
    RiggedModel rig = sourceRig;
    const size_t nj = rig.joints.size();
    int hands[2] = {-1, -1}; // holding, other
    for (size_t j = 0; j < nj; ++j)
        if (auto bone = detail::classifyHumanoidBone(rig.joints[j].name)) {
            if (*bone == (right ? B::RightHand : B::LeftHand))
                hands[0] = int(j);
            if (*bone == (right ? B::LeftHand : B::RightHand))
                hands[1] = int(j);
        }
    if (hands[0] < 0)
        throw std::invalid_argument("hold found no " + options.hand + " hand joint in the rig");
    if (options.support && hands[1] < 0)
        throw std::invalid_argument("hold support needs the other hand joint");

    std::vector<Vec3> bindPos(nj);
    std::vector<Rot> bindRot(nj);
    for (size_t j = 0; j < nj; ++j) {
        bindPos[j] = bindOrigin(rig.joints[j].inverseBindMatrix);
        bindRot[j] = conj(fromQuat(rotationFromRigMatrix(rig.joints[j].inverseBindMatrix.data())));
    }
    auto under = [&](size_t j, int ancestor) {
        for (int p = rig.joints[j].parent, guard = 0; p >= 0 && guard < int(nj);
             p = rig.joints[size_t(p)].parent, ++guard)
            if (p == ancestor)
                return true;
        return false;
    };
    auto lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        return s;
    };
    // The first joint of a named finger under a hand, or -1.
    auto finger = [&](int hand, const char* token) {
        int best = -1;
        for (size_t j = 0; j < nj; ++j)
            if (under(j, hand) && lower(rig.joints[j].name).find(token) != std::string::npos &&
                (best < 0 || under(size_t(best), int(j))))
                best = int(j);
        return best;
    };
    struct Palm {
        Vec3 center, fingers, knuckles, face; // world, bind pose
        bool measured;
    };
    const double scale = s_heightOf(rig) / 1.78;
    auto palm = [&](int hand, bool isRight) {
        Palm out{};
        const Vec3 wrist = bindPos[size_t(hand)];
        int middle = finger(hand, "middle"), index = finger(hand, "index"), pinky = finger(hand, "pinky");
        if (pinky < 0)
            pinky = finger(hand, "little");
        if (middle >= 0 && index >= 0 && pinky >= 0) {
            out.fingers = bindPos[size_t(middle)] - wrist;
            out.knuckles = bindPos[size_t(index)] - bindPos[size_t(pinky)];
            out.measured = length(out.fingers) > 1e-6 && length(out.knuckles) > 1e-6;
        }
        if (!out.measured) {
            // No finger bones: continue the forearm and take the knuckle line from the body's up.
            int fore = rig.joints[size_t(hand)].parent;
            out.fingers = fore >= 0 ? wrist - bindPos[size_t(fore)] : Vec3{isRight ? -1.0 : 1.0, 0, 0};
            out.fingers = out.fingers * (0.09 * scale / std::max(length(out.fingers), 1e-9));
            out.knuckles = cross(out.fingers, Vec3{0, 0, isRight ? 1.0 : -1.0});
            if (length(out.knuckles) < 1e-9)
                out.knuckles = {0, 1, 0};
        }
        const double reach = length(out.fingers);
        out.fingers = out.fingers * (1.0 / reach);
        out.knuckles = out.knuckles - out.fingers * dot(out.knuckles, out.fingers);
        out.knuckles = out.knuckles * (1.0 / std::max(length(out.knuckles), 1e-9));
        // The palm faces away from the back of the hand: opposite sides for the two hands.
        out.face = cross(out.fingers, out.knuckles) * (isRight ? -1.0 : 1.0);
        out.center = wrist + out.fingers * (0.62 * reach) + out.face * (0.022 * scale);
        return out;
    };
    const Palm held = palm(hands[0], right);

    // Prop frame in the bind pose: +Z along the knuckles toward the index finger, the
    // edge (-Y) facing out past the fingers.
    Vec3 z = held.knuckles, y = held.fingers * -1.0, x = cross(y, z);
    auto frame = [](Vec3 X, Vec3 Y, Vec3 Z) {
        // Rotation whose columns are X, Y, Z.
        const double trace = X.x + Y.y + Z.z;
        Rot q;
        if (trace > 0) {
            double s = std::sqrt(trace + 1.0) * 2;
            q = {(Y.z - Z.y) / s, (Z.x - X.z) / s, (X.y - Y.x) / s, 0.25 * s};
        } else if (X.x > Y.y && X.x > Z.z) {
            double s = std::sqrt(1.0 + X.x - Y.y - Z.z) * 2;
            q = {0.25 * s, (Y.x + X.y) / s, (Z.x + X.z) / s, (Y.z - Z.y) / s};
        } else if (Y.y > Z.z) {
            double s = std::sqrt(1.0 + Y.y - X.x - Z.z) * 2;
            q = {(Y.x + X.y) / s, 0.25 * s, (Z.y + Y.z) / s, (Z.x - X.z) / s};
        } else {
            double s = std::sqrt(1.0 + Z.z - X.x - Y.y) * 2;
            q = {(Z.x + X.z) / s, (Z.y + Y.z) / s, 0.25 * s, (X.y - Y.x) / s};
        }
        return normalized(q);
    };
    const Rot propRot = normalized(frame(x, y, z) * eulerDeg(options.rotateDeg));
    const Vec3 propPos = held.center + rotate(propRot, options.offset);

    const size_t propJoint = nj;
    RigJoint joint;
    joint.name = "HeldProp";
    joint.parent = hands[0];
    const Rot handRot = bindRot[size_t(hands[0])];
    joint.localTranslation = rotate(conj(handRot), propPos - bindPos[size_t(hands[0])]);
    const Rot localRot = normalized(conj(handRot) * propRot);
    joint.localRotation = toQuat(localRot);
    joint.restWorldPos = propPos;
    {
        // Inverse of the prop's bind transform, column major.
        const Mat3 r = toMat3(conj(propRot));
        const Vec3 t = mul(r, propPos) * -1.0;
        joint.inverseBindMatrix = {float(r.m[0]), float(r.m[3]), float(r.m[6]), 0, float(r.m[1]), float(r.m[4]),
                                   float(r.m[7]), 0, float(r.m[2]), float(r.m[5]), float(r.m[8]), 0,
                                   float(t.x), float(t.y), float(t.z), 1};
    }
    rig.joints.push_back(joint);
    const uint32_t base = uint32_t(rig.mesh.positions.size());
    const size_t facesBefore = rig.mesh.triangles.size() / 3;
    double tipZ = 0, tailZ = 0;
    for (const auto& p : prop.positions) {
        rig.mesh.positions.push_back(propPos + rotate(propRot, p));
        rig.skinJoints.push_back({uint16_t(propJoint), 0, 0, 0});
        rig.skinWeights.push_back({1, 0, 0, 0});
        tipZ = std::max(tipZ, p.z);
        tailZ = std::min(tailZ, p.z);
    }
    for (uint32_t index : prop.triangles)
        rig.mesh.triangles.push_back(base + index);
    if (rig.mesh.vertexColors.size() == base) {
        // A textured character keeps its colours; the prop takes those of its materials.
        std::vector<std::array<float, 3>> colours(prop.positions.size(), {0.62f, 0.64f, 0.68f});
        if (prop.vertexColors.size() == prop.positions.size())
            colours = prop.vertexColors;
        else
            for (size_t f = 0; f * 3 + 2 < prop.triangles.size() && f < prop.faceMaterials.size(); ++f) {
                if (prop.faceMaterials[f] == "unassigned")
                    continue;
                const auto spec = resolveEffectiveMaterial(prop.faceMaterials[f]);
                for (size_t k = 0; k < 3; ++k)
                    colours[prop.triangles[f * 3 + k]] = {float(spec.albedo[0]), float(spec.albedo[1]),
                                                          float(spec.albedo[2])};
            }
        rig.mesh.vertexColors.insert(rig.mesh.vertexColors.end(), colours.begin(), colours.end());
    }
    const size_t faces = rig.mesh.triangles.size() / 3;
    if (!rig.mesh.cutFaces.empty())
        rig.mesh.cutFaces.resize(faces, 0);
    if (!rig.mesh.faceMaterials.empty())
        for (size_t f = facesBefore; f < faces; ++f)
            rig.mesh.faceMaterials.push_back(f - facesBefore < prop.faceMaterials.size()
                                                 ? prop.faceMaterials[f - facesBefore]
                                                 : rig.mesh.faceMaterials.front());
    if (!rig.mesh.faceIDs.empty())
        for (size_t f = facesBefore; f < faces; ++f)
            rig.mesh.faceIDs.push_back(uint32_t(f));

    // Finger rotations that close a hand by `amount` around the grip.
    using Curl = std::vector<std::pair<size_t, Rot>>;
    auto isFinger = [&](size_t j, bool withThumb) {
        const std::string name = lower(rig.joints[j].name);
        return (withThumb && name.find("thumb") != std::string::npos) || name.find("index") != std::string::npos ||
               name.find("middle") != std::string::npos || name.find("ring") != std::string::npos ||
               name.find("pinky") != std::string::npos || name.find("little") != std::string::npos;
    };
    auto curlFor = [&](int hand, const Palm& p, double amount) {
        Curl out;
        if (amount <= 0 || !p.measured)
            return out;
        for (size_t j = 0; j < nj; ++j) {
            if (!under(j, hand) || !isFinger(j, true))
                continue;
            const bool thumb = lower(rig.joints[j].name).find("thumb") != std::string::npos;
            // Turn about the knuckle line, in whichever sense brings the fingertip to the palm.
            const double angle = amount * (thumb ? 30.0 : 72.0) * kPi / 180.0;
            Vec3 bone = p.fingers;
            for (size_t c = 0; c < nj; ++c)
                if (rig.joints[c].parent == int(j) && length(bindPos[c] - bindPos[j]) > 1e-6)
                    bone = bindPos[c] - bindPos[j];
            Rot turn = fromRotVec(p.knuckles * angle);
            if (dot(rotate(turn, bone) - bone, p.face) < 0)
                turn = fromRotVec(p.knuckles * -angle);
            const Rot world = bindRot[j];
            out.push_back({j, normalized(fromQuat(rig.joints[j].localRotation) * conj(world) * turn * world)});
        }
        return out;
    };
    const Skeleton s(rig);
    // Distance from the last bone of each finger of the holding hand to the prop's long axis.
    struct FingerFit {
        double nearest{std::numeric_limits<double>::infinity()}, farthest{0};
        size_t count{0};
    };
    auto fingerFit = [&](const Curl& curl) {
        RigAnimationFrame probe = input.frames.front();
        probe.localRotations.push_back(toQuat(localRot));
        for (const auto& [j, q] : curl)
            probe.localRotations[j] = toQuat(q);
        const auto w = s.world(s.pose(probe));
        const Vec3 origin = w.pos[propJoint], axis = rotate(w.rot[propJoint], {0, 0, 1});
        FingerFit fit;
        for (size_t j = 0; j < nj; ++j) {
            if (!under(j, hands[0]) || !isFinger(j, false))
                continue;
            bool last = true;
            for (size_t c = 0; c < nj; ++c)
                last = last && rig.joints[c].parent != int(j);
            if (!last)
                continue;
            const Vec3 offset = w.pos[j] - origin;
            const double distance = length(offset - axis * dot(offset, axis));
            fit.nearest = std::min(fit.nearest, distance);
            fit.farthest = std::max(fit.farthest, distance);
            ++fit.count;
        }
        return fit;
    };
    // Thickness of the grip: the widest point of the prop's tail end.
    double gripRadius = 0;
    for (const auto& p : prop.positions)
        if (p.z <= tailZ + 1e-4)
            gripRadius = std::max(gripRadius, std::hypot(p.x, p.y));
    // Without a given curl, close the fingers until their last bones rest on the grip's surface.
    double curlAmount = options.curl;
    if (curlAmount < 0) {
        curlAmount = 0;
        const double wanted = gripRadius + 0.009 * scale;
        double best = std::numeric_limits<double>::infinity();
        for (int step = 0; step <= 40 && held.measured; ++step) {
            const double amount = step / 40.0;
            const FingerFit fit = fingerFit(curlFor(hands[0], held, amount));
            if (!fit.count || fit.nearest < wanted)
                break; // any further and a finger enters the grip
            if (fit.nearest - wanted < best) {
                best = fit.nearest - wanted;
                curlAmount = amount;
            }
        }
    }
    Curl curled = curlFor(hands[0], held, curlAmount);
    Palm support{};
    if (options.support) {
        support = palm(hands[1], !right);
        const Curl other = curlFor(hands[1], support, curlAmount);
        curled.insert(curled.end(), other.begin(), other.end());
    }

    RigAnimationClip clip = input;
    for (auto& f : clip.frames) {
        f.localRotations.push_back(toQuat(localRot));
        for (const auto& [j, q] : curled)
            f.localRotations[j] = toQuat(q);
    }
    const int head = s.find("Head");
    double gapBefore = 0, gapAfter = 0, headClearance = std::numeric_limits<double>::infinity();
    double worstReach = 0, lowestTip = std::numeric_limits<double>::infinity();
    const Vec3 palmLocal = options.support
                               ? rotate(conj(bindRot[size_t(hands[1])]), support.center - bindPos[size_t(hands[1])])
                               : Vec3{};
    for (auto& f : clip.frames) {
        Pose pose = s.pose(f);
        auto w = s.world(pose);
        if (options.support) {
            const Vec3 grip = w.pos[propJoint] + rotate(w.rot[propJoint], {0, 0, options.supportOffset});
            const size_t other = size_t(hands[1]);
            // World rotations here include the bind orientation; the offset is in bind axes.
            const Vec3 palmNow = w.pos[other] + rotate(w.rot[other] * conj(bindRot[other]), rotate(bindRot[other], palmLocal));
            gapBefore = std::max(gapBefore, length(palmNow - grip));
            if (options.lock) {
                Vec3 residual = reachJoint(s, pose, other, w.pos[other] + (grip - palmNow), ReachAim{std::nullopt, 0.05});
                worstReach = std::max(worstReach, length(residual));
                f = s.frame(pose, f.timeSeconds);
                w = s.world(pose);
                const Vec3 palmThen = w.pos[other] + rotate(w.rot[other] * conj(bindRot[other]), rotate(bindRot[other], palmLocal));
                gapAfter = std::max(gapAfter, length(palmThen - grip));
            } else {
                gapAfter = gapBefore;
            }
        }
        const Vec3 a = w.pos[propJoint] + rotate(w.rot[propJoint], {0, 0, tailZ});
        const Vec3 b = w.pos[propJoint] + rotate(w.rot[propJoint], {0, 0, tipZ});
        lowestTip = std::min({lowestTip, a.y, b.y});
        if (head >= 0)
            headClearance = std::min(headClearance, distanceToSegment(w.pos[size_t(head)], a, b));
    }
    keepContinuous(clip);

    const FingerFit fit = fingerFit(curlFor(hands[0], held, curlAmount));
    const double nearestFinger = fit.nearest, farthestFinger = fit.farthest;
    const size_t measuredFingers = fit.count;

    AnimationReport report;
    report.kind = "hold";
    report.value = options.support ? gapAfter : 0.0;
    report.valid = !options.support || gapAfter <= 0.02;
    std::string hint;
    if (options.support && !report.valid)
        hint += "The other hand cannot reach the grip in part of the clip; this clip may be one-handed, "
                "or move support_offset toward the holding hand. ";
    if (head >= 0 && headClearance < 0.12 * s.height / 1.78)
        hint += "The prop passes within " + std::to_string(int(headClearance * 100)) +
                " cm of the head joint; adjust rotation_degrees or check the clip. ";
    if (lowestTip < s.floor - 0.02)
        hint += "The prop dips below the floor during the clip. ";
    if (measuredFingers && farthestFinger > gripRadius + 0.05 * s.height / 1.78)
        hint += "The fingers do not close onto the grip; raise curl or move the prop into the palm with offset. ";
    if (measuredFingers && nearestFinger < gripRadius)
        hint += "A finger passes through the grip; lower curl. ";
    if (!held.measured)
        hint += "The hand has no finger bones, so the grip was placed from the forearm; adjust offset "
                "and rotation_degrees by eye. ";
    if (hint.empty())
        hint = "The prop follows the hand through the clip.";
    else
        hint.pop_back();
    report.details = {{"hand", options.hand},
                      {"placed_from_finger_bones", held.measured},
                      {"fingers_curled", curled.size()},
                      {"curl", curlAmount},
                      {"curl_fitted", options.curl < 0},
                      {"prop_length_m", tipZ - tailZ},
                      {"grip_radius_m", gripRadius},
                      {"finger_ends_measured", measuredFingers},
                      {"nearest_finger_end_to_grip_axis_m", measuredFingers ? nlohmann::json(nearestFinger) : nlohmann::json(nullptr)},
                      {"farthest_finger_end_to_grip_axis_m", measuredFingers ? nlohmann::json(farthestFinger) : nlohmann::json(nullptr)},
                      {"support", options.support},
                      {"support_locked", options.support && options.lock},
                      {"max_support_gap_before_m", gapBefore},
                      {"max_support_gap_m", gapAfter},
                      {"max_support_reach_error_m", worstReach},
                      {"min_prop_to_head_m", head >= 0 ? nlohmann::json(headClearance) : nlohmann::json(nullptr)},
                      {"lowest_prop_point_m", lowestTip},
                      {"hint", hint}};
    Asset posed = sampleClip(rig, clip, options.sampleTimeSeconds, options.loop);
    return {std::move(rig), std::move(clip), std::move(posed), std::move(report)};
}

ClipResult editTrajectory(const RiggedModel& rig, const RigAnimationClip& input,
                          const TrajectoryOptions& options) {
    requireClip(rig, input, "trajectory");
    if (!std::isfinite(options.smooth) || options.smooth < 0 || options.smooth > 1)
        throw std::invalid_argument("trajectory smooth must be between 0 and 1");
    const Skeleton s(rig);
    const size_t joint = options.joint.empty() ? s.root : s.require(options.joint, "trajectory");
    const size_t nf = input.frames.size();
    RigAnimationClip clip = input;
    auto path = [&](const RigAnimationClip& c) {
        std::vector<Vec3> points(nf);
        for (size_t f = 0; f < nf; ++f)
            points[f] = s.world(s.pose(c.frames[f])).pos[joint];
        return points;
    };
    struct Measure {
        double lengthM{}, maxSpeed{}, maxAcceleration{}, jerk{};
    };
    auto measure = [&](const std::vector<Vec3>& p) {
        Measure m;
        double jerkSum = 0;
        size_t jerks = 0;
        std::vector<Vec3> velocity(nf), acceleration(nf);
        for (size_t f = 1; f < nf; ++f) {
            double dt = clip.frames[f].timeSeconds - clip.frames[f - 1].timeSeconds;
            m.lengthM += length(p[f] - p[f - 1]);
            velocity[f] = (p[f] - p[f - 1]) * (1.0 / dt);
            m.maxSpeed = std::max(m.maxSpeed, length(velocity[f]));
            if (f >= 2) {
                acceleration[f] = (velocity[f] - velocity[f - 1]) * (1.0 / dt);
                m.maxAcceleration = std::max(m.maxAcceleration, length(acceleration[f]));
            }
            if (f >= 3) {
                Vec3 jerk = (acceleration[f] - acceleration[f - 1]) * (1.0 / dt);
                jerkSum += dot(jerk, jerk);
                ++jerks;
            }
        }
        m.jerk = jerks ? std::sqrt(jerkSum / double(jerks)) : 0.0;
        return m;
    };
    const auto before = path(clip);
    const Measure was = measure(before);
    double moved = 0, worstReach = 0;
    if (options.smooth > 0 && nf >= 3) {
        if (joint != s.root) {
            int mid = rig.joints[joint].parent;
            if (mid < 0 || rig.joints[size_t(mid)].parent < 0)
                throw std::invalid_argument(
                    "trajectory can smooth the root or a joint with two bones above it");
        }
        std::vector<Vec3> target = before;
        const int passes = std::max(1, int(std::lround(options.smooth * 24)));
        for (int pass = 0; pass < passes; ++pass) {
            std::vector<Vec3> next = target;
            for (size_t f = 0; f < nf; ++f) {
                if (!options.loop && (f == 0 || f + 1 == nf))
                    continue;
                size_t a = f > 0 ? f - 1 : nf - 2, b = f + 1 < nf ? f + 1 : 1;
                next[f] = target[a] * 0.25 + target[f] * 0.5 + target[b] * 0.25;
            }
            target = std::move(next);
        }
        for (size_t f = 0; f < nf; ++f) {
            Vec3 shift = target[f] - before[f];
            if (length(shift) < 1e-9)
                continue;
            moved = std::max(moved, length(shift));
            Pose pose = s.pose(clip.frames[f]);
            if (joint == s.root)
                pose.root = pose.root + shift;
            else
                worstReach = std::max(worstReach, length(reachJoint(s, pose, joint, target[f])));
            clip.frames[f] = s.frame(pose, clip.frames[f].timeSeconds);
        }
        keepContinuous(clip);
    }
    const auto after = path(clip);
    const Measure now = measure(after);
    nlohmann::json samples = nlohmann::json::array();
    const size_t stride = std::max<size_t>(1, nf / 32);
    for (size_t f = 0; f < nf; f += stride)
        samples.push_back({clip.frames[f].timeSeconds, after[f].x, after[f].y, after[f].z});
    AnimationReport report;
    report.kind = "trajectory";
    report.value = worstReach;
    report.valid = worstReach <= 0.01;
    report.details = {{"joint", rig.joints[joint].name},
                      {"path_length_m", now.lengthM},
                      {"max_speed_mps", now.maxSpeed},
                      {"max_acceleration_mps2", now.maxAcceleration},
                      {"jerk_rms_mps3", now.jerk},
                      {"jerk_rms_before_mps3", was.jerk},
                      {"max_acceleration_before_mps2", was.maxAcceleration},
                      {"max_move_m", moved},
                      {"max_reach_error_m", worstReach},
                      {"path_t_x_y_z", samples},
                      {"hint", report.valid ? "The path is reachable on every frame."
                                            : "The smoothed path leaves the limb's reach; use a "
                                              "smaller smooth value."}};
    Asset posed = sampleClip(rig, clip, options.sampleTimeSeconds, options.loop);
    return {rig, std::move(clip), std::move(posed), std::move(report)};
}
ClipResult spreadTwist(const RiggedModel& rig, const RigAnimationClip& input, const TwistOptions& options) {
    requireClip(rig, input, "twist_spread");
    if (!(options.amount >= 0) || options.amount > 1 || !std::isfinite(options.amount))
        throw std::invalid_argument("twist_spread amount must be between 0 and 1");
    const Skeleton s(rig);
    std::vector<size_t> ends;
    if (options.joints.empty()) {
        for (int side = 0; side < 2; ++side) {
            if (s.human.hand[side] >= 0 && s.human.lowerArm[side] >= 0)
                ends.push_back(size_t(s.human.hand[side]));
            if (options.feet && s.human.foot[side] >= 0 && s.human.lowerLeg[side] >= 0)
                ends.push_back(size_t(s.human.foot[side]));
        }
        if (ends.empty())
            throw std::invalid_argument("twist_spread found no humanoid hands; name the end joints with joints: \"A,B\"");
    } else {
        for (const auto& name : options.joints)
            ends.push_back(s.require(name, "twist_spread"));
    }
    RigAnimationClip clip = input;
    nlohmann::json perJoint = nlohmann::json::array();
    double worstBefore = 0, worstAfter = 0;
    for (size_t end : ends) {
        const int mid = rig.joints[end].parent;
        const Vec3 along = rig.joints[end].localTranslation; // the bone above, in its own frame
        if (mid < 0 || length(along) < 1e-9)
            throw std::invalid_argument("twist_spread joint '" + rig.joints[end].name + "' has no bone above it");
        const Vec3 axis = along * (1.0 / length(along));
        double before = 0, after = 0, last = 0, worstTime = 0;
        for (size_t f = 0; f < clip.frames.size(); ++f) {
            auto& frame = clip.frames[f];
            const Rot local = fromQuat(frame.localRotations[end]);
            // The part of the end joint's turn, measured from rest, that spins about the bone.
            const Rot turned = local * conj(s.rest.local[end]);
            const double along2 = turned.x * axis.x + turned.y * axis.y + turned.z * axis.z;
            double twist = 2.0 * std::atan2(along2, turned.w);
            twist = wrapTurn(twist);
            if (f > 0) // stay on the same side as the frame before
                twist = last + wrapTurn(twist - last);
            last = twist;
            if (std::abs(twist) > before)
                worstTime = frame.timeSeconds;
            before = std::max(before, std::abs(twist));
            const double moved = twist * options.amount;
            const Rot share = fromRotVec(axis * moved);
            frame.localRotations[size_t(mid)] = toQuat(normalized(fromQuat(frame.localRotations[size_t(mid)]) * share));
            frame.localRotations[end] = toQuat(normalized(conj(share) * local));
            after = std::max(after, std::abs(twist - moved));
        }
        worstBefore = std::max(worstBefore, before);
        worstAfter = std::max(worstAfter, after);
        perJoint.push_back({{"joint", rig.joints[end].name},
                            {"onto", rig.joints[size_t(mid)].name},
                            {"max_twist_before_deg", before * 180.0 / kPi},
                            {"max_twist_after_deg", after * 180.0 / kPi},
                            {"worst_time_s", worstTime}});
    }
    AnimationReport report;
    report.kind = "twist_spread";
    report.value = 0;
    report.details = {{"kind", "twist_spread"},
                      {"amount", options.amount},
                      {"joints", perJoint},
                      {"max_twist_before_deg", worstBefore * 180.0 / kPi},
                      {"max_twist_after_deg", worstAfter * 180.0 / kPi},
                      {"hint", "Hands and feet keep their position and direction; the bone above takes a share "
                               "of their spin, so the skin at the wrist or ankle twists less."},
                      {"valid", true}};
    Asset posed = sampleClip(rig, clip, options.sampleTimeSeconds, options.loop);
    return {rig, std::move(clip), std::move(posed), std::move(report)};
}
ClipResult keepArmsClear(const RiggedModel& rig, const RigAnimationClip& input, const ClearOptions& options) {
    requireClip(rig, input, "keep_clear");
    if (!(options.marginM >= 0) || options.marginM > 0.2 || !(options.maxPushFraction > 0) || options.maxPushFraction > 0.5)
        throw std::invalid_argument("keep_clear margin must be 0 to 20 cm");
    const Skeleton s(rig);
    const auto& hj = s.human;
    for (int side = 0; side < 2; ++side)
        if (hj.upperArm[side] < 0 || hj.lowerArm[side] < 0 || hj.hand[side] < 0)
            throw std::invalid_argument("keep_clear needs a humanoid rig with named arms");
    const size_t nj = rig.joints.size(), nv = rig.mesh.positions.size();
    if (rig.skinJoints.size() != nv || rig.skinWeights.size() != nv)
        throw std::invalid_argument("keep_clear needs a skinned mesh");
    // Which joints belong to each arm, from the upper arm down.
    std::vector<int> armOf(nj, -1);
    for (size_t j = 0; j < nj; ++j)
        for (int up = int(j); up >= 0; up = rig.joints[size_t(up)].parent)
            for (int side = 0; side < 2; ++side)
                if (up == hj.upperArm[side])
                    armOf[j] = side;
    std::vector<uint32_t> body;
    for (size_t v = 0; v < nv; ++v) {
        double arm = 0;
        for (int k = 0; k < 4; ++k)
            if (rig.skinJoints[v][size_t(k)] < nj && armOf[rig.skinJoints[v][size_t(k)]] >= 0)
                arm += rig.skinWeights[v][size_t(k)];
        if (arm < 0.15)
            body.push_back(uint32_t(v));
    }
    if (body.empty())
        throw std::invalid_argument("keep_clear found no body to keep the arms out of");
    // The arm itself, not its clothing: a loose sleeve resting against a robe is not a fault,
    // a hand or wrist passing through it is.
    const double armLength = length(s.world(s.rest).pos[size_t(hj.hand[0])] - s.world(s.rest).pos[size_t(hj.lowerArm[0])]);
    const double thick = std::clamp(0.14 * armLength, 0.012 * s.height, 0.03 * s.height);
    const double radius[2][2] = {{thick, thick}, {thick, thick}}; // [side][forearm, hand]
    const double most = options.maxPushFraction * s.height;
    const size_t nf = input.frames.size();
    struct Probe {
        Vec3 at;
        double radius;
    };
    // How far each arm sits inside the body, measured sideways from the chest.
    auto depths = [&](const RigAnimationClip& clip, std::vector<std::array<double, 2>>& depth,
                      std::vector<std::array<Vec3, 2>>& outwardAt) {
        depth.assign(nf, {0.0, 0.0});
        outwardAt.assign(nf, {Vec3{1, 0, 0}, Vec3{-1, 0, 0}});
        for (size_t f = 0; f < nf; ++f) {
            const auto& frame = clip.frames[f];
            const Asset posed = evaluateRigPose(rig, frame.localRotations, frame.rootTranslation);
            if (posed.mesh.positions.size() != nv)
                throw std::runtime_error("keep_clear: the posed mesh lost its vertices");
            const auto w = s.world(s.pose(frame));
            const BodyAxes chest = chestAxes(hj, w.pos, s.handed);
            if (!chest.known)
                continue;
            for (int side = 0; side < 2; ++side) {
                const Vec3 out = chest.left * (side == 0 ? 1.0 : -1.0);
                outwardAt[f][size_t(side)] = out;
                const Vec3 elbow = w.pos[size_t(hj.lowerArm[side])], wrist = w.pos[size_t(hj.hand[side])];
                Vec3 palm = wrist;
                size_t fingers = 0;
                for (size_t j = 0; j < nj; ++j)
                    if (rig.joints[j].parent == hj.hand[side]) {
                        palm = palm + w.pos[j];
                        ++fingers;
                    }
                palm = palm * (1.0 / double(fingers + 1));
                const Probe probes[] = {{elbow + (wrist - elbow) * 0.8, radius[side][0]},
                                        {wrist, radius[side][1]},
                                        {palm + (palm - wrist) * 0.6, radius[side][1]}};
                double worst = 0;
                for (const auto& probe : probes) {
                    const double reach = probe.radius + 0.01;
                    double surface = -1e30;
                    for (uint32_t v : body) {
                        const Vec3 d = posed.mesh.positions[v] - probe.at;
                        const double sideways = dot(d, out);
                        if (sideways < -reach || sideways <= surface)
                            continue;
                        const Vec3 off = d - out * sideways;
                        if (dot(off, off) < reach * reach)
                            surface = sideways;
                    }
                    if (surface > -1e29)
                        worst = std::max(worst, surface + probe.radius + options.marginM);
                }
                depth[f][size_t(side)] = worst;
            }
        }
    };
    RigAnimationClip clip = input;
    std::vector<std::array<double, 2>> before, now;
    std::vector<std::array<Vec3, 2>> outward;
    depths(clip, before, outward);
    now = before;
    std::vector<std::array<double, 2>> pushed(nf, {0.0, 0.0});
    size_t tooDeep = 0;
    for (int pass = 0; pass < 3; ++pass) {
        bool any = false;
        for (int side = 0; side < 2; ++side) {
            std::vector<double> want(nf);
            for (size_t f = 0; f < nf; ++f) {
                double d = now[f][size_t(side)];
                if (pushed[f][size_t(side)] + d > most) { // arms crossed or hugging: not a slip to correct
                    if (pass == 0)
                        ++tooDeep;
                    d = 0;
                }
                want[f] = d;
            }
            // Take the most needed nearby, then smooth, so the arm eases out and back.
            std::vector<double> widest(nf), smooth(nf);
            for (size_t f = 0; f < nf; ++f)
                for (long k = -3; k <= 3; ++k)
                    widest[f] = std::max(widest[f], want[size_t(std::clamp<long>(long(f) + k, 0, long(nf) - 1))]);
            for (size_t f = 0; f < nf; ++f) {
                double sum = 0;
                for (long k = -3; k <= 3; ++k)
                    sum += widest[size_t(std::clamp<long>(long(f) + k, 0, long(nf) - 1))];
                smooth[f] = sum / 7.0;
            }
            for (size_t f = 0; f < nf; ++f) {
                if (smooth[f] < 1e-5)
                    continue;
                any = true;
                Pose pose = s.pose(clip.frames[f]);
                const auto w = s.world(pose);
                const Vec3 out = outward[f][size_t(side)];
                const size_t hand = size_t(hj.hand[side]);
                ReachAim aim;
                aim.hint = w.pos[size_t(hj.lowerArm[side])] + out * (smooth[f] * 1.5); // the elbow leads the way out
                reachJoint(s, pose, hand, w.pos[hand] + out * smooth[f], aim);
                clip.frames[f] = s.frame(pose, clip.frames[f].timeSeconds);
                pushed[f][size_t(side)] += smooth[f];
            }
        }
        if (!any)
            break;
        depths(clip, now, outward);
    }
    double worstBefore = 0, worstAfter = 0, worstPush = 0, timeBefore = 0;
    size_t framesBefore = 0, framesAfter = 0;
    for (size_t f = 0; f < nf; ++f) {
        const double b = std::max(before[f][0], before[f][1]) - options.marginM,
                     a = std::max(now[f][0], now[f][1]) - options.marginM;
        if (b > worstBefore)
            worstBefore = b, timeBefore = input.frames[f].timeSeconds;
        worstAfter = std::max(worstAfter, a);
        framesBefore += b > 0;
        framesAfter += a > 1e-3;
        worstPush = std::max({worstPush, pushed[f][0], pushed[f][1]});
    }
    AnimationReport report;
    report.kind = "keep_clear";
    report.value = worstAfter;
    report.valid = worstAfter <= 0.01;
    report.details = {{"kind", "keep_clear"},
                      {"max_overlap_before_m", worstBefore},
                      {"worst_time_s", timeBefore},
                      {"frames_overlapping_before", framesBefore},
                      {"max_overlap_after_m", worstAfter},
                      {"frames_overlapping_after", framesAfter},
                      {"max_push_m", worstPush},
                      {"left_too_deep_frames", tooDeep},
                      {"frames", nf},
                      {"arm_radius_m", thick},
                      {"hint", worstAfter <= 0.01
                                   ? "Hands and forearms stay outside the body."
                                   : "An arm still overlaps the body. If the pose crosses the body on purpose that "
                                     "is expected; otherwise raise the margin or check the character's skin weights."},
                      {"valid", report.valid}};
    Asset posed = sampleClip(rig, clip, options.sampleTimeSeconds, options.loop);
    return {rig, std::move(clip), std::move(posed), std::move(report)};
}
} // namespace forge
