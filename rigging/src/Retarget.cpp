#include "forge/FBX.hpp"
#include "forge/Retarget.hpp"
#include "AnimationTimeline.hpp"
#include "GLBScene.hpp"
#include "HumanoidBones.hpp"
#include "WristAudit.hpp"
#include <algorithm>
#include <cgltf.h>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

namespace forge {
namespace {
using Quat = std::array<float, 4>;
using Mat4 = std::array<float, 16>;

using detail::canonicalizeBoneToken;
using detail::classifyHumanoidBone;
using detail::HumanoidBone;

static Vec3 vAdd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 vSub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 vMul(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static double vDot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 vCross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static double vLen(Vec3 a) { return std::sqrt(vDot(a, a)); }
static Vec3 vUnit(Vec3 a, Vec3 fb = {0, 1, 0}) {
    double l = vLen(a);
    return l > 1e-10 ? Vec3{a.x / l, a.y / l, a.z / l} : fb;
}

static Quat qNorm(Quat q) {
    float l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!std::isfinite(l) || l < 1e-8f) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    return {q[0] / l, q[1] / l, q[2] / l, q[3] / l};
}

static Quat qConj(Quat q) { return {-q[0], -q[1], -q[2], q[3]}; }

static Quat qMul(Quat a, Quat b) {
    return qNorm({a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
                  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
                  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]});
}

static Vec3 qRotate(Quat q, Vec3 v) {
    Vec3 qv{q[0], q[1], q[2]};
    Vec3 uv = vCross(qv, v);
    Vec3 uuv = vCross(qv, uv);
    return vAdd(v, vAdd(vMul(uv, 2.0 * double(q[3])), vMul(uuv, 2.0)));
}

static Quat qFromTo(Vec3 fromVec, Vec3 toVec) {
    Vec3 u = vUnit(fromVec, {1, 0, 0});
    Vec3 v = vUnit(toVec, {1, 0, 0});
    double d = std::clamp(vDot(u, v), -1.0, 1.0);
    if (d > 0.999999) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    if (d < -0.999999) {
        Vec3 ortho = std::abs(u.x) > 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
        Vec3 axis = vUnit(vCross(u, ortho));
        return {float(axis.x), float(axis.y), float(axis.z), 0.0f};
    }
    Vec3 c = vCross(u, v);
    double s = std::sqrt((1.0 + d) * 2.0);
    return qNorm({float(c.x / s), float(c.y / s), float(c.z / s), float(s * 0.5)});
}

static Quat qSlerp(Quat a, Quat b, float t) {
    float dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    if (dot < 0.0f) {
        b = {-b[0], -b[1], -b[2], -b[3]};
        dot = -dot;
    }
    if (dot > 0.9995f) {
        return qNorm({a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t,
                      a[3] + (b[3] - a[3]) * t});
    }
    float theta = std::acos(std::clamp(dot, -1.0f, 1.0f));
    float sinT = std::sin(theta);
    float wa = std::sin((1.0f - t) * theta) / sinT;
    float wb = std::sin(t * theta) / sinT;
    return qNorm({a[0] * wa + b[0] * wb, a[1] * wa + b[1] * wb, a[2] * wa + b[2] * wb,
                  a[3] * wa + b[3] * wb});
}

static void computeTargetFK(const RiggedModel& rig, const std::vector<Quat>& localRots,
                            Vec3 rootPos, std::vector<Vec3>& outWorldPos,
                            std::vector<Quat>& outWorldRot) {
    const auto world = computeRigWorldMatrices(rig, localRots, rootPos);
    outWorldPos.resize(world.size());
    outWorldRot.resize(world.size());
    for (size_t j = 0; j < world.size(); ++j) {
        const auto& m = world[j];
        outWorldPos[j] = {m[12], m[13], m[14]};
        outWorldRot[j] = rotationFromRigMatrix(m.data());
    }
}

static void solveTwoBoneChainIK(const RiggedModel& rig, int upperIdx, int midIdx, int endIdx,
                                Vec3 goalWorldPos, Vec3 poleDirWorld, Vec3& ioRootPos,
                                std::vector<Quat>& ioLocalRots) {
    if (upperIdx < 0 || midIdx < 0 || endIdx < 0) {
        return;
    }
    std::vector<Vec3> wPos;
    std::vector<Quat> wRot;
    computeTargetFK(rig, ioLocalRots, ioRootPos, wPos, wRot);

    Quat origEndWorldRot = wRot[size_t(endIdx)];
    Vec3 A = wPos[size_t(upperIdx)];
    Vec3 B = wPos[size_t(midIdx)];
    Vec3 C = wPos[size_t(endIdx)];

    if (vLen(vSub(goalWorldPos, C)) < 1e-6) {
        return;
    }
    double L1 = vLen(vSub(B, A));
    double L2 = vLen(vSub(C, B));
    if (L1 < 1e-5 || L2 < 1e-5) {
        return;
    }

    Vec3 toGoal = vSub(goalWorldPos, A);
    double rawDist = vLen(toGoal);
    double minReach = std::abs(L1 - L2) + 1e-4;
    double maxReach = (L1 + L2) * 0.9995;
    double D = std::clamp(rawDist, minReach, maxReach);
    Vec3 u = vUnit(toGoal, {0, -1, 0});

    // Keep the knee/elbow on the source pose's side of the limb. A fixed
    // world pole reverses the bend when a character turns around.
    Vec3 limbAxis = vUnit(vSub(C, A));
    Vec3 upper = vSub(B, A);
    Vec3 bend = vSub(upper, vMul(limbAxis, vDot(upper, limbAxis)));
    if (vLen(bend) > 1e-4 * (L1 + L2)) {
        poleDirWorld = bend;
    }
    Vec3 polePerp = vSub(poleDirWorld, vMul(u, vDot(poleDirWorld, u)));
    if (vLen(polePerp) < 1e-6) {
        polePerp = std::abs(u.z) < 0.9 ? Vec3{0, 0, -1} : Vec3{1, 0, 0};
        polePerp = vSub(polePerp, vMul(u, vDot(polePerp, u)));
    }
    Vec3 pHat = vUnit(polePerp);

    double cosAlpha = std::clamp((L1 * L1 + D * D - L2 * L2) / (2.0 * L1 * D), -1.0, 1.0);
    double sinAlpha = std::sqrt(std::max(0.0, 1.0 - cosAlpha * cosAlpha));

    Vec3 solvedB = vAdd(A, vMul(vAdd(vMul(u, cosAlpha), vMul(pHat, sinAlpha)), L1));
    Vec3 solvedC = vAdd(A, vMul(u, D));

    // 1. Rotate upper joint in world space so (B - A) swings onto (solvedB - A)
    Quat swingUpper = qFromTo(vSub(B, A), vSub(solvedB, A));
    Quat newUpperWorld = qMul(swingUpper, wRot[size_t(upperIdx)]);
    int upParent = rig.joints[size_t(upperIdx)].parent;
    Quat upParentWorld = upParent >= 0 ? wRot[size_t(upParent)] : Quat{0, 0, 0, 1};
    ioLocalRots[size_t(upperIdx)] = qMul(qConj(upParentWorld), newUpperWorld);

    // Re-evaluate FK after upper rotation
    computeTargetFK(rig, ioLocalRots, ioRootPos, wPos, wRot);
    Vec3 midPosNow = wPos[size_t(midIdx)];
    Vec3 endPosNow = wPos[size_t(endIdx)];

    // 2. Rotate mid joint in world space so (endPosNow - midPosNow) swings onto (solvedC -
    // midPosNow)
    Quat swingMid = qFromTo(vSub(endPosNow, midPosNow), vSub(solvedC, midPosNow));
    Quat newMidWorld = qMul(swingMid, wRot[size_t(midIdx)]);
    int midParent = rig.joints[size_t(midIdx)].parent;
    Quat midParentWorld = midParent >= 0 ? wRot[size_t(midParent)] : Quat{0, 0, 0, 1};
    ioLocalRots[size_t(midIdx)] = qMul(qConj(midParentWorld), newMidWorld);

    // 3. Preserve world orientation of end effector (e.g. flat foot on ground)
    computeTargetFK(rig, ioLocalRots, ioRootPos, wPos, wRot);
    int endParent = rig.joints[size_t(endIdx)].parent;
    if (endParent >= 0) {
        ioLocalRots[size_t(endIdx)] = qMul(qConj(wRot[size_t(endParent)]), origEndWorldRot);
    }
}

static void sampleSourceGLBAtTime(cgltf_data* data, const cgltf_animation* anim, double timeSec) {
    for (size_t ch = 0; ch < anim->channels_count; ch++) {
        const auto& c = anim->channels[ch];
        if (!c.target_node || !c.sampler || !c.sampler->input || !c.sampler->output) {
            continue;
        }
        if (c.target_path == cgltf_animation_path_type_weights) {
            continue;
        }
        const auto& samp = *c.sampler;
        size_t cnt = samp.input->count;
        if (cnt == 0) {
            continue;
        }
        float t0{}, t1{};
        cgltf_accessor_read_float(samp.input, 0, &t0, 1);
        cgltf_accessor_read_float(samp.input, cnt - 1, &t1, 1);
        float t = std::clamp(float(timeSec), t0, t1);
        size_t a = 0, b = cnt - 1;
        while (a + 1 < b) {
            size_t mid = (a + b) / 2;
            float tm{};
            cgltf_accessor_read_float(samp.input, mid, &tm, 1);
            if (tm <= t) {
                a = mid;
            } else {
                b = mid;
            }
        }
        if (cnt == 1) {
            b = a;
        }
        float ta{}, tb{};
        cgltf_accessor_read_float(samp.input, a, &ta, 1);
        cgltf_accessor_read_float(samp.input, b, &tb, 1);
        float dt = tb - ta, alpha = dt > 1e-6f ? (t - ta) / dt : 0.0f;
        int comps = c.target_path == cgltf_animation_path_type_rotation ? 4 : 3;
        bool cubic = samp.interpolation == cgltf_interpolation_type_cubic_spline;
        float va[4]{}, vb[4]{}, v[4]{};
        cgltf_accessor_read_float(samp.output, a * (cubic ? 3 : 1) + (cubic ? 1 : 0), va, comps);
        cgltf_accessor_read_float(samp.output, b * (cubic ? 3 : 1) + (cubic ? 1 : 0), vb, comps);
        if (cubic) {
            float out[4]{}, in[4]{};
            cgltf_accessor_read_float(samp.output, 3 * a + 2, out, comps);
            cgltf_accessor_read_float(samp.output, 3 * b, in, comps);
            float t2 = alpha * alpha, t3 = t2 * alpha;
            for (int i = 0; i < comps; ++i) {
                v[i] = (2 * t3 - 3 * t2 + 1) * va[i] + (t3 - 2 * t2 + alpha) * dt * out[i] +
                       (-2 * t3 + 3 * t2) * vb[i] + (t3 - t2) * dt * in[i];
            }
        } else if (samp.interpolation == cgltf_interpolation_type_step) {
            std::copy_n(t >= tb ? vb : va, comps, v);
        } else if (comps == 4) {
            Quat qa{va[0], va[1], va[2], va[3]}, qb{vb[0], vb[1], vb[2], vb[3]};
            Quat qm = qSlerp(qa, qb, alpha);
            std::copy_n(qm.begin(), 4, v);
        } else {
            for (int i = 0; i < comps; i++) {
                v[i] = va[i] + (vb[i] - va[i]) * alpha;
            }
        }
        auto& node = *c.target_node;
        if (comps == 4) {
            Quat qn = qNorm({v[0], v[1], v[2], v[3]});
            std::copy_n(qn.begin(), 4, node.rotation);
            node.has_rotation = 1;
        } else if (c.target_path == cgltf_animation_path_type_translation) {
            std::copy_n(v, 3, node.translation);
            node.has_translation = 1;
        } else if (c.target_path == cgltf_animation_path_type_scale) {
            std::copy_n(v, 3, node.scale);
            node.has_scale = 1;
        }
    }
    (void)data;
}
} // namespace

RetargetResult retargetAnimation(const RiggedModel& targetRig, const std::string& sourcePath,
                                 const RetargetOptions& options) {
    // An FBX source is read through a motion-only GLB of its skeleton and animation.
    const std::string sourceGLBPath = motionSourceAsGLB(sourcePath);
    detail::WristAudit wrists(options.maxWristBendDeg);
    if (targetRig.joints.empty()) {
        throw std::invalid_argument("target rig has no joints");
    }
    cgltf_options opts{};
    cgltf_data* raw = nullptr;
    if (cgltf_parse_file(&opts, sourceGLBPath.c_str(), &raw) != cgltf_result_success) {
        throw std::runtime_error("cannot parse source motion GLB: " + sourceGLBPath);
    }
    std::unique_ptr<cgltf_data, decltype(&cgltf_free)> srcData(raw, cgltf_free);
    if (cgltf_load_buffers(&opts, raw, sourceGLBPath.c_str()) != cgltf_result_success ||
        cgltf_validate(raw) != cgltf_result_success) {
        throw std::runtime_error("source motion GLB validation failed: " + sourceGLBPath);
    }
    if (raw->animations_count == 0) {
        throw std::invalid_argument("source GLB contains no animations: " + sourceGLBPath);
    }

    const cgltf_animation* srcAnim = &raw->animations[0];
    if (!options.clipName.empty()) {
        srcAnim = nullptr;
        for (size_t i = 0; i < raw->animations_count; i++) {
            if ((raw->animations[i].name && options.clipName == raw->animations[i].name) ||
                options.clipName == std::to_string(i)) {
                srcAnim = &raw->animations[i];
                break;
            }
        }
        if (!srcAnim) {
            throw std::invalid_argument("source clip not found: " + options.clipName);
        }
    }

    const double duration = detail::validateAnimationTimeline(*srcAnim);

    // 1. Map source & target humanoid bones + record rest world poses
    std::map<HumanoidBone, size_t> srcBoneNode;
    std::map<HumanoidBone, Vec3> srcRestPos;
    // Exact names retain extra spine joints, fingers and twist chains. Only
    // use unique names from the skin, or from scene nodes for motion-only files.
    std::set<const cgltf_node*> skinNodes;
    const auto nodes = detail::activeSceneNodes(*raw);
    for (const auto* node : nodes) {
        if (node->mesh && node->skin)
            skinNodes.insert(node->skin->joints, node->skin->joints + node->skin->joints_count);
    }
    const size_t noNode = raw->nodes_count;
    std::map<std::string, size_t> namedNodes;
    for (const auto* entry : nodes) {
        const auto& node = *entry;
        const size_t n = entry - raw->nodes;
        if (!node.name || (!skinNodes.empty() && !skinNodes.contains(&node))) {
            continue;
        }
        const auto token = canonicalizeBoneToken(node.name);
        if (!namedNodes.emplace(token, n).second) {
            namedNodes[token] = noNode;
        }
        auto hb = classifyHumanoidBone(node.name);
        if (hb && !srcBoneNode.contains(*hb)) {
            srcBoneNode[*hb] = n;
            float w[16];
            cgltf_node_transform_world(&node, w);
            srcRestPos[*hb] = {w[12], w[13], w[14]};
        }
    }

    std::map<HumanoidBone, int> tgtBoneIdx;
    for (size_t j = 0; j < targetRig.joints.size(); j++) {
        auto hb = classifyHumanoidBone(targetRig.joints[j].name);
        if (hb && !tgtBoneIdx.contains(*hb)) {
            tgtBoneIdx[*hb] = int(j);
        }
    }

    size_t mappedCount = 0;
    for (int b = 0; b < int(HumanoidBone::Count); b++) {
        auto hb = static_cast<HumanoidBone>(b);
        if (srcBoneNode.contains(hb) && tgtBoneIdx.contains(hb)) {
            mappedCount++;
        }
    }
    if (mappedCount == 0) {
        throw std::invalid_argument(
            "retarget failed: zero overlapping humanoid bones between source and target rigs");
    }

    std::vector<Quat> tgtRestLocal(targetRig.joints.size());
    for (size_t j = 0; j < targetRig.joints.size(); j++) {
        tgtRestLocal[j] = targetRig.joints[j].localRotation;
    }
    Vec3 tgtRestRootPos = targetRig.joints[rigMotionRoot(targetRig)].localTranslation;
    std::vector<Vec3> tgtRestWorldPos;
    std::vector<Quat> tgtRestWorldRot;
    computeTargetFK(targetRig, tgtRestLocal, tgtRestRootPos, tgtRestWorldPos, tgtRestWorldRot);

    std::vector<size_t> sourceForJoint(targetRig.joints.size(), noNode);
    std::set<size_t> usedSource;
    for (size_t j = 0; j < targetRig.joints.size(); ++j) {
        auto named = namedNodes.find(canonicalizeBoneToken(targetRig.joints[j].name));
        if (named != namedNodes.end() && named->second != noNode &&
            usedSource.insert(named->second).second) {
            sourceForJoint[j] = named->second;
        }
    }
    for (const auto& [hb, j] : tgtBoneIdx) {
        auto src = srcBoneNode.find(hb);
        if (sourceForJoint[j] == noNode && src != srcBoneNode.end() &&
            usedSource.insert(src->second).second) {
            sourceForJoint[j] = src->second;
        }
    }
    std::vector<Quat> srcRestRot(targetRig.joints.size());
    for (size_t j = 0; j < sourceForJoint.size(); ++j) {
        if (sourceForJoint[j] != noNode) {
            float w[16];
            cgltf_node_transform_world(&raw->nodes[sourceForJoint[j]], w);
            srcRestRot[j] = rotationFromRigMatrix(w);
        }
    }

    // Convert world rotation deltas and travel directions between the two
    // characters' body frames, leaving the target's neutral pose intact.
    // When a character already stands upright along +Y, keep world gravity
    // vertical so a forward-leaning pelvis or hunched hood never pitches the
    // floor plane or tips the head backward during walks.
    auto bodyFrame = [](const std::map<HumanoidBone, Vec3>& rest) -> std::optional<Quat> {
        if (!rest.contains(HumanoidBone::Hips) || !rest.contains(HumanoidBone::Head) ||
            !rest.contains(HumanoidBone::LeftUpperLeg) ||
            !rest.contains(HumanoidBone::RightUpperLeg)) {
            return std::nullopt;
        }
        Vec3 upRaw = vUnit(vSub(rest.at(HumanoidBone::Head), rest.at(HumanoidBone::Hips)));
        Vec3 up = upRaw.y > 0.85 ? Vec3{0, 1, 0} : upRaw;
        Vec3 across =
            vSub(rest.at(HumanoidBone::LeftUpperLeg), rest.at(HumanoidBone::RightUpperLeg));
        Vec3 front = vCross(across, up);
        if (vLen(front) < 1e-6) {
            return std::nullopt;
        }
        front = vUnit(front);
        across = vCross(up, front);
        Mat4 basis{float(across.x),
                   float(across.y),
                   float(across.z),
                   0,
                   float(up.x),
                   float(up.y),
                   float(up.z),
                   0,
                   float(front.x),
                   float(front.y),
                   float(front.z),
                   0,
                   0,
                   0,
                   0,
                   1};
        return rotationFromRigMatrix(basis.data());
    };
    std::map<HumanoidBone, Vec3> tgtRestPos;
    for (const auto& [hb, j] : tgtBoneIdx) {
        tgtRestPos[hb] = tgtRestWorldPos[j];
    }
    auto srcFrame = bodyFrame(srcRestPos);
    auto tgtFrame = bodyFrame(tgtRestPos);
    Quat sourceToTarget =
        srcFrame && tgtFrame ? qMul(*tgtFrame, qConj(*srcFrame)) : Quat{0, 0, 0, 1};

    // Leg-length ratio for root translation scaling
    auto chainLen = [](Vec3 hip, Vec3 knee, Vec3 ankle) {
        return vLen(vSub(knee, hip)) + vLen(vSub(ankle, knee));
    };
    double srcLegLen = 0.85, tgtLegLen = 0.85;
    if (srcRestPos.contains(HumanoidBone::LeftUpperLeg) &&
        srcRestPos.contains(HumanoidBone::LeftLowerLeg) &&
        srcRestPos.contains(HumanoidBone::LeftFoot)) {
        srcLegLen = std::max(0.05, chainLen(srcRestPos[HumanoidBone::LeftUpperLeg],
                                            srcRestPos[HumanoidBone::LeftLowerLeg],
                                            srcRestPos[HumanoidBone::LeftFoot]));
    }
    if (tgtBoneIdx.contains(HumanoidBone::LeftUpperLeg) &&
        tgtBoneIdx.contains(HumanoidBone::LeftLowerLeg) &&
        tgtBoneIdx.contains(HumanoidBone::LeftFoot)) {
        tgtLegLen =
            std::max(0.05, chainLen(tgtRestWorldPos[size_t(tgtBoneIdx[HumanoidBone::LeftUpperLeg])],
                                    tgtRestWorldPos[size_t(tgtBoneIdx[HumanoidBone::LeftLowerLeg])],
                                    tgtRestWorldPos[size_t(tgtBoneIdx[HumanoidBone::LeftFoot])]));
    }
    double legScale = tgtLegLen / srcLegLen;

    double fps = std::clamp(options.sampleFps, 12.0, 120.0);
    size_t numFrames =
        duration > 0 ? std::max<size_t>(2, size_t(std::round(duration * fps)) + 1) : 1;

    // Sample source clip & transfer world-space deltas
    RigAnimationClip outClip;
    outClip.name = srcAnim->name ? srcAnim->name : "retargeted";
    outClip.durationSeconds = duration;
    outClip.frames.resize(numFrames);

    std::vector<Vec3> srcLeftFootTraj(numFrames), srcRightFootTraj(numFrames);
    double minSrcFootY = INFINITY;

    Vec3 srcRestHips =
        srcRestPos.contains(HumanoidBone::Hips) ? srcRestPos[HumanoidBone::Hips] : Vec3{0, 0.9, 0};

    for (size_t f = 0; f < numFrames; f++) {
        double t = numFrames > 1 ? (double(f) / double(numFrames - 1)) * duration : 0.0;
        sampleSourceGLBAtTime(raw, srcAnim, t);

        std::map<HumanoidBone, Vec3> curSrcPos;
        for (const auto& [hb, nodeIdx] : srcBoneNode) {
            float w[16];
            cgltf_node_transform_world(&raw->nodes[nodeIdx], w);
            curSrcPos[hb] = {w[12], w[13], w[14]};
        }

        if (curSrcPos.contains(HumanoidBone::LeftFoot)) {
            srcLeftFootTraj[f] = curSrcPos[HumanoidBone::LeftFoot];
            minSrcFootY = std::min(minSrcFootY, srcLeftFootTraj[f].y);
        }
        if (curSrcPos.contains(HumanoidBone::RightFoot)) {
            srcRightFootTraj[f] = curSrcPos[HumanoidBone::RightFoot];
            minSrcFootY = std::min(minSrcFootY, srcRightFootTraj[f].y);
        }

        Vec3 rootPos = tgtRestRootPos;
        if (curSrcPos.contains(HumanoidBone::Hips)) {
            Vec3 hipDelta = vSub(curSrcPos[HumanoidBone::Hips], srcRestHips);
            rootPos = vAdd(tgtRestRootPos, vMul(qRotate(sourceToTarget, hipDelta), legScale));
        }

        // Compute desired world rotations on target joints topologically
        std::vector<Quat> localRots = tgtRestLocal;
        std::vector<Vec3> wPos;
        std::vector<Quat> wRot;
        computeTargetFK(targetRig, localRots, rootPos, wPos, wRot);

        std::vector<uint8_t> solved(targetRig.joints.size(), 0);
        auto transferJoint = [&](auto& self, size_t j) -> void {
            if (solved[j]) {
                return;
            }
            int p = targetRig.joints[j].parent;
            if (p >= 0) {
                self(self, size_t(p));
            }
            Quat parentWorld = p >= 0 ? wRot[size_t(p)] : Quat{0, 0, 0, 1};
            size_t source = sourceForJoint[j];
            if (source != noNode) {
                float w[16];
                cgltf_node_transform_world(&raw->nodes[source], w);
                Quat delta = qMul(rotationFromRigMatrix(w), qConj(srcRestRot[j]));
                Quat targetDelta = qMul(sourceToTarget, qMul(delta, qConj(sourceToTarget)));
                Quat desiredWorld = qMul(targetDelta, tgtRestWorldRot[j]);
                localRots[j] = qMul(qConj(parentWorld), desiredWorld);
                wRot[j] = qMul(parentWorld, localRots[j]);
            } else {
                wRot[j] = qMul(parentWorld, localRots[j]);
            }
            solved[j] = 1;
        };
        for (size_t j = 0; j < targetRig.joints.size(); j++) {
            transferJoint(transferJoint, j);
        }

        outClip.frames[f] = {t, rootPos, std::move(localRots)};
    }

    // 2. Foot-plant phase detection + Analytical 2-Bone Leg IK + Two-Handed Weapon Grip IK
    int lUp = tgtBoneIdx.contains(HumanoidBone::LeftUpperLeg)
                  ? tgtBoneIdx[HumanoidBone::LeftUpperLeg]
                  : -1;
    int lMid = tgtBoneIdx.contains(HumanoidBone::LeftLowerLeg)
                   ? tgtBoneIdx[HumanoidBone::LeftLowerLeg]
                   : -1;
    int lFoot =
        tgtBoneIdx.contains(HumanoidBone::LeftFoot) ? tgtBoneIdx[HumanoidBone::LeftFoot] : -1;

    int rUp = tgtBoneIdx.contains(HumanoidBone::RightUpperLeg)
                  ? tgtBoneIdx[HumanoidBone::RightUpperLeg]
                  : -1;
    int rMid = tgtBoneIdx.contains(HumanoidBone::RightLowerLeg)
                   ? tgtBoneIdx[HumanoidBone::RightLowerLeg]
                   : -1;
    int rFoot =
        tgtBoneIdx.contains(HumanoidBone::RightFoot) ? tgtBoneIdx[HumanoidBone::RightFoot] : -1;

    int lArm = tgtBoneIdx.contains(HumanoidBone::LeftUpperArm)
                   ? tgtBoneIdx[HumanoidBone::LeftUpperArm]
                   : -1;
    int lFore = tgtBoneIdx.contains(HumanoidBone::LeftLowerArm)
                    ? tgtBoneIdx[HumanoidBone::LeftLowerArm]
                    : -1;
    int lHand =
        tgtBoneIdx.contains(HumanoidBone::LeftHand) ? tgtBoneIdx[HumanoidBone::LeftHand] : -1;
    int rHand =
        tgtBoneIdx.contains(HumanoidBone::RightHand) ? tgtBoneIdx[HumanoidBone::RightHand] : -1;

    double restLeftAnkleY = lFoot >= 0 ? tgtRestWorldPos[size_t(lFoot)].y : 0.07;
    double restRightAnkleY = rFoot >= 0 ? tgtRestWorldPos[size_t(rFoot)].y : 0.07;

    std::vector<bool> leftPlanted(numFrames, false), rightPlanted(numFrames, false);
    double dtFrame =
        numFrames > 1 ? std::max(1.0 / fps, duration / double(numFrames - 1)) : 1.0 / 30.0;
    if (std::isfinite(minSrcFootY)) {
        for (size_t f = 0; f < numFrames; f++) {
            size_t prev = f > 0 ? f - 1 : 0;
            double lSpeed = std::hypot(srcLeftFootTraj[f].x - srcLeftFootTraj[prev].x,
                                       srcLeftFootTraj[f].z - srcLeftFootTraj[prev].z) /
                            dtFrame;
            double rSpeed = std::hypot(srcRightFootTraj[f].x - srcRightFootTraj[prev].x,
                                       srcRightFootTraj[f].z - srcRightFootTraj[prev].z) /
                            dtFrame;
            leftPlanted[f] = srcBoneNode.contains(HumanoidBone::LeftFoot) &&
                             (srcLeftFootTraj[f].y - minSrcFootY) < 0.035 &&
                             (f == 0 || lSpeed < 0.30);
            rightPlanted[f] = srcBoneNode.contains(HumanoidBone::RightFoot) &&
                              (srcRightFootTraj[f].y - minSrcFootY) < 0.035 &&
                              (f == 0 || rSpeed < 0.30);
        }
    }

    Vec3 lockedLeftPos{}, lockedRightPos{};
    bool wasLeftPlanted = false, wasRightPlanted = false;
    MotionQualityReport qrep;
    qrep.mappedHumanoidBones = mappedCount;
    qrep.mappedJoints = usedSource.size();

    for (size_t f = 0; f < numFrames; f++) {
        auto& frame = outClip.frames[f];
        std::vector<Vec3> wPos;
        std::vector<Quat> wRot;
        computeTargetFK(targetRig, frame.localRotations, frame.rootTranslation, wPos, wRot);

        if (options.lockFeet && lFoot >= 0) {
            Vec3 curLF = wPos[size_t(lFoot)];
            if (leftPlanted[f]) {
                if (!wasLeftPlanted) {
                    lockedLeftPos = {curLF.x, restLeftAnkleY, curLF.z};
                    wasLeftPlanted = true;
                }
                qrep.plantedFramesDetected++;
                solveTwoBoneChainIK(targetRig, lUp, lMid, lFoot, lockedLeftPos, {0, 0, -1},
                                    frame.rootTranslation, frame.localRotations);
            } else {
                wasLeftPlanted = false;
                if (curLF.y < restLeftAnkleY) {
                    solveTwoBoneChainIK(targetRig, lUp, lMid, lFoot,
                                        {curLF.x, restLeftAnkleY, curLF.z}, {0, 0, -1},
                                        frame.rootTranslation, frame.localRotations);
                }
            }
        }

        computeTargetFK(targetRig, frame.localRotations, frame.rootTranslation, wPos, wRot);
        if (options.lockFeet && rFoot >= 0) {
            Vec3 curRF = wPos[size_t(rFoot)];
            if (rightPlanted[f]) {
                if (!wasRightPlanted) {
                    lockedRightPos = {curRF.x, restRightAnkleY, curRF.z};
                    wasRightPlanted = true;
                }
                qrep.plantedFramesDetected++;
                solveTwoBoneChainIK(targetRig, rUp, rMid, rFoot, lockedRightPos, {0, 0, -1},
                                    frame.rootTranslation, frame.localRotations);
            } else {
                wasRightPlanted = false;
                if (curRF.y < restRightAnkleY) {
                    solveTwoBoneChainIK(targetRig, rUp, rMid, rFoot,
                                        {curRF.x, restRightAnkleY, curRF.z}, {0, 0, -1},
                                        frame.rootTranslation, frame.localRotations);
                }
            }
        }

        // Optional two-handed weapon off-hand IK lock
        if ((options.twoHandGripOffsetFromRight.has_value() ||
             options.leftHandWorldTarget.has_value()) &&
            lArm >= 0 && lFore >= 0 && lHand >= 0) {
            computeTargetFK(targetRig, frame.localRotations, frame.rootTranslation, wPos, wRot);
            Vec3 gripGoal = options.leftHandWorldTarget.value_or(Vec3{});
            if (options.twoHandGripOffsetFromRight.has_value() && rHand >= 0) {
                gripGoal = vAdd(wPos[size_t(rHand)],
                                qRotate(wRot[size_t(rHand)], *options.twoHandGripOffsetFromRight));
            }
            solveTwoBoneChainIK(targetRig, lArm, lFore, lHand, gripGoal, {0, -0.3, 1.0},
                                frame.rootTranslation, frame.localRotations);
            computeTargetFK(targetRig, frame.localRotations, frame.rootTranslation, wPos, wRot);
            double gripErr = vLen(vSub(wPos[size_t(lHand)], gripGoal));
            qrep.maxGripErrorM = std::max(qrep.maxGripErrorM, gripErr);
            if (gripErr > 0.015 && qrep.hint.empty()) {
                qrep.hint = "target left arm cannot reach weapon secondary grip socket (gap=" +
                            std::to_string(gripErr) + "m); move secondary grip closer to main grip";
            }
        }

        // Ensure quaternion continuity across frames (no antipodal flips)
        if (f > 0) {
            const auto& prevRots = outClip.frames[f - 1].localRotations;
            for (size_t j = 0; j < frame.localRotations.size(); j++) {
                auto& q = frame.localRotations[j];
                const auto& pq = prevRots[j];
                float d = q[0] * pq[0] + q[1] * pq[1] + q[2] * pq[2] + q[3] * pq[3];
                if (d < 0.0f) {
                    q = {-q[0], -q[1], -q[2], -q[3]};
                    d = -d;
                }
                double jumpDeg =
                    2.0 * std::acos(std::clamp(double(d), 0.0, 1.0)) * (180.0 / 3.141592653589793);
                qrep.maxAngularJumpDeg = std::max(qrep.maxAngularJumpDeg, jumpDeg);
            }
        }
    }

    if (targetRig.archetype == "humanoid") {
        std::vector<detail::MotionJoint> joints;
        for (size_t i = 0; i < targetRig.joints.size(); ++i) {
            const auto& joint = targetRig.joints[i];
            joints.push_back({int(i), joint.parent, joint.name});
        }
        wrists.addSkin(joints, [&](int j) { return tgtRestWorldPos[j]; });
    }

    // 3. Measure the final target pose after both IK passes.
    Vec3 prevLF{}, prevRF{};
    for (size_t f = 0; f < numFrames; f++) {
        std::vector<Vec3> wPos;
        std::vector<Quat> wRot;
        computeTargetFK(targetRig, outClip.frames[f].localRotations,
                        outClip.frames[f].rootTranslation, wPos, wRot);
        if (wrists.available()) {
            const auto& frame = outClip.frames[f];
            wrists.observe([&](int j) { return wPos[j]; }, f, frame.timeSeconds, true);
            if (f + 1 < numFrames) {
                const auto& next = outClip.frames[f + 1];
                auto middle = frame.localRotations;
                for (size_t j = 0; j < middle.size(); ++j)
                    middle[j] = qSlerp(middle[j], next.localRotations[j], .5f);
                std::vector<Vec3> midPos;
                std::vector<Quat> midRot;
                computeTargetFK(targetRig, middle,
                                vMul(vAdd(frame.rootTranslation, next.rootTranslation), .5), midPos,
                                midRot);
                wrists.observe([&](int j) { return midPos[j]; }, f,
                               (frame.timeSeconds + next.timeSeconds) * .5, false);
            }
        }
        if (lFoot >= 0) {
            Vec3 lf = wPos[size_t(lFoot)];
            if (f > 0 && leftPlanted[f] && leftPlanted[f - 1]) {
                qrep.maxFootSkateM =
                    std::max(qrep.maxFootSkateM, std::hypot(lf.x - prevLF.x, lf.z - prevLF.z));
            }
            if (lf.y < restLeftAnkleY - 1e-3) {
                qrep.maxFloorPenetrationM =
                    std::max(qrep.maxFloorPenetrationM, restLeftAnkleY - lf.y);
            }
            prevLF = lf;
        }
        if (rFoot >= 0) {
            Vec3 rf = wPos[size_t(rFoot)];
            if (f > 0 && rightPlanted[f] && rightPlanted[f - 1]) {
                qrep.maxFootSkateM =
                    std::max(qrep.maxFootSkateM, std::hypot(rf.x - prevRF.x, rf.z - prevRF.z));
            }
            if (rf.y < restRightAnkleY - 1e-3) {
                qrep.maxFloorPenetrationM =
                    std::max(qrep.maxFloorPenetrationM, restRightAnkleY - rf.y);
            }
            prevRF = rf;
        }
    }

    qrep.wristBend = wrists.report(outClip.name);
    if (!wrists.valid()) {
        if (!qrep.hint.empty())
            qrep.hint += " ";
        qrep.hint += "Inspect the forearm and hand in the target clip: " + qrep.wristBend.dump();
    }
    qrep.valid =
        (wrists.valid() && qrep.maxFootSkateM <= 0.005 && qrep.maxFloorPenetrationM <= 0.005 &&
         qrep.maxAngularJumpDeg < 135.0 && qrep.maxGripErrorM <= 0.015);
    return {targetRig, std::move(outClip), qrep};
}

Asset sampleRetargetedClip(const RetargetResult& retargeted, double seconds, bool loop) {
    const auto& clip = retargeted.clip;
    if (clip.frames.empty()) {
        throw std::invalid_argument("retargeted clip has no frames");
    }
    double evalT = std::max(0.0, seconds);
    if (loop && clip.durationSeconds > 1e-6) {
        evalT = std::fmod(evalT, clip.durationSeconds);
    } else {
        evalT = std::min(evalT, clip.durationSeconds);
    }

    size_t a = 0, b = clip.frames.size() - 1;
    while (a + 1 < b) {
        size_t mid = (a + b) / 2;
        if (clip.frames[mid].timeSeconds <= evalT) {
            a = mid;
        } else {
            b = mid;
        }
    }
    double ta = clip.frames[a].timeSeconds, tb = clip.frames[b].timeSeconds;
    float alpha = (tb > ta + 1e-8) ? float((evalT - ta) / (tb - ta)) : 0.0f;

    const auto& fa = clip.frames[a];
    const auto& fb = clip.frames[b];
    Vec3 root{fa.rootTranslation.x + (fb.rootTranslation.x - fa.rootTranslation.x) * alpha,
              fa.rootTranslation.y + (fb.rootTranslation.y - fa.rootTranslation.y) * alpha,
              fa.rootTranslation.z + (fb.rootTranslation.z - fa.rootTranslation.z) * alpha};
    size_t nj = retargeted.targetRig.joints.size();
    std::vector<Quat> rots(nj);
    for (size_t j = 0; j < nj; j++) {
        rots[j] = qSlerp(fa.localRotations[j], fb.localRotations[j], alpha);
    }
    return evaluateRigPose(retargeted.targetRig, rots, root);
}
} // namespace forge
