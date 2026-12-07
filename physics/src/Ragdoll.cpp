// clang-format off
#include <Jolt/Jolt.h>
// clang-format on
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include "RigMath.hpp"
#include "forge/Animate.hpp"
#include "forge/MotionPhysics.hpp"
#include "forge/Physics.hpp"
#include "forge/PoseLimits.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace forge {
using namespace rigmath;
namespace {
namespace Layer {
constexpr JPH::ObjectLayer still = 0, moving = 1, count = 2;
} // namespace Layer
class PairFilter final : public JPH::ObjectLayerPairFilter {
  public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        return a == Layer::moving || b == Layer::moving;
    }
};
class BroadPhase final : public JPH::BroadPhaseLayerInterface {
  public:
    JPH::uint GetNumBroadPhaseLayers() const override { return Layer::count; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
        return JPH::BroadPhaseLayer(JPH::BroadPhaseLayer::Type(layer < Layer::count ? layer : 0));
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer) const override { return "FORGE_RD"; }
#endif
};
class BroadPhaseFilter final : public JPH::ObjectVsBroadPhaseLayerFilter {
  public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::BroadPhaseLayer b) const override {
        return a == Layer::moving || b == JPH::BroadPhaseLayer(Layer::moving);
    }
};

JPH::Vec3 jv(Vec3 v) { return {float(v.x), float(v.y), float(v.z)}; }
JPH::RVec3 jp(Vec3 v) { return JPH::RVec3(JPH::Real(v.x), JPH::Real(v.y), JPH::Real(v.z)); }
JPH::Quat jq(Rot q) { return JPH::Quat(float(q.x), float(q.y), float(q.z), float(q.w)).Normalized(); }

struct Part {
    size_t joint{};
    int parentPart{-1};
    double mass{};
    Vec3 center{}, half{}; // bind space
    JPH::BodyID id;
};
} // namespace

ClipResult simulateRagdoll(const RiggedModel& rig, const RigAnimationClip& input,
                           const RagdollOptions& options) {
    if (input.frames.size() < 2)
        throw std::invalid_argument("ragdoll requires a clip with at least two frames");
    for (const auto& frame : input.frames)
        if (frame.localRotations.size() != rig.joints.size())
            throw std::invalid_argument("ragdoll clip does not match the rig's joints");
    if (!std::isfinite(options.durationSeconds) || options.durationSeconds <= 0 ||
        options.durationSeconds > 30)
        throw std::invalid_argument("ragdoll duration must be between 0 and 30 seconds");
    if (!(options.gravity > 0) || !(options.massKg > 0) || !(options.friction >= 0))
        throw std::invalid_argument("ragdoll gravity and mass must be positive");
    if (!(options.swingLimitDeg > 0 && options.swingLimitDeg <= 170) ||
        !(options.twistLimitDeg >= 0 && options.twistLimitDeg <= 170))
        throw std::invalid_argument("ragdoll joint limits must be within 170 degrees");
    const double start = input.frames.front().timeSeconds, end = input.frames.back().timeSeconds;
    if (!std::isfinite(options.startSeconds) || options.startSeconds < start ||
        options.startSeconds > end)
        throw std::invalid_argument("ragdoll start must lie inside the clip");

    const size_t nj = rig.joints.size();
    size_t first = 0;
    for (size_t f = 1; f < input.frames.size(); ++f)
        if (std::abs(input.frames[f].timeSeconds - options.startSeconds) <
            std::abs(input.frames[first].timeSeconds - options.startSeconds))
            first = f;
    const double frameDt = (end - start) / double(input.frames.size() - 1);

    // One box per joint that carries skin.
    std::vector<Part> parts;
    std::vector<int> partOf(nj, -1);
    for (const auto& body : rigMassBodies(rig)) {
        Vec3 size = body.boundsMax - body.boundsMin;
        if (size.x + size.y + size.z < 1e-6)
            continue;
        Part part;
        part.joint = body.joint;
        // A very light link between heavy neighbours makes the joints fight.
        part.mass = std::max(body.mass, 0.015) * options.massKg;
        part.center = (body.boundsMin + body.boundsMax) * 0.5;
        // Slightly inside the skin so neighbours start apart.
        part.half = {std::max(0.03, size.x * 0.44), std::max(0.03, size.y * 0.44),
                     std::max(0.03, size.z * 0.44)};
        partOf[body.joint] = int(parts.size());
        parts.push_back(part);
    }
    if (parts.empty())
        throw std::invalid_argument("ragdoll found no skinned joints");
    for (auto& part : parts)
        for (int p = rig.joints[part.joint].parent, guard = 0; p >= 0 && guard < int(nj);
             p = rig.joints[size_t(p)].parent, ++guard)
            if (partOf[size_t(p)] >= 0) {
                part.parentPart = partOf[size_t(p)];
                break;
            }

    std::vector<Vec3> origin(nj);
    std::vector<Rot> bindRotation(nj);
    for (size_t j = 0; j < nj; ++j) {
        origin[j] = bindOrigin(rig.joints[j].inverseBindMatrix);
        bindRotation[j] = conj(fromQuat(rotationFromRigMatrix(rig.joints[j].inverseBindMatrix.data())));
    }
    struct Placed {
        std::vector<Vec3> position, pivot;
        std::vector<Rot> rotation;
    };
    auto place = [&](const RigAnimationFrame& frame) {
        auto world = computeRigWorldMatrices(rig, frame.localRotations, frame.rootTranslation);
        Placed out;
        for (const auto& part : parts) {
            Mat4 skin = matMul(world[part.joint], rig.joints[part.joint].inverseBindMatrix);
            out.position.push_back(transformPoint(skin, part.center));
            out.rotation.push_back(fromQuat(rotationFromRigMatrix(skin.data())));
            out.pivot.push_back({world[part.joint][12], world[part.joint][13], world[part.joint][14]});
        }
        return out;
    };
    const Placed now = place(input.frames[first]);
    const size_t other = first > 0 ? first - 1 : first + 1;
    const Placed then = place(input.frames[other]);
    const double span = input.frames[first].timeSeconds - input.frames[other].timeSeconds;

    initPhysicsRuntime();
    JPH::TempAllocatorImpl scratch(16 * 1024 * 1024);
    JPH::JobSystemSingleThreaded jobs(JPH::cMaxPhysicsJobs);
    BroadPhase broadPhase;
    BroadPhaseFilter broadPhaseFilter;
    PairFilter pairFilter;
    JPH::PhysicsSystem system;
    system.Init(1024, 0, 4096, 4096, broadPhase, broadPhaseFilter, pairFilter);
    system.SetGravity(JPH::Vec3(0, float(-options.gravity), 0));
    JPH::PhysicsSettings solver = system.GetPhysicsSettings();
    solver.mNumVelocitySteps = 20;
    solver.mNumPositionSteps = 6;
    system.SetPhysicsSettings(solver);
    auto& bodies = system.GetBodyInterface();

    JPH::BodyCreationSettings ground(new JPH::BoxShape(JPH::Vec3(200, 0.5f, 200)),
                                     JPH::RVec3(0, JPH::Real(options.floorY - 0.5), 0),
                                     JPH::Quat::sIdentity(), JPH::EMotionType::Static, Layer::still);
    ground.mFriction = float(options.friction);
    bodies.CreateAndAddBody(ground, JPH::EActivation::DontActivate);

    // Parts joined by a constraint, or whose boxes already overlap, do not collide.
    JPH::Ref<JPH::GroupFilterTable> groups = new JPH::GroupFilterTable(JPH::uint(parts.size()));
    auto overlap = [&](size_t a, size_t b) {
        // Conservative: compare bounding spheres of the posed boxes.
        return length(now.position[a] - now.position[b]) <
               length(parts[a].half) + length(parts[b].half);
    };
    for (size_t a = 0; a < parts.size(); ++a)
        for (size_t b = a + 1; b < parts.size(); ++b)
            if (parts[a].parentPart == int(b) || parts[b].parentPart == int(a) || overlap(a, b))
                groups->DisableCollision(JPH::CollisionGroup::SubGroupID(a),
                                         JPH::CollisionGroup::SubGroupID(b));

    std::vector<JPH::Body*> created(parts.size());
    double startSpeed = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        auto& part = parts[i];
        float radius = float(std::min({0.02, part.half.x * 0.5, part.half.y * 0.5, part.half.z * 0.5}));
        JPH::BodyCreationSettings settings(new JPH::BoxShape(jv(part.half), radius),
                                           jp(now.position[i]), jq(now.rotation[i]),
                                           JPH::EMotionType::Dynamic, Layer::moving);
        settings.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        settings.mMassPropertiesOverride.mMass = float(std::max(0.05, part.mass));
        settings.mFriction = float(options.friction);
        settings.mRestitution = 0.05f;
        settings.mLinearDamping = 0.05f;
        settings.mAngularDamping = 0.35f;
        settings.mAllowSleeping = false;
        settings.mCollisionGroup = JPH::CollisionGroup(groups, 0, JPH::CollisionGroup::SubGroupID(i));
        if (std::abs(span) > 1e-9) {
            Vec3 velocity = (now.position[i] - then.position[i]) * (1.0 / span);
            Vec3 spin = toRotVec(now.rotation[i] * conj(then.rotation[i])) * (1.0 / span);
            settings.mLinearVelocity = jv(velocity);
            settings.mAngularVelocity = jv(spin);
            startSpeed = std::max(startSpeed, length(velocity));
        }
        created[i] = bodies.CreateBody(settings);
        if (!created[i])
            throw std::runtime_error("ragdoll could not create a body");
        part.id = created[i]->GetID();
    }
    // Knees and elbows are hinges that fold one way; other joints get cones sized to the body part.
    const HumanoidJoints human = findHumanoidJoints(rig);
    std::vector<Vec3> jointNow(nj), jointRest(nj);
    {
        auto world = computeRigWorldMatrices(rig, input.frames[first].localRotations, input.frames[first].rootTranslation);
        std::vector<std::array<float, 4>> restRotations;
        for (const auto& joint : rig.joints)
            restRotations.push_back(joint.localRotation);
        auto restWorld = computeRigWorldMatrices(rig, restRotations, rig.joints[rigMotionRoot(rig)].localTranslation);
        for (size_t j = 0; j < nj; ++j) {
            jointNow[j] = {world[j][12], world[j][13], world[j][14]};
            jointRest[j] = {restWorld[j][12], restWorld[j][13], restWorld[j][14]};
        }
    }
    const double handed = humanoidHandedness(human, jointRest);
    const BodyAxes pelvis = pelvisAxes(human, jointNow, handed), chest = chestAxes(human, jointNow, handed);
    auto unitOr = [](Vec3 v, Vec3 fallback) { return length(v) > 1e-9 ? v * (1.0 / length(v)) : fallback; };
    struct Cone {
        double normal, plane, twist;
    };
    auto coneFor = [&](size_t joint) {
        for (int side = 0; side < 2; ++side) {
            if (int(joint) == human.upperLeg[side]) return Cone{70, 60, 45};
            if (int(joint) == human.upperArm[side]) return Cone{100, 100, 60};
            if (int(joint) == human.foot[side]) return Cone{45, 30, 20};
            if (int(joint) == human.hand[side]) return Cone{60, 40, 30};
            if (int(joint) == human.shoulder[side]) return Cone{20, 20, 10};
            if (int(joint) == human.toes[side]) return Cone{40, 10, 5};
        }
        if (int(joint) == human.spine || int(joint) == human.chest) return Cone{35, 35, 30};
        if (int(joint) == human.neck || int(joint) == human.head) return Cone{40, 40, 40};
        return Cone{options.swingLimitDeg, options.swingLimitDeg, options.twistLimitDeg};
    };
    size_t constraints = 0, hinges = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (parts[i].parentPart < 0)
            continue;
        const size_t joint = parts[i].joint;
        int limb = -1; // 0 knee, 1 elbow
        int side = 0, upperJoint = -1, endJoint = -1;
        for (int s2 = 0; s2 < 2; ++s2) {
            if (int(joint) == human.lowerLeg[s2] && human.upperLeg[s2] >= 0 && human.foot[s2] >= 0) {
                limb = 0, side = s2, upperJoint = human.upperLeg[s2], endJoint = human.foot[s2];
            }
            if (int(joint) == human.lowerArm[s2] && human.upperArm[s2] >= 0 && human.hand[s2] >= 0) {
                limb = 1, side = s2, upperJoint = human.upperArm[s2], endJoint = human.hand[s2];
            }
        }
        (void)side;
        if (limb >= 0 && (limb == 0 ? pelvis.known : true)) {
            const Vec3 upper = unitOr(jointNow[joint] - jointNow[size_t(upperJoint)], {0, -1, 0});
            const Vec3 lower = unitOr(jointNow[size_t(endJoint)] - jointNow[joint], upper);
            double flex = std::acos(std::clamp(dot(upper, lower), -1.0, 1.0));
            Vec3 axis = cross(upper, lower);
            if (limb == 0) {
                // The shin folds back: away from the pelvis' forward carried down the thigh.
                Vec3 down = pelvis.up * -1.0;
                Vec3 turnAxis = cross(down, upper);
                Vec3 forward = pelvis.forward;
                if (length(turnAxis) > 1e-9) {
                    const double angle = std::acos(std::clamp(dot(down, upper), -1.0, 1.0));
                    forward = rotate(fromRotVec(turnAxis * (angle / length(turnAxis))), pelvis.forward);
                }
                const Vec3 proper = unitOr(cross(upper, forward * -1.0), {1, 0, 0});
                const Vec3 bend = lower - upper * dot(lower, upper);
                if (length(bend) > 1e-6 && dot(bend, forward) > 0)
                    flex = -flex; // already bent the wrong way in the clip
                axis = proper;
            } else if (flex < 8.0 * kPi / 180.0 || length(axis) < 1e-6) {
                Vec3 forward = chest.known ? chest.forward : Vec3{0, 0, 1};
                forward = forward - upper * dot(forward, upper);
                if (length(forward) < 0.2 && chest.known)
                    forward = chest.up - upper * dot(chest.up, upper);
                axis = cross(upper, unitOr(forward, {0, 0, 1}));
            }
            axis = unitOr(axis, {1, 0, 0});
            JPH::HingeConstraintSettings hinge;
            hinge.mSpace = JPH::EConstraintSpace::WorldSpace;
            hinge.mPoint1 = hinge.mPoint2 = jp(now.pivot[i]);
            hinge.mHingeAxis1 = hinge.mHingeAxis2 = jv(axis);
            hinge.mNormalAxis1 = hinge.mNormalAxis2 = jv(upper - axis * dot(upper, axis));
            hinge.mLimitsMin = float(std::min(0.0, -flex));
            hinge.mLimitsMax = float(std::max(0.0, 160.0 * kPi / 180.0 - flex));
            system.AddConstraint(hinge.Create(*created[size_t(parts[i].parentPart)], *created[i]));
            ++constraints;
            ++hinges;
            continue;
        }
        const Cone cone = coneFor(joint);
        Vec3 axis = now.position[i] - now.pivot[i];
        axis = length(axis) > 1e-6 ? axis * (1.0 / length(axis)) : Vec3{0, 1, 0};
        Vec3 plane = cross(axis, std::abs(axis.x) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 0, 1});
        plane = plane * (1.0 / length(plane));
        JPH::SwingTwistConstraintSettings ball;
        ball.mSpace = JPH::EConstraintSpace::WorldSpace;
        ball.mPosition1 = ball.mPosition2 = jp(now.pivot[i]);
        ball.mTwistAxis1 = ball.mTwistAxis2 = jv(axis);
        ball.mPlaneAxis1 = ball.mPlaneAxis2 = jv(plane);
        ball.mNormalHalfConeAngle = float(cone.normal * kPi / 180.0);
        ball.mPlaneHalfConeAngle = float(cone.plane * kPi / 180.0);
        ball.mTwistMinAngle = float(-cone.twist * kPi / 180.0);
        ball.mTwistMaxAngle = float(cone.twist * kPi / 180.0);
        system.AddConstraint(ball.Create(*created[size_t(parts[i].parentPart)], *created[i]));
        ++constraints;
    }
    for (const auto& part : parts)
        bodies.AddBody(part.id, JPH::EActivation::Activate);

    // The heaviest part that has no simulated parent positions the skeleton.
    size_t anchor = 0;
    for (size_t i = 0; i < parts.size(); ++i)
        if (parts[i].parentPart < 0 &&
            (parts[anchor].parentPart >= 0 || parts[i].mass > parts[anchor].mass))
            anchor = i;
    std::vector<size_t> order;
    {
        std::vector<uint8_t> done(nj);
        auto visit = [&](auto& self, size_t j) -> void {
            if (done[j])
                return;
            done[j] = 1;
            if (rig.joints[j].parent >= 0)
                self(self, size_t(rig.joints[j].parent));
            order.push_back(j);
        };
        for (size_t j = 0; j < nj; ++j)
            visit(visit, j);
    }
    const size_t root = rigMotionRoot(rig);

    RigAnimationClip clip{input.name + "_ragdoll", 0, {}};
    clip.frames.assign(input.frames.begin(), input.frames.begin() + long(first) + 1);
    const int outFrames = std::max(1, int(std::lround(options.durationSeconds / frameDt)));
    const int substeps = std::max(1, int(std::ceil(frameDt * 240.0)));
    double peakSpeed = startSpeed, finalSpeed = 0;
    size_t fastest = 0;
    const auto held = input.frames[first];
    for (int k = 1; k <= outFrames; ++k) {
        for (int s = 0; s < substeps; ++s)
            system.Update(float(frameDt / substeps), 1, &scratch, &jobs);
        std::vector<Rot> worldRot(nj);
        RigAnimationFrame frame;
        frame.timeSeconds = input.frames[first].timeSeconds + frameDt * k;
        frame.localRotations.resize(nj);
        finalSpeed = 0;
        for (size_t j : order) {
            int parent = rig.joints[j].parent;
            Rot parentWorld = parent >= 0 ? worldRot[size_t(parent)] : Rot{};
            if (partOf[j] >= 0) {
                JPH::Quat q = bodies.GetRotation(parts[size_t(partOf[j])].id);
                Rot body = normalized({q.GetX(), q.GetY(), q.GetZ(), q.GetW()});
                worldRot[j] = normalized(body * bindRotation[j]);
                frame.localRotations[j] = toQuat(normalized(conj(parentWorld) * worldRot[j]));
                double speed = bodies.GetLinearVelocity(parts[size_t(partOf[j])].id).Length();
                if (speed > finalSpeed) {
                    finalSpeed = speed;
                    fastest = j;
                }
            } else {
                frame.localRotations[j] = held.localRotations[j];
                worldRot[j] = normalized(parentWorld * fromQuat(held.localRotations[j]));
            }
        }
        peakSpeed = std::max(peakSpeed, finalSpeed);
        // Place the root so the anchor joint sits where its body carries it.
        const auto& part = parts[anchor];
        JPH::RVec3 p = bodies.GetPosition(part.id);
        JPH::Quat q = bodies.GetRotation(part.id);
        Rot body = normalized({q.GetX(), q.GetY(), q.GetZ(), q.GetW()});
        Vec3 pivot = Vec3{double(p.GetX()), double(p.GetY()), double(p.GetZ())} +
                     rotate(body, origin[part.joint] - part.center);
        auto probe = computeRigWorldMatrices(rig, frame.localRotations, {});
        Vec3 offset{probe[part.joint][12] - probe[root][12], probe[part.joint][13] - probe[root][13],
                    probe[part.joint][14] - probe[root][14]};
        frame.rootTranslation = pivot - offset;
        if (!finite(frame.rootTranslation))
            throw std::runtime_error("ragdoll simulation became unstable");
        clip.frames.push_back(std::move(frame));
    }
    clip.durationSeconds = clip.frames.back().timeSeconds - clip.frames.front().timeSeconds;
    for (size_t f = 1; f < clip.frames.size(); ++f)
        for (size_t j = 0; j < nj; ++j) {
            auto& a = clip.frames[f].localRotations[j];
            const auto& b = clip.frames[f - 1].localRotations[j];
            if (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0)
                a = {-a[0], -a[1], -a[2], -a[3]};
        }
    for (const auto& part : parts) {
        bodies.RemoveBody(part.id);
        bodies.DestroyBody(part.id);
    }

    Asset last = evaluateRigPose(rig, clip.frames.back().localRotations,
                                 clip.frames.back().rootTranslation);
    double lowest = std::numeric_limits<double>::infinity(), highest = -lowest;
    for (const auto& p : last.mesh.positions) {
        lowest = std::min(lowest, p.y);
        highest = std::max(highest, p.y);
    }
    const double sunk = std::max(0.0, options.floorY - lowest);
    const bool settled = finalSpeed < 0.25;
    AnimationReport report;
    report.kind = "ragdoll";
    report.value = sunk;
    report.valid = sunk <= 0.06;
    std::string hint = settled ? "The body has come to rest."
                               : "The body is still moving at the end; lengthen duration to let "
                                 "it settle.";
    if (!report.valid)
        hint += " Skin sinks into the floor beyond the box approximation; check floor.";
    report.details = {{"start_frame", first},
                      {"simulated_frames", outFrames},
                      {"bodies", parts.size()},
                      {"constraints", constraints},
                      {"hinged_knees_and_elbows", hinges},
                      {"start_speed_mps", startSpeed},
                      {"peak_speed_mps", peakSpeed},
                      {"final_speed_mps", finalSpeed},
                      {"fastest_joint", rig.joints[fastest].name},
                      {"settled", settled},
                      {"final_height_m", highest - options.floorY},
                      {"floor_penetration_m", sunk},
                      {"hint", hint}};
    double sample = options.sampleTimeSeconds;
    size_t best = 0;
    for (size_t f = 1; f < clip.frames.size(); ++f)
        if (std::abs(clip.frames[f].timeSeconds - sample) <
            std::abs(clip.frames[best].timeSeconds - sample))
            best = f;
    Asset posed =
        evaluateRigPose(rig, clip.frames[best].localRotations, clip.frames[best].rootTranslation);
    return {rig, std::move(clip), std::move(posed), std::move(report)};
}
} // namespace forge
