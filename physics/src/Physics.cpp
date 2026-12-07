// clang-format off
#include <Jolt/Jolt.h>
// clang-format on
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include "SimulationFloor.hpp"
#include "forge/Physics.hpp"
#include "forge/StdLib.hpp"
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <mutex>
#include <stdexcept>

namespace forge {
namespace {
namespace Layers {
static constexpr JPH::ObjectLayer NON_MOVING = 0;
static constexpr JPH::ObjectLayer MOVING = 1;
static constexpr JPH::ObjectLayer NUM_LAYERS = 2;
} // namespace Layers

namespace BroadPhaseLayers {
static constexpr JPH::BroadPhaseLayer NON_MOVING(0);
static constexpr JPH::BroadPhaseLayer MOVING(1);
static constexpr JPH::uint NUM_LAYERS(2);
} // namespace BroadPhaseLayers

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
  public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        if (a == Layers::NON_MOVING) {
            return b == Layers::MOVING;
        }
        return true;
    }
};

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
    JPH::BroadPhaseLayer table[Layers::NUM_LAYERS];

  public:
    BPLayerInterfaceImpl() {
        table[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
        table[Layers::MOVING] = BroadPhaseLayers::MOVING;
    }
    JPH::uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::NUM_LAYERS; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
        return table[layer < Layers::NUM_LAYERS ? layer : 0];
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer) const override { return "FORGE"; }
#endif
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
  public:
    bool ShouldCollide(JPH::ObjectLayer layer1, JPH::BroadPhaseLayer layer2) const override {
        if (layer1 == Layers::NON_MOVING) {
            return layer2 == BroadPhaseLayers::MOVING;
        }
        return true;
    }
};

static void silentTrace(const char*, ...) {}

static void ensureJoltInitialized() {
    static std::once_flag once;
    std::call_once(once, []() {
        JPH::RegisterDefaultAllocator();
        JPH::Trace = silentTrace;
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    });
}

struct JoltBoot {
    JoltBoot() { ensureJoltInitialized(); }
};

struct WorldContext {
    JoltBoot boot;
    BPLayerInterfaceImpl bpInterface;
    ObjectVsBroadPhaseLayerFilterImpl objVsBpFilter;
    ObjectLayerPairFilterImpl pairFilter;
    JPH::TempAllocatorImpl tempAllocator{8 * 1024 * 1024};
    JPH::JobSystemSingleThreaded jobSystem{JPH::cMaxPhysicsJobs};
    JPH::PhysicsSystem system;

    WorldContext() {
        system.Init(1024, 0, 2048, 2048, bpInterface, objVsBpFilter, pairFilter);
        system.SetGravity(JPH::Vec3(0.0f, -9.81f, 0.0f));
    }
};

static Vec3 meshPivot(const Mesh& m) {
    auto s = inspect(m);
    return {(s.minimum.x + s.maximum.x) * 0.5, (s.minimum.y + s.maximum.y) * 0.5,
            (s.minimum.z + s.maximum.z) * 0.5};
}

static MaterialSpec dominantMaterial(const Mesh& m) {
    if (m.faceMaterials.empty()) {
        return lookupMaterial("unassigned");
    }
    return lookupMaterial(m.faceMaterials.front());
}

static JPH::RefConst<JPH::Shape> buildConvexOrCompoundShape(const Mesh& m, Vec3 pivot,
                                                            float density) {
    auto hulls = convexDecomposition(m, 8, 0.03);
    std::vector<JPH::RefConst<JPH::Shape>> subShapes;
    for (const auto& hullMesh : hulls) {
        JPH::Array<JPH::Vec3> pts;
        size_t stride = std::max<size_t>(1, hullMesh.positions.size() / 200);
        for (size_t i = 0; i < hullMesh.positions.size() && pts.size() < 240; i += stride) {
            const auto& p = hullMesh.positions[i];
            pts.push_back(
                JPH::Vec3(float(p.x - pivot.x), float(p.y - pivot.y), float(p.z - pivot.z)));
        }
        if (pts.size() < 4) {
            continue;
        }
        JPH::ConvexHullShapeSettings settings(pts, 0.002f);
        settings.mDensity = density;
        auto res = settings.Create();
        if (res.IsValid()) {
            subShapes.push_back(res.Get());
        }
    }
    if (subShapes.empty()) {
        auto s = inspect(m);
        float hx = std::max(0.005f, float(s.maximum.x - s.minimum.x) * 0.5f);
        float hy = std::max(0.005f, float(s.maximum.y - s.minimum.y) * 0.5f);
        float hz = std::max(0.005f, float(s.maximum.z - s.minimum.z) * 0.5f);
        JPH::BoxShapeSettings boxSet(JPH::Vec3(hx, hy, hz), 0.001f);
        boxSet.mDensity = density;
        return boxSet.Create().Get();
    }
    if (subShapes.size() == 1) {
        return subShapes.front();
    }
    JPH::StaticCompoundShapeSettings compound;
    for (const auto& sub : subShapes) {
        compound.AddShape(JPH::Vec3::sZero(), JPH::Quat::sIdentity(), sub);
    }
    auto res = compound.Create();
    if (!res.IsValid()) {
        return subShapes.front();
    }
    return res.Get();
}

static JPH::RefConst<JPH::Shape> buildStaticMeshShape(const Mesh& m) {
    JPH::TriangleList tris;
    tris.reserve(m.triangles.size() / 3);
    for (size_t i = 0; i + 2 < m.triangles.size(); i += 3) {
        const auto& a = m.positions[m.triangles[i]];
        const auto& b = m.positions[m.triangles[i + 1]];
        const auto& c = m.positions[m.triangles[i + 2]];
        tris.push_back(JPH::Triangle(JPH::Float3(float(a.x), float(a.y), float(a.z)),
                                     JPH::Float3(float(b.x), float(b.y), float(b.z)),
                                     JPH::Float3(float(c.x), float(c.y), float(c.z))));
    }
    JPH::MeshShapeSettings settings(tris);
    auto res = settings.Create();
    if (!res.IsValid()) {
        return buildConvexOrCompoundShape(m, {0, 0, 0}, 1000.0f);
    }
    return res.Get();
}

static std::array<double, 9> quatToMatrix(JPH::Quat q) {
    JPH::Mat44 m = JPH::Mat44::sRotation(q);
    return {m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1), m(1, 2), m(2, 0), m(2, 1), m(2, 2)};
}
} // namespace

void initPhysicsRuntime() { ensureJoltInitialized(); }

Mesh applyRigidPose(const Mesh& mesh, const RigidPose& pose) {
    Mesh out = mesh;
    const auto& r = pose.rotation;
    for (auto& p : out.positions) {
        double dx = p.x - pose.pivot.x;
        double dy = p.y - pose.pivot.y;
        double dz = p.z - pose.pivot.z;
        p.x = pose.position.x + r[0] * dx + r[1] * dy + r[2] * dz;
        p.y = pose.position.y + r[3] * dx + r[4] * dy + r[5] * dz;
        p.z = pose.position.z + r[6] * dx + r[7] * dy + r[8] * dz;
    }
    return out;
}

StabilityReport checkStability(const std::vector<Mesh>& dynamicParts,
                               const std::vector<Mesh>& staticSupportParts, double durationSeconds,
                               double floorY) {
    if (dynamicParts.empty() || !std::isfinite(durationSeconds) || durationSeconds <= 0.0 ||
        durationSeconds > 30.0 || !std::isfinite(floorY)) {
        throw std::invalid_argument("invalid stability simulation parameters");
    }
    WorldContext world;
    auto& bi = world.system.GetBodyInterface();

    // Infinite-like wide floor slab with top surface at floorY
    auto floor = detail::floorFootprint(dynamicParts, 200.0);
    JPH::BoxShapeSettings floorShape(JPH::Vec3(float(floor.halfX), 1.0f, float(floor.halfZ)));
    JPH::BodyCreationSettings floorBody(
        floorShape.Create().Get(), JPH::RVec3(floor.x, floorY - 1.0, floor.z),
        JPH::Quat::sIdentity(), JPH::EMotionType::Static, Layers::NON_MOVING);
    floorBody.mFriction = 0.7f;
    bi.CreateAndAddBody(floorBody, JPH::EActivation::DontActivate);

    for (const auto& sup : staticSupportParts) {
        if (sup.triangles.empty()) {
            continue;
        }
        auto shape = buildStaticMeshShape(sup);
        JPH::BodyCreationSettings supBody(shape, JPH::RVec3::sZero(), JPH::Quat::sIdentity(),
                                          JPH::EMotionType::Static, Layers::NON_MOVING);
        supBody.mFriction = 0.65f;
        bi.CreateAndAddBody(supBody, JPH::EActivation::DontActivate);
    }

    struct TrackedBody {
        JPH::BodyID id;
        Vec3 initialPivot;
    };
    std::vector<TrackedBody> tracked;
    for (const auto& part : dynamicParts) {
        if (part.positions.empty()) {
            continue;
        }
        Vec3 pivot = meshPivot(part);
        MaterialSpec mat = dominantMaterial(part);
        auto shape = buildConvexOrCompoundShape(part, pivot, float(mat.densityKgM3));
        JPH::BodyCreationSettings settings(shape, JPH::RVec3(pivot.x, pivot.y, pivot.z),
                                           JPH::Quat::sIdentity(), JPH::EMotionType::Dynamic,
                                           Layers::MOVING);
        settings.mFriction = float(mat.friction);
        settings.mRestitution = float(mat.restitution * 0.5);
        settings.mLinearDamping = 0.15f;
        settings.mAngularDamping = 0.20f;
        JPH::BodyID id = bi.CreateAndAddBody(settings, JPH::EActivation::Activate);
        tracked.push_back({id, pivot});
    }
    world.system.OptimizeBroadPhase();

    StabilityReport rep;
    rep.dynamicBodies = tracked.size();
    int steps = std::max(1, int(std::ceil(durationSeconds * 60.0)));
    const float dt = float(durationSeconds / steps);
    for (int s = 0; s < steps; ++s) {
        world.system.Update(dt, 1, &world.tempAllocator, &world.jobSystem);
        for (const auto& tb : tracked) {
            JPH::RVec3 pos;
            JPH::Quat rot;
            bi.GetPositionAndRotation(tb.id, pos, rot);
            double drift = std::hypot(double(pos.GetX()) - tb.initialPivot.x,
                                      double(pos.GetY()) - tb.initialPivot.y,
                                      double(pos.GetZ()) - tb.initialPivot.z);
            rep.maxDriftM = std::max(rep.maxDriftM, drift);
            // Lean is the change in the up vector. A yaw around vertical is not a tilt.
            const auto up = rot * JPH::Vec3::sAxisY();
            double tiltDeg =
                std::atan2(std::hypot(double(up.GetX()), double(up.GetZ())), double(up.GetY())) *
                (180.0 / 3.141592653589793);
            rep.maxTiltDegrees = std::max(rep.maxTiltDegrees, tiltDeg);
        }
    }
    for (const auto& tb : tracked) {
        JPH::Vec3 linVel = bi.GetLinearVelocity(tb.id);
        JPH::Vec3 angVel = bi.GetAngularVelocity(tb.id);
        if (linVel.Length() > 0.08f || angVel.Length() > 0.15f) {
            rep.settled = false;
        }
    }
    return rep;
}

static Mesh rotateTranslateAroundPivot(const Mesh& m, Vec3 pivot, Vec3 unitAxis, double angleRad,
                                       Vec3 slide) {
    Mesh out = m;
    double c = std::cos(angleRad), s = std::sin(angleRad);
    for (auto& p : out.positions) {
        Vec3 v{p.x - pivot.x, p.y - pivot.y, p.z - pivot.z};
        // Rodrigues' rotation formula
        double dotAV = unitAxis.x * v.x + unitAxis.y * v.y + unitAxis.z * v.z;
        Vec3 crossAV{unitAxis.y * v.z - unitAxis.z * v.y, unitAxis.z * v.x - unitAxis.x * v.z,
                     unitAxis.x * v.y - unitAxis.y * v.x};
        Vec3 rot{v.x * c + crossAV.x * s + unitAxis.x * dotAV * (1.0 - c),
                 v.y * c + crossAV.y * s + unitAxis.y * dotAV * (1.0 - c),
                 v.z * c + crossAV.z * s + unitAxis.z * dotAV * (1.0 - c)};
        p = {pivot.x + rot.x + slide.x, pivot.y + rot.y + slide.y, pivot.z + rot.z + slide.z};
    }
    return out;
}

ArticulationReport checkArticulation(const Mesh& moving, const Mesh& obstacle, Vec3 pivot,
                                     Vec3 axis, double sweepDegrees, Vec3 slideOffset, int steps) {
    if (steps < 2 || steps > 360 || !std::isfinite(sweepDegrees) ||
        !std::isfinite(pivot.x + pivot.y + pivot.z + slideOffset.x + slideOffset.y +
                       slideOffset.z)) {
        throw std::invalid_argument("invalid articulation sweep parameters");
    }
    double axisLen = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
    if (!std::isfinite(axisLen) || (sweepDegrees != 0.0 && axisLen < 1e-8))
        throw std::invalid_argument("rotating an articulation requires a finite nonzero axis");
    Vec3 unitAxis =
        axisLen > 0 ? Vec3{axis.x / axisLen, axis.y / axisLen, axis.z / axisLen} : Vec3{0, 1, 0};

    auto movStats = inspect(moving);
    auto obsStats = inspect(obstacle);
    Mesh movSolid = movStats.watertight ? moving : convexHullPoints(moving.positions);
    Mesh obsSolid = obsStats.watertight ? obstacle : convexHullPoints(obstacle.positions);

    ArticulationReport rep;
    rep.stepsChecked = steps + 1;
    rep.collisionFree = true;
    for (int i = 0; i <= steps; i++) {
        double frac = double(i) / double(steps);
        double deg = sweepDegrees * frac;
        double rad = deg * (3.141592653589793 / 180.0);
        Vec3 slide{slideOffset.x * frac, slideOffset.y * frac, slideOffset.z * frac};
        Mesh posed = rotateTranslateAroundPivot(movSolid, pivot, unitAxis, rad, slide);
        double vol = inspect(booleanOp(posed, obsSolid, "intersect")).volume;
        if (vol > rep.maxOverlapM3) {
            rep.maxOverlapM3 = vol;
            rep.worstFraction = frac;
            rep.worstAngleDegrees = deg;
        }
    }
    rep.collisionFree = rep.maxOverlapM3 <= 1e-9;
    return rep;
}

PlayabilityReport checkPlayability(const std::vector<Mesh>& staticScene, Vec3 startFeet,
                                   Vec3 goalFeet, double capsuleRadius, double capsuleHeight,
                                   double maxStepHeight) {
    if (staticScene.empty() || capsuleRadius <= 0.02 || capsuleHeight <= 2.1 * capsuleRadius ||
        maxStepHeight < 0.0 ||
        !std::isfinite(startFeet.x + startFeet.y + startFeet.z + goalFeet.x + goalFeet.y +
                       goalFeet.z + capsuleRadius + capsuleHeight + maxStepHeight)) {
        throw std::invalid_argument("invalid playability capsule parameters");
    }
    WorldContext world;
    auto& bi = world.system.GetBodyInterface();
    for (const auto& m : staticScene) {
        if (m.triangles.empty()) {
            continue;
        }
        auto shape = buildStaticMeshShape(m);
        JPH::BodyCreationSettings settings(shape, JPH::RVec3::sZero(), JPH::Quat::sIdentity(),
                                           JPH::EMotionType::Static, Layers::NON_MOVING);
        settings.mFriction = 0.65f;
        bi.CreateAndAddBody(settings, JPH::EActivation::DontActivate);
    }
    world.system.OptimizeBroadPhase();

    float radius = float(capsuleRadius);
    float halfCyl = float(0.5 * (capsuleHeight - 2.0 * capsuleRadius));
    auto standingShape = JPH::RotatedTranslatedShapeSettings(
                             JPH::Vec3(0.0f, halfCyl + radius, 0.0f), JPH::Quat::sIdentity(),
                             new JPH::CapsuleShape(halfCyl, radius))
                             .Create()
                             .Get();

    JPH::Ref<JPH::CharacterVirtualSettings> charSettings = new JPH::CharacterVirtualSettings();
    charSettings->mShape = standingShape;
    charSettings->mMaxSlopeAngle = JPH::DegreesToRadians(46.0f);
    charSettings->mMaxStrength = 100.0f;
    charSettings->mCharacterPadding = 0.02f;
    charSettings->mPenetrationRecoverySpeed = 1.0f;
    charSettings->mPredictiveContactDistance = 0.1f;

    JPH::Ref<JPH::CharacterVirtual> character = new JPH::CharacterVirtual(
        charSettings, JPH::RVec3(startFeet.x, startFeet.y + 0.02, startFeet.z),
        JPH::Quat::sIdentity(), 0, &world.system);

    JPH::CharacterVirtual::ExtendedUpdateSettings extSettings;
    extSettings.mStickToFloorStepDown = JPH::Vec3(0.0f, -0.35f, 0.0f);
    extSettings.mWalkStairsStepUp = JPH::Vec3(0.0f, float(maxStepHeight), 0.0f);

    double totalPlanarDist = std::hypot(goalFeet.x - startFeet.x, goalFeet.z - startFeet.z);
    const float walkSpeed = 2.6f;
    const float dt = 1.0f / 60.0f;
    int maxSteps = std::clamp(int((totalPlanarDist / walkSpeed + 2.5) * 60.0), 90, 1800);

    auto bpFilter = world.system.GetDefaultBroadPhaseLayerFilter(Layers::MOVING);
    auto layerFilter = world.system.GetDefaultLayerFilter(Layers::MOVING);
    JPH::BodyFilter bodyFilter;
    JPH::ShapeFilter shapeFilter;

    int stepsRun = 0;
    for (int s = 0; s < maxSteps; s++) {
        stepsRun = s + 1;
        JPH::RVec3 cur = character->GetPosition();
        double dx = goalFeet.x - double(cur.GetX());
        double dy = goalFeet.y - double(cur.GetY());
        double dz = goalFeet.z - double(cur.GetZ());
        double horizDist = std::hypot(dx, dz);
        if (horizDist < 0.03 && std::abs(dy) < 0.15 && character->IsSupported()) {
            break;
        }
        JPH::Vec3 horizDir = horizDist > 1e-4
                                 ? JPH::Vec3(float(dx / horizDist), 0.0f, float(dz / horizDist))
                                 : JPH::Vec3::sZero();
        float desiredSpeed = std::min(walkSpeed, float(horizDist / dt));
        JPH::Vec3 currentVel = character->GetLinearVelocity();
        float vy = character->IsSupported() ? 0.0f : currentVel.GetY();
        vy += -9.81f * dt;
        JPH::Vec3 newVel = horizDir * desiredSpeed + JPH::Vec3(0.0f, vy, 0.0f);
        newVel = character->CancelVelocityTowardsSteepSlopes(newVel);
        character->SetLinearVelocity(newVel);
        character->ExtendedUpdate(dt, JPH::Vec3(0.0f, -9.81f, 0.0f), extSettings, bpFilter,
                                  layerFilter, bodyFilter, shapeFilter, world.tempAllocator);
    }

    JPH::RVec3 endPos = character->GetPosition();
    Vec3 finalFeet{double(endPos.GetX()), double(endPos.GetY()), double(endPos.GetZ())};
    double dist = std::sqrt((finalFeet.x - goalFeet.x) * (finalFeet.x - goalFeet.x) +
                            (finalFeet.y - goalFeet.y) * (finalFeet.y - goalFeet.y) +
                            (finalFeet.z - goalFeet.z) * (finalFeet.z - goalFeet.z));
    return {dist, finalFeet, stepsRun, dist <= 0.12};
}

std::vector<std::vector<RigidPose>> simulateFractureRigidBodies(const std::vector<Mesh>& shards,
                                                                int frames, int fps, double floorY,
                                                                double outwardImpulse) {
    if (shards.empty() || frames < 1 || frames > 3600 || fps < 1 || fps > 240 ||
        !std::isfinite(floorY) || !std::isfinite(outwardImpulse)) {
        throw std::invalid_argument("invalid fracture simulation parameters");
    }
    WorldContext world;
    auto& bi = world.system.GetBodyInterface();

    auto floor = detail::floorFootprint(shards, 200.0 + std::abs(outwardImpulse) * frames / fps);
    JPH::BoxShapeSettings floorShape(JPH::Vec3(float(floor.halfX), 1.0f, float(floor.halfZ)));
    JPH::BodyCreationSettings floorBody(
        floorShape.Create().Get(), JPH::RVec3(floor.x, floorY - 1.0, floor.z),
        JPH::Quat::sIdentity(), JPH::EMotionType::Static, Layers::NON_MOVING);
    floorBody.mFriction = 0.65f;
    floorBody.mRestitution = 0.20f;
    bi.CreateAndAddBody(floorBody, JPH::EActivation::DontActivate);

    Vec3 clusterCenter{};
    for (const auto& s : shards) {
        Vec3 p = meshPivot(s);
        clusterCenter.x += p.x;
        clusterCenter.y += p.y;
        clusterCenter.z += p.z;
    }
    clusterCenter.x /= double(shards.size());
    clusterCenter.y /= double(shards.size());
    clusterCenter.z /= double(shards.size());

    std::vector<JPH::BodyID> ids;
    std::vector<Vec3> pivots;
    for (size_t i = 0; i < shards.size(); i++) {
        Vec3 pivot = meshPivot(shards[i]);
        pivots.push_back(pivot);
        MaterialSpec mat = dominantMaterial(shards[i]);
        auto shape = buildConvexOrCompoundShape(shards[i], pivot, float(mat.densityKgM3));
        JPH::BodyCreationSettings settings(shape, JPH::RVec3(pivot.x, pivot.y, pivot.z),
                                           JPH::Quat::sIdentity(), JPH::EMotionType::Dynamic,
                                           Layers::MOVING);
        settings.mFriction = float(mat.friction);
        settings.mRestitution = float(mat.restitution);
        JPH::BodyID id = bi.CreateAndAddBody(settings, JPH::EActivation::Activate);
        Vec3 radial{pivot.x - clusterCenter.x, (pivot.y - clusterCenter.y) * 0.35 + 0.15,
                    pivot.z - clusterCenter.z};
        double rlen = std::sqrt(radial.x * radial.x + radial.y * radial.y + radial.z * radial.z);
        if (rlen < 1e-4) {
            double sign = (i % 2 == 0) ? 1.0 : -1.0;
            radial = {sign * 0.6, 0.2, sign * 0.25};
            rlen = std::sqrt(radial.x * radial.x + radial.y * radial.y + radial.z * radial.z);
        }
        bi.SetLinearAndAngularVelocity(id,
                                       JPH::Vec3(float(radial.x / rlen * outwardImpulse),
                                                 float(radial.y / rlen * outwardImpulse),
                                                 float(radial.z / rlen * outwardImpulse)),
                                       JPH::Vec3(float((i % 2 ? 1.0 : -1.0) * 1.1),
                                                 float(0.4 * double(i % 3)),
                                                 float((i % 2 ? -0.8 : 0.8))));
        ids.push_back(id);
    }
    world.system.OptimizeBroadPhase();

    std::vector<std::vector<RigidPose>> timeline(size_t(frames),
                                                 std::vector<RigidPose>(shards.size()));
    const int subSteps = std::max(1, int(std::ceil(60.0 / double(fps))));
    const float subDt = float(1.0 / (double(fps) * double(subSteps)));
    for (int f = 0; f < frames; f++) {
        for (size_t i = 0; i < ids.size(); i++) {
            JPH::RVec3 pos;
            JPH::Quat rot;
            bi.GetPositionAndRotation(ids[i], pos, rot);
            timeline[size_t(f)][i] = {pivots[i],
                                      {double(pos.GetX()), double(pos.GetY()), double(pos.GetZ())},
                                      quatToMatrix(rot)};
        }
        for (int s = 0; s < subSteps; s++) {
            world.system.Update(subDt, 1, &world.tempAllocator, &world.jobSystem);
        }
    }
    return timeline;
}
} // namespace forge
