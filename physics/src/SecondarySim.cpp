// clang-format off
#include <Jolt/Jolt.h>
// clang-format on
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Geometry/ClosestPoint.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyInterface.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/Collision/CollidePointResult.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/SoftBody/SoftBodyCreationSettings.h>
#include <Jolt/Physics/SoftBody/SoftBodyMotionProperties.h>
#include <Jolt/Physics/SoftBody/SoftBodySharedSettings.h>
#include <Jolt/RegisterTypes.h>

#include "SimulationFloor.hpp"
#include "forge/Physics.hpp"
#include "forge/SecondarySim.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace forge {
namespace {

namespace SBLayers {
static constexpr JPH::ObjectLayer NON_MOVING = 0;
static constexpr JPH::ObjectLayer MOVING = 1;
static constexpr JPH::ObjectLayer NUM_LAYERS = 2;
} // namespace SBLayers

namespace SBBroadPhase {
static constexpr JPH::BroadPhaseLayer NON_MOVING(0);
static constexpr JPH::BroadPhaseLayer MOVING(1);
static constexpr JPH::uint NUM_LAYERS(2);
} // namespace SBBroadPhase

class SBObjectLayerPairFilter final : public JPH::ObjectLayerPairFilter {
  public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        if (a == SBLayers::NON_MOVING) {
            return b == SBLayers::MOVING;
        }
        return true;
    }
};

class SBBPLayerInterface final : public JPH::BroadPhaseLayerInterface {
    JPH::BroadPhaseLayer table[SBLayers::NUM_LAYERS];

  public:
    SBBPLayerInterface() {
        table[SBLayers::NON_MOVING] = SBBroadPhase::NON_MOVING;
        table[SBLayers::MOVING] = SBBroadPhase::MOVING;
    }
    JPH::uint GetNumBroadPhaseLayers() const override { return SBBroadPhase::NUM_LAYERS; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
        return table[layer < SBLayers::NUM_LAYERS ? layer : 0];
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer) const override { return "FORGE_SB"; }
#endif
};

class SBObjectVsBPLayerFilter final : public JPH::ObjectVsBroadPhaseLayerFilter {
  public:
    bool ShouldCollide(JPH::ObjectLayer l1, JPH::BroadPhaseLayer l2) const override {
        if (l1 == SBLayers::NON_MOVING) {
            return l2 == SBBroadPhase::MOVING;
        }
        return true;
    }
};

static double len3(Vec3 v) { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
static Vec3 sub3(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 add3(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 scale3(Vec3 v, double s) { return {v.x * s, v.y * s, v.z * s}; }
static double dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Vec3 norm3(Vec3 v) {
    double l = len3(v);
    return l > 1e-9 ? Vec3{v.x / l, v.y / l, v.z / l} : Vec3{0, -1, 0};
}

static Mesh subdivideMeshEdges(const Mesh& input, double maxEdgeLen, int maxPasses = 5) {
    Mesh m = input;
    for (int pass = 0; pass < maxPasses; pass++) {
        size_t nf = m.triangles.size() / 3;
        if (nf > 12000) {
            break;
        }
        bool splitAny = false;
        std::vector<uint32_t> nextTris;
        std::vector<std::string> nextMats;
        std::vector<uint32_t> nextIDs;
        std::vector<uint8_t> nextCuts;
        nextTris.reserve(nf * 6);
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midCache;

        auto midpoint = [&](uint32_t a, uint32_t b) -> uint32_t {
            auto key = std::minmax(a, b);
            if (auto it = midCache.find(key); it != midCache.end()) {
                return it->second;
            }
            const Vec3& pa = m.positions[a];
            const Vec3& pb = m.positions[b];
            uint32_t idx = uint32_t(m.positions.size());
            m.positions.push_back({(pa.x + pb.x) * 0.5, (pa.y + pb.y) * 0.5, (pa.z + pb.z) * 0.5});
            midCache[key] = idx;
            return idx;
        };

        for (size_t f = 0; f < nf; f++) {
            uint32_t i0 = m.triangles[f * 3];
            uint32_t i1 = m.triangles[f * 3 + 1];
            uint32_t i2 = m.triangles[f * 3 + 2];
            const uint32_t v[] = {i0, i1, i2};
            uint32_t mid[3]{};
            bool subdivide[3]{};
            int count = 0;
            for (int e = 0; e < 3; ++e) {
                const uint32_t a = v[e], b = v[(e + 1) % 3];
                // Both triangles sharing an edge must make the same decision.
                if (len3(sub3(m.positions[a], m.positions[b])) > maxEdgeLen) {
                    subdivide[e] = true;
                    mid[e] = midpoint(a, b);
                    ++count;
                }
            }
            auto triangle = [&](uint32_t a, uint32_t b, uint32_t c) {
                nextTris.insert(nextTris.end(), {a, b, c});
                nextMats.push_back(f < m.faceMaterials.size() ? m.faceMaterials[f] : "cloth");
                nextIDs.push_back(f < m.faceIDs.size() ? m.faceIDs[f] : uint32_t(f));
                nextCuts.push_back(f < m.cutFaces.size() ? m.cutFaces[f] : uint8_t(0));
            };
            if (count == 0) {
                triangle(i0, i1, i2);
                continue;
            }
            splitAny = true;
            if (count == 3) {
                for (int e = 0; e < 3; ++e)
                    triangle(v[e], mid[e], mid[(e + 2) % 3]);
                triangle(mid[0], mid[1], mid[2]);
                continue;
            }
            // Rotate the face so AB is the single split edge, or AB and BC
            // are the two split edges. Keep all child triangles in source winding.
            int e = 0;
            while (!subdivide[e] || (count == 2 && !subdivide[(e + 1) % 3]))
                ++e;
            const int f1 = (e + 1) % 3, f2 = (e + 2) % 3;
            triangle(v[e], mid[e], v[f2]);
            if (count == 1) {
                triangle(mid[e], v[f1], v[f2]);
            } else {
                triangle(mid[e], v[f1], mid[f1]);
                triangle(mid[e], mid[f1], v[f2]);
            }
        }
        m.triangles = std::move(nextTris);
        m.faceMaterials = std::move(nextMats);
        m.faceIDs = std::move(nextIDs);
        m.cutFaces = std::move(nextCuts);
        if (!splitAny) {
            break;
        }
    }
    return m;
}

static JPH::ShapeRefC buildStaticMeshShape(const Mesh& m) {
    JPH::TriangleList tris;
    size_t nf = m.triangles.size() / 3;
    tris.reserve(nf);
    for (size_t f = 0; f < nf; f++) {
        const Vec3& a = m.positions[m.triangles[f * 3]];
        const Vec3& b = m.positions[m.triangles[f * 3 + 1]];
        const Vec3& c = m.positions[m.triangles[f * 3 + 2]];
        if (len3(cross3(sub3(b, a), sub3(c, a))) < 1e-8) {
            continue;
        }
        tris.push_back(JPH::Triangle(JPH::Float3(float(a.x), float(a.y), float(a.z)),
                                     JPH::Float3(float(b.x), float(b.y), float(b.z)),
                                     JPH::Float3(float(c.x), float(c.y), float(c.z))));
    }
    if (tris.empty()) {
        return new JPH::BoxShape(JPH::Vec3(0.01f, 0.01f, 0.01f));
    }
    JPH::MeshShapeSettings settings(std::move(tris));
    auto res = settings.Create();
    if (res.HasError()) {
        return new JPH::BoxShape(JPH::Vec3(0.05f, 0.05f, 0.05f));
    }
    return res.Get();
}

using Quat4 = std::array<float, 4>;
using Mat16 = std::array<float, 16>;

// A triangle surface can support cloth even when it is open. Only a closed
// collider has a measurable interior. Jolt tests containment using its mesh BVH.
struct SolidCollider {
    const Mesh& mesh;
    JPH::ShapeRefC shape;

    double penetration(JPH::Vec3 point) const {
        JPH::AnyHitCollisionCollector<JPH::CollidePointCollector> inside;
        shape->CollidePoint(point - shape->GetCenterOfMass(), JPH::SubShapeIDCreator{}, inside);
        if (!inside.HadHit())
            return 0.0;

        float nearest2 = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < mesh.triangles.size(); i += 3) {
            JPH::Vec3 triangle[3];
            for (int k = 0; k < 3; ++k) {
                auto v = mesh.positions[mesh.triangles[i + k]];
                triangle[k] = JPH::Vec3(float(v.x), float(v.y), float(v.z)) - point;
            }
            JPH::uint32 feature;
            auto closest = JPH::ClosestPoint::GetClosestPointOnTriangle<false>(
                triangle[0], triangle[1], triangle[2], feature);
            nearest2 = std::min(nearest2, closest.LengthSq());
        }
        return std::sqrt(nearest2);
    }
};

static Quat4 quatMul(const Quat4& a, const Quat4& b) {
    return {a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
}

static Quat4 quatConj(const Quat4& q) { return {-q[0], -q[1], -q[2], q[3]}; }

static Vec3 quatRotate(const Quat4& q, Vec3 v) {
    Vec3 qv{q[0], q[1], q[2]};
    Vec3 t = scale3(cross3(qv, v), 2.0);
    return add3(v, add3(scale3(t, q[3]), cross3(qv, t)));
}

static Quat4 quatFromTwoVectors(Vec3 from, Vec3 to) {
    Vec3 u = norm3(from), v = norm3(to);
    double d = dot3(u, v);
    if (d > 0.999999) {
        return {0, 0, 0, 1};
    }
    if (d < -0.999999) {
        Vec3 ortho = std::abs(u.x) < 0.9 ? cross3({1, 0, 0}, u) : cross3({0, 0, 1}, u);
        ortho = norm3(ortho);
        return {float(ortho.x), float(ortho.y), float(ortho.z), 0.0f};
    }
    Vec3 cr = cross3(u, v);
    double s = std::sqrt((1.0 + d) * 2.0);
    return {float(cr.x / s), float(cr.y / s), float(cr.z / s), float(0.5 * s)};
}

static void computeJointWorldTransforms(const RiggedModel& rig, const std::vector<Quat4>& localRots,
                                        Vec3 rootTrans, std::vector<Vec3>& outPos,
                                        std::vector<Quat4>& outRot) {
    size_t nj = rig.joints.size();
    outPos.resize(nj);
    outRot.resize(nj);
    for (size_t j = 0; j < nj; j++) {
        Quat4 lr = j < localRots.size() ? localRots[j] : rig.joints[j].localRotation;
        int p = rig.joints[j].parent;
        if (p < 0) {
            outPos[j] = rootTrans;
            outRot[j] = lr;
        } else {
            outPos[j] = add3(outPos[size_t(p)],
                             quatRotate(outRot[size_t(p)], rig.joints[j].localTranslation));
            outRot[j] = quatMul(outRot[size_t(p)], lr);
        }
    }
}

static Vec3 pushPointOutOfCapsule(Vec3 pt, Vec3 a, Vec3 b, double radius, double& maxPenOut) {
    Vec3 ab = sub3(b, a);
    double ab2 = dot3(ab, ab);
    double t = ab2 > 1e-8 ? std::clamp(dot3(sub3(pt, a), ab) / ab2, 0.0, 1.0) : 0.0;
    Vec3 closest = add3(a, scale3(ab, t));
    Vec3 diff = sub3(pt, closest);
    double dist = len3(diff);
    if (dist < radius) {
        double pen = radius - dist;
        maxPenOut = std::max(maxPenOut, pen);
        Vec3 dir = dist > 1e-6 ? scale3(diff, 1.0 / dist) : Vec3{0, 0, 1};
        return add3(closest, scale3(dir, radius));
    }
    return pt;
}
} // namespace

DrapeResult drapeSoftBody(const Mesh& clothInput, const std::vector<Mesh>& staticColliders,
                          const DrapeOptions& opts) {
    if (clothInput.positions.empty() || clothInput.triangles.empty()) {
        throw std::invalid_argument("drape requires non-empty cloth geometry");
    }
    if (opts.pinMode != "none" && opts.pinMode != "top_edge" && opts.pinMode != "top_corners" &&
        opts.pinMode != "corners" && opts.pinMode != "center") {
        throw std::invalid_argument(
            "drape pin mode must be 'none', 'top_edge', 'top_corners', 'corners' or 'center'");
    }

    initPhysicsRuntime();

    Metrics bounds = inspect(clothInput);
    double span =
        std::max({bounds.maximum.x - bounds.minimum.x, bounds.maximum.y - bounds.minimum.y,
                  bounds.maximum.z - bounds.minimum.z});
    double edgeLimit = std::max(0.025, std::min(opts.maxEdgeM, span * 0.14));
    Mesh cloth = subdivideMeshEdges(clothInput, edgeLimit, 5);

    size_t nv = cloth.positions.size();
    size_t nf = cloth.triangles.size() / 3;

    // Weld coincident vertices for Jolt SoftBody topological connectivity, mapping back afterwards
    std::vector<Vec3> uniqueVerts;
    std::vector<uint32_t> oldToUnique(nv);
    const double weldEps = 1e-5;
    // Search a strip on the longest axis before testing actual 3D distances.
    // The same index serves coincident seams and the short cross-thickness struts.
    Vec3 extent = sub3(bounds.maximum, bounds.minimum);
    int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : extent.y >= extent.z ? 1 : 2;
    auto coordinate = [axis](Vec3 p) { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; };
    std::multimap<double, uint32_t> byAxis;
    auto nearby = [&](Vec3 p, double radius, auto visit) {
        double center = coordinate(p);
        auto end = byAxis.upper_bound(center + radius);
        for (auto it = byAxis.lower_bound(center - radius); it != end; ++it)
            visit(it->second);
    };
    for (size_t i = 0; i < nv; i++) {
        const Vec3& p = cloth.positions[i];
        uint32_t found = uint32_t(uniqueVerts.size());
        nearby(p, weldEps, [&](uint32_t u) {
            if (std::abs(uniqueVerts[u].x - p.x) < weldEps &&
                std::abs(uniqueVerts[u].y - p.y) < weldEps &&
                std::abs(uniqueVerts[u].z - p.z) < weldEps)
                found = std::min(found, u);
        });
        oldToUnique[i] = found;
        if (found == uniqueVerts.size()) {
            byAxis.emplace(coordinate(p), found);
            uniqueVerts.push_back(p);
        }
    }

    size_t nu = uniqueVerts.size();
    Vec3 lo = bounds.minimum, hi = bounds.maximum;
    double dx = std::max(1e-4, hi.x - lo.x);
    double dy = std::max(1e-4, hi.y - lo.y);
    double dz = std::max(1e-4, hi.z - lo.z);
    Vec3 mid{(lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, (lo.z + hi.z) * 0.5};

    JPH::Ref<JPH::SoftBodySharedSettings> shared = new JPH::SoftBodySharedSettings();
    size_t pinnedCount = 0;
    for (size_t u = 0; u < nu; u++) {
        const Vec3& p = uniqueVerts[u];
        bool pin = false;
        if (opts.pinMode == "top_edge") {
            pin = (p.y >= hi.y - 0.06 * dy);
        } else if (opts.pinMode == "top_corners") {
            bool nearTop = (p.y >= hi.y - 0.08 * dy);
            bool nearSide = (p.x <= lo.x + 0.08 * dx || p.x >= hi.x - 0.08 * dx);
            pin = nearTop && nearSide;
        } else if (opts.pinMode == "corners") {
            bool cx = (p.x <= lo.x + 0.08 * dx || p.x >= hi.x - 0.08 * dx);
            bool cz = (p.z <= lo.z + 0.08 * dz || p.z >= hi.z - 0.08 * dz);
            pin = cx && cz;
        } else if (opts.pinMode == "center") {
            pin = (std::hypot(p.x - mid.x, p.z - mid.z) <= 0.10 * std::max(dx, dz));
        }
        if (pin) {
            pinnedCount++;
        }
        JPH::SoftBodySharedSettings::Vertex sv;
        sv.mPosition = JPH::Float3(float(p.x), float(p.y), float(p.z));
        sv.mInvMass = pin ? 0.0f : 1.0f;
        shared->mVertices.push_back(sv);
    }

    for (size_t f = 0; f < nf; f++) {
        uint32_t u0 = oldToUnique[cloth.triangles[f * 3]];
        uint32_t u1 = oldToUnique[cloth.triangles[f * 3 + 1]];
        uint32_t u2 = oldToUnique[cloth.triangles[f * 3 + 2]];
        if (u0 != u1 && u1 != u2 && u2 != u0) {
            shared->mFaces.push_back(JPH::SoftBodySharedSettings::Face(u0, u1, u2));
        }
    }

    JPH::SoftBodySharedSettings::VertexAttributes va(
        float(opts.compliance), float(opts.compliance * 2.0), float(opts.bendCompliance),
        pinnedCount > 0 ? JPH::SoftBodySharedSettings::ELRAType::EuclideanDistance
                        : JPH::SoftBodySharedSettings::ELRAType::None,
        1.02f);
    shared->CreateConstraints(&va, 1, JPH::SoftBodySharedSettings::EBendType::Distance);

    // Add cross-thickness struts for thin solid sheets so top & bottom faces stay separated
    double minDim = std::min({dx, dy, dz});
    if (minDim > 1e-4 && minDim < 0.06 * std::max({dx, dy, dz})) {
        double maxStrut = minDim * 2.2;
        for (size_t i = 0; i < nu; i++) {
            int bestJ = -1;
            double bestD = maxStrut;
            nearby(uniqueVerts[i], maxStrut, [&](uint32_t j) {
                if (j <= i)
                    return;
                double d = len3(sub3(uniqueVerts[i], uniqueVerts[j]));
                if (d > minDim * 0.45 && (d < bestD || (d == bestD && int(j) < bestJ))) {
                    bestD = d;
                    bestJ = int(j);
                }
            });
            if (bestJ >= 0) {
                JPH::SoftBodySharedSettings::Edge strut(uint32_t(i), uint32_t(bestJ), 1e-6f);
                strut.mRestLength = float(bestD);
                shared->mEdgeConstraints.push_back(strut);
            }
        }
    }
    shared->mVertexRadius = 0.004f;
    shared->Optimize();

    JPH::TempAllocatorImpl tempAlloc(16 * 1024 * 1024);
    JPH::JobSystemSingleThreaded jobSystem(JPH::cMaxPhysicsJobs);
    SBBPLayerInterface bpInterface;
    SBObjectVsBPLayerFilter objVsBp;
    SBObjectLayerPairFilter pairFilter;
    JPH::PhysicsSystem sys;
    sys.Init(256, 0, 2048, 2048, bpInterface, objVsBp, pairFilter);
    sys.SetGravity(JPH::Vec3(0.0f, -9.81f, 0.0f));

    auto& bi = sys.GetBodyInterface();
    std::vector<JPH::BodyID> cleanupIds;

    // Ground plane box
    {
        auto floor = detail::floorFootprint({&clothInput, 1}, 40.0);
        JPH::BodyCreationSettings floorCfg(
            new JPH::BoxShape(JPH::Vec3(float(floor.halfX), 0.5f, float(floor.halfZ))),
            JPH::RVec3(floor.x, opts.floorY - 0.5, floor.z), JPH::Quat::sIdentity(),
            JPH::EMotionType::Static, SBLayers::NON_MOVING);
        cleanupIds.push_back(bi.CreateAndAddBody(floorCfg, JPH::EActivation::DontActivate));
    }

    std::vector<SolidCollider> solidColliders;
    for (const auto& col : staticColliders) {
        auto stats = inspect(col);
        auto shape = buildStaticMeshShape(col);
        if (stats.watertight && stats.volume > 0)
            solidColliders.push_back({col, shape});
        JPH::BodyCreationSettings colCfg(shape, JPH::RVec3::sZero(), JPH::Quat::sIdentity(),
                                         JPH::EMotionType::Static, SBLayers::NON_MOVING);
        colCfg.mFriction = 0.65f;
        cleanupIds.push_back(bi.CreateAndAddBody(colCfg, JPH::EActivation::DontActivate));
    }

    JPH::SoftBodyCreationSettings sbCfg(shared, JPH::RVec3::sZero(), JPH::Quat::sIdentity(),
                                        SBLayers::MOVING);
    sbCfg.mUpdatePosition = false;
    sbCfg.mNumIterations = 8;
    sbCfg.mLinearDamping = float(opts.damping);
    sbCfg.mFriction = 0.6f;
    JPH::BodyID sbId = bi.CreateAndAddSoftBody(sbCfg, JPH::EActivation::Activate);
    cleanupIds.push_back(sbId);

    sys.OptimizeBroadPhase();

    int steps = std::max(1, int(std::ceil(opts.durationSeconds * 60.0)));
    bool hasWind = len3(opts.wind) > 1e-4;
    for (int s = 0; s < steps; s++) {
        if (hasWind) {
            JPH::BodyLockWrite lock(sys.GetBodyLockInterface(), sbId);
            if (lock.Succeeded()) {
                auto* mp = static_cast<JPH::SoftBodyMotionProperties*>(
                    lock.GetBody().GetMotionProperties());
                float gust = float(0.85 + 0.25 * std::sin(double(s) * 0.22));
                JPH::Vec3 dv(float(opts.wind.x) * gust * (1.0f / 60.0f),
                             float(opts.wind.y) * gust * (1.0f / 60.0f),
                             float(opts.wind.z) * gust * (1.0f / 60.0f));
                for (auto& v : mp->GetVertices()) {
                    if (v.mInvMass > 0.0f) {
                        v.mVelocity += dv;
                    }
                }
            }
        }
        sys.Update(1.0f / 60.0f, 2, &tempAlloc, &jobSystem);
    }

    std::vector<Vec3> finalUnique = uniqueVerts;
    double maxPen = 0.0;
    {
        JPH::BodyLockRead lock(sys.GetBodyLockInterface(), sbId);
        if (lock.Succeeded()) {
            const auto* mp = static_cast<const JPH::SoftBodyMotionProperties*>(
                lock.GetBody().GetMotionProperties());
            const auto& verts = mp->GetVertices();
            for (size_t u = 0; u < std::min<size_t>(nu, verts.size()); u++) {
                Vec3 p{verts[JPH::uint(u)].mPosition.GetX(), verts[JPH::uint(u)].mPosition.GetY(),
                       verts[JPH::uint(u)].mPosition.GetZ()};
                if (p.y < opts.floorY) {
                    maxPen = std::max(maxPen, opts.floorY - p.y);
                    p.y = opts.floorY;
                }
                for (const auto& collider : solidColliders)
                    maxPen = std::max(maxPen, collider.penetration(
                                                  JPH::Vec3(float(p.x), float(p.y), float(p.z))));
                finalUnique[u] = p;
            }
        }
    }

    for (auto id : cleanupIds) {
        if (!id.IsInvalid()) {
            bi.RemoveBody(id);
            bi.DestroyBody(id);
        }
    }

    double sumDisp = 0.0, maxDisp = 0.0;
    for (size_t i = 0; i < nv; i++) {
        Vec3 newP = finalUnique[oldToUnique[i]];
        double d = len3(sub3(newP, cloth.positions[i]));
        sumDisp += d;
        maxDisp = std::max(maxDisp, d);
        cloth.positions[i] = newP;
    }

    DrapeReport rep;
    rep.maxDisplacementM = maxDisp;
    rep.meanDisplacementM = sumDisp / double(std::max<size_t>(1, nv));
    rep.maxColliderPenetrationM = maxPen;
    rep.pinnedVertices = pinnedCount;
    rep.simulatedVertices = nu;
    rep.valid = (maxPen <= 0.005) && std::isfinite(maxDisp);
    rep.hint = rep.valid ? "XPBD soft-body drape converged cleanly"
                         : "soft-body drape residual penetration exceeded 5mm";
    return {std::move(cloth), rep};
}

SecondaryMotionResult simulateSecondaryBoneChains(const RiggedModel& baseRig,
                                                  const RigAnimationClip* baseClip,
                                                  const Mesh& secondaryPartMesh,
                                                  const SecondaryChainOptions& opts) {
    if (baseRig.joints.empty()) {
        throw std::invalid_argument("secondary_motion requires a rigged character");
    }
    if (secondaryPartMesh.positions.empty() || secondaryPartMesh.triangles.empty()) {
        throw std::invalid_argument("secondary_motion requires non-empty secondary part geometry");
    }
    int nSegs = std::clamp(opts.segments, 2, 10);

    int attachIdx = -1;
    for (size_t j = 0; j < baseRig.joints.size(); j++) {
        if (baseRig.joints[j].name == opts.attachBone) {
            attachIdx = int(j);
            break;
        }
    }
    if (attachIdx < 0) {
        attachIdx = 0;
    }

    Metrics pBounds = inspect(secondaryPartMesh);
    double spanY = pBounds.maximum.y - pBounds.minimum.y;
    double spanZ = pBounds.maximum.z - pBounds.minimum.z;
    // Subdivide secondary cloth/hair mesh so it deforms smoothly across N bones
    Mesh part =
        subdivideMeshEdges(secondaryPartMesh, std::max(0.03, std::max(spanY, spanZ) * 0.14), 4);

    // Determine primary hang axis (from top/anchor near attachBone toward free tip)
    Vec3 anchorRest = baseRig.joints[size_t(attachIdx)].restWorldPos;
    Vec3 tipRest = anchorRest;
    double maxDist = 0.0;
    for (const auto& p : part.positions) {
        double d = len3(sub3(p, anchorRest));
        if (d > maxDist) {
            maxDist = d;
            tipRest = p;
        }
    }
    // Project chain along centerline from top of part to bottom/tip of part
    Vec3 chainStart{(pBounds.minimum.x + pBounds.maximum.x) * 0.5, pBounds.maximum.y,
                    (pBounds.minimum.z + pBounds.maximum.z) * 0.5};
    Vec3 chainEnd{(pBounds.minimum.x + pBounds.maximum.x) * 0.5, pBounds.minimum.y,
                  pBounds.maximum.z};
    if (len3(sub3(tipRest, anchorRest)) > 0.08 && spanZ > spanY * 1.4) {
        // Horizontal tail/streamer extending along +Z
        chainStart = {(pBounds.minimum.x + pBounds.maximum.x) * 0.5,
                      (pBounds.minimum.y + pBounds.maximum.y) * 0.5, pBounds.minimum.z};
        chainEnd = {(pBounds.minimum.x + pBounds.maximum.x) * 0.5,
                    (pBounds.minimum.y + pBounds.maximum.y) * 0.5, pBounds.maximum.z};
    }

    RiggedModel combined = baseRig;
    size_t firstChainJoint = combined.joints.size();
    std::vector<Vec3> chainRestWorld(static_cast<size_t>(nSegs + 1));
    for (int s = 0; s <= nSegs; s++) {
        double t = double(s) / double(nSegs);
        chainRestWorld[size_t(s)] = {chainStart.x + (chainEnd.x - chainStart.x) * t,
                                     chainStart.y + (chainEnd.y - chainStart.y) * t,
                                     chainStart.z + (chainEnd.z - chainStart.z) * t};
    }

    for (int s = 0; s < nSegs; s++) {
        RigJoint cj;
        cj.name = opts.chainPrefix + "_" + std::to_string(s);
        cj.parent = (s == 0) ? attachIdx : int(firstChainJoint + size_t(s - 1));
        cj.restWorldPos = chainRestWorld[size_t(s)];
        Vec3 parPos = combined.joints[size_t(cj.parent)].restWorldPos;
        cj.localTranslation = sub3(cj.restWorldPos, parPos);
        cj.inverseBindMatrix = {1,
                                0,
                                0,
                                0,
                                0,
                                1,
                                0,
                                0,
                                0,
                                0,
                                1,
                                0,
                                float(-cj.restWorldPos.x),
                                float(-cj.restWorldPos.y),
                                float(-cj.restWorldPos.z),
                                1};
        combined.joints.push_back(cj);
    }

    // Merge secondary part geometry + smooth 2-bone chain weights
    uint32_t baseVertOffset = uint32_t(combined.mesh.positions.size());
    Vec3 chainAxis = sub3(chainEnd, chainStart);
    double chainLen2 = std::max(1e-6, dot3(chainAxis, chainAxis));
    for (const auto& p : part.positions) {
        combined.mesh.positions.push_back(p);
        double u = std::clamp(dot3(sub3(p, chainStart), chainAxis) / chainLen2, 0.0, 0.9999);
        double segF = u * double(nSegs - 1);
        int b0 = std::clamp(int(std::floor(segF)), 0, nSegs - 1);
        int b1 = std::min(nSegs - 1, b0 + 1);
        float w1 = float(segF - double(b0));
        float w0 = 1.0f - w1;
        uint16_t j0 = uint16_t(firstChainJoint + size_t(b0));
        uint16_t j1 = uint16_t(firstChainJoint + size_t(b1));
        if (j0 == j1) {
            combined.skinJoints.push_back({j0, 0, 0, 0});
            combined.skinWeights.push_back({1.0f, 0.0f, 0.0f, 0.0f});
        } else {
            combined.skinJoints.push_back({j0, j1, 0, 0});
            combined.skinWeights.push_back({w0, w1, 0.0f, 0.0f});
        }
    }
    for (uint32_t idx : part.triangles) {
        combined.mesh.triangles.push_back(baseVertOffset + idx);
    }
    size_t pFaces = part.triangles.size() / 3;
    for (size_t f = 0; f < pFaces; f++) {
        combined.mesh.faceMaterials.push_back(f < part.faceMaterials.size() ? part.faceMaterials[f]
                                                                            : "cloth");
        combined.mesh.faceIDs.push_back(uint32_t(combined.mesh.faceIDs.size()));
        combined.mesh.cutFaces.push_back(0);
    }

    // Build source animation timeline (or synthesize an idle motion/wind clip if static)
    RigAnimationClip clip;
    if (baseClip && !baseClip->frames.empty()) {
        clip = *baseClip;
    } else {
        clip.name = "secondary_sim";
        clip.durationSeconds = opts.fallbackDurationSeconds;
        int nFrames = std::max(12, int(std::ceil(clip.durationSeconds * 30.0)));
        for (int f = 0; f <= nFrames; f++) {
            RigAnimationFrame fr;
            fr.timeSeconds = clip.durationSeconds * double(f) / double(nFrames);
            fr.rootTranslation = baseRig.joints[0].localTranslation;
            fr.localRotations.resize(baseRig.joints.size(), {0, 0, 0, 1});
            clip.frames.push_back(std::move(fr));
        }
    }

    // Simulate XPBD particle chain over clip frames with body-capsule collision!
    std::vector<Vec3> particles = chainRestWorld;
    std::vector<Vec3> velocities(static_cast<size_t>(nSegs + 1), {0, 0, 0});
    std::vector<double> restSegLen(static_cast<size_t>(nSegs));
    Vec3 restDir = norm3(sub3(chainEnd, chainStart));
    for (int s = 0; s < nSegs; s++) {
        restSegLen[size_t(s)] =
            std::max(1e-3, len3(sub3(chainRestWorld[size_t(s + 1)], chainRestWorld[size_t(s)])));
    }

    Vec3 attachOffsetLocal = combined.joints[firstChainJoint].localTranslation;
    double maxCapPen = 0.0;
    double maxSwingDeg = 0.0;

    // Warm-up + simulate across frames
    double prevT = clip.frames.front().timeSeconds;
    for (size_t fi = 0; fi < clip.frames.size(); fi++) {
        auto& fr = clip.frames[fi];
        fr.localRotations.resize(combined.joints.size(), {0, 0, 0, 1});

        std::vector<Vec3> jointWorldPos;
        std::vector<Quat4> jointWorldRot;
        computeJointWorldTransforms(combined, fr.localRotations, fr.rootTranslation, jointWorldPos,
                                    jointWorldRot);

        Vec3 rootChainWorld = add3(jointWorldPos[size_t(attachIdx)],
                                   quatRotate(jointWorldRot[size_t(attachIdx)], attachOffsetLocal));
        Quat4 attachWorldRot = jointWorldRot[size_t(attachIdx)];
        Vec3 idealAxisWorld = quatRotate(attachWorldRot, restDir);

        double frameDt = (fi == 0) ? (1.0 / 30.0) : std::max(1.0 / 120.0, fr.timeSeconds - prevT);
        prevT = fr.timeSeconds;
        int substeps = 6;
        double dt = frameDt / double(substeps);

        for (int sub = 0; sub < substeps; sub++) {
            particles[0] = rootChainWorld;
            velocities[0] = {0, 0, 0};

            double gust = 0.9 + 0.25 * std::sin(fr.timeSeconds * 4.5);
            for (int s = 1; s <= nSegs; s++) {
                Vec3 acc{opts.wind.x * gust * 3.5, -9.81 + opts.wind.y * gust * 3.5,
                         opts.wind.z * gust * 3.5};
                velocities[size_t(s)] =
                    scale3(add3(velocities[size_t(s)], scale3(acc, dt)), 1.0 - opts.damping * 0.2);
                particles[size_t(s)] =
                    add3(particles[size_t(s)], scale3(velocities[size_t(s)], dt));
            }

            // XPBD distance + angular bend stiffness + character limb capsule collision
            for (int iter = 0; iter < 6; iter++) {
                particles[0] = rootChainWorld;
                for (int s = 0; s < nSegs; s++) {
                    Vec3 a = particles[size_t(s)];
                    Vec3 b = particles[size_t(s + 1)];
                    Vec3 diff = sub3(b, a);
                    double d = len3(diff);
                    double restL = restSegLen[size_t(s)];
                    if (d > 1e-7) {
                        Vec3 corr = scale3(diff, (d - restL) / d);
                        if (s == 0) {
                            particles[size_t(s + 1)] = sub3(b, corr);
                        } else {
                            particles[size_t(s)] = add3(a, scale3(corr, 0.35));
                            particles[size_t(s + 1)] = sub3(b, scale3(corr, 0.65));
                        }
                    }
                    // Angular stiffness pulling softly toward parent-aligned rest hang direction
                    Vec3 targetPos = add3(particles[size_t(s)], scale3(idealAxisWorld, restL));
                    double kBend = std::clamp(opts.stiffness, 0.0, 0.95) * 0.18;
                    particles[size_t(s + 1)] = add3(scale3(particles[size_t(s + 1)], 1.0 - kBend),
                                                    scale3(targetPos, kBend));
                }

                // Collide against primary body capsules (exclude the secondary chain itself)
                for (int s = 1; s <= nSegs; s++) {
                    if (particles[size_t(s)].y < 0.015) {
                        particles[size_t(s)].y = 0.015;
                    }
                    for (size_t bj = 1; bj < firstChainJoint; bj++) {
                        int bp = combined.joints[bj].parent;
                        if (bp >= 0 && size_t(bp) < firstChainJoint) {
                            double dummyPen = 0.0;
                            particles[size_t(s)] = pushPointOutOfCapsule(
                                particles[size_t(s)], jointWorldPos[size_t(bp)], jointWorldPos[bj],
                                opts.capsuleInflateM, dummyPen);
                        }
                    }
                }
            }
        }

        // Measure post-solve residual penetration & convert particle positions to joint rotations!
        Quat4 parentWorldQ = attachWorldRot;
        for (int s = 0; s < nSegs; s++) {
            Vec3 segWorld = norm3(sub3(particles[size_t(s + 1)], particles[size_t(s)]));
            double cosAng = std::clamp(dot3(segWorld, idealAxisWorld), -1.0, 1.0);
            maxSwingDeg = std::max(maxSwingDeg, std::acos(cosAng) * 180.0 / 3.141592653589793);

            Vec3 segInParent = quatRotate(quatConj(parentWorldQ), segWorld);
            Quat4 localQ = quatFromTwoVectors(restDir, segInParent);
            fr.localRotations[firstChainJoint + size_t(s)] = localQ;
            parentWorldQ = quatMul(parentWorldQ, localQ);

            for (size_t bj = 1; bj < firstChainJoint; bj++) {
                int bp = combined.joints[bj].parent;
                if (bp >= 0 && size_t(bp) < firstChainJoint) {
                    pushPointOutOfCapsule(particles[size_t(s + 1)], jointWorldPos[size_t(bp)],
                                          jointWorldPos[bj], opts.capsuleInflateM * 0.75,
                                          maxCapPen);
                }
            }
        }
    }

    // Evaluate sample frame for preview/spatial checks
    size_t sampleIdx = 0;
    double bestDt = 1e9;
    for (size_t fi = 0; fi < clip.frames.size(); fi++) {
        double dt = std::abs(clip.frames[fi].timeSeconds - opts.sampleTimeSeconds);
        if (dt < bestDt) {
            bestDt = dt;
            sampleIdx = fi;
        }
    }
    Asset posed = evaluateRigPose(combined, clip.frames[sampleIdx].localRotations,
                                  clip.frames[sampleIdx].rootTranslation);

    SecondaryMotionReport rep;
    rep.chainJointsAdded = size_t(nSegs);
    rep.maxCapsulePenetrationM = maxCapPen;
    rep.maxSwingDegrees = maxSwingDeg;
    rep.valid = (maxCapPen <= 0.008) && std::isfinite(maxSwingDeg);
    rep.hint = "XPBD secondary bone chain baked to standard glTF skin animation";
    return {std::move(combined), std::move(clip), std::move(posed), rep};
}

} // namespace forge
