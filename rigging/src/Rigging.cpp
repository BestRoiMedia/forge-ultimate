#include "forge/Portable.hpp"
#include "forge/Rigging.hpp"
#include "forge/Materials.hpp"
#include "forge/GLB.hpp"
#include "GLBScene.hpp"
#include "forge/StdLib.hpp"
#include <algorithm>
#include <cgltf.h>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <stdexcept>

namespace forge {
namespace fs = std::filesystem;
using J = nlohmann::json;

namespace {
using Mat4 = std::array<float, 16>;
using Quat = std::array<float, 4>;

static Mat4 matIdentity() { return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; }

static Mat4 matMul(const Mat4& a, const Mat4& b) {
    Mat4 m{};
    for (int c = 0; c < 4; c++) {
        for (int r = 0; r < 4; r++) {
            for (int k = 0; k < 4; k++) {
                m[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
            }
        }
    }
    return m;
}

static Mat4 matTRS(Vec3 t, Quat q, std::array<float, 3> s = {1.0f, 1.0f, 1.0f}) {
    float x = q[0], y = q[1], z = q[2], w = q[3];
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    Mat4 m{};
    m[0] = (1.0f - 2.0f * (yy + zz)) * s[0];
    m[1] = (2.0f * (xy + wz)) * s[0];
    m[2] = (2.0f * (xz - wy)) * s[0];
    m[3] = 0.0f;

    m[4] = (2.0f * (xy - wz)) * s[1];
    m[5] = (1.0f - 2.0f * (xx + zz)) * s[1];
    m[6] = (2.0f * (yz + wx)) * s[1];
    m[7] = 0.0f;

    m[8] = (2.0f * (xz + wy)) * s[2];
    m[9] = (2.0f * (yz - wx)) * s[2];
    m[10] = (1.0f - 2.0f * (xx + yy)) * s[2];
    m[11] = 0.0f;

    m[12] = float(t.x);
    m[13] = float(t.y);
    m[14] = float(t.z);
    m[15] = 1.0f;
    return m;
}

static Quat quatAxisAngle(Vec3 axis, double deg) {
    double l = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
    if (l < 1e-10) {
        return {0.0f, 0.0f, 0.0f, 1.0f};
    }
    double halfRad = (deg * 3.141592653589793 / 180.0) * 0.5;
    float s = float(std::sin(halfRad) / l);
    return {float(axis.x) * s, float(axis.y) * s, float(axis.z) * s, float(std::cos(halfRad))};
}

static Vec3 transformPoint(const Mat4& m, Vec3 p) {
    return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
}

static double distPointToSegment(Vec3 p, Vec3 a, Vec3 b) {
    Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z};
    Vec3 ap{p.x - a.x, p.y - a.y, p.z - a.z};
    double lenSq = ab.x * ab.x + ab.y * ab.y + ab.z * ab.z;
    double t = lenSq > 1e-12
                   ? std::clamp((ap.x * ab.x + ap.y * ab.y + ap.z * ab.z) / lenSq, 0.0, 1.0)
                   : 0.0;
    Vec3 proj{a.x + ab.x * t, a.y + ab.y * t, a.z + ab.z * t};
    double dx = p.x - proj.x, dy = p.y - proj.y, dz = p.z - proj.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}
} // namespace

Quat rotationFromRigMatrix(const float* m) {
    float sx = std::hypot(m[0], m[1], m[2]);
    float sy = std::hypot(m[4], m[5], m[6]);
    float sz = std::hypot(m[8], m[9], m[10]);
    float determinant = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9]) +
                        m[8] * (m[1] * m[6] - m[2] * m[5]);
    if (!(sx > 1e-8f && sy > 1e-8f && sz > 1e-8f)) {
        throw std::invalid_argument("cannot extract a joint rotation from a singular transform");
    }
    sx = std::copysign(sx, determinant);
    float r00 = m[0] / sx, r10 = m[1] / sx, r20 = m[2] / sx;
    float r01 = m[4] / sy, r11 = m[5] / sy, r21 = m[6] / sy;
    float r02 = m[8] / sz, r12 = m[9] / sz, r22 = m[10] / sz;
    float tr = r00 + r11 + r22;
    Quat q;
    if (tr > 0.0f) {
        float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = {(r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25f * s};
    } else if (r00 > r11 && r00 > r22) {
        float s = std::sqrt(1.0f + r00 - r11 - r22) * 2.0f;
        q = {0.25f * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s};
    } else if (r11 > r22) {
        float s = std::sqrt(1.0f + r11 - r00 - r22) * 2.0f;
        q = {(r01 + r10) / s, 0.25f * s, (r12 + r21) / s, (r02 - r20) / s};
    } else {
        float s = std::sqrt(1.0f + r22 - r00 - r11) * 2.0f;
        q = {(r02 + r20) / s, (r12 + r21) / s, 0.25f * s, (r10 - r01) / s};
    }
    float length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (float& v : q) {
        v /= length;
    }
    return q;
}

void scaleRig(RiggedModel& rig, double factor) {
    if (!(factor > 0) || !std::isfinite(factor))
        throw std::invalid_argument("rig scale must be positive");
    auto grow = [&](Vec3& v) { v = {v.x * factor, v.y * factor, v.z * factor}; };
    for (auto& p : rig.mesh.positions)
        grow(p);
    for (auto& joint : rig.joints) {
        grow(joint.restWorldPos);
        grow(joint.localTranslation);
        for (int k = 12; k < 15; ++k)
            joint.inverseBindMatrix[size_t(k)] = float(joint.inverseBindMatrix[size_t(k)] * factor);
    }
    for (auto& morph : rig.morphTargets)
        for (auto& delta : morph.positionDeltas)
            grow(delta);
}

size_t rigMotionRoot(const RiggedModel& rig) {
    auto it = std::find_if(rig.joints.begin(), rig.joints.end(),
                           [](const RigJoint& joint) { return joint.parent < 0; });
    if (it == rig.joints.end()) {
        throw std::invalid_argument("rig has no root joint");
    }
    return size_t(it - rig.joints.begin());
}

std::vector<Mat4> computeRigWorldMatrices(const RiggedModel& rig,
                                          const std::vector<Quat>& localRotations,
                                          Vec3 rootTranslation) {
    const size_t root = rigMotionRoot(rig);
    std::vector<Mat4> world(rig.joints.size());
    std::vector<uint8_t> state(rig.joints.size());
    auto resolve = [&](auto& self, size_t j) -> void {
        if (state[j] == 2) {
            return;
        }
        if (state[j] == 1) {
            throw std::invalid_argument("cycle in skin joint hierarchy");
        }
        state[j] = 1;
        const auto& joint = rig.joints[j];
        Vec3 translation = j == root ? rootTranslation : joint.localTranslation;
        Quat rotation = j < localRotations.size() ? localRotations[j] : joint.localRotation;
        Mat4 local = matTRS(translation, rotation, joint.localScale);
        if (joint.parent >= 0) {
            size_t parent = size_t(joint.parent);
            if (parent >= world.size()) {
                throw std::invalid_argument("skin joint parent index out of range");
            }
            self(self, parent);
            world[j] = matMul(world[parent], local);
        } else {
            world[j] = local;
        }
        state[j] = 2;
    };
    for (size_t j = 0; j < world.size(); ++j) {
        resolve(resolve, j);
    }
    return world;
}

Asset evaluateRigPose(const RiggedModel& rig,
                      const std::vector<std::array<float, 4>>& localRotations,
                      Vec3 rootTranslation) {
    size_t nj = rig.joints.size();
    if (nj == 0 || rig.mesh.positions.empty() ||
        rig.skinJoints.size() != rig.mesh.positions.size() ||
        rig.skinWeights.size() != rig.mesh.positions.size()) {
        throw std::invalid_argument("invalid rigged model state");
    }
    auto worldMats = computeRigWorldMatrices(rig, localRotations, rootTranslation);
    std::vector<Mat4> skinPalette(nj, matIdentity());
    std::map<std::string, Socket> sockets;

    for (size_t j = 0; j < nj; j++) {
        const auto& joint = rig.joints[j];
        skinPalette[j] = matMul(worldMats[j], joint.inverseBindMatrix);
        const auto& w = worldMats[j];
        sockets["node." + joint.name] = {
            {w[12], w[13], w[14]}, {w[4], w[5], w[6]}, {w[0], w[1], w[2]}};
    }

    Mesh posed = rig.mesh;
    for (size_t v = 0; v < rig.mesh.positions.size(); v++) {
        const Vec3 srcP = rig.mesh.positions[v];
        const auto& jIds = rig.skinJoints[v];
        const auto& jWts = rig.skinWeights[v];
        Vec3 accum{};
        double wsum = 0.0;
        for (int k = 0; k < 4; k++) {
            float w = jWts[k];
            if (w > 0.0f && jIds[k] < nj) {
                Vec3 tp = transformPoint(skinPalette[jIds[k]], srcP);
                accum.x += tp.x * w;
                accum.y += tp.y * w;
                accum.z += tp.z * w;
                wsum += w;
            }
        }
        if (wsum > 1e-6) {
            posed.positions[v] = {accum.x / wsum, accum.y / wsum, accum.z / wsum};
        }
    }

    Vec3 lo = posed.positions.front(), hi = lo;
    for (const auto& p : posed.positions) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    Vec3 c{(lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, (lo.z + hi.z) * 0.5};
    sockets["center"] = {c};
    sockets["top"] = {{c.x, hi.y, c.z}};
    sockets["bottom"] = {{c.x, lo.y, c.z}, {0, -1, 0}};
    return {std::move(posed), std::move(sockets), {}};
}

RigIntegrityReport checkRigCalisthenics(const RiggedModel& rig) {
    RigIntegrityReport rep;
    size_t nv = rig.mesh.positions.size();
    size_t nf = rig.mesh.triangles.size() / 3;
    for (size_t v = 0; v < nv; v++) {
        float sum = rig.skinWeights[v][0] + rig.skinWeights[v][1] + rig.skinWeights[v][2] +
                    rig.skinWeights[v][3];
        if (!std::isfinite(sum) || sum < 0.95f) {
            rep.unweightedVertices++;
        }
    }

    auto findJoint = [&](const std::string& needle) -> int {
        for (size_t i = 0; i < rig.joints.size(); i++) {
            std::string low = rig.joints[i].name;
            std::transform(low.begin(), low.end(), low.begin(), ::tolower);
            if (low.find(needle) != std::string::npos) {
                return int(i);
            }
        }
        return -1;
    };

    auto restStats = inspect(rig.mesh);
    double charH = std::max(0.1, restStats.maximum.y - restStats.minimum.y);
    double minRefEdge = 0.025 * charH;
    double minRefArea = 1e-4 * charH * charH;

    std::vector<double> restTriArea(nf, 0.0);
    std::vector<std::tuple<uint32_t, uint32_t, double>> restEdges;
    for (size_t f = 0; f < nf; f++) {
        uint32_t i0 = rig.mesh.triangles[f * 3];
        uint32_t i1 = rig.mesh.triangles[f * 3 + 1];
        uint32_t i2 = rig.mesh.triangles[f * 3 + 2];
        auto edgeLen = [&](uint32_t a, uint32_t b) {
            Vec3 pa = rig.mesh.positions[a], pb = rig.mesh.positions[b];
            return std::sqrt((pa.x - pb.x) * (pa.x - pb.x) + (pa.y - pb.y) * (pa.y - pb.y) +
                             (pa.z - pb.z) * (pa.z - pb.z));
        };
        if (f % std::max<size_t>(1, nf / 1500) == 0) {
            restEdges.emplace_back(i0, i1, edgeLen(i0, i1));
            restEdges.emplace_back(i1, i2, edgeLen(i1, i2));
        }
        Vec3 a = rig.mesh.positions[i0], b = rig.mesh.positions[i1], c = rig.mesh.positions[i2];
        Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z};
        Vec3 cr{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x};
        restTriArea[f] = 0.5 * std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
    }

    std::vector<Quat> baseRots(rig.joints.size());
    for (size_t i = 0; i < rig.joints.size(); i++) {
        baseRots[i] = rig.joints[i].localRotation;
    }

    int jSpine = findJoint("spine");
    int jLArm = findJoint("leftarm"), jRArm = findJoint("rightarm");
    int jLFore = findJoint("leftforearm"), jRFore = findJoint("rightforearm");
    int jLUpLeg = findJoint("leftupleg"), jRUpLeg = findJoint("rightupleg");
    int jLLeg = findJoint("leftleg"), jRLeg = findJoint("rightleg");
    int jFL = findJoint("frontleftleg"), jFR = findJoint("frontrightleg");
    int jBL = findJoint("backleftleg"), jBR = findJoint("backrightleg");
    int jWingL = findJoint("leftwingshoulder"), jWingR = findJoint("rightwingshoulder");
    int jSpiderL = findJoint("legl1_coxa"), jSpiderR = findJoint("legr1_coxa");

    std::vector<std::vector<Quat>> poses(5, baseRots);
    auto setRot = [&](int poseIdx, int jIdx, Vec3 ax, double deg) {
        if (jIdx >= 0 && size_t(jIdx) < rig.joints.size()) {
            Mat4 bind = matTRS({}, baseRots[size_t(jIdx)]);
            Mat4 delta = matTRS({}, quatAxisAngle(ax, deg));
            poses[size_t(poseIdx)][size_t(jIdx)] =
                rotationFromRigMatrix(matMul(bind, delta).data());
        }
    };
    // Pose 1: squat / quadruped stride
    setRot(1, jLUpLeg, {1, 0, 0}, -65.0);
    setRot(1, jRUpLeg, {1, 0, 0}, -65.0);
    setRot(1, jLLeg, {1, 0, 0}, 75.0);
    setRot(1, jRLeg, {1, 0, 0}, 75.0);
    setRot(1, jFL, {1, 0, 0}, -35.0);
    setRot(1, jBR, {1, 0, 0}, -35.0);
    setRot(1, jFR, {1, 0, 0}, 30.0);
    setRot(1, jBL, {1, 0, 0}, 30.0);
    // Pose 2: arms / wings / arachnid legs raised
    setRot(2, jLArm, {0, 0, 1}, -55.0);
    setRot(2, jRArm, {0, 0, 1}, 55.0);
    setRot(2, jWingL, {0, 0, 1}, 42.0);
    setRot(2, jWingR, {0, 0, 1}, -42.0);
    setRot(2, jSpiderL, {0, 1, 0}, 30.0);
    setRot(2, jSpiderR, {0, 1, 0}, -30.0);
    // Pose 3: elbow + knee bend
    setRot(3, jLFore, {0, 1, 0}, 75.0);
    setRot(3, jRFore, {0, 1, 0}, -75.0);
    setRot(3, jLLeg, {1, 0, 0}, 70.0);
    setRot(3, jRLeg, {1, 0, 0}, 70.0);
    // Pose 4: spine twist
    setRot(4, jSpine, {0, 1, 0}, 32.0);

    Vec3 rootPos = rig.joints.at(rigMotionRoot(rig)).localTranslation;
    for (int p = 0; p < 5; p++) {
        Asset posed = evaluateRigPose(rig, poses[size_t(p)], rootPos);
        for (const auto& pt : posed.mesh.positions) {
            if (!std::isfinite(pt.x + pt.y + pt.z)) {
                rep.nonFiniteVertices++;
            }
        }
        for (const auto& [u, v, rlen] : restEdges) {
            if (rlen < minRefEdge) {
                continue;
            }
            Vec3 pa = posed.mesh.positions[u], pb = posed.mesh.positions[v];
            double plen = std::sqrt((pa.x - pb.x) * (pa.x - pb.x) + (pa.y - pb.y) * (pa.y - pb.y) +
                                    (pa.z - pb.z) * (pa.z - pb.z));
            double ratio = plen / rlen;
            rep.maxEdgeStretchRatio = std::max(rep.maxEdgeStretchRatio, ratio);
            if (ratio > 3.6 && (plen - rlen) > 0.16 * charH) {
                rep.extremeStretchEdges++;
            }
        }
        for (size_t f = 0; f < nf; f += std::max<size_t>(1, nf / 1000)) {
            if (restTriArea[f] < minRefArea) {
                continue;
            }
            Vec3 a = posed.mesh.positions[rig.mesh.triangles[f * 3]];
            Vec3 b = posed.mesh.positions[rig.mesh.triangles[f * 3 + 1]];
            Vec3 c = posed.mesh.positions[rig.mesh.triangles[f * 3 + 2]];
            Vec3 ab{b.x - a.x, b.y - a.y, b.z - a.z}, ac{c.x - a.x, c.y - a.y, c.z - a.z};
            Vec3 cr{ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z,
                    ab.x * ac.y - ab.y * ac.x};
            double area = 0.5 * std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
            if (area < restTriArea[f] * 0.01) {
                rep.collapsedTriangles++;
            }
        }
    }

    rep.violationCount = rep.unweightedVertices + rep.nonFiniteVertices + rep.extremeStretchEdges +
                         rep.collapsedTriangles;
    rep.valid = rep.violationCount == 0;
    if (!rep.valid) {
        rep.hint = "calisthenics detected cross-limb weight stretch or collapsed joint faces; "
                   "ensure source character is modeled in a clean A-pose or T-pose with separated "
                   "legs and arms";
    }
    return rep;
}

void bindGeodesicVoxelWeights(RiggedModel& model,
                              const std::vector<std::pair<Vec3, Vec3>>& boneSegs) {
    auto stats = inspect(model.mesh);
    double spanX = stats.maximum.x - stats.minimum.x;
    double spanY = stats.maximum.y - stats.minimum.y;
    double spanZ = stats.maximum.z - stats.minimum.z;
    double H = std::max({0.05, spanX, spanY, spanZ});

    const int gx = 52, gy = 56, gz = 52;
    Vec3 padMin{stats.minimum.x - 0.03 * H, stats.minimum.y - 0.02 * H, stats.minimum.z - 0.03 * H};
    Vec3 padMax{stats.maximum.x + 0.03 * H, stats.maximum.y + 0.02 * H, stats.maximum.z + 0.03 * H};
    Vec3 cell{std::max(1e-4, (padMax.x - padMin.x) / gx),
              std::max(1e-4, (padMax.y - padMin.y) / gy),
              std::max(1e-4, (padMax.z - padMin.z) / gz)};
    auto voxIndex = [&](int x, int y, int z) -> size_t { return size_t((y * gz + z) * gx + x); };
    auto toGrid = [&](Vec3 p) -> std::array<int, 3> {
        return {std::clamp(int((p.x - padMin.x) / cell.x), 0, gx - 1),
                std::clamp(int((p.y - padMin.y) / cell.y), 0, gy - 1),
                std::clamp(int((p.z - padMin.z) / cell.z), 0, gz - 1)};
    };
    auto voxelCenter = [&](int x, int y, int z) -> Vec3 {
        return {padMin.x + (x + 0.5) * cell.x, padMin.y + (y + 0.5) * cell.y,
                padMin.z + (z + 0.5) * cell.z};
    };

    std::vector<uint8_t> occupied(size_t(gx * gy * gz), 0);
    for (size_t f = 0; f < model.mesh.triangles.size(); f += 3) {
        Vec3 a = model.mesh.positions[model.mesh.triangles[f]];
        Vec3 b = model.mesh.positions[model.mesh.triangles[f + 1]];
        Vec3 c = model.mesh.positions[model.mesh.triangles[f + 2]];
        double edgeMax = std::max({std::sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y) +
                                             (b.z - a.z) * (b.z - a.z)),
                                   std::sqrt((c.x - b.x) * (c.x - b.x) + (c.y - b.y) * (c.y - b.y) +
                                             (c.z - b.z) * (c.z - b.z)),
                                   std::sqrt((a.x - c.x) * (a.x - c.x) + (a.y - c.y) * (a.y - c.y) +
                                             (a.z - c.z) * (a.z - c.z))});
        int steps = std::clamp(int(std::ceil(edgeMax / std::min({cell.x, cell.y, cell.z}))), 1, 24);
        for (int i = 0; i <= steps; i++) {
            for (int j = 0; i + j <= steps; j++) {
                double u = double(i) / steps, v = double(j) / steps, w = 1.0 - u - v;
                Vec3 pt{a.x * u + b.x * v + c.x * w, a.y * u + b.y * v + c.y * w,
                        a.z * u + b.z * v + c.z * w};
                auto g = toGrid(pt);
                occupied[voxIndex(g[0], g[1], g[2])] = 1;
            }
        }
    }
    // Flood-fill exterior air from grid boundary so only true solid interior + surface voxels are
    // occupied
    std::vector<uint8_t> exterior(size_t(gx * gy * gz), 0);
    std::queue<size_t> airQ;
    auto trySeedAir = [&](int x, int y, int z) {
        size_t idx = voxIndex(x, y, z);
        if (!occupied[idx] && !exterior[idx]) {
            exterior[idx] = 1;
            airQ.push(idx);
        }
    };
    for (int y = 0; y < gy; y++) {
        for (int z = 0; z < gz; z++) {
            trySeedAir(0, y, z);
            trySeedAir(gx - 1, y, z);
        }
        for (int x = 0; x < gx; x++) {
            trySeedAir(x, y, 0);
            trySeedAir(x, y, gz - 1);
        }
    }
    for (int z = 0; z < gz; z++) {
        for (int x = 0; x < gx; x++) {
            trySeedAir(x, 0, z);
            trySeedAir(x, gy - 1, z);
        }
    }
    const int d6[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    while (!airQ.empty()) {
        size_t cur = airQ.front();
        airQ.pop();
        int cx = int(cur % gx);
        int cz = int((cur / gx) % gz);
        int cy = int(cur / (gx * gz));
        for (const auto& d : d6) {
            int nx = cx + d[0], ny = cy + d[1], nz = cz + d[2];
            if (nx >= 0 && ny >= 0 && nz >= 0 && nx < gx && ny < gy && nz < gz) {
                size_t nIdx = voxIndex(nx, ny, nz);
                if (!occupied[nIdx] && !exterior[nIdx]) {
                    exterior[nIdx] = 1;
                    airQ.push(nIdx);
                }
            }
        }
    }
    for (size_t i = 0; i < occupied.size(); i++) {
        if (!exterior[i]) {
            occupied[i] = 1;
        }
    }

    size_t nj = model.joints.size();
    size_t totalVox = occupied.size();
    std::vector<std::vector<float>> boneVoxDist(nj, std::vector<float>(totalVox, 1e9f));
    for (size_t b = 0; b < nj; b++) {
        using Node = std::pair<float, size_t>;
        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
        auto [sa, sb] = boneSegs[b];
        for (int s = 0; s <= 16; s++) {
            double t = double(s) / 16.0;
            Vec3 pt{sa.x + (sb.x - sa.x) * t, sa.y + (sb.y - sa.y) * t, sa.z + (sb.z - sa.z) * t};
            auto g = toGrid(pt);
            for (int dy = -2; dy <= 2; dy++) {
                for (int dz = -2; dz <= 2; dz++) {
                    for (int dx = -2; dx <= 2; dx++) {
                        int nx = std::clamp(g[0] + dx, 0, gx - 1);
                        int ny = std::clamp(g[1] + dy, 0, gy - 1);
                        int nz = std::clamp(g[2] + dz, 0, gz - 1);
                        size_t idx = voxIndex(nx, ny, nz);
                        if (occupied[idx]) {
                            Vec3 vc = voxelCenter(nx, ny, nz);
                            float d = float(distPointToSegment(vc, sa, sb));
                            if (d < boneVoxDist[b][idx]) {
                                boneVoxDist[b][idx] = d;
                                pq.push({d, idx});
                            }
                        }
                    }
                }
            }
        }
        while (!pq.empty()) {
            auto [d, cur] = pq.top();
            pq.pop();
            if (d > boneVoxDist[b][cur] + 1e-6f) {
                continue;
            }
            int cx = int(cur % gx);
            int cz = int((cur / gx) % gz);
            int cy = int(cur / (gx * gz));
            for (int dy = -1; dy <= 1; dy++) {
                for (int dz = -1; dz <= 1; dz++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        if (dx == 0 && dy == 0 && dz == 0) {
                            continue;
                        }
                        int nx = cx + dx, ny = cy + dy, nz = cz + dz;
                        if (nx < 0 || ny < 0 || nz < 0 || nx >= gx || ny >= gy || nz >= gz) {
                            continue;
                        }
                        size_t nIdx = voxIndex(nx, ny, nz);
                        if (!occupied[nIdx]) {
                            continue;
                        }
                        float step = float(std::sqrt((dx * cell.x) * (dx * cell.x) +
                                                     (dy * cell.y) * (dy * cell.y) +
                                                     (dz * cell.z) * (dz * cell.z)));
                        float nd = d + step;
                        if (nd < boneVoxDist[b][nIdx]) {
                            boneVoxDist[b][nIdx] = nd;
                            pq.push({nd, nIdx});
                        }
                    }
                }
            }
        }
    }

    size_t nv = model.mesh.positions.size();
    std::vector<std::vector<double>> denseW(nv, std::vector<double>(nj, 0.0));
    for (size_t v = 0; v < nv; v++) {
        const Vec3 p = model.mesh.positions[v];
        auto g = toGrid(p);
        size_t vIdx = voxIndex(g[0], g[1], g[2]);
        bool anyGeodesic = false;
        for (size_t b = 0; b < nj; b++) {
            float gd = boneVoxDist[b][vIdx];
            if (gd < 1e8f) {
                anyGeodesic = true;
                double normD = double(gd) / H + 0.014;
                denseW[v][b] = 1.0 / (normD * normD * normD * normD);
            }
        }
        if (!anyGeodesic) {
            for (size_t b = 0; b < nj; b++) {
                double sd = distPointToSegment(p, boneSegs[b].first, boneSegs[b].second);
                double normD = sd / H + 0.02;
                denseW[v][b] = 1.0 / (normD * normD * normD * normD);
            }
        }
        double sum = 0.0;
        for (double w : denseW[v]) {
            sum += w;
        }
        if (sum > 0.0) {
            for (double& w : denseW[v]) {
                w /= sum;
            }
        }
    }

    std::vector<std::vector<uint32_t>> adj(nv);
    for (size_t f = 0; f < model.mesh.triangles.size(); f += 3) {
        uint32_t a = model.mesh.triangles[f];
        uint32_t b = model.mesh.triangles[f + 1];
        uint32_t c = model.mesh.triangles[f + 2];
        adj[a].push_back(b);
        adj[a].push_back(c);
        adj[b].push_back(a);
        adj[b].push_back(c);
        adj[c].push_back(a);
        adj[c].push_back(b);
    }
    for (int iter = 0; iter < 3; iter++) {
        auto nextW = denseW;
        for (size_t v = 0; v < nv; v++) {
            if (adj[v].empty()) {
                continue;
            }
            for (size_t b = 0; b < nj; b++) {
                double nbSum = 0.0;
                for (uint32_t nb : adj[v]) {
                    nbSum += denseW[nb][b];
                }
                nextW[v][b] = 0.55 * denseW[v][b] + 0.45 * (nbSum / double(adj[v].size()));
            }
        }
        denseW.swap(nextW);
    }

    model.skinJoints.assign(nv, {0, 0, 0, 0});
    model.skinWeights.assign(nv, {1.0f, 0.0f, 0.0f, 0.0f});
    for (size_t v = 0; v < nv; v++) {
        std::vector<std::pair<double, uint16_t>> ranked;
        ranked.reserve(nj);
        for (size_t b = 0; b < nj; b++) {
            ranked.push_back({denseW[v][b], uint16_t(b)});
        }
        std::partial_sort(ranked.begin(), ranked.begin() + std::min<size_t>(4, nj), ranked.end(),
                          [](const auto& x, const auto& y) { return x.first > y.first; });
        double topSum = 0.0;
        for (size_t k = 0; k < std::min<size_t>(4, nj); k++) {
            topSum += ranked[k].first;
        }
        if (topSum > 1e-12) {
            for (size_t k = 0; k < std::min<size_t>(4, nj); k++) {
                model.skinJoints[v][k] = ranked[k].second;
                model.skinWeights[v][k] = float(ranked[k].first / topSum);
            }
        }
    }
}

RiggedModel autoRigHumanoid(const Mesh& rawInput, double targetHeight) {
    auto stats = inspect(rawInput);
    if (rawInput.positions.empty() || rawInput.triangles.empty()) {
        throw std::invalid_argument("cannot auto-rig empty mesh");
    }
    Mesh mesh = rawInput;
    double rawH = stats.maximum.y - stats.minimum.y;
    if (rawH < 0.05) {
        throw std::invalid_argument("character mesh height is too small to rig");
    }
    double scale = targetHeight > 0.0 ? (targetHeight / rawH) : 1.0;
    double centerX = (stats.minimum.x + stats.maximum.x) * 0.5;
    double centerZ = (stats.minimum.z + stats.maximum.z) * 0.5;
    for (auto& p : mesh.positions) {
        p.x = (p.x - centerX) * scale;
        p.y = (p.y - stats.minimum.y) * scale;
        p.z = (p.z - centerZ) * scale;
    }
    stats = inspect(mesh);
    double H = stats.maximum.y - stats.minimum.y;
    double spanX = stats.maximum.x - stats.minimum.x;

    // Automatically refine overly coarse limb triangles (> 10% of character height) so CSG
    // mannequins have bendable joint rings without manual subdivision
    double maxAllowedEdge = 0.10 * H;
    for (int pass = 0; pass < 4 && mesh.triangles.size() / 3 < 60000; pass++) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> midCache;
        auto edgeLenSq = [&](uint32_t a, uint32_t b) {
            Vec3 pa = mesh.positions[a], pb = mesh.positions[b];
            return (pa.x - pb.x) * (pa.x - pb.x) + (pa.y - pb.y) * (pa.y - pb.y) +
                   (pa.z - pb.z) * (pa.z - pb.z);
        };
        auto getMid = [&](uint32_t a, uint32_t b) -> uint32_t {
            auto key = std::minmax(a, b);
            auto it = midCache.find(key);
            if (it != midCache.end()) {
                return it->second;
            }
            Vec3 pa = mesh.positions[a], pb = mesh.positions[b];
            uint32_t idx = uint32_t(mesh.positions.size());
            mesh.positions.push_back(
                {(pa.x + pb.x) * 0.5, (pa.y + pb.y) * 0.5, (pa.z + pb.z) * 0.5});
            midCache[key] = idx;
            return idx;
        };
        std::vector<uint32_t> nextTris;
        std::vector<std::string> nextMats;
        std::vector<uint8_t> nextCuts;
        std::vector<uint32_t> nextIds;
        bool anySplit = false;
        size_t curFaces = mesh.triangles.size() / 3;
        for (size_t f = 0; f < curFaces; f++) {
            uint32_t i0 = mesh.triangles[f * 3];
            uint32_t i1 = mesh.triangles[f * 3 + 1];
            uint32_t i2 = mesh.triangles[f * 3 + 2];
            double l01 = edgeLenSq(i0, i1), l12 = edgeLenSq(i1, i2), l20 = edgeLenSq(i2, i0);
            double longest = std::max({l01, l12, l20});
            std::string mat = f < mesh.faceMaterials.size() ? mesh.faceMaterials[f] : "unassigned";
            uint8_t cut = f < mesh.cutFaces.size() ? mesh.cutFaces[f] : 0;
            if (longest <= maxAllowedEdge * maxAllowedEdge) {
                nextTris.insert(nextTris.end(), {i0, i1, i2});
                nextMats.push_back(mat);
                nextCuts.push_back(cut);
                nextIds.push_back(uint32_t(nextIds.size()));
                continue;
            }
            anySplit = true;
            // Bisect longest edge (conforming if neighbors also bisect or 1-to-2 longest-edge
            // split)
            uint32_t a = i0, b = i1, c = i2;
            if (l12 >= l01 && l12 >= l20) {
                a = i1;
                b = i2;
                c = i0;
            } else if (l20 >= l01 && l20 >= l12) {
                a = i2;
                b = i0;
                c = i1;
            }
            uint32_t m = getMid(a, b);
            nextTris.insert(nextTris.end(), {a, m, c, m, b, c});
            nextMats.insert(nextMats.end(), {mat, mat});
            nextCuts.insert(nextCuts.end(), {cut, cut});
            nextIds.push_back(uint32_t(nextIds.size()));
            nextIds.push_back(uint32_t(nextIds.size()));
        }
        mesh.triangles.swap(nextTris);
        mesh.faceMaterials.swap(nextMats);
        mesh.cutFaces.swap(nextCuts);
        mesh.faceIDs.swap(nextIds);
        if (!anySplit) {
            break;
        }
    }

    // Gate check: verify character has an upper-body arm span suitable for biped rigging
    double upperMinX = INFINITY, upperMaxX = -INFINITY;
    for (const auto& p : mesh.positions) {
        if (p.y >= 0.48 * H && p.y <= 0.86 * H) {
            upperMinX = std::min(upperMinX, p.x);
            upperMaxX = std::max(upperMaxX, p.x);
        }
    }
    double armSpanRatio = (upperMaxX - upperMinX) / H;
    if (!std::isfinite(armSpanRatio) || armSpanRatio < 0.36) {
        throw std::invalid_argument(
            "auto_rig failed: upper-body width-to-height ratio (" + std::to_string(armSpanRatio) +
            ") is too narrow; source mesh lacks extended A-pose or T-pose arms");
    }

    // 1. Measure anatomical landmarks from mesh point bands
    auto bandCentroid = [&](double yLo, double yHi, double xLo, double xHi, Vec3 fallback) -> Vec3 {
        Vec3 sum{};
        size_t cnt = 0;
        for (const auto& p : mesh.positions) {
            if (p.y >= yLo && p.y <= yHi && p.x >= xLo && p.x <= xHi) {
                sum.x += p.x;
                sum.y += p.y;
                sum.z += p.z;
                cnt++;
            }
        }
        return cnt > 0 ? Vec3{sum.x / double(cnt), sum.y / double(cnt), sum.z / double(cnt)}
                       : fallback;
    };

    double torsoHalfW = std::min(0.14 * H, spanX * 0.22);
    double legOffsetX = std::clamp(0.095 * H, 0.04 * H, torsoHalfW * 0.85);
    Vec3 legL_knee =
        bandCentroid(0.24 * H, 0.32 * H, 0.005 * H, 0.35 * H, {legOffsetX, 0.28 * H, 0.0});
    Vec3 legR_knee =
        bandCentroid(0.24 * H, 0.32 * H, -0.35 * H, -0.005 * H, {-legOffsetX, 0.28 * H, 0.0});
    Vec3 legL_ankle =
        bandCentroid(0.04 * H, 0.11 * H, 0.005 * H, 0.35 * H, {legL_knee.x, 0.07 * H, 0.0});
    Vec3 legR_ankle =
        bandCentroid(0.04 * H, 0.11 * H, -0.35 * H, -0.005 * H, {legR_knee.x, 0.07 * H, 0.0});

    // Left (+X) and Right (-X) arm tip & elbow detection
    Vec3 leftTip{torsoHalfW, 0.78 * H, 0.0}, rightTip{-torsoHalfW, 0.78 * H, 0.0};
    for (const auto& p : mesh.positions) {
        if (p.y >= 0.42 * H && p.y <= 0.90 * H) {
            if (p.x > leftTip.x) {
                leftTip = p;
            }
            if (p.x < rightTip.x) {
                rightTip = p;
            }
        }
    }
    double shoulderY = 0.80 * H;
    double shoulderX = std::max(0.10 * H, torsoHalfW);
    Vec3 lShoulder{0.05 * H, shoulderY, 0.0};
    Vec3 lArm{shoulderX, shoulderY, 0.0};
    Vec3 lHand{shoulderX + (leftTip.x - shoulderX) * 0.84,
               shoulderY + (leftTip.y - shoulderY) * 0.84, leftTip.z * 0.84};
    Vec3 lForeArm = bandCentroid(
        std::min(lArm.y, lHand.y) - 0.06 * H, std::max(lArm.y, lHand.y) + 0.06 * H,
        (lArm.x + lHand.x) * 0.5 - 0.05 * H, (lArm.x + lHand.x) * 0.5 + 0.05 * H,
        {(lArm.x + lHand.x) * 0.5, (lArm.y + lHand.y) * 0.5, (lArm.z + lHand.z) * 0.5});

    Vec3 rShoulder{-0.05 * H, shoulderY, 0.0};
    Vec3 rArm{-shoulderX, shoulderY, 0.0};
    Vec3 rHand{-shoulderX + (rightTip.x + shoulderX) * 0.84,
               shoulderY + (rightTip.y - shoulderY) * 0.84, rightTip.z * 0.84};
    Vec3 rForeArm = bandCentroid(
        std::min(rArm.y, rHand.y) - 0.06 * H, std::max(rArm.y, rHand.y) + 0.06 * H,
        (rArm.x + rHand.x) * 0.5 - 0.05 * H, (rArm.x + rHand.x) * 0.5 + 0.05 * H,
        {(rArm.x + rHand.x) * 0.5, (rArm.y + rHand.y) * 0.5, (rArm.z + rHand.z) * 0.5});

    struct Spec {
        const char* name;
        int parent;
        Vec3 worldPos;
    };
    const std::vector<Spec> jointSpecs = {
        {"Hips", -1, {0.0, 0.53 * H, 0.0}},
        {"Spine", 0, {0.0, 0.62 * H, 0.0}},
        {"Spine1", 1, {0.0, 0.73 * H, 0.0}},
        {"Neck", 2, {0.0, 0.84 * H, 0.0}},
        {"Head", 3, {0.0, 0.91 * H, 0.0}},
        {"LeftShoulder", 2, lShoulder},
        {"LeftArm", 5, lArm},
        {"LeftForeArm", 6, lForeArm},
        {"LeftHand", 7, lHand},
        {"RightShoulder", 2, rShoulder},
        {"RightArm", 9, rArm},
        {"RightForeArm", 10, rForeArm},
        {"RightHand", 11, rHand},
        {"LeftUpLeg", 0, {legL_knee.x, 0.51 * H, 0.0}},
        {"LeftLeg", 13, legL_knee},
        {"LeftFoot", 14, legL_ankle},
        {"LeftToeBase", 15, {legL_ankle.x, 0.02 * H, legL_ankle.z - 0.06 * H}},
        {"RightUpLeg", 0, {legR_knee.x, 0.51 * H, 0.0}},
        {"RightLeg", 17, legR_knee},
        {"RightFoot", 18, legR_ankle},
        {"RightToeBase", 19, {legR_ankle.x, 0.02 * H, legR_ankle.z - 0.06 * H}},
    };

    RiggedModel model;
    model.mesh = std::move(mesh);
    model.joints.resize(jointSpecs.size());
    for (size_t i = 0; i < jointSpecs.size(); i++) {
        auto& j = model.joints[i];
        j.name = jointSpecs[i].name;
        j.parent = jointSpecs[i].parent;
        j.restWorldPos = jointSpecs[i].worldPos;
        if (j.parent < 0) {
            j.localTranslation = j.restWorldPos;
        } else {
            const auto& par = model.joints[size_t(j.parent)].restWorldPos;
            j.localTranslation = {j.restWorldPos.x - par.x, j.restWorldPos.y - par.y,
                                  j.restWorldPos.z - par.z};
        }
        j.inverseBindMatrix = matIdentity();
        j.inverseBindMatrix[12] = float(-j.restWorldPos.x);
        j.inverseBindMatrix[13] = float(-j.restWorldPos.y);
        j.inverseBindMatrix[14] = float(-j.restWorldPos.z);
    }

    // Build bone segments (from joint i to primary child, or short terminal tip)
    size_t nj = model.joints.size();
    std::vector<std::pair<Vec3, Vec3>> boneSegs(nj);
    for (size_t i = 0; i < nj; i++) {
        Vec3 a = model.joints[i].restWorldPos;
        Vec3 b = a;
        for (size_t c = 0; c < nj; c++) {
            if (model.joints[c].parent == int(i)) {
                b = model.joints[c].restWorldPos;
                break;
            }
        }
        if (std::abs(a.x - b.x) + std::abs(a.y - b.y) + std::abs(a.z - b.z) < 1e-4) {
            if (model.joints[i].name == "Head") {
                b = {a.x, stats.maximum.y, a.z};
            } else if (model.joints[i].name == "LeftHand") {
                b = leftTip;
            } else if (model.joints[i].name == "RightHand") {
                b = rightTip;
            }
        }
        boneSegs[i] = {a, b};
    }

    bindGeodesicVoxelWeights(model, boneSegs);
    model.integrity = checkRigCalisthenics(model);
    return model;
}

RiggedModel loadRiggedGLB(const std::string& glbPath, double targetHeight,
                          const std::string& forwardAxis) {
    cgltf_options opts{};
    cgltf_data* raw = nullptr;
    if (cgltf_parse_file(&opts, glbPath.c_str(), &raw) != cgltf_result_success) {
        throw std::runtime_error("cannot parse GLB for rig extraction: " + glbPath);
    }
    std::unique_ptr<cgltf_data, decltype(&cgltf_free)> data(raw, cgltf_free);
    if (cgltf_load_buffers(&opts, raw, glbPath.c_str()) != cgltf_result_success ||
        cgltf_validate(raw) != cgltf_result_success) {
        throw std::runtime_error("GLB validation failed in rig loader: " + glbPath);
    }
    if (raw->skins_count == 0) {
        throw std::invalid_argument(
            "GLB has no skin; wrap static mesh in auto_rig(...) before retargeting: " + glbPath);
    }

    const auto nodes = detail::activeSceneNodes(*raw);
    const cgltf_skin& skin = detail::primarySceneSkin(nodes);
    std::map<const cgltf_node*, int> jointMap;
    for (size_t j = 0; j < skin.joints_count; j++) {
        jointMap[skin.joints[j]] = int(j);
    }

    RiggedModel out;
    out.joints.resize(skin.joints_count);
    for (size_t j = 0; j < skin.joints_count; j++) {
        const cgltf_node* nd = skin.joints[j];
        auto& rj = out.joints[j];
        rj.name = nd->name ? nd->name : ("joint_" + std::to_string(j));
        float world[16];
        cgltf_node_transform_world(nd, world);
        rj.restWorldPos = {world[12], world[13], world[14]};

        // Fold static helper/armature nodes into the relative transform up to the
        // nearest skin joint, keeping the skin's original palette indices intact.
        Mat4 local;
        cgltf_node_transform_local(nd, local.data());
        const cgltf_node* parent = nd->parent;
        while (parent && !jointMap.contains(parent)) {
            Mat4 helper;
            cgltf_node_transform_local(parent, helper.data());
            local = matMul(helper, local);
            parent = parent->parent;
        }
        rj.parent = parent ? jointMap.at(parent) : -1;
        rj.localTranslation = {local[12], local[13], local[14]};
        if (parent == nd->parent && !nd->has_matrix) {
            if (nd->has_rotation) {
                std::copy_n(nd->rotation, 4, rj.localRotation.begin());
            }
            if (nd->has_scale) {
                std::copy_n(nd->scale, 3, rj.localScale.begin());
            }
        } else {
            rj.localRotation = rotationFromRigMatrix(local.data());
            Mat4 axes = matTRS({}, rj.localRotation);
            for (size_t c = 0; c < 3; ++c) {
                size_t i = 4 * c;
                rj.localScale[c] =
                    axes[i] * local[i] + axes[i + 1] * local[i + 1] + axes[i + 2] * local[i + 2];
            }
            Mat4 rebuilt = matTRS(rj.localTranslation, rj.localRotation, rj.localScale);
            for (size_t i = 0; i < 16; ++i) {
                if (std::abs(rebuilt[i] - local[i]) > 1e-4f * std::max(1.f, std::abs(local[i]))) {
                    throw std::invalid_argument(
                        "cannot fold sheared armature transform for joint: " + rj.name);
                }
            }
        }
        if (skin.inverse_bind_matrices) {
            cgltf_accessor_read_float(skin.inverse_bind_matrices, j, rj.inverseBindMatrix.data(),
                                      16);
        }
    }

    for (const auto* entry : nodes) {
        const auto& node = *entry;
        if (!node.mesh || node.skin != &skin) {
            continue;
        }
        for (size_t p = 0; p < node.mesh->primitives_count; p++) {
            const auto& prim = node.mesh->primitives[p];
            if (prim.type != cgltf_primitive_type_triangles) {
                continue;
            }
            const cgltf_accessor *posAcc = nullptr, *jAcc = nullptr, *wAcc = nullptr;
            for (size_t a = 0; a < prim.attributes_count; a++) {
                const auto& attr = prim.attributes[a];
                if (attr.type == cgltf_attribute_type_position) {
                    posAcc = attr.data;
                } else if (attr.type == cgltf_attribute_type_joints && attr.index == 0) {
                    jAcc = attr.data;
                } else if (attr.type == cgltf_attribute_type_weights && attr.index == 0) {
                    wAcc = attr.data;
                }
            }
            if (!posAcc || !jAcc || !wAcc) {
                continue;
            }
            uint32_t baseV = uint32_t(out.mesh.positions.size());
            for (size_t i = 0; i < posAcc->count; i++) {
                float vp[3]{}, vw[4]{};
                cgltf_uint vj[4]{};
                cgltf_accessor_read_float(posAcc, i, vp, 3);
                cgltf_accessor_read_uint(jAcc, i, vj, 4);
                cgltf_accessor_read_float(wAcc, i, vw, 4);
                out.mesh.positions.push_back({vp[0], vp[1], vp[2]});
                out.skinJoints.push_back(
                    {uint16_t(vj[0]), uint16_t(vj[1]), uint16_t(vj[2]), uint16_t(vj[3])});
                out.skinWeights.push_back({vw[0], vw[1], vw[2], vw[3]});
            }
            size_t icount = prim.indices ? prim.indices->count : posAcc->count;
            for (size_t i = 0; i < icount; i++) {
                size_t idx = prim.indices ? cgltf_accessor_read_index(prim.indices, i) : i;
                out.mesh.triangles.push_back(baseV + uint32_t(idx));
            }
            std::string matName =
                (prim.material && prim.material->name) ? prim.material->name : "unassigned";
            for (size_t f = 0; f < icount / 3; f++) {
                out.mesh.faceMaterials.push_back(matName);
                out.mesh.faceIDs.push_back(uint32_t(out.mesh.faceIDs.size()));
                out.mesh.cutFaces.push_back(0);
            }
            if (prim.targets_count > 0) {
                if (out.morphTargets.size() < prim.targets_count) {
                    out.morphTargets.resize(prim.targets_count);
                }
                for (size_t ti = 0; ti < prim.targets_count; ++ti) {
                    auto& mt = out.morphTargets[ti];
                    if (mt.name.empty()) {
                        if (ti < node.mesh->target_names_count && node.mesh->target_names[ti]) {
                            mt.name = node.mesh->target_names[ti];
                        } else {
                            mt.name = "target_" + std::to_string(ti);
                        }
                    }
                    if (ti < node.mesh->weights_count) {
                        mt.defaultWeight = float(node.mesh->weights[ti]);
                    }
                    const cgltf_accessor* dPosAcc = nullptr;
                    const cgltf_accessor* dNormAcc = nullptr;
                    for (size_t a = 0; a < prim.targets[ti].attributes_count; ++a) {
                        const auto& attr = prim.targets[ti].attributes[a];
                        if (attr.type == cgltf_attribute_type_position) dPosAcc = attr.data;
                        else if (attr.type == cgltf_attribute_type_normal) dNormAcc = attr.data;
                    }
                    if (dPosAcc && dPosAcc->count == posAcc->count) {
                        for (size_t vi = 0; vi < dPosAcc->count; ++vi) {
                            float dp[3]{};
                            cgltf_accessor_read_float(dPosAcc, vi, dp, 3);
                            if (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2] > 1e-12f) {
                                mt.sparseIndices.push_back(baseV + uint32_t(vi));
                                mt.positionDeltas.push_back({dp[0], dp[1], dp[2]});
                                if (dNormAcc && dNormAcc->count == posAcc->count) {
                                    float dn[3]{};
                                    cgltf_accessor_read_float(dNormAcc, vi, dn, 3);
                                    mt.normalDeltas.push_back({dn[0], dn[1], dn[2]});
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (!out.morphTargets.empty()) {
        out.morphIntegrity = checkMorphIntegrity(out.mesh, out.morphTargets);
    }
    (void)targetHeight;
    (void)forwardAxis;
    out.integrity = checkRigCalisthenics(out);
    out.sourceGLB = glbPath;
    // Preserve any Phase 3 `asset.extras.forge_constraints` stored in the GLB JSON chunk
    try {
        std::ifstream glbIn(glbPath, std::ios::binary);
        if (glbIn) {
            uint32_t hdr[5]{};
            glbIn.read(reinterpret_cast<char*>(hdr), 20);
            if (glbIn && hdr[0] == 0x46546c67u && hdr[4] == 0x4e4f534au && hdr[3] > 0 && hdr[3] < 64 * 1024 * 1024) {
                std::string jStr(hdr[3], '\0');
                glbIn.read(jStr.data(), std::streamsize(hdr[3]));
                const J gltfJ = J::parse(jStr, nullptr, false);
                if (gltfJ.is_object() && gltfJ.contains("asset") && gltfJ["asset"].contains("extras") &&
                    gltfJ["asset"]["extras"].contains("forge_constraints") &&
                    gltfJ["asset"]["extras"]["forge_constraints"].is_array()) {
                    out.constraintsJSON = gltfJ["asset"]["extras"]["forge_constraints"].dump();
                }
            }
        }
    } catch (const std::exception&) {
    }
    // Carry the character's texture as vertex colours so previews show it.
    try {
        const SourceTexturedMesh surface = extractGLBTexturedSurface(glbPath);
        if (surface.uvs.size() == out.mesh.positions.size())
            out.mesh.vertexColors = sampleBaseColorAtVertices(surface);
    } catch (const std::exception&) {
        // A model without a readable texture is previewed with its material colours.
    }
    return out;
}

void writeSkinnedGLB(const RiggedModel& rig, const std::string& path,
                     const std::vector<RigAnimationClip>& clips, bool replace) {
    if (rig.mesh.positions.empty() || rig.joints.empty()) {
        throw std::invalid_argument("cannot write empty rigged GLB");
    }
    fs::path dest(path);
    if (!replace && fs::exists(dest)) {
        throw std::invalid_argument("skinned GLB destination already exists");
    }
    if (dest.has_parent_path()) {
        fs::create_directories(dest.parent_path());
    }

    std::vector<uint8_t> bin;
    auto pad4 = [&]() {
        while (bin.size() % 4) {
            bin.push_back(0);
        }
    };
    auto appendRaw = [&](const void* ptr, size_t len) -> std::pair<size_t, size_t> {
        pad4();
        size_t off = bin.size();
        const auto* b = static_cast<const uint8_t*>(ptr);
        bin.insert(bin.end(), b, b + len);
        return {off, len};
    };

    J bufferViews = J::array();
    J accessors = J::array();
    size_t nv = rig.mesh.positions.size();
    std::vector<float> posBuf(nv * 3);
    std::array<float, 3> lo{INFINITY, INFINITY, INFINITY};
    std::array<float, 3> hi{-INFINITY, -INFINITY, -INFINITY};
    for (size_t i = 0; i < nv; i++) {
        float x = float(rig.mesh.positions[i].x);
        float y = float(rig.mesh.positions[i].y);
        float z = float(rig.mesh.positions[i].z);
        posBuf[i * 3] = x;
        posBuf[i * 3 + 1] = y;
        posBuf[i * 3 + 2] = z;
        lo = {std::min(lo[0], x), std::min(lo[1], y), std::min(lo[2], z)};
        hi = {std::max(hi[0], x), std::max(hi[1], y), std::max(hi[2], z)};
    }

    auto addAccessor = [&](const void* data, size_t byteLen, int compType, size_t count,
                           const std::string& type, int target = 0) -> size_t {
        auto [off, len] = appendRaw(data, byteLen);
        size_t bvIdx = bufferViews.size();
        J bv = {{"buffer", 0}, {"byteOffset", off}, {"byteLength", len}};
        if (target != 0) {
            bv["target"] = target;
        }
        bufferViews.push_back(bv);
        size_t accIdx = accessors.size();
        accessors.push_back(
            {{"bufferView", bvIdx}, {"componentType", compType}, {"count", count}, {"type", type}});
        return accIdx;
    };

    size_t posAcc =
        addAccessor(posBuf.data(), posBuf.size() * sizeof(float), 5126, nv, "VEC3", 34962);
    accessors[posAcc]["min"] = {lo[0], lo[1], lo[2]};
    accessors[posAcc]["max"] = {hi[0], hi[1], hi[2]};
    size_t jntAcc = addAccessor(rig.skinJoints.data(), rig.skinJoints.size() * sizeof(uint16_t) * 4,
                                5123, nv, "VEC4", 34962);
    size_t wgtAcc = addAccessor(rig.skinWeights.data(), rig.skinWeights.size() * sizeof(float) * 4,
                                5126, nv, "VEC4", 34962);
    size_t idxAcc =
        addAccessor(rig.mesh.triangles.data(), rig.mesh.triangles.size() * sizeof(uint32_t), 5125,
                    rig.mesh.triangles.size(), "SCALAR", 34963);

    size_t nj = rig.joints.size();
    std::vector<float> ibmBuf(nj * 16);
    for (size_t j = 0; j < nj; j++) {
        std::copy_n(rig.joints[j].inverseBindMatrix.begin(), 16, ibmBuf.data() + j * 16);
    }
    size_t ibmAcc = addAccessor(ibmBuf.data(), ibmBuf.size() * sizeof(float), 5126, nj, "MAT4");

    // Nodes: 0 = Armature root wrapper, 1..nj = joints, nj+1 = skinned mesh node
    J nodes = J::array();
    std::vector<std::vector<size_t>> children(nj);
    std::vector<size_t> rootJointNodes;
    for (size_t j = 0; j < nj; j++) {
        if (rig.joints[j].parent < 0) {
            rootJointNodes.push_back(1 + j);
        } else {
            children[size_t(rig.joints[j].parent)].push_back(1 + j);
        }
    }
    std::vector<size_t> sceneTopChildren = rootJointNodes;
    sceneTopChildren.push_back(1 + nj);
    nodes.push_back({{"name", "ForgeRigRoot"}, {"children", sceneTopChildren}});

    J skinJointIndices = J::array();
    for (size_t j = 0; j < nj; j++) {
        const auto& rj = rig.joints[j];
        J jn = {
            {"name", rj.name},
            {"translation", {rj.localTranslation.x, rj.localTranslation.y, rj.localTranslation.z}},
            {"rotation",
             {rj.localRotation[0], rj.localRotation[1], rj.localRotation[2], rj.localRotation[3]}},
            {"scale", {rj.localScale[0], rj.localScale[1], rj.localScale[2]}}};
        if (!children[j].empty()) {
            jn["children"] = children[j];
        }
        nodes.push_back(jn);
        skinJointIndices.push_back(1 + j);
    }
    nodes.push_back({{"name", dest.stem().string() + "_mesh"}, {"mesh", 0}, {"skin", 0}});

    std::string matName =
        rig.mesh.faceMaterials.empty() ? "character_surface" : rig.mesh.faceMaterials.front();
    MaterialSpec ms = lookupMaterial(matName);
    J materials =
        J::array({J{{"name", matName},
                    {"pbrMetallicRoughness",
                     {{"baseColorFactor", {ms.albedo[0], ms.albedo[1], ms.albedo[2], 1.0f}},
                      {"metallicFactor", ms.metallic},
                      {"roughnessFactor", ms.roughness}}}}});

    J animations = J::array();
    for (const auto& clip : clips) {
        if (clip.frames.empty()) {
            continue;
        }
        size_t kfCount = clip.frames.size();
        std::vector<float> times(kfCount);
        std::vector<float> rootTrans(kfCount * 3);
        for (size_t k = 0; k < kfCount; k++) {
            times[k] = float(clip.frames[k].timeSeconds);
            rootTrans[k * 3] = float(clip.frames[k].rootTranslation.x);
            rootTrans[k * 3 + 1] = float(clip.frames[k].rootTranslation.y);
            rootTrans[k * 3 + 2] = float(clip.frames[k].rootTranslation.z);
        }
        size_t timeAcc =
            addAccessor(times.data(), times.size() * sizeof(float), 5126, kfCount, "SCALAR");
        accessors[timeAcc]["min"] = {times.front()};
        accessors[timeAcc]["max"] = {times.back()};

        J samplers = J::array();
        J channels = J::array();

        // Root joint translation channel
        size_t rootJointIdx = 0;
        for (size_t j = 0; j < nj; j++) {
            if (rig.joints[j].parent < 0) {
                rootJointIdx = j;
                break;
            }
        }
        size_t transAcc =
            addAccessor(rootTrans.data(), rootTrans.size() * sizeof(float), 5126, kfCount, "VEC3");
        size_t transSamp = samplers.size();
        samplers.push_back({{"input", timeAcc}, {"output", transAcc}, {"interpolation", "LINEAR"}});
        channels.push_back({{"sampler", transSamp},
                            {"target", {{"node", 1 + rootJointIdx}, {"path", "translation"}}}});

        // Rotation channels per joint
        for (size_t j = 0; j < nj; j++) {
            std::vector<float> qbuf(kfCount * 4);
            for (size_t k = 0; k < kfCount; k++) {
                Quat q = j < clip.frames[k].localRotations.size() ? clip.frames[k].localRotations[j]
                                                                  : rig.joints[j].localRotation;
                std::copy_n(q.begin(), 4, qbuf.data() + k * 4);
            }
            size_t rotAcc =
                addAccessor(qbuf.data(), qbuf.size() * sizeof(float), 5126, kfCount, "VEC4");
            size_t rotSamp = samplers.size();
            samplers.push_back(
                {{"input", timeAcc}, {"output", rotAcc}, {"interpolation", "LINEAR"}});
            channels.push_back(
                {{"sampler", rotSamp}, {"target", {{"node", 1 + j}, {"path", "rotation"}}}});
        }
        animations.push_back({{"name", clip.name}, {"samplers", samplers}, {"channels", channels}});
    }

    // Sparse glTF 2.0 morph target accessors (zero overhead for non-moving vertices)
    J primTargets = J::array();
    J morphWeights = J::array();
    J morphNames = J::array();
    for (const auto& mt : rig.morphTargets) {
        if (mt.sparseIndices.empty() || mt.sparseIndices.size() != mt.positionDeltas.size()) {
            continue;
        }
        size_t sc = mt.sparseIndices.size();
        std::vector<float> deltaBuf(sc * 3);
        std::array<float, 3> mLo{0.0f, 0.0f, 0.0f}, mHi{0.0f, 0.0f, 0.0f};
        for (size_t k = 0; k < sc; k++) {
            float dx = float(mt.positionDeltas[k].x);
            float dy = float(mt.positionDeltas[k].y);
            float dz = float(mt.positionDeltas[k].z);
            deltaBuf[k * 3] = dx;
            deltaBuf[k * 3 + 1] = dy;
            deltaBuf[k * 3 + 2] = dz;
            mLo = {std::min(mLo[0], dx), std::min(mLo[1], dy), std::min(mLo[2], dz)};
            mHi = {std::max(mHi[0], dx), std::max(mHi[1], dy), std::max(mHi[2], dz)};
        }
        if (sc == nv) {
            mLo = {INFINITY, INFINITY, INFINITY};
            mHi = {-INFINITY, -INFINITY, -INFINITY};
            for (size_t k = 0; k < sc; k++) {
                for (int c = 0; c < 3; c++) {
                    mLo[c] = std::min(mLo[c], deltaBuf[k * 3 + size_t(c)]);
                    mHi[c] = std::max(mHi[c], deltaBuf[k * 3 + size_t(c)]);
                }
            }
        }
        auto [idxOff, idxLen] = appendRaw(mt.sparseIndices.data(), sc * sizeof(uint32_t));
        size_t idxBv = bufferViews.size();
        bufferViews.push_back({{"buffer", 0}, {"byteOffset", idxOff}, {"byteLength", idxLen}});

        auto [valOff, valLen] = appendRaw(deltaBuf.data(), deltaBuf.size() * sizeof(float));
        size_t valBv = bufferViews.size();
        bufferViews.push_back({{"buffer", 0}, {"byteOffset", valOff}, {"byteLength", valLen}});

        size_t morphAcc = accessors.size();
        accessors.push_back({{"componentType", 5126},
                             {"count", nv},
                             {"type", "VEC3"},
                             {"min", {mLo[0], mLo[1], mLo[2]}},
                             {"max", {mHi[0], mHi[1], mHi[2]}},
                             {"sparse",
                              {{"count", sc},
                               {"indices", {{"bufferView", idxBv}, {"componentType", 5125}}},
                               {"values", {{"bufferView", valBv}}}}}});
        primTargets.push_back({{"POSITION", morphAcc}});
        morphWeights.push_back(mt.defaultWeight);
        morphNames.push_back(mt.name);
    }

    pad4();
    J primObj = {
        {"attributes", {{"POSITION", posAcc}, {"JOINTS_0", jntAcc}, {"WEIGHTS_0", wgtAcc}}},
        {"indices", idxAcc},
        {"material", 0}};
    if (!primTargets.empty()) {
        primObj["targets"] = primTargets;
    }
    J meshObj = {{"primitives", J::array({primObj})}};
    if (!primTargets.empty()) {
        meshObj["weights"] = morphWeights;
        meshObj["extras"] = {{"targetNames", morphNames}};
    }

    J root = {
        {"asset", {{"version", "2.0"}, {"generator", "Forge 0.4 RigCompiler"}}},
        {"scene", 0},
        {"scenes", J::array({J{{"nodes", {0}}}})},
        {"nodes", nodes},
        {"skins", J::array({J{{"joints", skinJointIndices}, {"inverseBindMatrices", ibmAcc}}})},
        {"meshes", J::array({meshObj})},
        {"materials", materials},
        {"buffers", J::array({J{{"byteLength", bin.size()}}})},
        {"bufferViews", bufferViews},
        {"accessors", accessors}};
    if (!animations.empty()) {
        root["animations"] = animations;
    }
    if (!rig.constraintsJSON.empty()) {
        const J parsed = J::parse(rig.constraintsJSON, nullptr, false);
        if (parsed.is_array() && !parsed.empty()) {
            root["asset"]["extras"]["forge_constraints"] = parsed;
        }
    }

    std::string json = root.dump();
    while (json.size() % 4) {
        json += ' ';
    }
    uint32_t header[5] = {0x46546c67u, 2u, uint32_t(28 + json.size() + bin.size()),
                          uint32_t(json.size()), 0x4e4f534au};
    uint32_t binHeader[2] = {uint32_t(bin.size()), 0x004e4942u};
    auto pending = dest;
    pending += ".pending";
    std::ofstream out(pending, std::ios::binary);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    out.write(json.data(), std::streamsize(json.size()));
    out.write(reinterpret_cast<const char*>(binHeader), sizeof(binHeader));
    out.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    out.close();
    if (!out) {
        throw std::runtime_error("failed writing skinned GLB: " + dest.string());
    }
    forge::renameReplacing(pending, dest);
}

J rigToJSON(const RiggedModel& rig) {
    J joints = J::array();
    for (const auto& j : rig.joints) {
        joints.push_back(
            {{"name", j.name},
             {"parent", j.parent},
             {"rest_world_pos", {j.restWorldPos.x, j.restWorldPos.y, j.restWorldPos.z}},
             {"local_translation",
              {j.localTranslation.x, j.localTranslation.y, j.localTranslation.z}},
             {"local_rotation", j.localRotation},
             {"local_scale", j.localScale},
             {"inverse_bind_matrix", j.inverseBindMatrix}});
    }
    J out = {{"archetype", rig.archetype},
             {"articulated_hands", rig.articulatedHands},
             {"joints", joints},
             {"skin_joints", rig.skinJoints},
             {"skin_weights", rig.skinWeights},
             {"integrity",
              {{"unweighted_vertices", rig.integrity.unweightedVertices},
               {"collapsed_triangles", rig.integrity.collapsedTriangles},
               {"extreme_stretch_edges", rig.integrity.extremeStretchEdges},
               {"max_edge_stretch_ratio", rig.integrity.maxEdgeStretchRatio},
               {"violation_count", rig.integrity.violationCount},
               {"valid", rig.integrity.valid},
               {"hint", rig.integrity.hint}}}};
    if (!rig.morphTargets.empty()) {
        out["morphs"] = morphTargetsToJSON(rig.morphTargets, rig.morphIntegrity);
    }
    if (!rig.constraintsJSON.empty()) {
        const J parsed = J::parse(rig.constraintsJSON, nullptr, false);
        if (parsed.is_array()) out["constraints"] = parsed;
    }
    return out;
}

RiggedModel rigFromJSON(const J& j) {
    RiggedModel r;
    r.archetype = j.value("archetype", "humanoid");
    r.articulatedHands = j.value("articulated_hands", false);
    for (const auto& ji : j.at("joints")) {
        RigJoint rj;
        rj.name = ji.at("name");
        rj.parent = ji.at("parent");
        auto rw = ji.at("rest_world_pos");
        rj.restWorldPos = {rw[0], rw[1], rw[2]};
        auto lt = ji.at("local_translation");
        rj.localTranslation = {lt[0], lt[1], lt[2]};
        rj.localRotation = ji.at("local_rotation").get<std::array<float, 4>>();
        rj.localScale = ji.at("local_scale").get<std::array<float, 3>>();
        rj.inverseBindMatrix = ji.at("inverse_bind_matrix").get<std::array<float, 16>>();
        r.joints.push_back(rj);
    }
    r.skinJoints = j.at("skin_joints").get<std::vector<std::array<uint16_t, 4>>>();
    r.skinWeights = j.at("skin_weights").get<std::vector<std::array<float, 4>>>();
    if (j.contains("integrity")) {
        const auto& ig = j["integrity"];
        r.integrity.unweightedVertices = ig.value("unweighted_vertices", size_t(0));
        r.integrity.collapsedTriangles = ig.value("collapsed_triangles", size_t(0));
        r.integrity.extremeStretchEdges = ig.value("extreme_stretch_edges", size_t(0));
        r.integrity.maxEdgeStretchRatio = ig.value("max_edge_stretch_ratio", 1.0);
        r.integrity.violationCount = ig.value("violation_count", size_t(0));
        r.integrity.valid = ig.value("valid", true);
        r.integrity.hint = ig.value("hint", "");
    }
    if (j.contains("morphs")) {
        auto [mt, mi] = morphTargetsFromJSON(j["morphs"]);
        r.morphTargets = std::move(mt);
        r.morphIntegrity = std::move(mi);
    }
    if (j.contains("constraints") && j["constraints"].is_array()) {
        r.constraintsJSON = j["constraints"].dump();
    }
    return r;
}
} // namespace forge
